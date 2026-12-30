#include "../src/gpu/GpuPipelineBridge.h"
#include "../src/gpu/plugin/v2/GpuJobBuilder.h"
#include "../src/gpu/plugin/v2/GpuResultAdapter.h"

#include <gmp.h>

#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using gapminer::gpu::BackendDisposition;
using gapminer::gpu::CrtHazardSeed;
using gapminer::gpu::GpuBackend;
using gapminer::gpu::GpuCrtRoundRequest;
using gapminer::gpu::GpuCrtRoundResult;
using gapminer::gpu::GpuHit;
using gapminer::gpu::GpuMiningMode;
using gapminer::gpu::GpuPhysicalCounters;
using gapminer::gpu::GpuPipelineBridge;
using gapminer::gpu::GpuPowCandidate;
using gapminer::gpu::GpuWork;
using gapminer::gpu::LittleEndianWords;
using gapminer::gpu::plugin::v2::GpuCrtJobRequest;
using gapminer::gpu::plugin::v2::GpuResultAdapter;
using gapminer::gpu::plugin::v2::GpuResultDisposition;
using gapminer::gpu::plugin::v2::build_gpu_crt_job;

class NullBackend final : public GpuBackend {
 public:
  void activate_work(GpuWork) override {}
  void cancel_generation(std::uint64_t) override {}
  bool begin_crt_hazard(CrtHazardSeed) override { return false; }
  GpuCrtRoundRequest next_crt_round(
      std::uint64_t, std::uint32_t) const override {
    return GpuCrtRoundRequest{};
  }
  BackendDisposition submit_crt_round(GpuCrtRoundResult) override {
    return BackendDisposition::kCandidateRejectedByBlockingPrp;
  }
  BackendDisposition submit_crt_candidate(GpuPowCandidate) override {
    return BackendDisposition::kCandidateRejectedByPowValid;
  }
  BackendDisposition submit_non_crt_candidate(GpuPowCandidate) override {
    return BackendDisposition::kCandidateRejectedByPowValid;
  }
  std::vector<GpuHit> drain_hits() override { return {}; }
  GpuPhysicalCounters counters() const override {
    return GpuPhysicalCounters{};
  }
};

template <typename T>
void init_header(T *value) {
  std::memset(value, 0, sizeof(*value));
  value->struct_size = static_cast<std::uint32_t>(sizeof(*value));
  value->abi_version = GM_GPU_ABI_V2;
}

void import_words(mpz_t value, const gm_gpu_words_v2 &words) {
  mpz_import(value, words.word_count, -1, sizeof(std::uint32_t), 0, 0,
             words.words_le);
}

void store_words(gm_gpu_words_v2 *output,
                 mpz_srcptr value,
                 std::uint32_t maximum_words) {
  init_header(output);
  std::size_t count = 0u;
  mpz_export(output->words_le, &count, -1, sizeof(std::uint32_t), 0, 0,
             value);
  if (count == 0u) {
    count = 1u;
    output->words_le[0] = 0u;
  }
  if (count > maximum_words)
    throw std::runtime_error("test bigint exceeds ABI capacity");
  output->word_count = static_cast<std::uint32_t>(count);
}

GpuWork make_work(std::uint64_t generation = 71u) {
  GpuWork work;
  work.generation = generation;
  work.device_index = 0u;
  work.mode = GpuMiningMode::kGpuCrt;
  work.shift = 768u;
  work.target = UINT64_C(22) << 48u;
  work.nonce = 17u;
  work.header_hash_words_le[7] = UINT32_C(0x80000000);
  return work;
}

GpuCrtJobRequest make_request(std::uint64_t round_id = 9001u) {
  GpuCrtJobRequest request;
  request.client_round_id = round_id;
  request.candidate_budget = 32u;
  request.row_count = 2u;
  request.row_batch = true;
  request.round.generation = 71u;
  request.round.device_index = 0u;
  request.round.hazard_index = 10u;
  request.round.scan_begin = 0u;
  request.round.scan_end = 128u;
  request.crt_modulus = LittleEndianWords{1000u};
  request.crt_offset = LittleEndianWords{0u};
  request.accept_crt_frontier_candidates = true;
  return request;
}

gm_gpu_result_v2 make_result(const gm_gpu_job_v2 &job,
                             std::uint32_t sequence,
                             bool terminal) {
  gm_gpu_result_v2 result;
  init_header(&result);
  result.work = job.work;
  result.client_round_id = job.client_round_id;
  result.hazard_index = job.crt_geometry.hazard_index;
  result.chunk_sequence = sequence;
  result.scan_begin = job.crt_geometry.scan_begin;
  result.tested_end = job.crt_geometry.scan_end;
  result.resume_cursor = job.crt_geometry.scan_end;
  result.result_kind = terminal ? GM_GPU_RESULT_ROUND_COMPLETE
                                : GM_GPU_RESULT_OBSERVATIONS;
  result.result_flags =
      (terminal ? GM_GPU_RESULT_FLAG_TERMINAL : GM_GPU_RESULT_FLAG_MORE) |
      GM_GPU_RESULT_FLAG_CRT_FRONTIER_CANDIDATES;
  result.backend_status = GM_GPU_OK;
  return result;
}

void store_frontier_bitmap(gm_gpu_result_v2 *result,
                           std::uint32_t word) {
  unsigned char *bytes =
      reinterpret_cast<unsigned char *>(result->blockers);
  bytes[0] = static_cast<unsigned char>(word & 0xffu);
  bytes[1] = static_cast<unsigned char>((word >> 8u) & 0xffu);
  bytes[2] = static_cast<unsigned char>((word >> 16u) & 0xffu);
  bytes[3] = static_cast<unsigned char>((word >> 24u) & 0xffu);
  result->blocker_count = 1u;
}

void store_candidate(gm_gpu_candidate_record_v2 *record,
                     const gm_gpu_job_v2 &job,
                     std::uint32_t index,
                     std::uint64_t hazard,
                     std::uint32_t offset) {
  init_header(record);
  record->generation = job.work.generation;
  record->device_index = job.work.device_index;
  record->mode = GM_GPU_MODE_CRT;
  record->shift = job.work.shift;
  record->nonce = job.work.nonce;
  record->hazard_index = hazard;
  record->client_round_id = job.client_round_id;
  record->candidate_index = index;
  record->candidate_offset = offset;

  mpz_t candidate;
  mpz_t step;
  mpz_t hash;
  mpz_t adder;
  mpz_init(candidate);
  mpz_init(step);
  mpz_init(hash);
  mpz_init(adder);
  import_words(candidate, job.base);
  import_words(step, job.step);
  mpz_addmul_ui(candidate, step, static_cast<unsigned long>(hazard));
  mpz_add_ui(candidate, candidate, offset);
  mpz_import(hash, 8u, -1, sizeof(std::uint32_t), 0, 0,
             job.work.header_hash_words_le);
  mpz_mul_2exp(hash, hash, job.work.shift);
  mpz_sub(adder, candidate, hash);
  store_words(&record->candidate, candidate,
              GM_GPU_V2_MAX_CANDIDATE_WORDS);
  store_words(&record->adder, adder, GM_GPU_V2_MAX_ADDER_WORDS);
  mpz_clear(adder);
  mpz_clear(hash);
  mpz_clear(step);
  mpz_clear(candidate);
}

template <typename Callable>
void require_rejected(const char *name, Callable callable) {
  try {
    callable();
  } catch (const std::exception &) {
    return;
  }
  throw std::runtime_error(std::string(name) + " was accepted");
}

GpuResultAdapter make_adapter(GpuPipelineBridge *bridge,
                              const GpuWork &work,
                              const gm_gpu_job_v2 &job) {
  GpuResultAdapter adapter(bridge, false, false);
  adapter.activate_work(work, false);
  adapter.register_submitted_job(job);
  return adapter;
}

}  // namespace

int main() {
  try {
    unsigned gates = 0u;
    NullBackend backend;
    GpuPipelineBridge bridge(&backend);
    const GpuWork work = make_work();

    GpuCrtJobRequest disabled_request = make_request(9000u);
    disabled_request.accept_crt_frontier_candidates = false;
    const gm_gpu_job_v2 disabled_job =
        build_gpu_crt_job(work, disabled_request);
    if ((disabled_job.dispatch_flags &
         GM_GPU_JOB_ACCEPT_CRT_FRONTIER_CANDIDATES) != 0u) {
      throw std::runtime_error("frontier lane is not default-off");
    }
    ++gates;
    {
      GpuResultAdapter adapter =
          make_adapter(&bridge, work, disabled_job);
      gm_gpu_result_v2 unnegotiated =
          make_result(disabled_job, 0u, true);
      store_frontier_bitmap(&unnegotiated, 0u);
      require_rejected("unnegotiated frontier marker", [&]() {
        adapter.consume_result(unnegotiated);
      });
      ++gates;
    }

    GpuCrtJobRequest oversized = make_request(8999u);
    oversized.row_count =
        GM_GPU_V2_MAX_CRT_FRONTIER_ROWS_PER_BATCH + 1u;
    require_rejected("frontier terminal bitmap row limit", [&]() {
      static_cast<void>(build_gpu_crt_job(work, oversized));
    });
    ++gates;

    GpuCrtJobRequest incompatible = make_request();
    incompatible.accept_crt_empty_row_decisions = true;
    require_rejected("mutually exclusive result formats", [&]() {
      static_cast<void>(build_gpu_crt_job(work, incompatible));
    });
    ++gates;

    const GpuCrtJobRequest request = make_request();
    const gm_gpu_job_v2 job = build_gpu_crt_job(work, request);
    if ((job.dispatch_flags &
         GM_GPU_JOB_ACCEPT_CRT_FRONTIER_CANDIDATES) == 0u) {
      throw std::runtime_error("frontier negotiation bit was not emitted");
    }
    ++gates;

    {
      GpuResultAdapter adapter = make_adapter(&bridge, work, job);
      gm_gpu_result_v2 first = make_result(job, 0u, false);
      first.result_flags |= GM_GPU_RESULT_FLAG_OUTPUT_FULL;
      first.candidate_count = GM_GPU_V2_MAX_RECORDS_PER_RESULT;
      for (std::uint32_t i = 0u;
           i < GM_GPU_V2_MAX_RECORDS_PER_RESULT;
           ++i) {
        store_candidate(&first.candidates[i], job, i, 10u, i + 1u);
      }
      if (adapter.consume_result(first) !=
              GpuResultDisposition::kChunkBuffered ||
          adapter.has_completed_crt_row_batch()) {
        throw std::runtime_error("frontier MORE chunk published early");
      }
      ++gates;

      gm_gpu_result_v2 terminal = make_result(job, 1u, true);
      terminal.candidate_count = 1u;
      store_candidate(&terminal.candidates[0], job, 16u, 11u, 1u);
      store_frontier_bitmap(&terminal, 0u);
      if (adapter.consume_result(terminal) !=
              GpuResultDisposition::kCrtRowBatchReady ||
          !adapter.has_completed_crt_row_batch()) {
        throw std::runtime_error("frontier terminal did not commit");
      }
      const auto completed = adapter.take_completed_crt_row_batch();
      if (!completed.frontier_candidates_authenticated ||
          completed.empty_row_decisions_authenticated ||
          completed.frontier_candidates.size() != 17u ||
          completed.empty_row_words.size() != 1u ||
          completed.empty_row_words[0] != 0u ||
          !completed.blockers.empty()) {
        throw std::runtime_error("committed frontier transaction is incomplete");
      }
      ++gates;
    }

    {
      GpuResultAdapter adapter = make_adapter(&bridge, work, job);
      gm_gpu_result_v2 malformed = make_result(job, 0u, false);
      malformed.candidate_count = 1u;
      malformed.blocker_count = 1u;
      store_candidate(&malformed.candidates[0], job, 0u, 10u, 1u);
      require_rejected("MORE chunk terminal bitmap", [&]() {
        adapter.consume_result(malformed);
      });
      ++gates;
    }

    {
      GpuResultAdapter adapter = make_adapter(&bridge, work, job);
      gm_gpu_result_v2 malformed = make_result(job, 0u, true);
      store_frontier_bitmap(&malformed, UINT32_C(0x80000000));
      require_rejected("frontier bitmap unused high bit", [&]() {
        adapter.consume_result(malformed);
      });
      ++gates;
    }

    {
      GpuResultAdapter adapter = make_adapter(&bridge, work, job);
      gm_gpu_result_v2 contradiction = make_result(job, 0u, true);
      contradiction.candidate_count = 1u;
      store_candidate(&contradiction.candidates[0], job, 0u, 10u, 1u);
      store_frontier_bitmap(&contradiction, 1u);
      require_rejected("candidate/empty-row contradiction", [&]() {
        adapter.consume_result(contradiction);
      });
      ++gates;
    }

    {
      GpuCrtJobRequest bounded = make_request(9002u);
      bounded.candidate_budget = 1u;
      const gm_gpu_job_v2 bounded_job = build_gpu_crt_job(work, bounded);
      GpuResultAdapter adapter =
          make_adapter(&bridge, work, bounded_job);
      gm_gpu_result_v2 overflow = make_result(bounded_job, 0u, true);
      overflow.candidate_count = 2u;
      store_candidate(&overflow.candidates[0], bounded_job, 0u, 10u, 1u);
      store_candidate(&overflow.candidates[1], bounded_job, 1u, 10u, 2u);
      store_frontier_bitmap(&overflow, 0u);
      require_rejected("frontier candidate budget overflow", [&]() {
        adapter.consume_result(overflow);
      });
      ++gates;
    }

    {
      GpuResultAdapter adapter = make_adapter(&bridge, work, job);
      gm_gpu_result_v2 first = make_result(job, 0u, false);
      first.candidate_count = 1u;
      store_candidate(&first.candidates[0], job, 0u, 10u, 2u);
      if (adapter.consume_result(first) !=
          GpuResultDisposition::kChunkBuffered) {
        throw std::runtime_error("stale setup chunk did not buffer");
      }
      gm_gpu_result_v2 stale = make_result(job, 1u, true);
      stale.result_kind = GM_GPU_RESULT_STALE;
      stale.result_flags = GM_GPU_RESULT_FLAG_TERMINAL;
      stale.blocker_count = 0u;
      if (adapter.consume_result(stale) != GpuResultDisposition::kStale ||
          adapter.has_completed_crt_row_batch() || adapter.has_active_job()) {
        throw std::runtime_error("stale result partially published frontier");
      }
      ++gates;
    }

    {
      GpuResultAdapter adapter = make_adapter(&bridge, work, job);
      gm_gpu_result_v2 first = make_result(job, 0u, false);
      first.candidate_count = 1u;
      store_candidate(&first.candidates[0], job, 0u, 10u, 2u);
      static_cast<void>(adapter.consume_result(first));
      gm_gpu_result_v2 reordered = make_result(job, 1u, true);
      reordered.candidate_count = 1u;
      store_candidate(&reordered.candidates[0], job, 1u, 10u, 1u);
      store_frontier_bitmap(&reordered, 0u);
      require_rejected("cross-chunk candidate reordering", [&]() {
        adapter.consume_result(reordered);
      });
      ++gates;
    }

    std::cout << "status=PASS gates=" << gates
              << " default_off=1 negotiation=PASS malformed=PASS"
              << " chunk_atomic=PASS budget=PASS stale=PASS"
              << " bitmap_offset=blockers no_partial_publish=1"
              << " miner_e2e_claim=0\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "status=FAIL error=" << error.what() << '\n';
    return 1;
  }
}

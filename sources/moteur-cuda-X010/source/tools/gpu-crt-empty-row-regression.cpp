/*
 * GPU-CRT empty-row semantic regression.
 *
 * Build this file twice:
 *   1. with GM_GPU_EMPTY_ROW_PLUGIN as a synthetic ABI-v2 DLL which
 *      returns complete EMPTY/NONEMPTY row decisions with an alternating
 *      mixed pattern;
 *   2. without the macro as a full GpuMiningEngine integration test.
 *
 * The historical CPU-CRT search evaluated exact PoW only after a CRT row had no
 * base-2-positive value in its core.  Therefore an authenticated empty GPU
 * row is a candidate-producing event, not "nothing happened".  The host is
 * expected to reconstruct the row candidate and execute the authoritative
 * PoW gate without requiring CPU mining or host START/tail PRP threads.
 *
 * Canonical accepted canonical witness frozen by the test:
 *   height 2504376, row 2440, 308 base-2 tests, zero positives,
 *   exact merit 24.290863774813456, gap length 12928, network-valid.
 */

#if defined(GM_GPU_EMPTY_ROW_PLUGIN)

#include "../src/gpu/plugin/v2/gapminer_gpu_executor_abi_v2.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {

struct EmptyRowContext {
  std::uint32_t device_index;
  std::uint32_t mode;
  bool has_job;
  bool cancelled;
  gm_gpu_job_v2 job;
  gm_gpu_counters_v2 counters;
};

const std::uint64_t kCapabilities =
    GM_GPU_CAP_DISCOVERY |
    GM_GPU_CAP_EXECUTOR |
    GM_GPU_CAP_GPU_CRT |
    GM_GPU_CAP_CANCELLATION |
    GM_GPU_CAP_COUNTERS |
    GM_GPU_CAP_SYNTHETIC_TEST |
    GM_GPU_CAP_GPU_CRT_ROW_BATCH |
    GM_GPU_CAP_GPU_CRT_EMPTY_ROW_DECISIONS;

void init_header(void *value, std::size_t size) {
  std::memset(value, 0, size);
  static_cast<std::uint32_t *>(value)[0] =
      static_cast<std::uint32_t>(size);
  static_cast<std::uint32_t *>(value)[1] = GM_GPU_ABI_V2;
}

std::uint32_t row_count(const gm_gpu_job_v2 &job) {
  const std::uint32_t flags = job.crt_geometry.geometry_flags;
  if ((flags & GM_GPU_CRT_GEOMETRY_ROW_BATCH) == 0u)
    return 1u;
  return GM_GPU_CRT_GEOMETRY_DECODE_ROW_COUNT(flags);
}

int32_t GM_GPU_CALL get_info(gm_gpu_plugin_info_v2 *out) {
  if (out == nullptr)
    return GM_GPU_E_INVALID_ARGUMENT;
  init_header(out, sizeof(*out));
  out->capabilities = kCapabilities;
  out->word_order = GM_GPU_V2_WORD_ORDER_LE32;
  std::strcpy(out->plugin_name, "GapMiner empty CRT row oracle");
  std::strcpy(out->plugin_build, "empty-row-regression");
  return GM_GPU_OK;
}

int32_t GM_GPU_CALL enumerate_device(
    std::uint32_t index,
    gm_gpu_device_info_v2 *out) {
  if (out == nullptr)
    return GM_GPU_E_INVALID_ARGUMENT;
  if (index != 0u)
    return GM_GPU_E_NO_RESULT;
  init_header(out, sizeof(*out));
  out->device_index = 0u;
  out->cuda_ordinal = 19u;
  out->compute_major = 9u;
  out->compute_minor = 0u;
  out->capabilities = kCapabilities & ~GM_GPU_CAP_DISCOVERY;
  for (std::uint32_t i = 0u; i < 16u; ++i)
    out->device_uuid[i] = static_cast<std::uint8_t>(0xa0u + i);
  std::strcpy(out->device_name, "synthetic-empty-crt-row");
  return GM_GPU_OK;
}

int32_t GM_GPU_CALL create_context(
    const gm_gpu_context_create_v2 *request,
    gm_gpu_context_handle_v2 *out) {
  if (request == nullptr || out == nullptr ||
      request->device_index != 0u ||
      request->requested_mode != GM_GPU_MODE_CRT ||
      (request->required_capabilities & ~kCapabilities) != 0u) {
    return GM_GPU_E_INVALID_ARGUMENT;
  }
  EmptyRowContext *context =
      static_cast<EmptyRowContext *>(std::calloc(1u, sizeof(*context)));
  if (context == nullptr)
    return GM_GPU_E_INTERNAL;
  context->device_index = request->device_index;
  context->mode = request->requested_mode;
  init_header(&context->counters, sizeof(context->counters));
  *out = context;
  return GM_GPU_OK;
}

int32_t GM_GPU_CALL destroy_context(
    gm_gpu_context_handle_v2 raw) {
  if (raw == nullptr)
    return GM_GPU_E_INVALID_ARGUMENT;
  std::free(raw);
  return GM_GPU_OK;
}

int32_t GM_GPU_CALL submit_job(
    gm_gpu_context_handle_v2 raw,
    const gm_gpu_job_v2 *job) {
  EmptyRowContext *context = static_cast<EmptyRowContext *>(raw);
  if (context == nullptr || job == nullptr || context->has_job ||
      job->work.mode != GM_GPU_MODE_CRT ||
      job->work.device_index != context->device_index ||
      (job->dispatch_flags &
       GM_GPU_JOB_ACCEPT_CRT_EMPTY_ROW_DECISIONS) == 0u ||
      (job->crt_geometry.geometry_flags &
       GM_GPU_CRT_GEOMETRY_ROW_BATCH) == 0u ||
      row_count(*job) == 0u ||
      row_count(*job) > GM_GPU_V2_MAX_CRT_ROWS_PER_BATCH) {
    return GM_GPU_E_INVALID_ARGUMENT;
  }
  context->job = *job;
  context->has_job = true;
  context->cancelled = false;
  context->counters.active_generation = job->work.generation;
  ++context->counters.jobs_submitted;
  return GM_GPU_OK;
}

int32_t GM_GPU_CALL poll_result(
    gm_gpu_context_handle_v2 raw,
    gm_gpu_result_v2 *out) {
  EmptyRowContext *context = static_cast<EmptyRowContext *>(raw);
  if (context == nullptr || out == nullptr)
    return GM_GPU_E_INVALID_ARGUMENT;
  if (!context->has_job)
    return GM_GPU_E_NO_RESULT;

  init_header(out, sizeof(*out));
  out->work = context->job.work;
  out->client_round_id = context->job.client_round_id;
  out->hazard_index = context->job.crt_geometry.hazard_index;
  out->chunk_sequence = 0u;
  out->scan_begin = context->job.crt_geometry.scan_begin;
  out->tested_end = context->job.crt_geometry.scan_end;
  out->resume_cursor = context->job.crt_geometry.scan_end;
  out->result_kind = context->cancelled
                         ? GM_GPU_RESULT_CANCELLED
                         : GM_GPU_RESULT_ROUND_COMPLETE;
  out->result_flags = GM_GPU_RESULT_FLAG_TERMINAL |
                      GM_GPU_RESULT_FLAG_TEST_ONLY;
  if (context->cancelled) {
    out->result_flags |= GM_GPU_RESULT_FLAG_CANCELLED;
  } else {
    /* Even local rows are EMPTY; odd local rows are NONEMPTY. */
    out->result_flags |=
        GM_GPU_RESULT_FLAG_CRT_EMPTY_ROW_DECISIONS;
  }
  out->candidate_count = 0u;
  out->backend_status = GM_GPU_OK;

  const std::uint32_t rows = row_count(context->job);
  if (!context->cancelled) {
    const std::uint32_t words =
        (rows + GM_GPU_V2_CRT_ROW_DECISION_BITS_PER_WORD - 1u) /
        GM_GPU_V2_CRT_ROW_DECISION_BITS_PER_WORD;
    out->blocker_count = words;
    unsigned char *const payload =
        reinterpret_cast<unsigned char *>(&out->candidates[0]);
    for (std::uint32_t index = 0u; index < words; ++index) {
      const std::uint32_t first_row =
          index * GM_GPU_V2_CRT_ROW_DECISION_BITS_PER_WORD;
      const std::uint32_t rows_left = rows - first_row;
      const std::uint32_t valid_rows =
          rows_left >= GM_GPU_V2_CRT_ROW_DECISION_BITS_PER_WORD
              ? UINT32_C(0xffffffff)
              : (UINT32_C(1) << rows_left) - 1u;
      const std::uint32_t valid =
          valid_rows & UINT32_C(0x55555555);
      payload[index * 4u + 0u] =
          static_cast<unsigned char>(valid & 0xffu);
      payload[index * 4u + 1u] =
          static_cast<unsigned char>((valid >> 8u) & 0xffu);
      payload[index * 4u + 2u] =
          static_cast<unsigned char>((valid >> 16u) & 0xffu);
      payload[index * 4u + 3u] =
          static_cast<unsigned char>((valid >> 24u) & 0xffu);
    }
  }
  context->has_job = false;
  ++context->counters.result_chunks_emitted;
  ++context->counters.terminal_results_emitted;
  if (!context->cancelled) {
    context->counters.crt_hazards_dispatched += rows;
    context->counters.crt_ranges_completed += rows;
    const std::uint64_t positions =
        static_cast<std::uint64_t>(
            context->job.crt_geometry.scan_end -
            context->job.crt_geometry.scan_begin) * rows;
    context->counters.sieve_positions_tested += positions;
    context->counters.fermat_base2_tests += positions;
    context->counters.fermat_base2_positive += rows / 2u;
  }
  return GM_GPU_OK;
}

int32_t GM_GPU_CALL cancel_generation(
    gm_gpu_context_handle_v2 raw,
    const gm_gpu_cancel_request_v2 *request) {
  EmptyRowContext *context = static_cast<EmptyRowContext *>(raw);
  if (context == nullptr || request == nullptr)
    return GM_GPU_E_INVALID_ARGUMENT;
  ++context->counters.jobs_cancelled;
  if (context->has_job &&
      context->job.work.generation == request->generation)
    context->cancelled = true;
  return GM_GPU_OK;
}

int32_t GM_GPU_CALL get_counters(
    gm_gpu_context_handle_v2 raw,
    gm_gpu_counters_v2 *out) {
  EmptyRowContext *context = static_cast<EmptyRowContext *>(raw);
  if (context == nullptr || out == nullptr)
    return GM_GPU_E_INVALID_ARGUMENT;
  *out = context->counters;
  return GM_GPU_OK;
}

int32_t GM_GPU_CALL get_state(
    gm_gpu_context_handle_v2 raw,
    gm_gpu_context_state_v2 *out) {
  EmptyRowContext *context = static_cast<EmptyRowContext *>(raw);
  if (context == nullptr || out == nullptr)
    return GM_GPU_E_INVALID_ARGUMENT;
  init_header(out, sizeof(*out));
  out->is_idle = context->has_job ? 0u : 1u;
  out->result_ready = context->has_job ? 1u : 0u;
  out->active_generation = context->counters.active_generation;
  out->outstanding_jobs = context->has_job ? 1u : 0u;
  return GM_GPU_OK;
}

int32_t GM_GPU_CALL copy_error(
    gm_gpu_context_handle_v2 raw,
    char *destination,
    std::uint32_t destination_bytes,
    std::uint32_t *out_bytes) {
  if (raw == nullptr || out_bytes == nullptr)
    return GM_GPU_E_INVALID_ARGUMENT;
  *out_bytes = 1u;
  if (destination == nullptr || destination_bytes == 0u)
    return GM_GPU_OK;
  destination[0] = '\0';
  return GM_GPU_OK;
}

}  // namespace

extern "C" GM_GPU_EXPORT int32_t GM_GPU_CALL
gapminer_gpu_get_api_v2(
    std::uint32_t requested_abi_version,
    gm_gpu_api_v2 *out) {
  if (requested_abi_version != GM_GPU_ABI_V2 || out == nullptr)
    return GM_GPU_E_INVALID_ARGUMENT;
  init_header(out, sizeof(*out));
  out->capabilities = kCapabilities;
  out->get_plugin_info = get_info;
  out->enumerate_devices = enumerate_device;
  out->create_context = create_context;
  out->destroy_context = destroy_context;
  out->submit_job = submit_job;
  out->poll_result = poll_result;
  out->cancel_generation = cancel_generation;
  out->get_counters = get_counters;
  out->get_context_state = get_state;
  out->copy_last_error = copy_error;
  return GM_GPU_OK;
}

#else

#include "../src/gpu/miner/GpuMiningEngine.h"

#include <gmp.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>

namespace {

using namespace gapminer::gpu;
using namespace gapminer::gpu::miner;

/* Independent historical replay oracle; these are facts, not expected model output. */
const std::uint64_t kCanonicalHeight = UINT64_C(2504376);
const std::uint64_t kCanonicalRow = UINT64_C(2440);
const std::uint64_t kCanonicalBase2Tests = UINT64_C(308);
const std::uint64_t kCanonicalBase2Positives = UINT64_C(0);
const std::uint64_t kCanonicalGapLength = UINT64_C(12928);
const char kCanonicalMerit[] = "24.290863774813456";

void require(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error(message);
}

std::wstring widen(const char *text) {
  const std::string narrow(text == nullptr ? "" : text);
  return std::wstring(narrow.begin(), narrow.end());
}

class NoHostPrpGate final : public GapcoinPrpValidator {
 public:
  bool passes_gapcoin_prp_gate(
      const LittleEndianWords &) const override {
    ++calls_;
    return false;
  }

  std::uint64_t calls() const { return calls_.load(); }

 private:
  mutable std::atomic<std::uint64_t> calls_{0u};
};

class ExactPredecessorPowGate final : public TrunkPowValidGate {
 public:
  bool pow_valid(const GpuWork &work,
                 const GpuPowCandidate &candidate) const override {
    ++calls_;
    bool exact =
        candidate.generation == work.generation &&
        candidate.device_index == work.device_index &&
        candidate.nonce == work.nonce &&
        !candidate.adder.empty();

    mpz_t hash;
    mpz_t shifted;
    mpz_t adder;
    mpz_t start;
    mpz_t base;
    mpz_t row;
    mpz_t delta;
    mpz_t quotient;
    mpz_t expected;
    mpz_t limit;
    mpz_inits(hash, shifted, adder, start, base, row, delta,
              quotient, expected, limit, nullptr);
    if (exact) {
      mpz_import(hash, work.header_hash_words_le.size(), -1,
                 sizeof(std::uint32_t), 0, 0,
                 work.header_hash_words_le.data());
      mpz_mul_2exp(shifted, hash, work.shift);
      mpz_import(adder, candidate.adder.size(), -1,
                 sizeof(std::uint32_t), 0, 0,
                 candidate.adder.data());
      mpz_add(start, shifted, adder);

      /* Independent oracle for the synthetic M=16, O=0 lattice. */
      mpz_fdiv_q_ui(quotient, shifted, 16u);
      mpz_add_ui(quotient, quotient, 1u);
      mpz_mul_ui(base, quotient, 16u);
      if (mpz_cmp(start, base) < 0) {
        mpz_set(row, base);
      } else {
        mpz_sub(delta, start, base);
        mpz_fdiv_q_ui(quotient, delta, 16u);
        mpz_add_ui(quotient, quotient, 1u);
        mpz_mul_ui(row, quotient, 16u);
        mpz_add(row, row, base);
      }
      mpz_prevprime(expected, row);
      mpz_set_ui(limit, 1u);
      mpz_mul_2exp(limit, limit, work.shift);
      mpz_add(limit, limit, shifted);
      exact = mpz_cmp(expected, start) == 0 &&
              mpz_cmp(start, shifted) > 0 &&
              mpz_cmp(start, limit) < 0;
    }
    mpz_clears(limit, expected, quotient, delta, row, base, start,
               adder, shifted, hash, nullptr);
    if (!exact)
      ++invalid_calls_;
    return exact;
  }

  std::uint64_t calls() const { return calls_.load(); }
  std::uint64_t invalid_calls() const {
    return invalid_calls_.load();
  }

 private:
  mutable std::atomic<std::uint64_t> calls_{0u};
  mutable std::atomic<std::uint64_t> invalid_calls_{0u};
};

class RecordingProcessor final : public PoWProcessor {
 public:
  bool process(PoW *pow) override {
    if (pow == nullptr)
      throw std::runtime_error("empty-row dispatch supplied null PoW");
    ++calls_;
    return false;
  }

  std::uint64_t calls() const { return calls_.load(); }

 private:
  std::atomic<std::uint64_t> calls_{0u};
};

BlockHeader make_header() {
  BlockHeader header;
  header.version = 4u;
  header.time = 1760000000u;
  header.difficulty = UINT64_C(18) << 48u;
  header.target = UINT64_C(1) << 48u;
  header.shift = 512u;
  header.nonce = 0u;
  for (std::size_t i = 0u; i < SHA256_DIGEST_LENGTH; ++i) {
    header.hash_prev_block[i] =
        static_cast<std::uint8_t>(i * 3u + 1u);
    header.hash_merkle_root[i] =
        static_cast<std::uint8_t>(i * 5u + 7u);
  }

  mpz_t hash;
  mpz_init(hash);
  bool found = false;
  for (std::uint32_t delta = 0u; delta < 100000u; ++delta) {
    header.time = 1760000000u + delta;
    header.nonce = 1u;
    header.get_hash(hash);
    if (mpz_sizeinbase(hash, 2) == 256u) {
      found = true;
      break;
    }
  }
  mpz_clear(hash);
  require(found, "could not construct deterministic 256-bit work");
  return header;
}

template <typename Predicate>
bool wait_until(Predicate predicate,
                std::chrono::milliseconds timeout) {
  const std::chrono::steady_clock::time_point deadline =
      std::chrono::steady_clock::now() + timeout;
  while (std::chrono::steady_clock::now() < deadline) {
    if (predicate())
      return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  return predicate();
}

}  // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2,
            "usage: gpu-crt-empty-row-regression.exe <empty-row.dll>");
    require(kCanonicalBase2Positives == 0u &&
                kCanonicalBase2Tests == 308u &&
                kCanonicalGapLength == 12928u,
            "canonical empty-row witness was altered");

    RecordingProcessor processor;
    NoHostPrpGate host_prp;
    ExactPredecessorPowGate pow;
    GpuMiningEngine engine(&processor, &host_prp, &pow);
    GpuMiningEngineOptions options;
    options.plugin_path = widen(argv[1]);
    options.allow_synthetic_test_plugin = true;
    options.mode = GpuMiningMode::kGpuCrt;
    options.cuda_ordinals = {19u};
    options.initial_candidate_budget = 256u;
    options.minimum_candidate_budget = 1u;
    options.maximum_candidate_budget = 4096u;
    options.crt_rows_per_batch = 8u;
    options.crt_inflight_contexts = 4u;
    options.crt_host_prp_threads_per_device = 0u;
    options.crt_trust_authenticated_gpu_prp_filter = true;
    options.crt_geometry.modulus = {16u};
    options.crt_geometry.offset = {0u};
    options.crt_geometry.candidate_offsets = {1u, 3u, 5u, 7u};
    options.crt_geometry.interval_size = 8u;
    options.idle_poll_interval = std::chrono::milliseconds(1);

    std::string error;
    require(engine.start(options, &error),
            error.empty() ? "empty-row engine did not start" : error);
    BlockHeader header = make_header();
    require(engine.publish_template(&header, &error),
            error.empty() ? "empty-row template was not published" : error);
    require(wait_until(
                [&]() {
                  const GpuMiningEngineSnapshot snapshot = engine.snapshot();
                  return snapshot.devices.size() == 1u &&
                         snapshot.devices[0].rounds_completed >= 24u;
                },
                std::chrono::milliseconds(3000)),
            "synthetic empty-row executor did not complete three batches");

    const GpuMiningEngineSnapshot snapshot = engine.snapshot();
    engine.stop();

    require(snapshot.devices.size() == 1u,
            "empty-row device disappeared");
    require(snapshot.devices[0].worker_errors == 0u,
            "empty-row worker reported an error: " + snapshot.last_error);
    require(snapshot.devices[0].crt_pipeline_capacity == 4u &&
                snapshot.devices[0].crt_executor_queue_depth_peak >= 2u,
            "four-lane scheduler did not execute concurrent disjoint CRT batches");
    require(host_prp.calls() == 0u &&
                snapshot.devices[0].crt_cpu_start_prp_tests == 0u &&
                snapshot.devices[0].crt_cpu_blocker_prp_tests == 0u,
            "empty-row closure unexpectedly required host PRP threads");
    require(snapshot.devices[0].crt_empty_rows_observed != 0u &&
                snapshot.devices[0].crt_empty_rows_observed <
                    snapshot.devices[0].rounds_completed &&
                snapshot.devices[0].crt_empty_rows_forwarded_to_pow != 0u &&
                snapshot.devices[0].crt_empty_rows_forwarded_to_pow <=
                    snapshot.devices[0].crt_empty_rows_observed,
            "no representable authenticated empty row reached PoW");
    require(pow.invalid_calls() == 0u,
            "empty-row path emitted an adder that was not the exact "
            "predecessor of its CRT row");

    const std::uint64_t pow_attempts =
        snapshot.physical_metrics.host_gate.host_pow_evaluation_attempts;
    std::cerr
        << "empty-row diagnostics: observed="
        << snapshot.devices[0].crt_empty_rows_observed
        << " forwarded="
        << snapshot.devices[0].crt_empty_rows_forwarded_to_pow
        << " metric_pow=" << pow_attempts
        << " gate_calls=" << pow.calls()
        << " gate_invalid=" << pow.invalid_calls()
        << " processor_calls=" << processor.calls()
        << " dispatched=" << snapshot.devices[0].hits_dispatched
        << '\n';
    require(pow_attempts != 0u &&
                pow_attempts ==
                    snapshot.devices[0].crt_empty_rows_forwarded_to_pow &&
                pow.calls() >= pow_attempts &&
                snapshot.devices[0].hits_dispatched != 0u &&
                processor.calls() >=
                    snapshot.devices[0].hits_dispatched,
            std::string(
                "SEMANTIC REGRESSION: complete compact CRT rows with zero ") +
                "base-2 positives were discarded before authoritative PoW. "
                "The current START-major path cannot reproduce canonical "
                "height " + std::to_string(kCanonicalHeight) + ", row " +
                std::to_string(kCanonicalRow) + ", merit " +
                kCanonicalMerit + ".");

    std::cout
        << "gpu-crt-empty-row-regression PASS: "
        << snapshot.devices[0].rounds_completed
        << " mixed authenticated CRT rows selected "
        << snapshot.devices[0].crt_empty_rows_observed
        << " EMPTY rows and reached " << pow_attempts
        << " authoritative PoW attempt(s), with zero host PRP calls; "
        << "canonical witness h" << kCanonicalHeight << "/row"
        << kCanonicalRow << "/M" << kCanonicalMerit << " frozen\n";
    return EXIT_SUCCESS;
  } catch (const std::exception &exception) {
    std::cerr << "gpu-crt-empty-row-regression FAIL: "
              << exception.what() << '\n';
    return EXIT_FAILURE;
  }
}

#endif

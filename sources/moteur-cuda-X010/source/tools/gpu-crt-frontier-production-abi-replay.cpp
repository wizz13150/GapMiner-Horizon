// SPDX-License-Identifier: GPL-3.0-or-later
// Closed production-ABI CUDA replay for the opt-in CRT frontier lane.
// This is component evidence only; it makes no miner end-to-end claim.

#include "../src/gpu/plugin/v2/GpuExecutorLoader.h"
#include "../src/gpu/plugin/v2/GpuJobBuilder.h"
#include "../src/gpu/plugin/v2/GpuResultAdapter.h"

#include <gmp.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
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
using gapminer::gpu::plugin::v2::GpuCrtRowBatchResult;
using gapminer::gpu::plugin::v2::GpuExecutorLoader;
using gapminer::gpu::plugin::v2::GpuResultAdapter;
using gapminer::gpu::plugin::v2::GpuResultDisposition;
using gapminer::gpu::plugin::v2::build_gpu_crt_job;

const char kPrimorial[] =
    "4537256214929832278320159810864229603125529382310666386381981807541745792186181037160896178046321340395764004807452678699031415026934730229082521540090";
const char kCrtOffset[] =
    "1875887105388069727102807378323960833605233627723301608833057066344822268455813619811410296880504231616067621752626649177623607359432552257732935422260";
const char kCanonicalRow[] =
    "1376308976837530464587073788665080065994016834650061562069080947091344379564327409220029141560111550986107820068449905776363503071397440163668490040495220843597126580925426309607711984683760046883438410419603573676950032091202305810";

constexpr std::uint64_t kNetworkTarget = UINT64_C(5881689389564030);
constexpr std::uint64_t kDefaultReplaySearchTarget = UINT64_C(1) << 46u;
constexpr std::uint64_t kWinningRow = UINT64_C(2440);
/* Large enough to force the fixed 16-record ABI payload to split. */
constexpr std::uint32_t kRows = 32u;
constexpr std::uint32_t kNonce = 380u;
constexpr std::uint32_t kScanBegin = 1u;
constexpr std::uint32_t kScanEnd = 11319u;
constexpr std::uint64_t kGeneration = UINT64_C(0xe03c300000000023);
constexpr std::uint64_t kOffRound = UINT64_C(0x2026082300002301);
constexpr std::uint64_t kOnRound = UINT64_C(0x2026082300002302);
constexpr std::uint64_t kFnvOffset = UINT64_C(1469598103934665603);
constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);

const std::uint32_t kHashWords[8] = {
    UINT32_C(0x892264df), UINT32_C(0xe4c2c259),
    UINT32_C(0x453ca22d), UINT32_C(0xb3b81997),
    UINT32_C(0xd0e19bc6), UINT32_C(0x8032638f),
    UINT32_C(0xb61c1d47), UINT32_C(0xe2f1bc39)};

void require(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error(message);
}

template <typename T>
void init_abi(T *value) {
  std::memset(value, 0, sizeof(*value));
  value->struct_size = sizeof(*value);
  value->abi_version = GM_GPU_ABI_V2;
}

class Mpz final {
 public:
  Mpz() { mpz_init(value); }
  ~Mpz() { mpz_clear(value); }
  Mpz(const Mpz &) = delete;
  Mpz &operator=(const Mpz &) = delete;
  mpz_t value;
};

void set_decimal(mpz_t value, const char *text, const char *name) {
  if (mpz_set_str(value, text, 10) != 0)
    throw std::runtime_error(std::string("invalid frozen ") + name);
}

void set_u64(mpz_t output, std::uint64_t value) {
  mpz_import(output, 1u, -1, sizeof(value), 0, 0, &value);
}

std::uint64_t get_u64(mpz_srcptr value, const char *name) {
  require(mpz_sgn(value) >= 0 && mpz_sizeinbase(value, 2u) <= 64u,
          std::string(name) + " does not fit uint64");
  std::uint64_t output = 0u;
  std::size_t count = 0u;
  mpz_export(&output, &count, -1, sizeof(output), 0, 0, value);
  require(count <= 1u, std::string(name) + " export overflow");
  return output;
}

LittleEndianWords export_words(mpz_srcptr value) {
  require(mpz_sgn(value) >= 0, "cannot export a negative ABI integer");
  LittleEndianWords words(
      (mpz_sizeinbase(value, 2u) + 31u) / 32u, 0u);
  std::size_t written = 0u;
  mpz_export(words.data(), &written, -1, sizeof(std::uint32_t), 0, 0,
             value);
  if (written == 0u)
    written = 1u;
  words.resize(written);
  return words;
}

LittleEndianWords copy_words(const gm_gpu_words_v2 &source) {
  require(source.struct_size == sizeof(source) &&
              source.abi_version == GM_GPU_ABI_V2 &&
              source.word_count > 0u &&
              source.word_count <= GM_GPU_V2_MAX_CANDIDATE_WORDS,
          "ABI integer header or length is invalid");
  return LittleEndianWords(source.words_le,
                           source.words_le + source.word_count);
}

void import_words(mpz_t destination, const gm_gpu_words_v2 &source) {
  const LittleEndianWords words = copy_words(source);
  mpz_import(destination, words.size(), -1, sizeof(std::uint32_t), 0, 0,
             words.data());
}

void import_hash(mpz_t destination, const gm_gpu_work_id_v2 &work) {
  mpz_import(destination, GM_GPU_V2_HEADER_HASH_WORDS, -1,
             sizeof(std::uint32_t), 0, 0,
             work.header_hash_words_le);
}

std::wstring widen(const char *text) {
  const std::string source(text == nullptr ? "" : text);
  return std::wstring(source.begin(), source.end());
}

void canonical_log2_fixed(mpz_t output, mpz_srcptr source,
                          std::uint32_t accuracy) {
  require(mpz_sgn(source) > 0, "fixed logarithm source is not positive");
  Mpz temporary;
  Mpz normalized;
  mpz_set(normalized.value, source);
  const std::uint64_t integer_log = mpz_sizeinbase(source, 2u) - 1u;
  set_u64(output, integer_log);
  std::uint32_t bits = 0u;
  require(integer_log <=
              static_cast<std::uint64_t>(
                  (std::numeric_limits<mp_bitcnt_t>::max)()) - accuracy,
          "fixed logarithm shift overflow");
  const mp_bitcnt_t shift =
      static_cast<mp_bitcnt_t>(accuracy + integer_log);
  mpz_mul_2exp(output, output, accuracy);
  mpz_mul_2exp(normalized.value, normalized.value, accuracy);
  for (;;) {
    mpz_fdiv_q_2exp(temporary.value, normalized.value, shift);
    while (mpz_cmp_ui(temporary.value, 2u) < 0 && bits <= accuracy) {
      mpz_mul(normalized.value, normalized.value, normalized.value);
      mpz_fdiv_q_2exp(normalized.value, normalized.value, shift);
      mpz_fdiv_q_2exp(temporary.value, normalized.value, shift);
      ++bits;
    }
    if (bits > accuracy)
      break;
    mpz_set_ui(temporary.value, 1u);
    mpz_mul_2exp(temporary.value, temporary.value, accuracy - bits);
    mpz_add(output, output, temporary.value);
    mpz_fdiv_q_2exp(normalized.value, normalized.value, 1u);
  }
}

std::uint32_t conservative_gap_threshold(mpz_srcptr minimum_start,
                                         std::uint64_t target_q48) {
  Mpz logarithm;
  Mpz encoded_target;
  Mpz divisor;
  canonical_log2_fixed(logarithm.value, minimum_start, 64u);
  set_u64(encoded_target.value, target_q48);
  require(mpz_set_str(divisor.value,
                      "171547652b82fe1777d0ffda0d23a", 16) == 0,
          "Gapcoin log2(e) constant rejected");
  mpz_mul(logarithm.value, logarithm.value, encoded_target.value);
  mpz_fdiv_q(logarithm.value, logarithm.value, divisor.value);
  const std::uint64_t exact =
      get_u64(logarithm.value, "Gapcoin target size");
  const std::uint64_t conservative = exact > 2u ? exact - 2u : 0u;
  require(conservative <= (std::numeric_limits<std::uint32_t>::max)(),
          "conservative gap threshold exceeds uint32");
  return static_cast<std::uint32_t>(conservative);
}

std::uint32_t load_le32(const unsigned char *source) {
  return static_cast<std::uint32_t>(source[0]) |
      (static_cast<std::uint32_t>(source[1]) << 8u) |
      (static_cast<std::uint32_t>(source[2]) << 16u) |
      (static_cast<std::uint32_t>(source[3]) << 24u);
}

std::uint32_t frontier_word(const gm_gpu_result_v2 &result,
                            std::uint32_t index) {
  require(index < result.blocker_count &&
              index < GM_GPU_V2_MAX_CRT_FRONTIER_ROW_WORDS,
          "frontier bitmap word is outside terminal storage");
  const unsigned char *const source =
      reinterpret_cast<const unsigned char *>(&result.blockers[0]) +
      static_cast<std::size_t>(index) * sizeof(std::uint32_t);
  return load_le32(source);
}

std::uint32_t compact_word(const gm_gpu_result_v2 &result,
                           std::uint32_t index) {
  require(index < result.blocker_count,
          "row-decision word is outside terminal storage");
  const unsigned char *const source =
      reinterpret_cast<const unsigned char *>(&result.candidates[0]) +
      static_cast<std::size_t>(index) * sizeof(std::uint32_t);
  return load_le32(source);
}

std::uint64_t mix_words(std::uint64_t digest,
                        const LittleEndianWords &words) {
  for (const std::uint32_t word : words) {
    for (unsigned byte = 0u; byte < 4u; ++byte) {
      digest ^= (word >> (byte * 8u)) & UINT64_C(0xff);
      digest *= kFnvPrime;
    }
  }
  return digest;
}

struct GoldCandidate {
  std::uint64_t hazard_index = 0u;
  std::uint32_t candidate_offset = 0u;
  LittleEndianWords candidate;
  LittleEndianWords adder;
};

struct GoldLegacyCandidate {
  std::uint64_t hazard_index = 0u;
  LittleEndianWords candidate;
  LittleEndianWords adder;
};

struct Gold {
  std::uint32_t conservative_threshold = 0u;
  std::uint64_t tested_odd_moduli = 0u;
  std::uint64_t exact_primes = 0u;
  std::vector<std::uint32_t> empty_row_words;
  std::vector<GoldCandidate> frontier;
  std::vector<GoldLegacyCandidate> legacy;
};

Gold exhaustive_gmp_gold(const gm_gpu_job_v2 &job) {
  const std::uint32_t rows = GM_GPU_CRT_GEOMETRY_DECODE_ROW_COUNT(
      job.crt_geometry.geometry_flags);
  require(rows == kRows, "gold received unexpected row count");
  Gold gold;
  gold.empty_row_words.assign(
      (rows + GM_GPU_V2_CRT_ROW_DECISION_BITS_PER_WORD - 1u) /
          GM_GPU_V2_CRT_ROW_DECISION_BITS_PER_WORD,
      0u);

  Mpz base;
  Mpz step;
  Mpz shifted_hash;
  Mpz pipeline_base;
  Mpz hazard;
  Mpz row;
  Mpz candidate;
  Mpz endpoint;
  Mpz adder;
  import_words(base.value, job.base);
  import_words(step.value, job.step);
  import_hash(shifted_hash.value, job.work);
  mpz_mul_2exp(shifted_hash.value, shifted_hash.value, job.work.shift);
  mpz_set(pipeline_base.value, base.value);
  mpz_add_ui(pipeline_base.value, pipeline_base.value,
             job.crt_geometry.scan_begin);
  gold.conservative_threshold = conservative_gap_threshold(
      pipeline_base.value,
      job.search_target_q48 == 0u
          ? job.work.exact_target
          : job.search_target_q48);
  require(gold.conservative_threshold > 2u,
          "replay target did not produce a discriminating gap threshold");

  for (std::uint32_t local_row = 0u; local_row < rows; ++local_row) {
    const std::uint64_t absolute_hazard =
        job.crt_geometry.hazard_index + local_row;
    set_u64(hazard.value, absolute_hazard);
    mpz_mul(row.value, hazard.value, step.value);
    mpz_add(row.value, row.value, base.value);
    require(mpz_even_p(row.value) != 0,
            "real CRT row origin is not even");
    bool exact_nonempty = false;
    for (std::uint32_t offset = job.crt_geometry.scan_begin;
         offset < job.crt_geometry.scan_end; ++offset) {
      mpz_set(candidate.value, row.value);
      mpz_add_ui(candidate.value, candidate.value, offset);
      if (mpz_even_p(candidate.value) != 0)
        continue;
      ++gold.tested_odd_moduli;
      if (mpz_probab_prime_p(candidate.value, 25) == 0)
        continue;
      exact_nonempty = true;
      ++gold.exact_primes;
      mpz_nextprime(endpoint.value, candidate.value);
      mpz_sub(endpoint.value, endpoint.value, candidate.value);
      if (mpz_cmp_ui(endpoint.value, gold.conservative_threshold) < 0)
        continue;
      mpz_sub(adder.value, candidate.value, shifted_hash.value);
      require(mpz_sgn(adder.value) >= 0 &&
                  mpz_sizeinbase(adder.value, 2u) <= job.work.shift,
              "gold frontier adder escaped the work interval");
      GoldCandidate output;
      output.hazard_index = absolute_hazard;
      output.candidate_offset = offset;
      output.candidate = export_words(candidate.value);
      output.adder = export_words(adder.value);
      gold.frontier.push_back(std::move(output));
    }
    if (exact_nonempty)
      continue;
    gold.empty_row_words[local_row / 32u] |=
        UINT32_C(1) << (local_row % 32u);
#if __GNU_MP_VERSION > 6 || \
    (__GNU_MP_VERSION == 6 && __GNU_MP_VERSION_MINOR >= 3)
    require(mpz_prevprime(candidate.value, row.value) != 0,
            "GMP could not reconstruct the strict historical predecessor");
#else
#error "frontier production replay requires GMP 6.3 or newer"
#endif
    require(mpz_probab_prime_p(candidate.value, 25) > 0,
            "historical predecessor failed the canonical GMP gate");
    mpz_sub(adder.value, candidate.value, shifted_hash.value);
    require(mpz_sgn(adder.value) >= 0 &&
                mpz_sizeinbase(adder.value, 2u) <= job.work.shift,
            "historical predecessor adder escaped the work interval");
    GoldLegacyCandidate output;
    output.hazard_index = absolute_hazard;
    output.candidate = export_words(candidate.value);
    output.adder = export_words(adder.value);
    gold.legacy.push_back(std::move(output));
  }

  require(std::is_sorted(
              gold.frontier.begin(), gold.frontier.end(),
              [](const GoldCandidate &left, const GoldCandidate &right) {
                return std::make_pair(left.hazard_index,
                                      left.candidate_offset) <
                    std::make_pair(right.hazard_index,
                                   right.candidate_offset);
              }),
          "exhaustive GMP gold is not ordered");
  return gold;
}

std::string copy_context_error(const gm_gpu_api_v2 *api,
                               gm_gpu_context_handle_v2 context) {
  if (api == nullptr || api->copy_last_error == nullptr)
    return "last-error API unavailable";
  char message[1024] = {};
  std::uint32_t bytes = 0u;
  const std::int32_t status = api->copy_last_error(
      context, message, sizeof(message), &bytes);
  if (status != GM_GPU_OK)
    return "last-error copy status=" + std::to_string(status);
  return bytes > 1u ? std::string(message) : std::string("no last error");
}

class NullBackend final : public GpuBackend {
 public:
  void activate_work(GpuWork) override {}
  void cancel_generation(std::uint64_t) override {}
  bool begin_crt_hazard(CrtHazardSeed) override { return false; }
  GpuCrtRoundRequest next_crt_round(std::uint64_t,
                                    std::uint32_t) const override {
    return GpuCrtRoundRequest{};
  }
  BackendDisposition submit_crt_round(GpuCrtRoundResult) override {
    return BackendDisposition::kResumeGpu;
  }
  BackendDisposition submit_crt_candidate(GpuPowCandidate) override {
    return BackendDisposition::kResumeGpu;
  }
  BackendDisposition submit_non_crt_candidate(GpuPowCandidate) override {
    return BackendDisposition::kResumeGpu;
  }
  std::vector<GpuHit> drain_hits() override { return {}; }
  GpuPhysicalCounters counters() const override {
    return GpuPhysicalCounters{};
  }
};

class ContextGuard final {
 public:
  explicit ContextGuard(const gm_gpu_api_v2 *api) : api_(api) {}
  ~ContextGuard() {
    if (handle_ != nullptr && api_ != nullptr && api_->destroy_context != nullptr)
      api_->destroy_context(handle_);
  }
  gm_gpu_context_handle_v2 *output() { return &handle_; }
  gm_gpu_context_handle_v2 get() const { return handle_; }
  void close_checked() {
    require(handle_ != nullptr, "CUDA replay context is not open");
    const std::int32_t status = api_->destroy_context(handle_);
    require(status == GM_GPU_OK,
            "production CUDA DLL refused replay teardown, status=" +
                std::to_string(status));
    handle_ = nullptr;
  }

 private:
  const gm_gpu_api_v2 *api_;
  gm_gpu_context_handle_v2 handle_ = nullptr;
};

struct StreamOutcome {
  std::vector<gm_gpu_result_v2> chunks;
  GpuCrtRowBatchResult completed;
  double wall_seconds = 0.0;
};

StreamOutcome submit_and_consume(
    const gm_gpu_api_v2 *api,
    gm_gpu_context_handle_v2 context,
    const gm_gpu_job_v2 &job,
    GpuResultAdapter *adapter,
    bool frontier) {
  require(api != nullptr && adapter != nullptr,
          "stream runner received a null API or adapter");
  const std::uint32_t row_count =
      GM_GPU_CRT_GEOMETRY_DECODE_ROW_COUNT(job.crt_geometry.geometry_flags);
  const std::uint32_t expected_decision_words =
      (row_count + GM_GPU_V2_CRT_ROW_DECISION_BITS_PER_WORD - 1u) /
      GM_GPU_V2_CRT_ROW_DECISION_BITS_PER_WORD;
  adapter->register_submitted_job(job);
  std::cerr << "phase=job_registered rows=" << row_count << std::endl;
  const auto started = std::chrono::steady_clock::now();
  const std::int32_t submit = api->submit_job(context, &job);
  std::cerr << "phase=job_submitted status=" << submit << std::endl;
  require(submit == GM_GPU_OK,
          "production CUDA submit failed, status=" +
              std::to_string(submit) + " error=" +
              copy_context_error(api, context));

  StreamOutcome output;
  const auto deadline = started + std::chrono::minutes(5);
  bool terminal = false;
  while (!terminal) {
    require(std::chrono::steady_clock::now() < deadline,
            "production CUDA result stream timed out");
    gm_gpu_result_v2 result;
    init_abi(&result);
    const std::int32_t status = api->poll_result(context, &result);
    if (status == GM_GPU_E_NO_RESULT) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
      continue;
    }
    require(status == GM_GPU_OK,
            "production CUDA poll failed, status=" +
                std::to_string(status) + " error=" +
              copy_context_error(api, context));
    std::cerr << "phase=result_polled sequence=" << output.chunks.size()
              << " blockers=" << result.blocker_count << std::endl;
    const std::uint32_t expected_sequence =
        static_cast<std::uint32_t>(output.chunks.size());
    require(result.struct_size == sizeof(result) &&
                result.abi_version == GM_GPU_ABI_V2 &&
                result.work.generation == job.work.generation &&
                result.work.device_index == job.work.device_index &&
                result.client_round_id == job.client_round_id &&
                result.hazard_index == job.crt_geometry.hazard_index &&
                result.chunk_sequence == expected_sequence &&
                result.scan_begin == job.crt_geometry.scan_begin &&
                result.tested_end == job.crt_geometry.scan_end &&
                result.resume_cursor == job.crt_geometry.scan_end &&
                result.backend_status == GM_GPU_OK,
            "production CUDA result envelope drifted");

    const bool more =
        (result.result_flags & GM_GPU_RESULT_FLAG_MORE) != 0u;
    terminal =
        (result.result_flags & GM_GPU_RESULT_FLAG_TERMINAL) != 0u;
    require(more != terminal,
            "CUDA chunk must carry exactly one of MORE or TERMINAL");
    if (frontier) {
      const std::uint32_t expected_marker =
          GM_GPU_RESULT_FLAG_CRT_FRONTIER_CANDIDATES;
      require((result.result_flags & expected_marker) != 0u,
              "frontier marker did not repeat on every successful chunk");
      if (more) {
        require(result.result_kind == GM_GPU_RESULT_OBSERVATIONS &&
                    result.result_flags ==
                        (expected_marker | GM_GPU_RESULT_FLAG_MORE |
                         GM_GPU_RESULT_FLAG_OUTPUT_FULL) &&
                    result.candidate_count ==
                        GM_GPU_V2_MAX_RECORDS_PER_RESULT &&
                    result.blocker_count == 0u,
                "frontier MORE chunk violated full-payload invariants");
      } else {
        require(result.result_kind == GM_GPU_RESULT_ROUND_COMPLETE &&
                    result.result_flags ==
                        (expected_marker | GM_GPU_RESULT_FLAG_TERMINAL) &&
                    result.candidate_count <=
                        GM_GPU_V2_MAX_RECORDS_PER_RESULT &&
                    result.blocker_count == expected_decision_words,
                "frontier terminal chunk violated transaction invariants");
      }
    } else {
      require(terminal && !more &&
                  result.result_kind == GM_GPU_RESULT_ROUND_COMPLETE &&
                  result.result_flags ==
                      (GM_GPU_RESULT_FLAG_CRT_EMPTY_ROW_DECISIONS |
                       GM_GPU_RESULT_FLAG_TERMINAL) &&
                  result.candidate_count == 0u &&
                  result.blocker_count == expected_decision_words,
              "flag-OFF row-decision result violated its terminal contract");
    }

    output.chunks.push_back(result);
    const GpuResultDisposition disposition = adapter->consume_result(result);
    std::cerr << "phase=result_consumed terminal=" << (terminal ? 1 : 0)
              << std::endl;
    if (!terminal) {
      require(disposition == GpuResultDisposition::kChunkBuffered &&
                  !adapter->has_completed_crt_row_batch(),
              "host adapter published a frontier prefix before terminal");
    } else {
      require(disposition == GpuResultDisposition::kCrtRowBatchReady &&
                  adapter->has_completed_crt_row_batch(),
              "host adapter did not atomically publish the terminal stream");
    }
  }
  output.wall_seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - started).count();
  output.completed = adapter->take_completed_crt_row_batch();
  std::cerr << "phase=batch_taken" << std::endl;
  gm_gpu_result_v2 trailing;
  init_abi(&trailing);
  require(api->poll_result(context, &trailing) == GM_GPU_E_NO_RESULT,
          "production CUDA stream returned data after terminal");
  return output;
}

void validate_off(const StreamOutcome &off, const Gold &gold) {
  require(off.chunks.size() == 1u &&
              off.completed.empty_row_decisions_authenticated &&
              !off.completed.frontier_candidates_authenticated &&
              off.completed.frontier_candidates.empty() &&
              off.completed.blockers.empty() &&
              off.completed.empty_row_words == gold.empty_row_words,
          "flag-OFF exact row bitmap differs from exhaustive GMP gold");
  require(compact_word(off.chunks.front(), 0u) ==
              gold.empty_row_words.front(),
          "flag-OFF raw terminal bitmap differs from host adapter output");
}

std::uint64_t validate_on(const StreamOutcome &on, const Gold &gold,
                          bool require_split_transaction) {
  require(!require_split_transaction || on.chunks.size() >= 2u,
          "dense frontier replay did not exercise a split result transaction");
  require(on.completed.frontier_candidates_authenticated &&
              !on.completed.empty_row_decisions_authenticated &&
              !on.completed.gmp630_prp_validated &&
              on.completed.blockers.empty() &&
              on.completed.empty_row_words == gold.empty_row_words &&
              on.completed.frontier_candidates.size() ==
                  gold.frontier.size(),
          "frontier host output cardinality or terminal bitmap differs from gold");

  std::vector<const gm_gpu_candidate_record_v2 *> raw_records;
  for (const gm_gpu_result_v2 &chunk : on.chunks) {
    for (std::uint32_t index = 0u; index < chunk.candidate_count; ++index)
      raw_records.push_back(&chunk.candidates[index]);
  }
  require(raw_records.size() == gold.frontier.size(),
          "raw frontier record count differs from exhaustive GMP gold");
  const gm_gpu_result_v2 &terminal = on.chunks.back();
  require(frontier_word(terminal, 0u) == gold.empty_row_words.front(),
          "raw frontier terminal bitmap differs from exhaustive GMP gold");

  std::uint64_t digest = kFnvOffset;
  for (std::size_t index = 0u; index < gold.frontier.size(); ++index) {
    const GoldCandidate &expected = gold.frontier[index];
    const gm_gpu_candidate_record_v2 &raw = *raw_records[index];
    const auto &adapted = on.completed.frontier_candidates[index];
    require(raw.struct_size == sizeof(raw) &&
                raw.abi_version == GM_GPU_ABI_V2 &&
                raw.generation == kGeneration &&
                raw.device_index == on.completed.device_index &&
                raw.mode == GM_GPU_MODE_CRT &&
                raw.shift == 512u && raw.nonce == kNonce &&
                raw.client_round_id == kOnRound &&
                raw.candidate_index == index &&
                raw.hazard_index == expected.hazard_index &&
                raw.candidate_offset == expected.candidate_offset &&
                copy_words(raw.candidate) == expected.candidate &&
                copy_words(raw.adder) == expected.adder,
            "raw frontier record differs from exhaustive GMP gold");
    require(adapted.hazard_index == expected.hazard_index &&
                adapted.candidate_offset == expected.candidate_offset &&
                adapted.candidate.generation == kGeneration &&
                adapted.candidate.device_index == on.completed.device_index &&
                adapted.candidate.nonce == kNonce &&
                adapted.candidate.adder == expected.adder,
            "host-adapted frontier record differs from exhaustive GMP gold");
    digest ^= expected.hazard_index;
    digest *= kFnvPrime;
    digest ^= expected.candidate_offset;
    digest *= kFnvPrime;
    digest = mix_words(digest, expected.candidate);
    digest = mix_words(digest, expected.adder);
  }
  for (const GoldLegacyCandidate &legacy : gold.legacy) {
    digest ^= legacy.hazard_index;
    digest *= kFnvPrime;
    digest = mix_words(digest, legacy.candidate);
    digest = mix_words(digest, legacy.adder);
  }
  return digest;
}

GpuWork make_work(std::uint32_t device_index,
                  std::uint64_t search_target_q48) {
  GpuWork work;
  work.generation = kGeneration;
  work.device_index = device_index;
  work.mode = GpuMiningMode::kGpuCrt;
  work.shift = 512u;
  work.target = kNetworkTarget;
  work.search_target_q48 = search_target_q48;
  work.nonce = kNonce;
  std::copy(kHashWords, kHashWords + 8u,
            work.header_hash_words_le.begin());
  return work;
}

GpuCrtJobRequest make_request(std::uint64_t round,
                              bool frontier,
                              std::uint32_t rows,
                              mpz_srcptr primorial,
                              mpz_srcptr offset) {
  GpuCrtJobRequest request;
  request.client_round_id = round;
  require(rows != 0u &&
              rows <= UINT32_MAX / (kScanEnd - kScanBegin),
          "diagnostic row count exceeds the candidate budget");
  request.candidate_budget = rows * (kScanEnd - kScanBegin);
  request.row_count = rows;
  request.row_batch = true;
  request.round.generation = kGeneration;
  request.round.hazard_index = kWinningRow;
  request.round.scan_begin = kScanBegin;
  request.round.scan_end = kScanEnd;
  request.crt_modulus = export_words(primorial);
  request.crt_offset = export_words(offset);
  request.accept_crt_empty_row_decisions = !frontier;
  request.accept_crt_frontier_candidates = frontier;
  request.cancellable = false;
  return request;
}

}  // namespace

int main(int argc, char **argv) {
  try {
    require(argc >= 4 && ((argc - 2) % 2) == 0,
            "usage: gpu-crt-frontier-production-abi-replay.exe "
            "<production-cuda.dll> --device N "
            "[--search-target-q48 N]");
    std::uint32_t device_index = UINT32_MAX;
    std::uint64_t search_target_q48 = kDefaultReplaySearchTarget;
    std::uint32_t replay_rows = kRows;
    bool diagnostic_only = false;
    bool device_seen = false;
    bool target_seen = false;
    for (int argument = 2; argument < argc; argument += 2) {
      char *end = nullptr;
      const unsigned long long parsed =
          std::strtoull(argv[argument + 1], &end, 10);
      require(end != argv[argument + 1] && end != nullptr && *end == '\0',
              "replay option must be an unsigned integer");
      const std::string option(argv[argument]);
      if (option == "--device") {
        require(!device_seen &&
                    parsed <= (std::numeric_limits<std::uint32_t>::max)(),
                "--device must appear once and fit uint32");
        device_seen = true;
        device_index = static_cast<std::uint32_t>(parsed);
      } else if (option == "--search-target-q48") {
        require(!target_seen && parsed > 0u,
                "--search-target-q48 must appear once and be positive");
        target_seen = true;
        search_target_q48 = static_cast<std::uint64_t>(parsed);
      } else if (option == "--rows") {
        require(parsed > 0u && parsed <= UINT32_MAX,
                "--rows must be positive and fit uint32");
        replay_rows = static_cast<std::uint32_t>(parsed);
      } else if (option == "--diagnostic-only") {
        require(parsed <= 1u,
                "--diagnostic-only must be 0 or 1");
        diagnostic_only = parsed != 0u;
      } else {
        throw std::runtime_error("unknown replay option: " + option);
      }
    }
    require(device_seen, "--device is required");

    Mpz primorial;
    Mpz offset;
    Mpz shifted;
    Mpz quotient;
    Mpz base;
    Mpz frozen_row;
    Mpz reconstructed_row;
    set_decimal(primorial.value, kPrimorial, "primorial");
    set_decimal(offset.value, kCrtOffset, "CRT offset");
    set_decimal(frozen_row.value, kCanonicalRow, "canonical row");
    mpz_import(shifted.value, 8u, -1, sizeof(std::uint32_t), 0, 0,
               kHashWords);
    require(mpz_sizeinbase(shifted.value, 2u) == 256u,
            "frozen work hash is not 256 bits");
    mpz_mul_2exp(shifted.value, shifted.value, 512u);
    mpz_fdiv_q(quotient.value, shifted.value, primorial.value);
    mpz_add_ui(quotient.value, quotient.value, 1u);
    mpz_mul(base.value, quotient.value, primorial.value);
    mpz_add(base.value, base.value, offset.value);
    mpz_set(reconstructed_row.value, base.value);
    mpz_addmul_ui(reconstructed_row.value, primorial.value, kWinningRow);
    require(mpz_cmp(reconstructed_row.value, frozen_row.value) == 0,
            "frozen CRT geometry no longer reconstructs row 2440");

    const GpuWork work = make_work(device_index, search_target_q48);
    GpuCrtJobRequest off_request =
        make_request(kOffRound, false, replay_rows,
                     primorial.value, offset.value);
    GpuCrtJobRequest on_request =
        make_request(kOnRound, true, replay_rows,
                     primorial.value, offset.value);
    if (diagnostic_only) {
      off_request.round.hazard_index = 0u;
      on_request.round.hazard_index = 0u;
    }
    off_request.round.device_index = device_index;
    on_request.round.device_index = device_index;
    const gm_gpu_job_v2 off_job = build_gpu_crt_job(work, off_request);
    const gm_gpu_job_v2 on_job = build_gpu_crt_job(work, on_request);
    Gold gold;
    if (!diagnostic_only)
      gold = exhaustive_gmp_gold(on_job);
    const bool require_split_transaction =
        search_target_q48 == kDefaultReplaySearchTarget;
    require(diagnostic_only || !require_split_transaction ||
                gold.frontier.size() > GM_GPU_V2_MAX_RECORDS_PER_RESULT,
            "default dense replay target did not force a split frontier stream");
    require(diagnostic_only || (!gold.legacy.empty() &&
                gold.empty_row_words.size() == 1u &&
                (gold.empty_row_words.front() & UINT32_C(1)) != 0u),
            "frozen exact empty first-row identity drifted");

    const std::uint64_t capabilities =
        GM_GPU_CAP_EXECUTOR | GM_GPU_CAP_COUNTERS |
        GM_GPU_CAP_GPU_CRT | GM_GPU_CAP_GPU_CRT_ROW_BATCH |
        GM_GPU_CAP_GPU_CRT_EMPTY_ROW_DECISIONS |
        GM_GPU_CAP_CRT_FRONTIER_CANDIDATE_RESULTS |
        GM_GPU_CAP_SEARCH_TARGET_Q48;
    GpuExecutorLoader loader;
    std::string error;
    require(loader.load(widen(argv[1]), capabilities, false, &error),
            error.empty() ? "production CUDA DLL did not load" : error);
    const gm_gpu_api_v2 *api = loader.api();
    require(api != nullptr, "production CUDA DLL returned no ABI-v2 API");

    gm_gpu_device_info_v2 device;
    init_abi(&device);
    require(api->enumerate_devices(device_index, &device) == GM_GPU_OK &&
                device.device_index == device_index &&
                device.cuda_ordinal == device_index &&
                (device.capabilities & capabilities) == capabilities,
            "selected production CUDA device did not enumerate with required capabilities");

    gm_gpu_context_create_v2 create;
    init_abi(&create);
    create.device_index = device_index;
    create.requested_mode = GM_GPU_MODE_CRT;
    create.required_capabilities = capabilities;
    create.maximum_inflight_jobs = 1u;
    ContextGuard context(api);
    const std::int32_t create_status =
        api->create_context(&create, context.output());
    require(create_status == GM_GPU_OK,
            "production CUDA context creation failed, status=" +
                std::to_string(create_status));

    NullBackend backend;
    GpuPipelineBridge bridge(&backend);
    GpuResultAdapter adapter(&bridge, false, false);
    adapter.activate_work(work, false);

    if (diagnostic_only) {
      const StreamOutcome diagnostic = submit_and_consume(
          api, context.get(), off_job, &adapter, false);
      gm_gpu_counters_v2 counters;
      init_abi(&counters);
      require(api->get_counters(context.get(), &counters) == GM_GPU_OK,
              "diagnostic counter read failed: " +
                  copy_context_error(api, context.get()));
      context.close_checked();
      std::cout << "status=DIAGNOSTIC_PASS"
                << " device_index=" << device_index
                << " device_name=\"" << device.device_name << "\""
                << " rows=" << replay_rows
                << " chunks=" << diagnostic.chunks.size()
                << " jobs=" << counters.jobs_submitted
                << " ranges=" << counters.crt_ranges_completed
                << " backend_errors=" << counters.backend_errors
                << " miner_e2e_claim=0\n";
      return 0;
    }

    const StreamOutcome off = submit_and_consume(
        api, context.get(), off_job, &adapter, false);
    validate_off(off, gold);
    const StreamOutcome on = submit_and_consume(
        api, context.get(), on_job, &adapter, true);
    const std::uint64_t output_digest = validate_on(
        on, gold, require_split_transaction);

    gm_gpu_counters_v2 counters;
    init_abi(&counters);
    require(api->get_counters(context.get(), &counters) == GM_GPU_OK &&
                counters.jobs_submitted == 2u &&
                counters.crt_hazards_dispatched == 2u * kRows &&
                counters.crt_ranges_completed == 2u * kRows &&
                counters.backend_errors == 0u &&
                counters.candidate_records_emitted == gold.frontier.size() &&
                counters.terminal_results_emitted == 2u,
            "production CUDA counters do not conserve the OFF/ON replay");

    context.close_checked();
    std::cout << "status=EXACT_PASS"
              << " device_index=" << device_index
              << " cuda_ordinal=" << device.cuda_ordinal
              << " device_name=\"" << device.device_name << "\""
              << " rows=" << kRows
              << " scan_begin=" << kScanBegin
              << " scan_end=" << kScanEnd
              << " search_target_q48=" << search_target_q48
              << " conservative_threshold="
              << gold.conservative_threshold
              << " gmp_moduli=" << gold.tested_odd_moduli
              << " gmp_primes=" << gold.exact_primes
              << " frontier_candidates=" << gold.frontier.size()
              << " legacy_candidates=" << gold.legacy.size()
              << " off_chunks=" << off.chunks.size()
              << " on_chunks=" << on.chunks.size()
              << " split_required="
              << (require_split_transaction ? 1 : 0)
              << " off_seconds=" << off.wall_seconds
              << " on_seconds=" << on.wall_seconds
              << " output_fnv64=" << output_digest
              << " terminal_atomicity=PASS"
              << " exact_empty_bitmap=PASS"
              << " candidate_order=PASS"
              << " gmp_gold=PASS"
              << " default_off=PASS"
              << " miner_e2e_claim=0\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "status=FAIL error=" << error.what() << '\n';
    return 1;
  }
}

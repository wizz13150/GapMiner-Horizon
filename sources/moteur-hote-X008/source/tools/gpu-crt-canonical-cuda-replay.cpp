#include "../src/gpu/plugin/v2/GpuExecutorLoader.h"
#include "../src/gpu/plugin/v2/GpuJobBuilder.h"

#include <gmp.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using gapminer::gpu::GpuMiningMode;
using gapminer::gpu::GpuWork;
using gapminer::gpu::LittleEndianWords;
using gapminer::gpu::plugin::v2::GpuCrtJobRequest;
using gapminer::gpu::plugin::v2::GpuExecutorLoader;
using gapminer::gpu::plugin::v2::build_gpu_crt_job;

const char kPrimorial[] =
    "4537256214929832278320159810864229603125529382310666386381981807541745792186181037160896178046321340395764004807452678699031415026934730229082521540090";
const char kCrtOffset[] =
    "1875887105388069727102807378323960833605233627723301608833057066344822268455813619811410296880504231616067621752626649177623607359432552257732935422260";
const char kCanonicalRow[] =
    "1376308976837530464587073788665080065994016834650061562069080947091344379564327409220029141560111550986107820068449905776363503071397440163668490040495220843597126580925426309607711984683760046883438410419603573676950032091202305810";

constexpr std::uint64_t kTarget = UINT64_C(5881689389564030);
constexpr std::uint64_t kWinningRow = UINT64_C(2440);
constexpr std::uint32_t kReplayRows = 2u;
constexpr std::uint32_t kDefaultPerformanceRows = 512u;
constexpr std::uint32_t kNonce = 380u;
constexpr std::uint32_t kScanBegin = 1u;
constexpr std::uint32_t kScanEnd = 11319u;
constexpr std::uint32_t kExpectedEmptyRowCudaTests = 254u;
constexpr std::uint32_t kExpectedSecondRowFirstPositive = 183u;

const std::uint32_t kHashWords[8] = {
    UINT32_C(0x892264df), UINT32_C(0xe4c2c259),
    UINT32_C(0x453ca22d), UINT32_C(0xb3b81997),
    UINT32_C(0xd0e19bc6), UINT32_C(0x8032638f),
    UINT32_C(0xb61c1d47), UINT32_C(0xe2f1bc39)};

void require(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error(message);
}

void set_decimal(mpz_t value, const char *text, const char *name) {
  if (mpz_set_str(value, text, 10) != 0)
    throw std::runtime_error(std::string("invalid frozen ") + name);
}

LittleEndianWords export_words(mpz_srcptr value) {
  LittleEndianWords words((mpz_sizeinbase(value, 2) + 31u) / 32u, 0u);
  std::size_t written = 0u;
  mpz_export(words.data(), &written, -1, sizeof(std::uint32_t), 0, 0,
             value);
  if (written == 0u)
    written = 1u;
  words.resize(written);
  return words;
}

template <typename T>
void init_abi(T *value) {
  std::memset(value, 0, sizeof(*value));
  value->struct_size = sizeof(*value);
  value->abi_version = GM_GPU_ABI_V2;
}

std::wstring widen(const char *text) {
  const std::string source(text == nullptr ? "" : text);
  return std::wstring(source.begin(), source.end());
}

std::vector<std::uint32_t> exhaustive_euler_jacobi_oracle(
    mpz_srcptr row) {
  std::vector<std::uint32_t> positives;
  mpz_t candidate;
  mpz_t exponent;
  mpz_t residue;
  mpz_t expected;
  mpz_t two;
  mpz_inits(candidate, exponent, residue, expected, two, nullptr);
  mpz_set_ui(two, 2u);
  for (std::uint32_t offset = kScanBegin; offset < kScanEnd; ++offset) {
    mpz_set(candidate, row);
    mpz_add_ui(candidate, candidate, offset);
    if (mpz_even_p(candidate) != 0)
      continue;
    mpz_sub_ui(exponent, candidate, 1u);
    mpz_fdiv_q_2exp(exponent, exponent, 1u);
    mpz_powm(residue, two, exponent, candidate);
    const unsigned long modulo_eight = mpz_fdiv_ui(candidate, 8u);
    bool probable = false;
    if (modulo_eight == 1u || modulo_eight == 7u) {
      probable = mpz_cmp_ui(residue, 1u) == 0;
    } else {
      mpz_sub_ui(expected, candidate, 1u);
      probable = mpz_cmp(residue, expected) == 0;
    }
    if (probable)
      positives.push_back(offset);
  }
  mpz_clears(two, expected, residue, exponent, candidate, nullptr);
  return positives;
}

std::string copy_context_error(const gm_gpu_api_v2 *api,
                               gm_gpu_context_handle_v2 context) {
  if (api == nullptr || api->copy_last_error == nullptr)
    return "last-error API unavailable";
  char message[1024] = {};
  std::uint32_t bytes = 0u;
  const int32_t status = api->copy_last_error(
      context, message, sizeof(message), &bytes);
  if (status != GM_GPU_OK)
    return "last-error copy status=" + std::to_string(status);
  return bytes > 1u ? std::string(message) : std::string("no last error");
}

std::uint32_t exact_row_decision_word(const gm_gpu_job_v2 &job) {
  mpz_t base;
  mpz_t step;
  mpz_t row;
  mpz_t hazard;
  mpz_inits(base, step, row, hazard, nullptr);
  mpz_import(base,
             job.base.word_count,
             -1,
             sizeof(std::uint32_t),
             0,
             0,
             job.base.words_le);
  mpz_import(step,
             job.step.word_count,
             -1,
             sizeof(std::uint32_t),
             0,
             0,
             job.step.words_le);
  std::uint32_t word = 0u;
  for (std::uint32_t local_row = 0u;
       local_row < kReplayRows;
       ++local_row) {
    const std::uint64_t hazard_index =
        job.crt_geometry.hazard_index + local_row;
    mpz_import(hazard,
               1u,
               -1,
               sizeof(hazard_index),
               0,
               0,
               &hazard_index);
    mpz_set(row, base);
    mpz_addmul(row, step, hazard);
    if (exhaustive_euler_jacobi_oracle(row).empty())
      word |= UINT32_C(1) << local_row;
  }
  mpz_clears(hazard, row, step, base, nullptr);
  return word;
}

bool exact_row_decision_bit(
    const gm_gpu_job_v2 &job,
    std::uint32_t local_row) {
  require(local_row <
              GM_GPU_CRT_GEOMETRY_DECODE_ROW_COUNT(
                  job.crt_geometry.geometry_flags),
          "oracle local row is outside the submitted batch");
  mpz_t base;
  mpz_t step;
  mpz_t row;
  mpz_t hazard;
  mpz_inits(base, step, row, hazard, nullptr);
  mpz_import(base,
             job.base.word_count,
             -1,
             sizeof(std::uint32_t),
             0,
             0,
             job.base.words_le);
  mpz_import(step,
             job.step.word_count,
             -1,
             sizeof(std::uint32_t),
             0,
             0,
             job.step.words_le);
  const std::uint64_t hazard_index =
      job.crt_geometry.hazard_index + local_row;
  mpz_import(hazard,
             1u,
             -1,
             sizeof(hazard_index),
             0,
             0,
             &hazard_index);
  mpz_set(row, base);
  mpz_addmul(row, step, hazard);
  const bool empty = exhaustive_euler_jacobi_oracle(row).empty();
  mpz_clears(hazard, row, step, base, nullptr);
  return empty;
}

gm_gpu_result_v2 poll_terminal_result(
    const gm_gpu_api_v2 *api,
    gm_gpu_context_handle_v2 context,
    const char *name) {
  gm_gpu_result_v2 result;
  int32_t poll_status = GM_GPU_E_NO_RESULT;
  for (unsigned attempt = 0u; attempt < 1000u; ++attempt) {
    init_abi(&result);
    poll_status = api->poll_result(context, &result);
    if (poll_status != GM_GPU_E_NO_RESULT)
      break;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  require(poll_status == GM_GPU_OK,
          std::string(name) +
              " CUDA result was not returned, status=" +
              std::to_string(poll_status));
  return result;
}

class ContextGuard {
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
    const int32_t status = api_->destroy_context(handle_);
    require(status == GM_GPU_OK,
            "production CUDA DLL refused to destroy replay context, status=" +
                std::to_string(status));
    handle_ = nullptr;
  }

 private:
  const gm_gpu_api_v2 *api_;
  gm_gpu_context_handle_v2 handle_ = nullptr;
};

}  // namespace

int main(int argc, char **argv) {
  try {
    std::uint32_t performance_repeats = 0u;
    std::uint32_t performance_rows = kDefaultPerformanceRows;
    std::uint32_t performance_origin_stride = 0u;
    std::uint32_t performance_sparse_macro = 0u;
    std::uint32_t macro_warmup_repeats = 0u;
    std::uint32_t macro_oracle_repeats = 0u;
    std::uint32_t macro_origin_cycle_repeats = 0u;
    bool macro_only = false;
    bool performance_repeats_seen = false;
    bool performance_rows_seen = false;
    bool performance_origin_stride_seen = false;
    bool performance_sparse_macro_seen = false;
    bool macro_warmup_repeats_seen = false;
    bool macro_oracle_repeats_seen = false;
    bool macro_origin_cycle_repeats_seen = false;
    bool macro_only_seen = false;
    require(argc >= 2 && ((argc - 2) % 2) == 0,
            "usage: gpu-crt-canonical-cuda-replay.exe "
            "<production-cuda.dll> [--perf-repeats N] [--perf-rows N] "
            "[--perf-origin-stride N] [--perf-sparse-macro 0|1] "
            "[--macro-warmup-repeats N] [--macro-oracle-repeats N] "
            "[--macro-origin-cycle-repeats N] "
            "[--macro-only 0|1]");
    for (int argument = 2; argument < argc; argument += 2) {
      char *end = nullptr;
      const unsigned long parsed =
          std::strtoul(argv[argument + 1], &end, 10);
      require(end != argv[argument + 1] && end != nullptr && *end == '\0',
              "performance option must be an unsigned integer");
      const std::string option(argv[argument]);
      if (option == "--perf-repeats") {
        require(!performance_repeats_seen &&
                    parsed >= 1u && parsed <= 10000u,
                "--perf-repeats must appear once and be in [1,10000]");
        performance_repeats_seen = true;
        performance_repeats = static_cast<std::uint32_t>(parsed);
      } else if (option == "--perf-rows") {
        require(!performance_rows_seen && parsed >= 8u &&
                    parsed <= GM_GPU_V2_MAX_CRT_ROWS_PER_BATCH,
                "--perf-rows must appear once and be in [8,65535]");
        performance_rows_seen = true;
        performance_rows = static_cast<std::uint32_t>(parsed);
      } else if (option == "--perf-origin-stride") {
        require(!performance_origin_stride_seen && parsed <= 65535u,
                "--perf-origin-stride must appear once and be in [0,65535]");
        performance_origin_stride_seen = true;
        performance_origin_stride = static_cast<std::uint32_t>(parsed);
      } else if (option == "--perf-sparse-macro") {
        require(!performance_sparse_macro_seen && parsed <= 1u,
                "--perf-sparse-macro must appear once and be 0 or 1");
        performance_sparse_macro_seen = true;
        performance_sparse_macro = static_cast<std::uint32_t>(parsed);
      } else if (option == "--macro-warmup-repeats") {
        require(!macro_warmup_repeats_seen && parsed <= 10000u,
                "--macro-warmup-repeats must appear once and be in [0,10000]");
        macro_warmup_repeats_seen = true;
        macro_warmup_repeats = static_cast<std::uint32_t>(parsed);
      } else if (option == "--macro-oracle-repeats") {
        require(!macro_oracle_repeats_seen && parsed <= 10000u,
                "--macro-oracle-repeats must appear once and be in [0,10000]");
        macro_oracle_repeats_seen = true;
        macro_oracle_repeats = static_cast<std::uint32_t>(parsed);
      } else if (option == "--macro-origin-cycle-repeats") {
        require(!macro_origin_cycle_repeats_seen && parsed <= 10000u,
                "--macro-origin-cycle-repeats must appear once and be in [0,10000]");
        macro_origin_cycle_repeats_seen = true;
        macro_origin_cycle_repeats = static_cast<std::uint32_t>(parsed);
      } else if (option == "--macro-only") {
        require(!macro_only_seen && parsed <= 1u,
                "--macro-only must appear once and be 0 or 1");
        macro_only_seen = true;
        macro_only = parsed == 1u;
      } else {
        throw std::runtime_error("unknown performance option: " + option);
      }
    }
    require(!performance_rows_seen || performance_repeats_seen,
            "--perf-rows requires --perf-repeats");
    require(!performance_origin_stride_seen || performance_repeats_seen,
            "--perf-origin-stride requires --perf-repeats");
    require(!performance_sparse_macro_seen || performance_repeats_seen,
            "--perf-sparse-macro requires --perf-repeats");
    require(!macro_warmup_repeats_seen || macro_only,
            "--macro-warmup-repeats requires --macro-only 1");
    require(!macro_oracle_repeats_seen || macro_only,
            "--macro-oracle-repeats requires --macro-only 1");
    require(!macro_origin_cycle_repeats_seen || macro_only,
            "--macro-origin-cycle-repeats requires --macro-only 1");
    require(!macro_only ||
                (performance_repeats_seen && performance_rows_seen &&
                 performance_origin_stride_seen),
            "--macro-only requires repeats, rows and origin stride");
    if (macro_only && !macro_oracle_repeats_seen)
      macro_oracle_repeats = std::min<std::uint32_t>(
          performance_repeats, 4u);
    require(!macro_only || macro_oracle_repeats <= performance_repeats,
            "--macro-oracle-repeats cannot exceed --perf-repeats");
    require(!macro_only ||
                performance_rows == 32u || performance_rows == 512u,
            "--macro-only requires exactly 32 or 512 rows");
    require(!macro_only || performance_origin_stride == performance_rows,
            "--macro-only requires origin stride equal to row count");
    require(!macro_only || performance_rows != 32u ||
                (macro_warmup_repeats % 4u) == 0u,
            "32-row macro-only warmup repeats must be a multiple of four");
    require(!macro_only || performance_rows != 32u ||
                (performance_repeats % 4u) == 0u,
            "32-row macro-only measured repeats must be a multiple of four");
    require(!macro_only || performance_rows != 32u ||
                macro_origin_cycle_repeats == 0u ||
                (macro_origin_cycle_repeats % 4u) == 0u,
            "32-row macro-only origin cycle must be a multiple of four");

    mpz_t primorial;
    mpz_t offset;
    mpz_t shifted;
    mpz_t quotient;
    mpz_t base;
    mpz_t row;
    mpz_t frozen_row;
    mpz_t second_row;
    mpz_inits(primorial, offset, shifted, quotient, base, row, frozen_row,
              second_row, nullptr);
    set_decimal(primorial, kPrimorial, "primorial");
    set_decimal(offset, kCrtOffset, "CRT offset");
    set_decimal(frozen_row, kCanonicalRow, "canonical row");
    mpz_import(shifted, 8u, -1, sizeof(std::uint32_t), 0, 0, kHashWords);
    require(mpz_sizeinbase(shifted, 2) == 256u,
            "frozen work hash is not 256 bits");
    mpz_mul_2exp(shifted, shifted, 512u);
    mpz_fdiv_q(quotient, shifted, primorial);
    mpz_add_ui(quotient, quotient, 1u);
    mpz_mul(base, quotient, primorial);
    mpz_add(base, base, offset);
    mpz_set(row, base);
    mpz_addmul_ui(row, primorial, kWinningRow);
    require(mpz_cmp(row, frozen_row) == 0,
            "canonical work/CRT geometry no longer reconstructs row 2440");

    const std::vector<std::uint32_t> oracle =
        exhaustive_euler_jacobi_oracle(row);
    require(oracle.empty(),
            "independent exhaustive Euler-Jacobi oracle no longer reports an empty row");
    mpz_add(second_row, row, primorial);
    const std::vector<std::uint32_t> second_oracle =
        exhaustive_euler_jacobi_oracle(second_row);
    require(!second_oracle.empty() &&
                second_oracle.front() == kExpectedSecondRowFirstPositive,
            "independent exhaustive Euler-Jacobi oracle no longer reports the frozen NONEMPTY row");
    mpz_add_ui(second_row, second_row,
               kExpectedSecondRowFirstPositive);
    require(mpz_probab_prime_p(second_row, 25) > 0,
            "frozen NONEMPTY witness no longer passes the independent GMP probable-prime gate");
    mpz_sub_ui(second_row, second_row,
               kExpectedSecondRowFirstPositive);

    GpuWork work;
    work.generation = 1u;
    work.device_index = 0u;
    work.mode = GpuMiningMode::kGpuCrt;
    work.shift = 512u;
    work.target = kTarget;
    work.nonce = kNonce;
    std::copy(kHashWords, kHashWords + 8u,
              work.header_hash_words_le.begin());

    GpuCrtJobRequest request;
    request.client_round_id = 1u;
    request.candidate_budget =
        kReplayRows * (kScanEnd - kScanBegin);
    request.row_count = kReplayRows;
    request.row_batch = true;
    request.round.generation = work.generation;
    request.round.device_index = work.device_index;
    request.round.hazard_index = kWinningRow;
    request.round.scan_begin = kScanBegin;
    request.round.scan_end = kScanEnd;
    request.crt_modulus = export_words(primorial);
    request.crt_offset = export_words(offset);
    request.accept_gmp630_prp_blockers = false;
    request.accept_compact_crt_observations = false;
    request.accept_crt_empty_row_decisions = true;
    request.cancellable = false;
    const gm_gpu_job_v2 job = build_gpu_crt_job(work, request);

    const std::uint64_t capabilities =
        GM_GPU_CAP_EXECUTOR | GM_GPU_CAP_COUNTERS |
        GM_GPU_CAP_GPU_CRT | GM_GPU_CAP_GPU_CRT_ROW_BATCH |
        GM_GPU_CAP_GPU_CRT_EMPTY_ROW_DECISIONS;
    GpuExecutorLoader loader;
    std::string error;
    require(loader.load(widen(argv[1]), capabilities, false, &error),
            error.empty() ? "production CUDA DLL did not load" : error);
    const gm_gpu_api_v2 *api = loader.api();
    require(api != nullptr, "production CUDA DLL returned no ABI-v2 API");

    gm_gpu_device_info_v2 device;
    init_abi(&device);
    require(api->enumerate_devices(0u, &device) == GM_GPU_OK,
            "isolated CUDA device zero did not enumerate");

    gm_gpu_context_create_v2 create;
    init_abi(&create);
    create.device_index = 0u;
    create.requested_mode = GM_GPU_MODE_CRT;
    create.maximum_inflight_jobs = 1u;
    create.required_capabilities = capabilities;
    ContextGuard context(api);
    const int32_t create_status = api->create_context(&create, context.output());
    require(create_status == GM_GPU_OK,
            "production CUDA context creation failed, status=" +
                std::to_string(create_status));

    if (macro_only) {
      const char *const initial_trace_value =
          std::getenv("GAPMINER_CRT_CAUSAL_TRACE");
      const bool macro_trace_requested =
          initial_trace_value != nullptr &&
          std::strcmp(initial_trace_value, "1") == 0;
      const std::uint32_t macro_flags =
          GM_GPU_RESULT_FLAG_TERMINAL |
          GM_GPU_RESULT_FLAG_CRT_EMPTY_ROW_DECISIONS;
      const auto build_macro_request =
          [&](std::uint32_t sequence) {
            GpuCrtJobRequest macro_request = request;
            macro_request.client_round_id =
                static_cast<std::uint64_t>(sequence) + 1u;
            macro_request.row_count = performance_rows;
            macro_request.candidate_budget =
                static_cast<std::uint64_t>(performance_rows) *
                (kScanEnd - kScanBegin);
            const std::uint32_t origin_sequence =
                macro_origin_cycle_repeats == 0u
                    ? sequence
                    : sequence % macro_origin_cycle_repeats;
            macro_request.round.hazard_index =
                static_cast<std::uint64_t>(origin_sequence) *
                performance_origin_stride;
            return macro_request;
          };
      const auto require_macro_terminal =
          [&](const gm_gpu_result_v2 &macro_result,
              const GpuCrtJobRequest &macro_request) {
            require(macro_result.result_kind == GM_GPU_RESULT_ROUND_COMPLETE &&
                        macro_result.result_flags == macro_flags &&
                        macro_result.backend_status == GM_GPU_OK &&
                        macro_result.candidate_count == 0u &&
                        macro_result.blocker_count ==
                            (performance_rows + 31u) / 32u,
                    "macro replay returned a non-terminal row decision");
            require(macro_result.work.generation == work.generation &&
                        macro_result.client_round_id ==
                            macro_request.client_round_id &&
                        macro_result.hazard_index ==
                            macro_request.round.hazard_index &&
                        macro_result.scan_begin == kScanBegin &&
                        macro_result.tested_end == kScanEnd &&
                        macro_result.resume_cursor == kScanEnd,
                    "macro replay terminal identity or coordinates changed");
            const unsigned char *const payload =
                reinterpret_cast<const unsigned char *>(
                    &macro_result.candidates[0]);
            return static_cast<std::uint32_t>(payload[0]) |
                (static_cast<std::uint32_t>(payload[1]) << 8u) |
                (static_cast<std::uint32_t>(payload[2]) << 16u) |
                (static_cast<std::uint32_t>(payload[3]) << 24u);
          };
      const std::uint32_t oracle_rows_32[4] = {0u, 7u, 15u, 31u};
      const std::uint32_t oracle_rows_512[4] = {0u, 127u, 255u, 511u};
      std::vector<unsigned char> expected_decisions;
      expected_decisions.reserve(macro_oracle_repeats);
      for (std::uint32_t repeat = 0u;
           repeat < macro_oracle_repeats;
           ++repeat) {
        GpuCrtJobRequest macro_request =
            build_macro_request(macro_warmup_repeats + repeat);
        const gm_gpu_job_v2 macro_job =
            build_gpu_crt_job(work, macro_request);
        const std::uint32_t local_row =
            performance_rows == 512u
                ? oracle_rows_512[repeat % 4u]
                : oracle_rows_32[repeat % 4u];
        require(local_row < performance_rows,
                "macro oracle row requires a 32-row batch");
        expected_decisions.push_back(
            exact_row_decision_bit(macro_job, local_row) ? 1u : 0u);
      }
      for (std::uint32_t repeat = 0u;
           repeat < macro_warmup_repeats;
           ++repeat) {
        GpuCrtJobRequest macro_request = build_macro_request(repeat);
        const gm_gpu_job_v2 macro_job =
            build_gpu_crt_job(work, macro_request);
        const int32_t status = api->submit_job(context.get(), &macro_job);
        require(status == GM_GPU_OK,
                "macro warmup submission failed, status=" +
                    std::to_string(status) + " error=" +
                    copy_context_error(api, context.get()));
        const gm_gpu_result_v2 macro_result =
            poll_terminal_result(api, context.get(), "macro warmup");
        (void)require_macro_terminal(macro_result, macro_request);
      }
      gm_gpu_counters_v2 warmup_counters;
      init_abi(&warmup_counters);
      require(api->get_counters(context.get(), &warmup_counters) == GM_GPU_OK &&
                  warmup_counters.jobs_submitted == macro_warmup_repeats &&
                  warmup_counters.crt_hazards_dispatched ==
                      static_cast<std::uint64_t>(macro_warmup_repeats) *
                          performance_rows &&
                  warmup_counters.crt_ranges_completed ==
                      static_cast<std::uint64_t>(macro_warmup_repeats) *
                          performance_rows &&
                  warmup_counters.backend_errors == 0u,
              "macro warmup counters are inconsistent");
      if (macro_trace_requested) {
#ifdef _WIN32
        require(_putenv_s("GAPMINER_CRT_CAUSAL_TRACE", "0") == 0,
                "could not disable causal trace before the measured window");
#else
        require(setenv("GAPMINER_CRT_CAUSAL_TRACE", "0", 1) == 0,
                "could not disable causal trace before the measured window");
#endif
      }
      std::uint64_t decision_hash = UINT64_C(1469598103934665603);
      const auto started = std::chrono::steady_clock::now();
      for (std::uint32_t repeat = 0u;
           repeat < performance_repeats;
           ++repeat) {
        GpuCrtJobRequest macro_request =
            build_macro_request(macro_warmup_repeats + repeat);
        const gm_gpu_job_v2 macro_job =
            build_gpu_crt_job(work, macro_request);
        const int32_t status =
            api->submit_job(context.get(), &macro_job);
        require(status == GM_GPU_OK,
                "macro CUDA row submission failed, status=" +
                    std::to_string(status) + " error=" +
                    copy_context_error(api, context.get()));
        const gm_gpu_result_v2 macro_result =
            poll_terminal_result(api, context.get(), "macro");
        const std::uint32_t actual =
            require_macro_terminal(macro_result, macro_request);
        const unsigned char *const payload =
            reinterpret_cast<const unsigned char *>(
                &macro_result.candidates[0]);
        if (repeat < expected_decisions.size()) {
          const std::uint32_t local_row =
              performance_rows == 512u
                  ? oracle_rows_512[repeat % 4u]
                  : oracle_rows_32[repeat % 4u];
          const std::uint32_t local_word = local_row / 32u;
          const std::uint32_t local_bit = local_row % 32u;
          const unsigned char *const word_bytes =
              payload + static_cast<std::size_t>(local_word) * 4u;
          const std::uint32_t sampled_word =
              static_cast<std::uint32_t>(word_bytes[0]) |
              (static_cast<std::uint32_t>(word_bytes[1]) << 8u) |
              (static_cast<std::uint32_t>(word_bytes[2]) << 16u) |
              (static_cast<std::uint32_t>(word_bytes[3]) << 24u);
          const std::uint32_t actual_bit =
              (sampled_word >> local_bit) & 1u;
          require(actual_bit == expected_decisions[repeat],
                  "macro replay sampled row decision differs from the oracle");
        }
        if (performance_rows == 512u &&
            (macro_request.round.hazard_index == 0u ||
             macro_request.round.hazard_index == 2048u)) {
          for (std::uint32_t word = 0u; word < 16u; ++word) {
            const unsigned char *const word_bytes =
                payload + static_cast<std::size_t>(word) * 4u;
            const std::uint32_t decision =
                static_cast<std::uint32_t>(word_bytes[0]) |
                (static_cast<std::uint32_t>(word_bytes[1]) << 8u) |
                (static_cast<std::uint32_t>(word_bytes[2]) << 16u) |
                (static_cast<std::uint32_t>(word_bytes[3]) << 24u);
            const std::uint32_t expected =
                macro_request.round.hazard_index == 2048u && word == 12u
                    ? UINT32_C(0x00000100)
                    : 0u;
            require(decision == expected,
                    "512-row frozen PACER decision bitmap differs from the exact oracle");
          }
        }
        if (performance_rows == 32u &&
            macro_warmup_repeats == 4u && repeat == 72u) {
          require((actual & (UINT32_C(1) << 8u)) != 0u &&
                      (actual & (UINT32_C(1) << 9u)) == 0u,
                  "frozen EMPTY/NONEMPTY decision witnesses changed");
        }
        const std::size_t decision_bytes =
            static_cast<std::size_t>(macro_result.blocker_count) * 4u;
        for (std::size_t byte = 0u; byte < decision_bytes; ++byte) {
          decision_hash ^= static_cast<std::uint64_t>(payload[byte]);
          decision_hash *= UINT64_C(1099511628211);
        }
      }
      const double seconds = std::chrono::duration<double>(
          std::chrono::steady_clock::now() - started).count();
      gm_gpu_counters_v2 macro_counters;
      init_abi(&macro_counters);
      const std::uint64_t total_repeats =
          static_cast<std::uint64_t>(macro_warmup_repeats) +
          performance_repeats;
      require(api->get_counters(context.get(), &macro_counters) == GM_GPU_OK &&
                  macro_counters.jobs_submitted == total_repeats &&
                  macro_counters.crt_hazards_dispatched ==
                      total_repeats * performance_rows &&
                  macro_counters.crt_ranges_completed ==
                      total_repeats * performance_rows &&
                  macro_counters.backend_errors == 0u,
              "macro replay counters are inconsistent");
      require(macro_counters.fermat_base2_tests >=
                  warmup_counters.fermat_base2_tests &&
                  macro_counters.fermat_base2_positive >=
                      warmup_counters.fermat_base2_positive &&
                  macro_counters.crt_ranges_completed >=
                      warmup_counters.crt_ranges_completed &&
                  macro_counters.crt_hazards_dispatched >=
                      warmup_counters.crt_hazards_dispatched,
              "macro measured counters regressed after warmup");
      const std::uint64_t measured_fermat_tests =
          macro_counters.fermat_base2_tests -
          warmup_counters.fermat_base2_tests;
      const std::uint64_t measured_positives =
          macro_counters.fermat_base2_positive -
          warmup_counters.fermat_base2_positive;
      const std::uint64_t measured_generated =
          macro_counters.crt_ranges_completed -
          warmup_counters.crt_ranges_completed;
      const std::uint64_t measured_terminal =
          macro_counters.crt_hazards_dispatched -
          warmup_counters.crt_hazards_dispatched;
      const std::uint64_t measured_positions =
          macro_counters.sieve_positions_tested -
          warmup_counters.sieve_positions_tested;
      const std::uint64_t measured_chunks =
          macro_counters.result_chunks_emitted -
          warmup_counters.result_chunks_emitted;
      const std::uint64_t measured_terminal_results =
          macro_counters.terminal_results_emitted -
          warmup_counters.terminal_results_emitted;
      const std::uint64_t measured_blockers =
          macro_counters.blocker_records_emitted -
          warmup_counters.blocker_records_emitted;
      require(measured_generated ==
                      static_cast<std::uint64_t>(performance_repeats) *
                          performance_rows &&
                  measured_terminal == measured_generated &&
                  measured_positions ==
                      measured_generated * (kScanEnd - kScanBegin) &&
                  measured_chunks == performance_repeats &&
                  measured_terminal_results == performance_repeats &&
                  measured_blockers ==
                      static_cast<std::uint64_t>(performance_repeats) *
                          ((performance_rows + 31u) / 32u) &&
                  macro_counters.candidate_records_emitted == 0u &&
                  macro_counters.jobs_cancelled == 0u &&
                  macro_counters.stale_results_observed == 0u &&
                  macro_counters.stale_jobs_rejected == 0u &&
                  macro_counters.output_full_events == 0u,
              "macro measured conservation counters are inconsistent");
      if (macro_trace_requested) {
#ifdef _WIN32
        require(_putenv_s("GAPMINER_CRT_CAUSAL_TRACE", "1") == 0,
                "could not re-enable causal trace after the measured window");
#else
        require(setenv("GAPMINER_CRT_CAUSAL_TRACE", "1", 1) == 0,
                "could not re-enable causal trace after the measured window");
#endif
        GpuCrtJobRequest audit_request = build_macro_request(
            macro_warmup_repeats + performance_repeats);
        const gm_gpu_job_v2 audit_job =
            build_gpu_crt_job(work, audit_request);
        const int32_t audit_status =
            api->submit_job(context.get(), &audit_job);
        require(audit_status == GM_GPU_OK,
                "macro audit submission failed, status=" +
                    std::to_string(audit_status) + " error=" +
                    copy_context_error(api, context.get()));
        const gm_gpu_result_v2 audit_result =
            poll_terminal_result(api, context.get(), "macro audit");
        (void)require_macro_terminal(audit_result, audit_request);
        gm_gpu_counters_v2 audit_counters;
        init_abi(&audit_counters);
        require(api->get_counters(context.get(), &audit_counters) ==
                        GM_GPU_OK &&
                    audit_counters.jobs_submitted == total_repeats + 1u &&
                    audit_counters.crt_hazards_dispatched ==
                        (total_repeats + 1u) * performance_rows &&
                    audit_counters.crt_ranges_completed ==
                        (total_repeats + 1u) * performance_rows &&
                    audit_counters.backend_errors == 0u,
                "macro post-measure audit counters are inconsistent");
      }
      gm_gpu_result_v2 no_result;
      init_abi(&no_result);
      require(api->poll_result(context.get(), &no_result) ==
                  GM_GPU_E_NO_RESULT,
              "macro replay left a result queued");
      context.close_checked();
      mpz_clears(second_row, frozen_row, row, base, quotient, shifted,
                 offset, primorial, nullptr);
      std::cout
          << "gpu-crt-sparse-macro-replay PASS: device=\""
          << device.device_name << "\" repeats=" << performance_repeats
          << " warmup_repeats=" << macro_warmup_repeats
          << " oracle_checked=" << expected_decisions.size()
          << " trace_audit=" << (macro_trace_requested ? 1u : 0u)
          << " origin_cycle_repeats=" << macro_origin_cycle_repeats
          << " rows=" << performance_rows
          << " stride=" << performance_origin_stride
          << " seconds=" << seconds
          << " rows_per_second="
          << (static_cast<double>(performance_repeats) *
              performance_rows) / seconds
          << " fermat_tests=" << measured_fermat_tests
          << " positives=" << measured_positives
          << " decision_fnv64=" << decision_hash
          << " ranges_completed=" << measured_generated
          << " hazards_dispatched=" << measured_terminal
          << " sieve_positions=" << measured_positions
          << " terminal_results=" << measured_terminal_results
          << '\n';
      return EXIT_SUCCESS;
    }

    const int32_t submit_status = api->submit_job(context.get(), &job);
    require(submit_status == GM_GPU_OK,
            "canonical CUDA row submission failed, status=" +
                std::to_string(submit_status) + " error=" +
                copy_context_error(api, context.get()));

    gm_gpu_result_v2 result =
        poll_terminal_result(api, context.get(), "canonical");
    require(result.result_kind == GM_GPU_RESULT_ROUND_COMPLETE,
            "canonical CUDA result is not ROUND_COMPLETE");
    const std::uint32_t expected_flags =
        GM_GPU_RESULT_FLAG_TERMINAL |
        GM_GPU_RESULT_FLAG_CRT_EMPTY_ROW_DECISIONS;
    require(result.result_flags == expected_flags,
            "canonical CUDA result flags differ from TERMINAL|ROW_DECISIONS");
    require(result.hazard_index == kWinningRow &&
                result.scan_begin == kScanBegin &&
                result.tested_end == kScanEnd &&
                result.resume_cursor == kScanEnd,
            "canonical CUDA result coordinates differ from the submitted row");
    const unsigned char *const decision_payload =
        reinterpret_cast<const unsigned char *>(&result.candidates[0]);
    const std::uint32_t decision_word =
        static_cast<std::uint32_t>(decision_payload[0]) |
        (static_cast<std::uint32_t>(decision_payload[1]) << 8u) |
        (static_cast<std::uint32_t>(decision_payload[2]) << 16u) |
        (static_cast<std::uint32_t>(decision_payload[3]) << 24u);
    require(result.candidate_count == 0u &&
                result.blocker_count == 1u &&
                (decision_word & 0x3u) == 0x1u,
            "SEMANTIC REGRESSION: frozen EMPTY/NONEMPTY row decisions differ from the oracle");
    require(result.backend_status == GM_GPU_OK,
            "canonical CUDA result reports a backend error");

    init_abi(&result);
    require(api->poll_result(context.get(), &result) == GM_GPU_E_NO_RESULT,
            "canonical CUDA replay left an unexpected result chunk queued");

    /*
     * Force a second generation through the same executor context with a
     * different authenticated hash/base.  Its expected bitmap is derived
     * independently with GMP.  This is the regression gate for persistent
     * CUDA allocation plus base/residue rebind; a cold reconstruction could
     * pass the first witness while this transition was broken.
     */
    GpuWork rebound_work = work;
    rebound_work.generation = work.generation + 1u;
    GpuCrtJobRequest rebound_request = request;
    rebound_request.client_round_id = 1u;
    rebound_request.round.generation = rebound_work.generation;
    gm_gpu_job_v2 rebound_job{};
    std::uint32_t expected_rebound_word = decision_word & 0x3u;
    for (std::uint32_t salt = 1u;
         salt <= 16u &&
         expected_rebound_word == (decision_word & 0x3u);
         ++salt) {
      rebound_work.header_hash_words_le[0] =
          kHashWords[0] + salt * UINT32_C(0x9e3779b9);
      rebound_job =
          build_gpu_crt_job(rebound_work, rebound_request);
      expected_rebound_word =
          exact_row_decision_word(rebound_job) & 0x3u;
    }
    require(expected_rebound_word != (decision_word & 0x3u),
            "rebind witness did not change the exact row decisions");
    const int32_t rebound_submit_status =
        api->submit_job(context.get(), &rebound_job);
    require(rebound_submit_status == GM_GPU_OK,
            "rebound CUDA row submission failed, status=" +
                std::to_string(rebound_submit_status));
    gm_gpu_result_v2 rebound_result =
        poll_terminal_result(api, context.get(), "rebound");
    require(rebound_result.result_kind == GM_GPU_RESULT_ROUND_COMPLETE &&
                rebound_result.result_flags == expected_flags &&
                rebound_result.backend_status == GM_GPU_OK,
            "rebound CUDA result is not an authenticated row decision");
    const unsigned char *const rebound_payload =
        reinterpret_cast<const unsigned char *>(
            &rebound_result.candidates[0]);
    const std::uint32_t rebound_decision_word =
        static_cast<std::uint32_t>(rebound_payload[0]) |
        (static_cast<std::uint32_t>(rebound_payload[1]) << 8u) |
        (static_cast<std::uint32_t>(rebound_payload[2]) << 16u) |
        (static_cast<std::uint32_t>(rebound_payload[3]) << 24u);
    require(rebound_result.candidate_count == 0u &&
                rebound_result.blocker_count == 1u &&
                (rebound_decision_word & 0x3u) ==
                    expected_rebound_word,
            "SEMANTIC REGRESSION: rebound row decisions differ from the independent oracle");

    gm_gpu_counters_v2 counters;
    init_abi(&counters);
    require(api->get_counters(context.get(), &counters) == GM_GPU_OK,
            "production CUDA counters were unavailable");
    require(counters.jobs_submitted == 2u &&
                counters.crt_hazards_dispatched == 2u * kReplayRows &&
                counters.crt_ranges_completed == 2u * kReplayRows &&
                counters.sieve_positions_tested ==
                    static_cast<std::uint64_t>(2u * kReplayRows) *
                        (kScanEnd - kScanBegin) &&
                counters.fermat_base2_tests >= kExpectedEmptyRowCudaTests &&
                counters.fermat_base2_positive != 0u &&
                counters.result_chunks_emitted == 2u &&
                counters.terminal_results_emitted == 2u &&
                counters.backend_errors == 0u,
            "production CUDA physical counters differ from the frozen oracle");

    double performance_seconds = 0.0;
    std::uint64_t performance_tests = 0u;
    std::uint64_t performance_decision_hash =
        UINT64_C(1469598103934665603);
    if (performance_repeats != 0u) {
      if (performance_sparse_macro_seen) {
#if defined(_WIN32)
        require(_putenv_s("GAPMINER_CRT_SPARSE_RANK_QUEUE", "1") == 0 &&
                    _putenv_s("GAPMINER_CRT_SPARSE_MACRO_SIEVE_CACHE",
                              performance_sparse_macro == 0u ? "0" : "1") == 0,
                "cannot activate the sparse performance arm");
#else
        require(setenv("GAPMINER_CRT_SPARSE_RANK_QUEUE", "1", 1) == 0 &&
                    setenv("GAPMINER_CRT_SPARSE_MACRO_SIEVE_CACHE",
                           performance_sparse_macro == 0u ? "0" : "1", 1) == 0,
                "cannot activate the sparse performance arm");
#endif
      }
      const gm_gpu_counters_v2 counters_before_performance = counters;
      GpuCrtJobRequest performance_base_request = rebound_request;
      performance_base_request.client_round_id = 2u;
      performance_base_request.round.hazard_index = 0u;
      performance_base_request.row_count = performance_rows;
      performance_base_request.candidate_budget =
          static_cast<std::uint64_t>(performance_rows) *
          (kScanEnd - kScanBegin);
      const auto performance_started = std::chrono::steady_clock::now();
      for (std::uint32_t repeat = 0u;
           repeat < performance_repeats;
           ++repeat) {
        GpuCrtJobRequest performance_request = performance_base_request;
        performance_request.client_round_id =
            static_cast<std::uint64_t>(repeat) + 2u;
        performance_request.round.hazard_index =
            static_cast<std::uint64_t>(repeat) *
            performance_origin_stride;
        const gm_gpu_job_v2 performance_job =
            build_gpu_crt_job(rebound_work, performance_request);
        const std::uint32_t expected_performance_word =
            exact_row_decision_word(performance_job) & 0xffffffffu;
        require(api->submit_job(context.get(), &performance_job) == GM_GPU_OK,
                "performance CUDA row submission failed");
        gm_gpu_result_v2 performance_result =
            poll_terminal_result(api, context.get(), "performance");
        require(performance_result.result_kind ==
                    GM_GPU_RESULT_ROUND_COMPLETE &&
                    performance_result.result_flags == expected_flags &&
                    performance_result.backend_status == GM_GPU_OK &&
                    performance_result.candidate_count == 0u &&
                    performance_result.blocker_count ==
                        (performance_rows + 31u) / 32u,
                "performance replay returned a non-terminal row decision");
        const unsigned char *const performance_payload =
            reinterpret_cast<const unsigned char *>(
                &performance_result.candidates[0]);
        const std::uint32_t performance_word =
            static_cast<std::uint32_t>(performance_payload[0]) |
            (static_cast<std::uint32_t>(performance_payload[1]) << 8u) |
            (static_cast<std::uint32_t>(performance_payload[2]) << 16u) |
            (static_cast<std::uint32_t>(performance_payload[3]) << 24u);
        require(performance_word == expected_performance_word,
                "performance replay row decisions differ from the oracle");
        const std::size_t decision_bytes =
            static_cast<std::size_t>(performance_result.blocker_count) *
            sizeof(std::uint32_t);
        require(decision_bytes <= sizeof(performance_result.candidates),
                "performance row-decision payload exceeds the ABI buffer");
        for (std::size_t byte = 0u; byte < decision_bytes; ++byte) {
          performance_decision_hash ^=
              static_cast<std::uint64_t>(performance_payload[byte]);
          performance_decision_hash *= UINT64_C(1099511628211);
        }
      }
      performance_seconds = std::chrono::duration<double>(
          std::chrono::steady_clock::now() - performance_started).count();
      gm_gpu_counters_v2 counters_after_performance;
      init_abi(&counters_after_performance);
      require(api->get_counters(context.get(),
                                &counters_after_performance) == GM_GPU_OK,
              "performance CUDA counters were unavailable");
      performance_tests =
          counters_after_performance.fermat_base2_tests -
          counters_before_performance.fermat_base2_tests;
      require(counters_after_performance.jobs_submitted -
                      counters_before_performance.jobs_submitted ==
                  performance_repeats &&
                  counters_after_performance.backend_errors ==
                      counters_before_performance.backend_errors,
              "performance replay counters are inconsistent");
    }

    init_abi(&result);
    require(api->poll_result(context.get(), &result) == GM_GPU_E_NO_RESULT,
            "canonical CUDA replay left an unexpected result chunk queued");
    context.close_checked();
    mpz_clears(second_row, frozen_row, row, base, quotient, shifted, offset,
               primorial, nullptr);

    std::cout
        << "gpu-crt-canonical-cuda-replay PASS: device=\""
        << device.device_name
        << "\" h2504376 rows2440-2441 scan=22254 base2_tests="
        << counters.fermat_base2_tests
        << " gpu_euler_positives=" << counters.fermat_base2_positive
        << " oracle_second_first_positive="
        << kExpectedSecondRowFirstPositive
        << " row_decisions=EMPTY,NONEMPTY"
        << " rebound_word=" << expected_rebound_word
        << " generations=2";
    if (performance_repeats != 0u) {
      const double rows =
          static_cast<double>(performance_repeats) * performance_rows;
      std::cout
          << " perf_repeats=" << performance_repeats
          << " perf_rows_per_repeat=" << performance_rows
          << " perf_origin_stride=" << performance_origin_stride
          << " perf_sparse_macro=" << performance_sparse_macro
          << " perf_seconds=" << performance_seconds
          << " perf_rows_per_second=" << rows / performance_seconds
          << " perf_fermat_tests=" << performance_tests
          << " perf_fermat_tests_per_second="
          << static_cast<double>(performance_tests) /
                 performance_seconds
          << " perf_decision_fnv64=" << performance_decision_hash;
    }
    std::cout << '\n';
    return EXIT_SUCCESS;
  } catch (const std::exception &exception) {
    std::cerr << "gpu-crt-canonical-cuda-replay FAIL: "
              << exception.what() << '\n';
    return EXIT_FAILURE;
  }
}

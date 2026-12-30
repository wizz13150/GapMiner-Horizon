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

const char kCrtOffset[] =
    "1875887105388069727102807378323960833605233627723301608833057066344822268455813619811410296880504231616067621752626649177623607359432552257732935422260";
const std::uint32_t kHashWords[8] = {
    UINT32_C(0x892264df), UINT32_C(0xe4c2c259),
    UINT32_C(0x453ca22d), UINT32_C(0xb3b81997),
    UINT32_C(0xd0e19bc6), UINT32_C(0x8032638f),
    UINT32_C(0xb61c1d47), UINT32_C(0xe2f1bc39)};
const std::uint64_t kTarget = UINT64_C(5881689389564030);
/*
 * Exact shift-512/M22 production geometry.  The CRT file's first and last
 * admissible absolute offsets are 7 and 11311.  The ABI pipeline rebases at
 * scan_begin, so its authenticated sparse domain is [0,11304].
 */
const std::uint32_t kScanBegin = 7u;
const std::uint32_t kScanEnd = 11312u;
const std::uint32_t kRightDelta = 11304u;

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

void set_decimal(mpz_t value, const char *text, const char *name) {
  if (mpz_set_str(value, text, 10) != 0)
    throw std::runtime_error(std::string("invalid ") + name);
}

LittleEndianWords export_words(mpz_srcptr value) {
  LittleEndianWords result((mpz_sizeinbase(value, 2) + 31u) / 32u, 0u);
  std::size_t written = 0u;
  mpz_export(result.data(), &written, -1, sizeof(std::uint32_t), 0, 0,
             value);
  result.resize(written == 0u ? 1u : written);
  return result;
}

void import_words(mpz_t value, const gm_gpu_words_v2 &words) {
  mpz_import(value, words.word_count, -1, sizeof(std::uint32_t), 0, 0,
             words.words_le);
}

std::wstring widen(const char *text) {
  const std::string source(text == NULL ? "" : text);
  return std::wstring(source.begin(), source.end());
}

std::string last_error(const gm_gpu_api_v2 *api,
                       gm_gpu_context_handle_v2 context) {
  char buffer[1024] = {};
  std::uint32_t bytes = 0u;
  if (api == NULL || api->copy_last_error == NULL ||
      api->copy_last_error(context, buffer, sizeof(buffer), &bytes) !=
          GM_GPU_OK) {
    return "last error unavailable";
  }
  return bytes > 1u ? std::string(buffer) : std::string("no last error");
}

bool base_two_euler_jacobi(mpz_srcptr candidate,
                           mpz_ptr exponent,
                           mpz_ptr residue,
                           mpz_ptr expected) {
  if (mpz_cmp_ui(candidate, 2u) < 0 || mpz_even_p(candidate) != 0)
    return mpz_cmp_ui(candidate, 2u) == 0;
  mpz_sub_ui(exponent, candidate, 1u);
  mpz_fdiv_q_2exp(exponent, exponent, 1u);
  mpz_set_ui(residue, 2u);
  mpz_powm(residue, residue, exponent, candidate);
  const unsigned long mod8 = mpz_fdiv_ui(candidate, 8u);
  if (mod8 == 1u || mod8 == 7u)
    return mpz_cmp_ui(residue, 1u) == 0;
  mpz_sub_ui(expected, candidate, 1u);
  return mpz_cmp(residue, expected) == 0;
}

std::vector<std::uint32_t> first_primes(std::size_t count) {
  std::vector<std::uint32_t> primes;
  for (std::uint32_t candidate = 2u; primes.size() < count; ++candidate) {
    bool prime = true;
    for (std::uint32_t divisor : primes) {
      if (static_cast<std::uint64_t>(divisor) * divisor > candidate)
        break;
      if (candidate % divisor == 0u) {
        prime = false;
        break;
      }
    }
    if (prime)
      primes.push_back(candidate);
  }
  return primes;
}

std::vector<std::uint32_t> sparse_offsets(mpz_srcptr crt_offset,
                                          std::uint32_t prime_count) {
  const std::vector<std::uint32_t> primes = first_primes(prime_count);
  std::vector<std::uint32_t> result;
  for (std::uint32_t relative = 0u; relative <= kRightDelta; ++relative) {
    bool composite = false;
    for (std::uint32_t prime : primes) {
      const unsigned long residue = mpz_fdiv_ui(crt_offset, prime);
      if ((residue + kScanBegin + relative) % prime == 0u) {
        composite = true;
        break;
      }
    }
    if (!composite)
      result.push_back(relative);
  }
  const std::size_t expected = prime_count == 74u ? 761u :
                               prime_count == 64u ? 830u : 0u;
  require(expected != 0u && result.size() == expected &&
              result.front() == 0u && result.back() == kRightDelta,
          "reconstructed anchored shift-512/M22 CRT certificate changed");
  return result;
}

std::vector<std::uint32_t> exact_pair_bitmap(
    const gm_gpu_job_v2 &job,
    std::uint32_t rows,
    const std::vector<std::uint32_t> &offsets) {
  std::vector<std::uint32_t> words((rows + 31u) / 32u, 0u);
  mpz_t row;
  mpz_t step;
  mpz_t candidate;
  mpz_t exponent;
  mpz_t residue;
  mpz_t expected;
  mpz_inits(row, step, candidate, exponent, residue, expected, NULL);
  import_words(row, job.crt_geometry.start);
  import_words(step, job.crt_geometry.step);
  mpz_add_ui(row, row, kScanBegin);
  for (std::uint32_t local = 0u; local < rows; ++local) {
    if (local != 0u)
      mpz_add(row, row, step);
    if (!base_two_euler_jacobi(row, exponent, residue, expected))
      continue;
    bool blocker = false;
    for (std::size_t rank = 1u; rank + 1u < offsets.size(); ++rank) {
      mpz_add_ui(candidate, row, offsets[rank]);
      if (mpz_probab_prime_p(candidate, 25) != 0) {
        blocker = true;
        break;
      }
    }
    if (blocker)
      continue;
    mpz_add_ui(candidate, row, kRightDelta);
    if (base_two_euler_jacobi(candidate, exponent, residue, expected))
      words[local >> 5u] |= UINT32_C(1) << (local & 31u);
  }
  mpz_clears(expected, residue, exponent, candidate, step, row, NULL);
  return words;
}

std::vector<std::uint32_t> endpoint_pair_bitmap(
    const gm_gpu_job_v2 &job,
    std::uint32_t rows) {
  std::vector<std::uint32_t> words((rows + 31u) / 32u, 0u);
  mpz_t row;
  mpz_t step;
  mpz_t candidate;
  mpz_t exponent;
  mpz_t residue;
  mpz_t expected;
  mpz_inits(row, step, candidate, exponent, residue, expected, NULL);
  import_words(row, job.crt_geometry.start);
  import_words(step, job.crt_geometry.step);
  mpz_add_ui(row, row, kScanBegin);
  for (std::uint32_t local = 0u; local < rows; ++local) {
    if (local != 0u)
      mpz_add(row, row, step);
    if (!base_two_euler_jacobi(row, exponent, residue, expected))
      continue;
    mpz_add_ui(candidate, row, kRightDelta);
    if (base_two_euler_jacobi(candidate, exponent, residue, expected))
      words[local >> 5u] |= UINT32_C(1) << (local & 31u);
  }
  mpz_clears(expected, residue, exponent, candidate, step, row, NULL);
  return words;
}

gm_gpu_result_v2 poll_result(const gm_gpu_api_v2 *api,
                             gm_gpu_context_handle_v2 context) {
  gm_gpu_result_v2 result;
  for (unsigned attempt = 0u; attempt < 120000u; ++attempt) {
    init_abi(&result);
    const int32_t status = api->poll_result(context, &result);
    if (status == GM_GPU_OK)
      return result;
    require(status == GM_GPU_E_NO_RESULT,
            "poll failed status=" + std::to_string(status) + " " +
                last_error(api, context));
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  throw std::runtime_error("timed out waiting for endpoint result");
}

std::vector<std::uint32_t> payload_words(const gm_gpu_result_v2 &result,
                                         std::uint32_t rows) {
  const std::uint32_t count = (rows + 31u) / 32u;
  require(result.blocker_count == count,
          "endpoint result bitmap word count is wrong");
  const unsigned char *payload =
      reinterpret_cast<const unsigned char *>(&result.candidates[0]);
  std::vector<std::uint32_t> words(count, 0u);
  for (std::uint32_t index = 0u; index < count; ++index) {
    const unsigned char *p = payload + static_cast<std::size_t>(index) * 4u;
    words[index] = static_cast<std::uint32_t>(p[0]) |
                   (static_cast<std::uint32_t>(p[1]) << 8u) |
                   (static_cast<std::uint32_t>(p[2]) << 16u) |
                   (static_cast<std::uint32_t>(p[3]) << 24u);
  }
  return words;
}

std::uint32_t popcount(std::vector<std::uint32_t> words) {
  std::uint32_t count = 0u;
  for (std::uint32_t word : words) {
    while (word != 0u) {
      word &= word - 1u;
      ++count;
    }
  }
  return count;
}

}  // namespace

int main(int argc, char **argv) {
  try {
    require(argc >= 2 && argc <= 6,
            "usage: anchored-replay.exe <gapminer-cuda.dll> [device] [rows] [repeats] [prime-count]");
    const std::uint32_t device =
        argc >= 3 ? static_cast<std::uint32_t>(std::strtoul(argv[2], NULL, 10)) : 0u;
    const std::uint32_t rows =
        argc >= 4 ? static_cast<std::uint32_t>(std::strtoul(argv[3], NULL, 10)) : 512u;
    const std::uint32_t repeats =
        argc >= 5 ? static_cast<std::uint32_t>(std::strtoul(argv[4], NULL, 10)) : 8u;
    const std::uint32_t prime_count =
        argc >= 6 ? static_cast<std::uint32_t>(std::strtoul(argv[5], NULL, 10)) : 74u;
    require(rows >= 1u &&
                rows <= GM_GPU_V2_MAX_CRT_ROWS_PER_BATCH &&
                repeats >= 1u &&
                (prime_count == 64u || prime_count == 74u),
            "rows exceed the ABI CRT batch bound, repeats are zero, or prime-count is unsupported");

    mpz_t primorial;
    mpz_t crt_offset;
    mpz_inits(primorial, crt_offset, NULL);
    mpz_set_ui(primorial, 1u);
    const std::vector<std::uint32_t> primes = first_primes(prime_count);
    for (std::uint32_t prime : primes)
      mpz_mul_ui(primorial, primorial, prime);
    set_decimal(crt_offset, kCrtOffset, "CRT offset");
    mpz_mod(crt_offset, crt_offset, primorial);
    const std::vector<std::uint32_t> offsets =
        sparse_offsets(crt_offset, prime_count);

    GpuWork work;
    work.generation = 1u;
    work.device_index = device;
    work.mode = GpuMiningMode::kGpuCrt;
    work.shift = 512u;
    work.target = kTarget;
    work.nonce = 380u;
    std::copy(kHashWords, kHashWords + 8u,
              work.header_hash_words_le.begin());

    const std::uint64_t capabilities =
        GM_GPU_CAP_EXECUTOR | GM_GPU_CAP_COUNTERS | GM_GPU_CAP_GPU_CRT |
        GM_GPU_CAP_GPU_CRT_ROW_BATCH |
        GM_GPU_CAP_CRT_CERTIFIED_ENDPOINT_PAIRS;
    GpuExecutorLoader loader;
    std::string error;
    require(loader.load(widen(argv[1]), capabilities, false, &error),
            error.empty() ? "candidate CUDA DLL did not load" : error);
    const gm_gpu_api_v2 *api = loader.api();
    require(api != NULL, "candidate CUDA DLL returned no API");

    gm_gpu_context_create_v2 create;
    init_abi(&create);
    create.device_index = device;
    create.requested_mode = GM_GPU_MODE_CRT;
    create.maximum_inflight_jobs = 1u;
    create.required_capabilities = capabilities;
    gm_gpu_context_handle_v2 context = NULL;
    require(api->create_context(&create, &context) == GM_GPU_OK,
            "candidate CUDA context creation failed");

    gm_gpu_counters_v2 before;
    init_abi(&before);
    require(api->get_counters(context, &before) == GM_GPU_OK,
            "initial counters unavailable");
    std::uint64_t bitmap_hash = UINT64_C(1469598103934665603);
    std::uint32_t first_pairs = 0u;
    const auto started = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point measured_started = started;
    gm_gpu_counters_v2 measured_before = before;
    for (std::uint32_t repeat = 0u; repeat < repeats; ++repeat) {
      GpuCrtJobRequest request;
      request.client_round_id = repeat + 1u;
      request.candidate_budget = rows * (kScanEnd - kScanBegin);
      request.row_count = rows;
      request.row_batch = true;
      request.round.generation = work.generation;
      request.round.device_index = device;
      /* Repeat one authenticated batch to isolate the hot executor ceiling. */
      request.round.hazard_index = 0u;
      request.round.scan_begin = kScanBegin;
      request.round.scan_end = kScanEnd;
      request.crt_modulus = export_words(primorial);
      request.crt_offset = export_words(crt_offset);
      request.accept_crt_certified_endpoint_pairs = true;
      request.cancellable = false;
      const gm_gpu_job_v2 job = build_gpu_crt_job(work, request);
      const int32_t submit = api->submit_job(context, &job);
      require(submit == GM_GPU_OK,
              "submit failed status=" + std::to_string(submit) + " " +
                  last_error(api, context));
      const gm_gpu_result_v2 result = poll_result(api, context);
      require(result.result_kind == GM_GPU_RESULT_ROUND_COMPLETE &&
                  result.backend_status == GM_GPU_OK &&
                  result.result_flags ==
                      (GM_GPU_RESULT_FLAG_TERMINAL |
                       GM_GPU_RESULT_FLAG_CRT_CERTIFIED_ENDPOINT_PAIRS),
              "candidate returned a non-terminal endpoint result");
      const std::vector<std::uint32_t> actual = payload_words(result, rows);
      if (repeat == 0u) {
        const std::uint32_t oracle_rows =
            (std::min<std::uint32_t>)(rows, 512u);
        const std::vector<std::uint32_t> exact =
            exact_pair_bitmap(job, oracle_rows, offsets);
        const char *const endpoint_first =
            std::getenv("GAPMINER_CRT_ENDPOINT_FIRST_REPAIR");
        if (endpoint_first != NULL &&
            std::strcmp(endpoint_first, "1") == 0) {
          const std::vector<std::uint32_t> screened =
              endpoint_pair_bitmap(job, oracle_rows);
          require(actual.size() >= exact.size() &&
                      std::equal(exact.begin(), exact.end(), actual.begin()),
                  "SEMANTIC REGRESSION: endpoint-first repair differs from the exhaustive interior oracle");
          for (std::size_t word = 0u; word < exact.size(); ++word)
            require((actual[word] & ~screened[word]) == 0u,
                    "SEMANTIC REGRESSION: endpoint-first repair published a row without two positive endpoints");
          first_pairs = popcount(exact);
        } else {
          require(actual.size() >= exact.size() &&
                      std::equal(exact.begin(), exact.end(), actual.begin()),
                  "SEMANTIC REGRESSION: CUDA anchored bitmap differs from exact GMP oracle");
          first_pairs = popcount(exact);
        }
        init_abi(&measured_before);
        require(api->get_counters(context, &measured_before) == GM_GPU_OK,
                "post-oracle counters unavailable");
        measured_started = std::chrono::steady_clock::now();
      }
      for (std::uint32_t word : actual) {
        bitmap_hash ^= word;
        bitmap_hash *= UINT64_C(1099511628211);
      }
    }
    const std::chrono::steady_clock::time_point finished =
        std::chrono::steady_clock::now();
    gm_gpu_counters_v2 after;
    init_abi(&after);
    require(api->get_counters(context, &after) == GM_GPU_OK,
            "final counters unavailable");
    require(after.backend_errors == before.backend_errors &&
                after.jobs_submitted - before.jobs_submitted == repeats &&
                after.crt_ranges_completed - before.crt_ranges_completed ==
                    static_cast<std::uint64_t>(rows) * repeats,
            "candidate counters failed conservation");
    const bool have_hot_window = repeats > 1u;
    const double seconds = std::chrono::duration<double>(
        finished - (have_hot_window ? measured_started : started)).count();
    const std::uint64_t physical_tests =
        after.fermat_base2_tests -
        (have_hot_window ? measured_before.fermat_base2_tests
                         : before.fermat_base2_tests);
    const std::uint64_t measured_repeats =
        have_hot_window ? repeats - 1u : repeats;
    const std::uint64_t total_rows =
        static_cast<std::uint64_t>(rows) * measured_repeats;
    std::cout << "ANCHOR_REPLAY PASS"
              << " device=" << device
              << " rows=" << total_rows
              << " crt_primes=" << prime_count
              << " seconds=" << seconds
              << " rows_per_second=" << (total_rows / seconds)
              << " physical_tests=" << physical_tests
              << " prp_per_row="
              << (static_cast<double>(physical_tests) / total_rows)
              << " first_pairs=" << first_pairs
              << " bitmap_hash=" << bitmap_hash << '\n';
    require(api->destroy_context(context) == GM_GPU_OK,
            "candidate context destruction failed");
    mpz_clears(crt_offset, primorial, NULL);
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "ANCHOR_REPLAY FAIL " << error.what() << '\n';
    return 1;
  }
}

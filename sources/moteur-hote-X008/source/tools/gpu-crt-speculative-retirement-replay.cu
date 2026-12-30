// SPDX-License-Identifier: GPL-3.0-or-later
// Offline component falsifier. It never loads Horizon, RPC, or a mining DLL.
#define GAPMINER_CUDA_PIPELINE_OFFLINE_REPLAY_HARNESS 1
#define GAPMINER_CUDA_PIPELINE_NO_MAIN 1
#include "../src/gpu/cuda/CudaCrtPipeline.cu"

#include "pari_exact_runtime.h"

#include <bcrypt.h>

#include <array>
#include <filesystem>
#include <optional>
#include <set>

#if defined(_MSC_VER)
#pragma comment(lib, "bcrypt.lib")
#endif

namespace speculative_retirement_replay {

constexpr uint32_t kCanonicalShift = 512u;
constexpr uint32_t kCanonicalRawCount = 761u;
constexpr uint32_t kCanonicalIntervalSize = 11319u;
constexpr uint32_t kCanonicalCrtPrimeCount = 74u;
constexpr uint64_t kCanonicalTargetQ48 = UINT64_C(5881689389564030);
constexpr uint64_t kDefaultOrigin = UINT64_C(2440);
const char kCanonicalHashHex[] =
    "e2f1bc39b61c1d478032638fd0e19bc6"
    "b3b81997453ca22de4c2c259892264df";

[[noreturn]] void replay_fail(const std::string &message) {
  throw std::runtime_error(message);
}

void replay_require(bool condition, const std::string &message) {
  if (!condition)
    replay_fail(message);
}

struct BigInteger {
  BigInteger() { mpz_init(value); }
  BigInteger(const BigInteger &) = delete;
  BigInteger &operator=(const BigInteger &) = delete;
  BigInteger(BigInteger &&other) noexcept {
    mpz_init(value);
    mpz_swap(value, other.value);
  }
  BigInteger &operator=(BigInteger &&other) noexcept {
    if (this != &other)
      mpz_swap(value, other.value);
    return *this;
  }
  ~BigInteger() { mpz_clear(value); }
  mpz_t value;
};

struct Configuration {
  std::filesystem::path crt_file =
      std::filesystem::path("crt") /
      "crt-22m-512s-761-verified.txt";
  std::filesystem::path pari_dll;
  std::filesystem::path receipt_path;
  std::string prime_cache;
  std::string hash_hex = kCanonicalHashHex;
  uint32_t device = 0u;
  uint32_t rows = 32u;
  uint32_t wave_width = 4u;
  uint32_t sieve_primes = 1000000u;
  uint64_t origin = kDefaultOrigin;
};

uint32_t replay_u32(const char *text, const char *name) {
  char *end = nullptr;
  const unsigned long long value = std::strtoull(text, &end, 10);
  if (end == text || end == nullptr || *end != '\0' ||
      value > UINT32_MAX)
    replay_fail(std::string("invalid ") + name);
  return static_cast<uint32_t>(value);
}

uint64_t replay_u64(const char *text, const char *name) {
  char *end = nullptr;
  const unsigned long long value = std::strtoull(text, &end, 10);
  if (end == text || end == nullptr || *end != '\0')
    replay_fail(std::string("invalid ") + name);
  return static_cast<uint64_t>(value);
}

Configuration parse_replay_configuration(int argc, char **argv) {
  Configuration config;
  for (int index = 1; index < argc; ++index) {
    const std::string flag = argv[index];
    if (index + 1 >= argc)
      replay_fail("missing value after " + flag);
    const char *value = argv[++index];
    if (flag == "--crt-file")
      config.crt_file = value;
    else if (flag == "--pari-dll")
      config.pari_dll = value;
    else if (flag == "--receipt")
      config.receipt_path = value;
    else if (flag == "--prime-cache")
      config.prime_cache = value;
    else if (flag == "--hash-hex")
      config.hash_hex = value;
    else if (flag == "--device")
      config.device = replay_u32(value, "device");
    else if (flag == "--rows")
      config.rows = replay_u32(value, "rows");
    else if (flag == "--wave-width")
      config.wave_width = replay_u32(value, "wave-width");
    else if (flag == "--sieve-primes")
      config.sieve_primes = replay_u32(value, "sieve-primes");
    else if (flag == "--origin")
      config.origin = replay_u64(value, "origin");
    else
      replay_fail("unknown replay option: " + flag);
  }
  replay_require(config.rows >= 1u && config.rows <= 128u,
                 "rows must be in 1..128");
  replay_require(config.wave_width >= 1u && config.wave_width <= 64u,
                 "wave-width must be in 1..64");
  replay_require(config.sieve_primes >= kCanonicalCrtPrimeCount &&
                     config.sieve_primes <= 8000000u,
                 "sieve-primes must be in 74..8000000");
  replay_require(config.hash_hex.size() == 64u,
                 "hash-hex must contain 64 digits");
  return config;
}

struct RawCrtFile {
  uint32_t prime_count = 0u;
  uint32_t interval_size = 0u;
  uint32_t candidate_count = 0u;
  std::string offset_decimal;
};

std::string replay_trim(const std::string &text) {
  const size_t begin = text.find_first_not_of(" \t\r\n");
  if (begin == std::string::npos)
    return {};
  const size_t end = text.find_last_not_of(" \t\r\n");
  return text.substr(begin, end - begin + 1u);
}

std::string replay_read_field(std::ifstream &input,
                              const char *expected) {
  std::string line;
  replay_require(static_cast<bool>(std::getline(input, line)),
                 std::string("missing CRT field ") + expected);
  const size_t colon = line.find(':');
  replay_require(colon != std::string::npos &&
                     replay_trim(line.substr(0u, colon)) == expected,
                 std::string("unexpected CRT field ") + expected);
  return replay_trim(line.substr(colon + 1u));
}

RawCrtFile replay_read_crt_file(const std::filesystem::path &path) {
  std::ifstream input(path, std::ios::binary);
  replay_require(static_cast<bool>(input), "independent CRT file is missing");
  std::string header;
  replay_require(static_cast<bool>(std::getline(input, header)) &&
                     replay_trim(header) == "|== ChineseSet ==|",
                 "independent CRT header mismatch");
  RawCrtFile result;
  const std::string prime_text = replay_read_field(input, "n_primes");
  const std::string size_text = replay_read_field(input, "size");
  const std::string count_text = replay_read_field(input, "n_candidates");
  result.offset_decimal = replay_read_field(input, "offset");
  result.prime_count = replay_u32(prime_text.c_str(), "CRT n_primes");
  result.interval_size = replay_u32(size_text.c_str(), "CRT size");
  result.candidate_count = replay_u32(count_text.c_str(), "CRT candidates");
  for (std::string trailing; std::getline(input, trailing);)
    replay_require(replay_trim(trailing).empty(),
                   "independent CRT parser found trailing content");
  replay_require(result.prime_count == kCanonicalCrtPrimeCount &&
                     result.interval_size == kCanonicalIntervalSize &&
                     result.candidate_count == kCanonicalRawCount,
                 "independent CRT geometry is not canonical 74/11319/761");
  return result;
}

std::vector<uint32_t> replay_first_primes(uint32_t requested) {
  replay_require(requested >= 2u, "prime request is too small");
  uint64_t limit = requested < 6u
                       ? 32u
                       : static_cast<uint64_t>(std::ceil(
                             requested *
                             (std::log(static_cast<double>(requested)) +
                              std::log(std::log(
                                  static_cast<double>(requested)))))) +
                             128u;
  for (;;) {
    replay_require(limit <= UINT32_MAX,
                   "independent prime sieve bound overflow");
    std::vector<bool> composite(static_cast<size_t>(limit) + 1u, false);
    for (uint64_t prime = 2u; prime * prime <= limit; ++prime) {
      if (composite[static_cast<size_t>(prime)])
        continue;
      for (uint64_t multiple = prime * prime;
           multiple <= limit; multiple += prime)
        composite[static_cast<size_t>(multiple)] = true;
    }
    std::vector<uint32_t> primes;
    primes.reserve(requested);
    for (uint64_t value = 2u;
         value <= limit && primes.size() < requested; ++value) {
      if (!composite[static_cast<size_t>(value)])
        primes.push_back(static_cast<uint32_t>(value));
    }
    if (primes.size() == requested)
      return primes;
    limit = limit + limit / 2u + 1024u;
  }
}

void replay_set_u64(mpz_ptr output, uint64_t value) {
  mpz_import(output, 1u, -1, sizeof(value), 0, 0, &value);
}

void replay_candidate(mpz_ptr output,
                      mpz_srcptr base,
                      mpz_srcptr step,
                      uint64_t hazard,
                      uint32_t offset) {
  BigInteger hazard_value;
  BigInteger delta;
  replay_set_u64(hazard_value.value, hazard);
  mpz_mul(delta.value, step, hazard_value.value);
  mpz_add(output, base, delta.value);
  mpz_add_ui(output, output, offset);
}

bool replay_base_two_euler_jacobi(mpz_srcptr candidate) {
  if (mpz_cmp_ui(candidate, 2u) < 0)
    return false;
  if (mpz_cmp_ui(candidate, 2u) == 0)
    return true;
  if (mpz_even_p(candidate) != 0)
    return false;
  BigInteger exponent;
  BigInteger residue;
  BigInteger expected;
  BigInteger two;
  mpz_set_ui(two.value, 2u);
  mpz_sub_ui(exponent.value, candidate, 1u);
  mpz_fdiv_q_2exp(exponent.value, exponent.value, 1u);
  mpz_powm(residue.value, two.value, exponent.value, candidate);
  const unsigned long modulo_eight = mpz_fdiv_ui(candidate, 8u);
  if (modulo_eight == 1u || modulo_eight == 7u)
    return mpz_cmp_ui(residue.value, 1u) == 0;
  mpz_sub_ui(expected.value, candidate, 1u);
  return mpz_cmp(residue.value, expected.value) == 0;
}

struct IndependentDomain {
  BigInteger base;
  BigInteger step;
  std::vector<uint32_t> primes;
  std::vector<uint32_t> offsets;
  std::vector<uint8_t> sieve_survives;
  std::vector<uint8_t> p2_positive;
  std::vector<uint8_t> p25_positive;
  double construction_wall_seconds = 0.0;
};

IndependentDomain replay_build_independent_domain(
    const Configuration &config) {
  const auto started = std::chrono::steady_clock::now();
  const RawCrtFile raw = replay_read_crt_file(config.crt_file);
  IndependentDomain domain;
  domain.primes = replay_first_primes(config.sieve_primes);
  replay_require(domain.primes.size() == config.sieve_primes,
                 "independent prime generation truncated");

  mpz_set_ui(domain.step.value, 1u);
  for (uint32_t index = 0u; index < raw.prime_count; ++index)
    mpz_mul_ui(domain.step.value, domain.step.value,
               domain.primes[index]);
  BigInteger offset;
  BigInteger hash;
  BigInteger raw_base;
  BigInteger quotient;
  replay_require(mpz_set_str(offset.value, raw.offset_decimal.c_str(), 10) == 0,
                 "independent CRT offset parse failed");
  replay_require(mpz_set_str(hash.value, config.hash_hex.c_str(), 16) == 0,
                 "independent hash parse failed");
  mpz_mul_2exp(raw_base.value, hash.value, kCanonicalShift);
  mpz_fdiv_q(quotient.value, raw_base.value, domain.step.value);
  mpz_add_ui(quotient.value, quotient.value, 1u);
  mpz_mul(domain.base.value, quotient.value, domain.step.value);
  mpz_add(domain.base.value, domain.base.value, offset.value);
  replay_require(mpz_even_p(domain.base.value) != 0,
                 "independent CRT base is not even");

  for (uint32_t candidate_offset = 0u;
       candidate_offset < raw.interval_size; ++candidate_offset) {
    bool admissible = true;
    for (uint32_t index = 0u;
         index < raw.prime_count && admissible; ++index) {
      const uint32_t prime = domain.primes[index];
      admissible =
          (mpz_fdiv_ui(domain.base.value, prime) + candidate_offset) %
              prime !=
          0u;
    }
    if (admissible)
      domain.offsets.push_back(candidate_offset);
  }
  replay_require(domain.offsets.size() == kCanonicalRawCount,
                 "independent raw CRT recount is not 761");

  std::vector<int32_t> rank_by_offset(raw.interval_size, -1);
  for (uint32_t rank = 0u; rank < domain.offsets.size(); ++rank)
    rank_by_offset[domain.offsets[rank]] = static_cast<int32_t>(rank);
  const size_t identities =
      static_cast<size_t>(config.rows) * domain.offsets.size();
  domain.sieve_survives.assign(identities, 1u);
  for (uint32_t index = raw.prime_count;
       index < domain.primes.size(); ++index) {
    const uint32_t prime = domain.primes[index];
    const uint32_t base_mod =
        static_cast<uint32_t>(mpz_fdiv_ui(domain.base.value, prime));
    const uint32_t step_mod =
        static_cast<uint32_t>(mpz_fdiv_ui(domain.step.value, prime));
    uint32_t residue = static_cast<uint32_t>(
        (static_cast<uint64_t>(base_mod) +
         (config.origin % prime) * static_cast<uint64_t>(step_mod)) %
        prime);
    for (uint32_t row = 0u; row < config.rows; ++row) {
      uint32_t zero = residue == 0u ? 0u : prime - residue;
      for (; zero < raw.interval_size; zero += prime) {
        const int32_t rank = rank_by_offset[zero];
        if (rank >= 0) {
          domain.sieve_survives[
              static_cast<size_t>(row) * domain.offsets.size() +
              static_cast<uint32_t>(rank)] = 0u;
        }
      }
      const uint64_t next = static_cast<uint64_t>(residue) + step_mod;
      residue = static_cast<uint32_t>(
          next >= prime ? next - prime : next);
    }
  }

  domain.p2_positive.assign(identities, 0u);
  domain.p25_positive.assign(identities, 0u);
  BigInteger candidate;
  for (uint32_t row = 0u; row < config.rows; ++row) {
    for (uint32_t rank = 0u; rank < domain.offsets.size(); ++rank) {
      const size_t key =
          static_cast<size_t>(row) * domain.offsets.size() + rank;
      replay_candidate(candidate.value, domain.base.value, domain.step.value,
                       config.origin + row, domain.offsets[rank]);
      domain.p2_positive[key] =
          replay_base_two_euler_jacobi(candidate.value) ? 1u : 0u;
      domain.p25_positive[key] =
          mpz_probab_prime_p(candidate.value, 25) > 0 ? 1u : 0u;
      replay_require(domain.p25_positive[key] == 0u ||
                         (domain.p2_positive[key] != 0u &&
                          domain.sieve_survives[key] != 0u),
                     "independent oracle prime was removed by P2 or sieve");
    }
  }
  domain.construction_wall_seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - started).count();
  return domain;
}

void replay_append_u32(std::vector<unsigned char> *output, uint32_t value) {
  for (uint32_t shift = 0u; shift < 32u; shift += 8u)
    output->push_back(static_cast<unsigned char>(value >> shift));
}

void replay_append_u64(std::vector<unsigned char> *output, uint64_t value) {
  for (uint32_t shift = 0u; shift < 64u; shift += 8u)
    output->push_back(static_cast<unsigned char>(value >> shift));
}

void replay_append_768(std::vector<unsigned char> *output, mpz_srcptr value) {
  replay_require(mpz_sgn(value) >= 0 && mpz_sizeinbase(value, 2) <= 768u,
                 "digest integer exceeds unsigned 768-bit domain");
  std::array<uint32_t, 24> words{};
  size_t count = 0u;
  mpz_export(words.data(), &count, -1, sizeof(uint32_t), 0, 0, value);
  replay_require(count <= words.size(), "digest export overflow");
  for (const uint32_t word : words)
    replay_append_u32(output, word);
}

std::string replay_sha256(const std::vector<unsigned char> &bytes) {
  BCRYPT_ALG_HANDLE algorithm = nullptr;
  BCRYPT_HASH_HANDLE hash = nullptr;
  DWORD object_bytes = 0u;
  DWORD digest_bytes = 0u;
  DWORD returned = 0u;
  auto success = [](NTSTATUS status) { return status >= 0; };
  replay_require(success(BCryptOpenAlgorithmProvider(
                     &algorithm, BCRYPT_SHA256_ALGORITHM, nullptr, 0)),
                 "BCrypt SHA-256 provider failed");
  try {
    replay_require(success(BCryptGetProperty(
                       algorithm, BCRYPT_OBJECT_LENGTH,
                       reinterpret_cast<PUCHAR>(&object_bytes),
                       sizeof(object_bytes), &returned, 0)),
                   "BCrypt object length failed");
    replay_require(success(BCryptGetProperty(
                       algorithm, BCRYPT_HASH_LENGTH,
                       reinterpret_cast<PUCHAR>(&digest_bytes),
                       sizeof(digest_bytes), &returned, 0)),
                   "BCrypt digest length failed");
    replay_require(digest_bytes == 32u &&
                       bytes.size() <= std::numeric_limits<ULONG>::max(),
                   "BCrypt SHA-256 shape mismatch");
    std::vector<unsigned char> object(object_bytes);
    std::vector<unsigned char> digest(digest_bytes);
    replay_require(success(BCryptCreateHash(
                       algorithm, &hash, object.data(), object_bytes,
                       nullptr, 0, 0)),
                   "BCryptCreateHash failed");
    replay_require(success(BCryptHashData(
                       hash, const_cast<PUCHAR>(bytes.data()),
                       static_cast<ULONG>(bytes.size()), 0)),
                   "BCryptHashData failed");
    replay_require(success(BCryptFinishHash(
                       hash, digest.data(), digest_bytes, 0)),
                   "BCryptFinishHash failed");
    BCryptDestroyHash(hash);
    hash = nullptr;
    BCryptCloseAlgorithmProvider(algorithm, 0);
    algorithm = nullptr;
    std::ostringstream encoded;
    encoded << std::hex << std::setfill('0');
    for (const unsigned char byte : digest)
      encoded << std::setw(2) << static_cast<unsigned>(byte);
    return encoded.str();
  } catch (...) {
    if (hash != nullptr)
      BCryptDestroyHash(hash);
    if (algorithm != nullptr)
      BCryptCloseAlgorithmProvider(algorithm, 0);
    throw;
  }
}

std::string replay_domain_digest(
    mpz_srcptr base,
    mpz_srcptr step,
    uint64_t origin,
    uint32_t rows,
    const std::vector<uint32_t> &offsets,
    const std::vector<uint8_t> &dispositions) {
  replay_require(dispositions.size() ==
                     static_cast<size_t>(rows) * offsets.size(),
                 "digest disposition cardinality mismatch");
  std::vector<unsigned char> preimage;
  preimage.reserve(dispositions.size() * 125u);
  BigInteger candidate;
  for (uint32_t row = 0u; row < rows; ++row) {
    for (uint32_t rank = 0u; rank < offsets.size(); ++rank) {
      const uint64_t hazard = origin + row;
      const uint32_t ordinal =
          row * static_cast<uint32_t>(offsets.size()) + rank;
      replay_candidate(candidate.value, base, step, hazard, offsets[rank]);
      replay_append_u64(&preimage, hazard);
      replay_append_u32(&preimage, row);
      replay_append_u32(&preimage, rank);
      replay_append_u32(&preimage, offsets[rank]);
      replay_append_u32(&preimage, ordinal);
      replay_append_768(&preimage, candidate.value);
      preimage.push_back(dispositions[ordinal]);
    }
  }
  return replay_sha256(preimage);
}

Options replay_pipeline_options(const Configuration &config) {
  Options options;
  options.mode = "gpu-crt";
  options.fermat_core = "cgbn-window";
  options.sieve_core = "window";
  options.crt_pattern = "fixed";
  options.crt_file = config.crt_file.string();
  options.prime_cache = config.prime_cache;
  options.hash_hex = config.hash_hex;
  options.fermat_window_bits = 5u;
  options.cgbn_tpi = 8u;
  options.device = static_cast<int>(config.device);
  options.shift = kCanonicalShift;
  options.sieve_primes = config.sieve_primes;
  options.sieve_primes_explicit = true;
  options.hazards = config.rows;
  options.hazards_explicit = true;
  options.target_merit = std::ldexp(
      static_cast<double>(kCanonicalTargetQ48), -48);
  options.exact_target_override = kCanonicalTargetQ48;
  options.select_percent = 100.0;
  options.selection_policy = "uniform";
  options.verify = 0u;
  return options;
}

struct CaptureRun {
  HarnessSieveCapture capture;
  double call_wall_seconds = 0.0;
  double sieve_gpu_seconds = 0.0;
};

CaptureRun replay_capture(Pipeline *pipeline, uint64_t origin) {
  pipeline->enable_harness_sieve_capture();
  const auto started = std::chrono::steady_clock::now();
  pipeline->execute(origin, false, true, false);
  const double wall = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - started).count();
  replay_require(!pipeline->harness_capture_sieve_only &&
                     pipeline->harness_sieve_capture.raw_count ==
                         kCanonicalRawCount,
                 "pipeline did not publish a complete harness capture");
  return CaptureRun{pipeline->harness_sieve_capture, wall,
                    pipeline->last_sieve_gpu_seconds};
}

void replay_validate_capture(const Pipeline &pipeline,
                             const HarnessSieveCapture &capture,
                             const IndependentDomain &domain,
                             const Configuration &config) {
  replay_require(capture.origin == config.origin &&
                     capture.raw_count == kCanonicalRawCount &&
                     capture.rows.size() == config.rows &&
                     capture.canonical_offsets == domain.offsets &&
                     capture.dispositions_by_row_rank ==
                         domain.sieve_survives,
                  "capture/oracle domain or sieve disposition mismatch");
  replay_require(capture.d2h_copy_count ==
                         (capture.survivors.empty() ? 5u : 6u) &&
                     capture.explicit_sync_count == 1u,
                 "capture copy/sync receipt is incomplete");
  replay_require(std::isfinite(capture.upstream_d2h_wall_seconds) &&
                     std::isfinite(capture.internal_d2h_wall_seconds) &&
                     std::isfinite(capture.capture_d2h_wall_seconds) &&
                     capture.upstream_d2h_wall_seconds >= 0.0 &&
                     capture.internal_d2h_wall_seconds >= 0.0 &&
                     capture.capture_d2h_wall_seconds ==
                         capture.upstream_d2h_wall_seconds +
                             capture.internal_d2h_wall_seconds,
                 "capture D2H phase timings do not conserve");
  replay_require(mpz_cmp(pipeline.base, domain.base.value) == 0 &&
                     mpz_cmp(pipeline.step_big, domain.step.value) == 0,
                 "capture/oracle CRT base or step mismatch");
  for (const HarnessRowPartition &row : capture.rows) {
    replay_require(row.raw_count == kCanonicalRawCount &&
                       row.sieve_rejected_count + row.survivor_count ==
                           kCanonicalRawCount,
                   "capture row conservation mismatch");
  }
}

size_t replay_key(const HarnessDescriptorIdentity &record,
                  uint32_t raw_count) {
  return static_cast<size_t>(record.descriptor.reserved) * raw_count +
         record.canonical_rank;
}

std::vector<std::vector<HarnessDescriptorIdentity>> replay_rows(
    const HarnessSieveCapture &capture) {
  std::vector<std::vector<HarnessDescriptorIdentity>> rows(
      capture.rows.size());
  for (const HarnessDescriptorIdentity &record : capture.survivors)
    rows[record.descriptor.reserved].push_back(record);
  for (uint32_t row = 0u; row < rows.size(); ++row) {
    std::sort(rows[row].begin(), rows[row].end(),
              [](const HarnessDescriptorIdentity &left,
                 const HarnessDescriptorIdentity &right) {
                return left.canonical_rank < right.canonical_rank;
              });
    replay_require(rows[row].size() == capture.rows[row].survivor_count,
                   "explicit rank scheduling lost a captured survivor");
  }
  return rows;
}

enum class TerminalDisposition : uint8_t {
  kUnassigned = 0u,
  kSieveRejected = 1u,
  kP2Negative = 2u,
  kP25NegativeContinue = 3u,
  kP25Positive = 4u,
  kCanceledAfterP25Positive = 5u
};

constexpr size_t kNoWitness = std::numeric_limits<size_t>::max();

struct RunReceipt {
  std::string mode;
  std::vector<TerminalDisposition> ledger;
  std::vector<uint8_t> row_nonempty;
  std::vector<size_t> witness_keys;
  std::vector<uint32_t> issue_order;
  std::vector<uint32_t> issue_batch_ends;
  size_t synthetic_p2_key = kNoWitness;
  bool synthetic_p2_consumed = false;
  bool synthetic_p2_row_continued = false;
  bool synthetic_p2_followup_issued = false;
  uint64_t p2_tests = 0u;
  uint64_t p25_tests = 0u;
  uint64_t canceled = 0u;
  uint64_t issued_overrun = 0u;
  uint64_t batches = 0u;
  uint64_t capture_d2h_copies = 0u;
  uint64_t capture_explicit_syncs = 0u;
  uint64_t evaluator_h2d_copies = 0u;
  uint64_t evaluator_d2h_copies = 0u;
  uint64_t evaluator_explicit_syncs = 0u;
  double capture_wall_seconds = 0.0;
  double capture_internal_wall_seconds = 0.0;
  double capture_upstream_d2h_wall_seconds = 0.0;
  double capture_internal_d2h_wall_seconds = 0.0;
  double capture_d2h_wall_seconds = 0.0;
  double sieve_gpu_seconds = 0.0;
  double evaluator_wall_seconds = 0.0;
  double evaluator_setup_wall_seconds = 0.0;
  double evaluator_h2d_wall_seconds = 0.0;
  double evaluator_kernel_gpu_seconds = 0.0;
  double evaluator_d2h_wall_seconds = 0.0;
  double p25_wall_seconds = 0.0;
  double total_wall_seconds = 0.0;
};

std::vector<TerminalDisposition> replay_initial_ledger(
    const HarnessSieveCapture &capture) {
  std::vector<TerminalDisposition> ledger(
      capture.dispositions_by_row_rank.size(),
      TerminalDisposition::kUnassigned);
  for (size_t key = 0u; key < ledger.size(); ++key) {
    if (capture.dispositions_by_row_rank[key] == 0u)
      ledger[key] = TerminalDisposition::kSieveRejected;
  }
  return ledger;
}

bool replay_actual_p25(const IndependentDomain &domain,
                       const Configuration &config,
                       const HarnessDescriptorIdentity &record) {
  BigInteger candidate;
  replay_candidate(candidate.value, domain.base.value, domain.step.value,
                   record.descriptor.hazard, record.descriptor.offset);
  return mpz_probab_prime_p(candidate.value, 25) > 0;
}

void replay_add_batch_timing(RunReceipt *run,
                             const HarnessBatchReceipt &batch) {
  ++run->batches;
  run->evaluator_h2d_copies += batch.h2d_copy_count;
  run->evaluator_d2h_copies += batch.d2h_copy_count;
  run->evaluator_explicit_syncs += batch.explicit_sync_count;
  run->evaluator_wall_seconds += batch.total_wall_seconds;
  run->evaluator_setup_wall_seconds += batch.setup_wall_seconds;
  run->evaluator_h2d_wall_seconds += batch.h2d_wall_seconds;
  run->evaluator_kernel_gpu_seconds += batch.kernel_gpu_seconds;
  run->evaluator_d2h_wall_seconds += batch.d2h_wall_seconds;
}

std::array<uint64_t, 6> replay_disposition_counts(const RunReceipt &run) {
  std::array<uint64_t, 6> counts{};
  for (const TerminalDisposition disposition : run.ledger) {
    const size_t index = static_cast<size_t>(disposition);
    replay_require(index < counts.size(),
                   "terminal disposition exceeds receipt domain");
    ++counts[index];
  }
  return counts;
}

std::string replay_ledger_digest(const RunReceipt &run) {
  std::vector<unsigned char> bytes;
  bytes.reserve(run.ledger.size() * 5u);
  for (uint32_t ordinal = 0u; ordinal < run.ledger.size(); ++ordinal) {
    replay_append_u32(&bytes, ordinal);
    bytes.push_back(static_cast<unsigned char>(run.ledger[ordinal]));
  }
  return replay_sha256(bytes);
}

std::vector<size_t> replay_oracle_witnesses(
    const IndependentDomain &domain,
    const Configuration &config) {
  std::vector<size_t> witnesses(config.rows, kNoWitness);
  for (uint32_t row = 0u; row < config.rows; ++row) {
    for (uint32_t rank = 0u; rank < kCanonicalRawCount; ++rank) {
      const size_t key =
          static_cast<size_t>(row) * kCanonicalRawCount + rank;
      if (domain.p25_positive[key] != 0u) {
        witnesses[row] = key;
        break;
      }
    }
  }
  return witnesses;
}

std::string replay_semantic_digest(
    const std::vector<size_t> &witnesses,
    const IndependentDomain &domain,
    const Configuration &config) {
  replay_require(witnesses.size() == config.rows,
                 "semantic witness vector shape mismatch");
  std::vector<unsigned char> preimage;
  preimage.reserve(static_cast<size_t>(config.rows) * 112u);
  BigInteger candidate;
  for (uint32_t row = 0u; row < config.rows; ++row) {
    replay_append_u32(&preimage, row);
    const size_t key = witnesses[row];
    if (key == kNoWitness) {
      preimage.push_back(0u);
      continue;
    }
    replay_require(key / kCanonicalRawCount == row,
                   "semantic witness belongs to a foreign row");
    const uint32_t rank =
        static_cast<uint32_t>(key % kCanonicalRawCount);
    replay_require(domain.p25_positive[key] != 0u,
                   "semantic witness is not P25-positive");
    preimage.push_back(1u);
    replay_append_u32(&preimage, rank);
    replay_append_u32(&preimage, domain.offsets[rank]);
    replay_candidate(candidate.value, domain.base.value, domain.step.value,
                     config.origin + row, domain.offsets[rank]);
    replay_append_768(&preimage, candidate.value);
  }
  return replay_sha256(preimage);
}

std::string replay_schedule_digest(const RunReceipt &run) {
  std::vector<unsigned char> preimage;
  preimage.reserve((run.issue_order.size() +
                    run.issue_batch_ends.size()) * sizeof(uint32_t));
  for (const uint32_t ordinal : run.issue_order)
    replay_append_u32(&preimage, ordinal);
  replay_append_u32(&preimage, UINT32_MAX);
  for (const uint32_t end : run.issue_batch_ends)
    replay_append_u32(&preimage, end);
  return replay_sha256(preimage);
}

void replay_require_digest_match(const std::string &observed,
                                 const std::string &expected,
                                 const char *label) {
  replay_require(observed == expected,
                 std::string(label) + " SHA-256 mismatch");
}

void replay_validate_batch_results(
    const std::vector<HarnessDescriptorIdentity> &records,
    const HarnessBatchReceipt &batch,
    const IndependentDomain &domain) {
  replay_require(records.size() == batch.results.size(),
                 "evaluator result alignment mismatch");
  for (size_t index = 0u; index < records.size(); ++index) {
    const size_t key = replay_key(records[index], kCanonicalRawCount);
    replay_require((batch.results[index] != 0u) ==
                       (domain.p2_positive[key] != 0u),
                   "GPU production evaluator disagrees with independent P2");
  }
}

void replay_validate_run(const RunReceipt &run,
                          const HarnessSieveCapture &capture,
                          const IndependentDomain &domain,
                          const Configuration &config,
                          bool exhaustive) {
  replay_require(run.ledger.size() ==
                     static_cast<size_t>(config.rows) * kCanonicalRawCount &&
                      run.row_nonempty.size() == config.rows &&
                      run.witness_keys.size() == config.rows,
                  "terminal ledger shape mismatch");
  const std::array<uint64_t, 6> counts = replay_disposition_counts(run);
  replay_require(counts[static_cast<size_t>(
                     TerminalDisposition::kUnassigned)] == 0u,
                 "terminal ledger contains an unassigned identity");
  replay_require(std::accumulate(counts.begin(), counts.end(), UINT64_C(0)) ==
                     run.ledger.size(),
                 "terminal ledger conservation mismatch");

  const std::vector<size_t> oracle_witnesses =
      replay_oracle_witnesses(domain, config);
  replay_require(run.witness_keys == oracle_witnesses,
                 "semantic first-witness vector differs from oracle");

  std::vector<uint8_t> issued(run.ledger.size(), 0u);
  replay_require(run.issue_order.size() == run.p2_tests &&
                     run.issue_batch_ends.size() == run.batches &&
                     (!run.issue_batch_ends.empty() ||
                      run.issue_order.empty()) &&
                     (run.issue_batch_ends.empty() ||
                      run.issue_batch_ends.back() == run.issue_order.size()),
                 "issue-order receipt shape mismatch");
  uint32_t batch_begin = 0u;
  for (const uint32_t batch_end : run.issue_batch_ends) {
    replay_require(batch_end > batch_begin &&
                       batch_end <= run.issue_order.size(),
                   "issue batch boundary is empty or out of range");
    uint32_t previous_rank = 0u;
    uint32_t previous_row = 0u;
    bool have_previous = false;
    for (uint32_t index = batch_begin; index < batch_end; ++index) {
      const uint32_t ordinal = run.issue_order[index];
      replay_require(ordinal < run.ledger.size() && issued[ordinal] == 0u,
                     "issue order contains a duplicate/foreign identity");
      issued[ordinal] = 1u;
      if (!exhaustive) {
        const uint32_t row = ordinal / kCanonicalRawCount;
        const uint32_t rank = ordinal % kCanonicalRawCount;
        replay_require(!have_previous || rank > previous_rank ||
                           (rank == previous_rank && row > previous_row),
                       "ON issue batch is not strict rank-major,row-minor");
        previous_rank = rank;
        previous_row = row;
        have_previous = true;
      }
    }
    batch_begin = batch_end;
  }

  uint64_t expected_overrun = 0u;
  for (uint32_t row = 0u; row < config.rows; ++row) {
    const size_t witness = oracle_witnesses[row];
    const bool oracle_nonempty = witness != kNoWitness;
    replay_require((run.row_nonempty[row] != 0u) == oracle_nonempty,
                   "row EMPTY/NONEMPTY differs from independent oracle");
    if (oracle_nonempty)
      replay_require(run.ledger[witness] ==
                         TerminalDisposition::kP25Positive,
                     "canonical witness is absent from terminal ledger");
    for (uint32_t rank = 0u; rank < kCanonicalRawCount; ++rank) {
      const size_t key =
          static_cast<size_t>(row) * kCanonicalRawCount + rank;
      const bool sieve_survivor = domain.sieve_survives[key] != 0u;
      const bool p2 = domain.p2_positive[key] != 0u;
      const bool p25 = domain.p25_positive[key] != 0u;
      const TerminalDisposition disposition = run.ledger[key];
      switch (disposition) {
        case TerminalDisposition::kSieveRejected:
          replay_require(!sieve_survivor,
                         "ledger sieve-rejected an oracle survivor");
          break;
        case TerminalDisposition::kP2Negative:
          replay_require(sieve_survivor && !p2 && issued[key] != 0u,
                         "P2-negative identity contradicts oracle/issue log");
          break;
        case TerminalDisposition::kP25NegativeContinue:
          replay_require(sieve_survivor && !p25 && issued[key] != 0u &&
                             (p2 ||
                              (key == run.synthetic_p2_key &&
                               run.synthetic_p2_consumed)),
                         "P25-negative identity contradicts oracle/issue log");
          break;
        case TerminalDisposition::kP25Positive:
          replay_require(sieve_survivor && p2 && p25 && issued[key] != 0u,
                         "P25-positive identity contradicts oracle/issue log");
          break;
        case TerminalDisposition::kCanceledAfterP25Positive:
          replay_require(!exhaustive && sieve_survivor &&
                             witness != kNoWitness && key > witness &&
                             issued[key] == 0u,
                         "identity canceled without an earlier canonical "
                         "P25 witness in its row");
          break;
        default:
          replay_fail("terminal ledger contains an invalid disposition");
      }
      if (!sieve_survivor)
        replay_require(disposition == TerminalDisposition::kSieveRejected,
                       "oracle sieve reject escaped SIEVE_REJECTED");
      if (!exhaustive && issued[key] != 0u && witness != kNoWitness &&
          key > witness)
        ++expected_overrun;
    }
  }

  const uint64_t p2_from_ledger =
      counts[static_cast<size_t>(TerminalDisposition::kP2Negative)] +
      counts[static_cast<size_t>(TerminalDisposition::kP25NegativeContinue)] +
      counts[static_cast<size_t>(TerminalDisposition::kP25Positive)];
  const uint64_t p25_from_ledger =
      counts[static_cast<size_t>(TerminalDisposition::kP25NegativeContinue)] +
      counts[static_cast<size_t>(TerminalDisposition::kP25Positive)];
  replay_require(run.p2_tests == p2_from_ledger &&
                     run.p25_tests == p25_from_ledger &&
                     run.canceled == counts[static_cast<size_t>(
                                         TerminalDisposition::
                                             kCanceledAfterP25Positive)] &&
                     capture.survivors.size() ==
                         run.p2_tests + run.canceled,
                 "work counters do not conserve against terminal ledger");
  replay_require(exhaustive ? run.issued_overrun == 0u
                            : run.issued_overrun == expected_overrun,
                 "issued-overrun counter differs from identity ledger");
  if (run.synthetic_p2_key != kNoWitness) {
    replay_require(!exhaustive && run.synthetic_p2_consumed &&
                       run.synthetic_p2_row_continued &&
                       run.synthetic_p2_followup_issued &&
                       run.synthetic_p2_key < run.ledger.size() &&
                       domain.p2_positive[run.synthetic_p2_key] == 0u &&
                       domain.p25_positive[run.synthetic_p2_key] == 0u &&
                       run.ledger[run.synthetic_p2_key] ==
                           TerminalDisposition::kP25NegativeContinue,
                   "controller pseudoprime gate did not continue the row");
  }
  replay_require(counts[static_cast<size_t>(
                      TerminalDisposition::kSieveRejected)] +
                      capture.survivors.size() ==
                     run.ledger.size(),
                 "terminal ledger/capture partition mismatch");
}

RunReceipt replay_run_off(Pipeline *pipeline,
                          const IndependentDomain &domain,
                          const Configuration &config) {
  RunReceipt run;
  run.mode = "OFF_EXHAUSTIVE";
  const auto total_started = std::chrono::steady_clock::now();
  const CaptureRun capture_run = replay_capture(pipeline, config.origin);
  replay_validate_capture(*pipeline, capture_run.capture, domain, config);
  run.capture_wall_seconds = capture_run.call_wall_seconds;
  run.capture_internal_wall_seconds =
      capture_run.capture.capture_total_wall_seconds;
  run.capture_upstream_d2h_wall_seconds =
      capture_run.capture.upstream_d2h_wall_seconds;
  run.capture_internal_d2h_wall_seconds =
      capture_run.capture.internal_d2h_wall_seconds;
  run.capture_d2h_wall_seconds =
      capture_run.capture.capture_d2h_wall_seconds;
  run.capture_d2h_copies = capture_run.capture.d2h_copy_count;
  run.capture_explicit_syncs =
      capture_run.capture.explicit_sync_count;
  run.sieve_gpu_seconds = capture_run.sieve_gpu_seconds;
  run.ledger = replay_initial_ledger(capture_run.capture);
  run.row_nonempty.assign(config.rows, 0u);
  run.witness_keys.assign(config.rows, kNoWitness);

  std::vector<HarnessDescriptorIdentity> records =
      capture_run.capture.survivors;
  std::sort(records.begin(), records.end(),
            [](const HarnessDescriptorIdentity &left,
               const HarnessDescriptorIdentity &right) {
               return left.ordinal < right.ordinal;
             });
  for (const HarnessDescriptorIdentity &record : records)
    run.issue_order.push_back(record.ordinal);
  if (!records.empty())
    run.issue_batch_ends.push_back(static_cast<uint32_t>(records.size()));
  const HarnessBatchReceipt batch =
      pipeline->execute_harness_descriptors(config.origin, records);
  if (!records.empty())
    replay_add_batch_timing(&run, batch);
  replay_validate_batch_results(records, batch, domain);
  run.p2_tests = records.size();
  for (size_t index = 0u; index < records.size(); ++index) {
    const size_t key = replay_key(records[index], kCanonicalRawCount);
    if (batch.results[index] == 0u) {
      run.ledger[key] = TerminalDisposition::kP2Negative;
      continue;
    }
    const auto p25_started = std::chrono::steady_clock::now();
    const bool p25 = replay_actual_p25(domain, config, records[index]);
    run.p25_wall_seconds += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - p25_started).count();
    ++run.p25_tests;
    replay_require(p25 == (domain.p25_positive[key] != 0u),
                   "OFF P25 disagrees with independent oracle");
    run.ledger[key] = p25
                          ? TerminalDisposition::kP25Positive
                          : TerminalDisposition::kP25NegativeContinue;
    if (p25) {
      const uint32_t row = records[index].descriptor.reserved;
      run.row_nonempty[row] = 1u;
      if (run.witness_keys[row] == kNoWitness)
        run.witness_keys[row] = key;
    }
  }
  run.total_wall_seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - total_started).count();
  replay_validate_run(run, capture_run.capture, domain, config, true);
  return run;
}

RunReceipt replay_run_on(Pipeline *pipeline,
                          const IndependentDomain &domain,
                          const Configuration &config,
                          bool inject_stale_boundary = false,
                          size_t synthetic_p2_positive_key = kNoWitness) {
  RunReceipt run;
  run.mode = "ON_SPECULATIVE_RETIREMENT";
  const auto total_started = std::chrono::steady_clock::now();
  const CaptureRun capture_run = replay_capture(pipeline, config.origin);
  replay_validate_capture(*pipeline, capture_run.capture, domain, config);
  run.capture_wall_seconds = capture_run.call_wall_seconds;
  run.capture_internal_wall_seconds =
      capture_run.capture.capture_total_wall_seconds;
  run.capture_upstream_d2h_wall_seconds =
      capture_run.capture.upstream_d2h_wall_seconds;
  run.capture_internal_d2h_wall_seconds =
      capture_run.capture.internal_d2h_wall_seconds;
  run.capture_d2h_wall_seconds =
      capture_run.capture.capture_d2h_wall_seconds;
  run.capture_d2h_copies = capture_run.capture.d2h_copy_count;
  run.capture_explicit_syncs =
      capture_run.capture.explicit_sync_count;
  run.sieve_gpu_seconds = capture_run.sieve_gpu_seconds;
  run.ledger = replay_initial_ledger(capture_run.capture);
  run.row_nonempty.assign(config.rows, 0u);
  run.witness_keys.assign(config.rows, kNoWitness);
  run.synthetic_p2_key = synthetic_p2_positive_key;
  std::vector<std::vector<HarnessDescriptorIdentity>> rows =
      replay_rows(capture_run.capture);
  std::vector<size_t> cursors(config.rows, 0u);
  std::vector<uint8_t> active(config.rows, 1u);
  bool stale_fault_injected = false;

  for (;;) {
    bool any_active = false;
    std::vector<HarnessDescriptorIdentity> batch_records;
    for (uint32_t row = 0u; row < config.rows; ++row) {
      if (active[row] == 0u)
        continue;
      if (cursors[row] == rows[row].size()) {
        active[row] = 0u;
        continue;
      }
      any_active = true;
      const size_t end = std::min(
          rows[row].size(), cursors[row] + config.wave_width);
      for (; cursors[row] < end; ++cursors[row])
        batch_records.push_back(rows[row][cursors[row]]);
    }
    if (!any_active)
      break;
    replay_require(!batch_records.empty(),
                   "active rows produced an empty issue batch");
    std::sort(batch_records.begin(), batch_records.end(),
              [](const HarnessDescriptorIdentity &left,
                 const HarnessDescriptorIdentity &right) {
                if (left.canonical_rank != right.canonical_rank)
                  return left.canonical_rank < right.canonical_rank;
                return left.descriptor.reserved < right.descriptor.reserved;
              });
    if (run.synthetic_p2_consumed) {
      const uint32_t synthetic_row = static_cast<uint32_t>(
          run.synthetic_p2_key / kCanonicalRawCount);
      const uint32_t synthetic_rank = static_cast<uint32_t>(
          run.synthetic_p2_key % kCanonicalRawCount);
      run.synthetic_p2_followup_issued =
          run.synthetic_p2_followup_issued ||
          std::any_of(batch_records.begin(), batch_records.end(),
                      [&](const HarnessDescriptorIdentity &record) {
                        return record.descriptor.reserved == synthetic_row &&
                               record.canonical_rank > synthetic_rank;
                      });
    }
    for (const HarnessDescriptorIdentity &record : batch_records)
      run.issue_order.push_back(record.ordinal);
    run.issue_batch_ends.push_back(
        static_cast<uint32_t>(run.issue_order.size()));
    std::vector<HarnessDescriptorIdentity> physical_records = batch_records;
    if (inject_stale_boundary && !stale_fault_injected) {
      ++physical_records.front().descriptor.hazard;
      stale_fault_injected = true;
    }
    HarnessBatchReceipt batch =
        pipeline->execute_harness_descriptors(config.origin, physical_records);
    replay_add_batch_timing(&run, batch);
    replay_validate_batch_results(batch_records, batch, domain);
    bool synthetic_consumed_this_batch = false;
    if (synthetic_p2_positive_key != kNoWitness &&
        !run.synthetic_p2_consumed) {
      for (size_t index = 0u; index < batch_records.size(); ++index) {
        const size_t key =
            replay_key(batch_records[index], kCanonicalRawCount);
        if (key != synthetic_p2_positive_key)
          continue;
        replay_require(batch.results[index] == 0u &&
                           domain.p2_positive[key] == 0u &&
                           domain.p25_positive[key] == 0u,
                       "synthetic P2 source is not physically P2-negative");
        batch.results[index] = 1u;
        run.synthetic_p2_consumed = true;
        synthetic_consumed_this_batch = true;
        break;
      }
    }
    run.p2_tests += batch_records.size();

    std::vector<uint32_t> first_positive_rank(config.rows, UINT32_MAX);
    for (size_t index = 0u; index < batch_records.size(); ++index) {
      const HarnessDescriptorIdentity &record = batch_records[index];
      const size_t key = replay_key(record, kCanonicalRawCount);
      replay_require(run.ledger[key] == TerminalDisposition::kUnassigned,
                     "ON attempted to issue an already-terminal identity");
      if (batch.results[index] == 0u) {
        run.ledger[key] = TerminalDisposition::kP2Negative;
        continue;
      }
      const auto p25_started = std::chrono::steady_clock::now();
      const bool p25 = replay_actual_p25(domain, config, record);
      run.p25_wall_seconds += std::chrono::duration<double>(
          std::chrono::steady_clock::now() - p25_started).count();
      ++run.p25_tests;
      replay_require(p25 == (domain.p25_positive[key] != 0u),
                     "ON P25 disagrees with independent oracle");
      run.ledger[key] = p25
                            ? TerminalDisposition::kP25Positive
                            : TerminalDisposition::kP25NegativeContinue;
      if (p25) {
        const uint32_t row = record.descriptor.reserved;
        first_positive_rank[row] = std::min(
            first_positive_rank[row], record.canonical_rank);
      }
    }

    if (synthetic_consumed_this_batch) {
      const uint32_t synthetic_row = static_cast<uint32_t>(
          synthetic_p2_positive_key / kCanonicalRawCount);
      replay_require(first_positive_rank[synthetic_row] == UINT32_MAX &&
                         active[synthetic_row] != 0u &&
                         cursors[synthetic_row] < rows[synthetic_row].size(),
                     "P25-negative synthetic response retired/exhausted row");
      run.synthetic_p2_row_continued = true;
    }

    for (uint32_t row = 0u; row < config.rows; ++row) {
      if (first_positive_rank[row] == UINT32_MAX)
        continue;
      run.row_nonempty[row] = 1u;
      replay_require(run.witness_keys[row] == kNoWitness,
                     "ON row produced a second semantic retirement witness");
      run.witness_keys[row] =
          static_cast<size_t>(row) * kCanonicalRawCount +
          first_positive_rank[row];
      active[row] = 0u;
      for (const HarnessDescriptorIdentity &record : batch_records) {
        if (record.descriptor.reserved == row &&
            record.canonical_rank > first_positive_rank[row])
          ++run.issued_overrun;
      }
      for (size_t index = cursors[row]; index < rows[row].size(); ++index) {
        const size_t key = replay_key(rows[row][index], kCanonicalRawCount);
        replay_require(run.ledger[key] == TerminalDisposition::kUnassigned,
                       "ON cancel encountered a terminal identity");
        run.ledger[key] =
            TerminalDisposition::kCanceledAfterP25Positive;
        ++run.canceled;
      }
      cursors[row] = rows[row].size();
    }
  }
  replay_require(!inject_stale_boundary || stale_fault_injected,
                 "deterministic stale boundary fault was not injected");
  replay_require(synthetic_p2_positive_key == kNoWitness ||
                     (run.synthetic_p2_consumed &&
                      run.synthetic_p2_followup_issued),
                 "synthetic P2 gate was not consumed followed by later issue");
  run.total_wall_seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - total_started).count();
  replay_validate_run(run, capture_run.capture, domain, config, false);
  return run;
}

template <typename Function>
void replay_expect_throw(Function function, const char *gate) {
  bool rejected = false;
  try {
    function();
  } catch (const std::exception &) {
    rejected = true;
  }
  replay_require(rejected, std::string("fault gate did not reject ") + gate);
}

void replay_fault_gates(Pipeline *pipeline,
                         const HarnessSieveCapture &capture,
                         const IndependentDomain &domain,
                         const Configuration &config,
                         const RunReceipt &off,
                         const std::string &capture_digest,
                         const std::string &oracle_digest) {
  replay_require(!capture.survivors.empty(),
                 "fault gates require a sieve survivor");
  const HarnessDescriptorIdentity valid = capture.survivors.front();
  pipeline->validate_harness_descriptors(config.origin, {valid});
  replay_expect_throw(
      [&] { pipeline->validate_harness_descriptors(
                config.origin, {valid, valid}); },
      "duplicate identity");
  replay_expect_throw(
      [&] {
        HarnessDescriptorIdentity foreign = valid;
        ++foreign.descriptor.offset;
        pipeline->validate_harness_descriptors(config.origin, {foreign});
      },
      "foreign offset");
  replay_expect_throw(
      [&] {
        HarnessDescriptorIdentity stale = valid;
        ++stale.descriptor.hazard;
        pipeline->validate_harness_descriptors(config.origin, {stale});
      },
      "stale hazard");
  replay_expect_throw(
      [&] {
        RunReceipt incomplete = off;
        const size_t key = replay_key(valid, kCanonicalRawCount);
        incomplete.ledger[key] = TerminalDisposition::kUnassigned;
        replay_validate_run(incomplete, capture, domain, config, true);
      },
      "omitted identity");
  replay_expect_throw(
      [&] {
        std::string corrupted = capture_digest;
        corrupted[0] = corrupted[0] == '0' ? '1' : '0';
        replay_require_digest_match(corrupted, oracle_digest,
                                    "capture/oracle domain");
      },
      "digest mismatch");
}

struct FallbackReceipt {
  RunReceipt exhaustive;
  std::string trigger;
};

FallbackReceipt replay_injected_fallback_gate(
    Pipeline *pipeline,
    const IndependentDomain &domain,
    const Configuration &config) {
  std::string trigger;
  try {
    (void)replay_run_on(pipeline, domain, config, true);
    replay_fail("controller-boundary stale injection was not rejected");
  } catch (const std::exception &error) {
    trigger = error.what();
  }
  replay_require(trigger.find("identity/order mismatch") != std::string::npos,
                 "fallback gate caught an unrelated failure: " + trigger);
  RunReceipt fallback = replay_run_off(pipeline, domain, config);
  const std::vector<size_t> oracle = replay_oracle_witnesses(domain, config);
  replay_require_digest_match(
      replay_semantic_digest(fallback.witness_keys, domain, config),
      replay_semantic_digest(oracle, domain, config),
      "fallback/oracle semantics");
  return FallbackReceipt{std::move(fallback), std::move(trigger)};
}

size_t replay_select_pseudoprime_gate_key(
    const HarnessSieveCapture &capture,
    const IndependentDomain &domain,
    const Configuration &config) {
  const std::vector<std::vector<HarnessDescriptorIdentity>> rows =
      replay_rows(capture);
  for (uint32_t row = 0u; row < config.rows; ++row) {
    for (size_t position = config.wave_width - 1u;
         position + 1u < rows[row].size();
         position += config.wave_width) {
      bool earlier_p25 = false;
      for (size_t prior = 0u; prior <= position; ++prior) {
        const size_t prior_key =
            replay_key(rows[row][prior], kCanonicalRawCount);
        earlier_p25 = earlier_p25 ||
                      domain.p25_positive[prior_key] != 0u;
      }
      const size_t key =
          replay_key(rows[row][position], kCanonicalRawCount);
      if (!earlier_p25 && domain.p2_positive[key] == 0u &&
          domain.p25_positive[key] == 0u)
        return key;
    }
  }
  replay_fail(
      "no wave-boundary P2-negative survivor can exercise P25 CONTINUE");
}

RunReceipt replay_pseudoprime_controller_gate(
    Pipeline *pipeline,
    const HarnessSieveCapture &capture,
    const IndependentDomain &domain,
    const Configuration &config) {
  const size_t key =
      replay_select_pseudoprime_gate_key(capture, domain, config);
  RunReceipt gate = replay_run_on(pipeline, domain, config, false, key);
  replay_require(gate.synthetic_p2_consumed &&
                     gate.synthetic_p2_row_continued &&
                     gate.synthetic_p2_followup_issued &&
                     gate.ledger[key] ==
                         TerminalDisposition::kP25NegativeContinue,
                 "controller pseudoprime gate failed its terminal contract");
  return gate;
}

std::string replay_decimal(mpz_srcptr value) {
  char *encoded = mpz_get_str(nullptr, 10, value);
  replay_require(encoded != nullptr, "GMP decimal serialization failed");
  std::string result(encoded);
  void (*free_function)(void *, size_t) = nullptr;
  mp_get_memory_functions(nullptr, nullptr, &free_function);
  free_function(encoded, result.size() + 1u);
  return result;
}

std::string replay_pari_gate(const Configuration &config,
                             const IndependentDomain &domain) {
  if (config.pari_dll.empty())
    return "NOT_RUN";
  frontier_pari::exact_runtime pari(config.pari_dll);
  BigInteger candidate;
  uint64_t checked = 0u;
  for (uint32_t row = 0u; row < config.rows; ++row) {
    for (uint32_t rank = 0u; rank < kCanonicalRawCount; ++rank) {
      const size_t key =
          static_cast<size_t>(row) * kCanonicalRawCount + rank;
      if (domain.p25_positive[key] == 0u)
        continue;
      replay_candidate(candidate.value, domain.base.value, domain.step.value,
                       config.origin + row, domain.offsets[rank]);
      const std::vector<uint64_t> result =
          frontier_pari::exact_runtime::unsigned_integers(
              pari.evaluate("isprime(" + replay_decimal(candidate.value) +
                            ")"));
      replay_require(result.size() == 1u && result[0] == 1u,
                     "PARI rejected a P25-positive oracle identity");
      ++checked;
    }
  }
  return "PASS:" + std::to_string(checked);
}

std::string replay_summary(const Configuration &config,
                            const IndependentDomain &domain,
                            const std::string &digest,
                            const std::string &pari_status,
                            const RunReceipt &off,
                            const RunReceipt &on,
                            const FallbackReceipt &fallback_gate,
                            const RunReceipt &pseudoprime_gate) {
  const auto off_counts = replay_disposition_counts(off);
  const auto on_counts = replay_disposition_counts(on);
  const auto fallback_counts =
      replay_disposition_counts(fallback_gate.exhaustive);
  const std::vector<size_t> oracle_witnesses =
      replay_oracle_witnesses(domain, config);
  const std::string oracle_semantic =
      replay_semantic_digest(oracle_witnesses, domain, config);
  const std::string off_semantic =
      replay_semantic_digest(off.witness_keys, domain, config);
  const std::string on_semantic =
      replay_semantic_digest(on.witness_keys, domain, config);
  const std::string fallback_semantic = replay_semantic_digest(
      fallback_gate.exhaustive.witness_keys, domain, config);
  const std::string pseudoprime_semantic = replay_semantic_digest(
      pseudoprime_gate.witness_keys, domain, config);
  replay_require_digest_match(off_semantic, oracle_semantic,
                              "OFF/oracle semantics");
  replay_require_digest_match(on_semantic, oracle_semantic,
                              "ON/oracle semantics");
  replay_require_digest_match(fallback_semantic, oracle_semantic,
                              "fallback/oracle semantics");
  replay_require_digest_match(pseudoprime_semantic, oracle_semantic,
                              "pseudoprime-gate/oracle semantics");
  const bool external_exact = pari_status.rfind("PASS:", 0u) == 0u;
  const double off_rows_per_second =
      config.rows / off.total_wall_seconds;
  const double on_rows_per_second =
      config.rows / on.total_wall_seconds;
  std::ostringstream output;
  output << std::setprecision(12)
         << "SPEC_RETIREMENT_JSON {"
         << "\"evidence\":\"OFFLINE_COMPONENT_ONLY\","
         << "\"exact_relative_to_p25\":true,"
         << "\"external_exact\":"
         << (external_exact ? "true" : "false") << ','
         << "\"rows\":" << config.rows << ','
         << "\"raw_per_row\":" << kCanonicalRawCount << ','
         << "\"origin\":" << config.origin << ','
         << "\"sieve_primes\":" << config.sieve_primes << ','
         << "\"wave_width\":" << config.wave_width << ','
         << "\"domain_sha256\":\"" << digest << "\","
         << "\"oracle_semantic_sha256\":\"" << oracle_semantic << "\","
         << "\"pari\":\"" << pari_status << "\","
         << "\"oracle_wall_seconds\":"
         << domain.construction_wall_seconds << ','
         << "\"off\":{"
         << "\"wall_seconds\":" << off.total_wall_seconds << ','
         << "\"rows_per_second\":" << off_rows_per_second << ','
         << "\"p2_tests\":" << off.p2_tests << ','
         << "\"p2_per_row\":"
         << static_cast<double>(off.p2_tests) / config.rows << ','
         << "\"p25_tests\":" << off.p25_tests << ','
         << "\"ledger_sha256\":\"" << replay_ledger_digest(off) << "\","
         << "\"semantic_sha256\":\"" << off_semantic << "\","
         << "\"schedule_sha256\":\"" << replay_schedule_digest(off)
         << "\","
         << "\"sieve_rejected\":" << off_counts[1] << ','
         << "\"p2_negative\":" << off_counts[2] << ','
         << "\"p25_negative_continue\":" << off_counts[3] << ','
         << "\"p25_positive\":" << off_counts[4] << ','
         << "\"canceled_after_p25_positive\":" << off_counts[5] << ','
         << "\"capture_wall_seconds\":" << off.capture_wall_seconds << ','
         << "\"capture_internal_wall_seconds\":"
         << off.capture_internal_wall_seconds << ','
         << "\"capture_upstream_d2h_wall_seconds\":"
         << off.capture_upstream_d2h_wall_seconds << ','
         << "\"capture_internal_d2h_wall_seconds\":"
         << off.capture_internal_d2h_wall_seconds << ','
         << "\"capture_d2h_wall_seconds\":"
         << off.capture_d2h_wall_seconds << ','
         << "\"capture_d2h_copies\":" << off.capture_d2h_copies << ','
         << "\"capture_explicit_syncs\":"
         << off.capture_explicit_syncs << ','
         << "\"sieve_gpu_seconds\":" << off.sieve_gpu_seconds << ','
         << "\"evaluator_wall_seconds\":"
         << off.evaluator_wall_seconds << ','
         << "\"evaluator_setup_wall_seconds\":"
         << off.evaluator_setup_wall_seconds << ','
         << "\"evaluator_h2d_wall_seconds\":"
         << off.evaluator_h2d_wall_seconds << ','
         << "\"kernel_gpu_seconds\":"
         << off.evaluator_kernel_gpu_seconds << ','
         << "\"evaluator_d2h_wall_seconds\":"
         << off.evaluator_d2h_wall_seconds << ','
         << "\"evaluator_h2d_copies\":"
         << off.evaluator_h2d_copies << ','
         << "\"evaluator_d2h_copies\":"
         << off.evaluator_d2h_copies << ','
         << "\"evaluator_explicit_syncs\":"
         << off.evaluator_explicit_syncs << ','
         << "\"p25_wall_seconds\":" << off.p25_wall_seconds << ','
         << "\"unattributed_wall_seconds\":"
         << std::max(0.0, off.total_wall_seconds -
                              off.capture_wall_seconds -
                              off.evaluator_wall_seconds -
                              off.p25_wall_seconds) << "},"
         << "\"on\":{"
         << "\"wall_seconds\":" << on.total_wall_seconds << ','
         << "\"rows_per_second\":" << on_rows_per_second << ','
         << "\"p2_tests\":" << on.p2_tests << ','
         << "\"p2_per_row\":"
         << static_cast<double>(on.p2_tests) / config.rows << ','
         << "\"p25_tests\":" << on.p25_tests << ','
         << "\"ledger_sha256\":\"" << replay_ledger_digest(on) << "\","
         << "\"semantic_sha256\":\"" << on_semantic << "\","
         << "\"schedule\":\"rank-major,row-minor per survivor wave\","
         << "\"schedule_sha256\":\"" << replay_schedule_digest(on)
         << "\","
         << "\"sieve_rejected\":" << on_counts[1] << ','
         << "\"p2_negative\":" << on_counts[2] << ','
         << "\"p25_negative_continue\":" << on_counts[3] << ','
         << "\"p25_positive\":" << on_counts[4] << ','
         << "\"canceled_after_p25_positive\":" << on_counts[5] << ','
         << "\"canceled\":" << on.canceled << ','
         << "\"issued_overrun\":" << on.issued_overrun << ','
         << "\"batches\":" << on.batches << ','
         << "\"capture_wall_seconds\":" << on.capture_wall_seconds << ','
         << "\"capture_internal_wall_seconds\":"
         << on.capture_internal_wall_seconds << ','
         << "\"capture_upstream_d2h_wall_seconds\":"
         << on.capture_upstream_d2h_wall_seconds << ','
         << "\"capture_internal_d2h_wall_seconds\":"
         << on.capture_internal_d2h_wall_seconds << ','
         << "\"capture_d2h_wall_seconds\":"
         << on.capture_d2h_wall_seconds << ','
         << "\"capture_d2h_copies\":" << on.capture_d2h_copies << ','
         << "\"capture_explicit_syncs\":"
         << on.capture_explicit_syncs << ','
         << "\"sieve_gpu_seconds\":" << on.sieve_gpu_seconds << ','
         << "\"evaluator_wall_seconds\":"
         << on.evaluator_wall_seconds << ','
         << "\"evaluator_setup_wall_seconds\":"
         << on.evaluator_setup_wall_seconds << ','
         << "\"evaluator_h2d_wall_seconds\":"
         << on.evaluator_h2d_wall_seconds << ','
         << "\"kernel_gpu_seconds\":"
         << on.evaluator_kernel_gpu_seconds << ','
         << "\"evaluator_d2h_wall_seconds\":"
         << on.evaluator_d2h_wall_seconds << ','
         << "\"evaluator_h2d_copies\":"
         << on.evaluator_h2d_copies << ','
         << "\"evaluator_d2h_copies\":"
         << on.evaluator_d2h_copies << ','
         << "\"evaluator_explicit_syncs\":"
         << on.evaluator_explicit_syncs << ','
         << "\"p25_wall_seconds\":" << on.p25_wall_seconds << ','
         << "\"unattributed_wall_seconds\":"
         << std::max(0.0, on.total_wall_seconds -
                              on.capture_wall_seconds -
                              on.evaluator_wall_seconds -
                              on.p25_wall_seconds) << "},"
         << "\"fallback_gate\":{"
         << "\"executed\":true,"
         << "\"trigger\":\"stale-controller-boundary\","
         << "\"wall_seconds\":"
         << fallback_gate.exhaustive.total_wall_seconds << ','
         << "\"p2_tests\":" << fallback_gate.exhaustive.p2_tests << ','
         << "\"p25_tests\":" << fallback_gate.exhaustive.p25_tests << ','
         << "\"ledger_sha256\":\""
         << replay_ledger_digest(fallback_gate.exhaustive) << "\","
         << "\"semantic_sha256\":\"" << fallback_semantic << "\","
         << "\"schedule_sha256\":\""
         << replay_schedule_digest(fallback_gate.exhaustive) << "\","
         << "\"sieve_rejected\":" << fallback_counts[1] << ','
         << "\"p2_negative\":" << fallback_counts[2] << ','
         << "\"p25_negative_continue\":" << fallback_counts[3] << ','
         << "\"p25_positive\":" << fallback_counts[4] << ','
         << "\"canceled_after_p25_positive\":"
         << fallback_counts[5] << ','
         << "\"capture_wall_seconds\":"
         << fallback_gate.exhaustive.capture_wall_seconds << ','
         << "\"capture_internal_wall_seconds\":"
         << fallback_gate.exhaustive.capture_internal_wall_seconds << ','
         << "\"capture_upstream_d2h_wall_seconds\":"
         << fallback_gate.exhaustive.capture_upstream_d2h_wall_seconds << ','
         << "\"capture_internal_d2h_wall_seconds\":"
         << fallback_gate.exhaustive.capture_internal_d2h_wall_seconds << ','
         << "\"capture_d2h_wall_seconds\":"
         << fallback_gate.exhaustive.capture_d2h_wall_seconds << ','
         << "\"capture_d2h_copies\":"
         << fallback_gate.exhaustive.capture_d2h_copies << ','
         << "\"capture_explicit_syncs\":"
         << fallback_gate.exhaustive.capture_explicit_syncs << ','
         << "\"sieve_gpu_seconds\":"
         << fallback_gate.exhaustive.sieve_gpu_seconds << ','
         << "\"evaluator_wall_seconds\":"
         << fallback_gate.exhaustive.evaluator_wall_seconds << ','
         << "\"evaluator_setup_wall_seconds\":"
         << fallback_gate.exhaustive.evaluator_setup_wall_seconds << ','
         << "\"evaluator_h2d_wall_seconds\":"
         << fallback_gate.exhaustive.evaluator_h2d_wall_seconds << ','
         << "\"kernel_gpu_seconds\":"
         << fallback_gate.exhaustive.evaluator_kernel_gpu_seconds << ','
         << "\"evaluator_d2h_wall_seconds\":"
         << fallback_gate.exhaustive.evaluator_d2h_wall_seconds << ','
         << "\"evaluator_h2d_copies\":"
         << fallback_gate.exhaustive.evaluator_h2d_copies << ','
         << "\"evaluator_d2h_copies\":"
         << fallback_gate.exhaustive.evaluator_d2h_copies << ','
         << "\"evaluator_explicit_syncs\":"
         << fallback_gate.exhaustive.evaluator_explicit_syncs << ','
         << "\"p25_wall_seconds\":"
         << fallback_gate.exhaustive.p25_wall_seconds << ','
         << "\"unattributed_wall_seconds\":"
         << std::max(0.0, fallback_gate.exhaustive.total_wall_seconds -
                              fallback_gate.exhaustive.capture_wall_seconds -
                              fallback_gate.exhaustive.evaluator_wall_seconds -
                              fallback_gate.exhaustive.p25_wall_seconds)
         << "},"
         << "\"pseudoprime_controller_gate\":{"
         << "\"executed\":true,"
         << "\"injected_ordinal\":"
         << pseudoprime_gate.synthetic_p2_key << ','
         << "\"row\":"
         << pseudoprime_gate.synthetic_p2_key / kCanonicalRawCount << ','
         << "\"rank\":"
         << pseudoprime_gate.synthetic_p2_key % kCanonicalRawCount << ','
         << "\"physical_p2_negative\":true,"
         << "\"injected_p2_positive\":true,"
         << "\"p25_negative_continue\":true,"
         << "\"row_continued\":"
         << (pseudoprime_gate.synthetic_p2_row_continued ? "true" : "false")
         << ','
         << "\"later_issue_observed\":"
         << (pseudoprime_gate.synthetic_p2_followup_issued ? "true" : "false")
         << ','
         << "\"semantic_sha256\":\"" << pseudoprime_semantic << "\","
         << "\"schedule_sha256\":\""
         << replay_schedule_digest(pseudoprime_gate) << "\","
         << "\"wall_seconds\":"
         << pseudoprime_gate.total_wall_seconds << "},"
         << "\"wall_speedup\":"
         << off.total_wall_seconds / on.total_wall_seconds << ','
         << "\"physical_p2_reduction\":"
         << (off.p2_tests == 0u
                 ? 0.0
                 : 1.0 - static_cast<double>(on.p2_tests) /
                             static_cast<double>(off.p2_tests))
         << "}";
  return output.str();
}

int replay_main(int argc, char **argv) {
  const Configuration config = parse_replay_configuration(argc, argv);
  IndependentDomain domain = replay_build_independent_domain(config);
  Pipeline pipeline(replay_pipeline_options(config));
  pipeline.initialize();

  const CaptureRun audit_capture = replay_capture(&pipeline, config.origin);
  replay_validate_capture(pipeline, audit_capture.capture, domain, config);
  const std::string capture_digest = replay_domain_digest(
      pipeline.base, pipeline.step_big, config.origin, config.rows,
      audit_capture.capture.canonical_offsets,
      audit_capture.capture.dispositions_by_row_rank);
  const std::string oracle_digest = replay_domain_digest(
      domain.base.value, domain.step.value, config.origin, config.rows,
      domain.offsets, domain.sieve_survives);
  replay_require_digest_match(capture_digest, oracle_digest,
                              "capture/oracle domain");
  const RunReceipt off = replay_run_off(&pipeline, domain, config);
  replay_fault_gates(&pipeline, audit_capture.capture, domain, config, off,
                     capture_digest, oracle_digest);
  const FallbackReceipt fallback_gate =
      replay_injected_fallback_gate(&pipeline, domain, config);
  const RunReceipt pseudoprime_gate = replay_pseudoprime_controller_gate(
      &pipeline, audit_capture.capture, domain, config);
  const std::string pari_status = replay_pari_gate(config, domain);

  RunReceipt on;
  try {
    on = replay_run_on(&pipeline, domain, config);
  } catch (const std::exception &error) {
    const RunReceipt fallback = replay_run_off(&pipeline, domain, config);
    const auto fallback_counts = replay_disposition_counts(fallback);
    const std::string fallback_semantic = replay_semantic_digest(
        fallback.witness_keys, domain, config);
    replay_require_digest_match(
        fallback_semantic,
        replay_semantic_digest(replay_oracle_witnesses(domain, config),
                               domain, config),
        "emergency fallback/oracle semantics");
    std::cerr << "ON_FAIL_FALLBACK_EXECUTED exact_relative_to_p25=1"
              << " p2_tests=" << fallback.p2_tests
              << " p25_tests=" << fallback.p25_tests
              << " ledger_sha256=" << replay_ledger_digest(fallback)
              << " semantic_sha256=" << fallback_semantic
              << " sieve_rejected=" << fallback_counts[1]
              << " p2_negative=" << fallback_counts[2]
              << " p25_negative=" << fallback_counts[3]
              << " p25_positive=" << fallback_counts[4]
              << " wall_seconds=" << fallback.total_wall_seconds
              << " capture_wall_seconds=" << fallback.capture_wall_seconds
              << " capture_internal_wall_seconds="
              << fallback.capture_internal_wall_seconds
              << " capture_upstream_d2h_wall_seconds="
              << fallback.capture_upstream_d2h_wall_seconds
              << " capture_internal_d2h_wall_seconds="
              << fallback.capture_internal_d2h_wall_seconds
              << " capture_d2h_wall_seconds="
              << fallback.capture_d2h_wall_seconds
              << " capture_d2h_copies=" << fallback.capture_d2h_copies
              << " capture_syncs=" << fallback.capture_explicit_syncs
              << " evaluator_wall_seconds="
              << fallback.evaluator_wall_seconds
              << " evaluator_h2d_copies="
              << fallback.evaluator_h2d_copies
              << " evaluator_d2h_copies="
              << fallback.evaluator_d2h_copies
              << " evaluator_syncs="
              << fallback.evaluator_explicit_syncs
              << " p25_wall_seconds=" << fallback.p25_wall_seconds
              << " unattributed_wall_seconds="
              << std::max(0.0, fallback.total_wall_seconds -
                                   fallback.capture_wall_seconds -
                                   fallback.evaluator_wall_seconds -
                                   fallback.p25_wall_seconds)
              << " reason=" << error.what() << '\n';
    throw;
  }

  const std::string summary = replay_summary(
      config, domain, oracle_digest, pari_status, off, on, fallback_gate,
      pseudoprime_gate);
  std::cout << "FAULT_GATES PASS duplicate foreign stale omission digest "
               "controller_boundary_fallback pseudoprime_p25_continue\n";
  std::cout << "PARI_STATUS " << pari_status << '\n';
  for (uint32_t row = 0u; row < config.rows; ++row) {
    for (uint32_t rank = 0u; rank < kCanonicalRawCount; ++rank) {
      const size_t key =
          static_cast<size_t>(row) * kCanonicalRawCount + rank;
      if (domain.p25_positive[key] != 0u) {
        std::cout << "ORACLE_PRIME hazard=" << config.origin + row
                  << " row=" << row << " rank=" << rank
                  << " offset=" << domain.offsets[rank] << '\n';
      }
    }
  }
  std::cout << summary << '\n';
  if (!config.receipt_path.empty()) {
    std::ofstream receipt(config.receipt_path,
                          std::ios::out | std::ios::trunc);
    replay_require(static_cast<bool>(receipt),
                   "cannot open replay receipt");
    receipt << "FAULT_GATES PASS\n"
            << "PARI_STATUS " << pari_status << '\n'
            << summary << '\n';
  }
  return EXIT_SUCCESS;
}

}  // namespace speculative_retirement_replay

int main(int argc, char **argv) {
  try {
    return speculative_retirement_replay::replay_main(argc, argv);
  } catch (const std::exception &error) {
    std::cerr << "SPEC_RETIREMENT_FAIL " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}

// SPDX-License-Identifier: GPL-3.0-or-later
// E03c3 default-off executor falsifier.  This file is intentionally not wired
// into any production build or runtime path.

#include "MinimumMeritBatchedFrontier.h"

#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <gmp.h>
#include <cgbn/cgbn.h>

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <bcrypt.h>
#pragma comment(lib, "bcrypt.lib")

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mm = gapminer::minimum_merit;
namespace cg = cooperative_groups;

namespace {

constexpr std::uint32_t kBits = 768u;
constexpr std::uint32_t kTpi = 4u;
constexpr std::uint32_t kBlockThreads = 128u;
constexpr std::uint32_t kRangeBlockThreads = 32u;
constexpr std::uint32_t kWindowBits = 5u;
constexpr std::uint32_t kQueriesPerRange = 8u;
constexpr std::uint32_t kDefaultQueryCapacity = 4096u;
constexpr std::uint64_t kGeneration = UINT64_C(0xE03C300000000001);
constexpr std::uint64_t kUnavailableSpan = ~UINT64_C(0);
constexpr std::uint64_t kFnvOffset = UINT64_C(1469598103934665603);
constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);
constexpr std::size_t kC4FixtureBytes = 2355242u;
constexpr std::size_t kC4CommonBytes = 18122u;
constexpr std::size_t kC4RecordBytes = 1082u;
constexpr std::size_t kC4ModulusOffset = 16u;
constexpr std::size_t kC4PassOffset = kC4RecordBytes - 4u;
constexpr std::size_t kC4ModulusBytes = 96u;
constexpr std::uint32_t kC4Records = 2160u;
constexpr char kC4FixtureSha256[] =
    "3ae80b3f690234f9e3bb056243a09e6cb54c2bb652f9d3cf4e535e19a8557f5c";

struct CgbnParameters {
  static constexpr std::uint32_t TPB = kBlockThreads;
  static constexpr std::uint32_t MAX_ROTATION = 4u;
  static constexpr std::uint32_t SHM_LIMIT = 0u;
  static constexpr bool CONSTANT_TIME = false;
};

void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

void cuda_require(cudaError_t status, const char* where) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(where) + ": " +
                             cudaGetErrorString(status));
  }
}

std::uint64_t parse_u64(const char* text, const char* name,
                        std::uint64_t minimum, std::uint64_t maximum) {
  require(text != nullptr && *text != '\0', std::string("missing ") + name);
  char* end = nullptr;
  const unsigned long long value = std::strtoull(text, &end, 10);
  require(end != text && *end == '\0' && value >= minimum && value <= maximum,
          std::string("invalid ") + name);
  return static_cast<std::uint64_t>(value);
}

const char* argument(int argc, char** argv, const char* name) {
  for (int index = 1; index + 1 < argc; ++index)
    if (std::strcmp(argv[index], name) == 0) return argv[index + 1];
  return nullptr;
}

std::uint32_t read_u32(const unsigned char* bytes) {
  return static_cast<std::uint32_t>(bytes[0]) |
      static_cast<std::uint32_t>(bytes[1]) << 8u |
      static_cast<std::uint32_t>(bytes[2]) << 16u |
      static_cast<std::uint32_t>(bytes[3]) << 24u;
}

std::vector<unsigned char> read_c4_fixture(const char* path) {
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  require(stream.good(), "C4 fixture open failed");
  const std::streamoff length = stream.tellg();
  require(length == static_cast<std::streamoff>(kC4FixtureBytes),
          "C4 fixture length mismatch");
  stream.seekg(0);
  std::vector<unsigned char> bytes(kC4FixtureBytes);
  stream.read(reinterpret_cast<char*>(bytes.data()), length);
  require(stream.good(), "C4 fixture read failed");
  return bytes;
}

std::string sha256_hex(const std::vector<unsigned char>& bytes) {
  BCRYPT_ALG_HANDLE algorithm = nullptr;
  BCRYPT_HASH_HANDLE hash = nullptr;
  DWORD object_bytes = 0u, digest_bytes = 0u, copied = 0u;
  NTSTATUS status = BCryptOpenAlgorithmProvider(
      &algorithm, BCRYPT_SHA256_ALGORITHM, nullptr, 0);
  require(status >= 0, "BCryptOpenAlgorithmProvider failed");
  try {
    status = BCryptGetProperty(
        algorithm, BCRYPT_OBJECT_LENGTH,
        reinterpret_cast<PUCHAR>(&object_bytes), sizeof(object_bytes),
        &copied, 0);
    require(status >= 0 && copied == sizeof(object_bytes),
            "BCrypt object length failed");
    status = BCryptGetProperty(
        algorithm, BCRYPT_HASH_LENGTH,
        reinterpret_cast<PUCHAR>(&digest_bytes), sizeof(digest_bytes),
        &copied, 0);
    require(status >= 0 && digest_bytes == 32u,
            "BCrypt digest length failed");
    std::vector<unsigned char> object(object_bytes);
    std::array<unsigned char, 32> digest{};
    status = BCryptCreateHash(algorithm, &hash, object.data(), object_bytes,
                              nullptr, 0, 0);
    require(status >= 0, "BCryptCreateHash failed");
    status = BCryptHashData(hash, const_cast<PUCHAR>(bytes.data()),
                            static_cast<ULONG>(bytes.size()), 0);
    require(status >= 0, "BCryptHashData failed");
    status = BCryptFinishHash(hash, digest.data(), digest_bytes, 0);
    require(status >= 0, "BCryptFinishHash failed");
    BCryptDestroyHash(hash);
    hash = nullptr;
    BCryptCloseAlgorithmProvider(algorithm, 0);
    algorithm = nullptr;
    std::ostringstream out;
    out << std::hex << std::setfill('0');
    for (const unsigned char byte : digest)
      out << std::setw(2) << static_cast<unsigned>(byte);
    return out.str();
  } catch (...) {
    if (hash != nullptr) BCryptDestroyHash(hash);
    if (algorithm != nullptr) BCryptCloseAlgorithmProvider(algorithm, 0);
    throw;
  }
}

std::uint64_t q48(std::uint64_t integer) {
  require(integer <= (std::numeric_limits<std::uint64_t>::max() >> 48u),
          "Q48 integer overflow");
  return integer << 48u;
}

void mpz_set_u64(mpz_t output, std::uint64_t value) {
  mpz_import(output, 1u, -1, sizeof(value), 0, 0, &value);
}

std::uint64_t mpz_get_u64(mpz_srcptr value) {
  std::uint64_t output = 0u;
  std::size_t count = 0u;
  mpz_export(&output, &count, -1, sizeof(output), 0, 0, value);
  require(count <= 1u, "mpz value does not fit uint64");
  return output;
}

void canonical_log2_q(mpz_t output, mpz_srcptr source, unsigned accuracy) {
  mpz_t temporary;
  mpz_t normalized;
  mpz_inits(temporary, normalized, nullptr);
  mpz_set(normalized, source);
  const std::uint64_t integer_log = mpz_sizeinbase(normalized, 2u) - 1u;
  mpz_set_u64(output, integer_log);
  unsigned bits = 0u;
  const mp_bitcnt_t shift =
      static_cast<mp_bitcnt_t>(accuracy + integer_log);
  mpz_mul_2exp(output, output, accuracy);
  mpz_mul_2exp(normalized, normalized, accuracy);
  for (;;) {
    mpz_fdiv_q_2exp(temporary, normalized, shift);
    while (mpz_get_u64(temporary) < 2u && bits <= accuracy) {
      mpz_mul(normalized, normalized, normalized);
      mpz_fdiv_q_2exp(normalized, normalized, shift);
      mpz_fdiv_q_2exp(temporary, normalized, shift);
      ++bits;
    }
    if (bits > accuracy) break;
    mpz_set_ui(temporary, 1u);
    mpz_mul_2exp(temporary, temporary, accuracy - bits);
    mpz_add(output, output, temporary);
    mpz_fdiv_q_2exp(normalized, normalized, 1u);
  }
  mpz_clears(normalized, temporary, nullptr);
}

std::uint64_t canonical_target_size(mpz_srcptr start,
                                    std::uint64_t difficulty_q48) {
  mpz_t logarithm;
  mpz_t difficulty;
  mpz_t divisor;
  mpz_inits(logarithm, difficulty, divisor, nullptr);
  canonical_log2_q(logarithm, start, 64u);
  mpz_set_u64(difficulty, difficulty_q48);
  require(mpz_set_str(divisor, "171547652b82fe1777d0ffda0d23a", 16) == 0,
          "canonical log2(e) constant rejected");
  mpz_mul(logarithm, logarithm, difficulty);
  mpz_fdiv_q(logarithm, logarithm, divisor);
  const std::uint64_t output = mpz_get_u64(logarithm);
  mpz_clears(divisor, difficulty, logarithm, nullptr);
  return output;
}

std::uint64_t safe_span(mpz_srcptr left, std::uint64_t target_q48) {
  const std::uint64_t target = canonical_target_size(left, target_q48);
  const std::uint64_t raw = target > 2u ? target - 2u : 0u;
  return raw & ~UINT64_C(1);
}

void seed_value(mpz_t value, std::uint64_t state) {
  mpz_set_ui(value, 0u);
  mpz_setbit(value, kBits - 1u);
  mpz_setbit(value, 0u);
  for (unsigned i = 0u; i != 14u; ++i) {
    state = state * UINT64_C(6364136223846793005) +
            UINT64_C(1442695040888963407);
    mpz_setbit(value, 1u + static_cast<unsigned>(state % (kBits - 2u)));
  }
}

bool gmp_euler_jacobi(mpz_srcptr modulus) {
  mpz_t exponent;
  mpz_t residue;
  mpz_t wanted;
  mpz_inits(exponent, residue, wanted, nullptr);
  mpz_sub_ui(exponent, modulus, 1u);
  mpz_fdiv_q_2exp(exponent, exponent, 1u);
  mpz_set_ui(residue, 2u);
  mpz_powm(residue, residue, exponent, modulus);
  const unsigned modulo_eight = static_cast<unsigned>(mpz_fdiv_ui(modulus, 8u));
  if (modulo_eight == 1u || modulo_eight == 7u) {
    mpz_set_ui(wanted, 1u);
  } else {
    mpz_sub_ui(wanted, modulus, 1u);
  }
  const bool pass = mpz_cmp(residue, wanted) == 0;
  mpz_clears(wanted, residue, exponent, nullptr);
  return pass;
}

std::uint64_t mix(std::uint64_t digest, std::uint64_t value) {
  for (unsigned byte = 0u; byte != 8u; ++byte) {
    digest ^= static_cast<std::uint8_t>(value >> (byte * 8u));
    digest *= kFnvPrime;
  }
  return digest;
}

std::string device_uuid(const cudaUUID_t& uuid) {
  std::ostringstream out;
  out << "GPU-" << std::hex << std::setfill('0');
  for (unsigned i = 0u; i != 16u; ++i) {
    if (i == 4u || i == 6u || i == 8u || i == 10u) out << '-';
    out << std::setw(2)
        << static_cast<unsigned>(static_cast<unsigned char>(uuid.bytes[i]));
  }
  return out.str();
}

struct SpanFixture {
  mm::BatchedFrontierRange input;
  std::uint64_t target_q48 = 0u;
  std::vector<std::uint8_t> truth;
  std::vector<std::uint64_t> safe_spans;
  mpz_t left;
  mpz_t right;
  mpz_t base;

  SpanFixture() { mpz_inits(left, right, base, nullptr); }
  ~SpanFixture() { mpz_clears(base, right, left, nullptr); }
  SpanFixture(const SpanFixture&) = delete;
  SpanFixture& operator=(const SpanFixture&) = delete;
};

const std::array<unsigned, 25> kSmallPrimes = {
    3u, 5u, 7u, 11u, 13u, 17u, 19u, 23u, 29u, 31u,
    37u, 41u, 43u, 47u, 53u, 59u, 61u, 67u, 71u, 73u,
    79u, 83u, 89u, 97u, 101u};

std::unique_ptr<SpanFixture> make_span(std::uint64_t identity,
                                       std::uint64_t target_q48,
                                       std::uint64_t seed_state) {
  std::unique_ptr<SpanFixture> span(new SpanFixture());
  span->input.identity = identity;
  span->input.left_anchor = 0u;
  span->input.left_proof = mm::EndpointProof::exact_prime;
  span->input.right_proof = mm::EndpointProof::exact_prime;
  span->target_q48 = target_q48;

  mpz_t seed;
  mpz_t right_seed;
  mpz_t delta;
  mpz_t value;
  mpz_inits(seed, right_seed, delta, value, nullptr);
  seed_value(seed, seed_state);
  mpz_nextprime(span->left, seed);
  require(mpz_sizeinbase(span->left, 2u) == kBits,
          "left anchor width drifted");
  const std::uint64_t target_size =
      canonical_target_size(span->left, target_q48);
  const std::uint64_t requested_width =
      std::max<std::uint64_t>(4096u, target_size * 2u + 128u);
  mpz_add_ui(right_seed, span->left,
             static_cast<unsigned long>(requested_width));
  mpz_nextprime(span->right, right_seed);
  mpz_sub(delta, span->right, span->left);
  require(mpz_fits_ulong_p(delta) != 0, "span width overflow");
  span->input.right_anchor = static_cast<std::uint64_t>(mpz_get_ui(delta));
  require(span->input.right_anchor <= UINT32_MAX &&
              (span->input.right_anchor & 1u) == 0u,
          "span offset cannot be materialized with add_ui32");

  span->safe_spans.push_back(safe_span(span->left, target_q48));
  for (std::uint64_t position = 2u;
       position < span->input.right_anchor; position += 2u) {
    std::uint64_t factor = 0u;
    for (const unsigned prime : kSmallPrimes) {
      const std::uint64_t residue =
          (static_cast<std::uint64_t>(mpz_fdiv_ui(span->left, prime)) +
           position % prime) % prime;
      if (residue == 0u) {
        factor = prime;
        break;
      }
    }
    span->input.candidates.push_back({position, factor});
    mpz_add_ui(value, span->left, static_cast<unsigned long>(position));
    span->safe_spans.push_back(safe_span(value, target_q48));
    if (factor != 0u) {
      span->truth.push_back(0u);
    } else {
      span->truth.push_back(mpz_probab_prime_p(value, 25) > 0 ? 1u : 0u);
    }
  }
  mpz_clears(value, delta, right_seed, seed, nullptr);
  return span;
}

std::vector<std::unique_ptr<SpanFixture>> load_c4_unique_spans(
    const char* fixture_path, std::uint64_t target_q48) {
  const std::vector<unsigned char> bytes = read_c4_fixture(fixture_path);
  require(sha256_hex(bytes) == kC4FixtureSha256,
          "C4 fixture SHA-256 mismatch");
  require(std::equal(bytes.begin(), bytes.begin() + 8u,
                     std::array<unsigned char, 8>{
                         'E','0','3','D','R','N','C','4'}.begin()) &&
              read_u32(bytes.data() + 8u) == 1u &&
              read_u32(bytes.data() + 16u) == kC4Records &&
              read_u32(bytes.data() + 36u) == kC4ModulusBytes &&
              read_u32(bytes.data() + 40u) == 767u,
          "C4 fixture header mismatch");
  const std::uint32_t first_hazard = read_u32(bytes.data() + 48u);
  const std::uint32_t scan_begin = read_u32(bytes.data() + 52u);
  const std::uint32_t scan_end = read_u32(bytes.data() + 56u);
  require(scan_begin < scan_end, "C4 scan geometry mismatch");

  std::vector<std::unique_ptr<SpanFixture>> unique;
  mpz_t modulus;
  mpz_t coordinate;
  mpz_t delta;
  mpz_t edge;
  mpz_t observed_base;
  mpz_inits(modulus, coordinate, delta, edge, observed_base, nullptr);
  std::uint32_t previous_row = UINT32_MAX;
  std::uint64_t canonical_primes = 0u;
  for (std::uint32_t i = 0u; i < kC4Records; ++i) {
    const std::size_t record = kC4CommonBytes + i * kC4RecordBytes;
    const std::uint32_t row = read_u32(bytes.data() + record);
    const std::uint32_t hazard = read_u32(bytes.data() + record + 4u);
    const std::uint32_t offset = read_u32(bytes.data() + record + 8u);
    const std::uint32_t pass = read_u32(bytes.data() + record + kC4PassOffset);
    require(hazard == first_hazard + row && pass <= 1u,
            "C4 record identity mismatch");
    mpz_import(modulus, kC4ModulusBytes, -1, 1u, 0, 0,
               bytes.data() + record + kC4ModulusOffset);
    require(mpz_sizeinbase(modulus, 2u) == kBits && mpz_odd_p(modulus),
            "C4 modulus width/parity mismatch");
    mpz_sub_ui(observed_base, modulus, offset);
    if (unique.empty() || row != previous_row) {
      require(unique.empty() || row == previous_row + 1u,
              "C4 rows are not contiguous");
      unique.emplace_back(new SpanFixture());
      SpanFixture& span = *unique.back();
      span.input.identity = hazard;
      span.input.left_anchor = 0u;
      span.input.left_proof = mm::EndpointProof::exact_prime;
      span.input.right_proof = mm::EndpointProof::exact_prime;
      span.target_q48 = target_q48;
      mpz_set(span.base, observed_base);
      mpz_add_ui(edge, span.base, scan_begin);
#if __GNU_MP_VERSION > 6 || \
    (__GNU_MP_VERSION == 6 && __GNU_MP_VERSION_MINOR >= 3)
      require(mpz_prevprime(span.left, edge) != 0,
              "C4 left anchor construction failed");
#else
#error "E03c3 real-C4 executor requires GMP 6.3 or newer"
#endif
      previous_row = row;
    }
    SpanFixture& span = *unique.back();
    require(mpz_cmp(span.base, observed_base) == 0,
            "C4 row base drifted");
    mpz_sub(delta, modulus, span.left);
    require(mpz_fits_ulong_p(delta) != 0,
            "C4 candidate coordinate overflow");
    const std::uint64_t position = mpz_get_u64(delta);
    require(position <= UINT32_MAX &&
                (span.input.candidates.empty() ||
                 position > span.input.candidates.back().position),
            "C4 candidate coordinates are not strictly ordered");
    const bool canonical = mpz_probab_prime_p(modulus, 25) > 0;
    require(canonical == (pass != 0u),
            "C4 signed-Euler verdict differs from canonical GMP truth");
    canonical_primes += canonical;
    span.input.candidates.push_back({position, 0u});
    span.truth.push_back(canonical ? 1u : 0u);
  }

  for (const auto& owned : unique) {
    SpanFixture& span = *owned;
    mpz_add_ui(edge, span.base, static_cast<unsigned long>(scan_end - 1u));
    mpz_nextprime(span.right, edge);
    require(mpz_probab_prime_p(span.left, 25) > 0 &&
                mpz_probab_prime_p(span.right, 25) > 0,
            "C4 endpoint predicate rejected");
    mpz_sub(delta, span.right, span.left);
    span.input.right_anchor = mpz_get_u64(delta);
    require(span.input.right_anchor <= UINT32_MAX &&
                (span.input.right_anchor & 1u) == 0u,
            "C4 right anchor geometry mismatch");
    span.safe_spans.reserve(span.input.candidates.size() + 1u);
    span.safe_spans.push_back(safe_span(span.left, target_q48));
    for (const auto& candidate : span.input.candidates) {
      mpz_add_ui(coordinate, span.left,
                 static_cast<unsigned long>(candidate.position));
      span.safe_spans.push_back(safe_span(coordinate, target_q48));
    }
  }
  mpz_clears(observed_base, edge, delta, coordinate, modulus, nullptr);
  require(unique.size() == 8u && canonical_primes == 104u,
          "C4 unique corpus identity mismatch");
  return unique;
}

std::unique_ptr<SpanFixture> clone_span(const SpanFixture& source,
                                        std::uint64_t identity) {
  std::unique_ptr<SpanFixture> clone(new SpanFixture());
  clone->input = source.input;
  clone->input.identity = identity;
  clone->target_q48 = source.target_q48;
  clone->truth = source.truth;
  clone->safe_spans = source.safe_spans;
  mpz_set(clone->left, source.left);
  mpz_set(clone->right, source.right);
  mpz_set(clone->base, source.base);
  return clone;
}

template <typename T>
struct DeviceAllocation {
  T* pointer = nullptr;
  std::size_t count = 0u;
  explicit DeviceAllocation(std::size_t elements) : count(elements) {
    require(elements != 0u, "zero-sized device allocation");
    cuda_require(cudaMalloc(reinterpret_cast<void**>(&pointer),
                            count * sizeof(T)), "cudaMalloc");
  }
  ~DeviceAllocation() {
    if (pointer != nullptr) cudaFree(pointer);
  }
  DeviceAllocation(const DeviceAllocation&) = delete;
  DeviceAllocation& operator=(const DeviceAllocation&) = delete;
};

struct CudaEvent {
  cudaEvent_t value{};
  CudaEvent() { cuda_require(cudaEventCreate(&value), "cudaEventCreate"); }
  ~CudaEvent() {
    if (value != nullptr) cudaEventDestroy(value);
  }
  CudaEvent(const CudaEvent&) = delete;
  CudaEvent& operator=(const CudaEvent&) = delete;
};

template <class Launch>
double timed_kernel(Launch launch, const char* where) {
  CudaEvent begin;
  CudaEvent end;
  cuda_require(cudaEventRecord(begin.value), "cudaEventRecord begin");
  launch();
  cuda_require(cudaGetLastError(), where);
  cuda_require(cudaEventRecord(end.value), "cudaEventRecord end");
  cuda_require(cudaEventSynchronize(end.value), "cudaEventSynchronize end");
  float elapsed = 0.0f;
  cuda_require(cudaEventElapsedTime(&elapsed, begin.value, end.value),
               "cudaEventElapsedTime");
  return static_cast<double>(elapsed);
}

enum TerminalState : std::uint8_t {
  unresolved = 0u,
  oracle_pending = 1u,
  factor_composite = 2u,
  oracle_composite = 3u,
  oracle_prime = 4u,
  certified_below_target = 5u,
  routed_to_exhaustive = 6u,
};

enum ErrorCode : std::uint32_t {
  success = 0u,
  invalid_contract = 1u,
  invalid_identity = 2u,
  invalid_geometry = 3u,
  task_capacity_exhausted = 4u,
  gap_capacity_exhausted = 5u,
  stale_generation = 6u,
  no_finite_progress = 7u,
  conservation_mismatch = 8u,
};

struct DeviceRange {
  std::uint64_t identity;
  std::uint64_t right_anchor;
  std::uint64_t generation;
  std::uint32_t anchor_index;
  std::uint32_t candidate_begin;
  std::uint32_t candidate_count;
  std::uint32_t safe_span_begin;
  std::uint32_t task_begin;
  std::uint32_t task_capacity;
  std::uint32_t gap_begin;
  std::uint32_t gap_capacity;
  std::uint8_t exact_endpoints;
  std::uint8_t certificate_available;
};

struct DeviceTask {
  std::uint64_t left;
  std::uint64_t right;
  std::int32_t left_candidate;
  std::uint32_t begin;
  std::uint32_t end;
};

struct DeviceRangeState {
  std::uint32_t task_size;
  std::uint32_t search_cursor;
  std::uint8_t search_active;
};

struct DeviceStats {
  std::uint64_t generated;
  std::uint64_t completed;
  std::uint64_t factor_certified;
  std::uint64_t oracle_tested;
  std::uint64_t oracle_primes;
  std::uint64_t oracle_composites;
  std::uint64_t certified_skipped;
  std::uint64_t routed_fallback;
  std::uint64_t certified_brackets;
  std::uint64_t emitted_gaps;
  std::uint64_t fallback_ranges;
  std::uint64_t batch_launches;
  std::uint64_t maximum_batch;
};

struct DeviceControl {
  std::uint32_t query_count;
  std::uint32_t round_robin_start;
  std::uint8_t done;
  std::uint8_t finalized;
};

struct AsyncControl {
  std::uint32_t published;
  std::uint32_t claimed;
  std::uint32_t completed;
  std::uint32_t done;
  std::uint32_t queue_capacity;
};

__device__ __forceinline__ std::uint32_t center_out_index(
    std::uint32_t begin, std::uint32_t end, std::uint32_t cursor) {
  const std::uint32_t length = end - begin;
  const std::uint32_t middle = begin + length / 2u;
  if (cursor == 0u) return middle;
  const std::uint32_t left_count = middle - begin;
  const std::uint32_t right_count = end - middle - 1u;
  const std::uint32_t paired =
      2u * (left_count < right_count ? left_count : right_count);
  const std::uint32_t tail = cursor - 1u;
  if (tail < paired) {
    const std::uint32_t distance = tail / 2u + 1u;
    return (tail & 1u) == 0u ? middle - distance : middle + distance;
  }
  const std::uint32_t remainder = tail - paired;
  const std::uint32_t common = paired / 2u;
  return left_count > right_count ? middle - (common + remainder + 1u)
                                  : middle + (common + remainder + 1u);
}

__device__ __forceinline__ void reset_search(DeviceRangeState* state) {
  state->search_active = 0u;
  state->search_cursor = 0u;
}

__device__ __forceinline__ bool push_task(
    const DeviceRange& range, DeviceRangeState* state, DeviceTask* tasks,
    const DeviceTask& task, std::uint32_t* error) {
  if (state->task_size >= range.task_capacity) {
    *error = task_capacity_exhausted;
    return false;
  }
  tasks[range.task_begin + state->task_size++] = task;
  return true;
}

__device__ bool settle_range(
    const DeviceRange& range, const std::uint64_t* positions,
    const std::uint64_t* safe_spans, std::uint8_t* states,
    DeviceTask* tasks, DeviceRangeState* live, std::uint64_t* gap_left,
    std::uint64_t* gap_right, std::uint32_t* gap_counts,
    DeviceStats* stats, std::uint32_t* error) {
  while (live->task_size != 0u) {
    const DeviceTask task = tasks[range.task_begin + live->task_size - 1u];
    if (task.right <= task.left || task.end < task.begin ||
        task.end > range.candidate_count) {
      *error = invalid_geometry;
      return false;
    }
    if (live->search_active == 0u) {
      const std::uint32_t span_index = range.safe_span_begin +
          static_cast<std::uint32_t>(task.left_candidate + 1);
      const std::uint64_t span = safe_spans[span_index];
      if (span >= 2u && task.right - task.left <= span) {
        for (std::uint32_t i = task.begin; i < task.end; ++i) {
          std::uint8_t& state = states[range.candidate_begin + i];
          if (state == unresolved) {
            state = certified_below_target;
            ++stats->certified_skipped;
          } else if (state == oracle_pending) {
            *error = conservation_mismatch;
            return false;
          }
        }
        ++stats->certified_brackets;
        --live->task_size;
        reset_search(live);
        continue;
      }
      live->search_active = 1u;
      live->search_cursor = 0u;
    }
    bool split = false;
    const std::uint32_t length = task.end - task.begin;
    while (live->search_cursor < length) {
      const std::uint32_t local = center_out_index(
          task.begin, task.end, live->search_cursor);
      const std::uint8_t state = states[range.candidate_begin + local];
      if (state == oracle_prime) {
        const std::uint64_t position = positions[range.candidate_begin + local];
        --live->task_size;
        const DeviceTask right = {position, task.right,
                                  static_cast<std::int32_t>(local),
                                  local + 1u, task.end};
        const DeviceTask left = {task.left, position, task.left_candidate,
                                 task.begin, local};
        if (!push_task(range, live, tasks, right, error) ||
            !push_task(range, live, tasks, left, error)) return false;
        reset_search(live);
        split = true;
        break;
      }
      if (state == unresolved || state == oracle_pending) return true;
      ++live->search_cursor;
    }
    if (split) continue;
    if (live->search_cursor == length) {
      const std::uint32_t count = gap_counts[0];
      if (count >= range.gap_capacity) {
        *error = gap_capacity_exhausted;
        return false;
      }
      gap_left[range.gap_begin + count] = task.left;
      gap_right[range.gap_begin + count] = task.right;
      gap_counts[0] = count + 1u;
      ++stats->emitted_gaps;
      --live->task_size;
      reset_search(live);
      continue;
    }
    return true;
  }
  return true;
}

__global__ void validate_frontier_contract(
    const DeviceRange* ranges, std::uint32_t range_count,
    std::uint64_t expected_generation, const std::uint64_t* positions,
    const std::uint8_t* factor_certificates,
    const std::uint64_t* safe_spans, std::uint8_t* states,
    DeviceTask* tasks, DeviceRangeState* live, std::uint32_t* gap_counts,
    DeviceStats* stats, DeviceControl* control, std::uint32_t* error) {
  const std::uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
  if (range_count == 0u) {
    if (r == 0u) atomicCAS(error, success, invalid_contract);
    return;
  }
  if (r >= range_count) return;
  if (ranges[r].generation != expected_generation) {
    atomicCAS(error, success, stale_generation);
    return;
  }
  const DeviceRange& range = ranges[r];
  if ((r != 0u && range.identity <= ranges[r - 1u].identity) ||
      range.right_anchor <= 2u ||
      range.task_capacity < range.candidate_count + 1u ||
      range.gap_capacity < range.candidate_count + 1u) {
    atomicCAS(error, success,
              r != 0u && range.identity <= ranges[r - 1u].identity
                  ? invalid_identity : invalid_geometry);
    return;
  }
  std::uint64_t previous = 0u;
  for (std::uint32_t i = 0u; i < range.candidate_count; ++i) {
    const std::uint64_t position = positions[range.candidate_begin + i];
    if (position <= previous || position >= range.right_anchor) {
      atomicCAS(error, success, invalid_geometry);
      return;
    }
    previous = position;
  }
  (void)factor_certificates;
  (void)safe_spans;
  (void)states;
  (void)tasks;
  (void)live;
  (void)gap_counts;
  (void)stats;
  (void)control;
}

__global__ void reset_frontier_state(DeviceStats* stats, DeviceControl* control,
                                     const std::uint32_t* error) {
  if (blockIdx.x != 0u || threadIdx.x != 0u || *error != success) return;
  *stats = DeviceStats{};
  *control = DeviceControl{};
}

__global__ void initialize_frontier_ranges(
    const DeviceRange* ranges, std::uint32_t range_count,
    const std::uint8_t* factor_certificates,
    const std::uint64_t* safe_spans, std::uint8_t* states,
    DeviceTask* tasks, DeviceRangeState* live, std::uint32_t* gap_counts,
    DeviceStats* stats, std::uint32_t* error) {
  const std::uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= range_count || *error != success) return;
  const DeviceRange& range = ranges[r];
  live[r] = DeviceRangeState{};
  gap_counts[r] = 0u;
  atomicAdd(reinterpret_cast<unsigned long long*>(&stats->generated),
            static_cast<unsigned long long>(range.candidate_count));
  bool fallback = range.exact_endpoints == 0u ||
                  range.certificate_available == 0u;
  for (std::uint32_t i = 0u; i <= range.candidate_count; ++i)
    fallback = fallback ||
        safe_spans[range.safe_span_begin + i] == kUnavailableSpan;
  for (std::uint32_t i = 0u; i < range.candidate_count; ++i)
    fallback = fallback || factor_certificates[range.candidate_begin + i] > 1u;
  if (fallback) {
    atomicAdd(reinterpret_cast<unsigned long long*>(&stats->fallback_ranges),
              1ull);
    atomicAdd(reinterpret_cast<unsigned long long*>(&stats->routed_fallback),
              static_cast<unsigned long long>(range.candidate_count));
    for (std::uint32_t i = 0u; i < range.candidate_count; ++i)
      states[range.candidate_begin + i] = routed_to_exhaustive;
    return;
  }
  for (std::uint32_t i = 0u; i < range.candidate_count; ++i) {
    const std::uint32_t global = range.candidate_begin + i;
    states[global] = factor_certificates[global] != 0u
                         ? factor_composite : unresolved;
  }
  const DeviceTask root = {0u, range.right_anchor, -1,
                           0u, range.candidate_count};
  if (!push_task(range, &live[r], tasks, root, error)) return;
}

__global__ void schedule_frontier(
    const DeviceRange* ranges, std::uint32_t range_count,
    const std::uint64_t* positions, const std::uint64_t* safe_spans,
    std::uint8_t* states, DeviceTask* tasks, DeviceRangeState* live,
    std::uint32_t* query_indices, std::uint32_t query_capacity,
    std::uint64_t* gap_left, std::uint64_t* gap_right,
    std::uint32_t* gap_counts, DeviceStats* stats, DeviceControl* control,
    std::uint32_t* error) {
  if (blockIdx.x != 0u || threadIdx.x != 0u || *error != success ||
      control->done != 0u) return;
  bool any_tasks = false;
  for (std::uint32_t r = 0u; r < range_count; ++r) {
    if (!settle_range(ranges[r], positions, safe_spans, states, tasks,
                      &live[r], gap_left, gap_right, &gap_counts[r], stats,
                      error)) return;
    any_tasks = any_tasks || live[r].task_size != 0u;
  }
  if (!any_tasks) {
    if (control->finalized == 0u) {
      for (std::uint32_t r = 0u; r < range_count; ++r) {
        const DeviceRange& range = ranges[r];
        for (std::uint32_t i = 0u; i < range.candidate_count; ++i) {
          switch (states[range.candidate_begin + i]) {
            case factor_composite: ++stats->factor_certified; break;
            case oracle_composite: ++stats->oracle_composites; break;
            case oracle_prime: ++stats->oracle_primes; break;
            case certified_below_target: break;
            case routed_to_exhaustive: break;
            default: *error = conservation_mismatch; return;
          }
        }
      }
      stats->completed = stats->factor_certified + stats->oracle_composites +
          stats->oracle_primes + stats->certified_skipped +
          stats->routed_fallback;
      if (stats->completed != stats->generated ||
          stats->oracle_tested !=
              stats->oracle_composites + stats->oracle_primes) {
        *error = conservation_mismatch;
        return;
      }
      control->finalized = 1u;
    }
    control->query_count = 0u;
    control->done = 1u;
    return;
  }

  std::uint32_t query_count = 0u;
  std::uint32_t last_visited = control->round_robin_start;
  for (std::uint32_t offset = 0u;
       offset < range_count && query_count < query_capacity; ++offset) {
    const std::uint32_t r =
        (control->round_robin_start + offset) % range_count;
    last_visited = r;
    const DeviceRange& range = ranges[r];
    DeviceRangeState& state = live[r];
    if (state.task_size == 0u || state.search_active == 0u) continue;
    const DeviceTask task = tasks[range.task_begin + state.task_size - 1u];
    const std::uint32_t length = task.end - task.begin;
    std::uint32_t owned = 0u;
    while (state.search_cursor < length && owned < kQueriesPerRange &&
           query_count < query_capacity) {
      const std::uint32_t local = center_out_index(
          task.begin, task.end, state.search_cursor++);
      std::uint8_t& terminal = states[range.candidate_begin + local];
      if (terminal == oracle_prime) {
        --state.search_cursor;
        break;
      }
      if (terminal != unresolved) continue;
      terminal = oracle_pending;
      query_indices[query_count++] = range.candidate_begin + local;
      ++owned;
    }
  }
  control->round_robin_start = (last_visited + 1u) % range_count;
  if (query_count == 0u) {
    *error = no_finite_progress;
    return;
  }
  control->query_count = query_count;
  ++stats->batch_launches;
  if (stats->maximum_batch < query_count) stats->maximum_batch = query_count;
}

__global__ void apply_frontier_results(
    const DeviceRange* ranges, std::uint32_t range_count,
    const std::uint32_t* query_indices, const std::uint8_t* exact_truth,
    std::uint8_t* states, DeviceRangeState* live, DeviceStats* stats,
    DeviceControl* control, std::uint32_t* error) {
  if (blockIdx.x != 0u || threadIdx.x != 0u || *error != success) return;
  for (std::uint32_t i = 0u; i < control->query_count; ++i) {
    const std::uint32_t global = query_indices[i];
    if (states[global] != oracle_pending || exact_truth[i] > 1u) {
      *error = conservation_mismatch;
      return;
    }
    states[global] = exact_truth[i] != 0u ? oracle_prime : oracle_composite;
    ++stats->oracle_tested;
  }
  for (std::uint32_t r = 0u; r < range_count; ++r)
    if (live[r].search_active != 0u) live[r].search_cursor = 0u;
  control->query_count = 0u;
}

template <class Env, class Bn>
__device__ __forceinline__ void double_modulo(
    Env& env, Bn& value, const Bn& modulus) {
  if (cgbn_compare(env, value, modulus) >= 0)
    cgbn_sub(env, value, value, modulus);
  const std::int32_t carry = cgbn_add(env, value, value, value);
  if (carry != 0 || cgbn_compare(env, value, modulus) >= 0)
    cgbn_sub(env, value, value, modulus);
}

template <class Env, class Bn>
__device__ __forceinline__ std::uint32_t prepare_base_two(
    Env& env, Bn& base_two_montgomery, const Bn& modulus) {
  cgbn_negate(env, base_two_montgomery, modulus);
  cgbn_add(env, base_two_montgomery, base_two_montgomery,
           base_two_montgomery);
  if (cgbn_compare(env, base_two_montgomery, modulus) >= 0)
    cgbn_sub(env, base_two_montgomery, base_two_montgomery, modulus);
  return -cgbn_binary_inverse_ui32(env, cgbn_get_ui32(env, modulus));
}

template <class Env, class Bn>
__device__ __forceinline__ bool passes_euler_jacobi(
    Env& env, const Bn& residue, const Bn& modulus) {
  const std::uint32_t modulo_eight = cgbn_get_ui32(env, modulus) & 7u;
  if (modulo_eight == 1u || modulo_eight == 7u)
    return cgbn_equals_ui32(env, residue, 1u);
  Bn minus_one;
  cgbn_sub_ui32(env, minus_one, modulus, 1u);
  return cgbn_equals(env, residue, minus_one);
}

__global__ void materialize_and_euler(
    cgbn_mem_t<kBits>* anchors, const std::uint32_t* candidate_ranges,
    const std::uint64_t* positions, const std::uint32_t* query_indices,
    std::uint8_t* euler_results, std::uint32_t count) {
  using context = cgbn_context_t<kTpi, CgbnParameters>;
  using env_type = cgbn_env_t<context, kBits>;
  using bn = typename env_type::cgbn_t;
  using bn_local = typename env_type::cgbn_local_t;
  const std::uint32_t global_thread = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t instance = global_thread / kTpi;
  if (instance >= count) return;
  context cgbn_context(cgbn_no_checks, nullptr, instance);
  env_type env(cgbn_context);
  const std::uint32_t candidate = query_indices[instance];
  const std::uint32_t range = candidate_ranges[candidate];
  bn modulus;
  bn exponent;
  bn power;
  bn multiplier;
  bn_local local_window[1u << kWindowBits];
  cgbn_load(env, modulus, anchors + range);
  cgbn_add_ui32(env, modulus, modulus,
                static_cast<std::uint32_t>(positions[candidate]));
  cgbn_sub_ui32(env, exponent, modulus, 1u);
  cgbn_shift_right(env, exponent, exponent, 1u);
  const std::uint32_t inverse = prepare_base_two(env, power, modulus);
  cgbn_negate(env, multiplier, modulus);
  cgbn_store(env, local_window, multiplier);
  cgbn_store(env, local_window + 1u, power);
#pragma nounroll
  for (std::uint32_t index = 2u; index < (1u << kWindowBits); ++index) {
    double_modulo(env, power, modulus);
    cgbn_store(env, local_window + index, power);
  }
  std::int32_t position =
      static_cast<std::int32_t>(kBits - cgbn_clz(env, exponent));
  const std::int32_t leading = position % kWindowBits;
  position -= leading == 0 ? static_cast<std::int32_t>(kWindowBits) : leading;
  std::uint32_t index = cgbn_extract_bits_ui32(
      env, exponent, static_cast<std::uint32_t>(position), kWindowBits);
  cgbn_load(env, power, local_window + index);
  while (position > 0) {
#pragma nounroll
    for (std::uint32_t square = 0u; square < kWindowBits; ++square)
      cgbn_mont_sqr(env, power, power, modulus, inverse);
    position -= static_cast<std::int32_t>(kWindowBits);
    index = cgbn_extract_bits_ui32(
        env, exponent, static_cast<std::uint32_t>(position), kWindowBits);
    cgbn_load(env, multiplier, local_window + index);
    cgbn_mont_mul(env, power, power, multiplier, modulus, inverse);
  }
  cgbn_mont2bn(env, power, power, modulus, inverse);
  const bool pass = passes_euler_jacobi(env, power, modulus);
  if ((global_thread % kTpi) == 0u)
    euler_results[instance] = pass ? 1u : 0u;
}

// Single-residency physical falsifier.  The host launches initialization once,
// then this cooperative grid owns schedule -> CGBN oracle -> apply until the
// finite frontier closes.  Euler/Jacobi positives are deliberately speculative:
// no result is publishable until the host has GMP-verified every positive.
__global__ void cooperative_speculative_frontier(
    const DeviceRange* ranges, std::uint32_t range_count,
    const std::uint64_t* positions, const std::uint64_t* safe_spans,
    std::uint8_t* states, DeviceTask* tasks, DeviceRangeState* live,
    std::uint32_t* query_indices, std::uint32_t query_capacity,
    cgbn_mem_t<kBits>* anchors, const std::uint32_t* candidate_ranges,
    std::uint8_t* euler_results, std::uint32_t injected_false_positive,
    std::uint64_t* gap_left, std::uint64_t* gap_right,
    std::uint32_t* gap_counts, DeviceStats* stats, DeviceControl* control,
    std::uint32_t* error) {
  using context = cgbn_context_t<kTpi, CgbnParameters>;
  using env_type = cgbn_env_t<context, kBits>;
  using bn = typename env_type::cgbn_t;
  using bn_local = typename env_type::cgbn_local_t;

  cg::grid_group grid = cg::this_grid();
  const std::uint32_t global_thread = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t instance = global_thread / kTpi;
  const std::uint32_t lane = global_thread % kTpi;
  const std::uint32_t total_instances = gridDim.x * blockDim.x / kTpi;

  for (;;) {
    if (global_thread == 0u && *error == success && control->done == 0u) {
      bool any_tasks = false;
      for (std::uint32_t r = 0u; r < range_count; ++r) {
        if (!settle_range(ranges[r], positions, safe_spans, states, tasks,
                          &live[r], gap_left, gap_right, &gap_counts[r], stats,
                          error)) break;
        any_tasks = any_tasks || live[r].task_size != 0u;
      }
      if (*error == success && !any_tasks) {
        if (control->finalized == 0u) {
          for (std::uint32_t r = 0u; r < range_count && *error == success; ++r) {
            const DeviceRange& range = ranges[r];
            for (std::uint32_t i = 0u; i < range.candidate_count; ++i) {
              switch (states[range.candidate_begin + i]) {
                case factor_composite: ++stats->factor_certified; break;
                case oracle_composite: ++stats->oracle_composites; break;
                case oracle_prime: ++stats->oracle_primes; break;
                case certified_below_target: break;
                case routed_to_exhaustive: break;
                default: *error = conservation_mismatch; break;
              }
              if (*error != success) break;
            }
          }
          if (*error == success) {
            stats->completed = stats->factor_certified +
                stats->oracle_composites + stats->oracle_primes +
                stats->certified_skipped + stats->routed_fallback;
            if (stats->completed != stats->generated ||
                stats->oracle_tested !=
                    stats->oracle_composites + stats->oracle_primes) {
              *error = conservation_mismatch;
            } else {
              control->finalized = 1u;
            }
          }
        }
        control->query_count = 0u;
        control->done = *error == success ? 1u : 0u;
      } else if (*error == success) {
        std::uint32_t query_count = 0u;
        std::uint32_t last_visited = control->round_robin_start;
        for (std::uint32_t offset = 0u;
             offset < range_count && query_count < query_capacity; ++offset) {
          const std::uint32_t r =
              (control->round_robin_start + offset) % range_count;
          last_visited = r;
          const DeviceRange& range = ranges[r];
          DeviceRangeState& state = live[r];
          if (state.task_size == 0u || state.search_active == 0u) continue;
          const DeviceTask task = tasks[range.task_begin + state.task_size - 1u];
          const std::uint32_t length = task.end - task.begin;
          std::uint32_t owned = 0u;
          while (state.search_cursor < length && owned < kQueriesPerRange &&
                 query_count < query_capacity) {
            const std::uint32_t local = center_out_index(
                task.begin, task.end, state.search_cursor++);
            std::uint8_t& terminal = states[range.candidate_begin + local];
            if (terminal == oracle_prime) {
              --state.search_cursor;
              break;
            }
            if (terminal != unresolved) continue;
            terminal = oracle_pending;
            query_indices[query_count++] = range.candidate_begin + local;
            ++owned;
          }
        }
        control->round_robin_start = (last_visited + 1u) % range_count;
        if (query_count == 0u ||
            stats->batch_launches > stats->generated + range_count) {
          *error = no_finite_progress;
        } else {
          control->query_count = query_count;
          ++stats->batch_launches;
          if (stats->maximum_batch < query_count)
            stats->maximum_batch = query_count;
        }
      }
    }

    grid.sync();
    if (*error != success || control->done != 0u) break;

    const std::uint32_t count = control->query_count;
    for (std::uint32_t slot = instance; slot < count;
         slot += total_instances) {
      context cgbn_context(cgbn_no_checks, nullptr, instance);
      env_type env(cgbn_context);
      const std::uint32_t candidate = query_indices[slot];
      const std::uint32_t range = candidate_ranges[candidate];
      bn modulus;
      bn exponent;
      bn power;
      bn multiplier;
      bn_local local_window[1u << kWindowBits];
      cgbn_load(env, modulus, anchors + range);
      cgbn_add_ui32(env, modulus, modulus,
                    static_cast<std::uint32_t>(positions[candidate]));
      cgbn_sub_ui32(env, exponent, modulus, 1u);
      cgbn_shift_right(env, exponent, exponent, 1u);
      const std::uint32_t inverse = prepare_base_two(env, power, modulus);
      cgbn_negate(env, multiplier, modulus);
      cgbn_store(env, local_window, multiplier);
      cgbn_store(env, local_window + 1u, power);
#pragma nounroll
      for (std::uint32_t index = 2u; index < (1u << kWindowBits); ++index) {
        double_modulo(env, power, modulus);
        cgbn_store(env, local_window + index, power);
      }
      std::int32_t bit_position =
          static_cast<std::int32_t>(kBits - cgbn_clz(env, exponent));
      const std::int32_t leading = bit_position % kWindowBits;
      bit_position -= leading == 0 ? static_cast<std::int32_t>(kWindowBits)
                                   : leading;
      std::uint32_t window_index = cgbn_extract_bits_ui32(
          env, exponent, static_cast<std::uint32_t>(bit_position), kWindowBits);
      cgbn_load(env, power, local_window + window_index);
      while (bit_position > 0) {
#pragma nounroll
        for (std::uint32_t square = 0u; square < kWindowBits; ++square)
          cgbn_mont_sqr(env, power, power, modulus, inverse);
        bit_position -= static_cast<std::int32_t>(kWindowBits);
        window_index = cgbn_extract_bits_ui32(
            env, exponent, static_cast<std::uint32_t>(bit_position),
            kWindowBits);
        cgbn_load(env, multiplier, local_window + window_index);
        cgbn_mont_mul(env, power, power, multiplier, modulus, inverse);
      }
      cgbn_mont2bn(env, power, power, modulus, inverse);
      const bool pass = passes_euler_jacobi(env, power, modulus);
      if (lane == 0u) euler_results[slot] = pass ? 1u : 0u;
    }

    grid.sync();
    if (global_thread == 0u && *error == success) {
      if (injected_false_positive != UINT32_MAX) {
        for (std::uint32_t i = 0u; i < count; ++i)
          if (query_indices[i] == injected_false_positive)
            euler_results[i] = 1u;
      }
      for (std::uint32_t i = 0u; i < count; ++i) {
        const std::uint32_t candidate = query_indices[i];
        if (states[candidate] != oracle_pending || euler_results[i] > 1u) {
          *error = conservation_mismatch;
          break;
        }
        states[candidate] = euler_results[i] != 0u
                                ? oracle_prime : oracle_composite;
        ++stats->oracle_tested;
      }
      if (*error == success) {
        for (std::uint32_t r = 0u; r < range_count; ++r)
          if (live[r].search_active != 0u) live[r].search_cursor = 0u;
        control->query_count = 0u;
      }
    }
    grid.sync();
  }
}

// Barrier-free successor: every block owns one complete range.  Dependencies
// are local to that range, so no grid-wide synchronization or host control
// boundary is required.  Eight CGBN groups test each local frontier wave.
__global__ void range_resident_speculative_frontier(
    const DeviceRange* ranges, std::uint32_t range_count,
    std::uint64_t expected_generation, const std::uint64_t* positions,
    const std::uint8_t* factor_certificates,
    const std::uint64_t* safe_spans, std::uint8_t* states,
    DeviceTask* tasks, DeviceRangeState* live,
    std::uint32_t* query_indices, cgbn_mem_t<kBits>* anchors,
    const std::uint32_t* candidate_ranges, std::uint8_t* euler_results,
    std::uint32_t injected_false_positive, std::uint64_t* gap_left,
    std::uint64_t* gap_right, std::uint32_t* gap_counts,
    DeviceStats* range_stats, std::uint32_t* error) {
  using context = cgbn_context_t<kTpi, CgbnParameters>;
  using env_type = cgbn_env_t<context, kBits>;
  using bn = typename env_type::cgbn_t;
  using bn_local = typename env_type::cgbn_local_t;

  const std::uint32_t r = blockIdx.x;
  if (r >= range_count) return;
  const std::uint32_t lane = threadIdx.x % kTpi;
  const std::uint32_t instance = threadIdx.x / kTpi;
  const std::uint32_t global_instance =
      r * (kRangeBlockThreads / kTpi) + instance;
  const std::uint32_t queue_begin = r * kQueriesPerRange;
  const DeviceRange& range = ranges[r];
  DeviceStats* stats = range_stats + r;
  __shared__ std::uint32_t query_count;
  __shared__ std::uint32_t done;

  if (threadIdx.x == 0u) {
    *stats = DeviceStats{};
    query_count = 0u;
    done = 0u;
    live[r] = DeviceRangeState{};
    gap_counts[r] = 0u;
    if (range.generation != expected_generation) {
      *error = stale_generation;
      done = 1u;
    } else if ((r != 0u && range.identity <= ranges[r - 1u].identity) ||
               range.right_anchor <= 2u ||
               range.task_capacity < range.candidate_count + 1u ||
               range.gap_capacity < range.candidate_count + 1u) {
      *error = invalid_geometry;
      done = 1u;
    } else {
      std::uint64_t previous = 0u;
      for (std::uint32_t i = 0u; i < range.candidate_count; ++i) {
        const std::uint64_t position = positions[range.candidate_begin + i];
        if (position <= previous || position >= range.right_anchor) {
          *error = invalid_geometry;
          done = 1u;
          break;
        }
        previous = position;
      }
      stats->generated = range.candidate_count;
      bool fallback = range.exact_endpoints == 0u ||
                      range.certificate_available == 0u;
      for (std::uint32_t i = 0u; i <= range.candidate_count; ++i)
        fallback = fallback ||
            safe_spans[range.safe_span_begin + i] == kUnavailableSpan;
      for (std::uint32_t i = 0u; i < range.candidate_count; ++i)
        fallback = fallback ||
            factor_certificates[range.candidate_begin + i] > 1u;
      if (done == 0u && fallback) {
        stats->fallback_ranges = 1u;
        stats->routed_fallback = range.candidate_count;
        stats->completed = range.candidate_count;
        for (std::uint32_t i = 0u; i < range.candidate_count; ++i)
          states[range.candidate_begin + i] = routed_to_exhaustive;
        done = 1u;
      } else if (done == 0u) {
        for (std::uint32_t i = 0u; i < range.candidate_count; ++i) {
          const std::uint32_t global = range.candidate_begin + i;
          states[global] = factor_certificates[global] != 0u
                               ? factor_composite : unresolved;
        }
        const DeviceTask root = {0u, range.right_anchor, -1,
                                 0u, range.candidate_count};
        if (!push_task(range, &live[r], tasks, root, error)) done = 1u;
      }
    }
  }
  __syncthreads();

  while (done == 0u && *error == success) {
    if (threadIdx.x == 0u) {
      query_count = 0u;
      if (!settle_range(range, positions, safe_spans, states, tasks,
                        &live[r], gap_left, gap_right, &gap_counts[r], stats,
                        error)) {
        done = 1u;
      } else if (live[r].task_size == 0u) {
        for (std::uint32_t i = 0u; i < range.candidate_count; ++i) {
          switch (states[range.candidate_begin + i]) {
            case factor_composite: ++stats->factor_certified; break;
            case oracle_composite: ++stats->oracle_composites; break;
            case oracle_prime: ++stats->oracle_primes; break;
            case certified_below_target: break;
            case routed_to_exhaustive: break;
            default: *error = conservation_mismatch; break;
          }
          if (*error != success) break;
        }
        stats->completed = stats->factor_certified +
            stats->oracle_composites + stats->oracle_primes +
            stats->certified_skipped + stats->routed_fallback;
        if (stats->completed != stats->generated ||
            stats->oracle_tested !=
                stats->oracle_composites + stats->oracle_primes)
          *error = conservation_mismatch;
        done = 1u;
      } else {
        DeviceRangeState& state = live[r];
        const DeviceTask task =
            tasks[range.task_begin + state.task_size - 1u];
        const std::uint32_t length = task.end - task.begin;
        while (state.search_cursor < length &&
               query_count < kQueriesPerRange) {
          const std::uint32_t local = center_out_index(
              task.begin, task.end, state.search_cursor++);
          std::uint8_t& terminal = states[range.candidate_begin + local];
          if (terminal == oracle_prime) {
            --state.search_cursor;
            break;
          }
          if (terminal != unresolved) continue;
          terminal = oracle_pending;
          query_indices[queue_begin + query_count++] =
              range.candidate_begin + local;
        }
        if (query_count == 0u ||
            stats->batch_launches > stats->generated + 1u) {
          *error = no_finite_progress;
          done = 1u;
        } else {
          ++stats->batch_launches;
          if (stats->maximum_batch < query_count)
            stats->maximum_batch = query_count;
        }
      }
    }
    __syncthreads();
    if (done != 0u || *error != success) break;

    if (instance < query_count) {
      const std::uint32_t slot = queue_begin + instance;
      context cgbn_context(cgbn_no_checks, nullptr, global_instance);
      env_type env(cgbn_context);
      const std::uint32_t candidate = query_indices[slot];
      const std::uint32_t candidate_range = candidate_ranges[candidate];
      bn modulus;
      bn exponent;
      bn power;
      bn multiplier;
      bn_local local_window[1u << kWindowBits];
      cgbn_load(env, modulus, anchors + candidate_range);
      cgbn_add_ui32(env, modulus, modulus,
                    static_cast<std::uint32_t>(positions[candidate]));
      cgbn_sub_ui32(env, exponent, modulus, 1u);
      cgbn_shift_right(env, exponent, exponent, 1u);
      const std::uint32_t inverse = prepare_base_two(env, power, modulus);
      cgbn_negate(env, multiplier, modulus);
      cgbn_store(env, local_window, multiplier);
      cgbn_store(env, local_window + 1u, power);
#pragma nounroll
      for (std::uint32_t index = 2u; index < (1u << kWindowBits); ++index) {
        double_modulo(env, power, modulus);
        cgbn_store(env, local_window + index, power);
      }
      std::int32_t bit_position =
          static_cast<std::int32_t>(kBits - cgbn_clz(env, exponent));
      const std::int32_t leading = bit_position % kWindowBits;
      bit_position -= leading == 0 ? static_cast<std::int32_t>(kWindowBits)
                                   : leading;
      std::uint32_t window_index = cgbn_extract_bits_ui32(
          env, exponent, static_cast<std::uint32_t>(bit_position), kWindowBits);
      cgbn_load(env, power, local_window + window_index);
      while (bit_position > 0) {
#pragma nounroll
        for (std::uint32_t square = 0u; square < kWindowBits; ++square)
          cgbn_mont_sqr(env, power, power, modulus, inverse);
        bit_position -= static_cast<std::int32_t>(kWindowBits);
        window_index = cgbn_extract_bits_ui32(
            env, exponent, static_cast<std::uint32_t>(bit_position),
            kWindowBits);
        cgbn_load(env, multiplier, local_window + window_index);
        cgbn_mont_mul(env, power, power, multiplier, modulus, inverse);
      }
      cgbn_mont2bn(env, power, power, modulus, inverse);
      const bool pass = passes_euler_jacobi(env, power, modulus);
      if (lane == 0u) euler_results[slot] = pass ? 1u : 0u;
    }
    __syncthreads();

    if (threadIdx.x == 0u) {
      for (std::uint32_t i = 0u; i < query_count; ++i) {
        const std::uint32_t slot = queue_begin + i;
        const std::uint32_t candidate = query_indices[slot];
        if (candidate == injected_false_positive)
          euler_results[slot] = 1u;
        if (states[candidate] != oracle_pending || euler_results[slot] > 1u) {
          *error = conservation_mismatch;
          done = 1u;
          break;
        }
        states[candidate] = euler_results[slot] != 0u
                                ? oracle_prime : oracle_composite;
        ++stats->oracle_tested;
      }
      if (*error == success) {
        if (live[r].search_active != 0u) live[r].search_cursor = 0u;
        query_count = 0u;
      }
    }
    __syncthreads();
  }
}

// One lightweight producer owns all frontier dependencies while a separate
// dense CGBN kernel consumes an append-only queue.  The kernels communicate
// only through release/acquire atomics; neither kernel has a global barrier.
__global__ void async_frontier_controller(
    const DeviceRange* ranges, std::uint32_t range_count,
    const std::uint64_t* positions, const std::uint64_t* safe_spans,
    std::uint8_t* states, DeviceTask* tasks, DeviceRangeState* live,
    std::uint32_t* query_indices, std::uint8_t* euler_results,
    std::uint32_t* ready, std::uint32_t* pending_begin,
    std::uint32_t* pending_count, std::uint8_t* range_done,
    std::uint32_t queue_capacity, std::uint32_t injected_false_positive,
    std::uint64_t* gap_left, std::uint64_t* gap_right,
    std::uint32_t* gap_counts, DeviceStats* stats, AsyncControl* control,
    std::uint32_t* error) {
  if (blockIdx.x != 0u || threadIdx.x != 0u) return;
  *control = AsyncControl{};
  control->queue_capacity = queue_capacity;
  for (std::uint32_t r = 0u; r < range_count; ++r) {
    pending_begin[r] = 0u;
    pending_count[r] = 0u;
    range_done[r] = live[r].task_size == 0u ? 1u : 0u;
  }
  __threadfence();

  while (*error == success) {
    bool all_done = true;
    bool progress = false;
    for (std::uint32_t r = 0u; r < range_count; ++r) {
      if (range_done[r] != 0u) continue;
      all_done = false;
      const DeviceRange& range = ranges[r];

      if (pending_count[r] != 0u) {
        bool complete = true;
        for (std::uint32_t i = 0u; i < pending_count[r]; ++i)
          complete = complete &&
              atomicAdd(ready + pending_begin[r] + i, 0u) != 0u;
        if (!complete) continue;
        for (std::uint32_t i = 0u; i < pending_count[r]; ++i) {
          const std::uint32_t ticket = pending_begin[r] + i;
          const std::uint32_t candidate = query_indices[ticket];
          std::uint32_t encoded_result = atomicAdd(ready + ticket, 0u);
          if (candidate == injected_false_positive) encoded_result = 2u;
          if (states[candidate] != oracle_pending ||
              encoded_result < 1u || encoded_result > 2u) {
            *error = conservation_mismatch;
            break;
          }
          euler_results[ticket] = encoded_result == 2u ? 1u : 0u;
          states[candidate] = encoded_result == 2u
                                  ? oracle_prime : oracle_composite;
          ++stats->oracle_tested;
        }
        if (*error != success) break;
        if (live[r].search_active != 0u) live[r].search_cursor = 0u;
        pending_count[r] = 0u;
        progress = true;
      }

      if (!settle_range(range, positions, safe_spans, states, tasks,
                        &live[r], gap_left, gap_right, &gap_counts[r], stats,
                        error)) break;
      if (live[r].task_size == 0u) {
        range_done[r] = 1u;
        progress = true;
        continue;
      }

      DeviceRangeState& state = live[r];
      const DeviceTask task = tasks[range.task_begin + state.task_size - 1u];
      const std::uint32_t length = task.end - task.begin;
      const std::uint32_t begin = control->published;
      std::uint32_t count = 0u;
      while (state.search_cursor < length && count < kQueriesPerRange) {
        const std::uint32_t local = center_out_index(
            task.begin, task.end, state.search_cursor++);
        std::uint8_t& terminal = states[range.candidate_begin + local];
        if (terminal == oracle_prime) {
          --state.search_cursor;
          break;
        }
        if (terminal != unresolved) continue;
        if (begin + count >= queue_capacity) {
          *error = task_capacity_exhausted;
          break;
        }
        terminal = oracle_pending;
        query_indices[begin + count] = range.candidate_begin + local;
        ready[begin + count] = 0u;
        ++count;
      }
      if (*error != success) break;
      if (count == 0u) {
        *error = no_finite_progress;
        break;
      }
      if (begin + 8u > queue_capacity) {
        *error = task_capacity_exhausted;
        break;
      }
      // CGBN's warp collectives require every four-lane instance in the warp
      // to participate.  Pad the physical queue to a complete eight-instance
      // warp; only the first `count` tickets belong to the logical frontier.
      for (std::uint32_t i = count; i < 8u; ++i) {
        query_indices[begin + i] = query_indices[begin];
        ready[begin + i] = 0u;
      }
      pending_begin[r] = begin;
      pending_count[r] = count;
      ++stats->batch_launches;
      if (stats->maximum_batch < count) stats->maximum_batch = count;
      __threadfence();
      atomicExch(&control->published, begin + 8u);
      progress = true;
    }

    if (*error != success) break;
    if (all_done) {
      for (std::uint32_t r = 0u; r < range_count; ++r) {
        const DeviceRange& range = ranges[r];
        for (std::uint32_t i = 0u; i < range.candidate_count; ++i) {
          switch (states[range.candidate_begin + i]) {
            case factor_composite: ++stats->factor_certified; break;
            case oracle_composite: ++stats->oracle_composites; break;
            case oracle_prime: ++stats->oracle_primes; break;
            case certified_below_target: break;
            case routed_to_exhaustive: break;
            default: *error = conservation_mismatch; break;
          }
          if (*error != success) break;
        }
      }
      stats->completed = stats->factor_certified + stats->oracle_composites +
          stats->oracle_primes + stats->certified_skipped +
          stats->routed_fallback;
      if (stats->completed != stats->generated ||
          stats->oracle_tested !=
              stats->oracle_composites + stats->oracle_primes)
        *error = conservation_mismatch;
      __threadfence();
      atomicExch(&control->done, 1u);
      return;
    }
    if (!progress) __nanosleep(256u);
  }
  __threadfence();
  atomicExch(&control->done, 1u);
}

__global__ void async_cgbn_workers(
    cgbn_mem_t<kBits>* anchors, const std::uint32_t* candidate_ranges,
    const std::uint64_t* positions, const std::uint32_t* query_indices,
    std::uint8_t* euler_results, std::uint32_t* ready,
    AsyncControl* control) {
  using context = cgbn_context_t<kTpi, CgbnParameters>;
  using env_type = cgbn_env_t<context, kBits>;
  using bn = typename env_type::cgbn_t;
  using bn_local = typename env_type::cgbn_local_t;
  const std::uint32_t global_thread = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t cgbn_instance = global_thread / kTpi;
  const std::uint32_t warp_lane = threadIdx.x & 31u;
  const std::uint32_t warp_in_block = threadIdx.x / 32u;
  const std::uint32_t group_in_warp = warp_lane / kTpi;
  const std::uint32_t lane = warp_lane % kTpi;
  __shared__ std::uint32_t block_claim_begin;
  __shared__ std::uint32_t block_claim_count;
  __shared__ std::uint32_t block_finished;

  for (;;) {
    if (threadIdx.x == 0u) {
      block_claim_begin = 0u;
      block_claim_count = 0u;
      block_finished = 0u;
      for (;;) {
        const std::uint32_t claimed = atomicAdd(&control->claimed, 0u);
        const std::uint32_t published = atomicAdd(&control->published, 0u);
        if (claimed < published) {
          const std::uint32_t available = published - claimed;
          const std::uint32_t take = available < 32u ? available : 32u;
          if (atomicCAS(&control->claimed, claimed, claimed + take) == claimed) {
            block_claim_begin = claimed;
            block_claim_count = take;
            break;
          }
          continue;
        }
        if (atomicAdd(&control->done, 0u) != 0u) {
          block_finished = 1u;
          break;
        }
        __nanosleep(128u);
      }
    }
    __syncthreads();
    if (block_finished != 0u) return;
    const std::uint32_t warp_offset = warp_in_block * 8u;
    const std::uint32_t claim_count = block_claim_count > warp_offset
        ? min(8u, block_claim_count - warp_offset) : 0u;
    if (group_in_warp >= claim_count) continue;

    const std::uint32_t ticket = block_claim_begin + warp_offset + group_in_warp;
    context cgbn_context(cgbn_no_checks, nullptr, cgbn_instance);
    env_type env(cgbn_context);
    const std::uint32_t candidate = query_indices[ticket];
    const std::uint32_t range = candidate_ranges[candidate];
    bn modulus;
    bn exponent;
    bn power;
    bn multiplier;
    bn_local local_window[1u << kWindowBits];
    cgbn_load(env, modulus, anchors + range);
    cgbn_add_ui32(env, modulus, modulus,
                  static_cast<std::uint32_t>(positions[candidate]));
    cgbn_sub_ui32(env, exponent, modulus, 1u);
    cgbn_shift_right(env, exponent, exponent, 1u);
    const std::uint32_t inverse = prepare_base_two(env, power, modulus);
    cgbn_negate(env, multiplier, modulus);
    cgbn_store(env, local_window, multiplier);
    cgbn_store(env, local_window + 1u, power);
#pragma nounroll
    for (std::uint32_t index = 2u; index < (1u << kWindowBits); ++index) {
      double_modulo(env, power, modulus);
      cgbn_store(env, local_window + index, power);
    }
    std::int32_t bit_position =
        static_cast<std::int32_t>(kBits - cgbn_clz(env, exponent));
    const std::int32_t leading = bit_position % kWindowBits;
    bit_position -= leading == 0 ? static_cast<std::int32_t>(kWindowBits)
                                 : leading;
    std::uint32_t window_index = cgbn_extract_bits_ui32(
        env, exponent, static_cast<std::uint32_t>(bit_position), kWindowBits);
    cgbn_load(env, power, local_window + window_index);
    while (bit_position > 0) {
#pragma nounroll
      for (std::uint32_t square = 0u; square < kWindowBits; ++square)
        cgbn_mont_sqr(env, power, power, modulus, inverse);
      bit_position -= static_cast<std::int32_t>(kWindowBits);
      window_index = cgbn_extract_bits_ui32(
          env, exponent, static_cast<std::uint32_t>(bit_position), kWindowBits);
      cgbn_load(env, multiplier, local_window + window_index);
      cgbn_mont_mul(env, power, power, multiplier, modulus, inverse);
    }
    cgbn_mont2bn(env, power, power, modulus, inverse);
    const bool pass = passes_euler_jacobi(env, power, modulus);
    if (lane == 0u) {
      euler_results[ticket] = pass ? 1u : 0u;
      // Publish readiness and the result in the same coherent atomic word:
      // 0=pending, 1=composite, 2=prime.  A separate byte plus ready flag can
      // expose a stale byte to the controller even after it observes ready.
      atomicExch(ready + ticket, pass ? 2u : 1u);
      atomicAdd(&control->completed, 1u);
    }
  }
}

struct GapRecord {
  std::uint64_t identity;
  std::uint64_t left;
  std::uint64_t right;
  bool operator==(const GapRecord& other) const {
    return identity == other.identity && left == other.left &&
           right == other.right;
  }
};

struct FlatCorpus {
  std::vector<DeviceRange> ranges;
  std::vector<cgbn_mem_t<kBits>> anchors;
  std::vector<std::uint64_t> positions;
  std::vector<std::uint32_t> candidate_ranges;
  std::vector<std::uint8_t> factors;
  std::vector<std::uint8_t> truth;
  std::vector<std::uint64_t> safe_spans;
  std::uint32_t task_count = 0u;
  std::uint32_t gap_count = 0u;
};

cgbn_mem_t<kBits> export_anchor(mpz_srcptr value) {
  cgbn_mem_t<kBits> output{};
  std::size_t count = 0u;
  mpz_export(output._limbs, &count, -1, sizeof(std::uint32_t), 0, 0, value);
  require(count <= kBits / 32u, "anchor export overflow");
  return output;
}

FlatCorpus flatten(const std::vector<std::unique_ptr<SpanFixture>>& spans) {
  FlatCorpus flat;
  for (std::size_t r = 0u; r < spans.size(); ++r) {
    const SpanFixture& span = *spans[r];
    DeviceRange range{};
    range.identity = span.input.identity;
    range.right_anchor = span.input.right_anchor;
    range.generation = kGeneration;
    range.anchor_index = static_cast<std::uint32_t>(flat.anchors.size());
    range.candidate_begin = static_cast<std::uint32_t>(flat.positions.size());
    range.candidate_count =
        static_cast<std::uint32_t>(span.input.candidates.size());
    range.safe_span_begin =
        static_cast<std::uint32_t>(flat.safe_spans.size());
    range.task_begin = flat.task_count;
    range.task_capacity = range.candidate_count + 1u;
    range.gap_begin = flat.gap_count;
    range.gap_capacity = range.candidate_count + 1u;
    range.exact_endpoints = 1u;
    range.certificate_available = 1u;
    flat.task_count += range.task_capacity;
    flat.gap_count += range.gap_capacity;
    flat.anchors.push_back(export_anchor(span.left));
    flat.safe_spans.insert(flat.safe_spans.end(), span.safe_spans.begin(),
                           span.safe_spans.end());
    for (std::size_t i = 0u; i < span.input.candidates.size(); ++i) {
      flat.positions.push_back(span.input.candidates[i].position);
      flat.candidate_ranges.push_back(static_cast<std::uint32_t>(r));
      flat.factors.push_back(span.input.candidates[i].factor != 0u ? 1u : 0u);
      flat.truth.push_back(span.truth[i]);
    }
    flat.ranges.push_back(range);
  }
  return flat;
}

std::vector<GapRecord> build_gaps(
    const std::vector<std::unique_ptr<SpanFixture>>& spans,
    const std::vector<std::uint8_t>& truth) {
  std::vector<GapRecord> gaps;
  std::size_t global = 0u;
  for (const auto& owned : spans) {
    const SpanFixture& span = *owned;
    std::uint64_t left = 0u;
    std::uint64_t left_span = span.safe_spans[0];
    for (std::size_t i = 0u; i < span.input.candidates.size(); ++i, ++global) {
      if (truth[global] == 0u) continue;
      const std::uint64_t right = span.input.candidates[i].position;
      if (right - left > left_span)
        gaps.push_back({span.input.identity, left, right});
      left = right;
      left_span = span.safe_spans[i + 1u];
    }
    if (span.input.right_anchor - left > left_span)
      gaps.push_back({span.input.identity, left, span.input.right_anchor});
  }
  return gaps;
}

std::uint64_t terminal_digest(const FlatCorpus& flat,
                              const std::vector<std::uint8_t>& states) {
  require(states.size() == flat.positions.size(), "terminal digest size");
  std::uint64_t digest = kFnvOffset;
  for (std::size_t i = 0u; i < states.size(); ++i) {
    digest = mix(digest, flat.ranges[flat.candidate_ranges[i]].identity);
    digest = mix(digest, i);
    digest = mix(digest, flat.positions[i]);
    digest = mix(digest, states[i]);
  }
  return digest;
}

std::uint64_t gap_digest(const std::vector<GapRecord>& gaps) {
  std::uint64_t digest = kFnvOffset;
  for (const GapRecord& gap : gaps) {
    digest = mix(digest, gap.identity);
    digest = mix(digest, gap.left);
    digest = mix(digest, gap.right);
  }
  return digest;
}

std::vector<std::uint8_t> actual_terminal_states(const FlatCorpus& flat,
                                                  const std::vector<std::uint8_t>& truth) {
  std::vector<std::uint8_t> states(flat.positions.size());
  for (std::size_t i = 0u; i < states.size(); ++i)
    states[i] = flat.factors[i] != 0u ? factor_composite
        : (truth[i] != 0u ? oracle_prime : oracle_composite);
  return states;
}

struct HostFrontierGold {
  mm::BatchedFrontierResult result;
  std::vector<std::uint8_t> states;
  std::vector<GapRecord> gaps;
};

std::uint8_t host_state(mm::FrontierTerminalKind kind) {
  switch (kind) {
    case mm::FrontierTerminalKind::factor_composite: return factor_composite;
    case mm::FrontierTerminalKind::oracle_composite: return oracle_composite;
    case mm::FrontierTerminalKind::oracle_prime: return oracle_prime;
    case mm::FrontierTerminalKind::certified_below_target:
      return certified_below_target;
    case mm::FrontierTerminalKind::routed_to_exhaustive:
      return routed_to_exhaustive;
  }
  throw std::runtime_error("unknown host frontier state");
}

HostFrontierGold build_host_frontier_gold(
    const std::vector<std::unique_ptr<SpanFixture>>& spans,
    std::uint32_t query_capacity) {
  std::vector<mm::BatchedFrontierRange> inputs;
  inputs.reserve(spans.size());
  for (const auto& span : spans) inputs.push_back(span->input);
  mpz_t coordinate;
  mpz_init(coordinate);
  const auto span_provider = [&](std::size_t range_index, std::uint64_t left) {
    const SpanFixture& span = *spans[range_index];
    if (left == 0u)
      return mm::CertifiedCoordinateSpan{true, span.safe_spans[0]};
    const auto it = std::lower_bound(
        span.input.candidates.begin(), span.input.candidates.end(), left,
        [](const mm::BatchedFrontierCandidate& candidate, std::uint64_t value) {
          return candidate.position < value;
        });
    if (it == span.input.candidates.end() || it->position != left)
      return mm::CertifiedCoordinateSpan{false, 0u};
    const std::size_t index =
        static_cast<std::size_t>(it - span.input.candidates.begin());
    return mm::CertifiedCoordinateSpan{true, span.safe_spans[index + 1u]};
  };
  const auto factor_validator = [&](std::size_t range_index, std::size_t,
                                    std::uint64_t position,
                                    std::uint64_t factor) {
    return factor > 1u &&
        (static_cast<std::uint64_t>(mpz_fdiv_ui(
             spans[range_index]->left, static_cast<unsigned long>(factor))) +
         position % factor) % factor == 0u;
  };
  const auto oracle = [&](const std::vector<mm::BatchedFrontierQuery>& queries) {
    std::vector<std::uint8_t> answers;
    answers.reserve(queries.size());
    for (const auto& query : queries)
      answers.push_back(spans[query.range_index]->truth[query.candidate_index]);
    return answers;
  };
  HostFrontierGold gold;
  gold.result = mm::certificate_first_batched_frontier(
      inputs, query_capacity, kQueriesPerRange, span_provider,
      factor_validator, oracle);
  std::size_t total = 0u;
  for (const auto& span : spans) total += span->input.candidates.size();
  gold.states.reserve(total);
  for (std::size_t r = 0u; r < gold.result.ranges.size(); ++r) {
    const auto& output = gold.result.ranges[r];
    require(output.ordered_terminals.size() ==
                spans[r]->input.candidates.size(),
            "host frontier terminal count mismatch");
    for (std::size_t i = 0u; i < output.ordered_terminals.size(); ++i) {
      require(output.ordered_terminals[i].candidate_index == i &&
                  output.ordered_terminals[i].position ==
                      spans[r]->input.candidates[i].position,
              "host frontier terminal order mismatch");
      gold.states.push_back(host_state(output.ordered_terminals[i].kind));
    }
    for (const auto& gap : output.gaps_to_examine)
      gold.gaps.push_back({spans[r]->input.identity, gap.left, gap.right});
  }
  mpz_clear(coordinate);
  return gold;
}

void verify_euler_passes(
    const std::vector<std::unique_ptr<SpanFixture>>& spans,
    const FlatCorpus& flat, const std::vector<std::uint32_t>& queries,
    const std::vector<std::uint8_t>& euler,
    std::vector<std::uint8_t>* exact, std::uint64_t* pass_count,
    bool require_cgbn_gmp_agreement = true,
    std::uint64_t* cgbn_gmp_disagreements = nullptr,
    std::uint64_t* euler_pseudoprimes = nullptr) {
  require(queries.size() == euler.size(), "Euler result count mismatch");
  exact->assign(queries.size(), 0u);
  mpz_t candidate;
  mpz_init(candidate);
  for (std::size_t i = 0u; i < queries.size(); ++i) {
    const std::uint32_t global = queries[i];
    require(global < flat.positions.size() && euler[i] <= 1u,
            "Euler query/result invalid");
    const std::uint32_t range = flat.candidate_ranges[global];
    if (euler[i] != 0u) {
      ++*pass_count;
      mpz_add_ui(candidate, spans[range]->left,
                 static_cast<unsigned long>(flat.positions[global]));
      const bool gmp_euler = gmp_euler_jacobi(candidate);
      if (!gmp_euler && cgbn_gmp_disagreements != nullptr)
        ++*cgbn_gmp_disagreements;
      if (gmp_euler && flat.truth[global] == 0u &&
          euler_pseudoprimes != nullptr)
        ++*euler_pseudoprimes;
      if (require_cgbn_gmp_agreement)
        require(gmp_euler,
                "CGBN Euler pass rejected by GMP verification");
      (*exact)[i] = gmp_euler ? flat.truth[global] : 0u;
    } else {
      require(flat.truth[global] == 0u,
              "CGBN Euler false-negative rejected a GMP prime");
    }
  }
  mpz_clear(candidate);
}

struct DeviceCorpus {
  DeviceAllocation<DeviceRange> ranges;
  DeviceAllocation<cgbn_mem_t<kBits>> anchors;
  DeviceAllocation<std::uint64_t> positions;
  DeviceAllocation<std::uint32_t> candidate_ranges;
  DeviceAllocation<std::uint8_t> factors;
  DeviceAllocation<std::uint64_t> safe_spans;
  DeviceAllocation<std::uint8_t> states;
  DeviceAllocation<DeviceTask> tasks;
  DeviceAllocation<DeviceRangeState> live;
  DeviceAllocation<std::uint32_t> queries;
  DeviceAllocation<std::uint8_t> euler;
  DeviceAllocation<std::uint8_t> exact;
  DeviceAllocation<std::uint32_t> ready;
  DeviceAllocation<std::uint32_t> pending_begin;
  DeviceAllocation<std::uint32_t> pending_count;
  DeviceAllocation<std::uint8_t> range_done;
  DeviceAllocation<std::uint64_t> gap_left;
  DeviceAllocation<std::uint64_t> gap_right;
  DeviceAllocation<std::uint32_t> gap_counts;
  DeviceAllocation<DeviceStats> stats;
  DeviceAllocation<DeviceStats> range_stats;
  DeviceAllocation<DeviceControl> control;
  DeviceAllocation<AsyncControl> async_control;
  DeviceAllocation<std::uint32_t> error;

  DeviceCorpus(const FlatCorpus& flat, std::size_t maximum_queries)
      : ranges(flat.ranges.size()), anchors(flat.anchors.size()),
        positions(flat.positions.size()),
        candidate_ranges(flat.candidate_ranges.size()),
        factors(flat.factors.size()), safe_spans(flat.safe_spans.size()),
        states(flat.positions.size()), tasks(flat.task_count),
        live(flat.ranges.size()), queries(maximum_queries),
        euler(maximum_queries), exact(maximum_queries), ready(maximum_queries),
        pending_begin(flat.ranges.size()), pending_count(flat.ranges.size()),
        range_done(flat.ranges.size()),
        gap_left(flat.gap_count), gap_right(flat.gap_count),
        gap_counts(flat.ranges.size()), stats(1u),
        range_stats(flat.ranges.size()), control(1u), async_control(1u),
        error(1u) {}
};

void launch_parallel_frontier_initialization(DeviceCorpus& device,
                                             std::uint32_t range_count) {
  constexpr std::uint32_t threads = 128u;
  const std::uint32_t blocks = std::max<std::uint32_t>(
      1u, (range_count + threads - 1u) / threads);
  cuda_require(cudaMemsetAsync(device.error.pointer, 0, sizeof(std::uint32_t)),
               "frontier error reset");
  validate_frontier_contract<<<blocks, threads>>>(
      device.ranges.pointer, range_count, kGeneration,
      device.positions.pointer, device.factors.pointer,
      device.safe_spans.pointer, device.states.pointer, device.tasks.pointer,
      device.live.pointer, device.gap_counts.pointer, device.stats.pointer,
      device.control.pointer, device.error.pointer);
  cuda_require(cudaGetLastError(), "validate_frontier_contract launch");
  reset_frontier_state<<<1u, 1u>>>(device.stats.pointer,
                                   device.control.pointer,
                                   device.error.pointer);
  cuda_require(cudaGetLastError(), "reset_frontier_state launch");
  initialize_frontier_ranges<<<blocks, threads>>>(
      device.ranges.pointer, range_count, device.factors.pointer,
      device.safe_spans.pointer, device.states.pointer, device.tasks.pointer,
      device.live.pointer, device.gap_counts.pointer, device.stats.pointer,
      device.error.pointer);
}

template <typename T>
void upload(T* destination, const std::vector<T>& source, const char* where) {
  cuda_require(cudaMemcpy(destination, source.data(), source.size() * sizeof(T),
                          cudaMemcpyHostToDevice), where);
}

template <typename T>
std::vector<T> download(const T* source, std::size_t count, const char* where) {
  std::vector<T> output(count);
  cuda_require(cudaMemcpy(output.data(), source, count * sizeof(T),
                          cudaMemcpyDeviceToHost), where);
  return output;
}

double launch_euler(DeviceCorpus& device, std::uint32_t count) {
  constexpr std::uint32_t instances_per_block = kBlockThreads / kTpi;
  const std::uint32_t blocks =
      (count + instances_per_block - 1u) / instances_per_block;
  return timed_kernel([&]() {
    materialize_and_euler<<<blocks, kBlockThreads>>>(
        device.anchors.pointer, device.candidate_ranges.pointer,
        device.positions.pointer, device.queries.pointer,
        device.euler.pointer, count);
  }, "materialize_and_euler launch");
}

struct OffResult {
  double gpu_ms = 0.0;
  double wall_ms = 0.0;
  std::uint64_t materialized = 0u;
  std::uint64_t euler_passes = 0u;
  std::vector<std::uint8_t> states;
  std::vector<GapRecord> gaps;
};

OffResult run_off(const std::vector<std::unique_ptr<SpanFixture>>& spans,
                  const FlatCorpus& flat, DeviceCorpus& device,
                  const std::vector<std::uint8_t>& gold_states,
                  const std::vector<GapRecord>& gold_gaps) {
  const auto wall_begin = std::chrono::steady_clock::now();
  std::vector<std::uint32_t> queries;
  queries.reserve(flat.positions.size());
  for (std::uint32_t i = 0u; i < flat.positions.size(); ++i)
    if (flat.factors[i] == 0u) queries.push_back(i);
  upload(device.queries.pointer, queries, "OFF query H2D");
  OffResult result;
  result.materialized = queries.size();
  result.gpu_ms = launch_euler(device, static_cast<std::uint32_t>(queries.size()));
  const std::vector<std::uint8_t> euler = download(
      device.euler.pointer, queries.size(), "OFF Euler D2H");
  std::vector<std::uint8_t> exact;
  verify_euler_passes(spans, flat, queries, euler, &exact,
                      &result.euler_passes);
  std::vector<std::uint8_t> decisions(flat.positions.size(), 0u);
  for (std::size_t i = 0u; i < queries.size(); ++i)
    decisions[queries[i]] = exact[i];
  result.states = actual_terminal_states(flat, decisions);
  result.gaps = build_gaps(spans, decisions);
  require(result.states == gold_states,
          "OFF ordered terminal ledger differs from exhaustive GMP gold");
  require(result.gaps == gold_gaps,
          "OFF gap ledger differs from exhaustive GMP gold");
  result.wall_ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - wall_begin).count();
  return result;
}

struct OnResult {
  double gpu_ms = 0.0;
  double wall_ms = 0.0;
  std::uint64_t materialized = 0u;
  std::uint64_t euler_passes = 0u;
  std::uint64_t rounds = 0u;
  DeviceStats stats{};
  std::vector<std::uint8_t> states;
  std::vector<GapRecord> gaps;
};

OnResult run_on(const std::vector<std::unique_ptr<SpanFixture>>& spans,
                const FlatCorpus& flat, DeviceCorpus& device,
                const HostFrontierGold& host_gold,
                const std::vector<GapRecord>& gold_gaps,
                std::uint32_t query_capacity) {
  const auto wall_begin = std::chrono::steady_clock::now();
  OnResult result;
  result.gpu_ms += timed_kernel([&]() {
    launch_parallel_frontier_initialization(
        device, static_cast<std::uint32_t>(flat.ranges.size()));
  }, "initialize_frontier launch");

  for (;;) {
    result.gpu_ms += timed_kernel([&]() {
      schedule_frontier<<<1u, 1u>>>(
          device.ranges.pointer,
          static_cast<std::uint32_t>(flat.ranges.size()),
          device.positions.pointer, device.safe_spans.pointer,
          device.states.pointer, device.tasks.pointer, device.live.pointer,
          device.queries.pointer, query_capacity, device.gap_left.pointer,
          device.gap_right.pointer, device.gap_counts.pointer,
          device.stats.pointer, device.control.pointer, device.error.pointer);
    }, "schedule_frontier launch");
    const std::uint32_t error = download(
        device.error.pointer, 1u, "ON error D2H")[0];
    require(error == success, "ON frontier device error " +
            std::to_string(error));
    const DeviceControl control = download(
        device.control.pointer, 1u, "ON control D2H")[0];
    if (control.done != 0u) break;
    require(control.query_count != 0u && control.query_count <= query_capacity,
            "ON invalid adaptive query count");
    ++result.rounds;
    result.materialized += control.query_count;
    const std::vector<std::uint32_t> queries = download(
        device.queries.pointer, control.query_count, "ON query D2H");
    result.gpu_ms += launch_euler(device, control.query_count);
    const std::vector<std::uint8_t> euler = download(
        device.euler.pointer, control.query_count, "ON Euler D2H");
    std::vector<std::uint8_t> exact;
    verify_euler_passes(spans, flat, queries, euler, &exact,
                        &result.euler_passes);
    upload(device.exact.pointer, exact, "ON exact decisions H2D");
    result.gpu_ms += timed_kernel([&]() {
      apply_frontier_results<<<1u, 1u>>>(
          device.ranges.pointer,
          static_cast<std::uint32_t>(flat.ranges.size()),
          device.queries.pointer, device.exact.pointer, device.states.pointer,
          device.live.pointer, device.stats.pointer, device.control.pointer,
          device.error.pointer);
    }, "apply_frontier_results launch");
  }

  result.states = download(device.states.pointer, flat.positions.size(),
                           "ON terminal ledger D2H");
  const std::vector<std::uint64_t> gap_left = download(
      device.gap_left.pointer, flat.gap_count, "ON gap-left D2H");
  const std::vector<std::uint64_t> gap_right = download(
      device.gap_right.pointer, flat.gap_count, "ON gap-right D2H");
  const std::vector<std::uint32_t> gap_counts = download(
      device.gap_counts.pointer, flat.ranges.size(), "ON gap-count D2H");
  result.stats = download(device.stats.pointer, 1u, "ON stats D2H")[0];
  for (std::size_t r = 0u; r < flat.ranges.size(); ++r) {
    require(gap_counts[r] <= flat.ranges[r].gap_capacity,
            "ON gap count overflow");
    for (std::uint32_t i = 0u; i < gap_counts[r]; ++i)
      result.gaps.push_back({flat.ranges[r].identity,
                             gap_left[flat.ranges[r].gap_begin + i],
                             gap_right[flat.ranges[r].gap_begin + i]});
  }
  require(result.states == host_gold.states,
          "ON ordered terminal ledger differs from exhaustive-GMP frontier gold");
  require(result.gaps == host_gold.gaps,
          "ON gap ledger differs from exhaustive-GMP frontier gold");
  require(result.gaps == gold_gaps,
          "ON gap ledger differs from exhaustive GMP actual gaps");
  const auto& expected = host_gold.result.stats;
  require(result.stats.generated == expected.generated_candidates &&
              result.stats.completed == expected.completed_candidates &&
              result.stats.factor_certified == expected.factor_certified &&
              result.stats.oracle_tested == expected.oracle_tested &&
              result.stats.oracle_primes == expected.oracle_primes &&
              result.stats.oracle_composites == expected.oracle_composites &&
              result.stats.certified_skipped == expected.range_skipped &&
              result.stats.routed_fallback == expected.routed_to_exhaustive &&
              result.stats.certified_brackets == expected.certified_brackets &&
              result.stats.emitted_gaps == expected.emitted_brackets &&
              result.stats.fallback_ranges == expected.fallback_ranges &&
              result.stats.batch_launches == expected.batch_launches &&
              result.stats.maximum_batch == expected.maximum_batch,
          "ON physical/statistical conservation differs from host frontier gold");
  result.wall_ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - wall_begin).count();
  return result;
}

struct CooperativeResult {
  double gpu_ms = 0.0;
  double wall_ms = 0.0;
  double verifier_ms = 0.0;
  double fallback_gpu_ms = 0.0;
  double fallback_wall_ms = 0.0;
  std::uint64_t materialized = 0u;
  std::uint64_t euler_passes = 0u;
  std::uint64_t rounds = 0u;
  std::uint64_t cgbn_gmp_disagreements = 0u;
  std::uint64_t euler_pseudoprimes = 0u;
  std::uint32_t blocks = 0u;
  std::uint32_t blocks_per_sm = 0u;
  bool verifier_rejected = false;
  bool fallback_replayed = false;
  DeviceStats stats{};
  std::vector<std::uint8_t> states;
  std::vector<GapRecord> gaps;
};

CooperativeResult run_on_cooperative(
    const std::vector<std::unique_ptr<SpanFixture>>& spans,
    const FlatCorpus& flat, DeviceCorpus& device,
    const HostFrontierGold& host_gold,
    const std::vector<GapRecord>& gold_gaps,
    std::uint32_t query_capacity,
    std::uint32_t injected_false_positive = UINT32_MAX) {
  const auto wall_begin = std::chrono::steady_clock::now();
  CooperativeResult result;

  int ordinal = 0;
  cuda_require(cudaGetDevice(&ordinal), "cooperative cudaGetDevice");
  cudaDeviceProp properties{};
  cuda_require(cudaGetDeviceProperties(&properties, ordinal),
               "cooperative cudaGetDeviceProperties");
  require(properties.cooperativeLaunch != 0,
          "device lacks cooperative-launch support");
  int active_blocks_per_sm = 0;
  cuda_require(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                   &active_blocks_per_sm, cooperative_speculative_frontier,
                   kBlockThreads, 0u),
               "cooperative occupancy");
  require(active_blocks_per_sm > 0,
          "cooperative kernel has zero resident occupancy");
  result.blocks_per_sm = static_cast<std::uint32_t>(active_blocks_per_sm);
  const std::uint32_t instances_per_block = kBlockThreads / kTpi;
  const std::uint64_t maximum_emitted = std::min<std::uint64_t>(
      query_capacity,
      static_cast<std::uint64_t>(flat.ranges.size()) * kQueriesPerRange);
  const std::uint32_t useful_blocks = static_cast<std::uint32_t>(
      (maximum_emitted + instances_per_block - 1u) / instances_per_block);
  const std::uint32_t resident_blocks = static_cast<std::uint32_t>(
      active_blocks_per_sm * properties.multiProcessorCount);
  result.blocks = std::max<std::uint32_t>(
      1u, std::min<std::uint32_t>(useful_blocks, resident_blocks));

  result.gpu_ms += timed_kernel([&]() {
    launch_parallel_frontier_initialization(
        device, static_cast<std::uint32_t>(flat.ranges.size()));
  }, "cooperative initialize_frontier launch");

  const DeviceRange* ranges = device.ranges.pointer;
  std::uint32_t range_count = static_cast<std::uint32_t>(flat.ranges.size());
  const std::uint64_t* positions = device.positions.pointer;
  const std::uint64_t* safe_spans = device.safe_spans.pointer;
  std::uint8_t* states = device.states.pointer;
  DeviceTask* tasks = device.tasks.pointer;
  DeviceRangeState* live = device.live.pointer;
  std::uint32_t* queries = device.queries.pointer;
  cgbn_mem_t<kBits>* anchors = device.anchors.pointer;
  const std::uint32_t* candidate_ranges = device.candidate_ranges.pointer;
  std::uint8_t* euler = device.euler.pointer;
  std::uint64_t* gap_left_pointer = device.gap_left.pointer;
  std::uint64_t* gap_right_pointer = device.gap_right.pointer;
  std::uint32_t* gap_counts_pointer = device.gap_counts.pointer;
  DeviceStats* stats = device.stats.pointer;
  DeviceControl* control = device.control.pointer;
  std::uint32_t* error_pointer = device.error.pointer;
  void* arguments[] = {
      &ranges, &range_count, &positions, &safe_spans, &states, &tasks, &live,
      &queries, &query_capacity, &anchors, &candidate_ranges, &euler,
      &injected_false_positive, &gap_left_pointer, &gap_right_pointer,
      &gap_counts_pointer, &stats, &control, &error_pointer};
  result.gpu_ms += timed_kernel([&]() {
    cuda_require(cudaLaunchCooperativeKernel(
                     reinterpret_cast<const void*>(
                         cooperative_speculative_frontier),
                     dim3(result.blocks), dim3(kBlockThreads), arguments,
                     0u, nullptr),
                 "cooperative frontier launch");
  }, "cooperative frontier execution");

  const std::uint32_t error = download(
      device.error.pointer, 1u, "cooperative error D2H")[0];
  require(error == success, "cooperative frontier device error " +
          std::to_string(error));
  const DeviceControl final_control = download(
      device.control.pointer, 1u, "cooperative control D2H")[0];
  require(final_control.done != 0u && final_control.finalized != 0u,
          "cooperative frontier did not close");
  result.states = download(device.states.pointer, flat.positions.size(),
                           "cooperative terminal ledger D2H");
  const std::vector<std::uint64_t> gap_left = download(
      device.gap_left.pointer, flat.gap_count, "cooperative gap-left D2H");
  const std::vector<std::uint64_t> gap_right = download(
      device.gap_right.pointer, flat.gap_count, "cooperative gap-right D2H");
  const std::vector<std::uint32_t> gap_counts = download(
      device.gap_counts.pointer, flat.ranges.size(),
      "cooperative gap-count D2H");
  result.stats = download(device.stats.pointer, 1u,
                          "cooperative stats D2H")[0];
  result.materialized = result.stats.oracle_tested;
  result.rounds = result.stats.batch_launches;
  for (std::size_t r = 0u; r < flat.ranges.size(); ++r) {
    require(gap_counts[r] <= flat.ranges[r].gap_capacity,
            "cooperative gap count overflow");
    for (std::uint32_t i = 0u; i < gap_counts[r]; ++i)
      result.gaps.push_back({flat.ranges[r].identity,
                             gap_left[flat.ranges[r].gap_begin + i],
                             gap_right[flat.ranges[r].gap_begin + i]});
  }

  const auto verifier_begin = std::chrono::steady_clock::now();
  std::vector<std::uint32_t> positive_queries;
  for (std::uint32_t i = 0u; i < result.states.size(); ++i) {
    if (result.states[i] == oracle_prime) positive_queries.push_back(i);
    if (result.states[i] == oracle_composite)
      require(flat.truth[i] == 0u,
              "Euler/Jacobi false negative against exact corpus");
  }
  std::vector<std::uint8_t> positive_flags(positive_queries.size(), 1u);
  std::vector<std::uint8_t> exact_positive;
  std::uint64_t tested_positive_count = 0u;
  verify_euler_passes(spans, flat, positive_queries, positive_flags,
                      &exact_positive, &tested_positive_count, false,
                      &result.cgbn_gmp_disagreements,
                      &result.euler_pseudoprimes);
  result.euler_passes = tested_positive_count;
  result.verifier_rejected = std::any_of(
      exact_positive.begin(), exact_positive.end(),
      [](std::uint8_t value) { return value == 0u; });
  result.verifier_ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - verifier_begin).count();

  if (result.verifier_rejected) {
    const OffResult fallback = run_off(
        spans, flat, device, actual_terminal_states(flat, flat.truth),
        gold_gaps);
    result.fallback_replayed = true;
    result.fallback_gpu_ms = fallback.gpu_ms;
    result.fallback_wall_ms = fallback.wall_ms;
    result.states = fallback.states;
    result.gaps = fallback.gaps;
  } else {
    require(result.states == host_gold.states,
            "cooperative terminal ledger differs from frontier gold");
    require(result.gaps == host_gold.gaps && result.gaps == gold_gaps,
            "cooperative gap ledger differs from exact gold");
    const auto& expected = host_gold.result.stats;
    require(result.stats.generated == expected.generated_candidates &&
                result.stats.completed == expected.completed_candidates &&
                result.stats.factor_certified == expected.factor_certified &&
                result.stats.oracle_tested == expected.oracle_tested &&
                result.stats.oracle_primes == expected.oracle_primes &&
                result.stats.oracle_composites == expected.oracle_composites &&
                result.stats.certified_skipped == expected.range_skipped &&
                result.stats.routed_fallback == expected.routed_to_exhaustive &&
                result.stats.certified_brackets == expected.certified_brackets &&
                result.stats.emitted_gaps == expected.emitted_brackets &&
                result.stats.fallback_ranges == expected.fallback_ranges &&
                result.stats.batch_launches == expected.batch_launches &&
                result.stats.maximum_batch == expected.maximum_batch,
            "cooperative statistical conservation differs from frontier gold");
  }
  require((result.fallback_replayed
               ? result.states == actual_terminal_states(flat, flat.truth)
               : result.states == host_gold.states) &&
              result.gaps == gold_gaps,
          "cooperative publication/fallback differs from exhaustive gold");
  result.wall_ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - wall_begin).count();
  return result;
}

struct RangeResidentResult {
  double gpu_ms = 0.0;
  double wall_ms = 0.0;
  double verifier_ms = 0.0;
  double fallback_gpu_ms = 0.0;
  double fallback_wall_ms = 0.0;
  std::uint64_t materialized = 0u;
  std::uint64_t euler_passes = 0u;
  std::uint64_t total_local_rounds = 0u;
  std::uint64_t maximum_local_rounds = 0u;
  std::uint64_t cgbn_gmp_disagreements = 0u;
  std::uint64_t euler_pseudoprimes = 0u;
  bool verifier_rejected = false;
  bool fallback_replayed = false;
  DeviceStats stats{};
  std::vector<std::uint8_t> states;
  std::vector<GapRecord> gaps;
};

RangeResidentResult run_range_resident(
    const std::vector<std::unique_ptr<SpanFixture>>& spans,
    const FlatCorpus& flat, DeviceCorpus& device,
    const HostFrontierGold& host_gold,
    const std::vector<GapRecord>& gold_gaps,
    std::uint32_t injected_false_positive = UINT32_MAX) {
  const auto wall_begin = std::chrono::steady_clock::now();
  RangeResidentResult result;
  cuda_require(cudaMemset(device.error.pointer, 0, sizeof(std::uint32_t)),
               "range-resident error reset");
  result.gpu_ms = timed_kernel([&]() {
    range_resident_speculative_frontier<<<
        static_cast<std::uint32_t>(flat.ranges.size()),
        kRangeBlockThreads>>>(
        device.ranges.pointer, static_cast<std::uint32_t>(flat.ranges.size()),
        kGeneration, device.positions.pointer, device.factors.pointer,
        device.safe_spans.pointer, device.states.pointer, device.tasks.pointer,
        device.live.pointer, device.queries.pointer, device.anchors.pointer,
        device.candidate_ranges.pointer, device.euler.pointer,
        injected_false_positive, device.gap_left.pointer,
        device.gap_right.pointer, device.gap_counts.pointer,
        device.range_stats.pointer, device.error.pointer);
  }, "range-resident frontier execution");

  const std::uint32_t error = download(
      device.error.pointer, 1u, "range-resident error D2H")[0];
  require(error == success, "range-resident device error " +
          std::to_string(error));
  result.states = download(device.states.pointer, flat.positions.size(),
                           "range-resident terminal ledger D2H");
  const std::vector<std::uint64_t> gap_left = download(
      device.gap_left.pointer, flat.gap_count, "range-resident gap-left D2H");
  const std::vector<std::uint64_t> gap_right = download(
      device.gap_right.pointer, flat.gap_count,
      "range-resident gap-right D2H");
  const std::vector<std::uint32_t> gap_counts = download(
      device.gap_counts.pointer, flat.ranges.size(),
      "range-resident gap-count D2H");
  const std::vector<DeviceStats> per_range = download(
      device.range_stats.pointer, flat.ranges.size(),
      "range-resident stats D2H");
  for (const DeviceStats& local : per_range) {
    result.stats.generated += local.generated;
    result.stats.completed += local.completed;
    result.stats.factor_certified += local.factor_certified;
    result.stats.oracle_tested += local.oracle_tested;
    result.stats.oracle_primes += local.oracle_primes;
    result.stats.oracle_composites += local.oracle_composites;
    result.stats.certified_skipped += local.certified_skipped;
    result.stats.routed_fallback += local.routed_fallback;
    result.stats.certified_brackets += local.certified_brackets;
    result.stats.emitted_gaps += local.emitted_gaps;
    result.stats.fallback_ranges += local.fallback_ranges;
    result.stats.batch_launches += local.batch_launches;
    result.stats.maximum_batch = std::max(
        result.stats.maximum_batch, local.maximum_batch);
    result.maximum_local_rounds = std::max(
        result.maximum_local_rounds, local.batch_launches);
  }
  result.total_local_rounds = result.stats.batch_launches;
  result.materialized = result.stats.oracle_tested;
  for (std::size_t r = 0u; r < flat.ranges.size(); ++r) {
    require(gap_counts[r] <= flat.ranges[r].gap_capacity,
            "range-resident gap count overflow");
    for (std::uint32_t i = 0u; i < gap_counts[r]; ++i)
      result.gaps.push_back({flat.ranges[r].identity,
                             gap_left[flat.ranges[r].gap_begin + i],
                             gap_right[flat.ranges[r].gap_begin + i]});
  }

  const auto verifier_begin = std::chrono::steady_clock::now();
  std::vector<std::uint32_t> positive_queries;
  for (std::uint32_t i = 0u; i < result.states.size(); ++i) {
    if (result.states[i] == oracle_prime) positive_queries.push_back(i);
    if (result.states[i] == oracle_composite)
      require(flat.truth[i] == 0u,
              "range-resident Euler false negative against exact corpus");
  }
  std::vector<std::uint8_t> positive_flags(positive_queries.size(), 1u);
  std::vector<std::uint8_t> exact_positive;
  std::uint64_t tested_positive_count = 0u;
  verify_euler_passes(spans, flat, positive_queries, positive_flags,
                      &exact_positive, &tested_positive_count, false,
                      &result.cgbn_gmp_disagreements,
                      &result.euler_pseudoprimes);
  result.euler_passes = tested_positive_count;
  result.verifier_rejected = std::any_of(
      exact_positive.begin(), exact_positive.end(),
      [](std::uint8_t value) { return value == 0u; });
  result.verifier_ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - verifier_begin).count();

  if (result.verifier_rejected) {
    const OffResult fallback = run_off(
        spans, flat, device, actual_terminal_states(flat, flat.truth),
        gold_gaps);
    result.fallback_replayed = true;
    result.fallback_gpu_ms = fallback.gpu_ms;
    result.fallback_wall_ms = fallback.wall_ms;
    result.states = fallback.states;
    result.gaps = fallback.gaps;
  } else {
    require(result.states == host_gold.states,
            "range-resident terminal ledger differs from frontier gold");
    require(result.gaps == host_gold.gaps && result.gaps == gold_gaps,
            "range-resident gap ledger differs from exact gold");
    const auto& expected = host_gold.result.stats;
    require(result.stats.generated == expected.generated_candidates &&
                result.stats.completed == expected.completed_candidates &&
                result.stats.factor_certified == expected.factor_certified &&
                result.stats.oracle_tested == expected.oracle_tested &&
                result.stats.oracle_primes == expected.oracle_primes &&
                result.stats.oracle_composites == expected.oracle_composites &&
                result.stats.certified_skipped == expected.range_skipped &&
                result.stats.routed_fallback == expected.routed_to_exhaustive &&
                result.stats.certified_brackets == expected.certified_brackets &&
                result.stats.emitted_gaps == expected.emitted_brackets &&
                result.stats.fallback_ranges == expected.fallback_ranges,
            "range-resident statistical conservation differs from frontier gold");
  }
  require((result.fallback_replayed
               ? result.states == actual_terminal_states(flat, flat.truth)
               : result.states == host_gold.states) &&
              result.gaps == gold_gaps,
          "range-resident publication/fallback differs from exhaustive gold");
  result.wall_ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - wall_begin).count();
  return result;
}

struct AsyncSplitResult {
  double gpu_ms = 0.0;
  double async_gpu_wall_ms = 0.0;
  double wall_ms = 0.0;
  double verifier_ms = 0.0;
  double fallback_gpu_ms = 0.0;
  double fallback_wall_ms = 0.0;
  std::uint64_t materialized = 0u;
  std::uint64_t logical_materialized = 0u;
  std::uint64_t euler_passes = 0u;
  std::uint64_t cgbn_gmp_disagreements = 0u;
  std::uint64_t euler_pseudoprimes = 0u;
  std::uint32_t worker_blocks = 0u;
  std::uint32_t worker_blocks_per_sm = 0u;
  bool verifier_rejected = false;
  bool fallback_replayed = false;
  DeviceStats stats{};
  AsyncControl control{};
  std::vector<std::uint8_t> states;
  std::vector<GapRecord> gaps;
};

AsyncSplitResult run_async_split(
    const std::vector<std::unique_ptr<SpanFixture>>& spans,
    const FlatCorpus& flat, DeviceCorpus& device,
    const HostFrontierGold& host_gold,
    const std::vector<GapRecord>& gold_gaps,
    std::uint32_t injected_false_positive = UINT32_MAX) {
  const auto wall_begin = std::chrono::steady_clock::now();
  AsyncSplitResult result;
  cuda_require(cudaMemset(device.error.pointer, 0, sizeof(std::uint32_t)),
               "async error reset");
  cuda_require(cudaMemset(device.async_control.pointer, 0,
                          sizeof(AsyncControl)),
               "async control reset");
  result.gpu_ms += timed_kernel([&]() {
    launch_parallel_frontier_initialization(
        device, static_cast<std::uint32_t>(flat.ranges.size()));
  }, "async initialize_frontier launch");

  int ordinal = 0;
  cuda_require(cudaGetDevice(&ordinal), "async cudaGetDevice");
  cudaDeviceProp properties{};
  cuda_require(cudaGetDeviceProperties(&properties, ordinal),
               "async cudaGetDeviceProperties");
  require(properties.concurrentKernels != 0,
          "device lacks concurrent-kernel support");
  int active_blocks_per_sm = 0;
  cuda_require(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                   &active_blocks_per_sm, async_cgbn_workers,
                   kBlockThreads, 0u),
               "async worker occupancy");
  require(active_blocks_per_sm > 0,
          "async worker has zero resident occupancy");
  // Six resident blocks per SM created thousands of queue pollers and made the
  // larger 3090 scale worse than the 3060.  Two blocks retain eight CGBN warps
  // per SM while leaving enough residency for the controller and removing the
  // measured central-atomic storm.
  result.worker_blocks_per_sm = std::min<std::uint32_t>(
      2u, static_cast<std::uint32_t>(active_blocks_per_sm));
  result.worker_blocks = std::max<std::uint32_t>(
      1u, result.worker_blocks_per_sm * properties.multiProcessorCount);

  int least_priority = 0;
  int greatest_priority = 0;
  cuda_require(cudaDeviceGetStreamPriorityRange(
                   &least_priority, &greatest_priority),
               "async stream priority range");
  cudaStream_t controller_stream = nullptr;
  cudaStream_t worker_stream = nullptr;
  cuda_require(cudaStreamCreateWithPriority(
                   &controller_stream, cudaStreamNonBlocking,
                   greatest_priority),
               "async controller stream create");
  cuda_require(cudaStreamCreateWithPriority(
                   &worker_stream, cudaStreamNonBlocking, least_priority),
               "async worker stream create");
  const std::uint32_t queue_capacity =
      static_cast<std::uint32_t>(flat.positions.size());
  const auto async_begin = std::chrono::steady_clock::now();
  async_frontier_controller<<<1u, 1u, 0u, controller_stream>>>(
      device.ranges.pointer, static_cast<std::uint32_t>(flat.ranges.size()),
      device.positions.pointer, device.safe_spans.pointer,
      device.states.pointer, device.tasks.pointer, device.live.pointer,
      device.queries.pointer, device.euler.pointer, device.ready.pointer,
      device.pending_begin.pointer, device.pending_count.pointer,
      device.range_done.pointer, queue_capacity, injected_false_positive,
      device.gap_left.pointer, device.gap_right.pointer,
      device.gap_counts.pointer, device.stats.pointer,
      device.async_control.pointer, device.error.pointer);
  cuda_require(cudaGetLastError(), "async controller launch");
  async_cgbn_workers<<<result.worker_blocks, kBlockThreads, 0u,
                       worker_stream>>>(
      device.anchors.pointer, device.candidate_ranges.pointer,
      device.positions.pointer, device.queries.pointer,
      device.euler.pointer, device.ready.pointer,
      device.async_control.pointer);
  cuda_require(cudaGetLastError(), "async workers launch");
  cuda_require(cudaDeviceSynchronize(), "async split execution");
  result.async_gpu_wall_ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - async_begin).count();
  result.gpu_ms += result.async_gpu_wall_ms;
  cuda_require(cudaStreamDestroy(controller_stream),
               "async controller stream destroy");
  cuda_require(cudaStreamDestroy(worker_stream),
               "async worker stream destroy");

  const std::uint32_t error = download(
      device.error.pointer, 1u, "async error D2H")[0];
  require(error == success, "async device error " + std::to_string(error));
  result.control = download(device.async_control.pointer, 1u,
                            "async control D2H")[0];
  require(result.control.done != 0u &&
              result.control.published == result.control.claimed &&
              result.control.published == result.control.completed,
          "async queue did not drain exactly");
  result.states = download(device.states.pointer, flat.positions.size(),
                           "async terminal ledger D2H");
  const std::vector<std::uint64_t> gap_left = download(
      device.gap_left.pointer, flat.gap_count, "async gap-left D2H");
  const std::vector<std::uint64_t> gap_right = download(
      device.gap_right.pointer, flat.gap_count, "async gap-right D2H");
  const std::vector<std::uint32_t> gap_counts = download(
      device.gap_counts.pointer, flat.ranges.size(), "async gap-count D2H");
  result.stats = download(device.stats.pointer, 1u, "async stats D2H")[0];
  result.materialized = result.control.published;
  result.logical_materialized = result.stats.oracle_tested;
  const std::vector<std::uint32_t> async_queries = download(
      device.queries.pointer, result.control.published, "async queries D2H");
  const std::vector<std::uint8_t> async_euler = download(
      device.euler.pointer, result.control.published, "async Euler D2H");
  const std::vector<std::uint32_t> async_ready = download(
      device.ready.pointer, result.control.published, "async ready D2H");
  require(result.logical_materialized <= result.materialized &&
              result.materialized - result.logical_materialized <
                  8u * result.stats.batch_launches,
          "async physical/logical queue conservation mismatch");
  for (std::size_t r = 0u; r < flat.ranges.size(); ++r) {
    require(gap_counts[r] <= flat.ranges[r].gap_capacity,
            "async gap count overflow");
    for (std::uint32_t i = 0u; i < gap_counts[r]; ++i)
      result.gaps.push_back({flat.ranges[r].identity,
                             gap_left[flat.ranges[r].gap_begin + i],
                             gap_right[flat.ranges[r].gap_begin + i]});
  }

  const auto verifier_begin = std::chrono::steady_clock::now();
  std::vector<std::uint32_t> positive_queries;
  for (std::uint32_t i = 0u; i < result.states.size(); ++i) {
    if (result.states[i] == oracle_prime) positive_queries.push_back(i);
    if (result.states[i] == oracle_composite && flat.truth[i] != 0u) {
      std::ostringstream trace;
      trace << "async Euler false negative candidate=" << i
            << " range=" << flat.candidate_ranges[i]
            << " position=" << flat.positions[i] << " tickets=";
      bool first = true;
      for (std::uint32_t ticket = 0u; ticket < async_queries.size(); ++ticket) {
        if (async_queries[ticket] != i) continue;
        if (!first) trace << ',';
        first = false;
        trace << ticket << ':' << static_cast<unsigned>(async_euler[ticket])
              << ':' << async_ready[ticket];
      }
      require(false, trace.str());
    }
  }
  std::vector<std::uint8_t> positive_flags(positive_queries.size(), 1u);
  std::vector<std::uint8_t> exact_positive;
  std::uint64_t tested_positive_count = 0u;
  verify_euler_passes(spans, flat, positive_queries, positive_flags,
                      &exact_positive, &tested_positive_count, false,
                      &result.cgbn_gmp_disagreements,
                      &result.euler_pseudoprimes);
  result.euler_passes = tested_positive_count;
  result.verifier_rejected = std::any_of(
      exact_positive.begin(), exact_positive.end(),
      [](std::uint8_t value) { return value == 0u; });
  result.verifier_ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - verifier_begin).count();

  if (result.verifier_rejected) {
    const OffResult fallback = run_off(
        spans, flat, device, actual_terminal_states(flat, flat.truth),
        gold_gaps);
    result.fallback_replayed = true;
    result.fallback_gpu_ms = fallback.gpu_ms;
    result.fallback_wall_ms = fallback.wall_ms;
    result.states = fallback.states;
    result.gaps = fallback.gaps;
  } else {
    require(result.states == host_gold.states,
            "async terminal ledger differs from frontier gold");
    require(result.gaps == host_gold.gaps && result.gaps == gold_gaps,
            "async gap ledger differs from exact gold");
    const auto& expected = host_gold.result.stats;
    require(result.stats.generated == expected.generated_candidates &&
                result.stats.completed == expected.completed_candidates &&
                result.stats.factor_certified == expected.factor_certified &&
                result.stats.oracle_tested == expected.oracle_tested &&
                result.stats.oracle_primes == expected.oracle_primes &&
                result.stats.oracle_composites == expected.oracle_composites &&
                result.stats.certified_skipped == expected.range_skipped &&
                result.stats.routed_fallback == expected.routed_to_exhaustive &&
                result.stats.certified_brackets == expected.certified_brackets &&
                result.stats.emitted_gaps == expected.emitted_brackets &&
                result.stats.fallback_ranges == expected.fallback_ranges,
            "async statistical conservation differs from frontier gold");
  }
  require((result.fallback_replayed
               ? result.states == actual_terminal_states(flat, flat.truth)
               : result.states == host_gold.states) &&
              result.gaps == gold_gaps,
          "async publication/fallback differs from exhaustive gold");
  result.wall_ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - wall_begin).count();
  return result;
}

void test_fallback_and_stale(const FlatCorpus& flat, DeviceCorpus& device,
                             const OffResult& off) {
  DeviceRange one = flat.ranges.front();
  one.task_begin = 0u;
  one.gap_begin = 0u;
  one.certificate_available = 0u;
  cuda_require(cudaMemcpy(device.ranges.pointer, &one, sizeof(one),
                          cudaMemcpyHostToDevice), "fallback range H2D");
  launch_parallel_frontier_initialization(device, 1u);
  cuda_require(cudaGetLastError(), "fallback initialize launch");
  schedule_frontier<<<1u, 1u>>>(
      device.ranges.pointer, 1u, device.positions.pointer,
      device.safe_spans.pointer, device.states.pointer, device.tasks.pointer,
      device.live.pointer, device.queries.pointer, kDefaultQueryCapacity,
      device.gap_left.pointer, device.gap_right.pointer,
      device.gap_counts.pointer, device.stats.pointer, device.control.pointer,
      device.error.pointer);
  cuda_require(cudaDeviceSynchronize(), "fallback kernels");
  require(download(device.error.pointer, 1u, "fallback error D2H")[0] == success,
          "unavailable certificate did not fail open");
  const DeviceStats fallback_stats = download(
      device.stats.pointer, 1u, "fallback stats D2H")[0];
  const std::vector<std::uint8_t> fallback_states = download(
      device.states.pointer, one.candidate_count, "fallback states D2H");
  require(fallback_stats.generated == one.candidate_count &&
              fallback_stats.completed == one.candidate_count &&
              fallback_stats.routed_fallback == one.candidate_count &&
              fallback_stats.fallback_ranges == 1u &&
              std::all_of(fallback_states.begin(), fallback_states.end(),
                          [](std::uint8_t state) {
                            return state == routed_to_exhaustive;
                          }),
          "whole-span fallback conservation failed");
  require(!off.states.empty(), "OFF exact fallback result unavailable");

  one.certificate_available = 1u;
  cuda_require(cudaMemcpy(device.ranges.pointer, &one, sizeof(one),
                          cudaMemcpyHostToDevice), "malformed range H2D");
  const std::uint8_t malformed = 2u;
  cuda_require(cudaMemcpy(device.factors.pointer + one.candidate_begin,
                          &malformed, 1u, cudaMemcpyHostToDevice),
               "malformed certificate H2D");
  launch_parallel_frontier_initialization(device, 1u);
  cuda_require(cudaDeviceSynchronize(), "malformed fallback initialize");
  const DeviceStats malformed_stats = download(
      device.stats.pointer, 1u, "malformed stats D2H")[0];
  require(download(device.error.pointer, 1u, "malformed error D2H")[0] == success &&
              malformed_stats.routed_fallback == one.candidate_count &&
              malformed_stats.fallback_ranges == 1u,
          "malformed factor evidence did not route the complete span");
  cuda_require(cudaMemcpy(device.factors.pointer + one.candidate_begin,
                          flat.factors.data() + one.candidate_begin, 1u,
                          cudaMemcpyHostToDevice), "restore factor certificate");

  --one.generation;
  cuda_require(cudaMemcpy(device.ranges.pointer, &one, sizeof(one),
                          cudaMemcpyHostToDevice), "stale range H2D");
  cuda_require(cudaMemset(device.states.pointer, 0xA5,
                          one.candidate_count * sizeof(std::uint8_t)),
               "stale state sentinel");
  cuda_require(cudaMemset(device.gap_left.pointer, 0xA5,
                          one.gap_capacity * sizeof(std::uint64_t)),
               "stale gap sentinel");
  cuda_require(cudaMemset(device.gap_counts.pointer, 0xA5,
                          sizeof(std::uint32_t)), "stale gap-count sentinel");
  cuda_require(cudaMemset(device.stats.pointer, 0xA5, sizeof(DeviceStats)),
               "stale stats sentinel");
  launch_parallel_frontier_initialization(device, 1u);
  cuda_require(cudaDeviceSynchronize(), "stale initialize");
  require(download(device.error.pointer, 1u, "stale error D2H")[0] ==
              stale_generation,
          "stale generation was not rejected");
  const std::vector<std::uint8_t> stale_states = download(
      device.states.pointer, one.candidate_count, "stale states D2H");
  const DeviceStats stale_stats = download(
      device.stats.pointer, 1u, "stale stats D2H")[0];
  const std::uint32_t stale_gap_count = download(
      device.gap_counts.pointer, 1u, "stale gap-count D2H")[0];
  require(std::all_of(stale_states.begin(), stale_states.end(),
                      [](std::uint8_t state) { return state == 0xA5u; }) &&
              stale_stats.generated == UINT64_C(0xA5A5A5A5A5A5A5A5) &&
              stale_gap_count == UINT32_C(0xA5A5A5A5),
          "stale generation partially published terminals/gaps/stats");
}

#if 0  // Superseded by the independently sealed open-boundary screen tool.
struct OpenBoundarySweepResult {
  std::uint32_t window = 0u;
  std::uint64_t safe_gap = 0u;
  std::uint64_t stride = 0u;
  std::uint64_t exhaustive_prp = 0u;
  std::uint64_t provisional_prp = 0u;
  std::uint64_t boundary_prp = 0u;
  std::uint64_t fallback_replay_prp = 0u;
  std::uint64_t physical_prp = 0u;
  std::uint64_t verified_anchors = 0u;
  std::uint64_t certified_candidates = 0u;
  std::uint64_t successful_spans = 0u;
  std::uint64_t fallback_spans = 0u;
  std::uint64_t useful_gold = 0u;
  std::uint64_t useful_observed = 0u;
  std::uint64_t false_anchor_physical_prp = 0u;
  bool compatible = true;
  bool exact = true;
  bool false_anchor_fallback = false;
};

std::uint32_t host_center_out(std::uint32_t begin, std::uint32_t end,
                              std::uint32_t cursor) {
  const std::uint32_t length = end - begin;
  const std::uint32_t middle = begin + length / 2u;
  if (cursor == 0u) return middle;
  const std::uint32_t left_count = middle - begin;
  const std::uint32_t right_count = end - middle - 1u;
  const std::uint32_t paired =
      2u * std::min(left_count, right_count);
  const std::uint32_t tail = cursor - 1u;
  if (tail < paired) {
    const std::uint32_t distance = tail / 2u + 1u;
    return (tail & 1u) == 0u ? middle - distance : middle + distance;
  }
  const std::uint32_t remainder = tail - paired;
  const std::uint32_t common = paired / 2u;
  return left_count > right_count ? middle - (common + remainder + 1u)
                                  : middle + (common + remainder + 1u);
}

std::uint64_t c4_candidate_offset(const SpanFixture& span,
                                  std::size_t candidate) {
  require(candidate < span.input.candidates.size(),
          "C4 candidate offset index overflow");
  const std::uint64_t position =
      span.input.candidates[candidate].position;
  require(position >= span.row_origin_from_left,
          "C4 candidate precedes row origin");
  const std::uint64_t offset = position - span.row_origin_from_left;
  require(offset >= span.scan_begin && offset < span.scan_end,
          "C4 candidate escaped open-boundary scan domain");
  return offset;
}

std::uint64_t open_boundary_safe_gap(const SpanFixture& span) {
  mpz_t coordinate;
  mpz_init_set(coordinate, span.base);
  mpz_add_ui(coordinate, coordinate, span.scan_begin);
  const std::uint64_t target =
      canonical_target_size(coordinate, span.target_q48);
  mpz_clear(coordinate);
  const std::uint64_t raw = target > 2u ? target - 2u : 0u;
  return raw & ~UINT64_C(1);
}

/*
 * No manufactured prevprime/nextprime endpoints participate here.  Each
 * bounded-jitter window acquires one provisional internal Euler anchor.  A
 * successful transaction verifies every used anchor with GMP, certifies only
 * cells between the first/last verified anchors, and exhausts the two open
 * boundary fragments.  A missing window replays the complete untouched row.
 */
OpenBoundarySweepResult screen_c4_open_boundaries(
    const std::vector<std::unique_ptr<SpanFixture>>& spans,
    std::size_t span_count, std::uint32_t window,
    bool inject_false_anchor) {
  OpenBoundarySweepResult result;
  result.window = window;
  require(span_count != 0u && span_count <= spans.size(),
          "open-boundary span count invalid");
  bool have_used_anchor = false;

  for (std::size_t r = 0u; r < span_count; ++r) {
    const SpanFixture& span = *spans[r];
    const std::uint64_t safe_gap = open_boundary_safe_gap(span);
    if (r == 0u) result.safe_gap = safe_gap;
    require(safe_gap == result.safe_gap,
            "C4 target-size constancy drifted across rows");
    if (safe_gap < 2u || window == 0u ||
        static_cast<std::uint64_t>(window) * 2u > safe_gap) {
      result.compatible = false;
      continue;
    }
    const std::uint64_t stride = safe_gap - window;
    if (r == 0u) result.stride = stride;
    require(stride == result.stride && stride != 0u,
            "open-boundary stride invalid");

    const std::size_t candidates = span.input.candidates.size();
    result.exhaustive_prp += candidates;
    std::vector<std::uint8_t> tested(candidates, 0u);
    std::vector<std::size_t> anchors;
    bool fallback = false;
    for (std::uint64_t begin = span.scan_begin;
         begin + window <= span.scan_end;
         begin += stride) {
      const std::uint64_t end = begin + window;
      const auto first = std::lower_bound(
          span.input.candidates.begin(), span.input.candidates.end(), begin,
          [&](const mm::BatchedFrontierCandidate& candidate,
              std::uint64_t value) {
            return candidate.position - span.row_origin_from_left < value;
          });
      const auto last = std::lower_bound(
          span.input.candidates.begin(), span.input.candidates.end(), end,
          [&](const mm::BatchedFrontierCandidate& candidate,
              std::uint64_t value) {
            return candidate.position - span.row_origin_from_left < value;
          });
      const std::uint32_t first_index = static_cast<std::uint32_t>(
          first - span.input.candidates.begin());
      const std::uint32_t last_index = static_cast<std::uint32_t>(
          last - span.input.candidates.begin());
      bool found = false;
      for (std::uint32_t cursor = 0u;
           cursor < last_index - first_index; ++cursor) {
        const std::uint32_t index =
            host_center_out(first_index, last_index, cursor);
        if (tested[index] == 0u) {
          tested[index] = 1u;
          ++result.provisional_prp;
        }
        /* The sealed C4 pass bit was produced by the actual CGBN Euler
         * implementation and is independently equal to GMP truth. */
        if (span.truth[index] != 0u) {
          anchors.push_back(index);
          found = true;
          have_used_anchor = true;
          break;
        }
      }
      if (!found) {
        fallback = true;
        break;
      }
      if (begin > UINT64_MAX - stride) break;
    }

    if (fallback || anchors.empty()) {
      ++result.fallback_spans;
      result.fallback_replay_prp += candidates;
      result.physical_prp += std::count(tested.begin(), tested.end(), 1u) +
                             candidates;
      std::uint64_t previous_prime = UINT64_MAX;
      for (std::size_t i = 0u; i < candidates; ++i) {
        if (span.truth[i] == 0u) continue;
        const std::uint64_t offset = c4_candidate_offset(span, i);
        if (previous_prime != UINT64_MAX &&
            offset - previous_prime > safe_gap) {
          ++result.useful_gold;
          ++result.useful_observed;
        }
        previous_prime = offset;
      }
      continue;
    }

    std::sort(anchors.begin(), anchors.end());
    anchors.erase(std::unique(anchors.begin(), anchors.end()), anchors.end());
    for (std::size_t i = 1u; i < anchors.size(); ++i) {
      require(c4_candidate_offset(span, anchors[i]) -
                  c4_candidate_offset(span, anchors[i - 1u]) <= safe_gap,
              "bounded-jitter anchor distance exceeds exact safe gap");
    }
    result.verified_anchors += anchors.size();
    ++result.successful_spans;
    const std::size_t first_anchor = anchors.front();
    const std::size_t last_anchor = anchors.back();
    for (std::size_t i = 0u; i < candidates; ++i) {
      if (i > first_anchor && i < last_anchor) {
        if (tested[i] == 0u) ++result.certified_candidates;
      } else if (tested[i] == 0u) {
        tested[i] = 1u;
        ++result.boundary_prp;
      }
    }
    result.physical_prp += std::count(tested.begin(), tested.end(), 1u);

    std::uint64_t previous_prime = UINT64_MAX;
    std::size_t previous_index = 0u;
    for (std::size_t i = 0u; i < candidates; ++i) {
      if (span.truth[i] == 0u) continue;
      const std::uint64_t offset = c4_candidate_offset(span, i);
      if (previous_prime != UINT64_MAX && offset - previous_prime > safe_gap) {
        ++result.useful_gold;
        const bool in_exhaustive_prefix = i <= first_anchor;
        const bool in_exhaustive_suffix = previous_index >= last_anchor;
        if (in_exhaustive_prefix || in_exhaustive_suffix)
          ++result.useful_observed;
      }
      previous_prime = offset;
      previous_index = i;
    }
  }

  if (result.compatible) {
    result.exact = result.useful_observed == result.useful_gold;
    require(result.exact,
            "open-boundary useful-gap ledger differs from exhaustive C4");
  }
  if (inject_false_anchor && have_used_anchor) {
    /* Transactional publication occurs only after the complete anchor list
     * verifies.  Flip one verdict: no proposal may commit and the untouched
     * complete corpus is replayed after the speculative work. */
    result.false_anchor_fallback = true;
    result.false_anchor_physical_prp =
        result.provisional_prp + result.exhaustive_prp;
    require(result.false_anchor_physical_prp >= result.exhaustive_prp,
            "false-anchor fallback did not replay the complete batch");
  }
  return result;
}
#endif

int run_main(int argc, char** argv) {
  try {
    const char* fixture_path = argument(argc, argv, "--fixture");
    const bool real_c4 = fixture_path != nullptr;
    const std::uint32_t device_ordinal = static_cast<std::uint32_t>(parse_u64(
        argument(argc, argv, "--device") ? argument(argc, argv, "--device") : "0",
        "--device", 0u, 31u));
    const std::uint32_t span_count = static_cast<std::uint32_t>(parse_u64(
        argument(argc, argv, "--spans") ? argument(argc, argv, "--spans") : "128",
        "--spans", 128u, 512u));
    const std::uint32_t replicas = static_cast<std::uint32_t>(parse_u64(
        argument(argc, argv, "--replicas")
            ? argument(argc, argv, "--replicas") : "128",
        "--replicas", 16u, 512u));
    const std::uint64_t target_merit = parse_u64(
        argument(argc, argv, "--target-merit")
            ? argument(argc, argv, "--target-merit") : "22",
        "--target-merit", 1u, 64u);
    const std::uint32_t query_capacity = static_cast<std::uint32_t>(parse_u64(
        argument(argc, argv, "--query-capacity")
            ? argument(argc, argv, "--query-capacity")
            : (real_c4 ? "16384" : "4096"),
        "--query-capacity", 512u, 16384u));
    require(argc == 1 || (argc - 1) % 2 == 0, "arguments must be name/value pairs");

    int device_count = 0;
    cuda_require(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
    require(device_ordinal < static_cast<std::uint32_t>(device_count),
            "device ordinal unavailable");
    cuda_require(cudaSetDevice(static_cast<int>(device_ordinal)), "cudaSetDevice");
    cudaDeviceProp properties{};
    cuda_require(cudaGetDeviceProperties(&properties,
                                         static_cast<int>(device_ordinal)),
                 "cudaGetDeviceProperties");
    require(properties.major == 8 && properties.minor == 6,
            "E03c3 falsifier requires sm_86");
    cuda_require(cudaFree(nullptr), "CUDA context warmup");

    const auto gold_begin = std::chrono::steady_clock::now();
    std::vector<std::unique_ptr<SpanFixture>> spans;
    const std::uint64_t target_q48 = q48(target_merit);
    std::size_t unique_span_count = 0u;
    if (real_c4) {
      const std::vector<std::unique_ptr<SpanFixture>> unique =
          load_c4_unique_spans(fixture_path, target_q48);
      unique_span_count = unique.size();
      spans.reserve(unique_span_count * replicas);
      for (std::uint32_t replica = 0u; replica < replicas; ++replica) {
        for (std::size_t r = 0u; r < unique.size(); ++r) {
          spans.push_back(clone_span(
              *unique[r], UINT64_C(1000000) +
                  static_cast<std::uint64_t>(replica) * unique.size() + r));
        }
      }
    } else {
      unique_span_count = span_count;
      spans.reserve(span_count);
      for (std::uint32_t i = 0u; i < span_count; ++i)
        spans.push_back(make_span(
            UINT64_C(1000000) + i, target_q48,
            UINT64_C(0x9E3779B97F4A7C15) *
                (static_cast<std::uint64_t>(i) + 1u)));
    }
    const FlatCorpus flat = flatten(spans);
    require(flat.positions.size() <= UINT32_MAX,
            "candidate corpus exceeds 32-bit device index");
    const std::vector<std::uint8_t> gold_states =
        actual_terminal_states(flat, flat.truth);
    const std::vector<GapRecord> gold_gaps = build_gaps(spans, flat.truth);
    const HostFrontierGold frontier_gold =
        build_host_frontier_gold(spans, query_capacity);
    require(frontier_gold.gaps == gold_gaps,
            "host frontier gold differs from exhaustive GMP gap gold");
    const double gold_wall_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - gold_begin).count();

    std::size_t factor_uncovered = 0u;
    std::size_t exact_primes = 0u;
    for (std::size_t i = 0u; i < flat.positions.size(); ++i) {
      factor_uncovered += flat.factors[i] == 0u;
      exact_primes += flat.truth[i] != 0u;
    }
    require(factor_uncovered != 0u && frontier_gold.result.stats.oracle_tested != 0u,
            "corpus has no discriminating work");
    if (real_c4) {
      require(flat.positions.size() ==
                  static_cast<std::size_t>(kC4Records) * replicas &&
                  frontier_gold.result.stats.oracle_tested ==
                      static_cast<std::uint64_t>(318u) * replicas &&
                  gold_gaps.size() == replicas,
              "replicated C4 2160->318 identity drifted");
    }
#if 0
    std::vector<OpenBoundarySweepResult> open_boundary_sweep;
    if (real_c4) {
      constexpr std::array<std::uint32_t, 7u> kWindows = {
          512u, 1024u, 2048u, 3072u, 4096u, 5120u, 5562u};
      open_boundary_sweep.reserve(kWindows.size());
      for (const std::uint32_t window : kWindows) {
        open_boundary_sweep.push_back(screen_c4_open_boundaries(
            spans, unique_span_count, window, true));
      }
    }
#endif
    const std::size_t maximum_queries =
        std::max<std::size_t>(factor_uncovered, query_capacity);
    DeviceCorpus device(flat, maximum_queries);
    const auto upload_begin = std::chrono::steady_clock::now();
    upload(device.ranges.pointer, flat.ranges, "range H2D");
    upload(device.anchors.pointer, flat.anchors, "anchor H2D");
    upload(device.positions.pointer, flat.positions, "positions H2D");
    upload(device.candidate_ranges.pointer, flat.candidate_ranges,
           "candidate-range H2D");
    upload(device.factors.pointer, flat.factors, "factor H2D");
    upload(device.safe_spans.pointer, flat.safe_spans, "safe-span H2D");
    const double shared_upload_wall_ms =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - upload_begin).count();

    std::vector<std::uint32_t> warm_query(1u);
    for (std::uint32_t i = 0u; i < flat.factors.size(); ++i) {
      if (flat.factors[i] == 0u) {
        warm_query[0] = i;
        break;
      }
    }
    upload(device.queries.pointer, warm_query, "warm query H2D");
    const double warm_gpu_ms = launch_euler(device, 1u);

    const OffResult off = run_off(spans, flat, device, gold_states, gold_gaps);
    upload(device.ranges.pointer, flat.ranges, "restore ranges for ON");
    const OnResult on = run_on(spans, flat, device, frontier_gold, gold_gaps,
                               query_capacity);
    const CooperativeResult cooperative = run_on_cooperative(
        spans, flat, device, frontier_gold, gold_gaps, query_capacity);
    std::uint32_t injected_candidate = UINT32_MAX;
    for (std::uint32_t i = 0u; i < cooperative.states.size(); ++i) {
      if (cooperative.states[i] == oracle_composite) {
        injected_candidate = i;
        break;
      }
    }
    require(injected_candidate != UINT32_MAX,
            "no tested composite available for false-positive injection");
    const CooperativeResult injected = run_on_cooperative(
        spans, flat, device, frontier_gold, gold_gaps, query_capacity,
        injected_candidate);
    require(injected.verifier_rejected && injected.fallback_replayed,
            "false-positive transaction did not force exhaustive fallback");
    const RangeResidentResult range_resident = run_range_resident(
        spans, flat, device, frontier_gold, gold_gaps);
    std::uint32_t range_injected_candidate = UINT32_MAX;
    for (std::uint32_t i = 0u; i < range_resident.states.size(); ++i) {
      if (range_resident.states[i] == oracle_composite) {
        range_injected_candidate = i;
        break;
      }
    }
    require(range_injected_candidate != UINT32_MAX,
            "no range-resident composite available for injection");
    const RangeResidentResult range_injected = run_range_resident(
        spans, flat, device, frontier_gold, gold_gaps,
        range_injected_candidate);
    require(range_injected.verifier_rejected &&
                range_injected.fallback_replayed,
            "range-resident false positive did not force exact fallback");
    const AsyncSplitResult async_split = run_async_split(
        spans, flat, device, frontier_gold, gold_gaps);
    std::uint32_t async_injected_candidate = UINT32_MAX;
    for (std::uint32_t i = 0u; i < async_split.states.size(); ++i) {
      if (async_split.states[i] == oracle_composite) {
        async_injected_candidate = i;
        break;
      }
    }
    require(async_injected_candidate != UINT32_MAX,
            "no async composite available for injection");
    const AsyncSplitResult async_injected = run_async_split(
        spans, flat, device, frontier_gold, gold_gaps,
        async_injected_candidate);
    require(async_injected.verifier_rejected &&
                async_injected.fallback_replayed,
            "async false positive did not force exact fallback");
    test_fallback_and_stale(flat, device, off);

    cudaFuncAttributes euler_attributes{};
    cuda_require(cudaFuncGetAttributes(&euler_attributes,
                                       materialize_and_euler),
                 "cudaFuncGetAttributes materialize_and_euler");
    cudaFuncAttributes cooperative_attributes{};
    cuda_require(cudaFuncGetAttributes(&cooperative_attributes,
                                       cooperative_speculative_frontier),
                 "cudaFuncGetAttributes cooperative_speculative_frontier");
    cudaFuncAttributes range_resident_attributes{};
    cuda_require(cudaFuncGetAttributes(&range_resident_attributes,
                                       range_resident_speculative_frontier),
                 "cudaFuncGetAttributes range_resident_speculative_frontier");
    cudaFuncAttributes async_controller_attributes{};
    cuda_require(cudaFuncGetAttributes(&async_controller_attributes,
                                       async_frontier_controller),
                 "cudaFuncGetAttributes async_frontier_controller");
    cudaFuncAttributes async_worker_attributes{};
    cuda_require(cudaFuncGetAttributes(&async_worker_attributes,
                                       async_cgbn_workers),
                 "cudaFuncGetAttributes async_cgbn_workers");
    const std::uint64_t gold_terminal_fnv = terminal_digest(flat, gold_states);
    const std::uint64_t off_terminal_fnv = terminal_digest(flat, off.states);
    const std::uint64_t frontier_terminal_fnv =
        terminal_digest(flat, frontier_gold.states);
    const std::uint64_t on_terminal_fnv = terminal_digest(flat, on.states);
    const std::uint64_t gold_gap_fnv = gap_digest(gold_gaps);
    const double materialization_reduction =
        1.0 - static_cast<double>(on.materialized) /
                  static_cast<double>(off.materialized);
    const double gpu_ratio = off.gpu_ms / on.gpu_ms;
    const double wall_ratio = off.wall_ms / on.wall_ms;
    const double cooperative_gpu_ratio = off.gpu_ms / cooperative.gpu_ms;
    const double cooperative_wall_ratio = off.wall_ms / cooperative.wall_ms;
    const double roundtrip_over_cooperative_gpu =
        on.gpu_ms / cooperative.gpu_ms;
    const double range_resident_gpu_ratio =
        off.gpu_ms / range_resident.gpu_ms;
    const double range_resident_wall_ratio =
        off.wall_ms / range_resident.wall_ms;
    const double roundtrip_over_range_resident_gpu =
        on.gpu_ms / range_resident.gpu_ms;
    const double async_gpu_ratio = off.gpu_ms / async_split.gpu_ms;
    const double async_wall_ratio = off.wall_ms / async_split.wall_ms;
    const double roundtrip_over_async_gpu = on.gpu_ms / async_split.gpu_ms;
    const std::uint64_t shared_h2d_bytes =
        flat.ranges.size() * sizeof(DeviceRange) +
        flat.anchors.size() * sizeof(cgbn_mem_t<kBits>) +
        flat.positions.size() * sizeof(std::uint64_t) +
        flat.candidate_ranges.size() * sizeof(std::uint32_t) +
        flat.factors.size() * sizeof(std::uint8_t) +
        flat.safe_spans.size() * sizeof(std::uint64_t);

#if 0
    for (const OpenBoundarySweepResult& sweep : open_boundary_sweep) {
      const double prp_ratio =
          sweep.physical_prp == 0u
              ? 0.0
              : static_cast<double>(sweep.exhaustive_prp) /
                    static_cast<double>(sweep.physical_prp);
      std::cout << std::fixed << std::setprecision(6)
                << "E03C3_OPEN_BOUNDARY status="
                << (sweep.compatible && sweep.exact
                        ? "EXACT_PASS" : "INCOMPATIBLE")
                << " manufactured_endpoints=0"
                << " window=" << sweep.window
                << " safe_gap=" << sweep.safe_gap
                << " stride=" << sweep.stride
                << " exhaustive_prp=" << sweep.exhaustive_prp
                << " provisional_prp=" << sweep.provisional_prp
                << " boundary_prp=" << sweep.boundary_prp
                << " fallback_replay_prp=" << sweep.fallback_replay_prp
                << " physical_prp=" << sweep.physical_prp
                << " prp_ratio_off_over_open=" << prp_ratio
                << " verified_anchors=" << sweep.verified_anchors
                << " certified_candidates=" << sweep.certified_candidates
                << " successful_spans=" << sweep.successful_spans
                << " fallback_spans=" << sweep.fallback_spans
                << " useful_gold=" << sweep.useful_gold
                << " useful_observed=" << sweep.useful_observed
                << " false_anchor_injected=1"
                << " false_anchor_whole_batch_fallback="
                << (sweep.false_anchor_fallback ? 1 : 0)
                << " false_anchor_committed_records=0"
                << " false_anchor_physical_prp="
                << sweep.false_anchor_physical_prp
                << " miner_e2e_claim=0\n";
    }
#endif

    std::cout << std::fixed << std::setprecision(6)
              << "E03C3_CGBN_FRONTIER status=EXACT_EXECUTOR_PASS"
              << " default_off=1 production_linked=0 miner_e2e_claim=0"
              << " device=" << properties.name
              << " device_uuid=" << device_uuid(properties.uuid)
              << " cc=" << properties.major << properties.minor
              << " bits=" << kBits << " tpi=" << kTpi
              << " corpus=" << (real_c4 ? "sealed_real_c4" : "synthetic")
              << " fixture_sha256="
              << (real_c4 ? kC4FixtureSha256 : "none")
              << " unique_spans=" << unique_span_count
              << " replicas=" << (real_c4 ? replicas : 1u)
              << " spans=" << spans.size()
              << " target_merit=" << target_merit
              << " query_capacity=" << query_capacity
              << " generated=" << flat.positions.size()
              << " factor_covered=" << flat.positions.size() - factor_uncovered
              << " factor_uncovered=" << factor_uncovered
              << " exact_primes=" << exact_primes
              << " gold_gaps=" << gold_gaps.size()
              << " gold_setup_wall_ms=" << gold_wall_ms
              << " shared_h2d_bytes=" << shared_h2d_bytes
              << " shared_h2d_wall_ms=" << shared_upload_wall_ms
              << " warmup_materialized=1 warmup_gpu_ms=" << warm_gpu_ms
              << " off_materialized=" << off.materialized
              << " off_euler_tests=" << off.materialized
              << " off_euler_passes=" << off.euler_passes
              << " off_gpu_ms=" << off.gpu_ms
              << " off_full_wall_ms=" << off.wall_ms
              << " on_materialized=" << on.materialized
              << " on_euler_tests=" << on.materialized
              << " on_euler_passes=" << on.euler_passes
              << " on_rounds=" << on.rounds
              << " on_gpu_ms=" << on.gpu_ms
              << " on_full_wall_ms=" << on.wall_ms
              << " on_certified_skipped=" << on.stats.certified_skipped
              << " on_oracle_primes=" << on.stats.oracle_primes
              << " on_oracle_composites=" << on.stats.oracle_composites
              << " on_completed=" << on.stats.completed
              << " cooperative_materialized=" << cooperative.materialized
              << " cooperative_euler_passes=" << cooperative.euler_passes
              << " cooperative_rounds=" << cooperative.rounds
              << " cooperative_cgbn_gmp_disagreements="
              << cooperative.cgbn_gmp_disagreements
              << " cooperative_euler_pseudoprimes="
              << cooperative.euler_pseudoprimes
              << " cooperative_blocks=" << cooperative.blocks
              << " cooperative_blocks_per_sm="
              << cooperative.blocks_per_sm
              << " cooperative_gpu_ms=" << cooperative.gpu_ms
              << " cooperative_full_wall_ms=" << cooperative.wall_ms
              << " cooperative_verifier_ms=" << cooperative.verifier_ms
              << " cooperative_gpu_ratio_off_over_on="
              << cooperative_gpu_ratio
              << " cooperative_wall_ratio_off_over_on="
              << cooperative_wall_ratio
              << " roundtrip_over_cooperative_gpu_ratio="
              << roundtrip_over_cooperative_gpu
              << " injected_false_positive_candidate=" << injected_candidate
              << " injected_verifier_rejected="
              << (injected.verifier_rejected ? 1 : 0)
              << " injected_fallback_replayed="
              << (injected.fallback_replayed ? 1 : 0)
              << " injected_fallback_gpu_ms=" << injected.fallback_gpu_ms
              << " injected_fallback_wall_ms=" << injected.fallback_wall_ms
              << " injected_cgbn_gmp_disagreements="
              << injected.cgbn_gmp_disagreements
              << " injected_euler_pseudoprimes="
              << injected.euler_pseudoprimes
              << " range_resident_materialized="
              << range_resident.materialized
              << " range_resident_euler_passes="
              << range_resident.euler_passes
              << " range_resident_total_local_rounds="
              << range_resident.total_local_rounds
              << " range_resident_maximum_local_rounds="
              << range_resident.maximum_local_rounds
              << " range_resident_cgbn_gmp_disagreements="
              << range_resident.cgbn_gmp_disagreements
              << " range_resident_euler_pseudoprimes="
              << range_resident.euler_pseudoprimes
              << " range_resident_gpu_ms=" << range_resident.gpu_ms
              << " range_resident_full_wall_ms="
              << range_resident.wall_ms
              << " range_resident_verifier_ms="
              << range_resident.verifier_ms
              << " range_resident_gpu_ratio_off_over_on="
              << range_resident_gpu_ratio
              << " range_resident_wall_ratio_off_over_on="
              << range_resident_wall_ratio
              << " roundtrip_over_range_resident_gpu_ratio="
              << roundtrip_over_range_resident_gpu
              << " range_injected_false_positive_candidate="
              << range_injected_candidate
              << " range_injected_verifier_rejected="
              << (range_injected.verifier_rejected ? 1 : 0)
              << " range_injected_fallback_replayed="
              << (range_injected.fallback_replayed ? 1 : 0)
              << " range_injected_fallback_gpu_ms="
              << range_injected.fallback_gpu_ms
              << " range_injected_fallback_wall_ms="
              << range_injected.fallback_wall_ms
              << " async_materialized=" << async_split.materialized
              << " async_logical_materialized="
              << async_split.logical_materialized
              << " async_euler_passes=" << async_split.euler_passes
              << " async_published=" << async_split.control.published
              << " async_claimed=" << async_split.control.claimed
              << " async_completed=" << async_split.control.completed
              << " async_worker_blocks=" << async_split.worker_blocks
              << " async_worker_blocks_per_sm="
              << async_split.worker_blocks_per_sm
              << " async_cgbn_gmp_disagreements="
              << async_split.cgbn_gmp_disagreements
              << " async_euler_pseudoprimes="
              << async_split.euler_pseudoprimes
              << " async_gpu_ms=" << async_split.gpu_ms
              << " async_concurrent_wall_ms="
              << async_split.async_gpu_wall_ms
              << " async_full_wall_ms=" << async_split.wall_ms
              << " async_verifier_ms=" << async_split.verifier_ms
              << " async_gpu_ratio_off_over_on=" << async_gpu_ratio
              << " async_wall_ratio_off_over_on=" << async_wall_ratio
              << " roundtrip_over_async_gpu_ratio="
              << roundtrip_over_async_gpu
              << " async_injected_false_positive_candidate="
              << async_injected_candidate
              << " async_injected_verifier_rejected="
              << (async_injected.verifier_rejected ? 1 : 0)
              << " async_injected_fallback_replayed="
              << (async_injected.fallback_replayed ? 1 : 0)
              << " async_injected_fallback_gpu_ms="
              << async_injected.fallback_gpu_ms
              << " async_injected_fallback_wall_ms="
              << async_injected.fallback_wall_ms
              << " materialization_reduction=" << materialization_reduction
              << " executor_gpu_ratio_off_over_on=" << gpu_ratio
              << " executor_wall_ratio_off_over_on=" << wall_ratio
              << " gold_terminal_fnv64=" << gold_terminal_fnv
              << " off_terminal_fnv64=" << off_terminal_fnv
              << " frontier_terminal_fnv64=" << frontier_terminal_fnv
              << " on_terminal_fnv64=" << on_terminal_fnv
              << " gold_gap_fnv64=" << gold_gap_fnv
              << " off_gap_fnv64=" << gap_digest(off.gaps)
              << " on_gap_fnv64=" << gap_digest(on.gaps)
              << " conservation=PASS fallback=PASS stale=PASS"
              << " exact_off_terminal_equal="
              << (off_terminal_fnv == gold_terminal_fnv ? 1 : 0)
              << " exact_on_frontier_terminal_equal="
              << (on_terminal_fnv == frontier_terminal_fnv ? 1 : 0)
              << " host_gmp_euler_pass_verification=PASS"
              << " cgbn_registers=" << euler_attributes.numRegs
              << " cgbn_shared_bytes=" << euler_attributes.sharedSizeBytes
              << " cgbn_local_bytes=" << euler_attributes.localSizeBytes
              << " cooperative_registers=" << cooperative_attributes.numRegs
              << " cooperative_shared_bytes="
              << cooperative_attributes.sharedSizeBytes
              << " cooperative_local_bytes="
              << cooperative_attributes.localSizeBytes
              << " cooperative_exact_output=PASS"
              << " speculative_publication_before_verify=0"
              << " false_positive_transaction_fallback=PASS"
              << " range_resident_registers="
              << range_resident_attributes.numRegs
              << " range_resident_shared_bytes="
              << range_resident_attributes.sharedSizeBytes
              << " range_resident_local_bytes="
              << range_resident_attributes.localSizeBytes
              << " range_resident_exact_output=PASS"
              << " range_resident_false_positive_fallback=PASS"
              << " async_controller_registers="
              << async_controller_attributes.numRegs
              << " async_worker_registers="
              << async_worker_attributes.numRegs
              << " async_worker_local_bytes="
              << async_worker_attributes.localSizeBytes
              << " async_exact_output=PASS"
              << " async_queue_conservation=PASS"
              << " async_false_positive_fallback=PASS"
              << " evidence_boundary=standalone_executor_falsifier\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "E03C3_CGBN_FRONTIER FAIL " << error.what() << '\n';
    return 1;
  }
}

}  // namespace

int main(int argc, char** argv) { return run_main(argc, argv); }

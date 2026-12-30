// SPDX-License-Identifier: GPL-3.0-or-later
// R-20260823-028: isolated, offline 768-bit dynamic-modulus square probe.
//
// The custom lane is an independent implementation informed by the
// subtractive-Karatsuba and truncated-product Barrett-Domb construction in
// ICICLE v1.10.1. See THIRD_PARTY_NOTICES.md. It does not enter miner runtime.

#include <cuda_runtime.h>
#include <gmp.h>
#include <cgbn/cgbn.h>

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <bcrypt.h>
#pragma comment(lib, "bcrypt.lib")

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr std::uint32_t kBits = 768u;
constexpr std::uint32_t kLimbs = 24u;
constexpr std::uint32_t kHalfLimbs = 12u;
constexpr std::uint32_t kCgbnTpi = 8u;
constexpr std::uint32_t kBlockThreads = 128u;
constexpr std::uint32_t kCasesPerModulus = 6u;
constexpr std::uint32_t kDombReductionBound = 32u;
constexpr std::size_t kTargets = 2160u;
constexpr std::size_t kTargetBytes = 96u;
constexpr std::size_t kFixtureBytes = 2355242u;
constexpr std::size_t kFixtureCommonBytes = 18122u;
constexpr std::size_t kFixtureTargetBytes = 1082u;
constexpr std::size_t kFixtureModulusOffset = 16u;
constexpr std::uint64_t kMaximumLaunchRepeats = 16384u;
constexpr char kFixtureSha256[] =
    "3ae80b3f690234f9e3bb056243a09e6cb54c2bb652f9d3cf4e535e19a8557f5c";

static_assert(kFixtureCommonBytes + kTargets * kFixtureTargetBytes ==
                  kFixtureBytes,
              "fixture layout drift");

struct U768 { std::uint32_t limb[kLimbs]; };
static_assert(sizeof(U768) == sizeof(cgbn_mem_t<kBits>),
              "CGBN memory representation drift");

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
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(where) + ": " +
                             cudaGetErrorString(status));
}

const char* argument(int argc, char** argv, const char* name) {
  for (int index = 1; index + 1 < argc; ++index)
    if (std::strcmp(argv[index], name) == 0) return argv[index + 1];
  return nullptr;
}

std::uint64_t parse_u64(const char* text, const char* name,
                        std::uint64_t minimum, std::uint64_t maximum) {
  require(text != nullptr && *text != '\0', std::string("missing ") + name);
  char* end = nullptr;
  errno = 0;
  const unsigned long long value = std::strtoull(text, &end, 10);
  require(errno == 0 && end != text && *end == '\0' && value >= minimum &&
              value <= maximum,
          std::string("invalid ") + name);
  return static_cast<std::uint64_t>(value);
}

std::string lower_hex(std::string value) {
  std::transform(value.begin(), value.end(), value.begin(),
                 [](unsigned char c) {
                   return static_cast<char>(std::tolower(c));
                 });
  return value;
}

std::string normalize_uuid(std::string value) {
  std::transform(value.begin(), value.end(), value.begin(),
                 [](unsigned char c) {
                   return static_cast<char>(std::tolower(c));
                 });
  value.erase(std::remove(value.begin(), value.end(), '-'), value.end());
  if (value.rfind("gpu", 0u) == 0u) value.erase(0u, 3u);
  require(value.size() == 32u &&
              std::all_of(value.begin(), value.end(), [](unsigned char c) {
                return std::isxdigit(c) != 0;
              }),
          "invalid CUDA UUID");
  return value;
}

std::string device_uuid_hex(const cudaUUID_t& uuid) {
  std::ostringstream out;
  out << std::hex << std::setfill('0');
  for (unsigned index = 0u; index < 16u; ++index)
    out << std::setw(2) << static_cast<unsigned>(
        static_cast<unsigned char>(uuid.bytes[index]));
  return out.str();
}

std::string canonical_uuid(const std::string& hex) {
  require(hex.size() == 32u, "canonical UUID width");
  return "GPU-" + hex.substr(0, 8) + "-" + hex.substr(8, 4) + "-" +
      hex.substr(12, 4) + "-" + hex.substr(16, 4) + "-" + hex.substr(20);
}

std::uint32_t read_u32(const unsigned char* bytes) {
  return static_cast<std::uint32_t>(bytes[0]) |
      static_cast<std::uint32_t>(bytes[1]) << 8u |
      static_cast<std::uint32_t>(bytes[2]) << 16u |
      static_cast<std::uint32_t>(bytes[3]) << 24u;
}

std::vector<unsigned char> read_fixture(const char* path) {
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  require(stream.good(), "fixture open failed");
  const std::streamoff length = stream.tellg();
  require(length == static_cast<std::streamoff>(kFixtureBytes),
          "fixture length mismatch");
  stream.seekg(0);
  std::vector<unsigned char> bytes(kFixtureBytes);
  stream.read(reinterpret_cast<char*>(bytes.data()), length);
  require(stream.good(), "fixture read failed");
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

__device__ __forceinline__ void add_word_25(
    std::uint32_t* value, std::uint32_t addend, std::uint32_t position) {
  std::uint64_t sum = static_cast<std::uint64_t>(value[position]) + addend;
  value[position] = static_cast<std::uint32_t>(sum);
  std::uint32_t carry = static_cast<std::uint32_t>(sum >> 32u);
#pragma unroll
  for (std::uint32_t index = position + 1u; index < 25u; ++index) {
    if (carry == 0u) break;
    sum = static_cast<std::uint64_t>(value[index]) + carry;
    value[index] = static_cast<std::uint32_t>(sum);
    carry = static_cast<std::uint32_t>(sum >> 32u);
  }
}

__device__ __forceinline__ int compare_12(
    const std::uint32_t* a, const std::uint32_t* b) {
#pragma unroll
  for (int index = 11; index >= 0; --index) {
    if (a[index] != b[index]) return a[index] > b[index] ? 1 : -1;
  }
  return 0;
}

__device__ __forceinline__ void subtract_12(
    const std::uint32_t* a, const std::uint32_t* b, std::uint32_t* out) {
  std::uint64_t borrow = 0u;
#pragma unroll
  for (std::uint32_t index = 0u; index < 12u; ++index) {
    const std::uint64_t sub = static_cast<std::uint64_t>(b[index]) + borrow;
    out[index] = static_cast<std::uint32_t>(
        static_cast<std::uint64_t>(a[index]) - sub);
    borrow = static_cast<std::uint64_t>(a[index]) < sub;
  }
}

__device__ __forceinline__ void multiply_12x12(
    const std::uint32_t* a, const std::uint32_t* b, std::uint32_t* out) {
#pragma unroll
  for (std::uint32_t index = 0u; index < 24u; ++index) out[index] = 0u;
#pragma unroll
  for (std::uint32_t i = 0u; i < 12u; ++i) {
    std::uint64_t carry = 0u;
#pragma unroll
    for (std::uint32_t j = 0u; j < 12u; ++j) {
      const std::uint64_t sum = static_cast<std::uint64_t>(a[i]) * b[j] +
          out[i + j] + carry;
      out[i + j] = static_cast<std::uint32_t>(sum);
      carry = sum >> 32u;
    }
    out[i + 12u] = static_cast<std::uint32_t>(carry);
  }
}

// Full-width-safe square. Unlike ICICLE v1.10.1 Field::multiply_raw_device,
// this square does not rely on an unset top input bit: for a square, the
// subtractive middle is always lo^2 + hi^2 - (hi-lo)^2 = 2*lo*hi.
__device__ __forceinline__ void karatsuba_square_768(
    const std::uint32_t* a, std::uint32_t* wide) {
  multiply_12x12(a, a, wide);
  multiply_12x12(a + 12u, a + 12u, wide + 24u);

  std::uint32_t difference[12];
  if (compare_12(a + 12u, a) >= 0)
    subtract_12(a + 12u, a, difference);
  else
    subtract_12(a, a + 12u, difference);

  std::uint32_t middle[25];
  multiply_12x12(difference, difference, middle);
  middle[24] = 0u;

  std::uint32_t sum[25];
  std::uint64_t carry = 0u;
#pragma unroll
  for (std::uint32_t index = 0u; index < 24u; ++index) {
    const std::uint64_t value = static_cast<std::uint64_t>(wide[index]) +
        wide[24u + index] + carry;
    sum[index] = static_cast<std::uint32_t>(value);
    carry = value >> 32u;
  }
  sum[24] = static_cast<std::uint32_t>(carry);

  std::uint64_t borrow = 0u;
#pragma unroll
  for (std::uint32_t index = 0u; index < 25u; ++index) {
    const std::uint64_t sub = static_cast<std::uint64_t>(middle[index]) +
        borrow;
    middle[index] = static_cast<std::uint32_t>(
        static_cast<std::uint64_t>(sum[index]) - sub);
    borrow = static_cast<std::uint64_t>(sum[index]) < sub;
  }

  carry = 0u;
#pragma unroll
  for (std::uint32_t index = 0u; index < 25u; ++index) {
    const std::uint32_t position = index + 12u;
    const std::uint64_t value = static_cast<std::uint64_t>(wide[position]) +
        middle[index] + carry;
    wide[position] = static_cast<std::uint32_t>(value);
    carry = value >> 32u;
  }
#pragma unroll
  for (std::uint32_t position = 37u; position < 48u; ++position) {
    const std::uint64_t value = static_cast<std::uint64_t>(wide[position]) +
        carry;
    wide[position] = static_cast<std::uint32_t>(value);
    carry = value >> 32u;
  }
}

// ICICLE/Domb-style MSB multiplication: terms below diagonal k-2 are
// deliberately omitted, and only the high half is retained on diagonal k-2.
// The estimate is therefore never above the true high product. Exactness is
// restored by bounded final modulus subtraction.
__device__ __forceinline__ void domb_multiply_msb_approx_24(
    const std::uint32_t* a, const std::uint32_t* b,
    std::uint32_t* high) {
  std::uint32_t accumulator[25];
#pragma unroll
  for (std::uint32_t index = 0u; index < 25u; ++index)
    accumulator[index] = 0u;

#pragma unroll
  for (std::uint32_t i = 0u; i < 24u; ++i) {
    if (i <= 22u) {
      const std::uint32_t j = 22u - i;
      const std::uint64_t product =
          static_cast<std::uint64_t>(a[i]) * b[j];
      add_word_25(accumulator, static_cast<std::uint32_t>(product >> 32u), 0u);
    }
    const std::uint32_t first_j = i < 23u ? 23u - i : 0u;
    std::uint64_t carry = 0u;
#pragma unroll
    for (std::uint32_t j = first_j; j < 24u; ++j) {
      const std::uint32_t position = i + j - 23u;
      const std::uint64_t value = static_cast<std::uint64_t>(a[i]) * b[j] +
          accumulator[position] + carry;
      accumulator[position] = static_cast<std::uint32_t>(value);
      carry = value >> 32u;
    }
    std::uint32_t position = i + 1u;
#pragma unroll
    for (; position < 25u; ++position) {
      if (carry == 0u) break;
      const std::uint64_t value = accumulator[position] + carry;
      accumulator[position] = static_cast<std::uint32_t>(value);
      carry = value >> 32u;
    }
  }
#pragma unroll
  for (std::uint32_t index = 0u; index < 24u; ++index)
    high[index] = accumulator[index + 1u];
}

__device__ __forceinline__ void multiply_lsb_24x24_to_25(
    const std::uint32_t* a, const std::uint32_t* b,
    std::uint32_t* out) {
#pragma unroll
  for (std::uint32_t index = 0u; index < 25u; ++index) out[index] = 0u;
#pragma unroll
  for (std::uint32_t i = 0u; i < 24u; ++i) {
    const std::uint32_t count = (25u - i) < 24u ? (25u - i) : 24u;
    std::uint64_t carry = 0u;
#pragma unroll
    for (std::uint32_t j = 0u; j < count; ++j) {
      const std::uint64_t value = static_cast<std::uint64_t>(a[i]) * b[j] +
          out[i + j] + carry;
      out[i + j] = static_cast<std::uint32_t>(value);
      carry = value >> 32u;
    }
    std::uint32_t position = i + count;
#pragma unroll
    for (; position < 25u; ++position) {
      if (carry == 0u) break;
      const std::uint64_t value = out[position] + carry;
      out[position] = static_cast<std::uint32_t>(value);
      carry = value >> 32u;
    }
  }
}

__device__ __forceinline__ bool at_least_modulus(
    const std::uint32_t* value, const std::uint32_t* modulus) {
  if (value[24] != 0u) return true;
#pragma unroll
  for (int index = 23; index >= 0; --index) {
    if (value[index] != modulus[index])
      return value[index] > modulus[index];
  }
  return true;
}

__device__ __forceinline__ void subtract_modulus(
    std::uint32_t* value, const std::uint32_t* modulus) {
  std::uint64_t borrow = 0u;
#pragma unroll
  for (std::uint32_t index = 0u; index < 24u; ++index) {
    const std::uint64_t sub = static_cast<std::uint64_t>(modulus[index]) +
        borrow;
    const std::uint32_t before = value[index];
    value[index] = static_cast<std::uint32_t>(
        static_cast<std::uint64_t>(before) - sub);
    borrow = static_cast<std::uint64_t>(before) < sub;
  }
  value[24] = static_cast<std::uint32_t>(
      static_cast<std::uint64_t>(value[24]) - borrow);
}

__device__ __forceinline__ std::uint32_t domb_square_reduce_768(
    std::uint32_t* value, const std::uint32_t* modulus,
    const std::uint32_t* reciprocal_low, std::uint32_t* error) {
  std::uint32_t wide[48];
  karatsuba_square_768(value, wide);

  std::uint32_t quotient[24];
  domb_multiply_msb_approx_24(wide + 24u, reciprocal_low, quotient);
  std::uint64_t carry = 0u;
#pragma unroll
  for (std::uint32_t index = 0u; index < 24u; ++index) {
    const std::uint64_t sum = static_cast<std::uint64_t>(quotient[index]) +
        wide[24u + index] + carry;
    quotient[index] = static_cast<std::uint32_t>(sum);
    carry = sum >> 32u;
  }
  if (carry != 0u) atomicOr(error, 1u);

  std::uint32_t quotient_modulus[25];
  multiply_lsb_24x24_to_25(quotient, modulus, quotient_modulus);

  std::uint32_t residue[25];
  std::uint64_t borrow = 0u;
#pragma unroll
  for (std::uint32_t index = 0u; index < 25u; ++index) {
    const std::uint64_t sub =
        static_cast<std::uint64_t>(quotient_modulus[index]) + borrow;
    const std::uint32_t source = wide[index];
    residue[index] = static_cast<std::uint32_t>(
        static_cast<std::uint64_t>(source) - sub);
    borrow = static_cast<std::uint64_t>(source) < sub;
  }

  std::uint32_t reductions = 0u;
#pragma unroll 1
  for (; reductions < kDombReductionBound; ++reductions) {
    if (!at_least_modulus(residue, modulus)) break;
    subtract_modulus(residue, modulus);
  }
  if (at_least_modulus(residue, modulus)) atomicOr(error, 2u);
#pragma unroll
  for (std::uint32_t index = 0u; index < 24u; ++index)
    value[index] = residue[index];
  return reductions;
}

__global__ void barrett_domb_square_kernel(
    const U768* inputs, const U768* moduli, const U768* reciprocals,
    U768* outputs, unsigned char* reduction_counts, std::uint32_t count,
    std::uint32_t rounds, std::uint32_t* error) {
  const std::uint32_t instance = blockIdx.x * blockDim.x + threadIdx.x;
  if (instance >= count) return;
  U768 value = inputs[instance];
  std::uint32_t maximum_reductions = 0u;
#pragma unroll 1
  for (std::uint32_t round = 0u; round < rounds; ++round) {
    const std::uint32_t reductions = domb_square_reduce_768(
        value.limb, moduli[instance].limb, reciprocals[instance].limb, error);
    maximum_reductions =
        maximum_reductions > reductions ? maximum_reductions : reductions;
  }
  outputs[instance] = value;
  reduction_counts[instance] = static_cast<unsigned char>(maximum_reductions);
}

__global__ void cgbn_tpi8_square_kernel(
    cgbn_mem_t<kBits>* inputs, cgbn_mem_t<kBits>* moduli,
    const std::uint32_t* inverses, cgbn_mem_t<kBits>* outputs,
    std::uint32_t count, std::uint32_t rounds) {
  using context = cgbn_context_t<kCgbnTpi, CgbnParameters>;
  using env_type = cgbn_env_t<context, kBits>;
  using bn = typename env_type::cgbn_t;
  const std::uint32_t global_thread =
      blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t instance = global_thread / kCgbnTpi;
  if (instance >= count) return;
  context cgbn_context(cgbn_no_checks, nullptr, instance);
  env_type env(cgbn_context);
  bn value;
  bn modulus;
  cgbn_load(env, value, inputs + instance);
  cgbn_load(env, modulus, moduli + instance);
#pragma unroll 1
  for (std::uint32_t round = 0u; round < rounds; ++round)
    cgbn_mont_sqr(env, value, value, modulus, inverses[instance]);
  cgbn_store(env, outputs + instance, value);
}

struct MpzValue {
  mpz_t value;
  MpzValue() { mpz_init(value); }
  ~MpzValue() { mpz_clear(value); }
  MpzValue(const MpzValue&) = delete;
  MpzValue& operator=(const MpzValue&) = delete;
};

void import_u768(mpz_t out, const U768& input) {
  mpz_import(out, kLimbs, -1, sizeof(std::uint32_t), 0, 0, input.limb);
}

U768 export_u768(const mpz_t input) {
  U768 out{};
  std::size_t written = 0u;
  mpz_export(out.limb, &written, -1, sizeof(std::uint32_t), 0, 0, input);
  require(written <= kLimbs, "GMP export exceeds 768 bits");
  return out;
}

std::uint32_t montgomery_inverse(std::uint32_t odd) {
  std::uint32_t inverse = odd;
  for (unsigned iteration = 0u; iteration < 5u; ++iteration)
    inverse *= 2u - odd * inverse;
  return 0u - inverse;
}

std::uint64_t splitmix64(std::uint64_t& state) {
  state += UINT64_C(0x9e3779b97f4a7c15);
  std::uint64_t value = state;
  value = (value ^ (value >> 30u)) * UINT64_C(0xbf58476d1ce4e5b9);
  value = (value ^ (value >> 27u)) * UINT64_C(0x94d049bb133111eb);
  return value ^ (value >> 31u);
}

struct Corpus {
  std::vector<U768> inputs;
  std::vector<U768> moduli;
  std::vector<U768> reciprocals;
  std::vector<U768> expected;
  std::vector<U768> montgomery_inputs;
  std::vector<U768> montgomery_inverses;
  std::vector<std::uint32_t> inverse_words;
};

Corpus parse_corpus(const std::vector<unsigned char>& bytes,
                    std::uint32_t rounds) {
  require(std::memcmp(bytes.data(), "E03DRNC4", 8u) == 0,
          "fixture magic mismatch");
  require(read_u32(bytes.data() + 8u) == 1u &&
              read_u32(bytes.data() + 16u) == kTargets,
          "fixture header mismatch");
  Corpus corpus{};
  const std::size_t cases = kTargets * kCasesPerModulus;
  corpus.inputs.reserve(cases);
  corpus.moduli.reserve(cases);
  corpus.reciprocals.reserve(cases);
  corpus.expected.reserve(cases);
  corpus.montgomery_inputs.reserve(cases);
  corpus.montgomery_inverses.reserve(cases);
  corpus.inverse_words.reserve(cases);

  MpzValue modulus;
  MpzValue input;
  MpzValue reciprocal;
  MpzValue radix;
  MpzValue radix_inverse;
  MpzValue temporary;
  MpzValue expected;
  mpz_set_ui(radix.value, 1u);
  mpz_mul_2exp(radix.value, radix.value, kBits);

  std::vector<U768> unique;
  unique.reserve(kTargets);
  for (std::size_t target = 0u; target < kTargets; ++target) {
    const std::size_t base = kFixtureCommonBytes + target * kFixtureTargetBytes;
    const unsigned char* encoded = bytes.data() + base + kFixtureModulusOffset;
    require((encoded[0] & 1u) != 0u && (encoded[95] & 0x80u) != 0u,
            "modulus is not odd full-width 768-bit");
    U768 modulus_words{};
    for (std::uint32_t word = 0u; word < kLimbs; ++word)
      modulus_words.limb[word] = read_u32(encoded + word * 4u);
    unique.push_back(modulus_words);
    import_u768(modulus.value, modulus_words);
    require(mpz_sizeinbase(modulus.value, 2u) == kBits,
            "GMP modulus width mismatch");

    mpz_set_ui(reciprocal.value, 1u);
    mpz_mul_2exp(reciprocal.value, reciprocal.value, 2u * kBits);
    mpz_fdiv_q(reciprocal.value, reciprocal.value, modulus.value);
    require(mpz_tstbit(reciprocal.value, kBits) != 0 &&
                mpz_sizeinbase(reciprocal.value, 2u) == kBits + 1u,
            "Domb reciprocal leading bit mismatch");
    mpz_clrbit(reciprocal.value, kBits);
    const U768 reciprocal_words = export_u768(reciprocal.value);

    mpz_mod(temporary.value, radix.value, modulus.value);
    require(mpz_invert(radix_inverse.value, temporary.value, modulus.value) != 0,
            "Montgomery radix inverse failed");
    const U768 radix_inverse_words = export_u768(radix_inverse.value);
    const std::uint32_t inverse_word =
        montgomery_inverse(modulus_words.limb[0]);

    std::uint64_t random_state =
        UINT64_C(0xd0b2026082400000) ^ static_cast<std::uint64_t>(target);
    for (std::uint32_t which = 0u; which < kCasesPerModulus; ++which) {
      if (which == 0u) {
        mpz_set_ui(input.value, 0u);
      } else if (which == 1u) {
        mpz_set_ui(input.value, 1u);
      } else if (which == 2u) {
        mpz_sub_ui(input.value, modulus.value, 1u);
      } else if (which == 3u) {
        mpz_fdiv_q_2exp(input.value, modulus.value, 1u);
      } else {
        U768 random_words{};
        for (std::uint32_t pair = 0u; pair < kLimbs / 2u; ++pair) {
          const std::uint64_t word = splitmix64(random_state);
          random_words.limb[2u * pair] = static_cast<std::uint32_t>(word);
          random_words.limb[2u * pair + 1u] =
              static_cast<std::uint32_t>(word >> 32u);
        }
        import_u768(input.value, random_words);
        mpz_mod(input.value, input.value, modulus.value);
      }
      const U768 input_words = export_u768(input.value);
      mpz_set(expected.value, input.value);
      for (std::uint32_t round = 0u; round < rounds; ++round) {
        mpz_mul(expected.value, expected.value, expected.value);
        mpz_mod(expected.value, expected.value, modulus.value);
      }
      mpz_mul(temporary.value, input.value, radix.value);
      mpz_mod(temporary.value, temporary.value, modulus.value);
      corpus.inputs.push_back(input_words);
      corpus.moduli.push_back(modulus_words);
      corpus.reciprocals.push_back(reciprocal_words);
      corpus.expected.push_back(export_u768(expected.value));
      corpus.montgomery_inputs.push_back(export_u768(temporary.value));
      corpus.montgomery_inverses.push_back(radix_inverse_words);
      corpus.inverse_words.push_back(inverse_word);
    }
  }
  std::sort(unique.begin(), unique.end(), [](const U768& a, const U768& b) {
    return std::memcmp(&a, &b, sizeof(U768)) < 0;
  });
  require(std::adjacent_find(unique.begin(), unique.end(),
      [](const U768& a, const U768& b) {
        return std::memcmp(&a, &b, sizeof(U768)) == 0;
      }) == unique.end(), "duplicate dynamic modulus");
  require(corpus.inputs.size() == cases, "corpus case count mismatch");
  return corpus;
}

template <typename T>
struct DeviceAllocation {
  T* pointer = nullptr;
  std::size_t count = 0u;
  explicit DeviceAllocation(std::size_t elements) : count(elements) {
    cuda_require(cudaMalloc(reinterpret_cast<void**>(&pointer),
                            count * sizeof(T)), "cudaMalloc");
  }
  ~DeviceAllocation() { if (pointer != nullptr) cudaFree(pointer); }
  DeviceAllocation(const DeviceAllocation&) = delete;
  DeviceAllocation& operator=(const DeviceAllocation&) = delete;
};

struct CudaEvent {
  cudaEvent_t value{};
  CudaEvent() { cuda_require(cudaEventCreate(&value), "cudaEventCreate"); }
  ~CudaEvent() { if (value != nullptr) cudaEventDestroy(value); }
  CudaEvent(const CudaEvent&) = delete;
  CudaEvent& operator=(const CudaEvent&) = delete;
};

struct DeviceCorpus {
  DeviceAllocation<U768> inputs;
  DeviceAllocation<U768> moduli;
  DeviceAllocation<U768> reciprocals;
  DeviceAllocation<U768> custom_outputs;
  DeviceAllocation<unsigned char> reductions;
  DeviceAllocation<std::uint32_t> error;
  DeviceAllocation<cgbn_mem_t<kBits>> cgbn_inputs;
  DeviceAllocation<cgbn_mem_t<kBits>> cgbn_moduli;
  DeviceAllocation<cgbn_mem_t<kBits>> cgbn_outputs;
  DeviceAllocation<std::uint32_t> inverses;

  explicit DeviceCorpus(const Corpus& corpus)
      : inputs(corpus.inputs.size()), moduli(corpus.moduli.size()),
        reciprocals(corpus.reciprocals.size()),
        custom_outputs(corpus.inputs.size()), reductions(corpus.inputs.size()),
        error(1u), cgbn_inputs(corpus.inputs.size()),
        cgbn_moduli(corpus.moduli.size()), cgbn_outputs(corpus.inputs.size()),
        inverses(corpus.inverse_words.size()) {
    const std::size_t words_bytes = corpus.inputs.size() * sizeof(U768);
    cuda_require(cudaMemcpy(inputs.pointer, corpus.inputs.data(), words_bytes,
                            cudaMemcpyHostToDevice), "copy custom inputs");
    cuda_require(cudaMemcpy(moduli.pointer, corpus.moduli.data(), words_bytes,
                            cudaMemcpyHostToDevice), "copy custom moduli");
    cuda_require(cudaMemcpy(reciprocals.pointer, corpus.reciprocals.data(),
                            words_bytes, cudaMemcpyHostToDevice),
                 "copy reciprocals");
    cuda_require(cudaMemcpy(cgbn_inputs.pointer,
                            corpus.montgomery_inputs.data(), words_bytes,
                            cudaMemcpyHostToDevice), "copy CGBN inputs");
    cuda_require(cudaMemcpy(cgbn_moduli.pointer, corpus.moduli.data(),
                            words_bytes, cudaMemcpyHostToDevice),
                 "copy CGBN moduli");
    cuda_require(cudaMemcpy(inverses.pointer, corpus.inverse_words.data(),
                            corpus.inverse_words.size() * sizeof(std::uint32_t),
                            cudaMemcpyHostToDevice), "copy CGBN inverses");
  }
};

struct TimedRun { double gpu_ms = 0.0; double wall_ms = 0.0; };

TimedRun run_custom(std::uint64_t launches, std::uint32_t rounds,
                    std::uint32_t count, DeviceCorpus& device) {
  cuda_require(cudaMemset(device.error.pointer, 0, sizeof(std::uint32_t)),
               "clear custom error");
  CudaEvent start;
  CudaEvent stop;
  constexpr std::uint32_t instances_per_block = kBlockThreads;
  const std::uint32_t blocks =
      (count + instances_per_block - 1u) / instances_per_block;
  const auto wall_begin = std::chrono::steady_clock::now();
  cuda_require(cudaEventRecord(start.value), "record custom start");
  for (std::uint64_t launch = 0u; launch < launches; ++launch)
    barrett_domb_square_kernel<<<blocks, kBlockThreads>>>(
        device.inputs.pointer, device.moduli.pointer,
        device.reciprocals.pointer, device.custom_outputs.pointer,
        device.reductions.pointer, count, rounds, device.error.pointer);
  cuda_require(cudaGetLastError(), "launch custom kernel");
  cuda_require(cudaEventRecord(stop.value), "record custom stop");
  cuda_require(cudaEventSynchronize(stop.value), "sync custom stop");
  const auto wall_end = std::chrono::steady_clock::now();
  float elapsed = 0.0f;
  cuda_require(cudaEventElapsedTime(&elapsed, start.value, stop.value),
               "elapsed custom");
  return {elapsed, std::chrono::duration<double, std::milli>(
      wall_end - wall_begin).count()};
}

TimedRun run_cgbn(std::uint64_t launches, std::uint32_t rounds,
                  std::uint32_t count, DeviceCorpus& device) {
  CudaEvent start;
  CudaEvent stop;
  constexpr std::uint32_t instances_per_block = kBlockThreads / kCgbnTpi;
  const std::uint32_t blocks =
      (count + instances_per_block - 1u) / instances_per_block;
  const auto wall_begin = std::chrono::steady_clock::now();
  cuda_require(cudaEventRecord(start.value), "record CGBN start");
  for (std::uint64_t launch = 0u; launch < launches; ++launch)
    cgbn_tpi8_square_kernel<<<blocks, kBlockThreads>>>(
        device.cgbn_inputs.pointer, device.cgbn_moduli.pointer,
        device.inverses.pointer, device.cgbn_outputs.pointer, count, rounds);
  cuda_require(cudaGetLastError(), "launch CGBN kernel");
  cuda_require(cudaEventRecord(stop.value), "record CGBN stop");
  cuda_require(cudaEventSynchronize(stop.value), "sync CGBN stop");
  const auto wall_end = std::chrono::steady_clock::now();
  float elapsed = 0.0f;
  cuda_require(cudaEventElapsedTime(&elapsed, start.value, stop.value),
               "elapsed CGBN");
  return {elapsed, std::chrono::duration<double, std::milli>(
      wall_end - wall_begin).count()};
}

std::uint64_t fnv64(const std::vector<U768>& values) {
  std::uint64_t digest = UINT64_C(1469598103934665603);
  for (const U768& value : values) {
    const auto* bytes = reinterpret_cast<const unsigned char*>(&value);
    for (std::size_t index = 0u; index < sizeof(U768); ++index) {
      digest ^= bytes[index];
      digest *= UINT64_C(1099511628211);
    }
  }
  return digest;
}

struct Validation {
  std::uint64_t custom_digest = 0u;
  std::uint64_t cgbn_digest = 0u;
  std::uint32_t maximum_reductions = 0u;
};

Validation validate_outputs(const Corpus& corpus, DeviceCorpus& device) {
  const std::size_t count = corpus.inputs.size();
  std::vector<U768> custom(count);
  std::vector<U768> cgbn_montgomery(count);
  std::vector<U768> cgbn_canonical(count);
  std::vector<unsigned char> reductions(count);
  std::uint32_t device_error = 0u;
  const std::size_t bytes = count * sizeof(U768);
  cuda_require(cudaMemcpy(custom.data(), device.custom_outputs.pointer, bytes,
                          cudaMemcpyDeviceToHost), "copy custom outputs");
  cuda_require(cudaMemcpy(cgbn_montgomery.data(), device.cgbn_outputs.pointer,
                          bytes, cudaMemcpyDeviceToHost), "copy CGBN outputs");
  cuda_require(cudaMemcpy(reductions.data(), device.reductions.pointer,
                          reductions.size(), cudaMemcpyDeviceToHost),
               "copy reduction counts");
  cuda_require(cudaMemcpy(&device_error, device.error.pointer,
                          sizeof(device_error), cudaMemcpyDeviceToHost),
               "copy custom error");
  require(device_error == 0u, "custom arithmetic bound/carry failure");

  MpzValue montgomery;
  MpzValue inverse;
  MpzValue modulus;
  MpzValue canonical;
  for (std::size_t index = 0u; index < count; ++index) {
    require(std::memcmp(&custom[index], &corpus.expected[index],
                        sizeof(U768)) == 0,
            "custom/GMP mismatch at case " + std::to_string(index));
    import_u768(montgomery.value, cgbn_montgomery[index]);
    import_u768(inverse.value, corpus.montgomery_inverses[index]);
    import_u768(modulus.value, corpus.moduli[index]);
    mpz_mul(canonical.value, montgomery.value, inverse.value);
    mpz_mod(canonical.value, canonical.value, modulus.value);
    cgbn_canonical[index] = export_u768(canonical.value);
    require(std::memcmp(&cgbn_canonical[index], &corpus.expected[index],
                        sizeof(U768)) == 0,
            "CGBN/GMP mismatch at case " + std::to_string(index));
  }
  Validation result{};
  result.custom_digest = fnv64(custom);
  result.cgbn_digest = fnv64(cgbn_canonical);
  result.maximum_reductions = *std::max_element(
      reductions.begin(), reductions.end());
  require(result.custom_digest == result.cgbn_digest,
          "custom/CGBN digest mismatch");
  return result;
}

double median(std::vector<double> values) {
  require(!values.empty(), "empty median");
  std::sort(values.begin(), values.end());
  const std::size_t middle = values.size() / 2u;
  return values.size() % 2u != 0u ? values[middle]
      : 0.5 * (values[middle - 1u] + values[middle]);
}

std::uint64_t calibrated_launches(double target_ms, double calibration_ms) {
  require(calibration_ms > 0.0 && calibration_ms < 10000.0,
          "invalid calibration duration");
  const double estimate = std::floor(target_ms / calibration_ms);
  return std::max<std::uint64_t>(1u, std::min<std::uint64_t>(
      kMaximumLaunchRepeats, static_cast<std::uint64_t>(estimate)));
}

int run_main(int argc, char** argv) {
  const char* fixture_path = argument(argc, argv, "--fixture");
  const char* expected_fixture = argument(
      argc, argv, "--expected-fixture-sha256");
  const char* expected_uuid_arg = argument(argc, argv, "--expected-uuid");
  const char* target_ms_arg = argument(argc, argv, "--target-ms");
  const char* rounds_arg = argument(argc, argv, "--rounds");
  if (argc != 11 || fixture_path == nullptr || expected_fixture == nullptr ||
      expected_uuid_arg == nullptr || target_ms_arg == nullptr ||
      rounds_arg == nullptr) {
    std::cerr << "usage: barrett_domb_768_square_bench --fixture FILE "
                 "--expected-fixture-sha256 HEX --expected-uuid GPU-UUID "
                 "--target-ms 500..5000 --rounds 1..32\n";
    return 2;
  }
  try {
    require(lower_hex(expected_fixture) == kFixtureSha256,
            "caller fixture SHA differs from compiled authority");
    const std::uint32_t target_ms = static_cast<std::uint32_t>(parse_u64(
        target_ms_arg, "--target-ms", 500u, 5000u));
    const std::uint32_t rounds = static_cast<std::uint32_t>(parse_u64(
        rounds_arg, "--rounds", 1u, 32u));
    const auto setup_begin = std::chrono::steady_clock::now();
    const std::vector<unsigned char> fixture = read_fixture(fixture_path);
    require(sha256_hex(fixture) == kFixtureSha256,
            "fixture SHA mismatch");
    const Corpus corpus = parse_corpus(fixture, rounds);
    const std::uint32_t count = static_cast<std::uint32_t>(corpus.inputs.size());

    int device_count = 0;
    cuda_require(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
    require(device_count == 1,
            "probe requires exactly one visible CUDA device");
    cudaDeviceProp properties{};
    cuda_require(cudaGetDeviceProperties(&properties, 0),
                 "cudaGetDeviceProperties");
    require(properties.major == 8 && properties.minor == 6,
            "probe binary is restricted to sm_86");
    const std::string expected_uuid = normalize_uuid(expected_uuid_arg);
    const std::string observed_uuid = device_uuid_hex(properties.uuid);
    require(observed_uuid == expected_uuid, "CUDA UUID mismatch");

    DeviceCorpus device(corpus);
    const auto setup_end = std::chrono::steady_clock::now();
    const double setup_wall_ms = std::chrono::duration<double, std::milli>(
        setup_end - setup_begin).count();

    run_custom(1u, rounds, count, device);
    run_cgbn(1u, rounds, count, device);
    const Validation warm_validation = validate_outputs(corpus, device);
    const TimedRun custom_calibration = run_custom(1u, rounds, count, device);
    const TimedRun cgbn_calibration = run_cgbn(1u, rounds, count, device);
    const std::uint64_t custom_launches = calibrated_launches(
        target_ms, custom_calibration.gpu_ms);
    const std::uint64_t cgbn_launches = calibrated_launches(
        target_ms, cgbn_calibration.gpu_ms);

    std::vector<double> custom_rates;
    std::vector<double> cgbn_rates;
    double custom_wall_ms = 0.0;
    double cgbn_wall_ms = 0.0;
    for (unsigned pair = 0u; pair < 2u; ++pair) {
      const TimedRun custom_a = run_custom(
          custom_launches, rounds, count, device);
      const TimedRun cgbn_a = run_cgbn(
          cgbn_launches, rounds, count, device);
      const TimedRun cgbn_b = run_cgbn(
          cgbn_launches, rounds, count, device);
      const TimedRun custom_b = run_custom(
          custom_launches, rounds, count, device);
      custom_rates.push_back(
          static_cast<double>(count) * rounds * custom_launches * 1000.0 /
          custom_a.gpu_ms);
      custom_rates.push_back(
          static_cast<double>(count) * rounds * custom_launches * 1000.0 /
          custom_b.gpu_ms);
      cgbn_rates.push_back(
          static_cast<double>(count) * rounds * cgbn_launches * 1000.0 /
          cgbn_a.gpu_ms);
      cgbn_rates.push_back(
          static_cast<double>(count) * rounds * cgbn_launches * 1000.0 /
          cgbn_b.gpu_ms);
      custom_wall_ms += custom_a.wall_ms + custom_b.wall_ms;
      cgbn_wall_ms += cgbn_a.wall_ms + cgbn_b.wall_ms;
    }
    const Validation measured_validation = validate_outputs(corpus, device);
    require(measured_validation.custom_digest == warm_validation.custom_digest &&
                measured_validation.cgbn_digest == warm_validation.cgbn_digest,
            "measured output digest drift");

    cudaFuncAttributes custom_attributes{};
    cudaFuncAttributes cgbn_attributes{};
    cuda_require(cudaFuncGetAttributes(
        &custom_attributes, barrett_domb_square_kernel),
        "custom cudaFuncGetAttributes");
    cuda_require(cudaFuncGetAttributes(
        &cgbn_attributes, cgbn_tpi8_square_kernel),
        "CGBN cudaFuncGetAttributes");
    const double custom_rate = median(custom_rates);
    const double cgbn_rate = median(cgbn_rates);
    const double speedup = custom_rate / cgbn_rate;
    const bool accepted = speedup >= 1.2;

    std::cout << std::fixed << std::setprecision(6)
              << "BARRETT_DOMB_768_SQUARE status="
              << (accepted ? "EXACT_PASS_PERF_ACCEPT" :
                             "EXACT_PASS_PERF_REJECT")
              << " request_id=R-20260823-028"
              << " device_uuid=" << canonical_uuid(observed_uuid)
              << " cc=" << properties.major << properties.minor
              << " fixture_sha256=" << kFixtureSha256
              << " icicle_tag=v1.10.1"
              << " icicle_commit=a1dc0539ce25e4e361464a7dfeaf18255393a5c5"
              << " dynamic_unique_moduli=" << kTargets
              << " true_768_moduli=" << kTargets
              << " cases_per_modulus=" << kCasesPerModulus
              << " exhaustive_cases=" << count
              << " rounds=" << rounds
              << " logical_squares_per_sample_custom="
              << static_cast<std::uint64_t>(count) * rounds * custom_launches
              << " logical_squares_per_sample_cgbn="
              << static_cast<std::uint64_t>(count) * rounds * cgbn_launches
              << " custom_tests_per_second=" << custom_rate
              << " cgbn_tpi8_tests_per_second=" << cgbn_rate
              << " speedup=" << speedup
              << " minimum_speedup=1.200000"
              << " custom_registers=" << custom_attributes.numRegs
              << " custom_local_bytes=" << custom_attributes.localSizeBytes
              << " custom_static_shared_bytes="
              << custom_attributes.sharedSizeBytes
              << " cgbn_registers=" << cgbn_attributes.numRegs
              << " cgbn_local_bytes=" << cgbn_attributes.localSizeBytes
              << " cgbn_static_shared_bytes="
              << cgbn_attributes.sharedSizeBytes
              << " ptxas_spills=see_build-ptxas-stderr.txt"
              << " maximum_final_subtractions="
              << measured_validation.maximum_reductions
              << " result_fnv64=" << measured_validation.custom_digest
              << " custom_calibration_ms=" << custom_calibration.gpu_ms
              << " cgbn_calibration_ms=" << cgbn_calibration.gpu_ms
              << " custom_measured_wall_ms=" << custom_wall_ms
              << " cgbn_measured_wall_ms=" << cgbn_wall_ms
              << " setup_wall_ms=" << setup_wall_ms
              << " bitwise_gmp_equal=1 custom_cgbn_equal=1"
              << " arithmetic_only_claim=1 miner_e2e_claim=0 promotion="
              << (accepted ? 1 : 0) << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "BARRETT_DOMB_768_SQUARE FAIL " << error.what() << '\n';
    return 1;
  }
}

}  // namespace

int main(int argc, char** argv) { return run_main(argc, argv); }

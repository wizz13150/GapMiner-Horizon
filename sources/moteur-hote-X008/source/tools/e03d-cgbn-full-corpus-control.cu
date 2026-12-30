// SPDX-License-Identifier: GPL-3.0-or-later
// Same-work CGBN control for the 2,160-modulus C4 S512 Euler corpus.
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
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef E03D_CGBN_CONTROL_TPI
#define E03D_CGBN_CONTROL_TPI 4u
#endif

#ifndef E03D_CGBN_CONTROL_ACTIVE_W5
#define E03D_CGBN_CONTROL_ACTIVE_W5 0
#endif

#ifndef E03D_CGBN_FUSED_SYMMETRIC_STREAMING
#define E03D_CGBN_FUSED_SYMMETRIC_STREAMING 0
#endif

namespace {

constexpr std::uint32_t kBlockThreads = 128u;
constexpr std::uint32_t kBits = 768u;
constexpr std::uint32_t kTpi = E03D_CGBN_CONTROL_TPI;
constexpr std::uint32_t kWindowBits = 5u;
constexpr bool kActiveDirectSmallPower =
    E03D_CGBN_CONTROL_ACTIVE_W5 != 0;
constexpr std::size_t kTargets = 2160u;
constexpr std::size_t kTargetBytes = 96u;
constexpr std::size_t kFixtureBytes = 2355242u;
constexpr std::size_t kFixtureCommonBytes = 18122u;
constexpr std::size_t kFixtureTargetBytes = 1082u;
constexpr std::size_t kFixtureModulusOffset = 16u;
constexpr std::size_t kFixtureGmpOffset = 16u + 2u * kTargetBytes;
constexpr std::size_t kFixturePassOffset = kFixtureTargetBytes - 4u;
constexpr std::uint64_t kMaximumRepeats = 8192u;
constexpr char kFixtureSha256[] =
    "3ae80b3f690234f9e3bb056243a09e6cb54c2bb652f9d3cf4e535e19a8557f5c";

static_assert(kFixtureCommonBytes + kTargets * kFixtureTargetBytes ==
                  kFixtureBytes,
              "CGBN control fixture layout drift");

struct CgbnParameters {
  static constexpr std::uint32_t TPB = kBlockThreads;
  static constexpr std::uint32_t MAX_ROTATION = 4u;
  static constexpr std::uint32_t SHM_LIMIT = 0u;
  static constexpr bool CONSTANT_TIME = false;
};

void require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

void cuda_require(cudaError_t status, const char* where) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(where) + ": " +
                             cudaGetErrorString(status));
}

const char* argument(int argc, char** argv, const char* name) {
  for (int index = 1; index + 1 < argc; ++index)
    if (std::strcmp(argv[index], name) == 0)
      return argv[index + 1];
  return nullptr;
}

std::uint64_t parse_u64(const char* text, const char* name,
                        std::uint64_t minimum, std::uint64_t maximum) {
  require(text != nullptr && *text != '\0', std::string("missing ") + name);
  char* end = nullptr;
  errno = 0;
  const unsigned long long value = std::strtoull(text, &end, 10);
  require(errno == 0 && end != text && *end == '\0' &&
              value >= minimum && value <= maximum,
          std::string("invalid ") + name);
  return static_cast<std::uint64_t>(value);
}

std::vector<unsigned char> read_fixture(const char* path) {
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  require(stream.good(), "CGBN control fixture open failed");
  const std::streamoff length = stream.tellg();
  require(length == static_cast<std::streamoff>(kFixtureBytes),
          "CGBN control fixture length mismatch");
  stream.seekg(0);
  std::vector<unsigned char> bytes(kFixtureBytes);
  stream.read(reinterpret_cast<char*>(bytes.data()), length);
  require(stream.good(), "CGBN control fixture read failed");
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
    if (hash != nullptr)
      BCryptDestroyHash(hash);
    if (algorithm != nullptr)
      BCryptCloseAlgorithmProvider(algorithm, 0);
    throw;
  }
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
  if (value.rfind("gpu", 0u) == 0u)
    value.erase(0u, 3u);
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
    out << std::setw(2)
        << static_cast<unsigned>(static_cast<unsigned char>(uuid.bytes[index]));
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

bool is_one(const unsigned char* value) {
  if (value[0] != 1u)
    return false;
  for (std::size_t index = 1u; index < kTargetBytes; ++index)
    if (value[index] != 0u)
      return false;
  return true;
}

bool is_modulus_minus_one(const unsigned char* result,
                          const unsigned char* modulus) {
  if (result[0] != static_cast<unsigned char>(modulus[0] - 1u))
    return false;
  for (std::size_t index = 1u; index < kTargetBytes; ++index)
    if (result[index] != modulus[index])
      return false;
  return true;
}

struct Corpus {
  std::vector<cgbn_mem_t<kBits>> moduli;
  std::vector<unsigned char> expected;
};

Corpus parse_corpus(const std::vector<unsigned char>& bytes) {
  require(std::equal(bytes.begin(), bytes.begin() + 8u,
                     std::array<unsigned char, 8>{
                         'E','0','3','D','R','N','C','4'}.begin()),
          "CGBN control fixture magic mismatch");
  require(read_u32(bytes.data() + 8u) == 1u &&
              read_u32(bytes.data() + 16u) == kTargets &&
              read_u32(bytes.data() + 20u) == 8u &&
              read_u32(bytes.data() + 24u) == 270u,
          "CGBN control fixture header mismatch");
  Corpus corpus{};
  corpus.moduli.resize(kTargets);
  corpus.expected.resize(kTargets);
  std::vector<std::array<unsigned char, kTargetBytes>> identities;
  identities.reserve(kTargets);
  std::uint64_t passes = 0u;
  for (std::size_t target = 0u; target < kTargets; ++target) {
    const std::size_t base = kFixtureCommonBytes + target * kFixtureTargetBytes;
    const unsigned char* modulus =
        bytes.data() + base + kFixtureModulusOffset;
    const unsigned char* gmp = bytes.data() + base + kFixtureGmpOffset;
    require((modulus[0] & 1u) != 0u && (modulus[kTargetBytes - 1u] & 0x80u),
            "CGBN control modulus width/parity mismatch");
    for (std::size_t word = 0u; word < kBits / 32u; ++word)
      corpus.moduli[target]._limbs[word] = read_u32(modulus + word * 4u);
    std::array<unsigned char, kTargetBytes> identity{};
    std::copy_n(modulus, kTargetBytes, identity.data());
    identities.push_back(identity);
    const unsigned residue = modulus[0] & 7u;
    const bool expected = (residue == 1u || residue == 7u)
        ? is_one(gmp) : is_modulus_minus_one(gmp, modulus);
    require(read_u32(bytes.data() + base + kFixturePassOffset) ==
                (expected ? 1u : 0u),
            "CGBN control signed Euler fixture mismatch");
    corpus.expected[target] = expected ? 1u : 0u;
    passes += expected;
  }
  std::sort(identities.begin(), identities.end());
  require(std::adjacent_find(identities.begin(), identities.end()) ==
              identities.end() && passes == 104u,
          "CGBN control corpus identity mismatch");
  return corpus;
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

struct Accumulator96 {
  std::uint32_t low;
  std::uint32_t middle;
  std::uint32_t high;
};

__device__ __forceinline__ void add_product(
    Accumulator96& accumulator, const std::uint64_t product) {
  std::uint64_t sum = static_cast<std::uint64_t>(accumulator.low) +
      static_cast<std::uint32_t>(product);
  accumulator.low = static_cast<std::uint32_t>(sum);
  sum = static_cast<std::uint64_t>(accumulator.middle) +
      static_cast<std::uint32_t>(product >> 32u) + (sum >> 32u);
  accumulator.middle = static_cast<std::uint32_t>(sum);
  accumulator.high += static_cast<std::uint32_t>(sum >> 32u);
}

__device__ __forceinline__ void add_accumulator(
    Accumulator96& accumulator, const Accumulator96& other) {
  std::uint64_t sum = static_cast<std::uint64_t>(accumulator.low) +
      other.low;
  accumulator.low = static_cast<std::uint32_t>(sum);
  sum = static_cast<std::uint64_t>(accumulator.middle) +
      other.middle + (sum >> 32u);
  accumulator.middle = static_cast<std::uint32_t>(sum);
  accumulator.high += other.high + static_cast<std::uint32_t>(sum >> 32u);
}

struct RegisterWords6 {
  std::uint32_t w0 = 0u;
  std::uint32_t w1 = 0u;
  std::uint32_t w2 = 0u;
  std::uint32_t w3 = 0u;
  std::uint32_t w4 = 0u;
  std::uint32_t w5 = 0u;

  __device__ __forceinline__ std::uint32_t get(
      const std::uint32_t index) const {
    switch (index) {
      case 0u: return w0;
      case 1u: return w1;
      case 2u: return w2;
      case 3u: return w3;
      case 4u: return w4;
      default: return w5;
    }
  }

  __device__ __forceinline__ void set(
      const std::uint32_t index, const std::uint32_t value) {
    switch (index) {
      case 0u: w0 = value; break;
      case 1u: w1 = value; break;
      case 2u: w2 = value; break;
      case 3u: w3 = value; break;
      case 4u: w4 = value; break;
      default: w5 = value; break;
    }
  }
};

template <class Bn>
__device__ __forceinline__ std::uint32_t register_limb(
    const Bn& value, const std::uint32_t index) {
  switch (index) {
    case 0u: return value._limbs[0];
    case 1u: return value._limbs[1];
    case 2u: return value._limbs[2];
    case 3u: return value._limbs[3];
    case 4u: return value._limbs[4];
    default: return value._limbs[5];
  }
}

template <class Bn>
__device__ __forceinline__ void set_register_limb(
    Bn& value, const std::uint32_t index, const std::uint32_t word) {
  switch (index) {
    case 0u: value._limbs[0] = word; break;
    case 1u: value._limbs[1] = word; break;
    case 2u: value._limbs[2] = word; break;
    case 3u: value._limbs[3] = word; break;
    case 4u: value._limbs[4] = word; break;
    default: value._limbs[5] = word; break;
  }
}

/* Same fused recurrence as the first candidate, but every persistent word
 * stays in the CGBN lane registers.  XOR all-reduction makes the exact
 * 96-bit column total available to all four lanes, eliminating per-column
 * shared-memory traffic, syncs and serial lane-zero publication. */
template <class Env, class Bn>
__device__ __forceinline__ void
montgomery_square_symmetric_register_streaming_tpi4(
    Env& env, Bn& value, const Bn& modulus, const std::uint32_t inverse) {
  constexpr std::uint32_t limbs = 24u;
  constexpr std::uint32_t tpi = 4u;
  constexpr std::uint32_t words_per_lane = 6u;
  static_assert(Env::BITS == 768u && Env::TPI == tpi &&
                    Env::LIMBS == words_per_lane,
                "register-streaming square requires 768-bit CGBN TPI4");

  const std::uint32_t warp_lane = threadIdx.x & 31u;
  const std::uint32_t group_lane = warp_lane & (tpi - 1u);
  const std::uint32_t first_group_lane = warp_lane - group_lane;
  const std::uint32_t group_mask = 0x0fu << first_group_lane;
  const std::uint32_t n0 = __shfl_sync(
      group_mask, modulus._limbs[0], first_group_lane);
  const RegisterWords6 input{
      value._limbs[0], value._limbs[1], value._limbs[2],
      value._limbs[3], value._limbs[4], value._limbs[5]};
  RegisterWords6 quotients{};
  RegisterWords6 result{};
  std::uint32_t carry_low = 0u;
  std::uint32_t carry_high = 0u;

#pragma unroll 1
  for (std::uint32_t column = 0u; column < 2u * limbs; ++column) {
    Accumulator96 total{0u, 0u, 0u};

#pragma unroll
    for (std::uint32_t slot = 0u; slot < words_per_lane; ++slot) {
      const std::uint32_t i = group_lane * words_per_lane + slot;
      const bool active = column >= i;
      const std::uint32_t j = active ? column - i : 0u;
      const bool triangular = active && j < limbs && i <= j;
      // The shuffled source register must be identical in every lane: a
      // source lane may be inactive for its own (i,j) while still serving a
      // different receiver in the same instruction.
      const std::uint32_t j_slot =
          (column + words_per_lane - slot) % words_per_lane;
      const std::uint32_t j_lane = first_group_lane +
          (triangular ? j / words_per_lane : 0u);
      const std::uint32_t selected = input.get(j_slot);
      const std::uint32_t right =
          __shfl_sync(group_mask, selected, j_lane);
      if (triangular) {
        const std::uint64_t product =
            static_cast<std::uint64_t>(input.get(slot)) * right;
        add_product(total, product);
        if (i != j)
          add_product(total, product);
      }
    }

#pragma unroll
    for (std::uint32_t slot = 0u; slot < words_per_lane; ++slot) {
      const std::uint32_t qi = group_lane * words_per_lane + slot;
      const bool active = qi < column;
      const std::uint32_t nj = active ? column - qi : 0u;
      const bool valid = active && nj > 0u && nj < limbs;
      const std::uint32_t n_slot =
          (column + words_per_lane - slot) % words_per_lane;
      const std::uint32_t n_lane = first_group_lane +
          (valid ? nj / words_per_lane : 0u);
      const std::uint32_t selected = register_limb(modulus, n_slot);
      const std::uint32_t n_word =
          __shfl_sync(group_mask, selected, n_lane);
      if (valid) {
        add_product(total,
                    static_cast<std::uint64_t>(quotients.get(slot)) * n_word);
      }
    }

#pragma unroll
    for (std::uint32_t distance = 1u; distance < tpi; distance <<= 1u) {
      const Accumulator96 other{
          __shfl_xor_sync(group_mask, total.low, distance, tpi),
          __shfl_xor_sync(group_mask, total.middle, distance, tpi),
          __shfl_xor_sync(group_mask, total.high, distance, tpi)};
      add_accumulator(total, other);
    }
    add_product(total, static_cast<std::uint64_t>(carry_low) |
                           (static_cast<std::uint64_t>(carry_high) << 32u));

    if (column < limbs) {
      const std::uint32_t quotient = total.low * inverse;
      add_product(total, static_cast<std::uint64_t>(quotient) * n0);
      if (group_lane == column / words_per_lane)
        quotients.set(column % words_per_lane, quotient);
    } else {
      const std::uint32_t output = column - limbs;
      if (group_lane == output / words_per_lane)
        result.set(output % words_per_lane, total.low);
    }
    carry_low = total.middle;
    carry_high = total.high;
  }

  value._limbs[0] = result.w0;
  value._limbs[1] = result.w1;
  value._limbs[2] = result.w2;
  value._limbs[3] = result.w3;
  value._limbs[4] = result.w4;
  value._limbs[5] = result.w5;

  if (carry_low != 0u || carry_high != 0u ||
      cgbn_compare(env, value, modulus) >= 0)
    cgbn_sub(env, value, value, modulus);
}

/*
 * Exact 768-bit/TPI4 Montgomery square that streams one radix-2^32 column
 * at a time.  The square contributes only its triangular products; REDC is
 * folded into the same column recurrence.  No 1536-bit square or separate
 * wide-reduction object is materialized.
 */
template <class Env, class Bn>
__device__ __forceinline__ void montgomery_square_symmetric_streaming_tpi4(
    Env& env, Bn& value, const Bn& modulus, const std::uint32_t inverse) {
  constexpr std::uint32_t limbs = 24u;
  constexpr std::uint32_t tpi = 4u;
  constexpr std::uint32_t limbs_per_lane = 6u;
  constexpr std::uint32_t instances_per_block = kBlockThreads / tpi;
  static_assert(Env::BITS == 768u && Env::TPI == tpi &&
                    Env::LIMBS == limbs_per_lane,
                "fused symmetric square requires 768-bit CGBN TPI4");

  __shared__ std::uint32_t cached_values[instances_per_block * limbs];
  __shared__ std::uint32_t cached_moduli[instances_per_block * limbs];
  __shared__ std::uint32_t quotient_words[instances_per_block * limbs];

  const std::uint32_t warp_lane = threadIdx.x & 31u;
  const std::uint32_t group_lane = warp_lane & (tpi - 1u);
  const std::uint32_t first_group_lane = warp_lane - group_lane;
  const std::uint32_t group_mask = 0x0fu << first_group_lane;
  const std::uint32_t instance_in_block = threadIdx.x / tpi;
  std::uint32_t* const input = cached_values + instance_in_block * limbs;
  std::uint32_t* const n = cached_moduli + instance_in_block * limbs;
  std::uint32_t* const q = quotient_words + instance_in_block * limbs;

#pragma unroll
  for (std::uint32_t local = 0u; local < limbs_per_lane; ++local) {
    const std::uint32_t index = group_lane * limbs_per_lane + local;
    input[index] = value._limbs[local];
    n[index] = modulus._limbs[local];
  }
  __syncwarp(group_mask);

  std::uint32_t carry_low = 0u;
  std::uint32_t carry_high = 0u;
  std::uint32_t overflow = 0u;
#pragma unroll
  for (std::uint32_t column = 0u; column < 2u * limbs; ++column) {
    Accumulator96 local{0u, 0u, 0u};

    // Unique terms of a^2.  Off-diagonal products are charged exactly twice.
#pragma unroll
    for (std::uint32_t i = group_lane; i < limbs; i += tpi) {
      const std::uint32_t j = column >= i ? column - i : limbs;
      if (j < limbs && i <= j) {
        const std::uint64_t product =
            static_cast<std::uint64_t>(input[i]) * input[j];
        add_product(local, product);
        if (i != j)
          add_product(local, product);
      }
    }

    // Previously emitted Montgomery quotient digits against n[1..23].
#pragma unroll
    for (std::uint32_t qi = group_lane; qi < limbs; qi += tpi) {
      const std::uint32_t nj = column >= qi ? column - qi : limbs;
      if (qi < column && nj > 0u && nj < limbs) {
        add_product(local, static_cast<std::uint64_t>(q[qi]) * n[nj]);
      }
    }

    // Four-lane exact reduction of the independent column sums.
#pragma unroll
    for (std::uint32_t distance = 2u; distance != 0u; distance >>= 1u) {
      Accumulator96 other{
          __shfl_down_sync(group_mask, local.low, distance, tpi),
          __shfl_down_sync(group_mask, local.middle, distance, tpi),
          __shfl_down_sync(group_mask, local.high, distance, tpi)};
      if (group_lane < distance)
        add_accumulator(local, other);
    }

    std::uint32_t quotient = 0u;
    std::uint32_t digit = 0u;
    if (group_lane == 0u) {
      Accumulator96 total = local;
      add_product(total, static_cast<std::uint64_t>(carry_low) |
                             (static_cast<std::uint64_t>(carry_high) << 32u));
      if (column < limbs) {
        quotient = total.low * inverse;
        add_product(total, static_cast<std::uint64_t>(quotient) * n[0]);
      } else {
        digit = total.low;
      }
      carry_low = total.middle;
      carry_high = total.high;
    }

    quotient = __shfl_sync(group_mask, quotient, first_group_lane);
    digit = __shfl_sync(group_mask, digit, first_group_lane);
    carry_low = __shfl_sync(group_mask, carry_low, first_group_lane);
    carry_high = __shfl_sync(group_mask, carry_high, first_group_lane);
    if (column < limbs) {
      if (group_lane == 0u)
        q[column] = quotient;
      __syncwarp(group_mask);
    } else {
      const std::uint32_t output = column - limbs;
      if (group_lane == output / limbs_per_lane)
        value._limbs[output % limbs_per_lane] = digit;
    }
  }
  overflow = carry_low | carry_high;
  overflow = __shfl_sync(group_mask, overflow, first_group_lane);
  if (overflow != 0u || cgbn_compare(env, value, modulus) >= 0)
    cgbn_sub(env, value, value, modulus);
}

template <class Env, class Bn>
__device__ __forceinline__ void multiply_power_of_two_window_modulo(
    Env& env, Bn& value, const Bn& modulus, const std::uint32_t shift) {
  if (shift == 0u)
    return;

  Bn shifted;
  Bn product;
  const std::uint32_t high =
      cgbn_mul_ui32(env, shifted, value, 1u << shift);
  if (high == 0u && cgbn_compare(env, shifted, modulus) < 0) {
    cgbn_set(env, value, shifted);
    return;
  }

  const std::uint32_t u23 =
      cgbn_extract_bits_ui32(env, shifted, 23u * 32u, 32u);
  const std::uint32_t u22 =
      cgbn_extract_bits_ui32(env, shifted, 22u * 32u, 32u);
  const std::uint32_t v23 =
      cgbn_extract_bits_ui32(env, modulus, 23u * 32u, 32u);
  const std::uint32_t v22 =
      cgbn_extract_bits_ui32(env, modulus, 22u * 32u, 32u);
  const std::uint64_t numerator =
      (static_cast<std::uint64_t>(high) << 32u) | u23;
  const std::uint64_t quotient64 = numerator / v23;
  std::uint32_t quotient = quotient64 >= (UINT64_C(1) << 32u)
      ? UINT32_MAX : static_cast<std::uint32_t>(quotient64);
  std::uint64_t remainder =
      numerator - static_cast<std::uint64_t>(quotient) * v23;
#pragma unroll
  for (std::uint32_t adjustment = 0u; adjustment < 2u; ++adjustment) {
    if (remainder >= (UINT64_C(1) << 32u) ||
        static_cast<std::uint64_t>(quotient) * v22 <=
            (remainder << 32u) + u22)
      break;
    --quotient;
    remainder += v23;
  }

  const std::uint32_t product_high =
      cgbn_mul_ui32(env, product, modulus, quotient);
  const std::int32_t borrow = cgbn_sub(env, value, shifted, product);
  std::int64_t remainder_high =
      static_cast<std::int64_t>(high) -
      static_cast<std::int64_t>(product_high) + borrow;
  if (remainder_high < 0)
    remainder_high += cgbn_add(env, value, value, modulus);
#pragma unroll
  for (std::uint32_t correction = 0u; correction < 2u; ++correction) {
    if (remainder_high == 0 && cgbn_compare(env, value, modulus) < 0)
      break;
    remainder_high += cgbn_sub(env, value, value, modulus);
  }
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

__global__ void cgbn_full_corpus_kernel(
    cgbn_mem_t<kBits>* moduli, unsigned char* results,
    std::uint32_t count) {
  using context = cgbn_context_t<kTpi, CgbnParameters>;
  using env_type = cgbn_env_t<context, kBits>;
  using bn = typename env_type::cgbn_t;
  using bn_local = typename env_type::cgbn_local_t;

  const std::uint32_t global_thread =
      blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t instance = global_thread / kTpi;
  if (instance >= count)
    return;
  context cgbn_context(cgbn_no_checks, nullptr, instance);
  env_type env(cgbn_context);
  bn modulus;
  bn exponent;
  bn power;
  bn multiplier;
  bn_local local_window[kActiveDirectSmallPower ? 1u :
      (1u << kWindowBits)];
  cgbn_load(env, modulus, moduli + instance);
  const std::uint32_t inverse = prepare_base_two(env, power, modulus);
  cgbn_negate(env, multiplier, modulus);
  if constexpr (!kActiveDirectSmallPower) {
    cgbn_sub_ui32(env, exponent, modulus, 1u);
    cgbn_shift_right(env, exponent, exponent, 1u);
    cgbn_store(env, local_window, multiplier);
    cgbn_store(env, local_window + 1u, power);
#pragma nounroll
    for (std::uint32_t table_index = 2u;
         table_index < (1u << kWindowBits); ++table_index) {
      double_modulo(env, power, modulus);
      cgbn_store(env, local_window + table_index, power);
    }
  }

  std::int32_t position = 0;
  std::uint32_t index = 0u;
  std::uint32_t direct_current_word = 0u;
  std::uint32_t direct_higher_word = 0u;
  std::uint32_t direct_cached_word = 0u;
  if constexpr (kActiveDirectSmallPower) {
    constexpr std::uint32_t word_count = kBits / 32u;
    position = static_cast<std::int32_t>(kBits - 1u);
    const std::int32_t leading = position % kWindowBits;
    position -= leading == 0 ? static_cast<std::int32_t>(kWindowBits)
                             : leading;
    direct_cached_word = word_count - 1u;
    direct_current_word = cgbn_extract_bits_ui32(
        env, modulus, direct_cached_word * 32u, 32u);
    const std::uint32_t source = static_cast<std::uint32_t>(position) + 1u;
    const std::uint32_t offset = source & 31u;
    index = ((direct_current_word >> offset) |
             (direct_higher_word << (32u - offset))) &
            ((1u << kWindowBits) - 1u);
    cgbn_set(env, power, multiplier);
    multiply_power_of_two_window_modulo(env, power, modulus, index);
  } else {
    position = static_cast<std::int32_t>(kBits - cgbn_clz(env, exponent));
    const std::int32_t leading = position % kWindowBits;
    position -= leading == 0 ? static_cast<std::int32_t>(kWindowBits)
                             : leading;
    index = cgbn_extract_bits_ui32(
        env, exponent, static_cast<std::uint32_t>(position), kWindowBits);
    cgbn_load(env, power, local_window + index);
  }
  while (position > 0) {
#pragma nounroll
    for (std::uint32_t square = 0u; square < kWindowBits; ++square) {
      if constexpr (E03D_CGBN_FUSED_SYMMETRIC_STREAMING == 2)
        montgomery_square_symmetric_register_streaming_tpi4(
            env, power, modulus, inverse);
      else if constexpr (E03D_CGBN_FUSED_SYMMETRIC_STREAMING == 1)
        montgomery_square_symmetric_streaming_tpi4(
            env, power, modulus, inverse);
      else
        cgbn_mont_sqr(env, power, power, modulus, inverse);
    }
    position -= static_cast<std::int32_t>(kWindowBits);
    if constexpr (kActiveDirectSmallPower) {
      const std::uint32_t source =
          static_cast<std::uint32_t>(position) + 1u;
      const std::uint32_t word = source >> 5u;
      if (word != direct_cached_word) {
        direct_higher_word = direct_current_word;
        direct_current_word = cgbn_extract_bits_ui32(
            env, modulus, word * 32u, 32u);
        direct_cached_word = word;
      }
      const std::uint32_t offset = source & 31u;
      const std::uint32_t raw = offset == 0u ? direct_current_word :
          (direct_current_word >> offset) |
              (direct_higher_word << (32u - offset));
      index = raw & ((1u << kWindowBits) - 1u);
      multiply_power_of_two_window_modulo(env, power, modulus, index);
    } else {
      index = cgbn_extract_bits_ui32(
          env, exponent, static_cast<std::uint32_t>(position), kWindowBits);
      cgbn_load(env, multiplier, local_window + index);
      cgbn_mont_mul(env, power, power, multiplier, modulus, inverse);
    }
  }
  cgbn_mont2bn(env, power, power, modulus, inverse);
  const bool probable = passes_euler_jacobi(env, power, modulus);
  if ((global_thread % kTpi) == 0u)
    results[instance] = probable ? 1u : 0u;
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

struct RunResult {
  double gpu_ms = 0.0;
  double wall_ms = 0.0;
  std::uint64_t digest = UINT64_C(1469598103934665603);
  std::uint64_t passes = 0u;
};

RunResult run_grid(
    std::uint64_t repeats, cgbn_mem_t<kBits>* d_moduli,
    unsigned char* d_results, const Corpus& corpus) {
  cuda_require(cudaMemset(d_results, 0xff, kTargets),
               "cudaMemset CGBN results");
  CudaEvent start;
  CudaEvent stop;
  cuda_require(cudaEventRecord(start.value), "cudaEventRecord CGBN start");
  const auto wall_begin = std::chrono::steady_clock::now();
  constexpr std::uint32_t instances_per_block = kBlockThreads / kTpi;
  constexpr std::uint32_t blocks =
      (kTargets + instances_per_block - 1u) / instances_per_block;
  for (std::uint64_t repeat = 0u; repeat < repeats; ++repeat)
    cgbn_full_corpus_kernel<<<blocks, kBlockThreads>>>(
        d_moduli, d_results, static_cast<std::uint32_t>(kTargets));
  cuda_require(cudaGetLastError(), "CGBN control launch");
  cuda_require(cudaEventRecord(stop.value), "cudaEventRecord CGBN stop");
  cuda_require(cudaEventSynchronize(stop.value),
               "cudaEventSynchronize CGBN stop");
  const auto wall_end = std::chrono::steady_clock::now();
  float elapsed_ms = 0.0f;
  cuda_require(cudaEventElapsedTime(&elapsed_ms, start.value, stop.value),
               "cudaEventElapsedTime CGBN");
  std::vector<unsigned char> results(kTargets);
  cuda_require(cudaMemcpy(results.data(), d_results, results.size(),
                          cudaMemcpyDeviceToHost),
               "cudaMemcpy CGBN results D2H");
  RunResult run{};
  run.gpu_ms = elapsed_ms;
  run.wall_ms = std::chrono::duration<double, std::milli>(
      wall_end - wall_begin).count();
  for (std::size_t index = 0u; index < results.size(); ++index) {
    require(results[index] <= 1u && results[index] == corpus.expected[index],
            "CGBN control decision mismatch");
    run.passes += results[index];
    run.digest ^= results[index];
    run.digest *= UINT64_C(1099511628211);
  }
  require(run.passes == 104u, "CGBN control pass accounting mismatch");
  return run;
}

int run_main(int argc, char** argv) {
  const char* fixture_path = argument(argc, argv, "--fixture");
  const char* expected_fixture = argument(
      argc, argv, "--expected-fixture-sha256");
  const char* expected_uuid_arg = argument(argc, argv, "--expected-uuid");
  const char* target_ms_arg = argument(argc, argv, "--target-ms");
  if (argc != 9 || fixture_path == nullptr || expected_fixture == nullptr ||
      expected_uuid_arg == nullptr || target_ms_arg == nullptr) {
    std::cerr << "usage: e03d-cgbn-full-corpus-control --fixture FILE "
                 "--expected-fixture-sha256 HEX --expected-uuid GPU-UUID "
                 "--target-ms 5000..20000\n";
    return 2;
  }
  try {
    require(lower_hex(expected_fixture) == kFixtureSha256,
            "caller fixture SHA differs from compiled authority");
    const std::uint64_t target_ms = parse_u64(
        target_ms_arg, "--target-ms", 5000u, 20000u);
    const auto setup_begin = std::chrono::steady_clock::now();
    const std::vector<unsigned char> fixture = read_fixture(fixture_path);
    require(sha256_hex(fixture) == kFixtureSha256,
            "CGBN control fixture SHA mismatch");
    const Corpus corpus = parse_corpus(fixture);

    int device_count = 0;
    cuda_require(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
    require(device_count == 1,
            "CGBN control requires exactly one visible CUDA device");
    cudaDeviceProp properties{};
    cuda_require(cudaGetDeviceProperties(&properties, 0),
                 "cudaGetDeviceProperties");
    require(properties.major == 8 && properties.minor == 6,
            "CGBN control binary is restricted to sm_86");
    const std::string expected_uuid = normalize_uuid(expected_uuid_arg);
    const std::string observed_uuid = device_uuid_hex(properties.uuid);
    require(observed_uuid == expected_uuid, "CGBN control UUID mismatch");

    DeviceAllocation<cgbn_mem_t<kBits>> d_moduli(kTargets);
    DeviceAllocation<unsigned char> d_results(kTargets);
    cuda_require(cudaMemcpy(d_moduli.pointer, corpus.moduli.data(),
                            corpus.moduli.size() * sizeof(corpus.moduli.front()),
                            cudaMemcpyHostToDevice),
                 "cudaMemcpy CGBN moduli H2D");
    const auto setup_end = std::chrono::steady_clock::now();
    const double setup_wall_ms = std::chrono::duration<double, std::milli>(
        setup_end - setup_begin).count();

    const RunResult warm = run_grid(1u, d_moduli.pointer, d_results.pointer,
                                    corpus);
    const RunResult calibration = run_grid(
        1u, d_moduli.pointer, d_results.pointer, corpus);
    require(warm.digest == calibration.digest && calibration.gpu_ms > 0.0 &&
                calibration.gpu_ms < 5000.0,
            "CGBN control calibration mismatch");
    std::uint64_t repeats = static_cast<std::uint64_t>(std::floor(
        static_cast<double>(target_ms) / calibration.gpu_ms));
    repeats = std::max<std::uint64_t>(
        1u, std::min<std::uint64_t>(kMaximumRepeats, repeats));
    require(repeats * calibration.gpu_ms <= 30000.0,
            "CGBN control projected measurement exceeds budget");
    const RunResult measured = run_grid(
        repeats, d_moduli.pointer, d_results.pointer, corpus);
    require(measured.digest == warm.digest,
            "CGBN control measured decision mismatch");

    cudaFuncAttributes attributes{};
    cuda_require(cudaFuncGetAttributes(&attributes, cgbn_full_corpus_kernel),
                 "cudaFuncGetAttributes CGBN control");
    const double seconds = measured.gpu_ms / 1000.0;
    const double full_euler_per_second =
        static_cast<double>(kTargets * repeats) / seconds;
    std::cout << std::fixed << std::setprecision(6)
              << "E03D_CGBN_CONTROL status=EXACT_PASS_FULL2160_EULER"
              << " device_uuid=" << canonical_uuid(observed_uuid)
              << " cc=" << properties.major << properties.minor
              << " fixture_sha256=" << kFixtureSha256
              << " targets_per_launch=" << kTargets
              << " unique_moduli=" << kTargets
              << " bits=" << kBits << " tpi=" << kTpi
              << " window_bits=" << kWindowBits
              << " direct_small_power="
              << (kActiveDirectSmallPower ? 1 : 0)
              << " fused_symmetric_streaming="
              << (E03D_CGBN_FUSED_SYMMETRIC_STREAMING != 0 ? 1 : 0)
              << " warm_gpu_ms=" << warm.gpu_ms
              << " calibration_gpu_ms=" << calibration.gpu_ms
              << " repeats=" << repeats
              << " measured_gpu_ms=" << measured.gpu_ms
              << " measured_wall_ms=" << measured.wall_ms
              << " setup_wall_ms=" << setup_wall_ms
              << " full_euler_per_second=" << full_euler_per_second
              << " microseconds_per_full_euler="
              << 1.0e6 / full_euler_per_second
              << " generated=" << repeats * kTargets
              << " terminal_final_replay=" << kTargets
              << " euler_passes=104 decision_fnv64=" << measured.digest
              << " registers=" << attributes.numRegs
              << " shared_bytes=" << attributes.sharedSizeBytes
              << " local_bytes=" << attributes.localSizeBytes
              << " exact_decision_claim=1 exact_residue_claim=0"
              << " production_window_core_after_modulus_isomorph_claim=1"
              << " candidate_construction_claim=0"
              << " production_pipeline_sha256=20ff08bde698db15a0cef887da6c47731e26ffe253bdd0561696d273e68c04c9"
              << " miner_e2e_claim=0 filter_claim=0 promotion=0\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "E03D_CGBN_CONTROL FAIL " << error.what() << '\n';
    return 1;
  }
}

}  // namespace

int main(int argc, char** argv) { return run_main(argc, argv); }

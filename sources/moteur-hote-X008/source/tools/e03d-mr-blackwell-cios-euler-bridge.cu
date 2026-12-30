// SPDX-License-Identifier: GPL-3.0-or-later
//
// Isolated transfer probe for pscamillo/mr_blackwell's Apache-2.0 Montgomery
// CIOS/PTX primitive.  This is deliberately not a production backend.  It
// compares one-thread/one-candidate native CIOS with GapMiner's qualified CGBN
// TPI-8 binary base-two lowering on the frozen 2,160-modulus S512 corpus.
//
// The PTX carry primitives and CIOS schedule below are adapted from:
// https://github.com/pscamillo/mr_blackwell/tree/1c5425e6555ef7669b3fa4c856132a9e0b7d1c64
// Copyright 2026 Paulo S. Camillo; original license: Apache-2.0.

// Reuse the content-addressed fixture parser, SHA-256 verifier, CGBN parameter
// contract, and bounded CUDA helpers without changing the existing control.
#define main e03d_cgbn_full_corpus_control_original_main
#include "e03d-cgbn-full-corpus-control.cu"
#undef main

namespace {

constexpr std::uint32_t kBridgeLimbs = 24u;
constexpr std::uint32_t kBridgeTpi = 8u;
constexpr std::uint32_t kNativeWindowBits = 5u;

static_assert(kBits == kBridgeLimbs * 32u,
              "bridge is fixed to the exact S512 768-bit bucket");

__device__ __forceinline__ std::uint32_t native_add_cc(
    std::uint32_t left, std::uint32_t right) {
  std::uint32_t result;
  asm volatile("add.cc.u32 %0, %1, %2;"
               : "=r"(result) : "r"(left), "r"(right));
  return result;
}

__device__ __forceinline__ std::uint32_t native_addc(
    std::uint32_t left, std::uint32_t right) {
  std::uint32_t result;
  asm volatile("addc.u32 %0, %1, %2;"
               : "=r"(result) : "r"(left), "r"(right));
  return result;
}

__device__ __forceinline__ std::uint32_t native_madlo_cc(
    std::uint32_t left, std::uint32_t right, std::uint32_t addend) {
  std::uint32_t result;
  asm volatile("mad.lo.cc.u32 %0, %1, %2, %3;"
               : "=r"(result)
               : "r"(left), "r"(right), "r"(addend));
  return result;
}

__device__ __forceinline__ std::uint32_t native_madhic(
    std::uint32_t left, std::uint32_t right, std::uint32_t addend) {
  std::uint32_t result;
  asm volatile("madc.hi.u32 %0, %1, %2, %3;"
               : "=r"(result)
               : "r"(left), "r"(right), "r"(addend));
  return result;
}

template <std::uint32_t Limbs>
__device__ __forceinline__ void native_mont_mul(
    std::uint32_t* output,
    const std::uint32_t* left,
    const std::uint32_t* right,
    const std::uint32_t* modulus,
    std::uint32_t inverse) {
  std::uint32_t temporary[Limbs + 1u];
#pragma unroll
  for (std::uint32_t limb = 0u; limb <= Limbs; ++limb)
    temporary[limb] = 0u;

#pragma unroll
  for (std::uint32_t outer = 0u; outer < Limbs; ++outer) {
    const std::uint32_t multiplier = left[outer];
    temporary[0] = native_madlo_cc(
        multiplier, right[0], temporary[0]);
    std::uint32_t carry = native_madhic(multiplier, right[0], 0u);
#pragma unroll
    for (std::uint32_t limb = 1u; limb < Limbs; ++limb) {
      const std::uint32_t low = native_madlo_cc(
          multiplier, right[limb], temporary[limb]);
      const std::uint32_t high = native_madhic(
          multiplier, right[limb], 0u);
      temporary[limb] = native_add_cc(low, carry);
      carry = native_addc(high, 0u);
    }
    temporary[Limbs] += carry;

    const std::uint32_t reduction = temporary[0] * inverse;
    (void)native_madlo_cc(reduction, modulus[0], temporary[0]);
    carry = native_madhic(reduction, modulus[0], 0u);
#pragma unroll
    for (std::uint32_t limb = 1u; limb < Limbs; ++limb) {
      const std::uint32_t low = native_madlo_cc(
          reduction, modulus[limb], temporary[limb]);
      const std::uint32_t high = native_madhic(
          reduction, modulus[limb], 0u);
      temporary[limb - 1u] = native_add_cc(low, carry);
      carry = native_addc(high, 0u);
    }
    temporary[Limbs - 1u] = native_add_cc(temporary[Limbs], carry);
    temporary[Limbs] = native_addc(0u, 0u);
  }

  std::uint32_t reduced[Limbs];
  std::int64_t borrow = 0;
#pragma unroll
  for (std::uint32_t limb = 0u; limb < Limbs; ++limb) {
    const std::int64_t difference =
        static_cast<std::int64_t>(temporary[limb]) - modulus[limb] - borrow;
    reduced[limb] = static_cast<std::uint32_t>(difference);
    borrow = difference < 0 ? 1 : 0;
  }
  const bool use_reduced = temporary[Limbs] != 0u || borrow == 0;
#pragma unroll
  for (std::uint32_t limb = 0u; limb < Limbs; ++limb)
    output[limb] = use_reduced ? reduced[limb] : temporary[limb];
}

template <std::uint32_t Limbs>
__host__ __device__ __forceinline__ std::uint32_t native_inverse(
    std::uint32_t low_limb) {
  std::uint32_t inverse = 1u;
#pragma unroll
  for (std::uint32_t round = 0u; round < 5u; ++round)
    inverse *= 2u - low_limb * inverse;
  return 0u - inverse;
}

template <std::uint32_t Limbs>
__device__ __forceinline__ void native_montgomery_one(
    std::uint32_t* output, const std::uint32_t* modulus) {
  std::uint64_t carry = 1u;
#pragma unroll
  for (std::uint32_t limb = 0u; limb < Limbs; ++limb) {
    const std::uint64_t sum =
        static_cast<std::uint32_t>(~modulus[limb]) + carry;
    output[limb] = static_cast<std::uint32_t>(sum);
    carry = sum >> 32u;
  }
}

template <std::uint32_t Limbs>
__device__ __forceinline__ int native_compare(
    const std::uint32_t* left, const std::uint32_t* right) {
#pragma unroll
  for (std::int32_t limb = static_cast<std::int32_t>(Limbs) - 1;
       limb >= 0; --limb) {
    if (left[limb] > right[limb])
      return 1;
    if (left[limb] < right[limb])
      return -1;
  }
  return 0;
}

template <std::uint32_t Limbs>
__device__ __forceinline__ void native_double_modulo(
    std::uint32_t* value, const std::uint32_t* modulus) {
  std::uint64_t carry = 0u;
#pragma unroll
  for (std::uint32_t limb = 0u; limb < Limbs; ++limb) {
    const std::uint64_t doubled =
        (static_cast<std::uint64_t>(value[limb]) << 1u) | carry;
    value[limb] = static_cast<std::uint32_t>(doubled);
    carry = doubled >> 32u;
  }
  if (carry == 0u && native_compare<Limbs>(value, modulus) < 0)
    return;

  std::uint64_t borrow = 0u;
#pragma unroll
  for (std::uint32_t limb = 0u; limb < Limbs; ++limb) {
    const std::uint64_t subtrahend =
        static_cast<std::uint64_t>(modulus[limb]) + borrow;
    const std::uint32_t original = value[limb];
    value[limb] = static_cast<std::uint32_t>(
        static_cast<std::uint64_t>(original) - subtrahend);
    borrow = static_cast<std::uint64_t>(original) < subtrahend ? 1u : 0u;
  }
}

template <std::uint32_t Limbs>
__device__ __forceinline__ bool native_expected_montgomery_residue(
    const std::uint32_t* value, const std::uint32_t* modulus) {
  const std::uint32_t residue = modulus[0] & 7u;
  const bool positive = residue == 1u || residue == 7u;
  std::uint64_t one_carry = 1u;
  std::uint64_t minus_borrow = 0u;
#pragma unroll
  for (std::uint32_t limb = 0u; limb < Limbs; ++limb) {
    const std::uint64_t one_sum =
        static_cast<std::uint32_t>(~modulus[limb]) + one_carry;
    const std::uint32_t one = static_cast<std::uint32_t>(one_sum);
    one_carry = one_sum >> 32u;
    std::uint32_t expected = one;
    if (!positive) {
      const std::uint64_t subtrahend =
          static_cast<std::uint64_t>(one) + minus_borrow;
      expected = static_cast<std::uint32_t>(
          static_cast<std::uint64_t>(modulus[limb]) - subtrahend);
      minus_borrow =
          static_cast<std::uint64_t>(modulus[limb]) < subtrahend ? 1u : 0u;
    }
    if (value[limb] != expected)
      return false;
  }
  return true;
}

__global__ void native_cios_euler_kernel(
    const cgbn_mem_t<kBits>* moduli,
    unsigned char* results,
    std::uint32_t count,
    std::uint32_t* integrity_errors) {
  const std::uint32_t instance =
      blockIdx.x * blockDim.x + threadIdx.x;
  if (instance >= count)
    return;

  std::uint32_t modulus[kBridgeLimbs];
#pragma unroll
  for (std::uint32_t limb = 0u; limb < kBridgeLimbs; ++limb)
    modulus[limb] = moduli[instance]._limbs[limb];
  if ((modulus[0] & 1u) == 0u ||
      (modulus[kBridgeLimbs - 1u] & 0x80000000u) == 0u) {
    results[instance] = 0u;
    atomicAdd(integrity_errors, 1u);
    return;
  }

  const std::uint32_t inverse =
      native_inverse<kBridgeLimbs>(modulus[0]);
  std::uint32_t power[kBridgeLimbs];
  native_montgomery_one<kBridgeLimbs>(power, modulus);

  // n is odd, so n-1 only clears bit zero.  Therefore bit k of
  // (n-1)/2 is exactly bit k+1 of n; no exponent array is required.
#pragma nounroll
  for (std::int32_t bit = static_cast<std::int32_t>(kBits) - 2;
       bit >= 0; --bit) {
    native_mont_mul<kBridgeLimbs>(
        power, power, power, modulus, inverse);
    const std::uint32_t source_bit = static_cast<std::uint32_t>(bit) + 1u;
    if (((modulus[source_bit >> 5u] >> (source_bit & 31u)) & 1u) != 0u)
      native_double_modulo<kBridgeLimbs>(power, modulus);
  }
  results[instance] =
      native_expected_montgomery_residue<kBridgeLimbs>(power, modulus)
          ? 1u : 0u;
}

__device__ __forceinline__ std::uint32_t native_exponent_window_from_modulus(
    const std::uint32_t* modulus, std::uint32_t exponent_position) {
  std::uint32_t value = 0u;
#pragma unroll
  for (std::uint32_t bit = 0u; bit < kNativeWindowBits; ++bit) {
    const std::uint32_t source_bit = exponent_position + bit + 1u;
    if (source_bit < kBits) {
      value |= ((modulus[source_bit >> 5u] >> (source_bit & 31u)) & 1u)
               << bit;
    }
  }
  return value;
}

/*
 * New causal successor to the already-closed native-CIOS/binary probe.
 * Keep the exact same PTX CIOS atom and frozen corpus, but remove the
 * bit-at-a-time exponent schedule that the upstream implementation explicitly
 * superseded.  The base is exactly two, so a W5 window needs no spill-prone
 * 32-entry bigint table: multiplying by 2^w is exact modular doubling.
 */
__global__ void native_cios_windowed_euler_kernel(
    const cgbn_mem_t<kBits>* moduli,
    unsigned char* results,
    std::uint32_t count,
    std::uint32_t* integrity_errors) {
  const std::uint32_t instance =
      blockIdx.x * blockDim.x + threadIdx.x;
  if (instance >= count)
    return;

  std::uint32_t modulus[kBridgeLimbs];
#pragma unroll
  for (std::uint32_t limb = 0u; limb < kBridgeLimbs; ++limb)
    modulus[limb] = moduli[instance]._limbs[limb];
  if ((modulus[0] & 1u) == 0u ||
      (modulus[kBridgeLimbs - 1u] & 0x80000000u) == 0u) {
    results[instance] = 0u;
    atomicAdd(integrity_errors, 1u);
    return;
  }

  const std::uint32_t inverse =
      native_inverse<kBridgeLimbs>(modulus[0]);
  std::uint32_t power[kBridgeLimbs];
  native_montgomery_one<kBridgeLimbs>(power, modulus);

  constexpr std::uint32_t kExponentBits = kBits - 1u;
  std::uint32_t position = kExponentBits;
  const std::uint32_t leading = position % kNativeWindowBits;
  position -= leading == 0u ? kNativeWindowBits : leading;
  std::uint32_t window =
      native_exponent_window_from_modulus(modulus, position);
#pragma nounroll
  for (std::uint32_t twice = 0u; twice < window; ++twice)
    native_double_modulo<kBridgeLimbs>(power, modulus);

  while (position != 0u) {
#pragma unroll
    for (std::uint32_t square = 0u; square < kNativeWindowBits; ++square) {
      native_mont_mul<kBridgeLimbs>(
          power, power, power, modulus, inverse);
    }
    position -= kNativeWindowBits;
    window = native_exponent_window_from_modulus(modulus, position);
#pragma nounroll
    for (std::uint32_t twice = 0u; twice < window; ++twice)
      native_double_modulo<kBridgeLimbs>(power, modulus);
  }

  results[instance] =
      native_expected_montgomery_residue<kBridgeLimbs>(power, modulus)
          ? 1u : 0u;
}

__global__ void cgbn_tpi8_binary_euler_kernel(
    cgbn_mem_t<kBits>* moduli,
    unsigned char* results,
    std::uint32_t count) {
  using context = cgbn_context_t<kBridgeTpi, CgbnParameters>;
  using env_type = cgbn_env_t<context, kBits>;
  using bn = typename env_type::cgbn_t;

  const std::uint32_t global_thread =
      blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t instance = global_thread / kBridgeTpi;
  if (instance >= count)
    return;
  context cgbn_context(cgbn_no_checks, nullptr, instance);
  env_type env(cgbn_context);
  bn modulus;
  bn exponent;
  bn power;
  cgbn_load(env, modulus, moduli + instance);
  cgbn_sub_ui32(env, exponent, modulus, 1u);
  cgbn_shift_right(env, exponent, exponent, 1u);
  const std::uint32_t inverse = -cgbn_binary_inverse_ui32(
      env, cgbn_get_ui32(env, modulus));
  cgbn_negate(env, power, modulus);
  const std::int32_t leading = static_cast<std::int32_t>(
      kBits - cgbn_clz(env, exponent) - 1u);
  for (std::int32_t bit = leading; bit >= 0; --bit) {
    cgbn_mont_sqr(env, power, power, modulus, inverse);
    if (cgbn_extract_bits_ui32(
            env, exponent, static_cast<std::uint32_t>(bit), 1u) != 0u)
      double_modulo(env, power, modulus);
  }
  cgbn_mont2bn(env, power, power, modulus, inverse);
  const bool probable = passes_euler_jacobi(env, power, modulus);
  if ((global_thread % kBridgeTpi) == 0u)
    results[instance] = probable ? 1u : 0u;
}

void host_mont_mul(
    std::uint32_t* output,
    const std::uint32_t* left,
    const std::uint32_t* right,
    const std::uint32_t* modulus,
    std::uint32_t inverse) {
  std::uint32_t temporary[kBridgeLimbs + 1u]{};
  for (std::uint32_t outer = 0u; outer < kBridgeLimbs; ++outer) {
    std::uint64_t product =
        static_cast<std::uint64_t>(left[outer]) * right[0] + temporary[0];
    temporary[0] = static_cast<std::uint32_t>(product);
    std::uint64_t carry = product >> 32u;
    for (std::uint32_t limb = 1u; limb < kBridgeLimbs; ++limb) {
      product = static_cast<std::uint64_t>(left[outer]) * right[limb] +
                temporary[limb] + carry;
      temporary[limb] = static_cast<std::uint32_t>(product);
      carry = product >> 32u;
    }
    temporary[kBridgeLimbs] = static_cast<std::uint32_t>(
        temporary[kBridgeLimbs] + carry);
    const std::uint32_t reduction = temporary[0] * inverse;
    product = static_cast<std::uint64_t>(reduction) * modulus[0] +
              temporary[0];
    carry = product >> 32u;
    for (std::uint32_t limb = 1u; limb < kBridgeLimbs; ++limb) {
      product = static_cast<std::uint64_t>(reduction) * modulus[limb] +
                temporary[limb] + carry;
      temporary[limb - 1u] = static_cast<std::uint32_t>(product);
      carry = product >> 32u;
    }
    product = static_cast<std::uint64_t>(temporary[kBridgeLimbs]) + carry;
    temporary[kBridgeLimbs - 1u] = static_cast<std::uint32_t>(product);
    temporary[kBridgeLimbs] = static_cast<std::uint32_t>(product >> 32u);
  }
  std::uint32_t reduced[kBridgeLimbs];
  std::uint64_t borrow = 0u;
  for (std::uint32_t limb = 0u; limb < kBridgeLimbs; ++limb) {
    const std::uint64_t subtrahend =
        static_cast<std::uint64_t>(modulus[limb]) + borrow;
    reduced[limb] = static_cast<std::uint32_t>(
        static_cast<std::uint64_t>(temporary[limb]) - subtrahend);
    borrow = static_cast<std::uint64_t>(temporary[limb]) < subtrahend
                 ? 1u : 0u;
  }
  const bool use_reduced = temporary[kBridgeLimbs] != 0u || borrow == 0u;
  for (std::uint32_t limb = 0u; limb < kBridgeLimbs; ++limb)
    output[limb] = use_reduced ? reduced[limb] : temporary[limb];
}

void host_double_modulo(
    std::uint32_t* value, const std::uint32_t* modulus) {
  std::uint64_t carry = 0u;
  for (std::uint32_t limb = 0u; limb < kBridgeLimbs; ++limb) {
    const std::uint64_t doubled =
        (static_cast<std::uint64_t>(value[limb]) << 1u) | carry;
    value[limb] = static_cast<std::uint32_t>(doubled);
    carry = doubled >> 32u;
  }
  int comparison = 0;
  for (std::int32_t limb = static_cast<std::int32_t>(kBridgeLimbs) - 1;
       limb >= 0 && comparison == 0; --limb) {
    comparison = value[limb] > modulus[limb]
                     ? 1
                     : (value[limb] < modulus[limb] ? -1 : 0);
  }
  if (carry == 0u && comparison < 0)
    return;
  std::uint64_t borrow = 0u;
  for (std::uint32_t limb = 0u; limb < kBridgeLimbs; ++limb) {
    const std::uint64_t subtrahend =
        static_cast<std::uint64_t>(modulus[limb]) + borrow;
    const std::uint32_t original = value[limb];
    value[limb] = static_cast<std::uint32_t>(
        static_cast<std::uint64_t>(original) - subtrahend);
    borrow = static_cast<std::uint64_t>(original) < subtrahend ? 1u : 0u;
  }
}

bool host_expected_montgomery_residue(
    const std::uint32_t* value, const std::uint32_t* modulus) {
  const bool positive =
      (modulus[0] & 7u) == 1u || (modulus[0] & 7u) == 7u;
  std::uint64_t one_carry = 1u;
  std::uint64_t minus_borrow = 0u;
  for (std::uint32_t limb = 0u; limb < kBridgeLimbs; ++limb) {
    const std::uint64_t one_sum =
        static_cast<std::uint32_t>(~modulus[limb]) + one_carry;
    const std::uint32_t one = static_cast<std::uint32_t>(one_sum);
    one_carry = one_sum >> 32u;
    std::uint32_t expected = one;
    if (!positive) {
      const std::uint64_t subtrahend =
          static_cast<std::uint64_t>(one) + minus_borrow;
      expected = static_cast<std::uint32_t>(
          static_cast<std::uint64_t>(modulus[limb]) - subtrahend);
      minus_borrow =
          static_cast<std::uint64_t>(modulus[limb]) < subtrahend ? 1u : 0u;
    }
    if (value[limb] != expected)
      return false;
  }
  return true;
}

bool host_native_euler(const cgbn_mem_t<kBits>& input) {
  std::uint32_t modulus[kBridgeLimbs];
  std::uint32_t power[kBridgeLimbs];
  std::uint64_t carry = 1u;
  for (std::uint32_t limb = 0u; limb < kBridgeLimbs; ++limb) {
    modulus[limb] = input._limbs[limb];
    const std::uint64_t sum =
        static_cast<std::uint32_t>(~modulus[limb]) + carry;
    power[limb] = static_cast<std::uint32_t>(sum);
    carry = sum >> 32u;
  }
  require((modulus[0] & 1u) != 0u &&
              (modulus[kBridgeLimbs - 1u] & 0x80000000u) != 0u,
          "host native bridge received a non-S512 modulus");
  const std::uint32_t inverse =
      native_inverse<kBridgeLimbs>(modulus[0]);
  for (std::int32_t bit = static_cast<std::int32_t>(kBits) - 2;
       bit >= 0; --bit) {
    host_mont_mul(power, power, power, modulus, inverse);
    const std::uint32_t source_bit = static_cast<std::uint32_t>(bit) + 1u;
    if (((modulus[source_bit >> 5u] >> (source_bit & 31u)) & 1u) != 0u)
      host_double_modulo(power, modulus);
  }
  return host_expected_montgomery_residue(power, modulus);
}

bool gmp_euler(const cgbn_mem_t<kBits>& input) {
  mpz_t modulus;
  mpz_t exponent;
  mpz_t residue;
  mpz_inits(modulus, exponent, residue, nullptr);
  mpz_import(modulus, kBridgeLimbs, -1, sizeof(std::uint32_t), 0, 0,
             input._limbs);
  mpz_sub_ui(exponent, modulus, 1u);
  mpz_fdiv_q_2exp(exponent, exponent, 1u);
  mpz_set_ui(residue, 2u);
  mpz_powm(residue, residue, exponent, modulus);
  const unsigned modulo_eight = mpz_fdiv_ui(modulus, 8u);
  bool probable = false;
  if (modulo_eight == 1u || modulo_eight == 7u) {
    probable = mpz_cmp_ui(residue, 1u) == 0;
  } else {
    mpz_sub_ui(exponent, modulus, 1u);
    probable = mpz_cmp(residue, exponent) == 0;
  }
  mpz_clears(modulus, exponent, residue, nullptr);
  return probable;
}

bool has_flag(int argc, char** argv, const char* name) {
  for (int index = 1; index < argc; ++index)
    if (std::strcmp(argv[index], name) == 0)
      return true;
  return false;
}

std::uint64_t optional_u64(
    int argc, char** argv, const char* name, std::uint64_t fallback,
    std::uint64_t minimum, std::uint64_t maximum) {
  const char* value = argument(argc, argv, name);
  return value == nullptr ? fallback
                          : parse_u64(value, name, minimum, maximum);
}

int run_host_emulation(const Corpus& corpus, std::uint64_t requested) {
  std::vector<std::size_t> selected;
  selected.reserve(static_cast<std::size_t>(requested));
  bool want_positive = true;
  while (selected.size() < requested) {
    bool appended = false;
    for (std::size_t index = 0u; index < corpus.expected.size(); ++index) {
      if ((corpus.expected[index] != 0u) != want_positive ||
          std::find(selected.begin(), selected.end(), index) != selected.end())
        continue;
      selected.push_back(index);
      appended = true;
      break;
    }
    if (!appended)
      want_positive = !want_positive;
    else
      want_positive = !want_positive;
  }

  const auto started = std::chrono::steady_clock::now();
  std::uint64_t positives = 0u;
  for (const std::size_t index : selected) {
    const bool gmp = gmp_euler(corpus.moduli[index]);
    const bool native = host_native_euler(corpus.moduli[index]);
    require(gmp == (corpus.expected[index] != 0u),
            "live GMP oracle differs from frozen fixture");
    require(native == gmp,
            "host CIOS Euler emulation differs from live GMP");
    positives += native ? 1u : 0u;
  }
  const double seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - started).count();
  std::cout << std::fixed << std::setprecision(6)
            << "E03D_MR_BLACKWELL_BRIDGE status=HOST_EMULATED_EXACT_PASS"
            << " tested=" << selected.size()
            << " positives=" << positives
            << " seconds=" << seconds
            << " bits=768 exponent=binary predicate=euler_jacobi"
            << " gpu_claim=0 executor_claim=0 miner_e2e_claim=0\n";
  return 0;
}

enum class BridgeBackend { Cgbn, Native, NativeWindowed };

struct BridgeRun {
  double gpu_ms = 0.0;
  double wall_ms = 0.0;
  std::uint64_t digest = UINT64_C(1469598103934665603);
  std::uint64_t passes = 0u;
  std::uint64_t mismatches = 0u;
  std::uint32_t integrity_errors = 0u;
};

BridgeRun run_bridge_backend(
    BridgeBackend backend,
    std::uint64_t repeats,
    cgbn_mem_t<kBits>* device_moduli,
    unsigned char* device_results,
    std::uint32_t* device_integrity,
    const Corpus& corpus) {
  cuda_require(cudaMemset(device_results, 0xff, kTargets),
               "cudaMemset bridge results");
  cuda_require(cudaMemset(device_integrity, 0, sizeof(std::uint32_t)),
               "cudaMemset bridge integrity");
  CudaEvent start;
  CudaEvent stop;
  cuda_require(cudaEventRecord(start.value), "cudaEventRecord bridge start");
  const auto wall_begin = std::chrono::steady_clock::now();
  for (std::uint64_t repeat = 0u; repeat < repeats; ++repeat) {
    if (backend == BridgeBackend::Native ||
        backend == BridgeBackend::NativeWindowed) {
      constexpr std::uint32_t blocks =
          (kTargets + kBlockThreads - 1u) / kBlockThreads;
      if (backend == BridgeBackend::NativeWindowed) {
        native_cios_windowed_euler_kernel<<<blocks, kBlockThreads>>>(
            device_moduli, device_results,
            static_cast<std::uint32_t>(kTargets), device_integrity);
      } else {
        native_cios_euler_kernel<<<blocks, kBlockThreads>>>(
            device_moduli, device_results,
            static_cast<std::uint32_t>(kTargets), device_integrity);
      }
    } else {
      constexpr std::uint32_t instances_per_block =
          kBlockThreads / kBridgeTpi;
      constexpr std::uint32_t blocks =
          (kTargets + instances_per_block - 1u) / instances_per_block;
      cgbn_tpi8_binary_euler_kernel<<<blocks, kBlockThreads>>>(
          device_moduli, device_results,
          static_cast<std::uint32_t>(kTargets));
    }
  }
  cuda_require(cudaGetLastError(), "bridge kernel launch");
  cuda_require(cudaEventRecord(stop.value), "cudaEventRecord bridge stop");
  cuda_require(cudaEventSynchronize(stop.value),
               "cudaEventSynchronize bridge stop");
  const auto wall_end = std::chrono::steady_clock::now();
  float elapsed_ms = 0.0f;
  cuda_require(cudaEventElapsedTime(&elapsed_ms, start.value, stop.value),
               "cudaEventElapsedTime bridge");
  std::vector<unsigned char> results(kTargets);
  cuda_require(cudaMemcpy(results.data(), device_results, results.size(),
                          cudaMemcpyDeviceToHost),
               "cudaMemcpy bridge results D2H");
  BridgeRun run{};
  run.gpu_ms = elapsed_ms;
  run.wall_ms = std::chrono::duration<double, std::milli>(
      wall_end - wall_begin).count();
  cuda_require(cudaMemcpy(&run.integrity_errors, device_integrity,
                          sizeof(run.integrity_errors), cudaMemcpyDeviceToHost),
               "cudaMemcpy bridge integrity D2H");
  for (std::size_t index = 0u; index < results.size(); ++index) {
    run.mismatches +=
        results[index] <= 1u && results[index] == corpus.expected[index]
            ? 0u : 1u;
    run.passes += results[index] == 1u ? 1u : 0u;
    run.digest ^= results[index];
    run.digest *= UINT64_C(1099511628211);
  }
  return run;
}

int bridge_main(int argc, char** argv) {
  try {
    const char* fixture_path = argument(argc, argv, "--fixture");
    const char* expected_fixture = argument(
        argc, argv, "--expected-fixture-sha256");
    require(fixture_path != nullptr && expected_fixture != nullptr,
            "usage: bridge --fixture FILE --expected-fixture-sha256 HEX "
            "[--expected-uuid UUID] [--target-ms N] [--emulate-only] "
            "[--emulate-count N]");
    require(lower_hex(expected_fixture) == kFixtureSha256,
            "caller fixture SHA differs from compiled authority");
    const std::vector<unsigned char> fixture = read_fixture(fixture_path);
    require(sha256_hex(fixture) == kFixtureSha256,
            "bridge fixture SHA mismatch");
    const Corpus corpus = parse_corpus(fixture);
    const std::uint64_t emulate_count = optional_u64(
        argc, argv, "--emulate-count", 64u, 2u, kTargets);
    if (has_flag(argc, argv, "--emulate-only"))
      return run_host_emulation(corpus, emulate_count);

    int device_count = 0;
    const cudaError_t device_status = cudaGetDeviceCount(&device_count);
    if (device_status != cudaSuccess || device_count == 0) {
      (void)cudaGetLastError();
      return run_host_emulation(corpus, emulate_count);
    }
    require(device_count == 1,
            "bridge requires exactly one visible CUDA device");
    cudaDeviceProp properties{};
    cuda_require(cudaGetDeviceProperties(&properties, 0),
                 "cudaGetDeviceProperties bridge");
    const char* expected_uuid_arg = argument(argc, argv, "--expected-uuid");
    require(expected_uuid_arg != nullptr,
            "GPU bridge requires --expected-uuid");
    const std::string observed_uuid = device_uuid_hex(properties.uuid);
    require(observed_uuid == normalize_uuid(expected_uuid_arg),
            "bridge UUID mismatch");

    DeviceAllocation<cgbn_mem_t<kBits>> device_moduli(kTargets);
    DeviceAllocation<unsigned char> device_results(kTargets);
    DeviceAllocation<std::uint32_t> device_integrity(1u);
    cuda_require(cudaMemcpy(
                     device_moduli.pointer, corpus.moduli.data(),
                     corpus.moduli.size() * sizeof(corpus.moduli.front()),
                     cudaMemcpyHostToDevice),
                 "cudaMemcpy bridge moduli H2D");

    if (has_flag(argc, argv, "--windowed-only")) {
      const BridgeRun warm = run_bridge_backend(
          BridgeBackend::NativeWindowed, 1u, device_moduli.pointer,
          device_results.pointer, device_integrity.pointer, corpus);
      require(warm.mismatches == 0u && warm.integrity_errors == 0u &&
                  warm.passes == 104u,
              "native CIOS windowed warmup failed the exact corpus");
      const std::uint64_t target_ms = optional_u64(
          argc, argv, "--target-ms", 2000u, 100u, 20000u);
      const std::uint64_t repeats = std::max<std::uint64_t>(
          1u, std::min<std::uint64_t>(8192u,
              static_cast<std::uint64_t>(target_ms / warm.gpu_ms)));
      const BridgeRun measured = run_bridge_backend(
          BridgeBackend::NativeWindowed, repeats, device_moduli.pointer,
          device_results.pointer, device_integrity.pointer, corpus);
      require(measured.mismatches == 0u &&
                  measured.integrity_errors == 0u &&
                  measured.passes == 104u,
              "native CIOS windowed measurement failed the exact corpus");
      cudaFuncAttributes attributes{};
      cuda_require(cudaFuncGetAttributes(
                       &attributes, native_cios_windowed_euler_kernel),
                   "cudaFuncGetAttributes native windowed bridge");
      const double per_second =
          static_cast<double>(kTargets * repeats) /
          (measured.gpu_ms / 1000.0);
      std::cout << std::fixed << std::setprecision(6)
                << "E03D_MR_BLACKWELL_WINDOWED status=EXACT_PASS"
                << " cc=" << properties.major << properties.minor
                << " device_uuid=" << canonical_uuid(observed_uuid)
                << " fixture_sha256=" << kFixtureSha256
                << " bits=768 predicate=euler_jacobi exponent=w5_small_power"
                << " per_second=" << per_second
                << " registers=" << attributes.numRegs
                << " local_bytes=" << attributes.localSizeBytes
                << " mismatches=" << measured.mismatches
                << " integrity_errors=" << measured.integrity_errors
                << " fallback_exact=1 local_arithmetic_claim=1"
                << " executor_claim=0 miner_e2e_claim=0\n";
      return 0;
    }

    const BridgeRun cgbn_warm = run_bridge_backend(
        BridgeBackend::Cgbn, 1u, device_moduli.pointer,
        device_results.pointer, device_integrity.pointer, corpus);
    require(cgbn_warm.mismatches == 0u && cgbn_warm.passes == 104u,
            "CGBN fallback failed the exact corpus");

    bool native_selected = properties.major == 8 && properties.minor == 6;
    BridgeRun native_warm{};
    if (native_selected) {
      native_warm = run_bridge_backend(
          BridgeBackend::Native, 1u, device_moduli.pointer,
          device_results.pointer, device_integrity.pointer, corpus);
      native_selected = native_warm.mismatches == 0u &&
                        native_warm.integrity_errors == 0u &&
                        native_warm.passes == 104u;
    }

    const std::uint64_t target_ms = optional_u64(
        argc, argv, "--target-ms", 2000u, 100u, 20000u);
    const std::uint64_t cgbn_repeats = std::max<std::uint64_t>(
        1u, std::min<std::uint64_t>(8192u,
            static_cast<std::uint64_t>(target_ms / cgbn_warm.gpu_ms)));
    const BridgeRun cgbn_measured = run_bridge_backend(
        BridgeBackend::Cgbn, cgbn_repeats, device_moduli.pointer,
        device_results.pointer, device_integrity.pointer, corpus);
    require(cgbn_measured.mismatches == 0u &&
                cgbn_measured.passes == 104u,
            "CGBN measured fallback mismatch");

    BridgeRun native_measured{};
    std::uint64_t native_repeats = 0u;
    if (native_selected) {
      native_repeats = std::max<std::uint64_t>(
          1u, std::min<std::uint64_t>(8192u,
              static_cast<std::uint64_t>(target_ms / native_warm.gpu_ms)));
      native_measured = run_bridge_backend(
          BridgeBackend::Native, native_repeats, device_moduli.pointer,
          device_results.pointer, device_integrity.pointer, corpus);
      native_selected = native_measured.mismatches == 0u &&
                        native_measured.integrity_errors == 0u &&
                        native_measured.passes == 104u;
    }

    cudaFuncAttributes native_attributes{};
    cudaFuncAttributes cgbn_attributes{};
    cuda_require(cudaFuncGetAttributes(
                     &native_attributes, native_cios_euler_kernel),
                 "cudaFuncGetAttributes native bridge");
    cuda_require(cudaFuncGetAttributes(
                     &cgbn_attributes, cgbn_tpi8_binary_euler_kernel),
                 "cudaFuncGetAttributes CGBN bridge");
    const double cgbn_per_second =
        static_cast<double>(kTargets * cgbn_repeats) /
        (cgbn_measured.gpu_ms / 1000.0);
    const double native_per_second = native_selected
        ? static_cast<double>(kTargets * native_repeats) /
              (native_measured.gpu_ms / 1000.0)
        : 0.0;
    std::cout << std::fixed << std::setprecision(6)
              << "E03D_MR_BLACKWELL_BRIDGE status="
              << (native_selected ? "NATIVE_EXACT_PASS" : "CGBN_FALLBACK")
              << " selected=" << (native_selected ? "native_cios" : "cgbn")
              << " cc=" << properties.major << properties.minor
              << " device_uuid=" << canonical_uuid(observed_uuid)
              << " fixture_sha256=" << kFixtureSha256
              << " bits=768 predicate=euler_jacobi exponent=binary"
              << " cgbn_tpi=8 cgbn_per_second=" << cgbn_per_second
              << " cgbn_registers=" << cgbn_attributes.numRegs
              << " cgbn_local_bytes=" << cgbn_attributes.localSizeBytes
              << " native_per_second=" << native_per_second
              << " native_registers=" << native_attributes.numRegs
              << " native_local_bytes=" << native_attributes.localSizeBytes
              << " native_mismatches="
              << (native_selected ? native_measured.mismatches
                                  : native_warm.mismatches)
              << " native_integrity_errors="
              << (native_selected ? native_measured.integrity_errors
                                  : native_warm.integrity_errors)
              << " fallback_exact=1 local_arithmetic_claim=1"
              << " executor_claim=0 miner_e2e_claim=0\n";
    return native_selected ? 0 : 3;
  } catch (const std::exception& error) {
    std::cerr << "E03D_MR_BLACKWELL_BRIDGE FAIL " << error.what() << '\n';
    return 1;
  }
}

}  // namespace

int main(int argc, char** argv) { return bridge_main(argc, argv); }

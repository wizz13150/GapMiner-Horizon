#include "Avx512Fermat.h"

#include <immintrin.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(GAPMINER_HAVE_INTEL_AMS30)
extern "C" void AMS52x30_diagonal_mb8(
    unsigned long long* output,
    const unsigned long long* input,
    const unsigned long long* modulus,
    const unsigned long long* k0);
#endif

#if defined(GAPMINER_AVX512_CLANG_COLUMN_VARIANT)
#define avx512_fermat_batch8 avx512_fermat_batch8_clang_column
#define avx512_euler_batch8 avx512_euler_batch8_clang_column
#define avx512_fermat_batch16 avx512_fermat_batch16_clang_column
#elif defined(GAPMINER_AVX512_CLANG_VARIANT)
#define avx512_fermat_batch8 avx512_fermat_batch8_clang
#define avx512_euler_batch8 avx512_euler_batch8_clang
#define avx512_fermat_batch16 avx512_fermat_batch16_clang
#endif

namespace gapcoin {
namespace prp {
namespace {

const std::uint64_t RADIX_MASK = (UINT64_C(1) << 52u) - 1u;
const unsigned MAX_LIMBS = 32u;
#if GMP_NUMB_BITS != 64 || GMP_NAIL_BITS != 0
const unsigned MAX_WORDS = 32u;
#endif
const unsigned MAX_EXPONENT_BITS = MAX_LIMBS * 52u + 1u;

struct alignas(64) BatchState {
  __m512i modulus[MAX_LIMBS];
  __m512i montgomery_one[MAX_LIMBS];
  __m512i montgomery_negative_one[MAX_LIMBS];
  __m512i n0_prime;
  std::uint64_t exponent_lane[MAX_LIMBS][AVX512_FERMAT_LANES];
  std::uint8_t positive_exponent_mask[MAX_EXPONENT_BITS];
  std::uint8_t negative_exponent_mask[MAX_EXPONENT_BITS];
  std::uint8_t negative_result_mask;
  unsigned limbs;
  unsigned exponent_bits;
};

inline __m512i mask52() {
  return _mm512_set1_epi64(
      static_cast<long long>(RADIX_MASK));
}

std::uint64_t inverse_mod_2_52(std::uint64_t odd) {
  std::uint64_t inverse = 1u;
  for (unsigned iteration = 0; iteration < 6u; ++iteration)
    inverse *= 2u - odd * inverse;
  return (0u - inverse) & RADIX_MASK;
}

template <unsigned FixedLimbs>
inline void conditional_subtract_impl(
    __m512i value[MAX_LIMBS + 1u],
    const __m512i modulus[MAX_LIMBS],
    unsigned runtime_limbs) {
  const unsigned limbs =
      FixedLimbs == 0u ? runtime_limbs : FixedLimbs;
  const __m512i one = _mm512_set1_epi64(1);
  const __m512i zero = _mm512_setzero_si512();
  const __m512i digit_mask = mask52();
  __m512i borrow = zero;
  __m512i difference[MAX_LIMBS];

  for (unsigned limb = 0; limb < limbs; ++limb) {
    const __m512i subtrahend =
        _mm512_add_epi64(modulus[limb], borrow);
    const __mmask8 borrow_mask =
        _mm512_cmplt_epu64_mask(value[limb], subtrahend);
    difference[limb] = _mm512_and_si512(
        _mm512_sub_epi64(value[limb], subtrahend),
        digit_mask);
    borrow = _mm512_maskz_mov_epi64(borrow_mask, one);
  }

  const __mmask8 high_nonzero =
      _mm512_cmpneq_epu64_mask(value[limbs], zero);
  const __mmask8 no_borrow =
      _mm512_cmpeq_epu64_mask(borrow, zero);
  const __mmask8 use_difference = high_nonzero | no_borrow;
  for (unsigned limb = 0; limb < limbs; ++limb)
    value[limb] = _mm512_mask_mov_epi64(
        value[limb], use_difference, difference[limb]);
  value[limbs] = zero;
}

inline void conditional_subtract(
    __m512i value[MAX_LIMBS + 1u],
    const __m512i modulus[MAX_LIMBS],
    unsigned limbs) {
  conditional_subtract_impl<0u>(value, modulus, limbs);
}

#ifdef GAPMINER_AVX512_GENERIC_SQUARE
void montgomery_multiply(
    __m512i output[MAX_LIMBS],
    const __m512i left[MAX_LIMBS],
    const __m512i right[MAX_LIMBS],
    const __m512i modulus[MAX_LIMBS],
    __m512i n0_prime,
    unsigned limbs) {
  const __m512i digit_mask = mask52();
  const __m512i zero = _mm512_setzero_si512();
  __m512i accumulator[MAX_LIMBS + 1u];
  for (unsigned limb = 0; limb <= limbs; ++limb)
    accumulator[limb] = zero;

  for (unsigned right_limb = 0;
       right_limb < limbs; ++right_limb) {
    __m512i carry = zero;
    for (unsigned left_limb = 0;
         left_limb < limbs; ++left_limb) {
      __m512i low = _mm512_add_epi64(
          accumulator[left_limb], carry);
      low = _mm512_madd52lo_epu64(
          low, left[left_limb], right[right_limb]);
      const __m512i high = _mm512_madd52hi_epu64(
          zero, left[left_limb], right[right_limb]);
      carry = _mm512_add_epi64(
          high, _mm512_srli_epi64(low, 52u));
      accumulator[left_limb] =
          _mm512_and_si512(low, digit_mask);
    }
    accumulator[limbs] =
        _mm512_add_epi64(accumulator[limbs], carry);

    const __m512i quotient = _mm512_and_si512(
        _mm512_madd52lo_epu64(
            zero, accumulator[0], n0_prime),
        digit_mask);
    carry = zero;
    for (unsigned limb = 0; limb < limbs; ++limb) {
      __m512i low =
          _mm512_add_epi64(accumulator[limb], carry);
      low = _mm512_madd52lo_epu64(
          low, quotient, modulus[limb]);
      const __m512i high = _mm512_madd52hi_epu64(
          zero, quotient, modulus[limb]);
      carry = _mm512_add_epi64(
          high, _mm512_srli_epi64(low, 52u));
      if (limb != 0u)
        accumulator[limb - 1u] =
            _mm512_and_si512(low, digit_mask);
    }
    const __m512i top =
        _mm512_add_epi64(accumulator[limbs], carry);
    accumulator[limbs - 1u] =
        _mm512_and_si512(top, digit_mask);
    accumulator[limbs] = _mm512_srli_epi64(top, 52u);
  }

  conditional_subtract(accumulator, modulus, limbs);
  for (unsigned limb = 0; limb < limbs; ++limb)
    output[limb] = accumulator[limb];
}
#endif

/*
 * Montgomery square specialized for radix 2^52.
 *
 * A generic x*x multiplication evaluates both x[i]*x[j] and
 * x[j]*x[i].  The Comba product below evaluates each cross product once
 * and doubles its 104-bit result before the usual Montgomery reduction.
 * Per lane, the unreduced columns stay below 2^59 for MAX_LIMBS=32, so
 * they can be accumulated exactly in the 64-bit IFMA lanes.
 */
template <unsigned FixedLimbs>
#if defined(__GNUC__)
__attribute__((noinline))
#endif
void montgomery_square_impl(
    __m512i output[MAX_LIMBS],
    const __m512i input[MAX_LIMBS],
    const __m512i modulus[MAX_LIMBS],
    __m512i n0_prime,
    unsigned runtime_limbs) {
  const unsigned limbs =
      FixedLimbs == 0u ? runtime_limbs : FixedLimbs;
  const __m512i digit_mask = mask52();
  const __m512i zero = _mm512_setzero_si512();
  __m512i product[2u * MAX_LIMBS + 1u];
  for (unsigned column = 0; column <= 2u * limbs; ++column)
    product[column] = zero;

  /*
   * Accumulate each off-diagonal product only once.  Doubling every
   * individual 104-bit product needs shifts, masks, and a low-to-high carry
   * for every pair.  Linearity lets us double the 2N accumulated columns
   * once instead, then add the square diagonal.
   */
  for (unsigned left = 0; left < limbs; ++left) {
    for (unsigned right = left + 1u;
         right < limbs; ++right) {
      const unsigned column = left + right;
      product[column] = _mm512_madd52lo_epu64(
          product[column], input[left], input[right]);
      product[column + 1u] = _mm512_madd52hi_epu64(
          product[column + 1u], input[left], input[right]);
    }
  }
  for (unsigned column = 0; column < 2u * limbs; ++column)
    product[column] =
        _mm512_add_epi64(product[column], product[column]);
  for (unsigned limb = 0; limb < limbs; ++limb) {
    product[2u * limb] = _mm512_madd52lo_epu64(
        product[2u * limb], input[limb], input[limb]);
    product[2u * limb + 1u] = _mm512_madd52hi_epu64(
        product[2u * limb + 1u], input[limb], input[limb]);
  }

  /*
   * Almost-Montgomery reduction on the product columns.  Adding the low and
   * high halves directly to adjacent columns exposes independent IFMA
   * chains; only the carry needed to form the next quotient is serialized.
   */
  for (unsigned offset = 0; offset < limbs; ++offset) {
    if (offset != 0u)
      product[offset] = _mm512_add_epi64(
          product[offset],
          _mm512_srli_epi64(product[offset - 1u], 52u));
    const __m512i quotient = _mm512_and_si512(
        _mm512_madd52lo_epu64(
            zero, product[offset], n0_prime),
        digit_mask);
    for (unsigned limb = 0; limb < limbs; ++limb) {
      product[offset + limb] = _mm512_madd52lo_epu64(
          product[offset + limb], quotient, modulus[limb]);
      product[offset + limb + 1u] =
          _mm512_madd52hi_epu64(
              product[offset + limb + 1u],
              quotient, modulus[limb]);
    }
  }

  __m512i reduced[MAX_LIMBS + 1u];
  __m512i carry =
      _mm512_srli_epi64(product[limbs - 1u], 52u);
  for (unsigned limb = 0; limb < limbs; ++limb) {
    const __m512i column =
        _mm512_add_epi64(product[limbs + limb], carry);
    reduced[limb] =
        _mm512_and_si512(column, digit_mask);
    carry = _mm512_srli_epi64(column, 52u);
  }
  reduced[limbs] = carry;
  conditional_subtract_impl<FixedLimbs>(
      reduced, modulus, limbs);
  for (unsigned limb = 0; limb < limbs; ++limb)
    output[limb] = reduced[limb];
}

/*
 * Column-fused variant used by the experimental Clang kernel.  A complete
 * 2N-column square keeps more vectors live than the architectural register
 * file can hold at the 25-limb geometry.  This schedule forms one square
 * column only when Montgomery reduction can consume it.  Earlier reduction
 * updates already present in product[column] are kept separate from the
 * cross-product accumulator, so only the square terms are doubled.
 */
template <unsigned FixedLimbs>
#if defined(__GNUC__)
__attribute__((noinline))
#endif
void montgomery_square_column_impl(
    __m512i output[MAX_LIMBS],
    const __m512i input[MAX_LIMBS],
    const __m512i modulus[MAX_LIMBS],
    __m512i n0_prime,
    unsigned runtime_limbs) {
  const unsigned limbs =
      FixedLimbs == 0u ? runtime_limbs : FixedLimbs;
  const __m512i digit_mask = mask52();
  const __m512i zero = _mm512_setzero_si512();
  __m512i product[2u * MAX_LIMBS + 1u];
  for (unsigned column = 0; column <= 2u * limbs; ++column)
    product[column] = zero;

  __m512i reduced[MAX_LIMBS + 1u];
  for (unsigned column = 0; column < 2u * limbs; ++column) {
    __m512i cross = zero;

    const unsigned low_begin =
        column >= limbs ? column - limbs + 1u : 0u;
    const unsigned low_end =
        std::min<unsigned>(limbs, (column + 1u) / 2u);
    for (unsigned left = low_begin; left < low_end; ++left) {
      const unsigned right = column - left;
      cross = _mm512_madd52lo_epu64(
          cross, input[left], input[right]);
    }

    if (column != 0u) {
      const unsigned high_sum = column - 1u;
      const unsigned high_begin =
          high_sum >= limbs ? high_sum - limbs + 1u : 0u;
      const unsigned high_end =
          std::min<unsigned>(limbs, (high_sum + 1u) / 2u);
      for (unsigned left = high_begin;
           left < high_end; ++left) {
        const unsigned right = high_sum - left;
        cross = _mm512_madd52hi_epu64(
            cross, input[left], input[right]);
      }
    }

    __m512i value = _mm512_add_epi64(
        product[column], _mm512_add_epi64(cross, cross));
    if ((column & 1u) == 0u) {
      const unsigned diagonal = column / 2u;
      if (diagonal < limbs)
        value = _mm512_madd52lo_epu64(
            value, input[diagonal], input[diagonal]);
    } else {
      const unsigned diagonal = (column - 1u) / 2u;
      if (diagonal < limbs)
        value = _mm512_madd52hi_epu64(
            value, input[diagonal], input[diagonal]);
    }

    if (column != 0u)
      value = _mm512_add_epi64(
          value, _mm512_srli_epi64(product[column - 1u], 52u));
    product[column] = value;

    if (column < limbs) {
      const __m512i quotient = _mm512_and_si512(
          _mm512_madd52lo_epu64(
              zero, product[column], n0_prime),
          digit_mask);
      for (unsigned limb = 0; limb < limbs; ++limb) {
        product[column + limb] = _mm512_madd52lo_epu64(
            product[column + limb], quotient, modulus[limb]);
        product[column + limb + 1u] =
            _mm512_madd52hi_epu64(
                product[column + limb + 1u],
                quotient, modulus[limb]);
      }
    } else {
      reduced[column - limbs] =
          _mm512_and_si512(product[column], digit_mask);
    }
  }

  reduced[limbs] =
      _mm512_srli_epi64(product[2u * limbs - 1u], 52u);
  conditional_subtract_impl<FixedLimbs>(
      reduced, modulus, limbs);
  for (unsigned limb = 0; limb < limbs; ++limb)
    output[limb] = reduced[limb];
}

template <unsigned FixedLimbs>
#if defined(__GNUC__)
__attribute__((noinline))
#endif
void montgomery_square_pair_impl(
    __m512i output_a[MAX_LIMBS],
    const __m512i input_a[MAX_LIMBS],
    const __m512i modulus_a[MAX_LIMBS],
    __m512i n0_prime_a,
    __m512i output_b[MAX_LIMBS],
    const __m512i input_b[MAX_LIMBS],
    const __m512i modulus_b[MAX_LIMBS],
    __m512i n0_prime_b,
    unsigned runtime_limbs) {
  const unsigned limbs =
      FixedLimbs == 0u ? runtime_limbs : FixedLimbs;
  const __m512i digit_mask = mask52();
  const __m512i zero = _mm512_setzero_si512();
  __m512i product_a[2u * MAX_LIMBS + 1u];
  __m512i product_b[2u * MAX_LIMBS + 1u];
  for (unsigned column = 0; column <= 2u * limbs; ++column) {
    product_a[column] = zero;
    product_b[column] = zero;
  }

  for (unsigned left = 0; left < limbs; ++left) {
    for (unsigned right = left + 1u;
         right < limbs; ++right) {
      const unsigned column = left + right;
      product_a[column] = _mm512_madd52lo_epu64(
          product_a[column], input_a[left], input_a[right]);
      product_b[column] = _mm512_madd52lo_epu64(
          product_b[column], input_b[left], input_b[right]);
      product_a[column + 1u] = _mm512_madd52hi_epu64(
          product_a[column + 1u], input_a[left], input_a[right]);
      product_b[column + 1u] = _mm512_madd52hi_epu64(
          product_b[column + 1u], input_b[left], input_b[right]);
    }
  }

  for (unsigned column = 0; column < 2u * limbs; ++column) {
    product_a[column] =
        _mm512_add_epi64(product_a[column], product_a[column]);
    product_b[column] =
        _mm512_add_epi64(product_b[column], product_b[column]);
  }
  for (unsigned limb = 0; limb < limbs; ++limb) {
    product_a[2u * limb] = _mm512_madd52lo_epu64(
        product_a[2u * limb], input_a[limb], input_a[limb]);
    product_b[2u * limb] = _mm512_madd52lo_epu64(
        product_b[2u * limb], input_b[limb], input_b[limb]);
    product_a[2u * limb + 1u] = _mm512_madd52hi_epu64(
        product_a[2u * limb + 1u], input_a[limb], input_a[limb]);
    product_b[2u * limb + 1u] = _mm512_madd52hi_epu64(
        product_b[2u * limb + 1u], input_b[limb], input_b[limb]);
  }

  for (unsigned offset = 0; offset < limbs; ++offset) {
    if (offset != 0u) {
      product_a[offset] = _mm512_add_epi64(
          product_a[offset],
          _mm512_srli_epi64(product_a[offset - 1u], 52u));
      product_b[offset] = _mm512_add_epi64(
          product_b[offset],
          _mm512_srli_epi64(product_b[offset - 1u], 52u));
    }
    const __m512i quotient_a = _mm512_and_si512(
        _mm512_madd52lo_epu64(
            zero, product_a[offset], n0_prime_a),
        digit_mask);
    const __m512i quotient_b = _mm512_and_si512(
        _mm512_madd52lo_epu64(
            zero, product_b[offset], n0_prime_b),
        digit_mask);
    for (unsigned limb = 0; limb < limbs; ++limb) {
      product_a[offset + limb] = _mm512_madd52lo_epu64(
          product_a[offset + limb], quotient_a, modulus_a[limb]);
      product_b[offset + limb] = _mm512_madd52lo_epu64(
          product_b[offset + limb], quotient_b, modulus_b[limb]);
      product_a[offset + limb + 1u] =
          _mm512_madd52hi_epu64(
              product_a[offset + limb + 1u],
              quotient_a, modulus_a[limb]);
      product_b[offset + limb + 1u] =
          _mm512_madd52hi_epu64(
              product_b[offset + limb + 1u],
              quotient_b, modulus_b[limb]);
    }
  }

  __m512i reduced_a[MAX_LIMBS + 1u];
  __m512i reduced_b[MAX_LIMBS + 1u];
  __m512i carry_a =
      _mm512_srli_epi64(product_a[limbs - 1u], 52u);
  __m512i carry_b =
      _mm512_srli_epi64(product_b[limbs - 1u], 52u);
  for (unsigned limb = 0; limb < limbs; ++limb) {
    const __m512i column_a =
        _mm512_add_epi64(product_a[limbs + limb], carry_a);
    const __m512i column_b =
        _mm512_add_epi64(product_b[limbs + limb], carry_b);
    reduced_a[limb] =
        _mm512_and_si512(column_a, digit_mask);
    reduced_b[limb] =
        _mm512_and_si512(column_b, digit_mask);
    carry_a = _mm512_srli_epi64(column_a, 52u);
    carry_b = _mm512_srli_epi64(column_b, 52u);
  }
  reduced_a[limbs] = carry_a;
  reduced_b[limbs] = carry_b;
  conditional_subtract_impl<FixedLimbs>(
      reduced_a, modulus_a, limbs);
  conditional_subtract_impl<FixedLimbs>(
      reduced_b, modulus_b, limbs);
  for (unsigned limb = 0; limb < limbs; ++limb) {
    output_a[limb] = reduced_a[limb];
    output_b[limb] = reduced_b[limb];
  }
}

void montgomery_square_pair(
    __m512i output_a[MAX_LIMBS],
    const __m512i input_a[MAX_LIMBS],
    const __m512i modulus_a[MAX_LIMBS],
    __m512i n0_prime_a,
    __m512i output_b[MAX_LIMBS],
    const __m512i input_b[MAX_LIMBS],
    const __m512i modulus_b[MAX_LIMBS],
    __m512i n0_prime_b,
    unsigned limbs) {
  switch (limbs) {
    case 8u:
      montgomery_square_pair_impl<8u>(
          output_a, input_a, modulus_a, n0_prime_a,
          output_b, input_b, modulus_b, n0_prime_b, limbs);
      return;
    case 15u:
      montgomery_square_pair_impl<15u>(
          output_a, input_a, modulus_a, n0_prime_a,
          output_b, input_b, modulus_b, n0_prime_b, limbs);
      return;
    case 25u:
      montgomery_square_pair_impl<25u>(
          output_a, input_a, modulus_a, n0_prime_a,
          output_b, input_b, modulus_b, n0_prime_b, limbs);
      return;
    default:
      montgomery_square_pair_impl<0u>(
          output_a, input_a, modulus_a, n0_prime_a,
          output_b, input_b, modulus_b, n0_prime_b, limbs);
      return;
  }
}

template <unsigned FixedLimbs>
#if defined(__GNUC__)
__attribute__((noinline))
#endif
void modular_double_impl(
    __m512i output[MAX_LIMBS],
    const __m512i input[MAX_LIMBS],
    const __m512i modulus[MAX_LIMBS],
    unsigned runtime_limbs) {
  const unsigned limbs =
      FixedLimbs == 0u ? runtime_limbs : FixedLimbs;
  const __m512i digit_mask = mask52();
  __m512i value[MAX_LIMBS + 1u];
  __m512i carry = _mm512_setzero_si512();
  for (unsigned limb = 0; limb < limbs; ++limb) {
    const __m512i digit = input[limb];
    value[limb] = _mm512_and_si512(
        _mm512_or_si512(
            _mm512_slli_epi64(digit, 1u), carry),
        digit_mask);
    carry = _mm512_srli_epi64(digit, 51u);
  }
  value[limbs] = carry;
  conditional_subtract_impl<FixedLimbs>(
      value, modulus, limbs);
  for (unsigned limb = 0; limb < limbs; ++limb)
    output[limb] = value[limb];
}

void modular_double(
    __m512i output[MAX_LIMBS],
    const __m512i input[MAX_LIMBS],
    const __m512i modulus[MAX_LIMBS],
    unsigned limbs) {
  switch (limbs) {
    case 8u:
      modular_double_impl<8u>(
          output, input, modulus, limbs);
      return;
    case 15u:
      modular_double_impl<15u>(
          output, input, modulus, limbs);
      return;
    case 25u:
      modular_double_impl<25u>(
          output, input, modulus, limbs);
      return;
    case 30u:
      modular_double_impl<30u>(
          output, input, modulus, limbs);
      return;
    default:
      modular_double_impl<0u>(
          output, input, modulus, limbs);
      return;
  }
}

#ifdef GAPMINER_AVX512_NAF_EXPONENT
void modular_half(
    __m512i output[MAX_LIMBS],
    const __m512i input[MAX_LIMBS],
    const __m512i modulus[MAX_LIMBS],
    unsigned limbs) {
  const __m512i digit_mask = mask52();
  const __m512i zero = _mm512_setzero_si512();
  const __m512i one = _mm512_set1_epi64(1);
  const __mmask8 odd_mask = _mm512_test_epi64_mask(
      input[0], one);
  __m512i value[MAX_LIMBS + 1u];
  __m512i carry = zero;
  for (unsigned limb = 0; limb < limbs; ++limb) {
    const __m512i addend = _mm512_maskz_mov_epi64(
        odd_mask, modulus[limb]);
    const __m512i sum = _mm512_add_epi64(
        _mm512_add_epi64(input[limb], addend), carry);
    value[limb] = _mm512_and_si512(sum, digit_mask);
    carry = _mm512_srli_epi64(sum, 52u);
  }
  value[limbs] = carry;

  for (unsigned limb = 0; limb < limbs; ++limb) {
    output[limb] = _mm512_or_si512(
        _mm512_srli_epi64(value[limb], 1u),
        _mm512_slli_epi64(
            _mm512_and_si512(value[limb + 1u], one),
            51u));
  }
}
#endif

unsigned positive_bit_length(mpz_srcptr input) {
  return static_cast<unsigned>(mpz_sizeinbase(input, 2u));
}

void export_radix_52(
    mpz_srcptr input,
    std::uint64_t* output,
    unsigned limbs) {
#if GMP_NUMB_BITS == 64 && GMP_NAIL_BITS == 0
  /*
   * GMP already stores positive integers as little-endian 64-bit limbs on
   * our supported x86-64 builds. Reading those documented limbs directly
   * avoids mpz_export's format conversion and temporary 2 KiB zero-fill for
   * every eight-lane PRP batch.
   */
  const std::size_t word_count = mpz_size(input);
  const mp_limb_t* words = mpz_limbs_read(input);
  for (unsigned limb = 0; limb < limbs; ++limb) {
    const unsigned bit = limb * 52u;
    const unsigned word = bit / 64u;
    const unsigned shift = bit & 63u;
    std::uint64_t digit =
        word < word_count
            ? static_cast<std::uint64_t>(words[word]) >> shift
            : 0u;
    if (shift > 12u && word + 1u < word_count)
      digit |=
          static_cast<std::uint64_t>(words[word + 1u])
          << (64u - shift);
    output[limb] = digit & RADIX_MASK;
  }
#else
  std::uint64_t words[MAX_WORDS];
  std::memset(words, 0, sizeof(words));
  std::size_t written = 0;
  mpz_export(words, &written, -1, sizeof(std::uint64_t),
             0, 0, input);

  for (unsigned limb = 0; limb < limbs; ++limb) {
    const unsigned bit = limb * 52u;
    const unsigned word = bit / 64u;
    const unsigned shift = bit & 63u;
    std::uint64_t digit =
        word < MAX_WORDS ? words[word] >> shift : 0u;
    if (shift > 12u && word + 1u < MAX_WORDS)
      digit |= words[word + 1u] << (64u - shift);
    output[limb] = digit & RADIX_MASK;
  }
#endif
}

bool prepare_batch(
    const mpz_srcptr input[AVX512_FERMAT_LANES],
    BatchState* state,
    unsigned minimum_limbs = 0u,
    bool euler_jacobi = false) {
  state->exponent_bits = 0u;
  state->negative_result_mask = 0u;
  std::memset(state->exponent_lane, 0,
              sizeof(state->exponent_lane));
#ifdef GAPMINER_AVX512_NAF_EXPONENT
  std::memset(state->positive_exponent_mask, 0,
              sizeof(state->positive_exponent_mask));
  std::memset(state->negative_exponent_mask, 0,
              sizeof(state->negative_exponent_mask));
#endif
  unsigned maximum_bits = 0u;
  unsigned bit_length[AVX512_FERMAT_LANES] = {};
  for (unsigned lane = 0;
       lane < AVX512_FERMAT_LANES; ++lane) {
    if (input[lane] == NULL ||
        mpz_even_p(input[lane]) ||
        mpz_cmp_ui(input[lane], 3u) < 0)
      return false;
    bit_length[lane] = positive_bit_length(input[lane]);
    maximum_bits =
        std::max<unsigned>(maximum_bits, bit_length[lane]);
  }
  state->limbs = (maximum_bits + 51u) / 52u;
  state->limbs = std::max<unsigned>(
      state->limbs, minimum_limbs);
  state->exponent_bits = maximum_bits;
  if (state->limbs == 0u || state->limbs > MAX_LIMBS)
    return false;

  alignas(64) std::uint64_t
      modulus_lane[MAX_LIMBS][AVX512_FERMAT_LANES] = {};
  alignas(64) std::uint64_t
      one_lane[MAX_LIMBS][AVX512_FERMAT_LANES] = {};
  alignas(64) std::uint64_t
      n0_prime_lane[AVX512_FERMAT_LANES] = {};
  unsigned remaining_doubles[AVX512_FERMAT_LANES] = {};
  unsigned maximum_remaining_doubles = 0u;
  for (unsigned lane = 0;
       lane < AVX512_FERMAT_LANES; ++lane) {
    std::uint64_t digits[MAX_LIMBS] = {};
    export_radix_52(input[lane], digits, state->limbs);
    for (unsigned limb = 0; limb < state->limbs; ++limb) {
      modulus_lane[limb][lane] = digits[limb];
      state->exponent_lane[limb][lane] = digits[limb];
    }
    state->exponent_lane[0][lane] -= 1u;
    if (euler_jacobi) {
      for (unsigned limb = 0; limb < state->limbs; ++limb) {
        const std::uint64_t high_bit =
            limb + 1u < state->limbs
                ? (state->exponent_lane[limb + 1u][lane] & 1u)
                : 0u;
        state->exponent_lane[limb][lane] =
            (state->exponent_lane[limb][lane] >> 1u) |
            (high_bit << 51u);
      }
      const unsigned modulus_mod_8 =
          static_cast<unsigned>(digits[0] & 7u);
      if (modulus_mod_8 == 3u || modulus_mod_8 == 5u)
        state->negative_result_mask |=
            static_cast<std::uint8_t>(1u << lane);
    }
    n0_prime_lane[lane] = inverse_mod_2_52(digits[0]);

    /*
     * Montgomery one is R mod n, R=2^(52*limbs).  Starting from 1 and
     * doubling 52*limbs times wastes hundreds of vector passes.  Instead,
     * build 2^k-n directly (k=bit_length(n)), then perform only the
     * 52*limbs-k remaining modular doublings.  The latter is at most 51.
     */
    const unsigned power_limb = bit_length[lane] / 52u;
    const unsigned power_shift = bit_length[lane] % 52u;
    std::uint64_t borrow = 0u;
    for (unsigned limb = 0; limb < state->limbs; ++limb) {
      const std::uint64_t power_digit =
          limb == power_limb && power_limb < state->limbs
              ? UINT64_C(1) << power_shift
              : 0u;
      const std::uint64_t subtrahend = digits[limb] + borrow;
      if (power_digit >= subtrahend) {
        one_lane[limb][lane] = power_digit - subtrahend;
        borrow = 0u;
      } else {
        one_lane[limb][lane] =
            (UINT64_C(1) << 52u) + power_digit - subtrahend;
        borrow = 1u;
      }
    }
    remaining_doubles[lane] =
        state->limbs * 52u - bit_length[lane];
    maximum_remaining_doubles = std::max<unsigned>(
        maximum_remaining_doubles, remaining_doubles[lane]);
  }

  for (unsigned limb = 0; limb < state->limbs; ++limb) {
    state->modulus[limb] =
        _mm512_load_si512(modulus_lane[limb]);
    state->montgomery_one[limb] =
        _mm512_load_si512(one_lane[limb]);
  }
  state->n0_prime = _mm512_load_si512(n0_prime_lane);

#ifdef GAPMINER_AVX512_NAF_EXPONENT
  /*
   * Width-2 non-adjacent form of n-1.  Left-to-right exponentiation can
   * apply a +1 digit with modular doubling and a -1 digit with modular
   * halving.  NAF lowers the density of non-zero digits from about 1/2 to
   * about 1/3 while preserving one square per exponent bit.
   */
  state->exponent_bits = 0u;
  const unsigned binary_bits = state->limbs * 52u;
  for (unsigned lane = 0;
       lane < AVX512_FERMAT_LANES; ++lane) {
    unsigned carry = 0u;
    for (unsigned bit = 0; bit < binary_bits; ++bit) {
      const unsigned limb = bit / 52u;
      const unsigned shift = bit % 52u;
      const unsigned current =
          static_cast<unsigned>(
              (state->exponent_lane[limb][lane] >> shift) & 1u);
      const unsigned next =
          bit + 1u < binary_bits
              ? static_cast<unsigned>(
                    (state->exponent_lane[(bit + 1u) / 52u][lane] >>
                     ((bit + 1u) % 52u)) &
                    1u)
              : 0u;
      const unsigned value = current + carry;
      if (value == 1u) {
        if (next != 0u) {
          state->negative_exponent_mask[bit] |=
              static_cast<std::uint8_t>(1u << lane);
          carry = 1u;
        } else {
          state->positive_exponent_mask[bit] |=
              static_cast<std::uint8_t>(1u << lane);
          carry = 0u;
        }
        state->exponent_bits =
            std::max<unsigned>(state->exponent_bits, bit + 1u);
      } else if (value == 2u) {
        carry = 1u;
      } else {
        carry = 0u;
      }
    }
    if (carry != 0u) {
      state->positive_exponent_mask[binary_bits] |=
          static_cast<std::uint8_t>(1u << lane);
      state->exponent_bits = std::max<unsigned>(
          state->exponent_bits, binary_bits + 1u);
    }
  }
#else
  state->exponent_bits =
      maximum_bits - (euler_jacobi ? 1u : 0u);
#endif

  __m512i doubled[MAX_LIMBS];
  for (unsigned step = 0;
       step < maximum_remaining_doubles; ++step) {
    modular_double(
        doubled, state->montgomery_one,
        state->modulus, state->limbs);
    std::uint8_t lane_mask = 0u;
    for (unsigned lane = 0;
         lane < AVX512_FERMAT_LANES; ++lane) {
      if (step < remaining_doubles[lane])
        lane_mask |= static_cast<std::uint8_t>(1u << lane);
    }
    for (unsigned limb = 0; limb < state->limbs; ++limb)
      state->montgomery_one[limb] = _mm512_mask_mov_epi64(
          state->montgomery_one[limb],
          static_cast<__mmask8>(lane_mask),
          doubled[limb]);
  }

  const __m512i digit_mask = mask52();
  const __m512i one = _mm512_set1_epi64(1);
  __m512i borrow = _mm512_setzero_si512();
  for (unsigned limb = 0; limb < state->limbs; ++limb) {
    const __m512i subtrahend =
        _mm512_add_epi64(state->montgomery_one[limb], borrow);
    const __mmask8 borrow_mask =
        _mm512_cmplt_epu64_mask(
            state->modulus[limb], subtrahend);
    state->montgomery_negative_one[limb] =
        _mm512_and_si512(
            _mm512_sub_epi64(
                state->modulus[limb], subtrahend),
            digit_mask);
    borrow = _mm512_maskz_mov_epi64(borrow_mask, one);
  }
  return true;
}

std::uint8_t compare_montgomery_result(
    const __m512i current[MAX_LIMBS],
    const BatchState& state,
    unsigned limbs) {
  __mmask8 result_mask = 0xffu;
  const __mmask8 negative_mask =
      static_cast<__mmask8>(state.negative_result_mask);
  for (unsigned limb = 0; limb < limbs; ++limb) {
    const __m512i expected = _mm512_mask_blend_epi64(
        negative_mask,
        state.montgomery_one[limb],
        state.montgomery_negative_one[limb]);
    result_mask &= _mm512_cmpeq_epi64_mask(
        current[limb], expected);
  }
  return static_cast<std::uint8_t>(result_mask);
}

template <unsigned FixedLimbs>
bool execute_prepared_batch(
    const BatchState& state,
    std::uint8_t* probable_prime_mask) {
  const unsigned limbs =
      FixedLimbs == 0u ? state.limbs : FixedLimbs;
  __m512i value_a[MAX_LIMBS];
  __m512i value_b[MAX_LIMBS];
  __m512i doubled[MAX_LIMBS];
#ifdef GAPMINER_AVX512_NAF_EXPONENT
  __m512i halved[MAX_LIMBS];
#endif
  for (unsigned limb = 0; limb < limbs; ++limb)
    value_a[limb] = state.montgomery_one[limb];
  __m512i* current = value_a;
  __m512i* next = value_b;

  for (int bit = static_cast<int>(state.exponent_bits) - 1;
       bit >= 0; --bit) {
#ifdef GAPMINER_AVX512_GENERIC_SQUARE
    montgomery_multiply(
        next, current, current, state.modulus,
        state.n0_prime, limbs);
#elif defined(GAPMINER_AVX512_COLUMN_SQUARE)
    montgomery_square_column_impl<FixedLimbs>(
        next, current, state.modulus,
        state.n0_prime, limbs);
#else
    montgomery_square_impl<FixedLimbs>(
        next, current, state.modulus,
        state.n0_prime, limbs);
#endif

#ifndef GAPMINER_AVX512_NAF_EXPONENT
    const unsigned exponent_limb =
        static_cast<unsigned>(bit) / 52u;
    const unsigned exponent_shift =
        static_cast<unsigned>(bit) % 52u;
    std::uint8_t lane_mask = 0u;
    for (unsigned lane = 0;
         lane < AVX512_FERMAT_LANES; ++lane) {
      if (((state.exponent_lane[exponent_limb][lane] >>
            exponent_shift) &
           1u) != 0u)
        lane_mask |=
            static_cast<std::uint8_t>(1u << lane);
    }
    if (lane_mask != 0u) {
      modular_double_impl<FixedLimbs>(
          doubled, next, state.modulus, limbs);
      for (unsigned limb = 0; limb < limbs; ++limb)
        next[limb] = _mm512_mask_mov_epi64(
            next[limb],
            static_cast<__mmask8>(lane_mask),
            doubled[limb]);
    }
#else
    const std::uint8_t positive_mask =
        state.positive_exponent_mask[bit];
    const std::uint8_t negative_mask =
        state.negative_exponent_mask[bit];
    if (positive_mask != 0u) {
      modular_double_impl<FixedLimbs>(
          doubled, next, state.modulus, limbs);
      for (unsigned limb = 0; limb < limbs; ++limb)
        next[limb] = _mm512_mask_mov_epi64(
            next[limb],
            static_cast<__mmask8>(positive_mask),
            doubled[limb]);
    }
    if (negative_mask != 0u) {
      modular_half(
          halved, next, state.modulus, limbs);
      for (unsigned limb = 0; limb < limbs; ++limb)
        next[limb] = _mm512_mask_mov_epi64(
            next[limb],
            static_cast<__mmask8>(negative_mask),
            halved[limb]);
    }
#endif
    std::swap(current, next);
  }

  *probable_prime_mask =
      compare_montgomery_result(current, state, limbs);
  return true;
}

#if defined(GAPMINER_HAVE_INTEL_AMS30) && \
    !defined(GAPMINER_AVX512_CLANG_VARIANT)
typedef void (*IntelAmsKernel)(
    unsigned long long*,
    const unsigned long long*,
    const unsigned long long*,
    const unsigned long long*);

template <unsigned FixedLimbs>
bool execute_prepared_batch_intel_ams(
    const BatchState& state,
    std::uint8_t* probable_prime_mask,
    IntelAmsKernel square_kernel) {
  const unsigned limbs = FixedLimbs;
  __m512i value_a[MAX_LIMBS] = {};
  __m512i value_b[MAX_LIMBS] = {};
  __m512i doubled[MAX_LIMBS];
  const __m512i zero = _mm512_setzero_si512();
  for (unsigned limb = 0; limb < limbs; ++limb)
    value_a[limb] = state.montgomery_one[limb];
  __m512i* current = value_a;
  __m512i* next = value_b;

  for (int bit = static_cast<int>(state.exponent_bits) - 1;
       bit >= 0; --bit) {
    square_kernel(
        reinterpret_cast<unsigned long long*>(next),
        reinterpret_cast<const unsigned long long*>(current),
        reinterpret_cast<const unsigned long long*>(state.modulus),
        reinterpret_cast<const unsigned long long*>(&state.n0_prime));

    /*
     * AMS is an almost-Montgomery square and may return a value in [0, 2n).
     * Keep the subsequent modular doubling on its canonical [0, n) input.
     */
    next[limbs] = zero;
    conditional_subtract_impl<FixedLimbs>(
        next, state.modulus, limbs);

    const unsigned exponent_limb =
        static_cast<unsigned>(bit) / 52u;
    const unsigned exponent_shift =
        static_cast<unsigned>(bit) % 52u;
    std::uint8_t lane_mask = 0u;
    for (unsigned lane = 0;
         lane < AVX512_FERMAT_LANES; ++lane) {
      if (((state.exponent_lane[exponent_limb][lane] >>
            exponent_shift) &
           1u) != 0u)
        lane_mask |=
            static_cast<std::uint8_t>(1u << lane);
    }
    if (lane_mask != 0u) {
      modular_double_impl<FixedLimbs>(
          doubled, next, state.modulus, limbs);
      for (unsigned limb = 0; limb < limbs; ++limb)
        next[limb] = _mm512_mask_mov_epi64(
            next[limb],
            static_cast<__mmask8>(lane_mask),
            doubled[limb]);
    }
    std::swap(current, next);
  }

  *probable_prime_mask =
      compare_montgomery_result(current, state, limbs);
  return true;
}
#endif

}  // namespace

bool avx512_fermat_batch8(
    const mpz_srcptr input[AVX512_FERMAT_LANES],
    std::uint8_t* probable_prime_mask) {
  if (probable_prime_mask == NULL)
    return false;
  BatchState state;
  if (!prepare_batch(input, &state))
    return false;
  switch (state.limbs) {
    case 8u:
      return execute_prepared_batch<8u>(
          state, probable_prime_mask);
    case 15u:
      return execute_prepared_batch<15u>(
          state, probable_prime_mask);
    case 25u:
      return execute_prepared_batch<25u>(
          state, probable_prime_mask);
    default:
      return execute_prepared_batch<0u>(
          state, probable_prime_mask);
  }
}

bool avx512_euler_batch8(
    const mpz_srcptr input[AVX512_FERMAT_LANES],
    std::uint8_t* probable_prime_mask) {
  if (probable_prime_mask == NULL)
    return false;
  BatchState state;
  if (!prepare_batch(input, &state, 0u, true))
    return false;
  switch (state.limbs) {
    case 8u:
      return execute_prepared_batch<8u>(
          state, probable_prime_mask);
    case 15u:
      return execute_prepared_batch<15u>(
          state, probable_prime_mask);
    case 25u:
      return execute_prepared_batch<25u>(
          state, probable_prime_mask);
    default:
      return execute_prepared_batch<0u>(
          state, probable_prime_mask);
  }
}

#if !defined(GAPMINER_AVX512_CLANG_VARIANT) && \
    !defined(GAPMINER_AVX512_CLANG_COLUMN_VARIANT)
bool avx512_fermat_batch8_intel_ams30(
    const mpz_srcptr input[AVX512_FERMAT_LANES],
    std::uint8_t* probable_prime_mask) {
#if defined(GAPMINER_HAVE_INTEL_AMS30)
  if (probable_prime_mask == NULL)
    return false;
  BatchState state;
  if (!prepare_batch(input, &state, 30u) ||
      state.limbs != 30u ||
      state.exponent_bits > 1560u)
    return false;
  return execute_prepared_batch_intel_ams<30u>(
      state, probable_prime_mask, AMS52x30_diagonal_mb8);
#else
  (void)input;
  (void)probable_prime_mask;
  return false;
#endif
}
#endif

bool avx512_fermat_batch16(
    const mpz_srcptr input[AVX512_FERMAT_PAIRED_LANES],
    std::uint16_t* probable_prime_mask) {
  if (probable_prime_mask == NULL)
    return false;
  BatchState state_a;
  BatchState state_b;
  if (!prepare_batch(input, &state_a) ||
      !prepare_batch(input + AVX512_FERMAT_LANES, &state_b))
    return false;

  if (state_a.limbs != state_b.limbs ||
      state_a.exponent_bits != state_b.exponent_bits) {
    std::uint8_t mask_a = 0u;
    std::uint8_t mask_b = 0u;
    if (!avx512_fermat_batch8(input, &mask_a) ||
        !avx512_fermat_batch8(
            input + AVX512_FERMAT_LANES, &mask_b))
      return false;
    *probable_prime_mask =
        static_cast<std::uint16_t>(mask_a) |
        (static_cast<std::uint16_t>(mask_b) << 8u);
    return true;
  }

  __m512i result_a[MAX_LIMBS];
  __m512i result_b[MAX_LIMBS];
  __m512i squared_a[MAX_LIMBS];
  __m512i squared_b[MAX_LIMBS];
  __m512i doubled_a[MAX_LIMBS];
  __m512i doubled_b[MAX_LIMBS];
  for (unsigned limb = 0; limb < state_a.limbs; ++limb) {
    result_a[limb] = state_a.montgomery_one[limb];
    result_b[limb] = state_b.montgomery_one[limb];
  }

  for (int bit = static_cast<int>(state_a.exponent_bits) - 1;
       bit >= 0; --bit) {
    montgomery_square_pair(
        squared_a, result_a, state_a.modulus, state_a.n0_prime,
        squared_b, result_b, state_b.modulus, state_b.n0_prime,
        state_a.limbs);
    for (unsigned limb = 0; limb < state_a.limbs; ++limb) {
      result_a[limb] = squared_a[limb];
      result_b[limb] = squared_b[limb];
    }

    const unsigned exponent_limb =
        static_cast<unsigned>(bit) / 52u;
    const unsigned exponent_shift =
        static_cast<unsigned>(bit) % 52u;
    std::uint8_t lane_mask_a = 0u;
    std::uint8_t lane_mask_b = 0u;
    for (unsigned lane = 0;
         lane < AVX512_FERMAT_LANES; ++lane) {
      if (((state_a.exponent_lane[exponent_limb][lane] >>
            exponent_shift) &
           1u) != 0u)
        lane_mask_a |=
            static_cast<std::uint8_t>(1u << lane);
      if (((state_b.exponent_lane[exponent_limb][lane] >>
            exponent_shift) &
           1u) != 0u)
        lane_mask_b |=
            static_cast<std::uint8_t>(1u << lane);
    }
    if (lane_mask_a != 0u) {
      modular_double(
          doubled_a, result_a,
          state_a.modulus, state_a.limbs);
      for (unsigned limb = 0; limb < state_a.limbs; ++limb)
        result_a[limb] = _mm512_mask_mov_epi64(
            result_a[limb],
            static_cast<__mmask8>(lane_mask_a),
            doubled_a[limb]);
    }
    if (lane_mask_b != 0u) {
      modular_double(
          doubled_b, result_b,
          state_b.modulus, state_b.limbs);
      for (unsigned limb = 0; limb < state_b.limbs; ++limb)
        result_b[limb] = _mm512_mask_mov_epi64(
            result_b[limb],
            static_cast<__mmask8>(lane_mask_b),
            doubled_b[limb]);
    }
  }

  alignas(64) std::uint64_t result_lane_a[AVX512_FERMAT_LANES];
  alignas(64) std::uint64_t result_lane_b[AVX512_FERMAT_LANES];
  alignas(64) std::uint64_t one_lane_a[AVX512_FERMAT_LANES];
  alignas(64) std::uint64_t one_lane_b[AVX512_FERMAT_LANES];
  std::uint8_t result_mask_a = 0xffu;
  std::uint8_t result_mask_b = 0xffu;
  for (unsigned limb = 0; limb < state_a.limbs; ++limb) {
    _mm512_store_si512(result_lane_a, result_a[limb]);
    _mm512_store_si512(result_lane_b, result_b[limb]);
    _mm512_store_si512(one_lane_a, state_a.montgomery_one[limb]);
    _mm512_store_si512(one_lane_b, state_b.montgomery_one[limb]);
    for (unsigned lane = 0;
         lane < AVX512_FERMAT_LANES; ++lane) {
      if (result_lane_a[lane] != one_lane_a[lane])
        result_mask_a &=
            static_cast<std::uint8_t>(~(1u << lane));
      if (result_lane_b[lane] != one_lane_b[lane])
        result_mask_b &=
            static_cast<std::uint8_t>(~(1u << lane));
    }
  }
  *probable_prime_mask =
      static_cast<std::uint16_t>(result_mask_a) |
      (static_cast<std::uint16_t>(result_mask_b) << 8u);
  return true;
}

}  // namespace prp
}  // namespace gapcoin

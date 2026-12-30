#include <gmp.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>

extern "C" void AMS52x30_diagonal_mb8(
    unsigned long long* output,
    const unsigned long long* input,
    const unsigned long long* modulus,
    const unsigned long long* k0);
extern "C" void ifma_amm52x30_mb8(
    unsigned long long* output,
    const unsigned long long* left,
    const unsigned long long* right,
    const unsigned long long* modulus,
    const unsigned long long* k0);

namespace {

constexpr unsigned kLanes = 8;
constexpr unsigned kLimbs = 30;
constexpr unsigned kRadixBits = 52;
constexpr std::uint64_t kMask = (UINT64_C(1) << kRadixBits) - 1;
using Batch = std::uint64_t[kLimbs][kLanes];

void export_radix52(
    const mpz_t value,
    std::uint64_t output[kLimbs][kLanes],
    unsigned lane) {
  mpz_t temporary;
  mpz_init_set(temporary, value);
  for (unsigned limb = 0; limb < kLimbs; ++limb) {
    output[limb][lane] =
        static_cast<std::uint64_t>(mpz_getlimbn(temporary, 0)) & kMask;
    mpz_fdiv_q_2exp(temporary, temporary, kRadixBits);
  }
  mpz_clear(temporary);
}

void import_radix52(
    mpz_t output,
    const std::uint64_t input[kLimbs][kLanes],
    unsigned lane) {
  mpz_set_ui(output, 0);
  for (unsigned limb = kLimbs; limb-- > 0;) {
    mpz_mul_2exp(output, output, kRadixBits);
    mpz_t digit;
    mpz_init(digit);
    const std::uint64_t word = input[limb][lane];
    mpz_import(digit, 1, -1, sizeof(word), 0, 0, &word);
    mpz_add(output, output, digit);
    mpz_clear(digit);
  }
}

std::uint64_t montgomery_k0(std::uint64_t low_limb) {
  std::uint64_t inverse = 1;
  for (unsigned iteration = 0; iteration < 6; ++iteration)
    inverse *= 2u - low_limb * inverse;
  return (0u - inverse) & kMask;
}

void canonicalize(Batch* value, const Batch* modulus) {
  __m512i* words = reinterpret_cast<__m512i*>(value);
  const __m512i* mod = reinterpret_cast<const __m512i*>(modulus);
  __m512i difference[kLimbs];
  __m512i borrow = _mm512_setzero_si512();
  const __m512i mask = _mm512_set1_epi64(kMask);
  for (unsigned limb = 0; limb < kLimbs; ++limb) {
    const __m512i subtrahend = _mm512_add_epi64(mod[limb], borrow);
    borrow = _mm512_maskz_set1_epi64(
        _mm512_cmplt_epu64_mask(words[limb], subtrahend), 1);
    difference[limb] = _mm512_and_si512(
        _mm512_sub_epi64(words[limb], subtrahend), mask);
  }
  const __mmask8 take_difference =
      _mm512_cmpeq_epi64_mask(borrow, _mm512_setzero_si512());
  for (unsigned limb = 0; limb < kLimbs; ++limb)
    words[limb] = _mm512_mask_mov_epi64(
        words[limb], take_difference, difference[limb]);
}

void modular_double(
    Batch* output, const Batch* input, const Batch* modulus) {
  __m512i* result = reinterpret_cast<__m512i*>(output);
  const __m512i* value = reinterpret_cast<const __m512i*>(input);
  const __m512i mask = _mm512_set1_epi64(kMask);
  __m512i carry = _mm512_setzero_si512();
  for (unsigned limb = 0; limb < kLimbs; ++limb) {
    const __m512i sum = _mm512_add_epi64(
        _mm512_add_epi64(value[limb], value[limb]), carry);
    result[limb] = _mm512_and_si512(sum, mask);
    carry = _mm512_srli_epi64(sum, kRadixBits);
  }
  canonicalize(output, modulus);
}

}  // namespace

int main(int argc, char** argv) {
  const unsigned repetitions =
      argc > 1 ? static_cast<unsigned>(std::strtoul(argv[1], nullptr, 10))
               : 10000u;

  alignas(64) Batch input = {};
  alignas(64) Batch output = {};
  alignas(64) Batch generic_output = {};
  alignas(64) Batch modulus = {};
  alignas(64) Batch montgomery_one = {};
  alignas(64) std::uint64_t k0[kLanes] = {};

  gmp_randstate_t random;
  gmp_randinit_mt(random);
  gmp_randseed_ui(random, 0x47415043u);

  mpz_t moduli[kLanes];
  mpz_t values[kLanes];
  mpz_t expected[kLanes];
  mpz_t montgomery[kLanes];
  mpz_t radix;
  mpz_init_set_ui(radix, 1);
  mpz_mul_2exp(radix, radix, kLimbs * kRadixBits);

  for (unsigned lane = 0; lane < kLanes; ++lane) {
    mpz_init(moduli[lane]);
    mpz_init(values[lane]);
    mpz_init(expected[lane]);
    mpz_init(montgomery[lane]);

    mpz_urandomb(moduli[lane], random, 1280u);
    mpz_setbit(moduli[lane], 1279u);
    mpz_setbit(moduli[lane], 0u);
    mpz_urandomm(values[lane], random, moduli[lane]);
    mpz_mul(montgomery[lane], values[lane], radix);
    mpz_mod(montgomery[lane], montgomery[lane], moduli[lane]);

    export_radix52(moduli[lane], modulus, lane);
    export_radix52(montgomery[lane], input, lane);
    mpz_mod(expected[lane], radix, moduli[lane]);
    export_radix52(expected[lane], montgomery_one, lane);
    k0[lane] = montgomery_k0(modulus[0][lane]);
  }

  AMS52x30_diagonal_mb8(
      &output[0][0], &input[0][0], &modulus[0][0], k0);
  ifma_amm52x30_mb8(
      &generic_output[0][0],
      &input[0][0],
      &input[0][0],
      &modulus[0][0],
      k0);

  bool correct = true;
  for (unsigned lane = 0; lane < kLanes; ++lane) {
    import_radix52(montgomery[lane], output, lane);
    mpz_mul(expected[lane], values[lane], values[lane]);
    mpz_mul(expected[lane], expected[lane], radix);
    mpz_mod(expected[lane], expected[lane], moduli[lane]);

    mpz_t residue;
    mpz_t generic_residue;
    mpz_init(residue);
    mpz_init(generic_residue);
    mpz_mod(residue, montgomery[lane], moduli[lane]);
    import_radix52(generic_residue, generic_output, lane);
    mpz_mod(generic_residue, generic_residue, moduli[lane]);
    const bool lane_correct = mpz_cmp(residue, expected[lane]) == 0;
    const bool generic_correct =
        mpz_cmp(generic_residue, expected[lane]) == 0;
    const bool canonical = mpz_cmp(montgomery[lane], moduli[lane]) < 0;
    std::printf(
        "lane %u: AMS=%s, AMM=%s, %s, output_bits=%zu, k0_check=%llx\n",
        lane,
        lane_correct ? "correct" : "WRONG",
        generic_correct ? "correct" : "WRONG",
        canonical ? "canonical" : "non-canonical",
        mpz_sizeinbase(montgomery[lane], 2),
        static_cast<unsigned long long>(
            (modulus[0][lane] * k0[lane] + 1u) & kMask));
    correct &= lane_correct && generic_correct;
    mpz_clear(residue);
    mpz_clear(generic_residue);
  }
  if (!correct)
    return 1;

  std::memcpy(input, output, sizeof(input));
  const auto start = std::chrono::steady_clock::now();
  for (unsigned iteration = 0; iteration < repetitions; ++iteration) {
    AMS52x30_diagonal_mb8(
        &output[0][0], &input[0][0], &modulus[0][0], k0);
    std::memcpy(input, output, sizeof(input));
  }
  const auto stop = std::chrono::steady_clock::now();
  const double seconds =
      std::chrono::duration<double>(stop - start).count();
  std::printf(
      "%u eight-lane squares in %.6f s = %.3f ns/square/lane\n",
      repetitions,
      seconds,
      seconds * 1e9 / (repetitions * kLanes));

  alignas(64) Batch fermat_a = {};
  alignas(64) Batch fermat_b = {};
  alignas(64) Batch doubled = {};
  std::uint8_t exponent_masks[1280] = {};
  for (unsigned bit = 0; bit < 1280u; ++bit) {
    for (unsigned lane = 0; lane < kLanes; ++lane) {
      mpz_sub_ui(expected[lane], moduli[lane], 1u);
      if (mpz_tstbit(expected[lane], bit) != 0)
        exponent_masks[bit] |= static_cast<std::uint8_t>(1u << lane);
    }
  }

  const unsigned fermat_repetitions =
      repetitions < 1000u ? repetitions : 1000u;
  std::uint8_t final_mask = 0u;
  const auto fermat_start = std::chrono::steady_clock::now();
  for (unsigned repetition = 0;
       repetition < fermat_repetitions; ++repetition) {
    std::memcpy(fermat_a, montgomery_one, sizeof(fermat_a));
    Batch* current = &fermat_a;
    Batch* next = &fermat_b;
    for (unsigned bit = 1280u; bit-- > 0;) {
      AMS52x30_diagonal_mb8(
          &(*next)[0][0],
          &(*current)[0][0],
          &modulus[0][0],
          k0);
      canonicalize(next, &modulus);
      const std::uint8_t lane_mask = exponent_masks[bit];
      if (lane_mask != 0u) {
        modular_double(&doubled, next, &modulus);
        __m512i* next_words = reinterpret_cast<__m512i*>(next);
        const __m512i* doubled_words =
            reinterpret_cast<const __m512i*>(&doubled);
        for (unsigned limb = 0; limb < kLimbs; ++limb)
          next_words[limb] = _mm512_mask_mov_epi64(
              next_words[limb],
              static_cast<__mmask8>(lane_mask),
              doubled_words[limb]);
      }
      Batch* temporary = current;
      current = next;
      next = temporary;
    }
    final_mask = 0u;
    for (unsigned lane = 0; lane < kLanes; ++lane) {
      bool equal = true;
      for (unsigned limb = 0; limb < kLimbs; ++limb)
        equal &= (*current)[limb][lane] ==
                 montgomery_one[limb][lane];
      if (equal)
        final_mask |= static_cast<std::uint8_t>(1u << lane);
    }
  }
  const auto fermat_stop = std::chrono::steady_clock::now();
  const double fermat_seconds =
      std::chrono::duration<double>(
          fermat_stop - fermat_start).count();

  std::uint8_t expected_mask = 0u;
  mpz_t base;
  mpz_init_set_ui(base, 2u);
  for (unsigned lane = 0; lane < kLanes; ++lane) {
    mpz_sub_ui(expected[lane], moduli[lane], 1u);
    mpz_powm(
        montgomery[lane], base, expected[lane], moduli[lane]);
    if (mpz_cmp_ui(montgomery[lane], 1u) == 0)
      expected_mask |= static_cast<std::uint8_t>(1u << lane);
  }
  mpz_clear(base);
  std::printf(
      "%u eight-lane Fermat tests in %.6f s = %.1f tests/s, "
      "mask=%02x expected=%02x %s\n",
      fermat_repetitions,
      fermat_seconds,
      fermat_repetitions * kLanes / fermat_seconds,
      final_mask,
      expected_mask,
      final_mask == expected_mask ? "PASS" : "FAIL");
  if (final_mask != expected_mask)
    return 1;

  for (unsigned lane = 0; lane < kLanes; ++lane) {
    mpz_clear(moduli[lane]);
    mpz_clear(values[lane]);
    mpz_clear(expected[lane]);
    mpz_clear(montgomery[lane]);
  }
  mpz_clear(radix);
  gmp_randclear(random);
  return 0;
}

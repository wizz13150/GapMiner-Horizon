#include "../src/Prp/Avx512Fermat.h"
#include "../src/Prp/CpuFeatures.h"

#include <gmp.h>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace {

struct Mpz {
  mpz_t value;
  Mpz() { mpz_init(value); }
  ~Mpz() { mpz_clear(value); }
  Mpz(const Mpz&) = delete;
  Mpz& operator=(const Mpz&) = delete;
};

void validate_group(
    std::array<Mpz, gapcoin::prp::AVX512_FERMAT_LANES>* values,
    mpz_t exponent,
    mpz_t result,
    mpz_t two) {
  mpz_srcptr input[gapcoin::prp::AVX512_FERMAT_LANES];
  std::uint8_t expected_mask = 0u;
  std::uint8_t expected_euler_mask = 0u;
  for (unsigned lane = 0;
       lane < gapcoin::prp::AVX512_FERMAT_LANES; ++lane) {
    input[lane] = (*values)[lane].value;
    mpz_sub_ui(exponent, input[lane], 1u);
    mpz_powm(result, two, exponent, input[lane]);
    if (mpz_cmp_ui(result, 1u) == 0)
      expected_mask |=
          static_cast<std::uint8_t>(1u << lane);
    mpz_fdiv_q_2exp(exponent, exponent, 1u);
    mpz_powm(result, two, exponent, input[lane]);
    const unsigned long modulus_mod_8 =
        mpz_get_ui(input[lane]) & 7u;
    const bool expect_positive =
        modulus_mod_8 == 1u || modulus_mod_8 == 7u;
    bool euler_passes = false;
    if (expect_positive) {
      euler_passes = mpz_cmp_ui(result, 1u) == 0;
    } else {
      mpz_add_ui(result, result, 1u);
      euler_passes = mpz_cmp(result, input[lane]) == 0;
    }
    if (euler_passes)
      expected_euler_mask |=
          static_cast<std::uint8_t>(1u << lane);
  }

  std::uint8_t actual_mask = 0u;
  if (!gapcoin::prp::avx512_fermat_batch8(
          input, &actual_mask) ||
      actual_mask != expected_mask)
    throw std::runtime_error(
        "AVX-512 IFMA result differs from mpz_powm");

  actual_mask = 0u;
  if (!gapcoin::prp::avx512_euler_batch8(
          input, &actual_mask) ||
      actual_mask != expected_euler_mask)
    throw std::runtime_error(
        "AVX-512 Euler-Jacobi result differs from mpz_powm");

#if defined(GAPMINER_HAVE_CLANG_AVX512_KERNEL)
  actual_mask = 0u;
  if (!gapcoin::prp::avx512_fermat_batch8_clang(
          input, &actual_mask) ||
      actual_mask != expected_mask)
    throw std::runtime_error(
        "Clang AVX-512 IFMA result differs from mpz_powm");
  actual_mask = 0u;
  if (!gapcoin::prp::avx512_euler_batch8_clang(
          input, &actual_mask) ||
      actual_mask != expected_euler_mask)
    throw std::runtime_error(
        "Clang AVX-512 Euler-Jacobi result differs from mpz_powm");
#endif
#if defined(GAPMINER_HAVE_CLANG_COLUMN_AVX512_KERNEL)
  actual_mask = 0u;
  if (!gapcoin::prp::avx512_fermat_batch8_clang_column(
          input, &actual_mask) ||
      actual_mask != expected_mask)
    throw std::runtime_error(
        "Clang column AVX-512 IFMA result differs from mpz_powm");
  actual_mask = 0u;
  if (!gapcoin::prp::avx512_euler_batch8_clang_column(
          input, &actual_mask) ||
      actual_mask != expected_euler_mask)
    throw std::runtime_error(
        "Clang column AVX-512 Euler-Jacobi result differs from mpz_powm");
#endif
#if defined(GAPMINER_HAVE_INTEL_AMS30)
  bool ams30_geometry = true;
  for (unsigned lane = 0;
       lane < gapcoin::prp::AVX512_FERMAT_LANES; ++lane) {
    const std::size_t bits = mpz_sizeinbase(input[lane], 2u);
    ams30_geometry &= bits >= 1041u && bits <= 1560u;
  }
  if (ams30_geometry) {
    actual_mask = 0u;
    if (!gapcoin::prp::avx512_fermat_batch8_intel_ams30(
            input, &actual_mask) ||
        actual_mask != expected_mask)
      throw std::runtime_error(
          "Intel AMS30 AVX-512 result differs from mpz_powm");
  }
#endif
}

void validate_group16(
    std::array<Mpz, gapcoin::prp::AVX512_FERMAT_PAIRED_LANES>* values,
    mpz_t exponent,
    mpz_t result,
    mpz_t two) {
  mpz_srcptr input[gapcoin::prp::AVX512_FERMAT_PAIRED_LANES];
  std::uint16_t expected_mask = 0u;
  for (unsigned lane = 0;
       lane < gapcoin::prp::AVX512_FERMAT_PAIRED_LANES; ++lane) {
    input[lane] = (*values)[lane].value;
    mpz_sub_ui(exponent, input[lane], 1u);
    mpz_powm(result, two, exponent, input[lane]);
    if (mpz_cmp_ui(result, 1u) == 0)
      expected_mask |=
          static_cast<std::uint16_t>(1u << lane);
  }
  std::uint16_t actual_mask = 0u;
  if (!gapcoin::prp::avx512_fermat_batch16(
          input, &actual_mask) ||
      actual_mask != expected_mask)
    throw std::runtime_error(
        "paired AVX-512 IFMA result differs from mpz_powm");
}

}  // namespace

int main() {
  try {
    if (!gapcoin::prp::avx512_ifma_runtime_supported()) {
      std::cout << "AVX-512 IFMA Fermat validation: SKIP "
                   "(unsupported CPU/OS)\n";
      return EXIT_SUCCESS;
    }

    std::array<Mpz, gapcoin::prp::AVX512_FERMAT_LANES> values;
    Mpz exponent;
    Mpz result;
    Mpz two;
    mpz_set_ui(two.value, 2u);

    const unsigned long known[] = {
        3u, 341u, 561u, 1105u,
        1729u, 2465u, 6601u, 7919u};
    for (unsigned lane = 0;
         lane < gapcoin::prp::AVX512_FERMAT_LANES; ++lane)
      mpz_set_ui(values[lane].value, known[lane]);
    validate_group(
        &values, exponent.value, result.value, two.value);

    const unsigned sizes[] = {
        257u, 384u, 385u, 416u, 511u,
        512u, 513u, 767u, 768u, 769u,
        1023u, 1024u, 1025u, 1279u, 1280u};
    gmp_randstate_t random;
    gmp_randinit_mt(random);
    gmp_randseed_ui(random, 0x474150u);
    const unsigned groups = 256u;
    for (unsigned group = 0; group < groups; ++group) {
      const unsigned bits =
          sizes[group %
                (sizeof(sizes) / sizeof(sizes[0]))];
      for (unsigned lane = 0;
           lane < gapcoin::prp::AVX512_FERMAT_LANES; ++lane) {
        mpz_urandomb(values[lane].value, random, bits);
        mpz_setbit(values[lane].value, bits - 1u);
        mpz_setbit(values[lane].value, 0u);
        if ((group + lane) % 11u == 0u)
          mpz_nextprime(
              values[lane].value, values[lane].value);
        if ((group + lane) % 17u == 0u) {
          mpz_set_ui(values[lane].value, 1u);
          mpz_mul_2exp(
              values[lane].value,
              values[lane].value, bits);
          mpz_sub_ui(
              values[lane].value,
              values[lane].value, 1u + 2u * lane);
        }
      }
      validate_group(
          &values, exponent.value, result.value, two.value);
    }

    std::array<
        Mpz, gapcoin::prp::AVX512_FERMAT_PAIRED_LANES> values16;
    for (unsigned group = 0; group < 128u; ++group) {
      const unsigned bits =
          sizes[group %
                (sizeof(sizes) / sizeof(sizes[0]))];
      for (unsigned lane = 0;
           lane < gapcoin::prp::AVX512_FERMAT_PAIRED_LANES;
           ++lane) {
        mpz_urandomb(values16[lane].value, random, bits);
        mpz_setbit(values16[lane].value, bits - 1u);
        mpz_setbit(values16[lane].value, 0u);
        if ((group + lane) % 11u == 0u)
          mpz_nextprime(
              values16[lane].value, values16[lane].value);
        if ((group + lane) % 17u == 0u) {
          mpz_set_ui(values16[lane].value, 1u);
          mpz_mul_2exp(
              values16[lane].value,
              values16[lane].value, bits);
          mpz_sub_ui(
              values16[lane].value,
              values16[lane].value, 1u + 2u * lane);
        }
      }
      validate_group16(
          &values16, exponent.value, result.value, two.value);
    }
    gmp_randclear(random);
    std::cout
        << "AVX-512 IFMA Fermat validation: PASS "
        << "("
#if defined(GAPMINER_HAVE_CLANG_AVX512_KERNEL)
  #if defined(GAPMINER_HAVE_INTEL_AMS30)
    #if defined(GAPMINER_HAVE_CLANG_COLUMN_AVX512_KERNEL)
        << "14656"
    #else
        << "10544"
    #endif
  #else
    #if defined(GAPMINER_HAVE_CLANG_COLUMN_AVX512_KERNEL)
        << "14384"
    #else
        << "10272"
    #endif
  #endif
#else
  #if defined(GAPMINER_HAVE_INTEL_AMS30)
        << "6432"
  #else
        << "6160"
  #endif
#endif
        << " exact values: Fermat + Euler-Jacobi batch8"
#if defined(GAPMINER_HAVE_CLANG_AVX512_KERNEL)
        << " GCC + Clang"
#endif
#if defined(GAPMINER_HAVE_CLANG_COLUMN_AVX512_KERNEL)
        << " + Clang-column"
#endif
#if defined(GAPMINER_HAVE_INTEL_AMS30)
        << " + Intel AMS30"
#endif
        << " + batch16)\n";
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    std::cerr << "AVX-512 IFMA Fermat validation: FAIL: "
              << error.what() << '\n';
    return EXIT_FAILURE;
  }
}

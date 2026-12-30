#include "../src/Prp/Avx512Fermat.h"
#include "../src/Prp/CpuFeatures.h"

#include <gmp.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>

namespace {

struct Mpz {
  mpz_t value;
  Mpz() { mpz_init(value); }
  ~Mpz() { mpz_clear(value); }
  Mpz(const Mpz&) = delete;
  Mpz& operator=(const Mpz&) = delete;
};

double elapsed_seconds(
    const std::chrono::steady_clock::time_point& start,
    const std::chrono::steady_clock::time_point& end) {
  return std::chrono::duration_cast<
             std::chrono::duration<double> >(end - start)
      .count();
}

}  // namespace

int main() {
  if (!gapcoin::prp::avx512_ifma_runtime_supported()) {
    std::cout << "paired IFMA benchmark: SKIP\n";
    return EXIT_SUCCESS;
  }

  gmp_randstate_t random;
  gmp_randinit_mt(random);
  gmp_randseed_ui(random, 0x50414952u);
  const unsigned sizes[] = {385u, 768u, 1280u};

  for (unsigned size_index = 0; size_index < 3u; ++size_index) {
    const unsigned bits = sizes[size_index];
    std::array<
        Mpz, gapcoin::prp::AVX512_FERMAT_PAIRED_LANES> values;
    mpz_srcptr input[gapcoin::prp::AVX512_FERMAT_PAIRED_LANES];
    for (unsigned lane = 0;
         lane < gapcoin::prp::AVX512_FERMAT_PAIRED_LANES; ++lane) {
      mpz_urandomb(values[lane].value, random, bits);
      mpz_setbit(values[lane].value, bits - 1u);
      mpz_setbit(values[lane].value, 0u);
      input[lane] = values[lane].value;
    }

    std::uint8_t mask8a = 0u;
    std::uint8_t mask8b = 0u;
    std::uint8_t euler_mask8a = 0u;
    std::uint8_t euler_mask8b = 0u;
    std::uint8_t clang_mask8a = 0u;
    std::uint8_t clang_mask8b = 0u;
    std::uint8_t clang_euler_mask8a = 0u;
    std::uint8_t clang_euler_mask8b = 0u;
    std::uint8_t intel_ams_mask8a = 0u;
    std::uint8_t intel_ams_mask8b = 0u;
    std::uint16_t mask16 = 0u;
    std::uint16_t clang_mask16 = 0u;
    const unsigned iterations =
        bits <= 385u ? 256u : (bits <= 768u ? 128u : 64u);
    for (unsigned warmup = 0; warmup < 4u; ++warmup) {
      gapcoin::prp::avx512_fermat_batch8(input, &mask8a);
      gapcoin::prp::avx512_fermat_batch8(
          input + gapcoin::prp::AVX512_FERMAT_LANES, &mask8b);
      gapcoin::prp::avx512_euler_batch8(input, &euler_mask8a);
      gapcoin::prp::avx512_euler_batch8(
          input + gapcoin::prp::AVX512_FERMAT_LANES,
          &euler_mask8b);
#if defined(GAPMINER_HAVE_CLANG_AVX512_KERNEL)
      gapcoin::prp::avx512_fermat_batch8_clang(
          input, &clang_mask8a);
      gapcoin::prp::avx512_fermat_batch8_clang(
          input + gapcoin::prp::AVX512_FERMAT_LANES,
          &clang_mask8b);
      gapcoin::prp::avx512_euler_batch8_clang(
          input, &clang_euler_mask8a);
      gapcoin::prp::avx512_euler_batch8_clang(
          input + gapcoin::prp::AVX512_FERMAT_LANES,
          &clang_euler_mask8b);
      gapcoin::prp::avx512_fermat_batch16_clang(
          input, &clang_mask16);
#endif
#if defined(GAPMINER_HAVE_INTEL_AMS30)
      if (bits == 1280u) {
        gapcoin::prp::avx512_fermat_batch8_intel_ams30(
            input, &intel_ams_mask8a);
        gapcoin::prp::avx512_fermat_batch8_intel_ams30(
            input + gapcoin::prp::AVX512_FERMAT_LANES,
            &intel_ams_mask8b);
      }
#endif
      gapcoin::prp::avx512_fermat_batch16(input, &mask16);
    }

    const std::chrono::steady_clock::time_point sequential_start =
        std::chrono::steady_clock::now();
    for (unsigned iteration = 0; iteration < iterations; ++iteration) {
      gapcoin::prp::avx512_fermat_batch8(input, &mask8a);
      gapcoin::prp::avx512_fermat_batch8(
          input + gapcoin::prp::AVX512_FERMAT_LANES, &mask8b);
    }
    const std::chrono::steady_clock::time_point sequential_end =
        std::chrono::steady_clock::now();

    const std::chrono::steady_clock::time_point euler_start =
        std::chrono::steady_clock::now();
    for (unsigned iteration = 0; iteration < iterations; ++iteration) {
      gapcoin::prp::avx512_euler_batch8(input, &euler_mask8a);
      gapcoin::prp::avx512_euler_batch8(
          input + gapcoin::prp::AVX512_FERMAT_LANES,
          &euler_mask8b);
    }
    const std::chrono::steady_clock::time_point euler_end =
        std::chrono::steady_clock::now();

#if defined(GAPMINER_HAVE_CLANG_AVX512_KERNEL)
    const std::chrono::steady_clock::time_point clang_start =
        std::chrono::steady_clock::now();
    for (unsigned iteration = 0; iteration < iterations; ++iteration) {
      gapcoin::prp::avx512_fermat_batch8_clang(
          input, &clang_mask8a);
      gapcoin::prp::avx512_fermat_batch8_clang(
          input + gapcoin::prp::AVX512_FERMAT_LANES,
          &clang_mask8b);
    }
    const std::chrono::steady_clock::time_point clang_end =
        std::chrono::steady_clock::now();

    const std::chrono::steady_clock::time_point clang_euler_start =
        std::chrono::steady_clock::now();
    for (unsigned iteration = 0; iteration < iterations; ++iteration) {
      gapcoin::prp::avx512_euler_batch8_clang(
          input, &clang_euler_mask8a);
      gapcoin::prp::avx512_euler_batch8_clang(
          input + gapcoin::prp::AVX512_FERMAT_LANES,
          &clang_euler_mask8b);
    }
    const std::chrono::steady_clock::time_point clang_euler_end =
        std::chrono::steady_clock::now();

    const std::chrono::steady_clock::time_point clang_paired_start =
        std::chrono::steady_clock::now();
    for (unsigned iteration = 0; iteration < iterations; ++iteration)
      gapcoin::prp::avx512_fermat_batch16_clang(
          input, &clang_mask16);
    const std::chrono::steady_clock::time_point clang_paired_end =
        std::chrono::steady_clock::now();
#endif

#if defined(GAPMINER_HAVE_INTEL_AMS30)
    const std::chrono::steady_clock::time_point intel_ams_start =
        std::chrono::steady_clock::now();
    if (bits == 1280u) {
      for (unsigned iteration = 0; iteration < iterations; ++iteration) {
        gapcoin::prp::avx512_fermat_batch8_intel_ams30(
            input, &intel_ams_mask8a);
        gapcoin::prp::avx512_fermat_batch8_intel_ams30(
            input + gapcoin::prp::AVX512_FERMAT_LANES,
            &intel_ams_mask8b);
      }
    }
    const std::chrono::steady_clock::time_point intel_ams_end =
        std::chrono::steady_clock::now();
#endif

    const std::chrono::steady_clock::time_point paired_start =
        std::chrono::steady_clock::now();
    for (unsigned iteration = 0; iteration < iterations; ++iteration)
      gapcoin::prp::avx512_fermat_batch16(input, &mask16);
    const std::chrono::steady_clock::time_point paired_end =
        std::chrono::steady_clock::now();

    const double tests =
        static_cast<double>(iterations) *
        gapcoin::prp::AVX512_FERMAT_PAIRED_LANES;
    const double sequential_rate =
        tests / elapsed_seconds(sequential_start, sequential_end);
    const double paired_rate =
        tests / elapsed_seconds(paired_start, paired_end);
    const std::uint16_t sequential_mask =
        static_cast<std::uint16_t>(mask8a) |
        (static_cast<std::uint16_t>(mask8b) << 8u);
    if (sequential_mask != mask16) {
      std::cerr << "paired mask mismatch at " << bits << " bits\n";
      gmp_randclear(random);
      return EXIT_FAILURE;
    }
#if defined(GAPMINER_HAVE_CLANG_AVX512_KERNEL)
    const std::uint16_t clang_mask =
        static_cast<std::uint16_t>(clang_mask8a) |
        (static_cast<std::uint16_t>(clang_mask8b) << 8u);
    if (clang_mask != sequential_mask ||
        clang_mask16 != sequential_mask) {
      std::cerr << "Clang mask mismatch at " << bits << " bits\n";
      gmp_randclear(random);
      return EXIT_FAILURE;
    }
#endif
#if defined(GAPMINER_HAVE_INTEL_AMS30)
    const std::uint16_t intel_ams_mask =
        static_cast<std::uint16_t>(intel_ams_mask8a) |
        (static_cast<std::uint16_t>(intel_ams_mask8b) << 8u);
    if (bits == 1280u && intel_ams_mask != sequential_mask) {
      std::cerr << "Intel AMS mask mismatch at " << bits << " bits\n";
      gmp_randclear(random);
      return EXIT_FAILURE;
    }
#endif
    std::cout << std::fixed << std::setprecision(1)
              << "bits=" << bits
              << " sequential_tests_s=" << sequential_rate
              << " euler_tests_s="
              << tests / elapsed_seconds(euler_start, euler_end)
#if defined(GAPMINER_HAVE_CLANG_AVX512_KERNEL)
              << " clang_tests_s="
              << tests / elapsed_seconds(clang_start, clang_end)
              << " clang_euler_tests_s="
              << tests /
                    elapsed_seconds(
                        clang_euler_start, clang_euler_end)
              << " clang_paired_tests_s="
              << tests /
                    elapsed_seconds(
                        clang_paired_start, clang_paired_end)
#endif
#if defined(GAPMINER_HAVE_INTEL_AMS30)
              << " intel_ams_tests_s="
              << (bits == 1280u
                      ? tests /
                            elapsed_seconds(
                                intel_ams_start, intel_ams_end)
                      : 0.0)
#endif
              << " paired_tests_s=" << paired_rate
              << " gain_percent="
              << (paired_rate / sequential_rate - 1.0) * 100.0
              << '\n';
  }
  gmp_randclear(random);
  return EXIT_SUCCESS;
}

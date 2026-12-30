#include "../src/Prp/Avx512Fermat.h"
#include "../src/Prp/CpuFeatures.h"

#include <gmp.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>

namespace {

struct Mpz {
  mpz_t value;
  Mpz() { mpz_init(value); }
  ~Mpz() { mpz_clear(value); }
  Mpz(const Mpz&) = delete;
  Mpz& operator=(const Mpz&) = delete;
};

}  // namespace

int main(int argc, char** argv) {
  if (!gapcoin::prp::avx512_ifma_runtime_supported()) {
    std::cout << "AVX-512 IFMA kernel benchmark: SKIP\n";
    return EXIT_SUCCESS;
  }

  const unsigned bits =
      argc > 1 ? static_cast<unsigned>(std::strtoul(argv[1], NULL, 10))
               : 1280u;
  const unsigned iterations =
      argc > 2 ? static_cast<unsigned>(std::strtoul(argv[2], NULL, 10))
               : 48u;
  const unsigned repetitions =
      argc > 3 ? static_cast<unsigned>(std::strtoul(argv[3], NULL, 10))
               : 5u;
  if (bits < 257u || bits > 1664u || iterations == 0u ||
      repetitions < 3u) {
    std::cerr << "usage: avx512-clang-kernel-bench "
                 "[bits iterations repetitions]\n";
    return 2;
  }

  gmp_randstate_t random;
  gmp_randinit_mt(random);
  gmp_randseed_ui(random, 0x434c414eu);
  std::array<Mpz, gapcoin::prp::AVX512_FERMAT_LANES> values;
  mpz_srcptr input[gapcoin::prp::AVX512_FERMAT_LANES];
  for (unsigned lane = 0;
       lane < gapcoin::prp::AVX512_FERMAT_LANES; ++lane) {
    mpz_urandomb(values[lane].value, random, bits);
    mpz_setbit(values[lane].value, bits - 1u);
    mpz_setbit(values[lane].value, 0u);
    input[lane] = values[lane].value;
  }

  std::uint8_t mask = 0u;
  for (unsigned warmup = 0; warmup < 3u; ++warmup)
    gapcoin::prp::avx512_fermat_batch8_clang(input, &mask);

  std::vector<double> samples;
  samples.reserve(repetitions);
  for (unsigned repetition = 0; repetition < repetitions; ++repetition) {
    const std::chrono::steady_clock::time_point begin =
        std::chrono::steady_clock::now();
    for (unsigned iteration = 0; iteration < iterations; ++iteration)
      gapcoin::prp::avx512_fermat_batch8_clang(input, &mask);
    const std::chrono::steady_clock::time_point end =
        std::chrono::steady_clock::now();
    const double elapsed =
        std::chrono::duration<double>(end - begin).count();
    samples.push_back(
        static_cast<double>(iterations) *
        gapcoin::prp::AVX512_FERMAT_LANES / elapsed);
  }
  std::sort(samples.begin(), samples.end());
  const double median = samples[samples.size() / 2u];
  std::cout << std::fixed << std::setprecision(3)
            << "bits=" << bits
            << " iterations=" << iterations
            << " repetitions=" << repetitions
            << " median_physical_tests_s=" << median
            << " min=" << samples.front()
            << " max=" << samples.back()
            << " mask=" << static_cast<unsigned>(mask)
            << '\n';
  gmp_randclear(random);
  return EXIT_SUCCESS;
}

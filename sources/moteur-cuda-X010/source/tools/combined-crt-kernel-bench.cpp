// SPDX-License-Identifier: GPL-3.0-or-later
#include "../src/CombinedCrt/CombinedCrtSieve.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

using gapcoin::combined_crt::PrimeResidue;

std::vector<std::uint32_t> first_primes(std::size_t count) {
  std::size_t limit =
      count < 6 ? 16 : static_cast<std::size_t>(
          count * (std::log(static_cast<double>(count)) +
                   std::log(std::log(static_cast<double>(count)))) + 32);
  for (;;) {
    std::vector<bool> composite(limit + 1, false);
    std::vector<std::uint32_t> primes;
    for (std::size_t n = 2; n <= limit; ++n) {
      if (composite[n])
        continue;
      primes.push_back(static_cast<std::uint32_t>(n));
      if (n <= limit / n)
        for (std::size_t multiple = n * n;
             multiple <= limit; multiple += n)
          composite[multiple] = true;
    }
    if (primes.size() >= count) {
      primes.resize(count);
      return primes;
    }
    limit *= 2;
  }
}

inline std::uint32_t advance(std::uint32_t value, std::uint32_t step,
                             std::uint32_t modulus) {
  value += step;
  return value >= modulus ? value - modulus : value;
}

void rolling_scalar_mark(
    std::uint32_t rows, std::uint32_t width,
    const std::vector<PrimeResidue>& primes,
    std::vector<std::uint8_t>* composite) {
  composite->assign(static_cast<std::size_t>(rows) * width, 0);
  std::vector<std::uint32_t> residues;
  residues.reserve(primes.size());
  for (const auto& item : primes)
    residues.push_back(item.base_mod);

  for (std::uint32_t row = 0; row < rows; ++row) {
    std::uint8_t* output =
        composite->data() + static_cast<std::size_t>(row) * width;
    for (std::size_t i = 0; i < primes.size(); ++i) {
      const PrimeResidue& item = primes[i];
      const std::uint32_t first =
          residues[i] == 0 ? 0 : item.prime - residues[i];
      for (std::uint32_t x = first; x < width; x += item.prime)
        output[x] = 1;
      residues[i] =
          advance(residues[i], item.step_mod, item.prime);
    }
  }
}

void rolling_scalar_odd_packed(
    std::uint32_t rows, std::uint32_t width,
    const std::vector<PrimeResidue>& primes,
    const std::vector<std::uint64_t>& presieve,
    std::vector<std::uint64_t>* composite) {
  const std::size_t words =
      (static_cast<std::size_t>(width) + 63u) / 64u;
  composite->resize(static_cast<std::size_t>(rows) * words);
  for (std::uint32_t row = 0; row < rows; ++row)
    std::copy(presieve.begin(), presieve.end(),
              composite->begin() + static_cast<std::size_t>(row) * words);

  std::vector<std::uint32_t> current;
  current.reserve(primes.size());
  for (const auto& item : primes)
    current.push_back(item.base_mod);
  for (std::uint32_t row = 0; row < rows; ++row) {
    std::uint64_t* output =
        composite->data() + static_cast<std::size_t>(row) * words;
    for (std::size_t i = 0; i < primes.size(); ++i) {
      const PrimeResidue& item = primes[i];
      std::uint32_t first =
          current[i] == 0 ? 0 : item.prime - current[i];
      if ((first & 1u) == 0)
        first += item.prime;
      for (std::uint64_t x = first; x < width;
           x += 2ull * item.prime)
        output[x >> 6] |= UINT64_C(1) << (x & 63u);
      current[i] =
          advance(current[i], item.step_mod, item.prime);
    }
  }
}

template <typename Function>
double median_seconds(unsigned repetitions, Function function) {
  std::vector<double> samples;
  samples.reserve(repetitions);
  for (unsigned i = 0; i < repetitions; ++i) {
    const auto begin = std::chrono::steady_clock::now();
    function();
    const auto end = std::chrono::steady_clock::now();
    samples.push_back(std::chrono::duration<double>(end - begin).count());
  }
  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2];
}

std::uint64_t checksum(const std::vector<std::uint8_t>& values) {
  std::uint64_t sum = 0xcbf29ce484222325ULL;
  for (std::size_t i = 0; i < values.size(); ++i)
    if (values[i])
      sum = (sum ^ static_cast<std::uint64_t>(i)) *
            0x100000001b3ULL;
  return sum;
}

}  // namespace

int main(int argc, char** argv) {
  const std::uint32_t rows =
      argc > 1 ? static_cast<std::uint32_t>(std::strtoul(argv[1], 0, 10))
               : 128;
  const std::uint32_t width =
      argc > 2 ? static_cast<std::uint32_t>(std::strtoul(argv[2], 0, 10))
               : 11703;
  const std::uint32_t prime_count =
      argc > 3 ? static_cast<std::uint32_t>(std::strtoul(argv[3], 0, 10))
               : 32000;
  const std::uint32_t skipped_primes =
      argc > 4 ? static_cast<std::uint32_t>(std::strtoul(argv[4], 0, 10))
               : 74;
  const unsigned repetitions =
      argc > 5 ? static_cast<unsigned>(std::strtoul(argv[5], 0, 10)) : 7;
  if (rows == 0 || width == 0 || prime_count <= skipped_primes ||
      repetitions < 3) {
    std::cerr << "usage: combined-crt-kernel-bench "
                 "[rows width prime_count skipped_primes repetitions]\n";
    return 2;
  }

  const std::vector<std::uint32_t> primes = first_primes(prime_count);
  std::mt19937_64 rng(0x4741504352544245ULL);
  std::vector<PrimeResidue> residues;
  residues.reserve(prime_count - skipped_primes);
  for (std::uint32_t i = skipped_primes; i < prime_count; ++i) {
    const std::uint32_t p = primes[i];
    residues.push_back(
        {p, static_cast<std::uint32_t>(rng() % p),
         1u + static_cast<std::uint32_t>(rng() % (p - 1))});
  }

  std::vector<std::uint8_t> scalar, combined, sparse;
  rolling_scalar_mark(rows, width, residues, &scalar);
  gapcoin::combined_crt::combined_mark(rows, width, residues, &combined);
  gapcoin::combined_crt::sparse_combined_mark(
      rows, width, residues, &sparse);
  if (scalar != combined || scalar != sparse)
    throw std::runtime_error("kernel outputs differ");

  const std::size_t packed_words =
      (static_cast<std::size_t>(width) + 63u) / 64u;
  std::vector<std::uint64_t> presieve(packed_words, 0);
  std::vector<std::uint64_t> packed_scalar, packed_hybrid;
  rolling_scalar_odd_packed(
      rows, width, residues, presieve, &packed_scalar);
  gapcoin::combined_crt::hybrid_mark_odd_packed(
      rows, width, residues, width, presieve.data(),
      presieve.size(), &packed_hybrid);
  if (packed_scalar != packed_hybrid)
    throw std::runtime_error("packed kernel outputs differ");

  const double scalar_s = median_seconds(
      repetitions,
      [&]() { rolling_scalar_mark(rows, width, residues, &scalar); });
  const double combined_s = median_seconds(
      repetitions, [&]() {
        gapcoin::combined_crt::combined_mark(
            rows, width, residues, &combined);
      });
  const double sparse_s = median_seconds(
      repetitions, [&]() {
        gapcoin::combined_crt::sparse_combined_mark(
            rows, width, residues, &sparse);
      });

  const unsigned crossover_factors[] = {2, 4, 8, 16, 32};
  double hybrid_s = sparse_s;
  unsigned best_factor = 1;
  for (unsigned factor : crossover_factors) {
    const std::uint64_t threshold64 =
        static_cast<std::uint64_t>(width) * factor;
    const std::uint32_t threshold =
        static_cast<std::uint32_t>(
            std::min<std::uint64_t>(
                threshold64,
                std::numeric_limits<std::uint32_t>::max()));
    const double sample = median_seconds(
        repetitions, [&]() {
          gapcoin::combined_crt::hybrid_combined_mark(
              rows, width, residues, threshold, &sparse);
        });
    if (sample < hybrid_s) {
      hybrid_s = sample;
      best_factor = factor;
    }
  }

  const double packed_scalar_s = median_seconds(
      repetitions, [&]() {
        rolling_scalar_odd_packed(
            rows, width, residues, presieve, &packed_scalar);
      });
  double packed_hybrid_s =
      std::numeric_limits<double>::infinity();
  unsigned packed_best_factor = 0;
  const unsigned packed_factors[] = {1, 2, 4, 8, 16, 32, 64};
  for (unsigned factor : packed_factors) {
    const std::uint32_t threshold =
        static_cast<std::uint32_t>(
            std::min<std::uint64_t>(
                static_cast<std::uint64_t>(width) * factor,
                std::numeric_limits<std::uint32_t>::max()));
    const double sample = median_seconds(
        repetitions, [&]() {
          gapcoin::combined_crt::hybrid_mark_odd_packed(
              rows, width, residues, threshold,
              presieve.data(), presieve.size(), &packed_hybrid);
        });
    if (sample < packed_hybrid_s) {
      packed_hybrid_s = sample;
      packed_best_factor = factor;
    }
  }

  std::cout << std::fixed << std::setprecision(3)
            << "rows=" << rows
            << " width=" << width
            << " dynamic_primes=" << residues.size()
            << " repetitions=" << repetitions
            << " rolling_scalar_ms=" << scalar_s * 1000.0
            << " combined_ms=" << combined_s * 1000.0
            << " sparse_ms=" << sparse_s * 1000.0
            << " best_hybrid_ms=" << hybrid_s * 1000.0
            << " best_event_factor=" << best_factor
            << " combined_speedup=" << scalar_s / combined_s
            << " sparse_speedup=" << scalar_s / sparse_s
            << " hybrid_speedup=" << scalar_s / hybrid_s
            << " hybrid_rows_s=" << rows / hybrid_s
            << " packed_scalar_ms=" << packed_scalar_s * 1000.0
            << " packed_hybrid_ms=" << packed_hybrid_s * 1000.0
            << " packed_event_factor=" << packed_best_factor
            << " packed_speedup="
            << packed_scalar_s / packed_hybrid_s
            << " packed_rows_s=" << rows / packed_hybrid_s
            << " checksum=" << checksum(sparse)
            << '\n';
}

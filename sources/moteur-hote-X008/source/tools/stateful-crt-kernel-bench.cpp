// SPDX-License-Identifier: GPL-3.0-or-later
#include "../src/CombinedCrt/CombinedCrtSieve.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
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
      if (n <= limit / n) {
        for (std::size_t multiple = n * n;
             multiple <= limit; multiple += n)
          composite[multiple] = true;
      }
    }
    if (primes.size() >= count) {
      primes.resize(count);
      return primes;
    }
    limit *= 2;
  }
}

std::uint64_t packed_checksum(const std::vector<std::uint64_t>& words) {
  std::uint64_t hash = UINT64_C(1469598103934665603);
  for (std::size_t i = 0; i < words.size(); ++i) {
    hash ^= words[i] + static_cast<std::uint64_t>(i);
    hash *= UINT64_C(1099511628211);
  }
  return hash;
}

}  // namespace

int main(int argc, char** argv) {
  const std::uint32_t total_rows =
      argc > 1 ? static_cast<std::uint32_t>(std::strtoul(argv[1], 0, 10))
               : 4096;
  const std::uint32_t batch_rows =
      argc > 2 ? static_cast<std::uint32_t>(std::strtoul(argv[2], 0, 10))
               : 64;
  const std::uint32_t width =
      argc > 3 ? static_cast<std::uint32_t>(std::strtoul(argv[3], 0, 10))
               : 11703;
  const std::uint32_t prime_count =
      argc > 4 ? static_cast<std::uint32_t>(std::strtoul(argv[4], 0, 10))
               : 512000;
  const std::uint32_t skipped_primes =
      argc > 5 ? static_cast<std::uint32_t>(std::strtoul(argv[5], 0, 10))
               : 74;
  const std::uint32_t event_factor =
      argc > 6 ? static_cast<std::uint32_t>(std::strtoul(argv[6], 0, 10))
               : 32;
  const unsigned repetitions =
      argc > 7 ? static_cast<unsigned>(std::strtoul(argv[7], 0, 10)) : 5;
  if (total_rows == 0 || batch_rows == 0 ||
      total_rows % batch_rows != 0 ||
      width == 0 || prime_count <= skipped_primes ||
      event_factor == 0 || repetitions < 3) {
    std::cerr << "usage: stateful-crt-kernel-bench "
                 "[total_rows batch_rows width prime_count skipped_primes "
                 "event_factor repetitions]\n";
    return 2;
  }

  const std::vector<std::uint32_t> primes = first_primes(prime_count);
  std::mt19937_64 rng(UINT64_C(0x4741504352545354));
  std::vector<PrimeResidue> residues;
  residues.reserve(prime_count - skipped_primes);
  for (std::uint32_t i = skipped_primes; i < prime_count; ++i) {
    const std::uint32_t prime = primes[i];
    residues.push_back(
        {prime, static_cast<std::uint32_t>(rng() % prime),
         1u + static_cast<std::uint32_t>(rng() % (prime - 1))});
  }

  const std::size_t words =
      (static_cast<std::size_t>(width) + 63u) / 64u;
  std::vector<std::uint64_t> presieve(words, 0);
  std::vector<double> samples;
  samples.reserve(repetitions);
  std::uint64_t checksum = 0;
  std::size_t dense_count = 0;
  std::size_t event_count = 0;
  const std::uint64_t threshold64 =
      static_cast<std::uint64_t>(width) * event_factor;
  const std::uint32_t threshold =
      threshold64 > UINT32_MAX ? UINT32_MAX
                              : static_cast<std::uint32_t>(threshold64);

  for (unsigned repetition = 0; repetition < repetitions; ++repetition) {
    gapcoin::combined_crt::StatefulOddPackedSieve sieve(
        width, residues, threshold);
    dense_count = sieve.dense_prime_count();
    event_count = sieve.event_prime_count();
    std::vector<std::uint64_t> composite;
    const std::chrono::steady_clock::time_point begin =
        std::chrono::steady_clock::now();
    for (std::uint32_t row = 0; row < total_rows; row += batch_rows) {
      sieve.mark_next(batch_rows, presieve.data(), presieve.size(),
                      &composite);
      checksum ^= packed_checksum(composite) + sieve.current_row();
    }
    const std::chrono::steady_clock::time_point end =
        std::chrono::steady_clock::now();
    samples.push_back(std::chrono::duration<double>(end - begin).count());
  }

  std::sort(samples.begin(), samples.end());
  const double median = samples[samples.size() / 2];
  std::cout << std::fixed << std::setprecision(3)
            << "total_rows=" << total_rows
            << " batch_rows=" << batch_rows
            << " width=" << width
            << " prime_count=" << prime_count
            << " dense_primes=" << dense_count
            << " event_primes=" << event_count
            << " event_factor=" << event_factor
            << " median_ms=" << median * 1000.0
            << " rows_s=" << total_rows / median
            << " checksum=" << checksum << '\n';
  return 0;
}

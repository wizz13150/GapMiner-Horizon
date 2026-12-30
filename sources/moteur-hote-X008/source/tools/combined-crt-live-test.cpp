// SPDX-License-Identifier: GPL-3.0-or-later
#include "../src/ChineseSet.h"
#include "../src/CombinedCrt/CombinedCrtSieve.h"
#include "../src/PoWCore/src/Sieve.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

std::vector<std::uint32_t> first_primes(std::size_t count) {
  if (count < 1)
    return {};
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

void verify_file(const char* filename, std::uint32_t sieve_prime_count,
                 std::uint32_t batches, std::uint32_t rows) {
  ChineseSet set(filename);
  if (sieve_prime_count <= set.n_primes)
    throw std::runtime_error("not enough dynamic sieve primes");
  const std::vector<std::uint32_t> primes =
      first_primes(sieve_prime_count);

  mpz_t base;
  mpz_init(base);
  std::uint64_t checked_rows = 0;
  std::uint64_t checked_offsets = 0;
  std::uint64_t survivor_checksum = 0;

  for (std::uint32_t batch = 0; batch < batches; ++batch) {
    mpz_mul_ui(base, set.mpz_primorial,
               static_cast<unsigned long>(1234567u + batch * rows));
    mpz_add(base, base, set.mpz_offset);
    if (mpz_odd_p(base))
      mpz_sub_ui(base, base, 1);

    std::vector<gapcoin::combined_crt::PrimeResidue> residues;
    residues.reserve(sieve_prime_count - set.n_primes);
    for (std::uint32_t i = static_cast<std::uint32_t>(set.n_primes);
         i < sieve_prime_count; ++i) {
      const std::uint32_t p = primes[i];
      residues.push_back(
          {p, static_cast<std::uint32_t>(mpz_fdiv_ui(base, p)),
           static_cast<std::uint32_t>(
               mpz_fdiv_ui(set.mpz_primorial, p))});
      assert(residues.back().step_mod != 0);
    }

    std::vector<std::uint8_t> sparse;
    gapcoin::combined_crt::sparse_combined_mark(
        rows, static_cast<std::uint32_t>(set.size), residues, &sparse);

    const std::size_t row_bytes =
        static_cast<std::size_t>(
            bound(set.size, sizeof(sieve_t) * 8) / 8);
    std::vector<sieve_t> scalar_words(row_bytes / sizeof(sieve_t));
    std::vector<std::uint64_t> packed;
    const std::uint32_t event_threshold =
        static_cast<std::uint32_t>(
            std::min<std::uint64_t>(
                static_cast<std::uint64_t>(set.size) * 32u,
                UINT32_MAX));
    gapcoin::combined_crt::hybrid_mark_odd_packed(
        rows, static_cast<std::uint32_t>(set.size), residues,
        event_threshold,
        reinterpret_cast<const std::uint64_t*>(set.sieve),
        row_bytes / sizeof(std::uint64_t), &packed);
    gapcoin::combined_crt::StatefulOddPackedSieve stateful_kernel(
        static_cast<std::uint32_t>(set.size), residues,
        event_threshold);
    std::vector<std::uint64_t> stateful;
    std::uint32_t stateful_rows = 0;
    while (stateful_rows < rows) {
      const std::uint32_t partition =
          std::min<std::uint32_t>(
              rows - stateful_rows,
              1u + ((batch * 37u + stateful_rows * 13u) % 64u));
      std::vector<std::uint64_t> part;
      stateful_kernel.mark_next(
          partition,
          reinterpret_cast<const std::uint64_t*>(set.sieve),
          row_bytes / sizeof(std::uint64_t), &part);
      stateful.insert(stateful.end(), part.begin(), part.end());
      stateful_rows += partition;
    }
    const std::size_t packed_words =
        (static_cast<std::size_t>(set.size) + 63u) / 64u;
    for (std::uint32_t row = 0; row < rows; ++row) {
      std::memcpy(scalar_words.data(), set.sieve, row_bytes);
      for (std::size_t pi = 0; pi < residues.size(); ++pi) {
        const auto& item = residues[pi];
        const std::uint32_t r = static_cast<std::uint32_t>(
            (static_cast<std::uint64_t>(item.base_mod) +
             static_cast<std::uint64_t>(row) * item.step_mod) %
            item.prime);
        std::uint32_t first = r == 0 ? 0 : item.prime - r;
        if ((first & 1u) == 0)
          first += item.prime;
        for (std::uint64_t x = first; x < set.size;
             x += 2ull * item.prime)
          set_composite(scalar_words.data(), x);
      }

      std::uint32_t survivors = 0;
      for (std::uint32_t x = 1; x < set.size; x += 2) {
        const bool scalar_survives =
            is_prime(scalar_words.data(), x);
        const bool sparse_survives =
            is_prime(set.sieve, x) &&
            sparse[static_cast<std::size_t>(row) * set.size + x] == 0;
        const std::uint64_t packed_word =
            packed[static_cast<std::size_t>(row) * packed_words +
                   (x >> 6)];
        const bool packed_survives =
            (packed_word & (UINT64_C(1) << (x & 63u))) == 0;
        const std::uint64_t stateful_word =
            stateful[static_cast<std::size_t>(row) * packed_words +
                     (x >> 6)];
        const bool stateful_survives =
            (stateful_word & (UINT64_C(1) << (x & 63u))) == 0;
        if (scalar_survives != sparse_survives ||
            scalar_survives != packed_survives ||
            scalar_survives != stateful_survives)
          throw std::runtime_error(
              "live scalar/sparse candidate mismatch");
        survivors += scalar_survives;
        ++checked_offsets;
      }
      survivor_checksum =
          survivor_checksum * 0x9e3779b185ebca87ULL + survivors;
      ++checked_rows;
    }
  }

  mpz_clear(base);
  std::cout << filename
            << ": rows=" << checked_rows
            << " odd_offsets=" << checked_offsets
            << " checksum=" << survivor_checksum
            << " PASS\n";
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: combined-crt-live-test CRT_FILE [CRT_FILE ...]\n";
    return 2;
  }
  try {
    for (int i = 1; i < argc; ++i)
      verify_file(argv[i], 5000, 16, 128);
  } catch (const std::exception& error) {
    std::cerr << "combined-crt live test failed: " << error.what() << '\n';
    return 1;
  }
  return 0;
}

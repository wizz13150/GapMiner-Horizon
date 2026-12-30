// SPDX-License-Identifier: GPL-3.0-or-later
#include "../src/CombinedCrt/CombinedCrtSieve.h"
#include "../src/CombinedCrt/PackedCandidateScan.h"

#include <cassert>
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

using gapcoin::combined_crt::PrimeResidue;

int main() {
  const std::uint32_t primes[] =
      {3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41,
       101, 211, 401, 1009, 4001, 10007, 50021, 100003};
  std::mt19937_64 rng(0x4352545f434f4d42ULL);  // reproducible CRT_COMB
  for (unsigned trial = 0; trial != 5000; ++trial) {
    const std::uint32_t rows = 1 + rng() % 257;
    const std::uint32_t width = 1 + rng() % 2003;
    std::vector<PrimeResidue> residue;
    for (std::uint32_t p : primes) {
      // K is coprime to all retained sieve primes; this matches ChineseSieve
      // which starts at cset->n_primes.
      residue.push_back(
          {p, static_cast<std::uint32_t>(rng() % p),
           1 + static_cast<std::uint32_t>(rng() % (p - 1))});
    }
    std::vector<std::uint8_t> scalar, combined, sparse, hybrid;
    gapcoin::combined_crt::scalar_mark(rows, width, residue, &scalar);
    gapcoin::combined_crt::combined_mark(rows, width, residue, &combined);
    gapcoin::combined_crt::sparse_combined_mark(
        rows, width, residue, &sparse);
    gapcoin::combined_crt::hybrid_combined_mark(
        rows, width, residue, width * 8, &hybrid);
    assert(scalar == combined);
    assert(scalar == sparse);
    assert(scalar == hybrid);
  }

  /*
   * Independent direct-congruence oracle for the persistent event state.
   * Random call partitions prove that batch boundaries do not alter output.
   */
  for (unsigned trial = 0; trial != 1000; ++trial) {
    const std::uint32_t rows = 1 + rng() % 129;
    const std::uint32_t width = 1 + rng() % 257;
    const std::size_t words =
        (static_cast<std::size_t>(width) + 63u) / 64u;
    std::vector<PrimeResidue> residue;
    for (std::uint32_t p : primes) {
      residue.push_back(
          {p, static_cast<std::uint32_t>(rng() % p),
           1 + static_cast<std::uint32_t>(rng() % (p - 1))});
    }
    std::vector<std::uint64_t> presieve(words);
    for (std::size_t word = 0; word < words; ++word)
      presieve[word] = rng();

    std::vector<std::uint64_t> expected(
        static_cast<std::size_t>(rows) * words);
    for (std::uint32_t row = 0; row < rows; ++row) {
      std::copy(presieve.begin(), presieve.end(),
                expected.begin() + static_cast<std::size_t>(row) * words);
      for (std::uint32_t x = 1; x < width; x += 2) {
        for (std::vector<PrimeResidue>::const_iterator it =
                 residue.begin();
             it != residue.end(); ++it) {
          const std::uint64_t value =
              static_cast<std::uint64_t>(it->base_mod) +
              static_cast<std::uint64_t>(row) * it->step_mod + x;
          if (value % it->prime == 0) {
            expected[static_cast<std::size_t>(row) * words +
                     (x >> 6)] |=
                UINT64_C(1) << (x & 63u);
            break;
          }
        }
      }
    }

    const std::uint32_t multipliers[] = {1u, 2u, 8u, 32u, 128u};
    for (std::uint32_t multiplier : multipliers) {
      gapcoin::combined_crt::StatefulOddPackedSieve stateful(
          width, residue, width * multiplier);
      std::vector<std::uint64_t> actual;
      actual.reserve(expected.size());
      std::uint32_t consumed = 0;
      while (consumed < rows) {
        const std::uint32_t batch =
            std::min<std::uint32_t>(
                rows - consumed, 1 + rng() % 64);
        std::vector<std::uint64_t> output;
        stateful.mark_next(batch, presieve.data(), presieve.size(),
                           &output);
        actual.insert(actual.end(), output.begin(), output.end());
        consumed += batch;
      }
      assert(stateful.current_row() == rows);
      assert(actual == expected);
    }

    const std::size_t split = residue.size() / 2u;
    std::vector<PrimeResidue> shallow(
        residue.begin(), residue.begin() + split);
    std::vector<PrimeResidue> deep(
        residue.begin() + split, residue.end());
    gapcoin::combined_crt::StatefulOddPackedSieve shallow_kernel(
        width, shallow, width * 8u);
    std::vector<std::uint64_t> shallow_output;
    shallow_kernel.mark_next(
        rows, presieve.data(), presieve.size(), &shallow_output);
    std::vector<std::uint32_t> selected_rows;
    for (std::uint32_t row = 0; row < rows; ++row) {
      if ((rng() & 3u) == 0u)
        selected_rows.push_back(row);
    }
    if (selected_rows.empty())
      selected_rows.push_back(rows / 2u);
    std::vector<std::uint64_t> selected(
        selected_rows.size() * words);
    for (std::size_t i = 0; i < selected_rows.size(); ++i) {
      std::copy(
          shallow_output.begin() +
              static_cast<std::size_t>(selected_rows[i]) * words,
          shallow_output.begin() +
              (static_cast<std::size_t>(selected_rows[i]) + 1u) * words,
          selected.begin() + i * words);
    }
    gapcoin::combined_crt::mark_selected_rows_odd_packed(
        width, deep, 0u, selected_rows, &selected);
    for (std::size_t i = 0; i < selected_rows.size(); ++i) {
      assert(std::equal(
          selected.begin() + i * words,
          selected.begin() + (i + 1u) * words,
          expected.begin() +
              static_cast<std::size_t>(selected_rows[i]) * words));
    }

    gapcoin::combined_crt::StatefulOddPackedSieve staged_shallow(
        width, shallow, width * 8u);
    gapcoin::combined_crt::StatefulSelectedOddPackedSieve staged_deep(
        width, deep, width * 8u);
    std::uint32_t staged_row = 0u;
    while (staged_row < rows) {
      const std::uint32_t batch =
          std::min<std::uint32_t>(
              rows - staged_row, 1u + rng() % 32u);
      std::vector<std::uint64_t> staged_shallow_output;
      staged_shallow.mark_next(
          batch, presieve.data(), presieve.size(),
          &staged_shallow_output);
      std::vector<std::uint32_t> staged_selected_rows;
      for (std::uint32_t row = 0; row < batch; ++row) {
        if ((rng() & 3u) == 0u)
          staged_selected_rows.push_back(row);
      }
      if (staged_selected_rows.empty())
        staged_selected_rows.push_back(batch / 2u);
      std::vector<std::uint64_t> staged_selected(
          staged_selected_rows.size() * words);
      for (std::size_t i = 0;
           i < staged_selected_rows.size(); ++i) {
        std::copy(
            staged_shallow_output.begin() +
                static_cast<std::size_t>(
                    staged_selected_rows[i]) * words,
            staged_shallow_output.begin() +
                (static_cast<std::size_t>(
                    staged_selected_rows[i]) + 1u) * words,
            staged_selected.begin() + i * words);
      }
      staged_deep.mark_next(
          batch, staged_selected_rows, &staged_selected);
      for (std::size_t i = 0;
           i < staged_selected_rows.size(); ++i) {
        const std::size_t expected_row =
            staged_row + staged_selected_rows[i];
        assert(std::equal(
            staged_selected.begin() + i * words,
            staged_selected.begin() + (i + 1u) * words,
            expected.begin() + expected_row * words));
      }
      staged_row += batch;
    }
    assert(staged_shallow.current_row() == rows);
    assert(staged_deep.current_row() == rows);

    if (width > 1u) {
      presieve[0] &= ~(UINT64_C(1) << 1u);
      std::vector<std::uint32_t> compact_offsets;
      for (std::uint32_t x = 1u; x < width; x += 2u) {
        if ((presieve[x >> 6] &
             (UINT64_C(1) << (x & 63u))) == 0u)
          compact_offsets.push_back(x);
      }
      gapcoin::combined_crt::StatefulOddPackedSieve full_kernel(
          width, residue, width * 8u);
      gapcoin::combined_crt::StatefulCsetCompressedSieve compact_kernel(
          width, compact_offsets, residue, width * 8u);
      std::uint32_t compact_row = 0u;
      while (compact_row < rows) {
        const std::uint32_t batch =
            std::min<std::uint32_t>(
                rows - compact_row, 1u + rng() % 32u);
        std::vector<std::uint64_t> full_output;
        std::vector<std::uint64_t> compact_output;
        full_kernel.mark_next(
            batch, presieve.data(), presieve.size(),
            &full_output);
        compact_kernel.mark_next(batch, &compact_output);
        const std::size_t compact_words =
            (compact_offsets.size() + 63u) / 64u;
        for (std::uint32_t row = 0; row < batch; ++row) {
          const std::uint64_t* full =
              full_output.data() +
              static_cast<std::size_t>(row) * words;
          const std::uint64_t* compact =
              compact_output.data() +
              static_cast<std::size_t>(row) * compact_words;
          for (std::size_t index = 0;
               index < compact_offsets.size(); ++index) {
            const std::uint32_t x = compact_offsets[index];
            const bool full_composite =
                (full[x >> 6] &
                 (UINT64_C(1) << (x & 63u))) != 0u;
            const bool compact_composite =
                (compact[index >> 6] &
                 (UINT64_C(1) << (index & 63u))) != 0u;
            assert(full_composite == compact_composite);
          }
          const std::uint32_t full_count =
              gapcoin::combined_crt::count_odd_candidates(
                  full, width);
          const std::uint32_t compact_count =
              gapcoin::combined_crt::count_compact_candidates(
                  compact,
                  static_cast<std::uint32_t>(
                      compact_offsets.size()));
          assert(full_count == compact_count);
        }
        compact_row += batch;
      }
      assert(full_kernel.current_row() == rows);
      assert(compact_kernel.current_row() == rows);
    }
  }
  std::cout << "combined-crt differential tests: "
               "5000 stateless + 5000 stateful-threshold cases passed\n";
}

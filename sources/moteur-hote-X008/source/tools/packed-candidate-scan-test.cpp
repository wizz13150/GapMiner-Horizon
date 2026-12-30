// SPDX-License-Identifier: GPL-3.0-or-later
#include "../src/CombinedCrt/PackedCandidateScan.h"

#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

namespace {
std::vector<std::uint32_t> scalar_scan(
    const std::vector<std::uint64_t>& composite,
    std::uint32_t sieve_size) {
  std::vector<std::uint32_t> candidates;
  for (std::uint32_t i = 1; i < sieve_size; i += 2u) {
    if ((composite[i >> 6] & (UINT64_C(1) << (i & 63u))) == 0u)
      candidates.push_back(i);
  }
  return candidates;
}
}  // namespace

int main() {
  std::mt19937_64 random(0x474150434f494eULL);
  const std::uint32_t fixed_sizes[] = {
      1u, 2u, 3u, 63u, 64u, 65u, 127u, 128u, 129u,
      5843u, 11319u, 18863u};

  for (std::uint32_t size : fixed_sizes) {
    for (unsigned trial = 0; trial < 128u; ++trial) {
      const std::size_t words =
          (static_cast<std::size_t>(size) + 63u) / 64u;
      std::vector<std::uint64_t> composite(words);
      for (std::uint64_t& word : composite)
        word = random();

      const std::vector<std::uint32_t> expected =
          scalar_scan(composite, size);
      std::vector<std::uint32_t> actual;
      gapcoin::combined_crt::extract_odd_candidates(
          composite.data(), size, &actual);
      const std::uint32_t counted =
          gapcoin::combined_crt::count_odd_candidates(
              composite.data(), size);
      if (actual != expected || counted != expected.size()) {
        std::cerr << "candidate scan mismatch at size " << size
                  << ", trial " << trial << "\n";
        return 1;
      }
    }
  }

  std::cout << "packed candidate scan differential test: PASS\n";
  return 0;
}

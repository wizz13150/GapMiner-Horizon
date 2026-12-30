// SPDX-License-Identifier: GPL-3.0-or-later
#ifndef GAPMINER_CRT_OFFSET_OPTIMIZER_H
#define GAPMINER_CRT_OFFSET_OPTIMIZER_H

#include <cstdint>
#include <vector>

struct CrtOffsetOptimizerConfig {
  std::vector<std::uint32_t> primes;
  std::uint32_t interval_size;
  std::vector<std::uint32_t> initial_offsets;
  std::uint32_t fixed_prefix;
  unsigned restarts;
  unsigned kicks;
  unsigned threads;
  std::uint64_t seed;
};

struct CrtOffsetOptimizerResult {
  std::vector<std::uint32_t> offsets;
  std::uint32_t initial_survivors;
  std::uint32_t survivors;
  std::uint64_t evaluated_residues;
  std::uint64_t accepted_moves;
  double elapsed_seconds;
};

class CrtOffsetOptimizer {
 public:
  // `offsets[j]` is the first non-negative x for which prime[j] divides
  // base+x. Prime 2 is pinned to offset 0 so the final CRT base is even.
  static CrtOffsetOptimizerResult optimize(
      const CrtOffsetOptimizerConfig& config);
};

#endif

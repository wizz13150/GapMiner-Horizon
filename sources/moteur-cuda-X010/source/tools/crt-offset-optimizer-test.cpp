// SPDX-License-Identifier: GPL-3.0-or-later
#include "../src/CrtOffsetOptimizer.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <limits>
#include <vector>

std::uint32_t survivor_count(
    std::uint32_t size,
    const std::vector<std::uint32_t>& primes,
    const std::vector<std::uint32_t>& offsets) {
  std::vector<bool> covered(size, false);
  for (std::size_t j = 0; j < primes.size(); ++j)
    for (std::uint32_t x = offsets[j]; x < size; x += primes[j])
      covered[x] = true;
  return static_cast<std::uint32_t>(
      std::count(covered.begin(), covered.end(), false));
}

void assert_direct_recount(const CrtOffsetOptimizerConfig& config,
                           const CrtOffsetOptimizerResult& result) {
  assert(result.offsets.size() == config.primes.size());
  assert(result.offsets[0] == 0);
  for (std::size_t j = 0; j < config.primes.size(); ++j)
    assert(result.offsets[j] < config.primes[j]);
  assert(survivor_count(config.interval_size, config.primes,
                        result.offsets) == result.survivors);
}

void assert_reproducible(CrtOffsetOptimizerConfig config) {
  const unsigned thread_counts[] = {1, 2, 4};
  CrtOffsetOptimizerResult baseline;
  for (std::size_t i = 0;
       i < sizeof(thread_counts) / sizeof(thread_counts[0]); ++i) {
    config.threads = thread_counts[i];
    const CrtOffsetOptimizerResult result =
        CrtOffsetOptimizer::optimize(config);
    assert_direct_recount(config, result);
    if (i == 0) {
      baseline = result;
    } else {
      assert(result.survivors == baseline.survivors);
      assert(result.offsets == baseline.offsets);
      assert(result.evaluated_residues == baseline.evaluated_residues);
      assert(result.accepted_moves == baseline.accepted_moves);
    }
  }
}

void brute_force_best(const CrtOffsetOptimizerConfig& config,
                      std::size_t index,
                      std::vector<std::uint32_t>* offsets,
                      std::uint32_t* best) {
  const std::size_t first_movable =
      std::max<std::size_t>(1, config.fixed_prefix);
  if (index == config.primes.size()) {
    *best = std::min(*best, survivor_count(config.interval_size,
                                            config.primes, *offsets));
    return;
  }
  if (index < first_movable) {
    (*offsets)[index] = 0;
    brute_force_best(config, index + 1, offsets, best);
    return;
  }
  for (std::uint32_t offset = 0; offset < config.primes[index]; ++offset) {
    (*offsets)[index] = offset;
    brute_force_best(config, index + 1, offsets, best);
  }
}

void assert_matches_brute_force(CrtOffsetOptimizerConfig config) {
  std::vector<std::uint32_t> offsets(config.primes.size(), 0);
  std::uint32_t best = std::numeric_limits<std::uint32_t>::max();
  brute_force_best(config, 0, &offsets, &best);
  const CrtOffsetOptimizerResult result =
      CrtOffsetOptimizer::optimize(config);
  assert(result.survivors == best);
  assert_direct_recount(config, result);
}

int main() {
  CrtOffsetOptimizerConfig config;
  config.primes = {2, 3, 5, 7};
  config.interval_size = 40;
  config.fixed_prefix = 1;
  config.restarts = 32;
  config.kicks = 128;
  config.threads = 1;
  config.seed = 0x4352545f54455354ULL;

  const CrtOffsetOptimizerResult result =
      CrtOffsetOptimizer::optimize(config);
  assert_direct_recount(config, result);
  assert_matches_brute_force(config);
  assert_reproducible(config);

  CrtOffsetOptimizerConfig second_small = config;
  second_small.primes = {2, 3, 5};
  second_small.interval_size = 29;
  second_small.restarts = 12;
  second_small.kicks = 32;
  second_small.seed = 0x4352545f534d414cULL;
  assert_matches_brute_force(second_small);
  assert_reproducible(second_small);

  CrtOffsetOptimizerConfig unseeded_fixed = second_small;
  unseeded_fixed.fixed_prefix = 2;
  unseeded_fixed.seed = 0x4352545f46495845ULL;
  assert_matches_brute_force(unseeded_fixed);
  assert_reproducible(unseeded_fixed);

  CrtOffsetOptimizerConfig seeded;
  seeded.primes = {2, 3, 5, 7, 11};
  seeded.interval_size = 91;
  seeded.initial_offsets = {0, 1, 2, 3, 4};
  seeded.fixed_prefix = 2;
  seeded.restarts = 48;
  seeded.kicks = 96;
  seeded.threads = 1;
  seeded.seed = 0x4352545f53454544ULL;
  const std::uint32_t seeded_initial =
      survivor_count(seeded.interval_size, seeded.primes,
                     seeded.initial_offsets);
  const CrtOffsetOptimizerResult seeded_result =
      CrtOffsetOptimizer::optimize(seeded);
  assert(seeded_result.initial_survivors == seeded_initial);
  assert(seeded_result.survivors <= seeded_initial);
  assert(seeded_result.offsets[1] == seeded.initial_offsets[1]);
  assert_direct_recount(seeded, seeded_result);
  assert_reproducible(seeded);

  std::cout << "CRT offset optimizer exact-oracle test: PASS "
            << "(survivors=" << result.survivors
            << ", seeded_survivors=" << seeded_result.survivors
            << ", threads=1/2/4 identical)\n";
}

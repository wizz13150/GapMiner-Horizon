#include "../src/MinimumMeritCompositeFrontier.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace mm = gapminer::minimum_merit;

namespace {

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

bool is_prime(std::uint64_t value) {
  if (value < 2u) return false;
  if ((value & 1u) == 0u) return value == 2u;
  for (std::uint64_t divisor = 3u;
       divisor <= value / divisor; divisor += 2u) {
    if (value % divisor == 0u) return false;
  }
  return true;
}

std::uint64_t small_factor(std::uint64_t value) {
  for (std::uint64_t divisor = 3u; divisor <= 997u; divisor += 2u) {
    if (value % divisor == 0u) return divisor;
  }
  return 0u;
}

std::uint64_t previous_prime(std::uint64_t value) {
  if ((value & 1u) == 0u) --value;
  while (!is_prime(value)) value -= 2u;
  return value;
}

std::uint64_t next_prime(std::uint64_t value) {
  if ((value & 1u) == 0u) ++value;
  while (!is_prime(value)) value += 2u;
  return value;
}

std::vector<mm::CandidateGapBracket> exhaustive(
    std::uint64_t left,
    std::uint64_t right,
    const std::vector<std::uint64_t>& candidates,
    std::uint64_t safe) {
  std::vector<std::uint64_t> primes{left};
  for (const std::uint64_t value : candidates) {
    if (is_prime(value)) primes.push_back(value);
  }
  primes.push_back(right);
  std::vector<mm::CandidateGapBracket> result;
  for (std::size_t i = 1u; i < primes.size(); ++i) {
    if (primes[i] - primes[i - 1u] > safe)
      result.push_back({primes[i - 1u], primes[i]});
  }
  return result;
}

void run_case(std::uint64_t origin,
              std::size_t count,
              std::uint64_t safe,
              std::uint64_t salt,
              std::uint64_t* checks,
              mm::CompositeFrontierStats* totals) {
  if ((origin & 1u) == 0u) ++origin;
  const std::uint64_t left = previous_prime(origin - 2u);
  std::vector<std::uint64_t> candidates;
  std::vector<std::uint64_t> certificates;
  candidates.reserve(count);
  certificates.reserve(count);
  for (std::size_t i = 0u; i < count; ++i) {
    const std::uint64_t value = origin + 2u * i;
    candidates.push_back(value);
    const std::uint64_t factor = small_factor(value);
    // Deliberately leave one quarter of exact composites unresolved. A clear
    // certificate cell must never be interpreted as prime.
    certificates.push_back(
        factor != 0u && ((i + salt) & 3u) != 0u ? factor : 0u);
  }
  const std::uint64_t right =
      next_prime(candidates.back() + 2u);
  const auto expected = exhaustive(left, right, candidates, safe);
  const auto observed = mm::certificate_first_composite_frontier(
      left, right, candidates, certificates,
      [safe](std::uint64_t) { return safe; },
      [&](const std::vector<std::size_t>& indices,
          const std::vector<std::uint64_t>& positions) {
        require(indices.size() == positions.size(), "batch identity size drift");
        std::vector<std::uint8_t> answers;
        answers.reserve(indices.size());
        for (std::size_t i = 0u; i < indices.size(); ++i) {
          require(positions[i] == candidates[indices[i]],
                  "batch candidate identity drift");
          answers.push_back(is_prime(positions[i]) ? 1u : 0u);
        }
        return answers;
      });
  require(observed.gaps_to_examine == expected,
          "composite frontier differs from exhaustive output");
  require(observed.stats.generated_candidates == count,
          "generated count mismatch");
  require(observed.stats.completed_candidates == count,
          "terminal conservation mismatch");
  require(observed.stats.oracle_tested <= count,
          "oracle work exceeds baseline");
  *checks += count + expected.size() + 1u;
  totals->generated_candidates += observed.stats.generated_candidates;
  totals->completed_candidates += observed.stats.completed_candidates;
  totals->factor_certified += observed.stats.factor_certified;
  totals->oracle_tested += observed.stats.oracle_tested;
  totals->oracle_primes += observed.stats.oracle_primes;
  totals->oracle_composites += observed.stats.oracle_composites;
  totals->range_skipped += observed.stats.range_skipped;
  totals->certified_brackets += observed.stats.certified_brackets;
  totals->emitted_brackets += observed.stats.emitted_brackets;
  totals->batch_launches += observed.stats.batch_launches;
  totals->maximum_batch =
      std::max(totals->maximum_batch, observed.stats.maximum_batch);
}

}  // namespace

int main(int argc, char** argv) {
  try {
    unsigned seconds = 30u;
    if (argc == 3 && std::string(argv[1]) == "--seconds") {
      seconds = static_cast<unsigned>(std::stoul(argv[2]));
      if (seconds < 30u || seconds > 60u)
        throw std::invalid_argument("--seconds must be in 30..60");
    } else if (argc != 1) {
      throw std::invalid_argument("usage: test [--seconds 30..60]");
    }

    // Hostile certificate validation: a non-divisor and a self-factor both
    // fail closed before the frontier can consume them.
    for (const std::uint64_t bad_factor : {5u, 101u}) {
      bool rejected = false;
      try {
        (void)mm::certificate_first_composite_frontier(
            97u, 103u, std::vector<std::uint64_t>{101u},
            std::vector<std::uint64_t>{bad_factor},
            [](std::uint64_t) { return 64u; },
            [](const std::vector<std::size_t>&,
               const std::vector<std::uint64_t>&) {
              return std::vector<std::uint8_t>{1u};
            });
      } catch (const std::invalid_argument&) {
        rejected = true;
      }
      require(rejected, "invalid factor certificate was accepted");
    }

    const auto begin = std::chrono::steady_clock::now();
    const auto deadline = begin + std::chrono::seconds(seconds);
    std::uint64_t checks = 0u;
    std::uint64_t rounds = 0u;
    mm::CompositeFrontierStats totals;
    do {
      for (unsigned case_index = 0u; case_index < 16u; ++case_index) {
        const std::uint64_t origin =
            UINT64_C(1000001) + rounds * UINT64_C(40000) +
            case_index * UINT64_C(2300);
        const std::uint64_t safe =
            case_index % 4u == 0u ? 16u
            : case_index % 4u == 1u ? 64u
            : case_index % 4u == 2u ? 7000u
                                    : 12000u;
        run_case(origin, 1024u, safe,
                 rounds + case_index, &checks, &totals);
      }
      ++rounds;
    } while (std::chrono::steady_clock::now() < deadline);

    const double wall = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - begin).count();
    require(wall >= static_cast<double>(seconds), "runtime floor violated");
    require(totals.generated_candidates == totals.completed_candidates,
            "aggregate terminal conservation mismatch");
    require(totals.oracle_tested < totals.generated_candidates,
            "aggregate oracle work was not reduced");
    require(totals.factor_certified != 0u && totals.range_skipped != 0u &&
                totals.oracle_primes != 0u && totals.emitted_brackets != 0u,
            "contract did not exercise every terminal/output class");
    const double avoided = 100.0 *
        static_cast<double>(totals.generated_candidates -
                            totals.oracle_tested) /
        static_cast<double>(totals.generated_candidates);
    std::cout << "MINIMUM_MERIT_COMPOSITE_FRONTIER status=PASS checks="
              << checks << " rounds=" << rounds
              << " wall_seconds=" << wall
              << " generated=" << totals.generated_candidates
              << " completed=" << totals.completed_candidates
              << " factor_certified=" << totals.factor_certified
              << " oracle_tested=" << totals.oracle_tested
              << " oracle_primes=" << totals.oracle_primes
              << " oracle_composites=" << totals.oracle_composites
              << " range_skipped=" << totals.range_skipped
              << " emitted=" << totals.emitted_brackets
              << " batches=" << totals.batch_launches
              << " max_batch=" << totals.maximum_batch
              << " avoided_percent=" << avoided << '\n';
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    std::cerr << "MINIMUM_MERIT_COMPOSITE_FRONTIER status=FAIL reason="
              << error.what() << '\n';
    return EXIT_FAILURE;
  }
}

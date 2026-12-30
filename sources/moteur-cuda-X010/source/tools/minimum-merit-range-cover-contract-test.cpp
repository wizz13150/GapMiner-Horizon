#include "../src/MinimumMeritRangeCover.h"

#include <algorithm>
#include <chrono>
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

std::vector<mm::CandidateGapBracket> exhaustive_reference(
    std::uint64_t left,
    std::uint64_t right,
    const std::vector<std::uint64_t>& candidates,
    const std::vector<std::uint8_t>& is_prime,
    std::uint64_t (*safe_span)(std::uint64_t)) {
  std::vector<std::uint64_t> primes{left};
  for (std::size_t i = 0; i < candidates.size(); ++i) {
    if (is_prime[i] != 0u) primes.push_back(candidates[i]);
  }
  primes.push_back(right);
  std::vector<mm::CandidateGapBracket> result;
  for (std::size_t i = 1u; i < primes.size(); ++i) {
    if (primes[i] - primes[i - 1u] > safe_span(primes[i - 1u]))
      result.push_back({primes[i - 1u], primes[i]});
  }
  return result;
}

std::uint64_t boundary_220(std::uint64_t) { return 220u; }
std::uint64_t constant_m22(std::uint64_t) { return 7000u; }
std::uint64_t variable_span(std::uint64_t left) {
  return 6000u + ((left / 4096u) & 31u) * 64u;
}

void run_case(std::uint64_t left,
              std::uint64_t right,
              const std::vector<std::uint64_t>& candidates,
              const std::vector<std::uint8_t>& truth,
              std::uint64_t (*safe_span)(std::uint64_t),
              std::uint64_t* checks,
              std::uint64_t* oracle_calls,
              std::uint64_t* baseline_calls,
              std::uint64_t* skipped) {
  require(candidates.size() == truth.size(), "truth size mismatch");
  const auto expected = exhaustive_reference(
      left, right, candidates, truth, safe_span);
  const auto observed = mm::certificate_first_range_cover(
      left, right, candidates, safe_span,
      [&](std::size_t index, std::uint64_t position) {
        require(position == candidates[index], "oracle identity drift");
        return truth[index] != 0u;
      });
  require(observed.gaps_to_examine == expected,
          "certificate-first output differs from exhaustive output");
  require(observed.stats.oracle_calls <= candidates.size(),
          "oracle called more than once per survivor");
  require(observed.stats.oracle_calls +
              observed.stats.skipped_unknown_candidates <=
          candidates.size(),
          "range-cover accounting exceeds survivor count");
  *checks += candidates.size() + expected.size() + 1u;
  *oracle_calls += observed.stats.oracle_calls;
  *baseline_calls += candidates.size();
  *skipped += observed.stats.skipped_unknown_candidates;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    unsigned seconds = 30u;
    if (argc == 3 && std::string(argv[1]) == "--seconds") {
      seconds = static_cast<unsigned>(std::stoul(argv[2]));
      if (seconds < 20u || seconds > 60u)
        throw std::invalid_argument("--seconds must be in 20..60");
    } else if (argc != 1) {
      throw std::invalid_argument("usage: test [--seconds 20..60]");
    }

    std::uint64_t checks = 0u;
    std::uint64_t oracle_calls = 0u;
    std::uint64_t baseline_calls = 0u;
    std::uint64_t skipped = 0u;

    // Hostile deterministic boundaries: no interior prime, every survivor
    // prime, and primes immediately around the certificate boundary.
    {
      const std::vector<std::uint64_t> c{20u, 40u, 60u, 80u, 100u,
                                         120u, 140u, 160u, 180u, 200u};
      run_case(0u, 400u, c, std::vector<std::uint8_t>(c.size(), 0u),
               boundary_220, &checks, &oracle_calls, &baseline_calls,
               &skipped);
      run_case(0u, 400u, c, std::vector<std::uint8_t>(c.size(), 1u),
               boundary_220, &checks, &oracle_calls, &baseline_calls,
               &skipped);
      std::vector<std::uint8_t> edge(c.size(), 0u);
      edge[4] = 1u;
      edge[5] = 1u;
      run_case(0u, 400u, c, edge, boundary_220, &checks,
               &oracle_calls, &baseline_calls, &skipped);
    }

    const auto begin = std::chrono::steady_clock::now();
    const auto deadline = begin + std::chrono::seconds(seconds);
    std::uint64_t state = UINT64_C(0x243f6a8885a308d3);
    do {
      for (unsigned case_index = 0u; case_index < 128u; ++case_index) {
        std::vector<std::uint64_t> candidates;
        std::vector<std::uint8_t> truth;
        candidates.reserve(2048u);
        truth.reserve(2048u);
        std::uint64_t position = 2u;
        for (unsigned i = 0u; i < 2048u; ++i) {
          state = state * UINT64_C(6364136223846793005) +
                  UINT64_C(1442695040888963407);
          position += 2u + 2u * ((state >> 17u) & 15u);
          candidates.push_back(position);
          // Roughly one canonical prime per 18 presieved survivors, with
          // adversarial local droughts injected by the high state bits.
          state = state * UINT64_C(2862933555777941757) +
                  UINT64_C(3037000493);
          bool prime = ((state >> 17u) % 18u) == 0u;
          if (((state >> 48u) & 31u) == 0u && (i & 63u) < 40u)
            prime = false;
          truth.push_back(prime ? 1u : 0u);
        }
        run_case(0u, position + 400u, candidates, truth,
                 (case_index & 1u) == 0u ? constant_m22 : variable_span,
                 &checks, &oracle_calls, &baseline_calls, &skipped);
      }
    } while (std::chrono::steady_clock::now() < deadline);

    const double wall = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - begin).count();
    require(wall >= static_cast<double>(seconds), "runtime floor violated");
    require(oracle_calls < baseline_calls, "no oracle work was avoided");
    const double avoided = baseline_calls == 0u
        ? 0.0
        : 100.0 * static_cast<double>(baseline_calls - oracle_calls) /
              static_cast<double>(baseline_calls);
    std::cout << "MINIMUM_MERIT_RANGE_COVER status=PASS checks=" << checks
              << " wall_seconds=" << wall
              << " oracle_calls=" << oracle_calls
              << " exhaustive_calls=" << baseline_calls
              << " avoided_percent=" << avoided
              << " skipped_unknown=" << skipped << '\n';
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    std::cerr << "MINIMUM_MERIT_RANGE_COVER status=FAIL reason="
              << error.what() << '\n';
    return EXIT_FAILURE;
  }
}

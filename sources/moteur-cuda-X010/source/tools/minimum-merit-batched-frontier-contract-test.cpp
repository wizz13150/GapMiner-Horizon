#include "../src/MinimumMeritBatchedFrontier.h"
#include "../src/PoWCore/src/PoWUtils.h"

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace mm = gapminer::minimum_merit;

namespace {

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

std::uint64_t q48(std::uint64_t integer, std::uint64_t fraction = 0u) {
  require(integer <= (std::numeric_limits<std::uint64_t>::max() >> 48u),
          "Q48 integer overflow");
  require(fraction < (UINT64_C(1) << 48u), "Q48 fraction overflow");
  return (integer << 48u) | fraction;
}

struct ExactRange {
  mm::BatchedFrontierRange input;
  std::uint64_t target_q48 = 0u;
  std::vector<std::uint8_t> truth;
  mpz_t left;

  ExactRange() { mpz_init(left); }
  ~ExactRange() { mpz_clear(left); }
  ExactRange(const ExactRange&) = delete;
  ExactRange& operator=(const ExactRange&) = delete;
};

void seed_value(mpz_t value, unsigned bits, std::uint64_t state) {
  mpz_set_ui(value, 0u);
  mpz_setbit(value, bits - 1u);
  mpz_setbit(value, 0u);
  for (unsigned i = 0u; i != 10u; ++i) {
    state = state * UINT64_C(6364136223846793005) +
            UINT64_C(1442695040888963407);
    mpz_setbit(value, 1u + static_cast<unsigned>(
        state % static_cast<std::uint64_t>(bits - 1u)));
  }
}

std::unique_ptr<ExactRange> make_exact_range(
    std::uint64_t identity,
    unsigned bits,
    std::uint64_t target_q48,
    std::uint64_t state,
    PoWUtils* utils) {
  std::unique_ptr<ExactRange> range(new ExactRange());
  range->input.identity = identity;
  range->input.left_anchor = 0u;
  range->input.left_proof = mm::EndpointProof::exact_prime;
  range->input.right_proof = mm::EndpointProof::exact_prime;
  range->target_q48 = target_q48;

  mpz_t seed;
  mpz_t right_seed;
  mpz_t right;
  mpz_t value;
  mpz_t delta;
  mpz_inits(seed, right_seed, right, value, delta, nullptr);
  seed_value(seed, bits, state);
  mpz_nextprime(range->left, seed);
  const std::uint64_t target_size =
      utils->target_size(range->left, target_q48);
  const std::uint64_t requested_width =
      std::max<std::uint64_t>(4096u, target_size * 2u + 128u);
  mpz_add_ui(right_seed, range->left,
             static_cast<unsigned long>(requested_width));
  mpz_nextprime(right, right_seed);
  mpz_sub(delta, right, range->left);
  require(mpz_fits_ulong_p(delta) != 0, "range width does not fit host offset");
  range->input.right_anchor =
      static_cast<std::uint64_t>(mpz_get_ui(delta));
  require((range->input.right_anchor & 1u) == 0u,
          "odd prime anchors must have an even delta");

  static const std::array<unsigned, 25> small_primes = {
      3u, 5u, 7u, 11u, 13u, 17u, 19u, 23u, 29u, 31u,
      37u, 41u, 43u, 47u, 53u, 59u, 61u, 67u, 71u, 73u,
      79u, 83u, 89u, 97u, 101u};
  for (std::uint64_t position = 2u;
       position < range->input.right_anchor;
       position += 2u) {
    std::uint64_t factor = 0u;
    for (const unsigned prime : small_primes) {
      const std::uint64_t residue =
          (static_cast<std::uint64_t>(mpz_fdiv_ui(range->left, prime)) +
           position % prime) % prime;
      if (residue == 0u) {
        factor = prime;
        break;
      }
    }
    range->input.candidates.push_back({position, factor});
    if (factor != 0u) {
      range->truth.push_back(0u);
    } else {
      mpz_add_ui(value, range->left, static_cast<unsigned long>(position));
      range->truth.push_back(
          mpz_probab_prime_p(value, 25) > 0 ? 1u : 0u);
    }
  }
  mpz_clears(delta, value, right, right_seed, seed, nullptr);
  return range;
}

std::vector<mm::CandidateGapBracket> exhaustive_unsafe_brackets(
    const ExactRange& range,
    PoWUtils* utils) {
  std::vector<std::uint64_t> primes;
  primes.push_back(range.input.left_anchor);
  for (std::size_t i = 0u; i < range.input.candidates.size(); ++i) {
    if (range.truth[i] != 0u)
      primes.push_back(range.input.candidates[i].position);
  }
  primes.push_back(range.input.right_anchor);

  std::vector<mm::CandidateGapBracket> expected;
  mpz_t left;
  mpz_init(left);
  for (std::size_t i = 1u; i < primes.size(); ++i) {
    mpz_add_ui(left, range.left, static_cast<unsigned long>(primes[i - 1u]));
    const auto certificate = mm::make_below_target_certificate(
        mm::RequestedMeritQ48(range.target_q48),
        utils->target_size(left, range.target_q48));
    if (primes[i] - primes[i - 1u] >
        certificate.greatest_rejectable_even_span) {
      expected.push_back({primes[i - 1u], primes[i]});
    }
  }
  mpz_clear(left);
  return expected;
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

    PoWUtils utils;
    const std::array<unsigned, 9> bit_widths = {
        270u, 320u, 384u, 512u, 768u, 1024u, 1280u, 512u, 768u};
    const std::array<std::uint64_t, 9> targets = {
        q48(22u), q48(30u), q48(22u), q48(30u), q48(22u),
        q48(30u), q48(22u), q48(0u, UINT64_C(1) << 47u),
        q48(0u, UINT64_C(1) << 47u)};
    std::vector<std::unique_ptr<ExactRange>> exact;
    std::vector<mm::BatchedFrontierRange> inputs;
    for (std::size_t i = 0u; i < bit_widths.size(); ++i) {
      exact.push_back(make_exact_range(
          1000u + i, bit_widths[i], targets[i],
          UINT64_C(0x9E3779B97F4A7C15) * (i + 1u), &utils));
      inputs.push_back(exact.back()->input);
    }

    // Missing anchor proof is never interpreted as a negative decision.
    mm::BatchedFrontierRange fallback;
    fallback.identity = 2000u;
    fallback.left_anchor = 0u;
    fallback.right_anchor = 10u;
    fallback.left_proof = mm::EndpointProof::unknown_or_probable;
    fallback.right_proof = mm::EndpointProof::exact_prime;
    fallback.candidates = {{2u, 0u}, {4u, 0u}, {6u, 0u}, {8u, 0u}};
    inputs.push_back(fallback);

    std::vector<std::vector<mm::CandidateGapBracket>> expected;
    for (const auto& range : exact)
      expected.push_back(exhaustive_unsafe_brackets(*range, &utils));

    mpz_t coordinate;
    mpz_init(coordinate);
    auto safe_span = [&](std::size_t range_index, std::uint64_t left) {
      if (range_index >= exact.size())
        return mm::CertifiedCoordinateSpan{false, 0u};
      mpz_add_ui(coordinate, exact[range_index]->left,
                 static_cast<unsigned long>(left));
      const std::uint64_t k = utils.target_size(
          coordinate, exact[range_index]->target_q48);
      const auto certificate = mm::make_below_target_certificate(
          mm::RequestedMeritQ48(exact[range_index]->target_q48), k);
      return mm::CertifiedCoordinateSpan{
          true, certificate.greatest_rejectable_even_span};
    };
    auto factor_validator = [&](std::size_t range_index,
                                std::size_t,
                                std::uint64_t position,
                                std::uint64_t factor) {
      if (range_index >= exact.size()) return false;
      return (static_cast<std::uint64_t>(
                  mpz_fdiv_ui(exact[range_index]->left,
                              static_cast<unsigned long>(factor))) +
              position % factor) % factor == 0u;
    };
    auto oracle = [&](const std::vector<mm::BatchedFrontierQuery>& queries) {
      std::vector<std::uint8_t> answers;
      answers.reserve(queries.size());
      for (const auto& query : queries) {
        require(query.range_index < exact.size(),
                "fallback range reached prime oracle");
        require(query.candidate_index <
                    exact[query.range_index]->truth.size(),
                "prime query index overflow");
        require(query.position ==
                    exact[query.range_index]
                        ->input.candidates[query.candidate_index].position,
                "prime query coordinate drift");
        answers.push_back(
            exact[query.range_index]->truth[query.candidate_index]);
      }
      return answers;
    };

    // One malformed exact factor must throw and disable the filter candidate.
    // The production caller must then route the untouched range to its
    // exhaustive path; the malformed certificate is never a reject decision.
    // This is checked before the timed finite replay.
    {
      std::vector<mm::BatchedFrontierRange> malformed(1u);
      malformed[0].identity = 1u;
      malformed[0].left_anchor = 0u;
      malformed[0].right_anchor = 8u;
      malformed[0].left_proof = mm::EndpointProof::exact_prime;
      malformed[0].right_proof = mm::EndpointProof::exact_prime;
      malformed[0].candidates = {{2u, 7u}};
      bool rejected = false;
      try {
        (void)mm::certificate_first_batched_frontier(
            malformed, 8u, 2u,
            [](std::size_t, std::uint64_t) {
              return mm::CertifiedCoordinateSpan{false, 0u};
            },
            [](std::size_t, std::size_t, std::uint64_t, std::uint64_t) {
              return false;
            },
            [](const std::vector<mm::BatchedFrontierQuery>& queries) {
              return std::vector<std::uint8_t>(queries.size(), 0u);
            });
      } catch (const std::invalid_argument&) {
        rejected = true;
      }
      require(rejected, "invalid factor certificate did not fail closed");
    }

    const auto begin = std::chrono::steady_clock::now();
    const auto deadline = begin + std::chrono::seconds(seconds);
    std::uint64_t rounds = 0u;
    mm::BatchedFrontierStats last_stats;
    do {
      const mm::BatchedFrontierResult result =
          mm::certificate_first_batched_frontier(
              inputs, 4096u, 8u, safe_span, factor_validator, oracle);
      require(result.ranges.size() == inputs.size(),
              "range result count mismatch");
      for (std::size_t r = 0u; r < exact.size(); ++r) {
        require(!result.ranges[r].fallback_exhaustive,
                "exact range unexpectedly fell back");
        require(result.ranges[r].gaps_to_examine == expected[r],
                "ordered unsafe bracket differential mismatch");
        require(result.ranges[r].ordered_terminals.size() ==
                    inputs[r].candidates.size(),
                "terminal ledger size mismatch");
        for (std::size_t i = 0u;
             i < result.ranges[r].ordered_terminals.size(); ++i) {
          require(result.ranges[r].ordered_terminals[i].candidate_index == i,
                  "terminal ledger order mismatch");
        }
      }
      const auto& fallback_result = result.ranges.back();
      require(fallback_result.fallback_exhaustive,
              "missing proof did not route to exhaustive control");
      require(fallback_result.ordered_terminals.size() ==
                  fallback.candidates.size(),
              "fallback terminal conservation mismatch");
      for (const auto& terminal : fallback_result.ordered_terminals) {
        require(terminal.kind ==
                    mm::FrontierTerminalKind::routed_to_exhaustive,
                "fallback candidate acquired a negative decision");
      }
      require(result.stats.completed_candidates ==
                  result.stats.generated_candidates,
              "global terminal conservation mismatch");
      require(result.stats.maximum_batch > 6u,
              "multi-range frontier did not exceed legacy tiny batch");
      require(result.stats.range_skipped > 0u &&
                  result.stats.oracle_tested > 0u,
              "contract did not exercise both skip and oracle paths");
      last_stats = result.stats;
      ++rounds;
    } while (std::chrono::steady_clock::now() < deadline);
    mpz_clear(coordinate);

    const double wall = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - begin).count();
    require(wall >= static_cast<double>(seconds), "runtime floor violated");
    const std::uint64_t avoided =
        last_stats.generated_candidates - last_stats.oracle_tested -
        last_stats.routed_to_exhaustive;
    std::cout
        << "MINIMUM_MERIT_BATCHED_FRONTIER status=PASS"
        << " ranges=" << inputs.size()
        << " rounds=" << rounds
        << " generated=" << last_stats.generated_candidates
        << " completed=" << last_stats.completed_candidates
        << " oracle_tested=" << last_stats.oracle_tested
        << " avoided=" << avoided
        << " maximum_batch=" << last_stats.maximum_batch
        << " launches=" << last_stats.batch_launches
        << " fallback_ranges=" << last_stats.fallback_ranges
        << " wall_seconds=" << wall << '\n';
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    std::cerr << "MINIMUM_MERIT_BATCHED_FRONTIER status=FAIL reason="
              << error.what() << '\n';
    return EXIT_FAILURE;
  }
}

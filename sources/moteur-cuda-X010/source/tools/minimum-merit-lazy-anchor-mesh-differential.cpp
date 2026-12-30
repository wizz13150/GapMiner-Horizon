#include "../src/MinimumMeritLazyAnchorMesh.h"
#include "../src/PoWCore/src/PoWUtils.h"
#include "../src/ScientificSearchTarget.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace mm = gapminer::minimum_merit;

namespace {

const char kPrimorial[] =
    "4537256214929832278320159810864229603125529382310666386381981807541745792186181037160896178046321340395764004807452678699031415026934730229082521540090";
const char kCanonicalRow[] =
    "1376308976837530464587073788665080065994016834650061562069080947091344379564327409220029141560111550986107820068449905776363503071397440163668490040495220843597126580925426309607711984683760046883438410419603573676950032091202305810";

constexpr std::uint64_t kFirstHazard = UINT64_C(2440);
constexpr std::size_t kFixtureRows = 8u;
constexpr unsigned kPrpRounds = 25u;

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

void set_decimal(mpz_t value, const char* text, const char* name) {
  if (mpz_set_str(value, text, 10) != 0)
    throw std::runtime_error(std::string("invalid frozen ") + name);
}

void add_u64(mpz_t output, mpz_srcptr base, std::uint64_t offset) {
  mpz_t delta;
  mpz_init(delta);
  mpz_import(delta, 1u, -1, sizeof(offset), 0, 0, &offset);
  mpz_set(output, base);
  mpz_add(output, output, delta);
  mpz_clear(delta);
}

std::vector<unsigned> primes_through(unsigned limit) {
  std::vector<bool> composite(limit + 1u, false);
  std::vector<unsigned> primes;
  for (unsigned value = 2u; value <= limit; ++value) {
    if (composite[value]) continue;
    if (value != 2u) primes.push_back(value);
    if (value <= limit / value) {
      for (unsigned multiple = value * value;
           multiple <= limit; multiple += value)
        composite[multiple] = true;
    }
  }
  return primes;
}

struct Fixture {
  std::uint64_t identity = 0u;
  std::uint64_t target_q48 = 0u;
  std::uint64_t domain_end_exclusive = 0u;
  mpz_t left;
  std::vector<unsigned> residues;

  Fixture() { mpz_init(left); }
  ~Fixture() { mpz_clear(left); }
  Fixture(const Fixture&) = delete;
  Fixture& operator=(const Fixture&) = delete;
};

struct FactorResult {
  std::uint64_t factor = 0u;
  std::uint64_t checks = 0u;
};

FactorResult find_factor(const Fixture& fixture,
                         const std::vector<unsigned>& primes,
                         std::uint64_t offset) {
  require(fixture.residues.size() == primes.size(),
          "fixture residue table mismatch");
  FactorResult result;
  for (std::size_t i = 0u; i < primes.size(); ++i) {
    ++result.checks;
    const std::uint64_t prime = primes[i];
    if ((static_cast<std::uint64_t>(fixture.residues[i]) +
         offset % prime) % prime == 0u) {
      result.factor = prime;
      break;
    }
  }
  return result;
}

struct GapRecord {
  std::uint64_t identity = 0u;
  std::uint64_t left = 0u;
  std::uint64_t right = 0u;
  std::uint64_t difficulty = 0u;

  bool operator==(const GapRecord& other) const {
    return identity == other.identity && left == other.left &&
           right == other.right && difficulty == other.difficulty;
  }
};

struct ArmStats {
  std::uint64_t coordinates = 0u;
  std::uint64_t factor_checks = 0u;
  std::uint64_t factor_hits = 0u;
  std::uint64_t prp_submitted = 0u;
  std::uint64_t prp_completed = 0u;
  double wall_seconds = 0.0;
};

std::uint64_t exact_difficulty(const Fixture& fixture,
                               std::uint64_t left,
                               std::uint64_t right,
                               PoWUtils* utils) {
  mpz_t absolute_left;
  mpz_t absolute_right;
  mpz_inits(absolute_left, absolute_right, nullptr);
  add_u64(absolute_left, fixture.left, left);
  add_u64(absolute_right, fixture.left, right);
  const std::uint64_t difficulty =
      utils->difficulty(absolute_left, absolute_right);
  mpz_clears(absolute_right, absolute_left, nullptr);
  return difficulty;
}

std::vector<GapRecord> exhaustive_control(
    const std::vector<std::unique_ptr<Fixture>>& fixtures,
    const std::vector<unsigned>& primes,
    ArmStats* stats) {
  PoWUtils utils;
  std::vector<GapRecord> gaps;
  const auto begin = std::chrono::steady_clock::now();
  mpz_t value;
  mpz_init(value);
  for (const auto& owned : fixtures) {
    const Fixture& fixture = *owned;
    std::uint64_t previous_prime = 0u;
    for (std::uint64_t offset = 2u;
         offset < fixture.domain_end_exclusive; offset += 2u) {
      ++stats->coordinates;
      const FactorResult factor = find_factor(fixture, primes, offset);
      stats->factor_checks += factor.checks;
      if (factor.factor != 0u) {
        ++stats->factor_hits;
        continue;
      }
      add_u64(value, fixture.left, offset);
      ++stats->prp_submitted;
      const bool prime = mpz_probab_prime_p(value, kPrpRounds) > 0;
      ++stats->prp_completed;
      if (!prime) continue;
      const std::uint64_t difficulty = exact_difficulty(
          fixture, previous_prime, offset, &utils);
      if (difficulty >= fixture.target_q48)
        gaps.push_back(
            {fixture.identity, previous_prime, offset, difficulty});
      previous_prime = offset;
    }
  }
  mpz_clear(value);
  stats->wall_seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - begin).count();
  return gaps;
}

void verify_coverage(const mm::LazyAnchorRange& input,
                     const mm::LazyAnchorRangeResult& output) {
  const std::uint64_t count =
      (input.domain_end_exclusive - input.left_anchor) / 2u - 1u;
  require(count <= 1000000u, "coverage fixture unexpectedly large");
  std::vector<std::uint8_t> covered(static_cast<std::size_t>(count), 0u);
  const auto mark = [&](std::uint64_t offset, std::uint8_t kind) {
    require(offset > input.left_anchor &&
                offset < input.domain_end_exclusive &&
                (offset & 1u) == 0u,
            "terminal offset outside coverage domain");
    const std::size_t index = static_cast<std::size_t>(
        (offset - input.left_anchor) / 2u - 1u);
    require(index < covered.size() && covered[index] == 0u,
            "terminal coverage overlap");
    covered[index] = kind;
  };
  for (const auto& terminal : output.probe_terminals)
    mark(terminal.offset, 1u);
  const auto mark_runs =
      [&](const std::vector<mm::LazyAnchorCertifiedSpan>& runs,
          std::uint8_t kind) {
    for (const auto& run : runs) {
      require(run.begin < run.end_exclusive,
              "empty terminal coverage run");
      for (std::uint64_t offset = run.begin;
           offset < run.end_exclusive; offset += 2u)
        mark(offset, kind);
    }
  };
  mark_runs(output.certified_unprobed, 2u);
  mark_runs(output.routed_unprobed, 3u);
  require(std::find(covered.begin(), covered.end(), 0u) == covered.end(),
          "terminal coverage hole");
}

void boundary_contracts() {
  const auto never_factor = [](std::size_t, std::uint64_t,
                               std::uint64_t) { return false; };
  const auto all_composite =
      [](const std::vector<mm::LazyAnchorProbeQuery>& queries) {
    return std::vector<mm::LazyAnchorProbeAnswer>(
        queries.size(),
        {mm::LazyAnchorProbeKind::oracle_composite, 0u, 0u});
  };

  std::vector<mm::LazyAnchorRange> missing = {
      {1u, 0u, 12u, mm::EndpointProof::unknown_or_probable}};
  const auto missing_result = mm::lazy_exact_anchor_mesh(
      missing, 2u, 8u,
      [](std::size_t, std::uint64_t) {
        return mm::LazyAnchorSafeSpan{true, 8u};
      }, never_factor, all_composite);
  require(missing_result.ranges[0].fallback_exhaustive &&
              missing_result.stats.routed_to_exhaustive == 5u,
          "missing anchor did not route untouched domain");
  verify_coverage(missing[0], missing_result.ranges[0]);

  std::vector<mm::LazyAnchorRange> wide = {
      {2u, UINT64_C(4294967296), UINT64_C(4294967320),
       mm::EndpointProof::exact_prime}};
  const auto wide_result = mm::lazy_exact_anchor_mesh(
      wide, 2u, 8u,
      [](std::size_t, std::uint64_t) {
        return mm::LazyAnchorSafeSpan{true, 8u};
      }, never_factor,
      [](const std::vector<mm::LazyAnchorProbeQuery>& queries) {
        std::vector<mm::LazyAnchorProbeAnswer> answers(
            queries.size(),
            {mm::LazyAnchorProbeKind::oracle_composite, 0u, 0u});
        if (!answers.empty())
          answers.back().kind = mm::LazyAnchorProbeKind::oracle_prime;
        return answers;
      });
  verify_coverage(wide[0], wide_result.ranges[0]);

  bool invalid_factor_rejected = false;
  try {
    std::vector<mm::LazyAnchorRange> malformed = {
        {3u, 0u, 12u, mm::EndpointProof::exact_prime}};
    (void)mm::lazy_exact_anchor_mesh(
        malformed, 2u, 8u,
        [](std::size_t, std::uint64_t) {
          return mm::LazyAnchorSafeSpan{true, 8u};
        }, never_factor,
        [](const std::vector<mm::LazyAnchorProbeQuery>& queries) {
          return std::vector<mm::LazyAnchorProbeAnswer>(
              queries.size(),
              {mm::LazyAnchorProbeKind::factor_composite, 7u, 1u});
        });
  } catch (const std::invalid_argument&) {
    invalid_factor_rejected = true;
  }
  require(invalid_factor_rejected,
          "invalid factor certificate was accepted");

  const auto k2 = mm::make_below_target_certificate(
      mm::RequestedMeritQ48(UINT64_C(1) << 48u), 2u);
  const auto k4 = mm::make_below_target_certificate(
      mm::RequestedMeritQ48(UINT64_C(1) << 48u), 4u);
  require(k2.greatest_rejectable_even_span == 0u &&
              k4.greatest_rejectable_even_span == 2u,
          "K boundary certificate drift");
}

}  // namespace

int main() {
  try {
    boundary_contracts();
    const std::vector<unsigned> sieve_primes = primes_through(4096u);
    const std::uint64_t m22 =
        gapminer::search_target::parse_q48("22");

    mpz_t primorial;
    mpz_t canonical_row;
    mpz_t row;
    mpz_t hazard_delta;
    mpz_inits(primorial, canonical_row, row, hazard_delta, nullptr);
    set_decimal(primorial, kPrimorial, "primorial");
    set_decimal(canonical_row, kCanonicalRow, "canonical row");

    PoWUtils utils;
    std::vector<std::unique_ptr<Fixture>> fixtures;
    std::vector<mm::LazyAnchorRange> inputs;
    for (std::size_t index = 0u; index < kFixtureRows; ++index) {
      std::unique_ptr<Fixture> fixture(new Fixture());
      fixture->identity = kFirstHazard + index;
      fixture->target_q48 = m22;
      mpz_set(row, canonical_row);
      mpz_set_ui(hazard_delta, static_cast<unsigned long>(index));
      mpz_addmul(row, primorial, hazard_delta);
#if __GNU_MP_VERSION > 6 || \
    (__GNU_MP_VERSION == 6 && __GNU_MP_VERSION_MINOR >= 3)
      require(mpz_prevprime(fixture->left, row) != 0,
              "fixture left anchor was not found");
#else
#error "lazy anchor fixture requires GMP 6.3 or newer"
#endif
      require(mpz_probab_prime_p(fixture->left, kPrpRounds) > 0,
              "fixture left anchor is not prime");
      const std::uint64_t target_size =
          utils.target_size(fixture->left, m22);
      require(target_size > 2u &&
                  target_size <=
                      ((std::numeric_limits<std::uint64_t>::max)() -
                       128u) / 2u,
              "fixture target size is invalid");
      std::uint64_t width = (std::max<std::uint64_t>)(
          2u * target_size + 128u, UINT64_C(32768));
      width = (width + 1u) & ~UINT64_C(1);
      fixture->domain_end_exclusive = width + 2u;
      fixture->residues.reserve(sieve_primes.size());
      for (const unsigned prime : sieve_primes)
        fixture->residues.push_back(
            static_cast<unsigned>(mpz_fdiv_ui(fixture->left, prime)));
      inputs.push_back({fixture->identity, 0u,
                        fixture->domain_end_exclusive,
                        mm::EndpointProof::exact_prime});
      fixtures.push_back(std::move(fixture));
    }
    mpz_clears(hazard_delta, row, canonical_row, primorial, nullptr);

    ArmStats control_stats;
    const std::vector<GapRecord> expected =
        exhaustive_control(fixtures, sieve_primes, &control_stats);
    require(control_stats.prp_submitted == control_stats.prp_completed,
            "control PRP conservation mismatch");

    mpz_t coordinate;
    mpz_init(coordinate);
    auto safe_span = [&](std::size_t range_index, std::uint64_t left) {
      require(range_index < fixtures.size(), "safe-span range overflow");
      add_u64(coordinate, fixtures[range_index]->left, left);
      const std::uint64_t k =
          utils.target_size(coordinate, fixtures[range_index]->target_q48);
      const auto certificate = mm::make_below_target_certificate(
          mm::RequestedMeritQ48(fixtures[range_index]->target_q48), k);
      return mm::LazyAnchorSafeSpan{
          certificate.greatest_rejectable_even_span >= 2u,
          certificate.greatest_rejectable_even_span};
    };
    auto factor_validator = [&](std::size_t range_index,
                                std::uint64_t offset,
                                std::uint64_t factor) {
      require(range_index < fixtures.size(), "factor range overflow");
      add_u64(coordinate, fixtures[range_index]->left, offset);
      return factor > 1u && mpz_cmp_ui(coordinate, factor) > 0 &&
             mpz_fdiv_ui(coordinate,
                         static_cast<unsigned long>(factor)) == 0u;
    };
    auto probe =
        [&](const std::vector<mm::LazyAnchorProbeQuery>& queries) {
      std::vector<mm::LazyAnchorProbeAnswer> answers;
      answers.reserve(queries.size());
      for (const auto& query : queries) {
        require(query.range_index < fixtures.size(),
                "probe range overflow");
        require(query.range_identity ==
                    fixtures[query.range_index]->identity,
                "probe identity drift");
        const Fixture& fixture = *fixtures[query.range_index];
        const FactorResult factor =
            find_factor(fixture, sieve_primes, query.offset);
        if (factor.factor != 0u) {
          answers.push_back(
              {mm::LazyAnchorProbeKind::factor_composite,
               factor.factor, factor.checks});
          continue;
        }
        add_u64(coordinate, fixture.left, query.offset);
        const bool prime =
            mpz_probab_prime_p(coordinate, kPrpRounds) > 0;
        answers.push_back(
            {prime ? mm::LazyAnchorProbeKind::oracle_prime
                   : mm::LazyAnchorProbeKind::oracle_composite,
             0u, factor.checks});
      }
      return answers;
    };

    const auto candidate_begin = std::chrono::steady_clock::now();
    const mm::LazyAnchorMeshResult candidate =
        mm::lazy_exact_anchor_mesh(
            inputs, 16u, 4096u, safe_span, factor_validator, probe);
    const double candidate_wall = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - candidate_begin).count();
    mpz_clear(coordinate);

    require(candidate.ranges.size() == fixtures.size(),
            "candidate range count mismatch");
    std::vector<GapRecord> observed;
    for (std::size_t r = 0u; r < candidate.ranges.size(); ++r) {
      require(!candidate.ranges[r].fallback_exhaustive,
              "production fixture unexpectedly fell back");
      verify_coverage(inputs[r], candidate.ranges[r]);
      for (const auto& gap : candidate.ranges[r].gaps_to_examine) {
        const std::uint64_t difficulty = exact_difficulty(
            *fixtures[r], gap.left, gap.right, &utils);
        if (difficulty >= fixtures[r]->target_q48)
          observed.push_back(
              {fixtures[r]->identity, gap.left, gap.right, difficulty});
      }
    }
    require(observed == expected, "ordered canonical gap mismatch");
    require(candidate.stats.generated_coordinates ==
                control_stats.coordinates,
            "candidate/control domain mismatch");
    require(candidate.stats.completed_coordinates ==
                candidate.stats.generated_coordinates,
            "candidate terminal conservation mismatch");
    require(candidate.stats.maximum_expansion_level >= 3u &&
                candidate.stats.maximum_batch >= 64u,
            "candidate did not exercise hierarchical physical batches");
    require(control_stats.prp_submitted != 0u,
            "control performed no PRP work");

    const double prp_reduction = 1.0 -
        static_cast<double>(candidate.stats.oracle_tested) /
            static_cast<double>(control_stats.prp_submitted);
    const double coordinate_reduction = 1.0 -
        static_cast<double>(candidate.stats.coordinate_probes) /
            static_cast<double>(control_stats.coordinates);
    const bool causal_pass = prp_reduction >= 0.97 &&
                             coordinate_reduction >= 0.90;
    std::cout << std::fixed << std::setprecision(9)
              << "MINIMUM_MERIT_LAZY_ANCHOR_MESH status="
              << (causal_pass ? "PASS" : "REJECT_CAUSAL")
              << " ranges=" << fixtures.size()
              << " gaps=" << observed.size()
              << " control_coordinates=" << control_stats.coordinates
              << " candidate_coordinates="
              << candidate.stats.coordinate_probes
              << " coordinate_reduction_percent="
              << coordinate_reduction * 100.0
              << " control_factor_checks=" << control_stats.factor_checks
              << " candidate_factor_checks="
              << candidate.stats.factor_checks
              << " control_prp=" << control_stats.prp_submitted
              << " candidate_prp=" << candidate.stats.oracle_tested
              << " prp_reduction_percent=" << prp_reduction * 100.0
              << " anchors=" << candidate.stats.anchors_discovered
              << " certified=" << candidate.stats.certified_unprobed
              << " levels=" << candidate.stats.maximum_expansion_level
              << " max_batch=" << candidate.stats.maximum_batch
              << " control_wall_seconds=" << control_stats.wall_seconds
              << " candidate_wall_seconds=" << candidate_wall << '\n';
    return causal_pass ? EXIT_SUCCESS : 2;
  } catch (const std::exception& error) {
    std::cerr << "MINIMUM_MERIT_LAZY_ANCHOR_MESH status=FAIL reason="
              << error.what() << '\n';
    return EXIT_FAILURE;
  }
}


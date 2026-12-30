// SPDX-License-Identifier: GPL-3.0-or-later
// Exact host falsifier for a representation in which a residual CRT cell is
// either discharged by a proper-factor smooth-order obligation or remains OPEN
// for the unchanged Euler-Jacobi + GMP25 path.  A failed/unknown obligation is
// never interpreted as prime or composite.
#define main e03d_production_factor_event_screen_embedded_main
#include "e03d-production-factor-event-screen.cpp"
#undef main

#include <gmpxx.h>

#include <array>
#include <utility>

namespace {

constexpr std::uint32_t kProductionPrimeCount = 16000000u;
constexpr std::array<std::uint32_t, 3> kSmoothBounds = {{32u, 64u, 128u}};

struct ResidualCell {
  mpz_class value;
  std::uint32_t row = 0u;
  std::uint32_t rank = 0u;
  std::uint32_t offset = 0u;
};

struct AuthenticatedResidualDomain {
  std::vector<ResidualCell> cells;
  std::uint64_t total_cells = 0u;
  std::uint64_t prime_factor_covered = 0u;
  std::uint64_t factor_events = 0u;
  std::uint64_t duplicate_events = 0u;
  double prime_setup_seconds = 0.0;
  double factor_projection_seconds = 0.0;
};

void fnv_u64(std::uint64_t* hash, std::uint64_t value) {
  for (unsigned byte = 0u; byte < 8u; ++byte) {
    *hash ^= static_cast<unsigned char>(value & 0xffu);
    *hash *= UINT64_C(1099511628211);
    value >>= 8u;
  }
}

void fnv_mpz(std::uint64_t* hash, const mpz_class& value) {
  const std::size_t capacity =
      (mpz_sizeinbase(value.get_mpz_t(), 2) + 7u) / 8u;
  std::vector<unsigned char> bytes(capacity == 0u ? 1u : capacity, 0u);
  std::size_t written = 0u;
  mpz_export(bytes.data(), &written, -1, 1, 0, 0, value.get_mpz_t());
  fnv_u64(hash, static_cast<std::uint64_t>(written));
  for (std::size_t i = 0u; i < written; ++i) {
    *hash ^= bytes[i];
    *hash *= UINT64_C(1099511628211);
  }
}

AuthenticatedResidualDomain build_authenticated_residual_domain(
    const char* input) {
  AuthenticatedResidualDomain result;
  ChineseSet crt(input);

  mpz_class expected_offset(
      "1875887105388069727102807378323960833605233627723301608833057066344822268455813619811410296880504231616067621752626649177623607359432552257732935422260");
  if (mpz_cmp(crt.mpz_offset, expected_offset.get_mpz_t()) != 0)
    throw std::runtime_error("official CRT offset mismatch");

  const auto prime_begin = std::chrono::steady_clock::now();
  const std::vector<std::uint32_t> primes =
      generate_first_primes(kProductionPrimeCount);
  result.prime_setup_seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - prime_begin).count();
  if (primes.size() != kProductionPrimeCount || primes.front() != 2u ||
      primes[kCrtPrimeCount] != 379u || primes.back() != 295075147u)
    throw std::runtime_error("production 16M-prime universe mismatch");

  const std::vector<std::uint32_t> ranks =
      authenticated_sparse_ranks(crt, primes);
  std::vector<int> rank_by_offset(kScanEnd, -1);
  for (std::size_t rank = 0u; rank < ranks.size(); ++rank)
    rank_by_offset[ranks[rank]] = static_cast<int>(rank);

  const mpz_class primorial(kPrimorial);
  const mpz_class canonical_row(kCanonicalRow);
  std::vector<std::uint32_t> base_residues(primes.size(), 0u);
  std::vector<std::uint32_t> step_residues(primes.size(), 0u);
  for (std::size_t i = 0u; i < primes.size(); ++i) {
    base_residues[i] = static_cast<std::uint32_t>(
        mpz_fdiv_ui(canonical_row.get_mpz_t(), primes[i]));
    step_residues[i] = static_cast<std::uint32_t>(
        mpz_fdiv_ui(primorial.get_mpz_t(), primes[i]));
  }

  std::vector<std::uint32_t> witnesses(
      static_cast<std::size_t>(kRowCount) * ranks.size(), 0u);
  const auto projection_begin = std::chrono::steady_clock::now();
  for (std::uint32_t prime_index = kCrtPrimeCount;
       prime_index < primes.size(); ++prime_index) {
    const std::uint32_t prime = primes[prime_index];
    const std::uint32_t step = step_residues[prime_index];
    std::uint32_t row_residue = base_residues[prime_index];
    for (std::uint32_t row = 0u; row < kRowCount; ++row) {
      const std::uint32_t target =
          row_residue == 0u ? 0u : prime - row_residue;
      for (std::uint32_t offset = target; offset < kScanEnd;) {
        if (offset >= kScanBegin) {
          const int rank = rank_by_offset[offset];
          if (rank >= 0) {
            ++result.factor_events;
            const std::size_t cell =
                static_cast<std::size_t>(row) * ranks.size() +
                static_cast<std::size_t>(rank);
            if (witnesses[cell] == 0u)
              witnesses[cell] = prime;
            else
              ++result.duplicate_events;
          }
        }
        if (prime > (kScanEnd - 1u) - offset)
          break;
        offset += prime;
      }
      row_residue = static_cast<std::uint32_t>(
          (static_cast<std::uint64_t>(row_residue) + step) % prime);
    }
  }
  result.factor_projection_seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - projection_begin).count();
  result.total_cells = witnesses.size();

  for (std::uint32_t row = 0u; row < kRowCount; ++row) {
    const mpz_class row_value = canonical_row + primorial * row;
    for (std::size_t rank = 0u; rank < ranks.size(); ++rank) {
      const std::size_t index =
          static_cast<std::size_t>(row) * ranks.size() + rank;
      const mpz_class candidate = row_value + ranks[rank];
      if (witnesses[index] != 0u) {
        ++result.prime_factor_covered;
        const std::uint32_t factor = witnesses[index];
        if (factor <= 1u || candidate <= factor ||
            mpz_divisible_ui_p(candidate.get_mpz_t(), factor) == 0)
          throw std::runtime_error("stored production factor is invalid");
      } else {
        ResidualCell cell;
        cell.value = candidate;
        cell.row = row;
        cell.rank = static_cast<std::uint32_t>(rank);
        cell.offset = ranks[rank];
        result.cells.push_back(std::move(cell));
      }
    }
  }
  if (result.prime_factor_covered + result.cells.size() !=
      result.total_cells)
    throw std::runtime_error("factor-field conservation mismatch");
  return result;
}

std::array<mpz_class, kSmoothBounds.size()> smooth_exponents() {
  std::array<mpz_class, kSmoothBounds.size()> result;
  mpz_class exponent(1u);
  std::uint32_t previous = 1u;
  for (std::size_t stage = 0u; stage < kSmoothBounds.size(); ++stage) {
    for (std::uint32_t value = previous + 1u;
         value <= kSmoothBounds[stage]; ++value) {
      mpz_lcm_ui(exponent.get_mpz_t(), exponent.get_mpz_t(), value);
    }
    result[stage] = exponent;
    previous = kSmoothBounds[stage];
  }
  return result;
}

struct ObligationResult {
  std::vector<mpz_class> factors;
  std::vector<std::uint32_t> discharged_stage;
  std::array<std::uint64_t, kSmoothBounds.size()> newly_discharged = {{0u, 0u, 0u}};
  std::array<double, kSmoothBounds.size()> stage_seconds = {{0.0, 0.0, 0.0}};
  std::uint64_t degenerate_gcd = 0u;
  std::uint64_t powm_calls = 0u;
  std::uint64_t gcd_calls = 0u;
};

ObligationResult run_smooth_order_obligations(
    const std::vector<ResidualCell>& cells,
    const std::array<mpz_class, kSmoothBounds.size()>& exponents) {
  ObligationResult result;
  result.factors.resize(cells.size());
  result.discharged_stage.assign(cells.size(), UINT32_MAX);
  std::vector<mpz_class> residues(cells.size(), mpz_class(2u));
  mpz_class previous_exponent(1u);

  for (std::size_t stage = 0u; stage < kSmoothBounds.size(); ++stage) {
    if (mpz_divisible_p(exponents[stage].get_mpz_t(),
                        previous_exponent.get_mpz_t()) == 0)
      throw std::runtime_error("smooth exponent chain is not nested");
    const mpz_class ratio = exponents[stage] / previous_exponent;
    const auto begin = std::chrono::steady_clock::now();
    for (std::size_t i = 0u; i < cells.size(); ++i) {
      if (result.discharged_stage[i] != UINT32_MAX)
        continue;
      mpz_powm(residues[i].get_mpz_t(), residues[i].get_mpz_t(),
               ratio.get_mpz_t(), cells[i].value.get_mpz_t());
      ++result.powm_calls;
      mpz_class difference = residues[i] - 1u;
      mpz_class factor;
      mpz_gcd(factor.get_mpz_t(), difference.get_mpz_t(),
              cells[i].value.get_mpz_t());
      ++result.gcd_calls;
      if (factor > 1u && factor < cells[i].value) {
        if (mpz_divisible_p(cells[i].value.get_mpz_t(),
                            factor.get_mpz_t()) == 0)
          throw std::runtime_error("smooth-order factor does not divide cell");
        result.factors[i] = factor;
        result.discharged_stage[i] = static_cast<std::uint32_t>(stage);
        ++result.newly_discharged[stage];
      } else if (factor == cells[i].value) {
        ++result.degenerate_gcd;
      } else if (factor != 1u) {
        throw std::runtime_error("invalid smooth-order gcd state");
      }
    }
    result.stage_seconds[stage] = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - begin).count();
    previous_exponent = exponents[stage];
  }
  return result;
}

struct ExactPathResult {
  std::vector<unsigned char> prime_decisions;
  std::uint64_t euler_tests = 0u;
  std::uint64_t euler_passes = 0u;
  std::uint64_t gmp25_tests = 0u;
  std::uint64_t primes = 0u;
  double seconds = 0.0;
};

ExactPathResult run_exact_path(
    const std::vector<ResidualCell>& cells,
    const std::vector<mpz_class>* discharged_factors) {
  ExactPathResult result;
  result.prime_decisions.assign(cells.size(), 0u);
  const auto begin = std::chrono::steady_clock::now();
  for (std::size_t i = 0u; i < cells.size(); ++i) {
    if (discharged_factors != NULL && (*discharged_factors)[i] != 0u)
      continue;
    ++result.euler_tests;
    if (!euler_jacobi_base2(cells[i].value.get_mpz_t()))
      continue;
    ++result.euler_passes;
    ++result.gmp25_tests;
    const bool probable_prime =
        mpz_probab_prime_p(cells[i].value.get_mpz_t(), 25) > 0;
    result.prime_decisions[i] = probable_prime ? 1u : 0u;
    result.primes += probable_prime ? 1u : 0u;
  }
  result.seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - begin).count();
  return result;
}

std::uint64_t obligation_ledger_hash(
    const std::vector<ResidualCell>& cells,
    const ObligationResult& obligations,
    const ExactPathResult& candidate) {
  std::uint64_t hash = UINT64_C(1469598103934665603);
  for (std::size_t i = 0u; i < cells.size(); ++i) {
    fnv_u64(&hash, cells[i].row);
    fnv_u64(&hash, cells[i].rank);
    fnv_u64(&hash, cells[i].offset);
    const bool discharged = obligations.factors[i] != 0u;
    fnv_u64(&hash, discharged ? 1u : 0u);
    fnv_u64(&hash, obligations.discharged_stage[i]);
    if (discharged)
      fnv_mpz(&hash, obligations.factors[i]);
    fnv_u64(&hash, candidate.prime_decisions[i]);
  }
  return hash;
}

}  // namespace

int main(int argc, char** argv) {
  const char* input = argument(argc, argv, "--input");
  if (input == NULL) {
    std::cerr << "usage: e03d-smooth-order-obligation-screen --input CRT\n";
    return 2;
  }

  const auto total_begin = std::chrono::steady_clock::now();
  try {
    const AuthenticatedResidualDomain domain =
        build_authenticated_residual_domain(input);
    const std::array<mpz_class, kSmoothBounds.size()> exponents =
        smooth_exponents();

    const ObligationResult obligations =
        run_smooth_order_obligations(domain.cells, exponents);
    const ExactPathResult candidate =
        run_exact_path(domain.cells, &obligations.factors);
    const ExactPathResult control = run_exact_path(domain.cells, NULL);

    if (candidate.prime_decisions != control.prime_decisions ||
        candidate.primes != control.primes)
      throw std::runtime_error("candidate/control exact prime decisions differ");

    std::uint64_t discharged = 0u;
    for (std::size_t i = 0u; i < obligations.factors.size(); ++i) {
      if (obligations.factors[i] == 0u)
        continue;
      ++discharged;
      if (control.prime_decisions[i] != 0u ||
          mpz_probab_prime_p(domain.cells[i].value.get_mpz_t(), 25) != 0)
        throw std::runtime_error("proper-factor obligation hit an oracle prime");
    }
    const std::uint64_t open = domain.cells.size() - discharged;
    if (discharged + open != domain.cells.size() ||
        candidate.euler_tests != open)
      throw std::runtime_error("obligation conservation mismatch");

    const double open_all_fraction =
        static_cast<double>(open) /
        static_cast<double>(domain.total_cells);
    const double discharged_residual_fraction =
        static_cast<double>(discharged) /
        static_cast<double>(domain.cells.size());
    const double obligation_seconds =
        obligations.stage_seconds[0] + obligations.stage_seconds[1] +
        obligations.stage_seconds[2];
    const double candidate_seconds = obligation_seconds + candidate.seconds;
    const double measured_speedup = control.seconds / candidate_seconds;
    const bool scale_gate = open * 100u <= domain.total_cells * 3u;
    const bool positive_delta = candidate_seconds < control.seconds;
    const char* status = scale_gate && positive_delta
                             ? "EXACT_PASS_SCALE_CANDIDATE"
                         : positive_delta
                             ? "EXACT_PASS_INCREMENTAL_CANDIDATE"
                             : "EXACT_PASS_CAUSAL_REJECT";
    const std::uint64_t ledger_hash =
        obligation_ledger_hash(domain.cells, obligations, candidate);
    const double total_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - total_begin).count();

    std::cout << std::fixed << std::setprecision(12)
              << "status=" << status
              << " prime_count=" << kProductionPrimeCount
              << " rows=" << kRowCount
              << " ranks_per_row=" << kExpectedRankCount
              << " total_cells=" << domain.total_cells
              << " prime_factor_covered=" << domain.prime_factor_covered
              << " residual_cells=" << domain.cells.size()
              << " smooth_discharged=" << discharged
              << " smooth_new_b32=" << obligations.newly_discharged[0]
              << " smooth_new_b64=" << obligations.newly_discharged[1]
              << " smooth_new_b128=" << obligations.newly_discharged[2]
              << " open=" << open
              << " open_all_fraction=" << open_all_fraction
              << " discharged_residual_fraction="
              << discharged_residual_fraction
              << " exact_primes=" << control.primes
              << " candidate_euler_tests=" << candidate.euler_tests
              << " control_euler_tests=" << control.euler_tests
              << " candidate_gmp25_tests=" << candidate.gmp25_tests
              << " control_gmp25_tests=" << control.gmp25_tests
              << " powm_calls=" << obligations.powm_calls
              << " gcd_calls=" << obligations.gcd_calls
              << " degenerate_gcd=" << obligations.degenerate_gcd
              << " exponent_bits_b32="
              << mpz_sizeinbase(exponents[0].get_mpz_t(), 2)
              << " exponent_bits_b64="
              << mpz_sizeinbase(exponents[1].get_mpz_t(), 2)
              << " exponent_bits_b128="
              << mpz_sizeinbase(exponents[2].get_mpz_t(), 2)
              << " stage_seconds_b32=" << obligations.stage_seconds[0]
              << " stage_seconds_b64=" << obligations.stage_seconds[1]
              << " stage_seconds_b128=" << obligations.stage_seconds[2]
              << " obligation_seconds=" << obligation_seconds
              << " candidate_fallback_seconds=" << candidate.seconds
              << " candidate_total_seconds=" << candidate_seconds
              << " control_total_seconds=" << control.seconds
              << " measured_speedup=" << measured_speedup
              << " prime_setup_seconds=" << domain.prime_setup_seconds
              << " factor_projection_seconds="
              << domain.factor_projection_seconds
              << " factor_events=" << domain.factor_events
              << " duplicate_factor_events=" << domain.duplicate_events
              << " obligation_ledger_fnv64=" << ledger_hash
              << " scale_gate_open_le_3pct=" << (scale_gate ? 1 : 0)
              << " positive_delta=" << (positive_delta ? 1 : 0)
              << " decision_mismatches=0 omitted=0 duplicated=0"
              << " total_seconds=" << total_seconds << '\n';
    return scale_gate && positive_delta ? 0 : positive_delta ? 4 : 3;
  } catch (const std::exception& error) {
    std::cerr << "E03d smooth-order obligation screen failed: "
              << error.what() << '\n';
    return 1;
  }
}

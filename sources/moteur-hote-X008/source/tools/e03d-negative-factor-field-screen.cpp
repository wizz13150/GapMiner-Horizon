// SPDX-License-Identifier: GPL-3.0-or-later
// Exact host-only screen for a changed factor-event representation:
// one Euler/Jacobi-incompatible proper divisor certifies the whole candidate
// negative.  This tool does not modify mining or production state.
#define main e03d_factor_event_embedded_main
#include "e03d-production-factor-event-screen.cpp"
#undef main

#include <cerrno>

namespace {

constexpr unsigned char kHasCompatible = 1u;
constexpr unsigned char kHasIncompatible = 2u;

struct NegativeFieldStats {
  std::uint64_t prime_visits = 0u;
  std::uint64_t factor_events = 0u;
  std::uint64_t factor_cells = 0u;
  std::uint64_t duplicate_events = 0u;
  std::uint64_t compatible_events = 0u;
  std::uint64_t incompatible_events = 0u;
  std::uint64_t any_compatible_cells = 0u;
  std::uint64_t any_incompatible_cells = 0u;
  std::uint64_t only_compatible_cells = 0u;
  std::uint64_t only_incompatible_cells = 0u;
  std::uint64_t mixed_cells = 0u;
  std::uint64_t representative_checks = 0u;
  std::uint64_t divisor_mismatches = 0u;
  std::uint64_t class_mismatches = 0u;
  std::uint64_t oracle_cells = 0u;
  std::uint64_t oracle_positives = 0u;
  std::uint64_t oracle_factored_positives = 0u;
  std::uint64_t oracle_negative_cells = 0u;
  std::uint64_t oracle_false_negatives = 0u;
  double project_seconds = 0.0;
  double verify_seconds = 0.0;
  double oracle_seconds = 0.0;
};

std::uint32_t field_parse_u32(const char* text, const char* name,
                              std::uint32_t minimum,
                              std::uint32_t maximum) {
  if (text == NULL || *text == '\0')
    throw std::invalid_argument(std::string("missing ") + name);
  errno = 0;
  char* end = NULL;
  const unsigned long long value = std::strtoull(text, &end, 10);
  if (errno != 0 || end == text || *end != '\0' || value < minimum ||
      value > maximum) {
    throw std::invalid_argument(std::string("invalid ") + name);
  }
  return static_cast<std::uint32_t>(value);
}

std::uint32_t field_modulo_search_euclid(std::uint32_t p,
                                         std::uint32_t a,
                                         std::uint32_t l,
                                         std::uint32_t r) {
  std::uint32_t stack_p[64];
  std::uint32_t stack_a[64];
  std::uint32_t stack_l[64];
  std::uint32_t depth = 0u;
  std::uint64_t result = 0u;
  if (a == 0u || l == 0u || l > r || r >= p)
    throw std::runtime_error("invalid negative-field Euclid domain");
  for (;;) {
    const std::uint32_t delta = r - l;
    if (a > (p >> 1u)) {
      l += delta;
      a = p - a;
      l = p - l;
    }
    const std::uint32_t l_div = (l - 1u) / a;
    const std::uint32_t l_mod = l - l_div * a;
    const std::uint32_t r_mod = l_mod + delta;
    if (r_mod >= a) {
      result = static_cast<std::uint64_t>(l_div) + 1u;
      break;
    }
    if (depth >= 64u)
      throw std::runtime_error("negative-field Euclid stack overflow");
    stack_p[depth] = p;
    stack_a[depth] = a;
    stack_l[depth] = l;
    ++depth;
    const std::uint32_t new_a = a - (p % a);
    p = a;
    a = new_a;
    l = l_mod;
    r = r_mod;
  }
  while (depth != 0u) {
    --depth;
    result = (result * stack_p[depth] + stack_l[depth] - 1u) /
                 stack_a[depth] +
             1u;
  }
  if (result > UINT32_MAX)
    throw std::runtime_error("negative-field Euclid result overflow");
  return static_cast<std::uint32_t>(result);
}

std::uint32_t field_pow_mod(std::uint32_t base, std::uint32_t exponent,
                            std::uint32_t modulus) {
  std::uint64_t result = 1u;
  std::uint64_t value = base % modulus;
  while (exponent != 0u) {
    if ((exponent & 1u) != 0u)
      result = result * value % modulus;
    value = value * value % modulus;
    exponent >>= 1u;
  }
  return static_cast<std::uint32_t>(result);
}

bool local_factor_compatible(std::uint32_t prime,
                             std::uint32_t n_mod_period,
                             std::uint32_t n_mod8) {
  if ((n_mod_period & 1u) == 0u)
    throw std::runtime_error("factor-field candidate must be odd");
  const std::uint32_t exponent_mod = (n_mod_period - 1u) / 2u;
  const std::uint32_t residue = field_pow_mod(2u, exponent_mod, prime);
  const bool positive_sign = n_mod8 == 1u || n_mod8 == 7u;
  return positive_sign ? residue == 1u : residue == prime - 1u;
}

void record_field_event(
    std::uint32_t row, std::uint32_t offset, std::uint32_t prime,
    std::uint32_t row_mod_period, std::uint32_t row_mod8,
    const std::vector<int>& rank_by_offset, std::size_t ranks_per_row,
    std::vector<unsigned char>* classes,
    std::vector<std::uint32_t>* first_factor,
    std::vector<std::uint32_t>* first_compatible,
    std::vector<std::uint32_t>* first_incompatible,
    NegativeFieldStats* stats) {
  if (offset < kScanBegin)
    return;
  if (offset >= kScanEnd)
    throw std::runtime_error("factor-field offset outside scan");
  const int rank = rank_by_offset[offset];
  if (rank < 0)
    return;

  const std::size_t cell = static_cast<std::size_t>(row) * ranks_per_row +
                           static_cast<std::size_t>(rank);
  ++stats->factor_events;
  if ((*first_factor)[cell] == 0u) {
    (*first_factor)[cell] = prime;
    ++stats->factor_cells;
  } else {
    ++stats->duplicate_events;
  }

  const std::uint32_t period = 2u * (prime - 1u);
  const std::uint32_t n_mod_period = static_cast<std::uint32_t>(
      (static_cast<std::uint64_t>(row_mod_period) + offset) % period);
  const std::uint32_t n_mod8 = (row_mod8 + offset) & 7u;
  const bool compatible =
      local_factor_compatible(prime, n_mod_period, n_mod8);
  if (compatible) {
    ++stats->compatible_events;
    (*classes)[cell] |= kHasCompatible;
    if ((*first_compatible)[cell] == 0u)
      (*first_compatible)[cell] = prime;
  } else {
    ++stats->incompatible_events;
    (*classes)[cell] |= kHasIncompatible;
    if ((*first_incompatible)[cell] == 0u)
      (*first_incompatible)[cell] = prime;
  }
}

NegativeFieldStats project_field(
    std::uint32_t rows, const std::vector<std::uint32_t>& primes,
    mpz_srcptr canonical_row, mpz_srcptr primorial,
    const std::vector<std::uint32_t>& base_residues,
    const std::vector<std::uint32_t>& step_residues,
    const std::vector<int>& rank_by_offset, std::size_t ranks_per_row,
    std::vector<unsigned char>* classes,
    std::vector<std::uint32_t>* first_factor,
    std::vector<std::uint32_t>* first_compatible,
    std::vector<std::uint32_t>* first_incompatible) {
  NegativeFieldStats stats;
  const std::size_t cells = static_cast<std::size_t>(rows) * ranks_per_row;
  classes->assign(cells, 0u);
  first_factor->assign(cells, 0u);
  first_compatible->assign(cells, 0u);
  first_incompatible->assign(cells, 0u);
  const auto started = std::chrono::steady_clock::now();
  const std::uint32_t limit = kScanEnd - 1u;

  for (std::uint32_t prime_index = kCrtPrimeCount;
       prime_index < primes.size(); ++prime_index) {
    ++stats.prime_visits;
    const std::uint32_t prime = primes[prime_index];
    const std::uint32_t step = step_residues[prime_index];
    if (step == 0u)
      throw std::runtime_error("post-CRT prime divides row step");
    const std::uint32_t period = 2u * (prime - 1u);
    const std::uint32_t period_base =
        static_cast<std::uint32_t>(mpz_fdiv_ui(canonical_row, period));
    const std::uint32_t period_step =
        static_cast<std::uint32_t>(mpz_fdiv_ui(primorial, period));
    const std::uint32_t base_mod8 =
        static_cast<std::uint32_t>(mpz_fdiv_ui(canonical_row, 8u));
    const std::uint32_t step_mod8 =
        static_cast<std::uint32_t>(mpz_fdiv_ui(primorial, 8u));

    if (prime <= limit) {
      std::uint32_t residue = base_residues[prime_index];
      std::uint32_t row_period = period_base;
      std::uint32_t row_mod8 = base_mod8;
      for (std::uint32_t row = 0u; row < rows; ++row) {
        std::uint32_t offset = residue == 0u ? 0u : prime - residue;
        while (offset < kScanEnd) {
          record_field_event(row, offset, prime, row_period, row_mod8,
                             rank_by_offset, ranks_per_row, classes,
                             first_factor, first_compatible,
                             first_incompatible, &stats);
          if (prime > limit - offset)
            break;
          offset += prime;
        }
        residue = static_cast<std::uint32_t>(
            (static_cast<std::uint64_t>(residue) + step) % prime);
        row_period = static_cast<std::uint32_t>(
            (static_cast<std::uint64_t>(row_period) + period_step) % period);
        row_mod8 = (row_mod8 + step_mod8) & 7u;
      }
      continue;
    }

    std::uint32_t modulo = static_cast<std::uint32_t>(
        (static_cast<std::uint64_t>(base_residues[prime_index]) + limit) %
        prime);
    const std::uint32_t initial_modulo = modulo;
    std::uint32_t row = 0u;
    while (row < rows) {
      if (modulo <= limit) {
        const std::uint32_t offset = limit - modulo;
        const std::uint32_t row_period = static_cast<std::uint32_t>(
            (static_cast<std::uint64_t>(period_base) +
             static_cast<std::uint64_t>(row) * period_step) %
            period);
        const std::uint32_t row_mod8 = static_cast<std::uint32_t>(
            (base_mod8 + static_cast<std::uint64_t>(row) * step_mod8) & 7u);
        record_field_event(row, offset, prime, row_period, row_mod8,
                           rank_by_offset, ranks_per_row, classes, first_factor,
                           first_compatible, first_incompatible, &stats);
        ++row;
        if (row >= rows)
          break;
        modulo += step;
        if (modulo >= prime)
          modulo -= prime;
        continue;
      }
      const std::uint32_t low = prime - modulo;
      const std::uint32_t high = low + limit;
      const std::uint32_t jump =
          field_modulo_search_euclid(prime, step, low, high);
      if (jump == 0u)
        throw std::runtime_error("negative-field Euclid made no progress");
      if (jump >= rows - row)
        break;
      row += jump;
      modulo = static_cast<std::uint32_t>(
          (static_cast<std::uint64_t>(step) * row + initial_modulo) % prime);
    }
  }

  stats.project_seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - started).count();
  return stats;
}

bool gmp_factor_compatible(mpz_srcptr candidate, std::uint32_t prime) {
  if (mpz_divisible_ui_p(candidate, prime) == 0)
    throw std::runtime_error("stored factor does not divide candidate");
  const unsigned long period = 2ul * (static_cast<unsigned long>(prime) - 1ul);
  const unsigned long n_mod_period = mpz_fdiv_ui(candidate, period);
  if ((n_mod_period & 1ul) == 0ul)
    throw std::runtime_error("GMP oracle candidate must be odd");
  const unsigned long exponent_mod = (n_mod_period - 1ul) / 2ul;

  mpz_t base;
  mpz_t modulus;
  mpz_t residue;
  mpz_t two;
  mpz_inits(base, modulus, residue, two, NULL);
  mpz_set_ui(base, 2u);
  mpz_set_ui(two, 2u);
  mpz_set_ui(modulus, prime);
  mpz_powm_ui(residue, base, exponent_mod, modulus);
  const int jacobi = mpz_jacobi(two, candidate);
  const bool compatible = jacobi == 1
      ? mpz_cmp_ui(residue, 1u) == 0
      : jacobi == -1 && mpz_cmp_ui(residue, prime - 1u) == 0;
  mpz_clears(two, residue, modulus, base, NULL);
  return compatible;
}

void verify_field(
    std::uint32_t rows, std::uint32_t oracle_rows,
    const std::vector<std::uint32_t>& ranks, mpz_srcptr canonical_row,
    mpz_srcptr primorial, const std::vector<unsigned char>& classes,
    const std::vector<std::uint32_t>& first_factor,
    const std::vector<std::uint32_t>& first_compatible,
    const std::vector<std::uint32_t>& first_incompatible,
    NegativeFieldStats* stats) {
  const auto verify_started = std::chrono::steady_clock::now();
  mpz_t row_value;
  mpz_t candidate;
  mpz_inits(row_value, candidate, NULL);
  for (std::uint32_t row = 0u; row < rows; ++row) {
    mpz_set(row_value, canonical_row);
    mpz_addmul_ui(row_value, primorial, row);
    for (std::size_t rank = 0u; rank < ranks.size(); ++rank) {
      const std::size_t cell = static_cast<std::size_t>(row) * ranks.size() +
                               rank;
      const unsigned char klass = classes[cell];
      if (first_factor[cell] == 0u)
        continue;
      mpz_set(candidate, row_value);
      mpz_add_ui(candidate, candidate, ranks[rank]);
      ++stats->representative_checks;
      if (mpz_divisible_ui_p(candidate, first_factor[cell]) == 0)
        ++stats->divisor_mismatches;
      if ((klass & kHasCompatible) != 0u) {
        ++stats->representative_checks;
        if (first_compatible[cell] == 0u ||
            !gmp_factor_compatible(candidate, first_compatible[cell]))
          ++stats->class_mismatches;
      }
      if ((klass & kHasIncompatible) != 0u) {
        ++stats->representative_checks;
        if (first_incompatible[cell] == 0u ||
            gmp_factor_compatible(candidate, first_incompatible[cell]))
          ++stats->class_mismatches;
      }
    }
  }
  stats->verify_seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - verify_started).count();

  const auto oracle_started = std::chrono::steady_clock::now();
  for (std::uint32_t row = 0u; row < oracle_rows; ++row) {
    mpz_set(row_value, canonical_row);
    mpz_addmul_ui(row_value, primorial, row);
    for (std::size_t rank = 0u; rank < ranks.size(); ++rank) {
      const std::size_t cell = static_cast<std::size_t>(row) * ranks.size() +
                               rank;
      mpz_set(candidate, row_value);
      mpz_add_ui(candidate, candidate, ranks[rank]);
      const bool positive = euler_jacobi_base2(candidate);
      ++stats->oracle_cells;
      stats->oracle_positives += positive ? 1u : 0u;
      stats->oracle_factored_positives +=
          positive && first_factor[cell] != 0u ? 1u : 0u;
      const bool negative = (classes[cell] & kHasIncompatible) != 0u;
      stats->oracle_negative_cells += negative ? 1u : 0u;
      stats->oracle_false_negatives += positive && negative ? 1u : 0u;
    }
  }
  stats->oracle_seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - oracle_started).count();
  mpz_clears(candidate, row_value, NULL);
}

}  // namespace

int main(int argc, char** argv) {
  const char* input_text = argument(argc, argv, "--input");
  if (input_text == NULL) {
    std::cerr << "usage: e03d-negative-factor-field-screen --input CRT "
                 "[--prime-count N] [--rows N] [--oracle-rows N]\n";
    return 2;
  }
  try {
    const char* prime_text = argument(argc, argv, "--prime-count");
    const char* rows_text = argument(argc, argv, "--rows");
    const char* oracle_text = argument(argc, argv, "--oracle-rows");
    const std::uint32_t prime_count = prime_text == NULL
        ? kPrimeCount
        : field_parse_u32(prime_text, "--prime-count", kCrtPrimeCount + 1u,
                          16000000u);
    const std::uint32_t rows = rows_text == NULL
        ? 128u
        : field_parse_u32(rows_text, "--rows", 8u, 4096u);
    const std::uint32_t oracle_rows = oracle_text == NULL
        ? std::min<std::uint32_t>(rows, 8u)
        : field_parse_u32(oracle_text, "--oracle-rows", 0u, rows);
    const auto total_started = std::chrono::steady_clock::now();

    ChineseSet crt(input_text);
    const std::vector<std::uint32_t> primes =
        generate_first_primes(prime_count);
    const std::vector<std::uint32_t> ranks =
        authenticated_sparse_ranks(crt, primes);
    std::vector<int> rank_by_offset(kScanEnd, -1);
    for (std::size_t rank = 0u; rank < ranks.size(); ++rank)
      rank_by_offset[ranks[rank]] = static_cast<int>(rank);

    mpz_t primorial;
    mpz_t canonical_row;
    mpz_inits(primorial, canonical_row, NULL);
    set_decimal(primorial, kPrimorial, "primorial");
    set_decimal(canonical_row, kCanonicalRow, "canonical row");
    std::vector<std::uint32_t> base_residues(prime_count, 0u);
    std::vector<std::uint32_t> step_residues(prime_count, 0u);
    for (std::uint32_t i = 0u; i < prime_count; ++i) {
      base_residues[i] =
          static_cast<std::uint32_t>(mpz_fdiv_ui(canonical_row, primes[i]));
      step_residues[i] =
          static_cast<std::uint32_t>(mpz_fdiv_ui(primorial, primes[i]));
    }

    std::vector<unsigned char> classes;
    std::vector<std::uint32_t> first_factor;
    std::vector<std::uint32_t> first_compatible;
    std::vector<std::uint32_t> first_incompatible;
    NegativeFieldStats stats = project_field(
        rows, primes, canonical_row, primorial, base_residues, step_residues,
        rank_by_offset, ranks.size(), &classes, &first_factor,
        &first_compatible, &first_incompatible);

    for (std::size_t cell = 0u; cell < classes.size(); ++cell) {
      const unsigned char klass = classes[cell];
      stats.any_compatible_cells += (klass & kHasCompatible) != 0u ? 1u : 0u;
      stats.any_incompatible_cells +=
          (klass & kHasIncompatible) != 0u ? 1u : 0u;
      stats.only_compatible_cells += klass == kHasCompatible ? 1u : 0u;
      stats.only_incompatible_cells += klass == kHasIncompatible ? 1u : 0u;
      stats.mixed_cells +=
          klass == (kHasCompatible | kHasIncompatible) ? 1u : 0u;
    }

    verify_field(rows, oracle_rows, ranks, canonical_row, primorial, classes,
                 first_factor, first_compatible, first_incompatible, &stats);
    mpz_clears(canonical_row, primorial, NULL);

    const std::uint64_t negative_cells = stats.any_incompatible_cells;
    const std::uint64_t dangerous_cells = stats.only_compatible_cells;
    const bool conservation =
        stats.factor_events == stats.compatible_events +
                                   stats.incompatible_events &&
        stats.factor_events == stats.factor_cells + stats.duplicate_events &&
        stats.factor_cells == stats.only_compatible_cells +
                                  stats.only_incompatible_cells +
                                  stats.mixed_cells &&
        stats.factor_cells == negative_cells + dangerous_cells &&
        stats.any_compatible_cells == dangerous_cells + stats.mixed_cells;
    const bool exact = conservation && stats.divisor_mismatches == 0u &&
                       stats.class_mismatches == 0u &&
                       stats.oracle_false_negatives == 0u;
    const double total_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - total_started).count();
    const double mixed_reduction = stats.any_compatible_cells == 0u
        ? 0.0
        : static_cast<double>(stats.mixed_cells) /
              static_cast<double>(stats.any_compatible_cells);

    std::cout << std::fixed << std::setprecision(12)
              << "status=" << (exact ? "NEGATIVE_FACTOR_FIELD_EXACT_PASS"
                                          : "NEGATIVE_FACTOR_FIELD_REJECT")
              << " prime_count=" << prime_count
              << " last_prime=" << primes.back()
              << " rows=" << rows
              << " ranks=" << ranks.size()
              << " cells=" << classes.size()
              << " prime_visits=" << stats.prime_visits
              << " factor_events=" << stats.factor_events
              << " factor_cells=" << stats.factor_cells
              << " duplicate_events=" << stats.duplicate_events
              << " compatible_events=" << stats.compatible_events
              << " incompatible_events=" << stats.incompatible_events
              << " any_compatible_cells=" << stats.any_compatible_cells
              << " any_incompatible_negative_cells=" << negative_cells
              << " only_compatible_dangerous_cells=" << dangerous_cells
              << " only_incompatible_cells=" << stats.only_incompatible_cells
              << " mixed_cells=" << stats.mixed_cells
              << " mixed_pruned_from_any_compatible=" << stats.mixed_cells
              << " mixed_reduction_fraction=" << mixed_reduction
              << " representative_checks=" << stats.representative_checks
              << " divisor_mismatches=" << stats.divisor_mismatches
              << " class_mismatches=" << stats.class_mismatches
              << " oracle_rows=" << oracle_rows
              << " oracle_cells=" << stats.oracle_cells
              << " oracle_positives=" << stats.oracle_positives
              << " oracle_factored_positives="
              << stats.oracle_factored_positives
              << " oracle_negative_cells=" << stats.oracle_negative_cells
              << " oracle_false_negatives=" << stats.oracle_false_negatives
              << " conservation=" << (conservation ? 1 : 0)
              << " project_seconds=" << stats.project_seconds
              << " verify_seconds=" << stats.verify_seconds
              << " oracle_seconds=" << stats.oracle_seconds
              << " total_seconds=" << total_seconds << '\n';
    return exact ? 0 : 3;
  } catch (const std::exception& error) {
    std::cerr << "Negative factor-field screen failed: " << error.what()
              << '\n';
    return 1;
  }
}

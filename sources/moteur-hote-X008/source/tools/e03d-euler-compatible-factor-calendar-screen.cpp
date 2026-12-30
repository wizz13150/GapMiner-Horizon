// SPDX-License-Identifier: GPL-3.0-or-later
// Exact host screen for the sparse factor events that can coexist with a
// signed base-two Euler/Jacobi positive.  No mining or production state is
// modified.
#define main e03d_factor_event_embedded_main
#include "e03d-production-factor-event-screen.cpp"
#undef main

#include <cerrno>

namespace {

struct CompatibleStats {
  std::uint64_t prime_visits = 0u;
  std::uint64_t factor_witnesses = 0u;
  std::uint64_t factor_cells = 0u;
  std::uint64_t compatible_witnesses = 0u;
  std::uint64_t compatible_cells = 0u;
  std::uint64_t compatible_euler_positives = 0u;
  std::uint64_t sampled_unmarked_euler_positives = 0u;
  std::uint64_t exhaustive_euler_cells = 0u;
  std::uint64_t exhaustive_euler_positives = 0u;
  std::uint64_t exhaustive_residual_positives = 0u;
  std::uint64_t exhaustive_factored_positives = 0u;
  std::uint64_t exhaustive_relation_mismatches = 0u;
  double project_seconds = 0.0;
  double verify_seconds = 0.0;
};

std::uint32_t calendar_parse_u32(const char* text, const char* name,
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

std::uint32_t calendar_modulo_search_euclid(std::uint32_t p,
                                             std::uint32_t a,
                                             std::uint32_t l,
                                             std::uint32_t r) {
  std::uint32_t stack_p[64];
  std::uint32_t stack_a[64];
  std::uint32_t stack_l[64];
  std::uint32_t depth = 0u;
  std::uint64_t result = 0u;
  if (a == 0u || l == 0u || l > r || r >= p)
    throw std::runtime_error("invalid calendar Euclid domain");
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
      throw std::runtime_error("calendar Euclid stack overflow");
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
    result =
        (result * stack_p[depth] + stack_l[depth] - 1u) /
            stack_a[depth] +
        1u;
  }
  if (result > UINT32_MAX)
    throw std::runtime_error("calendar Euclid result overflow");
  return static_cast<std::uint32_t>(result);
}

std::uint32_t calendar_pow_mod(std::uint32_t base,
                               std::uint32_t exponent,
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

void record_factor_event(
    std::uint32_t row, std::uint32_t offset, std::uint32_t prime,
    std::uint32_t row_mod_period, std::uint32_t row_mod8,
    const std::vector<int>& rank_by_offset, std::size_t ranks_per_row,
    std::vector<std::uint32_t>* factor_witness,
    std::vector<std::uint32_t>* compatible_witness,
    CompatibleStats* stats) {
  if (offset < kScanBegin)
    return;
  if (offset >= kScanEnd)
    throw std::runtime_error("calendar factor offset outside scan");
  const int rank = rank_by_offset[offset];
  if (rank < 0)
    return;
  ++stats->factor_witnesses;
  const std::size_t cell = static_cast<std::size_t>(row) * ranks_per_row +
                           static_cast<std::size_t>(rank);
  if ((*factor_witness)[cell] == 0u) {
    (*factor_witness)[cell] = prime;
    ++stats->factor_cells;
  }

  const std::uint32_t period = 2u * (prime - 1u);
  const std::uint32_t n_mod_period = static_cast<std::uint32_t>(
      (static_cast<std::uint64_t>(row_mod_period) + offset) % period);
  if ((n_mod_period & 1u) == 0u)
    throw std::runtime_error("calendar candidate must be odd");
  const std::uint32_t exponent_mod = (n_mod_period - 1u) / 2u;
  const std::uint32_t residue =
      calendar_pow_mod(2u, exponent_mod, prime);
  const std::uint32_t n_mod8 = (row_mod8 + offset) & 7u;
  const bool positive_sign = n_mod8 == 1u || n_mod8 == 7u;
  const bool compatible = positive_sign
      ? residue == 1u
      : residue == prime - 1u;
  if (!compatible)
    return;
  ++stats->compatible_witnesses;
  if ((*compatible_witness)[cell] == 0u) {
    (*compatible_witness)[cell] = prime;
    ++stats->compatible_cells;
  }
}

CompatibleStats project_compatible_events(
    std::uint32_t rows, const std::vector<std::uint32_t>& primes,
    mpz_srcptr canonical_row, mpz_srcptr primorial,
    const std::vector<std::uint32_t>& base_residues,
    const std::vector<std::uint32_t>& step_residues,
    const std::vector<int>& rank_by_offset, std::size_t ranks_per_row,
    std::vector<std::uint32_t>* factor_witness,
    std::vector<std::uint32_t>* compatible_witness) {
  CompatibleStats stats;
  factor_witness->assign(static_cast<std::size_t>(rows) * ranks_per_row, 0u);
  compatible_witness->assign(static_cast<std::size_t>(rows) * ranks_per_row,
                             0u);
  const auto started = std::chrono::steady_clock::now();
  const std::uint32_t limit = kScanEnd - 1u;

  for (std::uint32_t prime_index = kCrtPrimeCount;
       prime_index < primes.size(); ++prime_index) {
    ++stats.prime_visits;
    const std::uint32_t prime = primes[prime_index];
    if (step_residues[prime_index] == 0u)
      throw std::runtime_error("post-CRT prime divides row step");
    const std::uint32_t step = step_residues[prime_index];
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
          record_factor_event(row, offset, prime, row_period, row_mod8,
                              rank_by_offset, ranks_per_row, factor_witness,
                              compatible_witness, &stats);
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
             static_cast<std::uint64_t>(row) * period_step) % period);
        const std::uint32_t row_mod8 = static_cast<std::uint32_t>(
            (base_mod8 + static_cast<std::uint64_t>(row) * step_mod8) & 7u);
        record_factor_event(row, offset, prime, row_period, row_mod8,
                            rank_by_offset, ranks_per_row, factor_witness,
                            compatible_witness, &stats);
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
          calendar_modulo_search_euclid(prime, step, low, high);
      if (jump == 0u)
        throw std::runtime_error("calendar Euclid made no progress");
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

void verify_compatible_events(
    std::uint32_t rows, const std::vector<std::uint32_t>& ranks,
    mpz_srcptr canonical_row, mpz_srcptr primorial,
    const std::vector<std::uint32_t>& factor_witness,
    const std::vector<std::uint32_t>& compatible_witness,
    CompatibleStats* stats) {
  const auto started = std::chrono::steady_clock::now();
  mpz_t candidate;
  mpz_init(candidate);
  std::uint32_t sampled_unmarked = 0u;
  const bool exhaustive = rows <= 8u;
  for (std::uint32_t row = 0u; row < rows; ++row) {
    mpz_set(candidate, canonical_row);
    mpz_addmul_ui(candidate, primorial, row);
    for (std::size_t rank = 0u; rank < ranks.size(); ++rank) {
      const std::size_t cell = static_cast<std::size_t>(row) * ranks.size() +
                               rank;
      if (!exhaustive && factor_witness[cell] == 0u)
        continue;
      mpz_add_ui(candidate, candidate, ranks[rank]);
      const bool has_factor = factor_witness[cell] != 0u;
      const bool compatible = compatible_witness[cell] != 0u;
      if (has_factor &&
          mpz_divisible_ui_p(candidate, factor_witness[cell]) == 0)
        throw std::runtime_error("factor calendar witness does not divide");
      if (compatible) {
        if (!has_factor)
          throw std::runtime_error("compatible calendar lacks factor witness");
        if (mpz_divisible_ui_p(candidate, compatible_witness[cell]) == 0)
          throw std::runtime_error("compatible witness does not divide");
      }
      if (exhaustive) {
        const bool euler_positive = euler_jacobi_base2(candidate);
        ++stats->exhaustive_euler_cells;
        stats->exhaustive_euler_positives += euler_positive ? 1u : 0u;
        stats->exhaustive_residual_positives +=
            euler_positive && !has_factor ? 1u : 0u;
        stats->exhaustive_factored_positives +=
            euler_positive && has_factor ? 1u : 0u;
        stats->compatible_euler_positives +=
            euler_positive && compatible ? 1u : 0u;
        const bool control_commit = euler_positive && !has_factor;
        const bool calendar_commit = euler_positive && !compatible;
        if ((euler_positive && has_factor && !compatible) ||
            control_commit != calendar_commit) {
          ++stats->exhaustive_relation_mismatches;
        }
      } else if (compatible) {
        if (euler_jacobi_base2(candidate))
          ++stats->compatible_euler_positives;
      } else if (sampled_unmarked < 256u) {
        if (euler_jacobi_base2(candidate))
          ++stats->sampled_unmarked_euler_positives;
        ++sampled_unmarked;
      }
      mpz_sub_ui(candidate, candidate, ranks[rank]);
    }
  }
  mpz_clear(candidate);
  stats->verify_seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - started).count();
}

}  // namespace

int main(int argc, char** argv) {
  const char* input_text = argument(argc, argv, "--input");
  if (input_text == NULL) {
    std::cerr << "usage: e03d-euler-compatible-factor-calendar-screen "
                 "--input CRT [--prime-count N] [--rows N]\n";
    return 2;
  }
  try {
    const char* prime_text = argument(argc, argv, "--prime-count");
    const char* rows_text = argument(argc, argv, "--rows");
    const std::uint32_t prime_count = prime_text == NULL
        ? kPrimeCount
        : calendar_parse_u32(prime_text, "--prime-count",
                             kCrtPrimeCount + 1u, 16000000u);
    const std::uint32_t rows = rows_text == NULL
        ? 128u
        : calendar_parse_u32(rows_text, "--rows", 8u, 4096u);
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

    std::vector<std::uint32_t> factor_witness;
    std::vector<std::uint32_t> compatible_witness;
    CompatibleStats stats = project_compatible_events(
        rows, primes, canonical_row, primorial, base_residues, step_residues,
        rank_by_offset, ranks.size(), &factor_witness, &compatible_witness);
    verify_compatible_events(rows, ranks, canonical_row, primorial,
                             factor_witness, compatible_witness, &stats);
    mpz_clears(canonical_row, primorial, NULL);

    const double total_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - total_started).count();
    std::cout << std::fixed << std::setprecision(9)
              << "status=EULER_COMPATIBLE_FACTOR_CALENDAR_PASS"
              << " prime_count=" << prime_count
              << " last_prime=" << primes.back()
              << " rows=" << rows
              << " ranks=" << ranks.size()
              << " prime_visits=" << stats.prime_visits
              << " factor_witnesses=" << stats.factor_witnesses
              << " factor_cells=" << stats.factor_cells
              << " compatible_witnesses=" << stats.compatible_witnesses
              << " compatible_cells=" << stats.compatible_cells
              << " witness_fraction="
              << static_cast<double>(stats.compatible_witnesses) /
                     static_cast<double>(stats.factor_witnesses)
              << " cell_fraction="
              << static_cast<double>(stats.compatible_cells) /
                     static_cast<double>(stats.factor_cells)
              << " compatible_per_row="
              << static_cast<double>(stats.compatible_cells) / rows
              << " compatible_euler_positives="
              << stats.compatible_euler_positives
              << " sampled_unmarked_euler_positives="
              << stats.sampled_unmarked_euler_positives
              << " exhaustive_euler_cells=" << stats.exhaustive_euler_cells
              << " exhaustive_euler_positives="
              << stats.exhaustive_euler_positives
              << " exhaustive_residual_positives="
              << stats.exhaustive_residual_positives
              << " exhaustive_factored_positives="
              << stats.exhaustive_factored_positives
              << " exhaustive_relation_mismatches="
              << stats.exhaustive_relation_mismatches
              << " project_seconds=" << stats.project_seconds
              << " verify_seconds=" << stats.verify_seconds
              << " total_seconds=" << total_seconds << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "Euler-compatible factor calendar screen failed: "
              << error.what() << '\n';
    return 1;
  }
}

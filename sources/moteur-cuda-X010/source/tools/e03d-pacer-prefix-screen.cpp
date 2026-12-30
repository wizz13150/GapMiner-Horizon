// SPDX-License-Identifier: GPL-3.0-or-later
#include <gmp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr std::uint32_t kCrtPrimes = 74u;
constexpr std::uint32_t kPrimeCount = 1000000u;
constexpr std::uint32_t kScanBegin = 1u;
constexpr std::uint32_t kScanEnd = 11319u;
constexpr std::uint32_t kDefaultRows = 128u;
constexpr std::uint32_t kMaximumRows = 512u;
constexpr std::uint32_t kRanks = 761u;
constexpr std::uint32_t kCanonicalHazard = 2440u;
constexpr std::uint32_t kNoFactor = std::numeric_limits<std::uint32_t>::max();
constexpr std::uint32_t kPacerProbeCount = 761u;
constexpr std::uint32_t kPacerOffsetBinWidth = 128u;
constexpr std::uint32_t kPacerOffsetBinCount = 89u;
constexpr std::uint8_t kPacerOffsetBinPriority[kPacerOffsetBinCount] = {
    1, 56, 27, 0, 39, 21, 25, 23, 33, 60, 7, 15, 72, 8, 37,
    71, 64, 87, 75, 12, 88, 6, 68, 55, 35, 81, 28, 79, 58, 63,
    52, 20, 19, 32, 13, 85, 48, 70, 66, 2, 53, 36, 65, 3, 67,
    29, 74, 22, 9, 45, 40, 42, 43, 44, 30, 61, 5, 62, 86, 84,
    77, 31, 4, 10, 38, 80, 73, 14, 26, 50, 76, 24, 18, 78, 11,
    41, 49, 54, 59, 34, 57, 47, 17, 82, 69, 51, 46, 83, 16};

const char kOffset[] =
    "1875887105388069727102807378323960833605233627723301608833057066344822268455813619811410296880504231616067621752626649177623607359432552257732935422260";
const char kPrimorial[] =
    "4537256214929832278320159810864229603125529382310666386381981807541745792186181037160896178046321340395764004807452678699031415026934730229082521540090";
const char kCanonicalRow[] =
    "1376308976837530464587073788665080065994016834650061562069080947091344379564327409220029141560111550986107820068449905776363503071397440163668490040495220843597126580925426309607711984683760046883438410419603573676950032091202305810";

void set10(mpz_t value, const char *text) {
  if (mpz_set_str(value, text, 10) != 0)
    throw std::runtime_error("invalid frozen integer");
}

std::vector<std::uint32_t> first_primes(std::uint32_t count) {
  const double n = static_cast<double>(count);
  std::uint32_t limit = static_cast<std::uint32_t>(
      n * (std::log(n) + std::log(std::log(n))) + 128.0);
  std::vector<unsigned char> composite(static_cast<std::size_t>(limit) + 1u);
  for (std::uint32_t p = 2u; static_cast<std::uint64_t>(p) * p <= limit; ++p) {
    if (composite[p]) continue;
    for (std::uint64_t m = static_cast<std::uint64_t>(p) * p; m <= limit; m += p)
      composite[static_cast<std::size_t>(m)] = 1u;
  }
  std::vector<std::uint32_t> result;
  result.reserve(count);
  for (std::uint32_t p = 2u; p <= limit && result.size() < count; ++p)
    if (!composite[p]) result.push_back(p);
  if (result.size() != count || result.back() != 15485863u)
    throw std::runtime_error("prime universe mismatch");
  return result;
}

bool euler2(mpz_srcptr n) {
  mpz_t e, r, expected;
  mpz_inits(e, r, expected, NULL);
  mpz_sub_ui(e, n, 1u);
  mpz_fdiv_q_2exp(e, e, 1u);
  mpz_set_ui(expected, 2u);
  mpz_powm(r, expected, e, n);
  const unsigned long mod8 = mpz_fdiv_ui(n, 8u);
  bool pass = false;
  if (mod8 == 1u || mod8 == 7u) {
    pass = mpz_cmp_ui(r, 1u) == 0;
  } else {
    mpz_sub_ui(expected, n, 1u);
    pass = mpz_cmp(r, expected) == 0;
  }
  mpz_clears(expected, r, e, NULL);
  return pass;
}

double miss_probability(std::uint32_t population,
                        std::uint32_t positives,
                        std::uint32_t probes) {
  if (positives == 0u) return 1.0;
  probes = std::min(probes, population);
  if (probes > population - positives) return 0.0;
  long double miss = 1.0L;
  for (std::uint32_t i = 0u; i < probes; ++i) {
    miss *= static_cast<long double>(population - positives - i) /
            static_cast<long double>(population - i);
  }
  return static_cast<double>(miss);
}

std::uint32_t parse_u32(const char *text, const char *name) {
  if (text == nullptr || text[0] == '\0')
    throw std::runtime_error(std::string("missing ") + name);
  char *end = nullptr;
  const unsigned long parsed = std::strtoul(text, &end, 10);
  if (end == text || *end != '\0' || parsed > UINT32_MAX)
    throw std::runtime_error(std::string("invalid ") + name);
  return static_cast<std::uint32_t>(parsed);
}

std::uint32_t pow_mod_u32(std::uint32_t base,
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
}  // namespace

int main(int argc, char **argv) {
  try {
    std::uint32_t row_start = 0u;
    std::uint32_t rows = kDefaultRows;
    std::string dump_csv;
    for (int argument = 1; argument < argc; argument += 2) {
      if (argument + 1 >= argc)
        throw std::runtime_error("PACER option requires a value");
      const std::string option(argv[argument]);
      if (option == "--row-start") {
        row_start = parse_u32(argv[argument + 1], "row start");
      } else if (option == "--rows") {
        rows = parse_u32(argv[argument + 1], "row count");
      } else if (option == "--dump-csv") {
        dump_csv = argv[argument + 1];
      } else {
        throw std::runtime_error("unknown PACER option: " + option);
      }
    }
    if (rows == 0u || rows > kMaximumRows || row_start > UINT32_MAX - rows)
      throw std::runtime_error("PACER row range is outside the qualified bound");

    const std::vector<std::uint32_t> primes = first_primes(kPrimeCount);
    mpz_t offset, primorial, row0, candidate;
    mpz_inits(offset, primorial, row0, candidate, NULL);
    set10(offset, kOffset);
    set10(primorial, kPrimorial);
    set10(row0, kCanonicalRow);
    mpz_submul_ui(row0, primorial, kCanonicalHazard);
    mpz_addmul_ui(row0, primorial, row_start);

    std::vector<std::uint32_t> base_mod(kCrtPrimes);
    for (std::uint32_t i = 0; i < kCrtPrimes; ++i)
      base_mod[i] = static_cast<std::uint32_t>(mpz_fdiv_ui(offset, primes[i]));
    std::vector<std::uint32_t> offsets;
    std::vector<int> rank_by_offset(kScanEnd, -1);
    for (std::uint32_t x = kScanBegin; x < kScanEnd; ++x) {
      bool ok = true;
      for (std::uint32_t i = 0; i < kCrtPrimes; ++i) {
        if ((base_mod[i] + x % primes[i]) % primes[i] == 0u) { ok = false; break; }
      }
      if (ok) {
        rank_by_offset[x] = static_cast<int>(offsets.size());
        offsets.push_back(x);
      }
    }
    if (offsets.size() != kRanks || offsets.front() != 7u || offsets.back() != 11311u)
      throw std::runtime_error("rank identity mismatch");

    const std::size_t cells = static_cast<std::size_t>(rows) * kRanks;
    std::vector<std::uint32_t> first_factor(cells, kNoFactor);
    std::vector<unsigned char> dangerous_factor_bitmap(cells, 0u);
    std::vector<unsigned char> negative_factor_bitmap(cells, 0u);
    std::uint64_t dangerous_factor_witnesses = 0u;
    std::uint64_t negative_factor_witnesses = 0u;
    std::uint64_t dangerous_factor_events = 0u;
    const auto factor_screen_started = std::chrono::steady_clock::now();
    for (std::uint32_t pi = kCrtPrimes; pi < kPrimeCount; ++pi) {
      const std::uint32_t p = primes[pi];
      const std::uint32_t step = static_cast<std::uint32_t>(mpz_fdiv_ui(primorial, p));
      std::uint32_t residue = static_cast<std::uint32_t>(mpz_fdiv_ui(row0, p));
      const std::uint32_t exponent_period = 2u * (p - 1u);
      const std::uint32_t step_period =
          static_cast<std::uint32_t>(mpz_fdiv_ui(primorial, exponent_period));
      std::uint32_t row_period =
          static_cast<std::uint32_t>(mpz_fdiv_ui(row0, exponent_period));
      const std::uint32_t step_mod8 =
          static_cast<std::uint32_t>(mpz_fdiv_ui(primorial, 8u));
      std::uint32_t row_mod8 =
          static_cast<std::uint32_t>(mpz_fdiv_ui(row0, 8u));
      for (std::uint32_t row = 0; row < rows; ++row) {
        std::uint32_t x = residue == 0u ? 0u : p - residue;
        for (; x < kScanEnd; x += p) {
          if (x >= kScanBegin && rank_by_offset[x] >= 0) {
            const std::size_t cell = static_cast<std::size_t>(row) * kRanks +
                                     static_cast<std::size_t>(rank_by_offset[x]);
            const std::uint32_t n_mod_period = static_cast<std::uint32_t>(
                (static_cast<std::uint64_t>(row_period) +
                 x % exponent_period) % exponent_period);
            if ((n_mod_period & 1u) == 0u)
              throw std::runtime_error("factor event candidate must be odd");
            const std::uint32_t exponent_mod = (n_mod_period - 1u) / 2u;
            const std::uint32_t factor_euler =
                pow_mod_u32(2u, exponent_mod, p);
            const std::uint32_t n_mod8 = (row_mod8 + x) & 7u;
            const bool positive_sign = n_mod8 == 1u || n_mod8 == 7u;
            const bool compatible = positive_sign
                ? factor_euler == 1u
                : factor_euler == p - 1u;
            if (compatible) {
              ++dangerous_factor_witnesses;
              if (!dangerous_factor_bitmap[cell]) {
                dangerous_factor_bitmap[cell] = 1u;
                ++dangerous_factor_events;
              }
            } else {
              ++negative_factor_witnesses;
              negative_factor_bitmap[cell] = 1u;
            }
            if (first_factor[cell] == kNoFactor) first_factor[cell] = pi;
          }
          if (p > kScanEnd - x) break;
        }
        residue = static_cast<std::uint32_t>(
            (static_cast<std::uint64_t>(residue) + step) % p);
        row_period = static_cast<std::uint32_t>(
            (static_cast<std::uint64_t>(row_period) + step_period) %
            exponent_period);
        row_mod8 = (row_mod8 + step_mod8) & 7u;
      }
    }
    const double factor_screen_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - factor_screen_started).count();

    std::vector<unsigned char> positive(cells, 0u);
    std::vector<unsigned char> row_has_positive(rows, 0u);
    std::vector<std::uint32_t> full_survivors(rows, 0u);
    std::uint32_t total_positive = 0u;
    double current_tests = 0.0;
    for (std::uint32_t row = 0; row < rows; ++row) {
      mpz_set(candidate, row0);
      mpz_addmul_ui(candidate, primorial, row);
      std::uint32_t tested = 0u;
      bool found = false;
      for (std::uint32_t rank = 0; rank < kRanks; ++rank) {
        const std::size_t cell = static_cast<std::size_t>(row) * kRanks + rank;
        if (first_factor[cell] != kNoFactor) continue;
        ++full_survivors[row];
        ++tested;
        mpz_add_ui(candidate, candidate, offsets[rank]);
        const bool pass = euler2(candidate);
        mpz_sub_ui(candidate, candidate, offsets[rank]);
        positive[cell] = pass ? 1u : 0u;
        total_positive += pass ? 1u : 0u;
        if (pass && !found) {
          current_tests += tested;
          found = true;
          row_has_positive[row] = 1u;
        }
      }
      if (!found) current_tests += tested;
    }

    // An active factor p can coexist with a signed base-two Euler positive
    // only at a much rarer congruence.  With t=ord_p(2) and e=(n-1)/2:
    //
    //   sign +1: 2^e=1  (mod p) iff n=1     (mod 2t)
    //   sign -1: 2^e=-1 (mod p) iff t even and n=t+1 (mod 2t)
    //
    // Together with p|n, such a coordinate carries its own exact factor
    // witness.  Every other factored coordinate is guaranteed Euler-negative
    // and needs no sieve mark before the Euler test.
    std::vector<std::uint32_t> dangerous_per_row(rows, 0u);
    std::vector<std::uint32_t> compatible_only_per_row(rows, 0u);
    std::uint64_t dangerous_actual_euler_positives = 0u;
    std::uint64_t negative_factor_cells = 0u;
    std::uint64_t negative_factor_euler_positive_mismatches = 0u;
    std::uint64_t mixed_factor_cells = 0u;
    std::uint64_t compatible_only_factor_cells = 0u;
    std::uint64_t composite_cells = 0u;
    std::uint32_t dangerous_rows = 0u;
    std::uint32_t dangerous_max_per_row = 0u;
    std::uint32_t compatible_only_rows = 0u;
    std::uint32_t compatible_only_max_per_row = 0u;
    const auto dangerous_started = std::chrono::steady_clock::now();
    for (std::uint32_t row = 0; row < rows; ++row) {
      mpz_set(candidate, row0);
      mpz_addmul_ui(candidate, primorial, row);
      for (std::uint32_t rank = 0; rank < kRanks; ++rank) {
        const std::size_t cell = static_cast<std::size_t>(row) * kRanks + rank;
        composite_cells += first_factor[cell] != kNoFactor ? 1u : 0u;
        const bool has_compatible = dangerous_factor_bitmap[cell] != 0u;
        const bool has_negative = negative_factor_bitmap[cell] != 0u;
        if (!has_compatible && !has_negative) continue;
        mpz_add_ui(candidate, candidate, offsets[rank]);
        const bool actual_euler_positive = euler2(candidate);
        mpz_sub_ui(candidate, candidate, offsets[rank]);
        if (has_compatible && actual_euler_positive)
          ++dangerous_actual_euler_positives;
        if (has_compatible)
          ++dangerous_per_row[row];
        if (has_negative) {
          ++negative_factor_cells;
          if (actual_euler_positive)
            ++negative_factor_euler_positive_mismatches;
        }
        if (has_compatible && has_negative) {
          ++mixed_factor_cells;
        } else if (has_compatible) {
          ++compatible_only_factor_cells;
          ++compatible_only_per_row[row];
        }
      }
      dangerous_rows += dangerous_per_row[row] != 0u ? 1u : 0u;
      dangerous_max_per_row =
          std::max(dangerous_max_per_row, dangerous_per_row[row]);
      compatible_only_rows += compatible_only_per_row[row] != 0u ? 1u : 0u;
      compatible_only_max_per_row = std::max(
          compatible_only_max_per_row, compatible_only_per_row[row]);
    }
    const double dangerous_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - dangerous_started).count();

    /* Mirror the production PACER contract exactly: the first base-two
       positive in the complete ranked 761-domain is the sole GMP-6.3 witness.
       A probable witness certifies NONEMPTY; exhausting all 761 ranks without
       one certifies EMPTY.  A composite witness remains fail-open. */
    std::vector<std::uint32_t> pacer_ranks(kRanks, 0u);
    for (std::uint32_t rank = 0u; rank < kRanks; ++rank)
      pacer_ranks[rank] = rank;
    std::stable_sort(
        pacer_ranks.begin(), pacer_ranks.end(),
        [&offsets](std::uint32_t left, std::uint32_t right) {
          const std::uint32_t left_bin =
              offsets[left] / kPacerOffsetBinWidth;
          const std::uint32_t right_bin =
              offsets[right] / kPacerOffsetBinWidth;
          const std::uint8_t left_priority =
              kPacerOffsetBinPriority[left_bin];
          const std::uint8_t right_priority =
              kPacerOffsetBinPriority[right_bin];
          return left_priority != right_priority
                     ? left_priority < right_priority
                     : offsets[left] < offsets[right];
        });
    std::vector<unsigned char> pacer_row_exact(rows, 0u);
    std::vector<unsigned char> pacer_row_empty(rows, 0u);
    std::uint32_t pacer_first_euler_rows = 0u;
    std::uint32_t pacer_exact_rows = 0u;
    std::uint32_t pacer_exact_empty_rows = 0u;
    std::uint32_t pacer_exact_nonempty_rows = 0u;
    std::uint32_t pacer_exact_batches = 0u;
    std::uint32_t pacer_max_first_euler_probe = 0u;
    std::uint64_t pacer_euler_tests = 0u;
    const auto pacer_exact_started = std::chrono::steady_clock::now();
    for (std::uint32_t row = 0u; row < rows; ++row) {
      mpz_set(candidate, row0);
      mpz_addmul_ui(candidate, primorial, row);
      bool found = false;
      for (std::uint32_t probe = 0u; probe < kPacerProbeCount; ++probe) {
        const std::uint32_t rank = pacer_ranks[probe];
        ++pacer_euler_tests;
        mpz_add_ui(candidate, candidate, offsets[rank]);
        const bool pass = euler2(candidate);
        if (!pass) {
          mpz_sub_ui(candidate, candidate, offsets[rank]);
          continue;
        }
        found = true;
        ++pacer_first_euler_rows;
        pacer_max_first_euler_probe =
            std::max(pacer_max_first_euler_probe, probe + 1u);
        const bool exact = mpz_probab_prime_p(candidate, 25) != 0;
        mpz_sub_ui(candidate, candidate, offsets[rank]);
        if (exact) {
          pacer_row_exact[row] = 1u;
          ++pacer_exact_rows;
          ++pacer_exact_nonempty_rows;
        }
        break;
      }
      if (!found && kPacerProbeCount == kRanks) {
        pacer_row_exact[row] = 1u;
        pacer_row_empty[row] = 1u;
        ++pacer_exact_rows;
        ++pacer_exact_empty_rows;
      }
    }
    for (std::uint32_t first = 0u; first + 32u <= rows; first += 32u) {
      bool complete = true;
      for (std::uint32_t row = first; row < first + 32u; ++row)
        complete = complete && pacer_row_exact[row] != 0u;
      pacer_exact_batches += complete ? 1u : 0u;
    }
    const double pacer_exact_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - pacer_exact_started).count();
    std::ostringstream pacer_empty_words;
    pacer_empty_words << std::hex << std::setfill('0');
    for (std::uint32_t first = 0u; first < rows; first += 32u) {
      std::uint32_t word = 0u;
      for (std::uint32_t bit = 0u;
           bit < 32u && first + bit < rows;
           ++bit) {
        if (pacer_row_empty[first + bit] != 0u)
          word |= UINT32_C(1) << bit;
      }
      if (first != 0u)
        pacer_empty_words << ':';
      pacer_empty_words << std::setw(8) << word;
    }

    std::uint64_t watched_clause_euler_tests = 0u;
    std::uint64_t watched_clause_factor_authentications = 0u;
    std::uint64_t watched_clause_rejected_factor_witnesses = 0u;
    std::uint64_t watched_clause_factor_oracle_mismatches = 0u;
    std::uint32_t watched_clause_decision_mismatches = 0u;
    std::uint32_t watched_clause_max_euler_tests = 0u;
    std::vector<unsigned char> watched_clause_found(rows, 0u);
    std::vector<std::uint32_t> watched_clause_tests(rows, 0u);
    mpz_t active_prime_product, factor_gcd;
    mpz_inits(active_prime_product, factor_gcd, NULL);
    const auto product_started = std::chrono::steady_clock::now();
    mpz_primorial_ui(active_prime_product, primes.back());
    const double product_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - product_started).count();
    double factor_gcd_seconds = 0.0;
    const auto watched_clause_started = std::chrono::steady_clock::now();
    for (std::uint32_t row = 0; row < rows; ++row) {
      mpz_set(candidate, row0);
      mpz_addmul_ui(candidate, primorial, row);
      bool found = false;
      std::uint32_t tested = 0u;
      for (std::uint32_t rank = 0; rank < kRanks; ++rank) {
        ++tested;
        mpz_add_ui(candidate, candidate, offsets[rank]);
        const bool pass = euler2(candidate);
        if (!pass) {
          mpz_sub_ui(candidate, candidate, offsets[rank]);
          continue;
        }
        ++watched_clause_factor_authentications;
        const auto gcd_started = std::chrono::steady_clock::now();
        mpz_gcd(factor_gcd, candidate, active_prime_product);
        factor_gcd_seconds += std::chrono::duration<double>(
            std::chrono::steady_clock::now() - gcd_started).count();
        const std::size_t cell =
            static_cast<std::size_t>(row) * kRanks + rank;
        const bool survives_factor_oracle = mpz_cmp_ui(factor_gcd, 1u) == 0;
        if (survives_factor_oracle !=
            (first_factor[cell] == kNoFactor)) {
          ++watched_clause_factor_oracle_mismatches;
        }
        mpz_sub_ui(candidate, candidate, offsets[rank]);
        if (!survives_factor_oracle) {
          ++watched_clause_rejected_factor_witnesses;
          continue;
        }
        found = true;
        break;
      }
      watched_clause_euler_tests += tested;
      watched_clause_tests[row] = tested;
      watched_clause_found[row] = found ? 1u : 0u;
      watched_clause_max_euler_tests =
          std::max(watched_clause_max_euler_tests, tested);
      if (found != (row_has_positive[row] != 0u))
        ++watched_clause_decision_mismatches;
    }
    const double watched_clause_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - watched_clause_started).count();

    // Exact batch authentication.  If B is the product of every proposed
    // candidate n_i, then n_i divides B and therefore
    //
    //     active_prime_product mod n_i ==
    //         (active_prime_product mod B) mod n_i.
    //
    // This replaces one division of the very large primorial per row by one
    // division per proposal round plus small remainder/gcd operations.  A
    // rejected proposal simply advances that row and participates in the
    // next round; no probabilistic decision or candidate drop is introduced.
    std::uint64_t batch_euler_tests = 0u;
    std::uint64_t batch_factor_authentications = 0u;
    std::uint64_t batch_rejected_factor_witnesses = 0u;
    std::uint64_t batch_factor_oracle_mismatches = 0u;
    std::uint32_t batch_decision_mismatches = 0u;
    std::uint32_t batch_serial_path_mismatches = 0u;
    std::uint32_t batch_rounds = 0u;
    std::uint32_t batch_max_euler_tests = 0u;
    double batch_product_seconds = 0.0;
    double batch_remainder_seconds = 0.0;
    double batch_leaf_seconds = 0.0;
    std::vector<std::uint32_t> batch_cursor(rows, 0u);
    std::vector<std::uint32_t> batch_tests(rows, 0u);
    std::vector<std::uint32_t> batch_proposal_rank(rows, kNoFactor);
    std::vector<unsigned char> batch_done(rows, 0u);
    std::vector<unsigned char> batch_found(rows, 0u);
    mpz_t batch_product, batch_remainder, batch_residue;
    mpz_inits(batch_product, batch_remainder, batch_residue, NULL);
    const auto batch_started = std::chrono::steady_clock::now();
    for (;;) {
      std::uint32_t proposal_count = 0u;
      std::fill(batch_proposal_rank.begin(), batch_proposal_rank.end(),
                kNoFactor);
      for (std::uint32_t row = 0; row < rows; ++row) {
        if (batch_done[row]) continue;
        mpz_set(candidate, row0);
        mpz_addmul_ui(candidate, primorial, row);
        while (batch_cursor[row] < kRanks) {
          const std::uint32_t rank = batch_cursor[row]++;
          ++batch_tests[row];
          mpz_add_ui(candidate, candidate, offsets[rank]);
          const bool pass = euler2(candidate);
          mpz_sub_ui(candidate, candidate, offsets[rank]);
          if (!pass) continue;
          batch_proposal_rank[row] = rank;
          ++proposal_count;
          break;
        }
        if (batch_proposal_rank[row] == kNoFactor)
          batch_done[row] = 1u;
      }
      if (proposal_count == 0u) break;
      ++batch_rounds;

      const auto batch_product_started = std::chrono::steady_clock::now();
      mpz_set_ui(batch_product, 1u);
      for (std::uint32_t row = 0; row < rows; ++row) {
        const std::uint32_t rank = batch_proposal_rank[row];
        if (rank == kNoFactor) continue;
        mpz_set(candidate, row0);
        mpz_addmul_ui(candidate, primorial, row);
        mpz_add_ui(candidate, candidate, offsets[rank]);
        mpz_mul(batch_product, batch_product, candidate);
      }
      batch_product_seconds += std::chrono::duration<double>(
          std::chrono::steady_clock::now() - batch_product_started).count();

      const auto batch_remainder_started = std::chrono::steady_clock::now();
      mpz_mod(batch_remainder, active_prime_product, batch_product);
      batch_remainder_seconds += std::chrono::duration<double>(
          std::chrono::steady_clock::now() - batch_remainder_started).count();

      const auto batch_leaf_started = std::chrono::steady_clock::now();
      for (std::uint32_t row = 0; row < rows; ++row) {
        const std::uint32_t rank = batch_proposal_rank[row];
        if (rank == kNoFactor) continue;
        mpz_set(candidate, row0);
        mpz_addmul_ui(candidate, primorial, row);
        mpz_add_ui(candidate, candidate, offsets[rank]);
        mpz_mod(batch_residue, batch_remainder, candidate);
        mpz_gcd(factor_gcd, candidate, batch_residue);
        ++batch_factor_authentications;
        const std::size_t cell =
            static_cast<std::size_t>(row) * kRanks + rank;
        const bool survives_factor_oracle = mpz_cmp_ui(factor_gcd, 1u) == 0;
        if (survives_factor_oracle !=
            (first_factor[cell] == kNoFactor)) {
          ++batch_factor_oracle_mismatches;
        }
        if (survives_factor_oracle) {
          batch_found[row] = 1u;
          batch_done[row] = 1u;
        } else {
          ++batch_rejected_factor_witnesses;
        }
      }
      batch_leaf_seconds += std::chrono::duration<double>(
          std::chrono::steady_clock::now() - batch_leaf_started).count();
    }
    const double batch_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - batch_started).count();
    for (std::uint32_t row = 0; row < rows; ++row) {
      batch_euler_tests += batch_tests[row];
      batch_max_euler_tests = std::max(batch_max_euler_tests, batch_tests[row]);
      if ((batch_found[row] != 0u) != (row_has_positive[row] != 0u))
        ++batch_decision_mismatches;
      if (batch_found[row] != watched_clause_found[row] ||
          batch_tests[row] != watched_clause_tests[row]) {
        ++batch_serial_path_mismatches;
      }
    }
    mpz_clears(batch_residue, batch_remainder, batch_product, factor_gcd,
               active_prime_product, NULL);

    if (!dump_csv.empty()) {
      std::ofstream output(dump_csv, std::ios::out | std::ios::trunc);
      if (!output)
        throw std::runtime_error("could not create PACER CSV");
      output << "row,rank,offset,row_survivors,near8,near32,near128,"
                "candidate_mod8,candidate_mod16,candidate_mod64,"
                "candidate_mod383,candidate_mod389,candidate_mod397,positive\n";
      constexpr std::uint32_t feature_moduli[] = {383u, 389u, 397u};
      std::uint32_t row_moduli[3] = {0u, 0u, 0u};
      mpz_set(candidate, row0);
      for (std::uint32_t row = 0; row < rows; ++row) {
        for (std::size_t feature = 0u; feature < 3u; ++feature)
          row_moduli[feature] = static_cast<std::uint32_t>(
              mpz_fdiv_ui(candidate, feature_moduli[feature]));
        const std::uint32_t row_mod64 =
            static_cast<std::uint32_t>(mpz_fdiv_ui(candidate, 64u));
        for (std::uint32_t rank = 0; rank < kRanks; ++rank) {
          const std::size_t cell = static_cast<std::size_t>(row) * kRanks + rank;
          if (first_factor[cell] != kNoFactor) continue;
          const auto local_count = [&](std::uint32_t radius) {
            const std::uint32_t begin = rank > radius ? rank - radius : 0u;
            const std::uint32_t end = std::min(kRanks, rank + radius + 1u);
            std::uint32_t count = 0u;
            for (std::uint32_t other = begin; other < end; ++other) {
              const std::size_t other_cell =
                  static_cast<std::size_t>(row) * kRanks + other;
              count += first_factor[other_cell] == kNoFactor ? 1u : 0u;
            }
            return count;
          };
          const std::uint32_t candidate_mod64 =
              (row_mod64 + offsets[rank]) & 63u;
          output << row_start + row << ',' << rank << ',' << offsets[rank]
                 << ',' << full_survivors[row]
                 << ',' << local_count(8u)
                 << ',' << local_count(32u)
                 << ',' << local_count(128u)
                 << ',' << (candidate_mod64 & 7u)
                 << ',' << (candidate_mod64 & 15u)
                 << ',' << candidate_mod64;
          for (std::size_t feature = 0u; feature < 3u; ++feature) {
            output << ',' << (row_moduli[feature] +
                               offsets[rank] % feature_moduli[feature]) %
                                  feature_moduli[feature];
          }
          output << ',' << static_cast<unsigned>(positive[cell]) << '\n';
        }
        mpz_add(candidate, candidate, primorial);
      }
      output.close();
      if (!output)
        throw std::runtime_error("PACER CSV write failed");
    }

    const std::uint32_t prefixes[] = {
        16384u, 65536u, 262144u, 524288u, kPrimeCount};
    const std::uint32_t ks[] = {4u, 8u, 16u, 32u, 64u};
    std::cout << std::fixed << std::setprecision(9)
              << "status=PACER_PREFIX_SCREEN row_start=" << row_start
              << " rows=" << rows
              << " ranks=" << kRanks << " positives=" << total_positive
              << " current_rank_order_avg_euler=" << current_tests / rows
              << " watched_clause_avg_euler="
              << static_cast<double>(watched_clause_euler_tests) / rows
              << " watched_clause_max_euler="
              << watched_clause_max_euler_tests
              << " watched_clause_factor_auth="
              << watched_clause_factor_authentications
              << " watched_clause_rejected_factor_witnesses="
              << watched_clause_rejected_factor_witnesses
              << " watched_clause_factor_oracle_mismatches="
              << watched_clause_factor_oracle_mismatches
              << " watched_clause_decision_mismatches="
              << watched_clause_decision_mismatches
              << " watched_clause_seconds=" << watched_clause_seconds
              << " watched_clause_gcd_seconds=" << factor_gcd_seconds
              << " active_prime_product_build_seconds=" << product_seconds
              << " composite_cells=" << composite_cells
              << " dangerous_factor_events=" << dangerous_factor_events
              << " compatible_only_factor_cells="
              << compatible_only_factor_cells
              << " mixed_factor_cells=" << mixed_factor_cells
              << " compatible_only_rows=" << compatible_only_rows
              << " compatible_only_max_per_row="
              << compatible_only_max_per_row
              << " negative_factor_cells=" << negative_factor_cells
              << " negative_factor_witnesses=" << negative_factor_witnesses
              << " negative_factor_euler_positive_mismatches="
              << negative_factor_euler_positive_mismatches
              << " dangerous_actual_euler_positives="
              << dangerous_actual_euler_positives
              << " dangerous_rows=" << dangerous_rows
              << " dangerous_max_per_row=" << dangerous_max_per_row
              << " pacer_first_euler_rows=" << pacer_first_euler_rows
              << " pacer_exact_rows=" << pacer_exact_rows
              << " pacer_exact_empty_rows=" << pacer_exact_empty_rows
              << " pacer_exact_nonempty_rows="
              << pacer_exact_nonempty_rows
              << " pacer_empty_words=" << pacer_empty_words.str()
              << " pacer_exact_batches=" << pacer_exact_batches
              << " pacer_total_batches=" << (rows / 32u)
              << " pacer_max_first_euler_probe="
              << pacer_max_first_euler_probe
              << " pacer_avg_euler_tests="
              << static_cast<double>(pacer_euler_tests) / rows
              << " pacer_exact_seconds=" << pacer_exact_seconds
              << " dangerous_factor_witnesses="
              << dangerous_factor_witnesses
              << " dangerous_event_fraction="
              << (composite_cells != 0u
                      ? static_cast<double>(dangerous_factor_events) /
                            static_cast<double>(composite_cells)
                      : 0.0)
              << " factor_screen_seconds=" << factor_screen_seconds
              << " dangerous_screen_seconds=" << dangerous_seconds
              << " batch_avg_euler="
              << static_cast<double>(batch_euler_tests) / rows
              << " batch_max_euler=" << batch_max_euler_tests
              << " batch_rounds=" << batch_rounds
              << " batch_factor_auth=" << batch_factor_authentications
              << " batch_rejected_factor_witnesses="
              << batch_rejected_factor_witnesses
              << " batch_factor_oracle_mismatches="
              << batch_factor_oracle_mismatches
              << " batch_decision_mismatches=" << batch_decision_mismatches
              << " batch_serial_path_mismatches="
              << batch_serial_path_mismatches
              << " batch_seconds=" << batch_seconds
              << " batch_product_seconds=" << batch_product_seconds
              << " batch_remainder_seconds=" << batch_remainder_seconds
              << " batch_leaf_seconds=" << batch_leaf_seconds
              << " factor_auth_speedup="
              << (batch_remainder_seconds + batch_leaf_seconds > 0.0
                      ? factor_gcd_seconds /
                            (batch_remainder_seconds + batch_leaf_seconds)
                      : 0.0)
              << '\n';
    for (std::uint32_t prefix : prefixes) {
      if (prefix > kPrimeCount) continue;
      std::vector<std::uint32_t> population(rows, 0u), positives(rows, 0u), full(rows, 0u);
      std::uint64_t prefix_current_tests = 0u;
      std::uint64_t prefix_pacer_tests = 0u;
      for (std::uint32_t row = 0; row < rows; ++row) {
        for (std::uint32_t rank = 0; rank < kRanks; ++rank) {
          const std::size_t cell = static_cast<std::size_t>(row) * kRanks + rank;
          if (first_factor[cell] == kNoFactor || first_factor[cell] >= prefix)
            ++population[row];
          if (first_factor[cell] == kNoFactor) ++full[row];
          if (positive[cell]) ++positives[row];
        }
        const auto count_until_positive = [&](const std::vector<std::uint32_t>& order) {
          std::uint32_t tested = 0u;
          for (const std::uint32_t rank : order) {
            const std::size_t cell = static_cast<std::size_t>(row) * kRanks + rank;
            if (first_factor[cell] != kNoFactor && first_factor[cell] < prefix)
              continue;
            ++tested;
            if (positive[cell]) break;
          }
          return tested;
        };
        std::vector<std::uint32_t> current_ranks(kRanks, 0u);
        for (std::uint32_t rank = 0u; rank < kRanks; ++rank)
          current_ranks[rank] = rank;
        prefix_current_tests += count_until_positive(current_ranks);
        prefix_pacer_tests += count_until_positive(pacer_ranks);
      }
      std::cout << "prefix=" << prefix << " last_prime=" << primes[prefix - 1u]
                << " avg_prefix_survivors=";
      double avg = 0.0, avg_full = 0.0;
      for (std::uint32_t row = 0; row < rows; ++row) { avg += population[row]; avg_full += full[row]; }
      std::cout << avg / rows << " avg_full_survivors=" << avg_full / rows
                << " current_order_avg_euler="
                << static_cast<double>(prefix_current_tests) / rows
                << " pacer_order_avg_euler="
                << static_cast<double>(prefix_pacer_tests) / rows << '\n';
      for (std::uint32_t k : ks) {
        double coverage = 0.0;
        double selected = 0.0;
        for (std::uint32_t row = 0; row < rows; ++row) {
          coverage += 1.0 - miss_probability(population[row], positives[row], k);
          selected += std::min(k, population[row]);
        }
        std::cout << " prefix=" << prefix << " K=" << k
                  << " expected_row_hit=" << coverage / rows
                  << " selected_candidates=" << selected / rows
                  << " expected_full_survivors_selected="
                  << (selected / rows) * (avg_full / avg) << '\n';
      }
    }
    mpz_clears(candidate, row0, primorial, offset, NULL);
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "PACER prefix screen failed: " << e.what() << '\n';
    return 1;
  }
}

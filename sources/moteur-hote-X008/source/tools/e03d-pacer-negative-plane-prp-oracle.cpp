// SPDX-License-Identifier: GPL-3.0-or-later
// Bounded host oracle for the PACER negative-plane PRP consequence.
//
// This is deliberately separate from the CUDA pipeline.  It reconstructs the
// 16M-prime/761-rank/512-row S512 geometry, builds the existing prefix sieve,
// applies the exact SparseTailFactorCalendar predicate, and then counts the
// rank-major queue tests with and without the negative plane.  The PRP count is
// a serial queue accounting oracle; it is not a GPU or Horizon throughput
// claim.

#include <gmp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

constexpr std::uint32_t kCrtPrimes = 74u;
constexpr std::uint32_t kPrimeCount = 16000000u;
constexpr std::uint32_t kRows = 512u;
constexpr std::uint32_t kScanBegin = 1u;
constexpr std::uint32_t kScanEnd = 11319u;
constexpr std::uint32_t kRanks = 761u;
constexpr std::uint32_t kWindow = kScanEnd - 1u;
constexpr std::uint32_t kPrefixEnd = 262144u;
constexpr std::uint32_t kMinimumTailFactor = 1000000u;
constexpr std::uint32_t kWords = (kRanks + 31u) / 32u;

constexpr std::uint8_t kOffsetBinPriority[89u] = {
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

void set10(mpz_t value, const char* text) {
  if (mpz_set_str(value, text, 10) != 0)
    throw std::runtime_error("invalid frozen integer");
}

std::vector<std::uint32_t> first_primes(std::uint32_t count) {
  const double n = static_cast<double>(count);
  std::uint32_t limit = static_cast<std::uint32_t>(
      n * (std::log(n) + std::log(std::log(n))) + 128.0);
  for (;;) {
    std::vector<unsigned char> composite(
        static_cast<std::size_t>(limit) + 1u, 0u);
    for (std::uint32_t p = 2u;
         static_cast<std::uint64_t>(p) * p <= limit; ++p) {
      if (composite[p] != 0u)
        continue;
      for (std::uint64_t multiple =
               static_cast<std::uint64_t>(p) * p;
           multiple <= limit; multiple += p) {
        composite[static_cast<std::size_t>(multiple)] = 1u;
      }
    }
    std::vector<std::uint32_t> primes;
    primes.reserve(count);
    for (std::uint32_t value = 2u;
         value <= limit && primes.size() < count; ++value) {
      if (composite[value] == 0u)
        primes.push_back(value);
    }
    if (primes.size() == count)
      return primes;
    limit *= 2u;
  }
}

std::uint32_t pow2_mod(std::uint32_t exponent, std::uint32_t modulus) {
  std::uint64_t result = 1u;
  std::uint64_t value = 2u;
  while (exponent != 0u) {
    if ((exponent & 1u) != 0u)
      result = result * value % modulus;
    value = value * value % modulus;
    exponent >>= 1u;
  }
  return static_cast<std::uint32_t>(result);
}

std::uint32_t euclid_jump(std::uint32_t prime, std::uint32_t step,
                          std::uint32_t left, std::uint32_t right) {
  std::uint32_t stack_prime[40u];
  std::uint32_t stack_step[40u];
  std::uint32_t stack_left[40u];
  std::uint32_t depth = 0u;
  std::uint64_t result = 0u;
  if (step == 0u || left == 0u || left > right || right >= prime)
    return 0u;
  for (;;) {
    const std::uint32_t delta = right - left;
    if (step > (prime >> 1u)) {
      left += delta;
      step = prime - step;
      left = prime - left;
    }
    const std::uint32_t left_div = (left - 1u) / step;
    const std::uint32_t left_mod = left - left_div * step;
    const std::uint32_t right_mod = left_mod + delta;
    if (right_mod >= step) {
      result = static_cast<std::uint64_t>(left_div) + 1u;
      break;
    }
    if (depth >= 40u)
      return 0u;
    stack_prime[depth] = prime;
    stack_step[depth] = step;
    stack_left[depth] = left;
    ++depth;
    const std::uint32_t new_step = step - (prime % step);
    prime = step;
    step = new_step;
    left = left_mod;
    right = right_mod;
  }
  while (depth != 0u) {
    --depth;
    result =
        (result * stack_prime[depth] + stack_left[depth] - 1u) /
            stack_step[depth] +
        1u;
  }
  return result > UINT32_MAX ? 0u : static_cast<std::uint32_t>(result);
}

std::vector<std::uint32_t> make_ranks(
    const std::vector<std::uint32_t>& primes, mpz_srcptr offset) {
  std::vector<std::uint32_t> offsets;
  offsets.reserve(kRanks);
  for (std::uint32_t value = kScanBegin; value < kScanEnd; ++value) {
    bool survives = true;
    for (std::uint32_t index = 0u; index < kCrtPrimes; ++index) {
      const std::uint32_t prime = primes[index];
      const std::uint32_t base =
          static_cast<std::uint32_t>(mpz_fdiv_ui(offset, prime));
      if ((base + value % prime) % prime == 0u) {
        survives = false;
        break;
      }
    }
    if (survives)
      offsets.push_back(value);
  }
  if (offsets.size() != kRanks)
    throw std::runtime_error("rank count mismatch");
  std::stable_sort(
      offsets.begin(), offsets.end(), [](std::uint32_t left,
                                         std::uint32_t right) {
        const std::uint32_t left_bin = left / 128u;
        const std::uint32_t right_bin = right / 128u;
        return kOffsetBinPriority[left_bin] != kOffsetBinPriority[right_bin]
            ? kOffsetBinPriority[left_bin] < kOffsetBinPriority[right_bin]
            : left < right;
      });
  return offsets;
}

bool euler2(mpz_srcptr candidate) {
  mpz_t exponent;
  mpz_t residue;
  mpz_t expected;
  mpz_inits(exponent, residue, expected, nullptr);
  mpz_sub_ui(exponent, candidate, 1u);
  mpz_fdiv_q_2exp(exponent, exponent, 1u);
  mpz_set_ui(expected, 2u);
  mpz_powm(residue, expected, exponent, candidate);
  const unsigned long mod8 = mpz_fdiv_ui(candidate, 8u);
  const bool positive_sign = mod8 == 1u || mod8 == 7u;
  bool result = false;
  if (positive_sign) {
    result = mpz_cmp_ui(residue, 1u) == 0;
  } else {
    mpz_sub_ui(expected, candidate, 1u);
    result = mpz_cmp(residue, expected) == 0;
  }
  mpz_clears(expected, residue, exponent, nullptr);
  return result;
}

bool tail_compatible(std::uint32_t prime, std::uint32_t row,
                     std::uint32_t offset, std::uint32_t base_period,
                     std::uint32_t step_period, std::uint32_t base_mod8,
                     std::uint32_t step_mod8) {
  const std::uint32_t period = 2u * (prime - 1u);
  const std::uint32_t n_mod_period = static_cast<std::uint32_t>(
      (static_cast<std::uint64_t>(base_period) +
       static_cast<std::uint64_t>(row) * step_period + offset) % period);
  if ((n_mod_period & 1u) == 0u)
    throw std::runtime_error("tail parity invariant failed");
  const std::uint32_t residue =
      pow2_mod((n_mod_period - 1u) / 2u, prime);
  const std::uint32_t n_mod8 = static_cast<std::uint32_t>(
      (base_mod8 + static_cast<std::uint64_t>(row) * step_mod8 + offset) &
      7u);
  const bool positive_sign = n_mod8 == 1u || n_mod8 == 7u;
  return positive_sign ? residue == 1u : residue == prime - 1u;
}

std::uint64_t popcount(const std::vector<std::uint32_t>& words) {
  std::uint64_t result = 0u;
  for (std::uint32_t value : words) {
    while (value != 0u) {
      value &= value - 1u;
      ++result;
    }
  }
  return result;
}

}  // namespace

int main() {
  try {
    const auto started = std::chrono::steady_clock::now();
    const std::vector<std::uint32_t> primes = first_primes(kPrimeCount);
    mpz_t offset;
    mpz_t primorial;
    mpz_t row0;
    mpz_t row_value;
    mpz_t candidate;
    mpz_inits(offset, primorial, row0, row_value, candidate, nullptr);
    set10(offset, kOffset);
    set10(primorial, kPrimorial);
    set10(row0, kCanonicalRow);
    mpz_submul_ui(row0, primorial, 2440u);
    const std::vector<std::uint32_t> offsets = make_ranks(primes, offset);
    std::vector<std::int32_t> rank_by_offset(kScanEnd, -1);
    for (std::uint32_t rank = 0u; rank < offsets.size(); ++rank)
      rank_by_offset[offsets[rank]] = static_cast<std::int32_t>(rank);

    const std::size_t bitmap_size =
        static_cast<std::size_t>(kRows) * kWords;
    std::vector<std::uint32_t> prefix(bitmap_size, 0u);
    std::vector<std::uint32_t> negative(bitmap_size, 0u);
    const std::uint32_t tail_first = static_cast<std::uint32_t>(
        std::lower_bound(primes.begin(), primes.end(), kMinimumTailFactor) -
        primes.begin());

    for (std::uint32_t index = kCrtPrimes; index < kPrefixEnd; ++index) {
      const std::uint32_t prime = primes[index];
      const std::uint32_t step =
          static_cast<std::uint32_t>(mpz_fdiv_ui(primorial, prime));
      std::uint32_t residue =
          static_cast<std::uint32_t>(mpz_fdiv_ui(row0, prime));
      for (std::uint32_t row = 0u; row < kRows; ++row) {
        std::uint32_t value = residue == 0u ? 0u : prime - residue;
        while (value < kScanEnd) {
          const std::int32_t rank = rank_by_offset[value];
          if (rank >= 0) {
            prefix[static_cast<std::size_t>(row) * kWords +
                   (static_cast<std::uint32_t>(rank) >> 5u)] |=
                UINT32_C(1) << (static_cast<std::uint32_t>(rank) & 31u);
          }
          if (prime > kScanEnd - value)
            break;
          value += prime;
        }
        residue = static_cast<std::uint32_t>(
            (static_cast<std::uint64_t>(residue) + step) % prime);
      }
    }

    const std::uint32_t base_mod8 =
        static_cast<std::uint32_t>(mpz_fdiv_ui(row0, 8u));
    const std::uint32_t step_mod8 =
        static_cast<std::uint32_t>(mpz_fdiv_ui(primorial, 8u));
    std::uint64_t tail_events = 0u;
    std::uint64_t tail_negative_events = 0u;
    for (std::uint32_t index = tail_first; index < kPrimeCount; ++index) {
      const std::uint32_t prime = primes[index];
      const std::uint32_t step =
          static_cast<std::uint32_t>(mpz_fdiv_ui(primorial, prime));
      const std::uint32_t period = 2u * (prime - 1u);
      const std::uint32_t base_period =
          static_cast<std::uint32_t>(mpz_fdiv_ui(row0, period));
      const std::uint32_t step_period =
          static_cast<std::uint32_t>(mpz_fdiv_ui(primorial, period));
      std::uint32_t modulo = static_cast<std::uint32_t>(
          (static_cast<std::uint64_t>(mpz_fdiv_ui(row0, prime)) + kWindow) %
          prime);
      std::uint32_t row = 0u;
      while (row < kRows) {
        if (modulo <= kWindow) {
          const std::uint32_t value = kWindow - modulo;
          const std::int32_t rank = rank_by_offset[value];
          if (rank >= 0) {
            ++tail_events;
            if (!tail_compatible(prime, row, value, base_period,
                                 step_period, base_mod8, step_mod8)) {
              ++tail_negative_events;
              negative[static_cast<std::size_t>(row) * kWords +
                       (static_cast<std::uint32_t>(rank) >> 5u)] |=
                  UINT32_C(1) << (static_cast<std::uint32_t>(rank) & 31u);
            }
          }
          ++row;
          if (row >= kRows)
            break;
          modulo += step;
          if (modulo >= prime)
            modulo -= prime;
          continue;
        }
        const std::uint32_t jump = euclid_jump(
            prime, step, prime - modulo, prime - modulo + kWindow);
        if (jump == 0u)
          throw std::runtime_error("tail Euclid jump failed closed");
        if (jump >= kRows - row)
          break;
        row += jump;
        modulo = static_cast<std::uint32_t>(
            (static_cast<std::uint64_t>(step) * row +
             static_cast<std::uint64_t>(mpz_fdiv_ui(row0, prime)) +
             kWindow) % prime);
      }
    }

    std::vector<unsigned char> positive(bitmap_size * 32u, 0u);
    std::uint64_t baseline_candidates = 0u;
    std::uint64_t negative_candidates = 0u;
    std::uint64_t baseline_tests = 0u;
    std::uint64_t negative_tests = 0u;
    std::uint64_t positive_rows = 0u;
    std::uint64_t removed_candidates = 0u;
    std::uint64_t removed_before_winner = 0u;
    std::uint64_t false_negative_cells = 0u;
    for (std::uint32_t row = 0u; row < kRows; ++row) {
      mpz_set(row_value, row0);
      mpz_addmul_ui(row_value, primorial, row);
      std::uint32_t baseline_winner = kRanks;
      for (std::uint32_t rank = 0u; rank < kRanks; ++rank) {
        const std::size_t cell = static_cast<std::size_t>(row) * kWords +
                                 (rank >> 5u);
        const std::uint32_t bit = UINT32_C(1) << (rank & 31u);
        if ((prefix[cell] & bit) != 0u)
          continue;
        ++baseline_candidates;
        mpz_set(candidate, row_value);
        mpz_add_ui(candidate, candidate, offsets[rank]);
        const bool probable = euler2(candidate);
        positive[static_cast<std::size_t>(row) * kRanks + rank] =
            probable ? 1u : 0u;
        if (probable && baseline_winner == kRanks)
          baseline_winner = rank;
      }
      if (baseline_winner != kRanks)
        ++positive_rows;
      for (std::uint32_t rank = 0u; rank < kRanks; ++rank) {
        const std::size_t cell = static_cast<std::size_t>(row) * kWords +
                                 (rank >> 5u);
        const std::uint32_t bit = UINT32_C(1) << (rank & 31u);
        if ((prefix[cell] & bit) != 0u)
          continue;
        if ((negative[cell] & bit) != 0u) {
          ++removed_candidates;
          if (rank < baseline_winner)
            ++removed_before_winner;
          if (positive[static_cast<std::size_t>(row) * kRanks + rank] != 0u)
            ++false_negative_cells;
          continue;
        }
        ++negative_candidates;
      }
      for (std::uint32_t rank = 0u; rank < kRanks; ++rank) {
        const std::size_t cell = static_cast<std::size_t>(row) * kWords +
                                 (rank >> 5u);
        const std::uint32_t bit = UINT32_C(1) << (rank & 31u);
        if ((prefix[cell] & bit) != 0u ||
            (negative[cell] & bit) != 0u)
          continue;
        ++negative_tests;
        if (positive[static_cast<std::size_t>(row) * kRanks + rank] != 0u)
          break;
      }
      for (std::uint32_t rank = 0u; rank < kRanks; ++rank) {
        const std::size_t cell = static_cast<std::size_t>(row) * kWords +
                                 (rank >> 5u);
        const std::uint32_t bit = UINT32_C(1) << (rank & 31u);
        if ((prefix[cell] & bit) != 0u)
          continue;
        ++baseline_tests;
        if (positive[static_cast<std::size_t>(row) * kRanks + rank] != 0u)
          break;
      }
    }
    const std::uint64_t negative_bits = popcount(negative);
    const double reduction = baseline_tests == 0u
        ? 0.0
        : static_cast<double>(baseline_tests - negative_tests) * 100.0 /
              static_cast<double>(baseline_tests);
    std::cout << std::fixed << std::setprecision(6)
              << "status=PASS geometry=16m/761/512"
              << " tail_first_prime_index=" << tail_first
              << " tail_events=" << tail_events
              << " tail_negative_events=" << tail_negative_events
              << " tail_negative_bits=" << negative_bits
              << " baseline_candidates=" << baseline_candidates
              << " negative_candidates=" << negative_candidates
              << " removed_candidates=" << removed_candidates
              << " removed_before_winner=" << removed_before_winner
              << " baseline_prp_tests=" << baseline_tests
              << " negative_plane_prp_tests=" << negative_tests
              << " removed_prp_tests=" << (baseline_tests - negative_tests)
              << " prp_reduction_percent=" << reduction
              << " positive_rows=" << positive_rows
              << " false_negative_cells=" << false_negative_cells
              << " elapsed_seconds="
              << std::chrono::duration<double>(
                     std::chrono::steady_clock::now() - started)
                     .count()
              << " gpu_e2e_claim=0\n";
    mpz_clears(candidate, row_value, row0, primorial, offset, nullptr);
    return false_negative_cells == 0u ? 0 : 3;
  } catch (const std::exception& error) {
    std::cerr << "status=FAIL " << error.what() << '\n';
    return 1;
  }
}

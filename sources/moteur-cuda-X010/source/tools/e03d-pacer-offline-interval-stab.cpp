// SPDX-License-Identifier: GPL-3.0-or-later
//
// Isolated, host-only bridge for the S512/PACER tail filter.
//
// Changed axis: a tail prime is no longer a 512-row scan.  The 512 modular
// orbit is queried as a quotient sequence: floor_sum counts all rows whose
// residue enters the factor interval, and binary rank-select reports only
// those rows.  The reported negative events are then put in one contiguous
// row/rank tape (CSR offsets + sorted events).  This deliberately has no
// persistent wheel, pointer buckets, atomics, or production/WIZZ mutation.
//
// This file includes the frozen PACER constants and GMP Euler-Jacobi oracle
// from the existing prefix screen, but has its own projection and control.

#define main e03d_pacer_prefix_embedded_main
#include "e03d-pacer-prefix-screen.cpp"
#undef main

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace offline_interval_stab {

constexpr std::uint32_t kRows = 512u;
constexpr std::uint32_t kLimit = kScanEnd - 1u;
constexpr std::uint32_t kBitmapWords = (kRanks + 31u) / 32u;
constexpr std::uint32_t kPrefixPrimeCount = 262144u;
constexpr std::uint32_t kInvalidRank = UINT32_MAX;

struct CalendarPrime {
  std::uint32_t prime;
  std::uint32_t step;
  std::uint32_t row_initial;
  std::uint32_t period_base;
  std::uint32_t period_step;
};

struct Event {
  std::uint32_t row;
  std::uint32_t rank;
  std::uint32_t prime;
  std::uint32_t offset;
};

static_assert(sizeof(Event) == 16u, "offline event ABI drift");

struct Counters {
  std::uint64_t prime_queries = 0u;
  std::uint64_t floor_sum_iterations = 0u;
  std::uint64_t select_probes = 0u;
  std::uint64_t interval_hits = 0u;
  std::uint64_t factor_events = 0u;
  std::uint64_t compatible_events = 0u;
  std::uint64_t negative_events = 0u;
  std::uint64_t negative_cells = 0u;
  std::uint64_t duplicate_negative_events = 0u;
  std::uint32_t error_mask = 0u;
};

struct Projection {
  Counters counters;
  std::vector<std::uint32_t> bitmap;
  std::vector<std::uint32_t> witness;
  double seconds = 0.0;
};

struct GmpGate {
  std::uint64_t checked_negative_cells = 0u;
  std::uint64_t invalid_witnesses = 0u;
  std::uint64_t false_negatives = 0u;
  double seconds = 0.0;
};

std::uint64_t floor_sum_unsigned(
    std::uint64_t n, std::uint64_t modulus, std::uint64_t multiplier,
    std::uint64_t additive, std::uint64_t* iterations) {
  if (modulus == 0u)
    throw std::runtime_error("floor_sum modulus is zero");
  std::uint64_t answer = 0u;
  for (;;) {
    ++*iterations;
    if (multiplier >= modulus) {
      answer += (n - 1u) * n * (multiplier / modulus) / 2u;
      multiplier %= modulus;
    }
    if (additive >= modulus) {
      answer += n * (additive / modulus);
      additive %= modulus;
    }
    const std::uint64_t maximum = multiplier * n + additive;
    if (maximum < modulus)
      return answer;
    n = maximum / modulus;
    additive = maximum % modulus;
    const std::uint64_t old_modulus = modulus;
    modulus = multiplier;
    multiplier = old_modulus;
    if (modulus == 0u)
      throw std::runtime_error("floor_sum descended to zero modulus");
  }
}

// Number of rows k in [0,count) with
//   (initial + step*k) mod prime <= limit.
// This is a quotient-sequence range report, not a row-by-row traversal.
std::uint32_t interval_hits_prefix(
    std::uint32_t count, std::uint32_t prime, std::uint32_t step,
    std::uint32_t initial, std::uint32_t limit,
    std::uint64_t* floor_sum_iterations) {
  if (count == 0u)
    return 0u;
  const std::uint64_t threshold = static_cast<std::uint64_t>(limit) + 1u;
  const std::uint64_t low = floor_sum_unsigned(
      count, prime, step, initial, floor_sum_iterations);
  const std::uint64_t high = floor_sum_unsigned(
      count, prime, step,
      static_cast<std::uint64_t>(initial) + prime - threshold,
      floor_sum_iterations);
  const std::uint64_t greater_equal = high - low;
  return static_cast<std::uint32_t>(count - greater_equal);
}

std::uint32_t select_hit_row(
    const CalendarPrime& record, std::uint32_t ordinal,
    Counters* counters) {
  if (ordinal == 0u)
    throw std::runtime_error("select ordinal must be one-based");
  std::uint32_t low = 0u;
  std::uint32_t high = kRows - 1u;
  const std::uint32_t initial = static_cast<std::uint32_t>(
      (static_cast<std::uint64_t>(record.row_initial) + kLimit) %
      record.prime);
  while (low < high) {
    ++counters->select_probes;
    const std::uint32_t middle = low + (high - low) / 2u;
    const std::uint32_t hits = interval_hits_prefix(
        middle + 1u, record.prime, record.step, initial, kLimit,
        &counters->floor_sum_iterations);
    if (hits >= ordinal)
      high = middle;
    else
      low = middle + 1u;
  }
  return low;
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

bool event_compatible(
    const CalendarPrime& record, std::uint32_t row, std::uint32_t offset,
    std::uint32_t base_mod8, std::uint32_t step_mod8,
    std::uint32_t* error_mask) {
  const std::uint32_t period = 2u * (record.prime - 1u);
  const std::uint32_t row_period = static_cast<std::uint32_t>(
      (static_cast<std::uint64_t>(record.period_base) +
       static_cast<std::uint64_t>(row) * record.period_step) % period);
  const std::uint32_t n_mod_period = static_cast<std::uint32_t>(
      (static_cast<std::uint64_t>(row_period) + offset) % period);
  if ((n_mod_period & 1u) == 0u) {
    *error_mask |= 1u;
    return true;
  }
  const std::uint32_t residue =
      pow2_mod((n_mod_period - 1u) / 2u, record.prime);
  const std::uint32_t n_mod8 = static_cast<std::uint32_t>(
      (static_cast<std::uint64_t>(base_mod8) +
       static_cast<std::uint64_t>(row) * step_mod8 + offset) & 7u);
  const bool positive_sign = n_mod8 == 1u || n_mod8 == 7u;
  return positive_sign ? residue == 1u : residue == record.prime - 1u;
}

void mark_negative(Projection* projection, std::uint32_t row,
                   std::uint32_t rank, std::uint32_t prime) {
  ++projection->counters.negative_events;
  const std::size_t word = static_cast<std::size_t>(row) * kBitmapWords +
                           rank / 32u;
  const std::uint32_t bit = 1u << (rank & 31u);
  if ((projection->bitmap[word] & bit) == 0u) {
    projection->bitmap[word] |= bit;
    ++projection->counters.negative_cells;
    projection->witness[static_cast<std::size_t>(row) * kRanks + rank] =
        prime;
  } else {
    ++projection->counters.duplicate_negative_events;
  }
}

std::vector<std::uint32_t> make_rank_map(
    const std::vector<std::uint32_t>& primes,
    std::vector<std::uint32_t>* offsets) {
  mpz_t frozen_offset;
  mpz_init(frozen_offset);
  set10(frozen_offset, kOffset);
  std::array<std::uint32_t, kCrtPrimes> base{};
  for (std::uint32_t index = 0u; index < kCrtPrimes; ++index)
    base[index] = static_cast<std::uint32_t>(
        mpz_fdiv_ui(frozen_offset, primes[index]));
  mpz_clear(frozen_offset);

  std::vector<std::uint32_t> rank_by_relative_offset(
      kScanEnd - kScanBegin, kInvalidRank);
  for (std::uint32_t offset = kScanBegin; offset < kScanEnd; ++offset) {
    bool survives = true;
    for (std::uint32_t index = 0u; index < kCrtPrimes; ++index) {
      const std::uint32_t prime = primes[index];
      if ((base[index] + offset % prime) % prime == 0u) {
        survives = false;
        break;
      }
    }
    if (survives)
      offsets->push_back(offset);
  }
  if (offsets->size() != kRanks || offsets->front() != 7u ||
      offsets->back() != 11311u)
    throw std::runtime_error("sparse rank identity mismatch");

  std::stable_sort(
      offsets->begin(), offsets->end(),
      [](std::uint32_t left, std::uint32_t right) {
        const std::uint32_t left_bin = left / kPacerOffsetBinWidth;
        const std::uint32_t right_bin = right / kPacerOffsetBinWidth;
        const std::uint8_t left_priority =
            kPacerOffsetBinPriority[left_bin];
        const std::uint8_t right_priority =
            kPacerOffsetBinPriority[right_bin];
        return left_priority != right_priority
            ? left_priority < right_priority
            : left < right;
      });
  std::fill(rank_by_relative_offset.begin(),
            rank_by_relative_offset.end(), kInvalidRank);
  for (std::size_t rank = 0u; rank < offsets->size(); ++rank)
    rank_by_relative_offset[(*offsets)[rank] - kScanBegin] =
        static_cast<std::uint32_t>(rank);
  if (rank_by_relative_offset[7u - kScanBegin] != 10u ||
      rank_by_relative_offset[11311u - kScanBegin] != 139u)
    throw std::runtime_error("PACER rank-order identity mismatch");
  return rank_by_relative_offset;
}

std::vector<CalendarPrime> make_calendar(
    const std::vector<std::uint32_t>& primes, mpz_srcptr row0,
    mpz_srcptr primorial) {
  std::vector<CalendarPrime> records;
  records.reserve(primes.size() - kPrefixPrimeCount);
  for (std::uint32_t index = kPrefixPrimeCount; index < primes.size();
       ++index) {
    const std::uint32_t prime = primes[index];
    const std::uint32_t period = 2u * (prime - 1u);
    CalendarPrime record{};
    record.prime = prime;
    record.step = static_cast<std::uint32_t>(
        mpz_fdiv_ui(primorial, prime));
    record.row_initial = static_cast<std::uint32_t>(
        mpz_fdiv_ui(row0, prime));
    record.period_base = static_cast<std::uint32_t>(
        mpz_fdiv_ui(row0, period));
    record.period_step = static_cast<std::uint32_t>(
        mpz_fdiv_ui(primorial, period));
    if (record.step == 0u)
      throw std::runtime_error("tail factor divides primorial");
    records.push_back(record);
  }
  return records;
}

void init_projection(Projection* projection) {
  projection->bitmap.assign(static_cast<std::size_t>(kRows) * kBitmapWords,
                            0u);
  projection->witness.assign(static_cast<std::size_t>(kRows) * kRanks, 0u);
}

Projection project_dense(
    const std::vector<CalendarPrime>& records,
    const std::vector<std::uint32_t>& rank_by_relative_offset,
    std::uint32_t base_mod8, std::uint32_t step_mod8) {
  Projection result;
  init_projection(&result);
  const auto started = std::chrono::steady_clock::now();
  for (const CalendarPrime& record : records) {
    ++result.counters.prime_queries;
    for (std::uint32_t row = 0u; row < kRows; ++row) {
      const std::uint32_t residue = static_cast<std::uint32_t>(
          (static_cast<std::uint64_t>(record.row_initial) +
           static_cast<std::uint64_t>(row) * record.step) % record.prime);
      if (residue == 0u)
        continue;
      const std::uint32_t offset = record.prime - residue;
      if (offset == 0u || offset > kLimit)
        continue;
      const std::uint32_t rank =
          rank_by_relative_offset[offset - kScanBegin];
      if (rank == kInvalidRank)
        continue;
      ++result.counters.interval_hits;
      ++result.counters.factor_events;
      if (event_compatible(record, row, offset, base_mod8, step_mod8,
                            &result.counters.error_mask)) {
        ++result.counters.compatible_events;
      } else {
        mark_negative(&result, row, rank, record.prime);
      }
    }
  }
  result.seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - started).count();
  return result;
}

Projection project_offline(
    const std::vector<CalendarPrime>& records,
    const std::vector<std::uint32_t>& rank_by_relative_offset,
    std::uint32_t base_mod8, std::uint32_t step_mod8,
    std::vector<Event>* stream, std::vector<std::uint32_t>* row_begin) {
  Projection result;
  init_projection(&result);
  stream->clear();
  const auto started = std::chrono::steady_clock::now();
  for (const CalendarPrime& record : records) {
    ++result.counters.prime_queries;
    const std::uint32_t initial = static_cast<std::uint32_t>(
        (static_cast<std::uint64_t>(record.row_initial) + kLimit) %
        record.prime);
    const std::uint32_t hits = interval_hits_prefix(
        kRows, record.prime, record.step, initial, kLimit,
        &result.counters.floor_sum_iterations);
    result.counters.interval_hits += hits;
    for (std::uint32_t ordinal = 1u; ordinal <= hits; ++ordinal) {
      const std::uint32_t row = select_hit_row(record, ordinal, &result.counters);
      const std::uint32_t y = static_cast<std::uint32_t>(
          (static_cast<std::uint64_t>(initial) +
           static_cast<std::uint64_t>(row) * record.step) % record.prime);
      if (y > kLimit)
        throw std::runtime_error("range-select returned non-hit row");
      const std::uint32_t offset = kLimit - y;
      if (offset == 0u)
        continue;  // x=0 is not part of the PACER rank domain.
      if (offset < kScanBegin || offset >= kScanEnd)
        throw std::runtime_error("range report escaped scan interval");
      const std::uint32_t rank =
          rank_by_relative_offset[offset - kScanBegin];
      if (rank == kInvalidRank)
        continue;
      ++result.counters.factor_events;
      if (event_compatible(record, row, offset, base_mod8, step_mod8,
                            &result.counters.error_mask)) {
        ++result.counters.compatible_events;
      } else {
        ++result.counters.negative_events;
        stream->push_back({row, rank, record.prime, offset});
      }
    }
  }
  std::sort(stream->begin(), stream->end(), [](const Event& left,
                                               const Event& right) {
    return std::tie(left.row, left.rank, left.prime) <
           std::tie(right.row, right.rank, right.prime);
  });
  row_begin->assign(kRows + 1u, 0u);
  for (const Event& event : *stream)
    ++(*row_begin)[event.row + 1u];
  for (std::uint32_t row = 1u; row <= kRows; ++row)
    (*row_begin)[row] += (*row_begin)[row - 1u];
  for (const Event& event : *stream) {
    const std::size_t word = static_cast<std::size_t>(event.row) *
                             kBitmapWords + event.rank / 32u;
    const std::uint32_t bit = 1u << (event.rank & 31u);
    if ((result.bitmap[word] & bit) == 0u) {
      result.bitmap[word] |= bit;
      ++result.counters.negative_cells;
      result.witness[static_cast<std::size_t>(event.row) * kRanks +
                     event.rank] = event.prime;
    } else {
      ++result.counters.duplicate_negative_events;
    }
  }
  result.seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - started).count();
  return result;
}

GmpGate verify_gmp(
    const Projection& projection, const std::vector<std::uint32_t>& offsets,
    mpz_srcptr row0, mpz_srcptr primorial) {
  GmpGate result;
  const auto started = std::chrono::steady_clock::now();
  mpz_t row_value;
  mpz_t candidate;
  mpz_inits(row_value, candidate, NULL);
  mpz_set(row_value, row0);
  for (std::uint32_t row = 0u; row < kRows; ++row) {
    if (row != 0u)
      mpz_add(row_value, row_value, primorial);
    for (std::uint32_t rank = 0u; rank < kRanks; ++rank) {
      const std::size_t word = static_cast<std::size_t>(row) *
                               kBitmapWords + rank / 32u;
      const std::uint32_t bit = 1u << (rank & 31u);
      if ((projection.bitmap[word] & bit) == 0u)
        continue;
      ++result.checked_negative_cells;
      const std::uint32_t witness =
          projection.witness[static_cast<std::size_t>(row) * kRanks + rank];
      mpz_set(candidate, row_value);
      mpz_add_ui(candidate, candidate, offsets[rank]);
      if (witness == 0u ||
          mpz_divisible_ui_p(candidate, witness) == 0)
        ++result.invalid_witnesses;
      if (euler2(candidate))
        ++result.false_negatives;
    }
  }
  mpz_clears(candidate, row_value, NULL);
  result.seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - started).count();
  return result;
}

std::uint64_t fnv_bitmap(const std::vector<std::uint32_t>& words) {
  std::uint64_t digest = UINT64_C(1469598103934665603);
  for (const std::uint32_t word : words) {
    for (unsigned byte = 0u; byte < 4u; ++byte) {
      digest ^= static_cast<unsigned char>(word >> (8u * byte));
      digest *= UINT64_C(1099511628211);
    }
  }
  return digest;
}

}  // namespace offline_interval_stab

int main() {
  using namespace offline_interval_stab;
  try {
    const auto total_started = std::chrono::steady_clock::now();
    const std::vector<std::uint32_t> primes = first_primes(kPrimeCount);
    if (primes.size() != kPrimeCount || primes[kPrefixPrimeCount] != 3681149u ||
        primes.back() != 15485863u)
      throw std::runtime_error("frozen prime universe mismatch");

    std::vector<std::uint32_t> offsets;
    const std::vector<std::uint32_t> rank_by_relative_offset =
        make_rank_map(primes, &offsets);
    mpz_t primorial;
    mpz_t row0;
    mpz_inits(primorial, row0, NULL);
    set10(primorial, kPrimorial);
    set10(row0, kCanonicalRow);
    mpz_submul_ui(row0, primorial, kCanonicalHazard);
    const std::uint32_t base_mod8 = static_cast<std::uint32_t>(
        mpz_fdiv_ui(row0, 8u));
    const std::uint32_t step_mod8 = static_cast<std::uint32_t>(
        mpz_fdiv_ui(primorial, 8u));
    const std::vector<CalendarPrime> records =
        make_calendar(primes, row0, primorial);

    const Projection dense = project_dense(
        records, rank_by_relative_offset, base_mod8, step_mod8);
    std::vector<Event> stream;
    std::vector<std::uint32_t> row_begin;
    const Projection offline = project_offline(
        records, rank_by_relative_offset, base_mod8, step_mod8, &stream,
        &row_begin);
    if (dense.counters.error_mask != 0u || offline.counters.error_mask != 0u)
      throw std::runtime_error("Euler parity invariant failed");
    if (dense.bitmap != offline.bitmap || dense.witness != offline.witness)
      throw std::runtime_error("offline tape differs from dense oracle");
    if (dense.counters.factor_events != offline.counters.factor_events ||
        dense.counters.compatible_events != offline.counters.compatible_events ||
        dense.counters.negative_events != offline.counters.negative_events ||
        dense.counters.negative_cells != offline.counters.negative_cells)
      throw std::runtime_error("offline event conservation mismatch");
    if (row_begin.size() != kRows + 1u || row_begin.front() != 0u ||
        row_begin.back() != stream.size())
      throw std::runtime_error("CSR row tape boundary mismatch");

    const GmpGate gate = verify_gmp(offline, offsets, row0, primorial);
    const std::uint64_t dense_row_visits =
        static_cast<std::uint64_t>(records.size()) * kRows;
    const std::uint64_t tape_bytes =
        static_cast<std::uint64_t>(stream.size()) * sizeof(Event);
    const std::uint64_t csr_bytes =
        static_cast<std::uint64_t>(row_begin.size()) * sizeof(std::uint32_t);
    const double total_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - total_started).count();
    mpz_clears(row0, primorial, NULL);
    if (gate.invalid_witnesses != 0u || gate.false_negatives != 0u)
      throw std::runtime_error("GMP exactness gate failed");

    std::cout << std::fixed << std::setprecision(9)
              << "E03D_PACER_OFFLINE_INTERVAL status=EXACT_PASS"
              << " rows=" << kRows
              << " ranks=" << kRanks
              << " prefix_primes=" << kPrefixPrimeCount
              << " tail_primes=" << records.size()
              << " first_tail_prime=" << primes[kPrefixPrimeCount]
              << " last_prime=" << primes.back()
              << " dense_row_visits=" << dense_row_visits
              << " range_prime_queries=" << offline.counters.prime_queries
              << " floor_sum_iterations="
              << offline.counters.floor_sum_iterations
              << " select_probes=" << offline.counters.select_probes
              << " interval_hits=" << offline.counters.interval_hits
              << " factor_events=" << offline.counters.factor_events
              << " compatible_events=" << offline.counters.compatible_events
              << " negative_events=" << offline.counters.negative_events
              << " negative_cells=" << offline.counters.negative_cells
              << " duplicate_negative_events="
              << offline.counters.duplicate_negative_events
              << " event_count=" << stream.size()
              << " tape_bytes=" << tape_bytes
              << " csr_bytes=" << csr_bytes
              << " bitmap_fnv64=" << fnv_bitmap(offline.bitmap)
              << " dense_seconds=" << dense.seconds
              << " offline_seconds=" << offline.seconds
              << " host_projection_speedup="
              << dense.seconds / offline.seconds
              << " gmp_checked_negative_cells=" << gate.checked_negative_cells
              << " invalid_witnesses=" << gate.invalid_witnesses
              << " false_negatives=" << gate.false_negatives
              << " gmp_seconds=" << gate.seconds
              << " cuda_compile_claim=0 cuda_execution_claim=0"
              << " miner_e2e_claim=0 promotion=0"
              << "\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "E03D_PACER_OFFLINE_INTERVAL FAIL " << error.what() << '\n';
    return 1;
  }
}

// SPDX-License-Identifier: GPL-3.0-or-later
// Isolated exact S512/PACER sparse tail-factor calendar.
//
// A prime thread does not scan 512 rows.  It counts interval hits in the
// modular orbit with Euclidean floor_sum, then rank-selects only those hits.
// Euler-incompatible proper-factor events atomically set the existing PACER
// row/rank composite-bit convention.  Compatible events remain unmarked.
// Production sources and runtime state are not modified by this component.

#define main e03d_pacer_prefix_embedded_main
#include "e03d-pacer-prefix-screen.cpp"
#undef main

#include <cuda_runtime.h>

#include <array>
#include <cstring>

namespace sparse_calendar {

constexpr std::uint32_t kRows = 512u;
constexpr std::uint32_t kMinimumTailFactor = 1000000u;
constexpr std::uint32_t kBitmapWords = (kRanks + 31u) / 32u;
constexpr std::uint32_t kLimit = kScanEnd - 1u;

struct CalendarPrime {
  std::uint32_t prime;
  std::uint32_t step;
  std::uint32_t initial_modulo;
  std::uint32_t period_base;
  std::uint32_t period_step;
};

static_assert(sizeof(CalendarPrime) == 20u,
              "calendar prime ABI drift");
static_assert(kBitmapWords == 24u, "S512 bitmap ABI drift");

struct ProjectionCounters {
  std::uint64_t prime_queries;
  std::uint64_t euclid_iterations;
  std::uint64_t binary_probes;
  std::uint64_t calendar_hits;
  std::uint64_t factor_events;
  std::uint64_t compatible_events;
  std::uint64_t negative_events;
  std::uint64_t negative_cells;
  std::uint64_t duplicate_negative_events;
  std::uint32_t error_mask;
};

struct HostProjection {
  ProjectionCounters counters{};
  std::vector<std::uint32_t> bitmap;
  std::vector<std::uint32_t> witness;
  double seconds = 0.0;
};

#define E03D_CAL_HD __host__ __device__

E03D_CAL_HD std::uint64_t floor_sum_unsigned(
    std::uint64_t n, std::uint64_t modulus, std::uint64_t multiplier,
    std::uint64_t additive, std::uint64_t* iterations) {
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
  }
}

// Number of k in [0,count) for which (initial + step*k) mod prime <= limit.
// floor_sum is a Euclidean descent; this is a stack-free modular calendar.
E03D_CAL_HD std::uint32_t interval_hits_prefix(
    std::uint32_t count, std::uint32_t prime, std::uint32_t step,
    std::uint32_t initial, std::uint32_t limit,
    std::uint64_t* iterations) {
  if (count == 0u)
    return 0u;
  const std::uint64_t threshold = static_cast<std::uint64_t>(limit) + 1u;
  const std::uint64_t low = floor_sum_unsigned(
      count, prime, step, initial, iterations);
  const std::uint64_t high = floor_sum_unsigned(
      count, prime, step,
      static_cast<std::uint64_t>(initial) + prime - threshold,
      iterations);
  const std::uint64_t greater_equal = high - low;
  return static_cast<std::uint32_t>(count - greater_equal);
}

E03D_CAL_HD std::uint32_t pow2_mod(std::uint32_t exponent,
                                   std::uint32_t modulus) {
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

E03D_CAL_HD bool event_compatible(
    const CalendarPrime& record, std::uint32_t row,
    std::uint32_t offset, std::uint32_t base_mod8,
    std::uint32_t step_mod8, std::uint32_t* error_mask) {
  const std::uint32_t period = 2u * (record.prime - 1u);
  const std::uint32_t row_period = static_cast<std::uint32_t>(
      (static_cast<std::uint64_t>(record.period_base) +
       static_cast<std::uint64_t>(row) * record.period_step) % period);
  const std::uint32_t n_mod_period = static_cast<std::uint32_t>(
      (static_cast<std::uint64_t>(row_period) + offset) % period);
  if ((n_mod_period & 1u) == 0u) {
#ifdef __CUDA_ARCH__
    atomicOr(error_mask, 1u);
#else
    *error_mask |= 1u;
#endif
    return true;
  }
  const std::uint32_t residue =
      pow2_mod((n_mod_period - 1u) / 2u, record.prime);
  const std::uint32_t n_mod8 = static_cast<std::uint32_t>(
      (base_mod8 + static_cast<std::uint64_t>(row) * step_mod8 + offset) &
      7u);
  const bool positive_sign = n_mod8 == 1u || n_mod8 == 7u;
  return positive_sign ? residue == 1u : residue == record.prime - 1u;
}

E03D_CAL_HD std::uint32_t select_hit_row(
    const CalendarPrime& record, std::uint32_t ordinal,
    std::uint64_t* euclid_iterations, std::uint64_t* probes) {
  std::uint32_t low = 0u;
  std::uint32_t high = kRows - 1u;
  while (low < high) {
    ++*probes;
    const std::uint32_t middle = low + (high - low) / 2u;
    const std::uint32_t hits = interval_hits_prefix(
        middle + 1u, record.prime, record.step,
        record.initial_modulo, kLimit, euclid_iterations);
    if (hits >= ordinal)
      high = middle;
    else
      low = middle + 1u;
  }
  return low;
}

// Smallest positive row delta whose modular orbit enters [left,right].
// This is the direct Euclidean calendar used by the successor mapping.  The
// 40-frame bound is strict for operands below 2^24 (F_37 already exceeds the
// largest frozen tail prime); an overflow fails closed.
E03D_CAL_HD std::uint32_t euclid_calendar_jump(
    std::uint32_t prime, std::uint32_t step, std::uint32_t left,
    std::uint32_t right, std::uint64_t* iterations,
    std::uint32_t* maximum_depth) {
  std::uint32_t stack_prime[40];
  std::uint32_t stack_step[40];
  std::uint32_t stack_left[40];
  std::uint32_t depth = 0u;
  std::uint64_t result = 0u;
  if (step == 0u || left == 0u || left > right || right >= prime)
    return 0u;
  for (;;) {
    ++*iterations;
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
    if (depth > *maximum_depth)
      *maximum_depth = depth;
    const std::uint32_t new_step = step - (prime % step);
    prime = step;
    step = new_step;
    left = left_mod;
    right = right_mod;
  }
  while (depth != 0u) {
    ++*iterations;
    --depth;
    result =
        (result * stack_prime[depth] + stack_left[depth] - 1u) /
            stack_step[depth] +
        1u;
  }
  return result > UINT32_MAX ? 0u : static_cast<std::uint32_t>(result);
}

__global__ void pacer_sparse_tail_calendar_kernel(
    const CalendarPrime* records, std::uint32_t record_count,
    const std::uint32_t* rank_by_relative_offset, std::uint32_t base_mod8,
    std::uint32_t step_mod8, std::uint32_t* negative_bitmap,
    ProjectionCounters* counters) {
  const std::uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= record_count)
    return;
  const CalendarPrime record = records[index];
  std::uint64_t iterations = 0u;
  std::uint64_t probes = 0u;
  std::uint64_t calendar_hits = 0u;
  std::uint64_t factor_events = 0u;
  std::uint64_t compatible_events = 0u;
  std::uint64_t negative_events = 0u;
  std::uint64_t negative_cells = 0u;
  std::uint64_t duplicates = 0u;
  std::uint32_t maximum_depth = 0u;
  std::uint32_t row = 0u;
  std::uint32_t modulo = record.initial_modulo;
  while (row < kRows) {
    if (modulo <= kLimit) {
      ++calendar_hits;
      const std::uint32_t offset = kLimit - modulo;
      if (offset >= kScanBegin) {
        const std::uint32_t rank =
            rank_by_relative_offset[offset - kScanBegin];
        if (rank != UINT32_MAX) {
          ++factor_events;
          if (event_compatible(record, row, offset, base_mod8, step_mod8,
                               &counters->error_mask)) {
            ++compatible_events;
          } else {
            ++negative_events;
            const std::size_t word =
                static_cast<std::size_t>(row) * kBitmapWords +
                rank / 32u;
            const std::uint32_t bit =
                1u << (rank & 31u);
            const std::uint32_t previous =
                atomicOr(negative_bitmap + word, bit);
            if ((previous & bit) == 0u)
              ++negative_cells;
            else
              ++duplicates;
          }
        }
      }
      ++row;
      if (row >= kRows)
        break;
      modulo += record.step;
      if (modulo >= record.prime)
        modulo -= record.prime;
      continue;
    }
    ++probes;
    const std::uint32_t jump = euclid_calendar_jump(
        record.prime, record.step, record.prime - modulo,
        record.prime - modulo + kLimit, &iterations, &maximum_depth);
    if (jump == 0u) {
      atomicOr(&counters->error_mask, 2u);
      break;
    }
    if (jump >= kRows - row)
      break;
    row += jump;
    modulo = static_cast<std::uint32_t>(
        (static_cast<std::uint64_t>(record.step) * row +
         record.initial_modulo) % record.prime);
  }
  atomicAdd(&counters->prime_queries, UINT64_C(1));
  atomicAdd(&counters->euclid_iterations, iterations);
  atomicAdd(&counters->binary_probes, probes);
  atomicAdd(&counters->calendar_hits, calendar_hits);
  atomicAdd(&counters->factor_events, factor_events);
  atomicAdd(&counters->compatible_events, compatible_events);
  atomicAdd(&counters->negative_events, negative_events);
  atomicAdd(&counters->negative_cells, negative_cells);
  atomicAdd(&counters->duplicate_negative_events, duplicates);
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
  // Same wire ABI as production: index u=absolute_offset-kScanBegin and
  // UINT32_MAX means that the CRT coordinate is absent.
  std::vector<std::uint32_t> rank_by_relative_offset(
      kScanEnd - kScanBegin, UINT32_MAX);
  for (std::uint32_t offset = kScanBegin; offset < kScanEnd; ++offset) {
    bool survives = true;
    for (std::uint32_t index = 0u; index < kCrtPrimes; ++index) {
      if ((base[index] + offset % primes[index]) % primes[index] == 0u) {
        survives = false;
        break;
      }
    }
    if (survives) {
      offsets->push_back(offset);
    }
  }
  if (offsets->size() != kRanks || offsets->front() != 7u ||
      offsets->back() != 11311u)
    throw std::runtime_error("sparse calendar rank identity mismatch");
  // Production PACER reorders the physical bitmap ranks by its frozen offset
  // bins.  Rebuild the inverse map after that exact stable sort; emitting the
  // ascending CRT rank here would silently set the wrong production bits.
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
            rank_by_relative_offset.end(), UINT32_MAX);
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
    mpz_srcptr primorial, std::uint32_t minimum_factor) {
  const auto first = std::lower_bound(
      primes.begin() + kCrtPrimes, primes.end(), minimum_factor);
  std::vector<CalendarPrime> records;
  records.reserve(static_cast<std::size_t>(primes.end() - first));
  for (auto iterator = first; iterator != primes.end(); ++iterator) {
    const std::uint32_t prime = *iterator;
    const std::uint32_t period = 2u * (prime - 1u);
    CalendarPrime record{};
    record.prime = prime;
    record.step = static_cast<std::uint32_t>(
        mpz_fdiv_ui(primorial, prime));
    std::uint32_t initial = static_cast<std::uint32_t>(
        mpz_fdiv_ui(row0, prime));
    initial += kLimit;
    if (initial >= prime)
      initial -= prime;
    record.initial_modulo = initial;
    record.period_base = static_cast<std::uint32_t>(
        mpz_fdiv_ui(row0, period));
    record.period_step = static_cast<std::uint32_t>(
        mpz_fdiv_ui(primorial, period));
    if (record.step == 0u)
      throw std::runtime_error("tail factor divides S512 row step");
    records.push_back(record);
  }
  return records;
}

void record_host_event(
    const CalendarPrime& record, std::uint32_t row,
    std::uint32_t offset,
    const std::vector<std::uint32_t>& rank_by_relative_offset,
    std::uint32_t base_mod8, std::uint32_t step_mod8,
    HostProjection* projection) {
  if (offset < kScanBegin)
    return;
  const std::uint32_t rank =
      rank_by_relative_offset[offset - kScanBegin];
  if (rank == UINT32_MAX)
    return;
  ++projection->counters.factor_events;
  if (event_compatible(record, row, offset, base_mod8, step_mod8,
                       &projection->counters.error_mask)) {
    ++projection->counters.compatible_events;
    return;
  }
  ++projection->counters.negative_events;
  const std::size_t word = static_cast<std::size_t>(row) * kBitmapWords +
                           rank / 32u;
  const std::uint32_t bit =
      1u << (rank & 31u);
  if ((projection->bitmap[word] & bit) == 0u) {
    projection->bitmap[word] |= bit;
    ++projection->counters.negative_cells;
  } else {
    ++projection->counters.duplicate_negative_events;
  }
  if (!projection->witness.empty()) {
    const std::size_t cell = static_cast<std::size_t>(row) * kRanks +
                             rank;
    if (projection->witness[cell] == 0u)
      projection->witness[cell] = record.prime;
  }
}

HostProjection project_sparse(
    const std::vector<CalendarPrime>& records,
    const std::vector<std::uint32_t>& rank_by_relative_offset,
    std::uint32_t base_mod8, std::uint32_t step_mod8) {
  HostProjection result;
  result.bitmap.assign(static_cast<std::size_t>(kRows) * kBitmapWords, 0u);
  result.witness.assign(static_cast<std::size_t>(kRows) * kRanks, 0u);
  const auto started = std::chrono::steady_clock::now();
  for (const CalendarPrime& record : records) {
    ++result.counters.prime_queries;
    std::uint32_t maximum_depth = 0u;
    std::uint32_t row = 0u;
    std::uint32_t modulo = record.initial_modulo;
    while (row < kRows) {
      if (modulo <= kLimit) {
        ++result.counters.calendar_hits;
        record_host_event(record, row, kLimit - modulo,
                          rank_by_relative_offset,
                          base_mod8, step_mod8, &result);
        ++row;
        if (row >= kRows)
          break;
        modulo += record.step;
        if (modulo >= record.prime)
          modulo -= record.prime;
        continue;
      }
      ++result.counters.binary_probes;
      const std::uint32_t jump = euclid_calendar_jump(
          record.prime, record.step, record.prime - modulo,
          record.prime - modulo + kLimit,
          &result.counters.euclid_iterations, &maximum_depth);
      if (jump == 0u)
        throw std::runtime_error("Euclid calendar jump failed closed");
      if (jump >= kRows - row)
        break;
      row += jump;
      modulo = static_cast<std::uint32_t>(
          (static_cast<std::uint64_t>(record.step) * row +
           record.initial_modulo) % record.prime);
    }
  }
  result.seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - started).count();
  if (result.counters.error_mask != 0u)
    throw std::runtime_error("sparse calendar parity invariant failed");
  return result;
}

HostProjection project_dense_control(
    const std::vector<CalendarPrime>& records,
    const std::vector<std::uint32_t>& rank_by_relative_offset,
    std::uint32_t base_mod8, std::uint32_t step_mod8) {
  HostProjection result;
  result.bitmap.assign(static_cast<std::size_t>(kRows) * kBitmapWords, 0u);
  const auto started = std::chrono::steady_clock::now();
  for (const CalendarPrime& record : records) {
    ++result.counters.prime_queries;
    std::uint32_t modulo = record.initial_modulo;
    for (std::uint32_t row = 0u; row < kRows; ++row) {
      if (modulo <= kLimit) {
        ++result.counters.calendar_hits;
        record_host_event(record, row, kLimit - modulo,
                          rank_by_relative_offset,
                          base_mod8, step_mod8, &result);
      }
      modulo += record.step;
      if (modulo >= record.prime)
        modulo -= record.prime;
    }
  }
  result.seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - started).count();
  if (result.counters.error_mask != 0u)
    throw std::runtime_error("dense control parity invariant failed");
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

struct GmpGate {
  std::uint64_t checked_negative_cells = 0u;
  std::uint64_t invalid_witnesses = 0u;
  std::uint64_t false_negatives = 0u;
  double seconds = 0.0;
};

GmpGate verify_gmp(
    const HostProjection& sparse, const std::vector<std::uint32_t>& offsets,
    mpz_srcptr row0, mpz_srcptr primorial,
    std::uint32_t minimum_factor) {
  GmpGate gate;
  const auto started = std::chrono::steady_clock::now();
  mpz_t row_value;
  mpz_t candidate;
  mpz_inits(row_value, candidate, NULL);
  mpz_set(row_value, row0);
  for (std::uint32_t row = 0u; row < kRows; ++row) {
    if (row != 0u)
      mpz_add(row_value, row_value, primorial);
    for (std::uint32_t rank = 0u; rank < kRanks; ++rank) {
      const std::size_t word = static_cast<std::size_t>(row) * kBitmapWords +
                               rank / 32u;
      const std::uint32_t bit = 1u << (rank & 31u);
      if ((sparse.bitmap[word] & bit) == 0u)
        continue;
      ++gate.checked_negative_cells;
      const std::uint32_t witness =
          sparse.witness[static_cast<std::size_t>(row) * kRanks + rank];
      mpz_set(candidate, row_value);
      mpz_add_ui(candidate, candidate, offsets[rank]);
      if (witness < minimum_factor ||
          mpz_divisible_ui_p(candidate, witness) == 0)
        ++gate.invalid_witnesses;
      if (euler2(candidate))
        ++gate.false_negatives;
    }
  }
  mpz_clears(candidate, row_value, NULL);
  gate.seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - started).count();
  return gate;
}

}  // namespace sparse_calendar

#ifndef E03D_PACER_SPARSE_TAIL_CALENDAR_NO_MAIN
int main(int argc, char** argv) {
  std::uint32_t minimum_factor =
      sparse_calendar::kMinimumTailFactor;
  if (argc == 3 && std::string(argv[1]) == "--min-factor")
    minimum_factor = parse_u32(argv[2], "minimum factor");
  else if (argc != 1) {
    std::cerr << "usage: e03d-pacer-sparse-tail-calendar "
                 "[--min-factor N]\n";
    return 2;
  }
  if (minimum_factor <= sparse_calendar::kLimit)
    return 2;
  try {
    const auto total_started = std::chrono::steady_clock::now();
    const std::vector<std::uint32_t> primes = first_primes(kPrimeCount);
    std::vector<std::uint32_t> offsets;
    const std::vector<std::uint32_t> rank_by_relative_offset =
        sparse_calendar::make_rank_map(primes, &offsets);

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
    const std::vector<sparse_calendar::CalendarPrime> records =
        sparse_calendar::make_calendar(
            primes, row0, primorial, minimum_factor);

    const sparse_calendar::HostProjection sparse =
        sparse_calendar::project_sparse(
            records, rank_by_relative_offset, base_mod8, step_mod8);
    const sparse_calendar::HostProjection dense =
        sparse_calendar::project_dense_control(
            records, rank_by_relative_offset, base_mod8, step_mod8);
    if (sparse.bitmap != dense.bitmap ||
        std::memcmp(&sparse.counters.factor_events,
                    &dense.counters.factor_events,
                    5u * sizeof(std::uint64_t)) != 0) {
      throw std::runtime_error(
          "sparse calendar differs from dense recurrence control");
    }
    const sparse_calendar::GmpGate gmp = sparse_calendar::verify_gmp(
        sparse, offsets, row0, primorial, minimum_factor);
    mpz_clears(row0, primorial, NULL);
    if (gmp.invalid_witnesses != 0u || gmp.false_negatives != 0u)
      throw std::runtime_error("GMP negative-certificate gate failed");

    const std::uint64_t dense_row_visits =
        static_cast<std::uint64_t>(records.size()) *
        sparse_calendar::kRows;
    const std::uint64_t record_bytes =
        static_cast<std::uint64_t>(records.size()) *
        sizeof(sparse_calendar::CalendarPrime);
    const std::uint64_t bitmap_bytes =
        static_cast<std::uint64_t>(sparse_calendar::kRows) *
        sparse_calendar::kBitmapWords * sizeof(std::uint32_t);
    const double total_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - total_started).count();
    std::cout << std::fixed << std::setprecision(9)
              << "E03D_PACER_SPARSE_TAIL_CALENDAR status=EXACT_PASS"
              << " rows=" << sparse_calendar::kRows
              << " ranks=" << kRanks
              << " minimum_factor=" << minimum_factor
              << " maximum_factor=" << records.back().prime
              << " tail_primes=" << records.size()
              << " dense_row_visits=" << dense_row_visits
              << " calendar_hits=" << sparse.counters.calendar_hits
              << " factor_events=" << sparse.counters.factor_events
              << " compatible_events=" << sparse.counters.compatible_events
              << " negative_events=" << sparse.counters.negative_events
              << " negative_cells=" << sparse.counters.negative_cells
              << " duplicate_negative_events="
              << sparse.counters.duplicate_negative_events
              << " euclid_iterations="
              << sparse.counters.euclid_iterations
              << " jump_queries=" << sparse.counters.binary_probes
              << " gmp_checked_negative_cells="
              << gmp.checked_negative_cells
              << " invalid_witnesses=" << gmp.invalid_witnesses
              << " false_negatives=" << gmp.false_negatives
              << " bitmap_fnv64="
              << sparse_calendar::fnv_bitmap(sparse.bitmap)
              << " record_bytes=" << record_bytes
              << " bitmap_bytes=" << bitmap_bytes
              << " dense_seconds=" << dense.seconds
              << " sparse_seconds=" << sparse.seconds
              << " host_projection_speedup="
              << dense.seconds / sparse.seconds
              << " gmp_seconds=" << gmp.seconds
              << " total_seconds=" << total_seconds
              << " cuda_compile_claim=1 cuda_execution_claim=0"
              << " miner_e2e_claim=0 promotion=0\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "E03D_PACER_SPARSE_TAIL_CALENDAR FAIL "
              << error.what() << '\n';
    return 1;
  }
}
#endif

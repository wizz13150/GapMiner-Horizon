// SPDX-License-Identifier: GPL-3.0-or-later
// Changed-axis exact tail-factor calendar: persistent batch wheel.
//
// The rejected mapping launched one thread for every tail prime on every
// PACER batch.  This mapping pays that fan-out once, stores the next exact
// event row, and subsequently launches work only for primes due in the batch.

#define E03D_PACER_SPARSE_TAIL_CALENDAR_NO_MAIN 1
#include "e03d-pacer-sparse-tail-calendar.cu"
#undef E03D_PACER_SPARSE_TAIL_CALENDAR_NO_MAIN

namespace persistent_wheel {

constexpr std::uint32_t kBatchRows = 32u;
constexpr std::uint32_t kWheelSlots = 1u << 19u;
constexpr std::uint32_t kWheelMask = kWheelSlots - 1u;
constexpr std::uint32_t kInvalid = UINT32_MAX;
constexpr std::uint32_t kProductionPrefixEnd = 262144u;

struct WheelPrime {
  unsigned long long next_row;
  sparse_calendar::CalendarPrime calendar;
  std::uint32_t next_index;
};

static_assert(sizeof(WheelPrime) == 32u, "wheel prime ABI drift");

struct WheelCounters {
  unsigned long long seeded_primes;
  unsigned long long active_prime_pops;
  unsigned long long calendar_hits;
  unsigned long long factor_events;
  unsigned long long negative_events;
  unsigned long long reschedules;
  std::uint32_t integrity_errors;
};

E03D_CAL_HD unsigned long long next_hit_at_or_after(
    const sparse_calendar::CalendarPrime& record,
    unsigned long long row,
    std::uint32_t* error_mask) {
  const std::uint32_t row_mod_prime =
      static_cast<std::uint32_t>(row % record.prime);
  const std::uint32_t modulo = static_cast<std::uint32_t>(
      (static_cast<std::uint64_t>(record.initial_modulo) +
       static_cast<std::uint64_t>(row_mod_prime) * record.step) %
      record.prime);
  if (modulo <= sparse_calendar::kLimit)
    return row;
  std::uint64_t iterations = 0u;
  std::uint32_t depth = 0u;
  const std::uint32_t jump = sparse_calendar::euclid_calendar_jump(
      record.prime, record.step, record.prime - modulo,
      record.prime - modulo + sparse_calendar::kLimit,
      &iterations, &depth);
  if (jump == 0u) {
    *error_mask |= 1u;
    return ULLONG_MAX;
  }
  return row + jump;
}

__device__ __forceinline__ bool wheel_event_is_compatible(
    const sparse_calendar::CalendarPrime& record,
    unsigned long long row,
    std::uint32_t offset,
    std::uint32_t base_mod8,
    std::uint32_t step_mod8,
    std::uint32_t* integrity_errors) {
  const std::uint32_t period = 2u * (record.prime - 1u);
  const std::uint32_t row_mod_period =
      static_cast<std::uint32_t>(row % period);
  const std::uint32_t n_mod_period = static_cast<std::uint32_t>(
      (static_cast<std::uint64_t>(record.period_base) +
       static_cast<std::uint64_t>(row_mod_period) * record.period_step +
       offset) % period);
  if ((n_mod_period & 1u) == 0u) {
    atomicAdd(integrity_errors, 1u);
    return true;
  }
  const std::uint32_t residue = sparse_calendar::pow2_mod(
      (n_mod_period - 1u) / 2u, record.prime);
  const std::uint32_t n_mod8 = static_cast<std::uint32_t>(
      (base_mod8 + (row & 7u) * step_mod8 + offset) & 7u);
  const bool positive_sign = n_mod8 == 1u || n_mod8 == 7u;
  return positive_sign ? residue == 1u : residue == record.prime - 1u;
}

__device__ __forceinline__ void push_wheel(
    std::uint32_t* heads, WheelPrime* records, std::uint32_t index,
    std::uint32_t slot) {
  std::uint32_t observed = atomicAdd(heads + slot, 0u);
  do {
    records[index].next_index = observed;
    observed = atomicCAS(heads + slot, observed, index);
  } while (observed != records[index].next_index);
}

__global__ void seed_persistent_tail_wheel(
    WheelPrime* records, std::uint32_t record_count,
    unsigned long long first_row, std::uint32_t* wheel_heads,
    WheelCounters* counters) {
  const std::uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= record_count)
    return;
  std::uint32_t error = 0u;
  const unsigned long long next =
      next_hit_at_or_after(records[index].calendar, first_row, &error);
  if (error != 0u || next == ULLONG_MAX) {
    atomicAdd(&counters->integrity_errors, 1u);
    return;
  }
  records[index].next_row = next;
  const unsigned long long batch = next / kBatchRows;
  const unsigned long long first_batch = first_row / kBatchRows;
  if (batch < first_batch || batch - first_batch >= kWheelSlots) {
    atomicAdd(&counters->integrity_errors, 1u);
    return;
  }
  push_wheel(wheel_heads, records, index,
             static_cast<std::uint32_t>(batch) & kWheelMask);
  atomicAdd(&counters->seeded_primes, 1ull);
}

__global__ void detach_persistent_tail_bucket(
    std::uint32_t* wheel_heads, unsigned long long batch,
    std::uint32_t* work_head) {
  if (blockIdx.x == 0u && threadIdx.x == 0u) {
    *work_head = atomicExch(
        wheel_heads + (static_cast<std::uint32_t>(batch) & kWheelMask),
        kInvalid);
  }
}

__global__ void consume_persistent_tail_batch(
    WheelPrime* records, std::uint32_t* wheel_heads,
    std::uint32_t* work_head, unsigned long long batch,
    const std::uint32_t* rank_by_relative_offset,
    std::uint32_t rank_count, std::uint32_t bitmap_words,
    std::uint32_t base_mod8, std::uint32_t step_mod8,
    std::uint32_t* composite_bitmap, WheelCounters* counters) {
  const unsigned long long begin = batch * kBatchRows;
  const unsigned long long end = begin + kBatchRows;
  for (;;) {
    std::uint32_t index = atomicAdd(work_head, 0u);
    while (index != kInvalid) {
      const std::uint32_t next = records[index].next_index;
      const std::uint32_t observed = atomicCAS(work_head, index, next);
      if (observed == index)
        break;
      index = observed;
    }
    if (index == kInvalid)
      return;
    atomicAdd(&counters->active_prime_pops, 1ull);
    WheelPrime& state = records[index];
    if (state.next_row < begin || state.next_row >= end) {
      atomicAdd(&counters->integrity_errors, 1u);
      continue;
    }
    while (state.next_row < end) {
      const sparse_calendar::CalendarPrime record = state.calendar;
      const std::uint32_t row_mod_prime = static_cast<std::uint32_t>(
          state.next_row % record.prime);
      const std::uint32_t modulo = static_cast<std::uint32_t>(
          (static_cast<std::uint64_t>(record.initial_modulo) +
           static_cast<std::uint64_t>(row_mod_prime) * record.step) %
          record.prime);
      if (modulo > sparse_calendar::kLimit) {
        atomicAdd(&counters->integrity_errors, 1u);
        break;
      }
      atomicAdd(&counters->calendar_hits, 1ull);
      const std::uint32_t offset = sparse_calendar::kLimit - modulo;
      if (offset >= kScanBegin) {
        const std::uint32_t rank =
            rank_by_relative_offset[offset - kScanBegin];
        if (rank != kInvalid && rank < rank_count) {
          atomicAdd(&counters->factor_events, 1ull);
          if (!wheel_event_is_compatible(
                  record, state.next_row, offset, base_mod8, step_mod8,
                  &counters->integrity_errors)) {
            atomicAdd(&counters->negative_events, 1ull);
            const std::uint32_t local_row =
                static_cast<std::uint32_t>(state.next_row - begin);
            atomicOr(
                composite_bitmap +
                    static_cast<std::size_t>(local_row) * bitmap_words +
                    (rank >> 5u),
                1u << (rank & 31u));
          }
        }
      }
      std::uint32_t error = 0u;
      state.next_row = next_hit_at_or_after(
          record, state.next_row + 1u, &error);
      atomicAdd(&counters->reschedules, 1ull);
      if (error != 0u || state.next_row == ULLONG_MAX) {
        atomicAdd(&counters->integrity_errors, 1u);
        break;
      }
    }
    if (state.next_row == ULLONG_MAX)
      continue;
    const unsigned long long next_batch = state.next_row / kBatchRows;
    if (next_batch <= batch || next_batch - batch >= kWheelSlots) {
      atomicAdd(&counters->integrity_errors, 1u);
      continue;
    }
    push_wheel(wheel_heads, records, index,
               static_cast<std::uint32_t>(next_batch) & kWheelMask);
  }
}

struct HostWheelResult {
  sparse_calendar::HostProjection projection;
  std::uint64_t seeded_primes = 0u;
  std::uint64_t active_prime_pops = 0u;
  std::uint64_t reschedules = 0u;
  double seconds = 0.0;
};

HostWheelResult simulate_wheel(
    const std::vector<sparse_calendar::CalendarPrime>& records,
    const std::vector<std::uint32_t>& rank_map,
    std::uint32_t base_mod8, std::uint32_t step_mod8) {
  const auto started = std::chrono::steady_clock::now();
  HostWheelResult result;
  result.projection.bitmap.assign(
      static_cast<std::size_t>(sparse_calendar::kRows) *
          sparse_calendar::kBitmapWords,
      0u);
  result.projection.witness.assign(
      static_cast<std::size_t>(sparse_calendar::kRows) * kRanks, 0u);
  constexpr std::uint32_t batch_count =
      sparse_calendar::kRows / kBatchRows;
  std::vector<std::vector<std::uint32_t>> buckets(batch_count);
  std::vector<unsigned long long> next_rows(records.size(), 0u);
  for (std::uint32_t index = 0u; index < records.size(); ++index) {
    std::uint32_t error = 0u;
    const unsigned long long next =
        next_hit_at_or_after(records[index], 0u, &error);
    if (error != 0u)
      throw std::runtime_error("wheel seed failed");
    next_rows[index] = next;
    ++result.seeded_primes;
    const unsigned long long batch = next / kBatchRows;
    if (batch < batch_count)
      buckets[static_cast<std::size_t>(batch)].push_back(index);
  }
  for (std::uint32_t batch = 0u; batch < batch_count; ++batch) {
    const unsigned long long begin =
        static_cast<unsigned long long>(batch) * kBatchRows;
    const unsigned long long end = begin + kBatchRows;
    for (const std::uint32_t index : buckets[batch]) {
      ++result.active_prime_pops;
      unsigned long long next = next_rows[index];
      if (next < begin || next >= end)
        throw std::runtime_error("wheel bucket identity mismatch");
      while (next < end) {
        const sparse_calendar::CalendarPrime& record = records[index];
        const std::uint32_t modulo = static_cast<std::uint32_t>(
            (static_cast<std::uint64_t>(record.initial_modulo) +
             (next % record.prime) * record.step) % record.prime);
        if (modulo > sparse_calendar::kLimit)
          throw std::runtime_error("wheel event residue mismatch");
        ++result.projection.counters.calendar_hits;
        sparse_calendar::record_host_event(
            record, static_cast<std::uint32_t>(next),
            sparse_calendar::kLimit - modulo, rank_map,
            base_mod8, step_mod8, &result.projection);
        std::uint32_t error = 0u;
        next = next_hit_at_or_after(record, next + 1u, &error);
        ++result.reschedules;
        if (error != 0u)
          throw std::runtime_error("wheel reschedule failed");
      }
      next_rows[index] = next;
      const unsigned long long next_batch = next / kBatchRows;
      if (next_batch < batch_count)
        buckets[static_cast<std::size_t>(next_batch)].push_back(index);
    }
  }
  result.projection.counters.negative_cells = 0u;
  for (std::uint32_t word : result.projection.bitmap) {
    while (word != 0u) {
      word &= word - 1u;
      ++result.projection.counters.negative_cells;
    }
  }
  result.seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - started).count();
  return result;
}

}  // namespace persistent_wheel

int main() {
  try {
    const std::vector<std::uint32_t> primes = first_primes(kPrimeCount);
    std::vector<std::uint32_t> offsets;
    const std::vector<std::uint32_t> rank_map =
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
    const auto records = sparse_calendar::make_calendar(
        primes, row0, primorial,
        primes[persistent_wheel::kProductionPrefixEnd]);
    const sparse_calendar::HostProjection direct =
        sparse_calendar::project_sparse(
            records, rank_map, base_mod8, step_mod8);
    const persistent_wheel::HostWheelResult wheel =
        persistent_wheel::simulate_wheel(
            records, rank_map, base_mod8, step_mod8);
    if (direct.bitmap != wheel.projection.bitmap ||
        direct.counters.calendar_hits !=
            wheel.projection.counters.calendar_hits ||
        direct.counters.factor_events !=
            wheel.projection.counters.factor_events ||
        direct.counters.negative_events !=
            wheel.projection.counters.negative_events) {
      throw std::runtime_error("persistent wheel differs from direct oracle");
    }
    const sparse_calendar::GmpGate gmp = sparse_calendar::verify_gmp(
        wheel.projection, offsets, row0, primorial,
        primes[persistent_wheel::kProductionPrefixEnd]);
    mpz_clears(row0, primorial, NULL);
    if (gmp.false_negatives != 0u || gmp.invalid_witnesses != 0u)
      throw std::runtime_error("persistent wheel GMP gate failed");
    const std::uint64_t rejected_prime_invocations =
        static_cast<std::uint64_t>(records.size()) *
        (sparse_calendar::kRows / persistent_wheel::kBatchRows);
    std::cout << std::fixed << std::setprecision(9)
              << "E03D_PACER_PERSISTENT_WHEEL status=EXACT_PASS"
              << " records=" << records.size()
              << " rows=" << sparse_calendar::kRows
              << " batch_rows=" << persistent_wheel::kBatchRows
              << " rejected_prime_invocations="
              << rejected_prime_invocations
              << " one_time_seed_invocations=" << wheel.seeded_primes
              << " steady_active_prime_pops=" << wheel.active_prime_pops
              << " invocation_reduction="
              << static_cast<double>(rejected_prime_invocations) /
                     wheel.active_prime_pops
              << " calendar_hits=" << wheel.projection.counters.calendar_hits
              << " factor_events=" << wheel.projection.counters.factor_events
              << " negative_events=" << wheel.projection.counters.negative_events
              << " negative_cells=" << wheel.projection.counters.negative_cells
              << " reschedules=" << wheel.reschedules
              << " false_negatives=" << gmp.false_negatives
              << " invalid_witnesses=" << gmp.invalid_witnesses
              << " direct_seconds=" << direct.seconds
              << " wheel_seconds=" << wheel.seconds
              << " gmp_seconds=" << gmp.seconds
              << " wheel_head_bytes="
              << persistent_wheel::kWheelSlots * sizeof(std::uint32_t)
              << " state_bytes="
              << records.size() * sizeof(persistent_wheel::WheelPrime)
              << " cuda_compile_claim=1 cuda_execution_claim=0"
              << " miner_e2e_claim=0\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "E03D_PACER_PERSISTENT_WHEEL FAIL "
              << error.what() << '\n';
    return 1;
  }
}

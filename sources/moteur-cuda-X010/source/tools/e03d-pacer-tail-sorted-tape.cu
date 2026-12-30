// SPDX-License-Identifier: GPL-3.0-or-later
// Exact changed-axis PACER tail filter: sorted macro word tape.
//
// There is no wheel, linked list, event dispatch, or atomic bitmap write.
// Pass 1 counts rank events per prime without Euler exponentiation.  A prefix
// scan gives each prime a deterministic segment.  Pass 2 evaluates Euler once
// and emits (word-key, bit).  Radix sort plus reduce-by-key(bitwise OR) produces
// a row-major tape with one writer per destination word.  A double-buffered
// macro producer can therefore serve consecutive 512-row calls cheaply.

#define E03D_PACER_SPARSE_TAIL_CALENDAR_NO_MAIN 1
#include "e03d-pacer-sparse-tail-calendar.cu"
#undef E03D_PACER_SPARSE_TAIL_CALENDAR_NO_MAIN

namespace sorted_tape {

constexpr std::uint32_t kConsumerRows = 512u;
constexpr std::uint32_t kOracleConsumers = 4u;
constexpr std::uint32_t kOracleRows =
    kConsumerRows * kOracleConsumers;
constexpr std::uint32_t kTargetConsumers = 16u;
constexpr std::uint32_t kTargetRows =
    kConsumerRows * kTargetConsumers;
constexpr std::uint32_t kProductionPrefixEnd = 262144u;
constexpr std::uint32_t kInvalidKey = UINT32_MAX;

struct WordEvent {
  std::uint32_t key;
  std::uint32_t bits;
};

struct TapeProjection {
  std::vector<std::uint32_t> bitmap;
  std::vector<std::uint32_t> witness_first_consumer;
  std::vector<std::uint32_t> witness_all_rows;
  std::vector<WordEvent> raw_events;
  std::vector<WordEvent> reduced_events;
  std::uint64_t calendar_hits = 0u;
  std::uint64_t factor_events = 0u;
  std::uint64_t compatible_events = 0u;
  std::uint64_t negative_events = 0u;
  double seconds = 0.0;
};

E03D_CAL_HD std::uint32_t tape_next_hit(
    const sparse_calendar::CalendarPrime& record,
    std::uint32_t row, std::uint32_t horizon_rows,
    std::uint32_t* error_mask) {
  if (row >= horizon_rows)
    return horizon_rows;
  const std::uint32_t modulo = static_cast<std::uint32_t>(
      (static_cast<std::uint64_t>(record.initial_modulo) +
       static_cast<std::uint64_t>(row % record.prime) * record.step) %
      record.prime);
  if (modulo <= sparse_calendar::kLimit)
    return row;
  std::uint64_t iterations = 0u;
  std::uint32_t depth = 0u;
  const std::uint32_t jump = sparse_calendar::euclid_calendar_jump(
      record.prime, record.step, record.prime - modulo,
      record.prime - modulo + sparse_calendar::kLimit,
      &iterations, &depth);
  if (jump == 0u || jump >= horizon_rows - row)
    return jump == 0u ? (*error_mask |= 1u, horizon_rows) : horizon_rows;
  return row + jump;
}

__global__ void count_tail_tape_rank_events(
    const sparse_calendar::CalendarPrime* records,
    std::uint32_t record_count,
    const std::uint32_t* rank_by_relative_offset,
    std::uint32_t horizon_rows,
    std::uint32_t* event_counts,
    std::uint32_t* integrity_errors) {
  const std::uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= record_count)
    return;
  const sparse_calendar::CalendarPrime record = records[index];
  std::uint32_t row = 0u;
  std::uint32_t count = 0u;
  std::uint32_t error = 0u;
  while (row < horizon_rows) {
    row = tape_next_hit(record, row, horizon_rows, &error);
    if (row >= horizon_rows)
      break;
    const std::uint32_t modulo = static_cast<std::uint32_t>(
        (static_cast<std::uint64_t>(record.initial_modulo) +
         static_cast<std::uint64_t>(row % record.prime) * record.step) %
        record.prime);
    const std::uint32_t offset = sparse_calendar::kLimit - modulo;
    if (offset >= kScanBegin &&
        rank_by_relative_offset[offset - kScanBegin] != UINT32_MAX)
      ++count;
    ++row;
  }
  if (error != 0u)
    atomicAdd(integrity_errors, 1u);
  event_counts[index] = count;
}

__global__ void emit_tail_tape_word_events(
    const sparse_calendar::CalendarPrime* records,
    std::uint32_t record_count,
    const std::uint32_t* rank_by_relative_offset,
    std::uint32_t horizon_rows,
    std::uint32_t base_mod8,
    std::uint32_t step_mod8,
    const std::uint32_t* event_offsets,
    std::uint32_t* event_keys,
    std::uint32_t* event_bits,
    std::uint32_t* integrity_errors) {
  const std::uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= record_count)
    return;
  const sparse_calendar::CalendarPrime record = records[index];
  const std::uint32_t begin = event_offsets[index];
  const std::uint32_t end = event_offsets[index + 1u];
  std::uint32_t cursor = begin;
  std::uint32_t row = 0u;
  std::uint32_t error = 0u;
  while (row < horizon_rows) {
    row = tape_next_hit(record, row, horizon_rows, &error);
    if (row >= horizon_rows)
      break;
    const std::uint32_t modulo = static_cast<std::uint32_t>(
        (static_cast<std::uint64_t>(record.initial_modulo) +
         static_cast<std::uint64_t>(row % record.prime) * record.step) %
        record.prime);
    const std::uint32_t offset = sparse_calendar::kLimit - modulo;
    if (offset >= kScanBegin) {
      const std::uint32_t rank =
          rank_by_relative_offset[offset - kScanBegin];
      if (rank != UINT32_MAX) {
        if (cursor >= end) {
          error |= 2u;
          break;
        }
        WordEvent event{kInvalidKey, 0u};
        if (!sparse_calendar::event_compatible(
                record, row, offset, base_mod8, step_mod8,
                integrity_errors)) {
          event.key = row * sparse_calendar::kBitmapWords + (rank >> 5u);
          event.bits = 1u << (rank & 31u);
        }
        event_keys[cursor] = event.key;
        event_bits[cursor] = event.bits;
        ++cursor;
      }
    }
    ++row;
  }
  if (cursor != end)
    error |= 8u;
  if (error != 0u)
    atomicAdd(integrity_errors, 1u);
}

/* Input keys are already unique after radix sort/reduce-by-key. */
__global__ void serve_tail_word_tape_slice(
    const std::uint32_t* reduced_keys,
    const std::uint32_t* reduced_bits,
    std::uint32_t event_begin,
    std::uint32_t event_end,
    std::uint32_t slice_word_base,
    std::uint32_t slice_word_count,
    std::uint32_t* composite_bitmap,
    std::uint32_t* integrity_errors) {
  const std::uint32_t local = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t index = event_begin + local;
  if (index >= event_end)
    return;
  const WordEvent event{reduced_keys[index], reduced_bits[index]};
  if (event.key < slice_word_base ||
      event.key - slice_word_base >= slice_word_count ||
      event.bits == 0u) {
    atomicAdd(integrity_errors, 1u);
    return;
  }
  /* One reduced event owns this complete destination word. */
  composite_bitmap[event.key - slice_word_base] |= event.bits;
}

TapeProjection project_sorted_tape(
    const std::vector<sparse_calendar::CalendarPrime>& records,
    const std::vector<std::uint32_t>& rank_map,
    std::uint32_t base_mod8, std::uint32_t step_mod8,
    std::uint32_t rows) {
  const auto started = std::chrono::steady_clock::now();
  TapeProjection result;
  result.bitmap.assign(
      static_cast<std::size_t>(rows) * sparse_calendar::kBitmapWords, 0u);
  result.witness_first_consumer.assign(
      static_cast<std::size_t>(sparse_calendar::kRows) * kRanks, 0u);
  result.witness_all_rows.assign(
      static_cast<std::size_t>(rows) * kRanks, 0u);
  for (const sparse_calendar::CalendarPrime& record : records) {
    std::uint32_t row = 0u;
    std::uint32_t error = 0u;
    while (row < rows) {
      row = tape_next_hit(record, row, rows, &error);
      if (row >= rows)
        break;
      ++result.calendar_hits;
      const std::uint32_t modulo = static_cast<std::uint32_t>(
          (static_cast<std::uint64_t>(record.initial_modulo) +
           static_cast<std::uint64_t>(row % record.prime) * record.step) %
          record.prime);
      const std::uint32_t offset = sparse_calendar::kLimit - modulo;
      if (offset >= kScanBegin) {
        const std::uint32_t rank = rank_map[offset - kScanBegin];
        if (rank != UINT32_MAX) {
          ++result.factor_events;
          std::uint32_t compatibility_error = 0u;
          if (sparse_calendar::event_compatible(
                  record, row, offset, base_mod8, step_mod8,
                  &compatibility_error)) {
            ++result.compatible_events;
          } else {
            ++result.negative_events;
            result.raw_events.push_back(WordEvent{
                row * sparse_calendar::kBitmapWords + (rank >> 5u),
                1u << (rank & 31u)});
            const std::size_t full_cell =
                static_cast<std::size_t>(row) * kRanks + rank;
            if (result.witness_all_rows[full_cell] == 0u)
              result.witness_all_rows[full_cell] = record.prime;
            if (row < sparse_calendar::kRows) {
              const std::size_t cell =
                  static_cast<std::size_t>(row) * kRanks + rank;
              if (result.witness_first_consumer[cell] == 0u)
                result.witness_first_consumer[cell] = record.prime;
            }
          }
          if (compatibility_error != 0u)
            throw std::runtime_error("tape compatibility invariant failed");
        }
      }
      ++row;
    }
    if (error != 0u)
      throw std::runtime_error("tape Euclid invariant failed");
  }
  std::sort(result.raw_events.begin(), result.raw_events.end(),
            [](const WordEvent& left, const WordEvent& right) {
              return left.key != right.key ? left.key < right.key
                                           : left.bits < right.bits;
            });
  for (const WordEvent& event : result.raw_events) {
    if (result.reduced_events.empty() ||
        result.reduced_events.back().key != event.key) {
      result.reduced_events.push_back(event);
    } else {
      result.reduced_events.back().bits |= event.bits;
    }
  }
  for (const WordEvent& event : result.reduced_events)
    result.bitmap[event.key] |= event.bits;
  result.seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - started).count();
  return result;
}

TapeProjection project_dense_control(
    const std::vector<sparse_calendar::CalendarPrime>& records,
    const std::vector<std::uint32_t>& rank_map,
    std::uint32_t base_mod8, std::uint32_t step_mod8,
    std::uint32_t rows) {
  TapeProjection result;
  result.bitmap.assign(
      static_cast<std::size_t>(rows) * sparse_calendar::kBitmapWords, 0u);
  for (const sparse_calendar::CalendarPrime& record : records) {
    std::uint32_t modulo = record.initial_modulo;
    for (std::uint32_t row = 0u; row < rows; ++row) {
      if (modulo <= sparse_calendar::kLimit) {
        ++result.calendar_hits;
        const std::uint32_t offset = sparse_calendar::kLimit - modulo;
        if (offset >= kScanBegin) {
          const std::uint32_t rank = rank_map[offset - kScanBegin];
          if (rank != UINT32_MAX) {
            ++result.factor_events;
            std::uint32_t compatibility_error = 0u;
            if (sparse_calendar::event_compatible(
                    record, row, offset, base_mod8, step_mod8,
                    &compatibility_error)) {
              ++result.compatible_events;
            } else {
              ++result.negative_events;
              result.bitmap[static_cast<std::size_t>(row) *
                                sparse_calendar::kBitmapWords +
                            (rank >> 5u)] |= 1u << (rank & 31u);
            }
            if (compatibility_error != 0u)
              throw std::runtime_error("dense compatibility invariant failed");
          }
        }
      }
      modulo += record.step;
      if (modulo >= record.prime)
        modulo -= record.prime;
    }
  }
  return result;
}

}  // namespace sorted_tape

#ifndef E03D_PACER_TAIL_SORTED_TAPE_NO_MAIN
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
        primes[sorted_tape::kProductionPrefixEnd]);
    const sorted_tape::TapeProjection tape =
        sorted_tape::project_sorted_tape(
            records, rank_map, base_mod8, step_mod8,
            sorted_tape::kOracleRows);
    const sorted_tape::TapeProjection dense =
        sorted_tape::project_dense_control(
            records, rank_map, base_mod8, step_mod8,
            sorted_tape::kOracleRows);
    if (tape.bitmap != dense.bitmap ||
        tape.calendar_hits != dense.calendar_hits ||
        tape.factor_events != dense.factor_events ||
        tape.compatible_events != dense.compatible_events ||
        tape.negative_events != dense.negative_events) {
      throw std::runtime_error("sorted tape differs from dense oracle");
    }
    sparse_calendar::HostProjection first_consumer;
    first_consumer.bitmap.assign(
        tape.bitmap.begin(),
        tape.bitmap.begin() +
            static_cast<std::size_t>(sparse_calendar::kRows) *
                sparse_calendar::kBitmapWords);
    first_consumer.witness = tape.witness_first_consumer;
    const sparse_calendar::GmpGate gmp = sparse_calendar::verify_gmp(
        first_consumer, offsets, row0, primorial,
        primes[sorted_tape::kProductionPrefixEnd]);
    mpz_clears(row0, primorial, NULL);
    if (gmp.false_negatives != 0u || gmp.invalid_witnesses != 0u)
      throw std::runtime_error("sorted tape GMP gate failed");
    const std::uint64_t rejected_invocations =
        static_cast<std::uint64_t>(records.size()) *
        sorted_tape::kTargetConsumers;
    const std::uint64_t tape_invocations =
        static_cast<std::uint64_t>(records.size()) * 2u;
    const double target_scale =
        static_cast<double>(sorted_tape::kTargetRows) /
        sorted_tape::kOracleRows;
    std::cout << std::fixed << std::setprecision(9)
              << "E03D_PACER_SORTED_TAPE status=EXACT_PASS"
              << " records=" << records.size()
              << " oracle_rows=" << sorted_tape::kOracleRows
              << " consumer_rows=" << sorted_tape::kConsumerRows
              << " consecutive_consumers="
              << sorted_tape::kOracleConsumers
              << " calendar_hits=" << tape.calendar_hits
              << " factor_events=" << tape.factor_events
              << " compatible_events=" << tape.compatible_events
              << " negative_events=" << tape.negative_events
              << " raw_word_events=" << tape.raw_events.size()
              << " reduced_word_events=" << tape.reduced_events.size()
              << " raw_bytes="
              << tape.raw_events.size() * sizeof(sorted_tape::WordEvent)
              << " reduced_bytes="
              << tape.reduced_events.size() * sizeof(sorted_tape::WordEvent)
              << " target_rows=" << sorted_tape::kTargetRows
              << " target_rejected_invocations=" << rejected_invocations
              << " target_two_pass_invocations=" << tape_invocations
              << " target_fanout_reduction="
              << static_cast<double>(rejected_invocations) /
                     tape_invocations
              << " target_raw_bytes_prediction="
              << static_cast<std::uint64_t>(
                     tape.raw_events.size() * sizeof(sorted_tape::WordEvent) *
                     target_scale)
              << " target_reduced_bytes_prediction="
              << static_cast<std::uint64_t>(
                     tape.reduced_events.size() *
                     sizeof(sorted_tape::WordEvent) * target_scale)
              << " false_negatives=" << gmp.false_negatives
              << " invalid_witnesses=" << gmp.invalid_witnesses
              << " host_tape_seconds=" << tape.seconds
              << " cuda_compile_claim=1 cuda_execution_claim=0"
              << " miner_e2e_claim=0\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "E03D_PACER_SORTED_TAPE FAIL "
              << error.what() << '\n';
    return 1;
  }
}
#endif

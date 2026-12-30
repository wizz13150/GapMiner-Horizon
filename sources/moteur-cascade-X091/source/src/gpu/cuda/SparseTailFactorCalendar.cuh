#pragma once

#include <cstddef>
#include <cstdint>

namespace gapminer_cuda_detail {

constexpr uint32_t kSparseTailCalendarMinimumFactor = 1000000u;

/*
 * Immutable residues for one tail factor.  The batch origin is deliberately
 * not baked into this record: one upload therefore serves every PACER batch
 * bound to the same base/step pair.
 */
struct SparseTailCalendarRecord {
  uint32_t prime;
  uint32_t step_mod_prime;
  uint32_t base_plus_limit_mod_prime;
  uint32_t base_mod_period;
  uint32_t step_mod_period;
};

static_assert(sizeof(SparseTailCalendarRecord) == 20u,
              "sparse tail calendar record ABI drift");

__device__ __forceinline__ uint32_t sparse_tail_reduce_words(
    const uint32_t *words_le, uint32_t word_count, uint32_t modulus) {
  uint64_t remainder = 0u;
  for (uint32_t index = word_count; index != 0u; --index) {
    remainder = ((remainder << 32u) | words_le[index - 1u]) % modulus;
  }
  return static_cast<uint32_t>(remainder);
}

/* One-time exact materialization from the production 768-bit base and step. */
__global__ void prepare_sparse_tail_calendar_records(
    const uint32_t *primes,
    uint32_t first_prime_index,
    uint32_t record_count,
    const uint32_t *base_words_le,
    const uint32_t *step_words_le,
    uint32_t word_count,
    uint32_t scan_limit,
    SparseTailCalendarRecord *records,
    uint32_t *integrity_error_count) {
  const uint32_t local = blockIdx.x * blockDim.x + threadIdx.x;
  if (local >= record_count)
    return;
  const uint32_t prime = primes[first_prime_index + local];
  if (prime <= scan_limit || prime < kSparseTailCalendarMinimumFactor ||
      (prime & 1u) == 0u || word_count == 0u) {
    atomicAdd(integrity_error_count, 1u);
    return;
  }
  const uint32_t period = 2u * (prime - 1u);
  const uint32_t base_mod_prime =
      sparse_tail_reduce_words(base_words_le, word_count, prime);
  SparseTailCalendarRecord record{};
  record.prime = prime;
  record.step_mod_prime =
      sparse_tail_reduce_words(step_words_le, word_count, prime);
  record.base_plus_limit_mod_prime = static_cast<uint32_t>(
      (static_cast<uint64_t>(base_mod_prime) + scan_limit) % prime);
  record.base_mod_period =
      sparse_tail_reduce_words(base_words_le, word_count, period);
  record.step_mod_period =
      sparse_tail_reduce_words(step_words_le, word_count, period);
  if (record.step_mod_prime == 0u) {
    atomicAdd(integrity_error_count, 1u);
    return;
  }
  records[local] = record;
}

__device__ __forceinline__ uint32_t sparse_tail_pow2_mod(
    uint32_t exponent, uint32_t modulus) {
  uint64_t result = 1u;
  uint64_t value = 2u;
  while (exponent != 0u) {
    if ((exponent & 1u) != 0u)
      result = result * value % modulus;
    value = value * value % modulus;
    exponent >>= 1u;
  }
  return static_cast<uint32_t>(result);
}

/*
 * Smallest positive row delta whose modular orbit enters [left,right].
 * For the frozen first-million-prime tail, 40 Euclidean frames are a strict
 * Fibonacci bound.  Any violated precondition returns zero and the caller
 * fails closed through the PACER integrity counter.
 */
__device__ __forceinline__ uint32_t sparse_tail_euclid_jump(
    uint32_t prime,
    uint32_t step,
    uint32_t left,
    uint32_t right) {
  uint32_t stack_prime[40];
  uint32_t stack_step[40];
  uint32_t stack_left[40];
  uint32_t depth = 0u;
  uint64_t result = 0u;
  if (step == 0u || left == 0u || left > right || right >= prime)
    return 0u;
  for (;;) {
    const uint32_t delta = right - left;
    if (step > (prime >> 1u)) {
      left += delta;
      step = prime - step;
      left = prime - left;
    }
    const uint32_t left_div = (left - 1u) / step;
    const uint32_t left_mod = left - left_div * step;
    const uint32_t right_mod = left_mod + delta;
    if (right_mod >= step) {
      result = static_cast<uint64_t>(left_div) + 1u;
      break;
    }
    if (depth >= 40u)
      return 0u;
    stack_prime[depth] = prime;
    stack_step[depth] = step;
    stack_left[depth] = left;
    ++depth;
    const uint32_t new_step = step - (prime % step);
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
  return result > UINT32_MAX ? 0u : static_cast<uint32_t>(result);
}

__device__ __forceinline__ bool sparse_tail_event_is_euler_compatible(
    const SparseTailCalendarRecord &record,
    uint32_t row,
    uint32_t offset,
    uint32_t batch_period_base,
    uint32_t base_mod8,
    uint32_t step_mod8,
    uint64_t origin,
    uint32_t *integrity_error_count) {
  const uint32_t period = 2u * (record.prime - 1u);
  const uint32_t row_period = static_cast<uint32_t>(
      (static_cast<uint64_t>(batch_period_base) +
       static_cast<uint64_t>(row) * record.step_mod_period) % period);
  const uint32_t n_mod_period = static_cast<uint32_t>(
      (static_cast<uint64_t>(row_period) + offset) % period);
  if ((n_mod_period & 1u) == 0u) {
    atomicAdd(integrity_error_count, 1u);
    return true;
  }
  const uint32_t residue = sparse_tail_pow2_mod(
      (n_mod_period - 1u) / 2u, record.prime);
  const uint32_t batch_row_mod8 = static_cast<uint32_t>(
      ((origin & 7u) + static_cast<uint64_t>(row)) & 7u);
  const uint32_t n_mod8 = static_cast<uint32_t>(
      (base_mod8 + static_cast<uint64_t>(batch_row_mod8) * step_mod8 +
       offset) & 7u);
  const bool positive_sign = n_mod8 == 1u || n_mod8 == 7u;
  return positive_sign ? residue == 1u : residue == record.prime - 1u;
}

/*
 * Direct sparse projection into the existing row/PACER-rank bitmap.  Only an
 * exact Euler-incompatible proper-factor event is marked.  The bitmap OR is
 * monotone with the ordinary prefix sieve.  A nonzero integrity counter makes
 * the caller discard the complete PACER result and use its untouched fallback.
 */
__global__ void mark_sparse_tail_euler_negatives(
    const SparseTailCalendarRecord *records,
    uint32_t record_count,
    const uint32_t *rank_by_offset,
    uint32_t window_size,
    uint32_t pacer_rank_count,
    uint32_t bitmap_words,
    uint64_t origin,
    uint32_t row_count,
    uint32_t base_mod8,
    uint32_t step_mod8,
    uint32_t *composite_bitmaps,
    uint32_t *integrity_error_count) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= record_count)
    return;
  const SparseTailCalendarRecord record = records[index];
  if (record.prime <= window_size || record.step_mod_prime == 0u ||
      window_size == 0u || bitmap_words == 0u) {
    atomicAdd(integrity_error_count, 1u);
    return;
  }
  const uint32_t scan_limit = window_size - 1u;
  const uint32_t period = 2u * (record.prime - 1u);
  uint32_t modulo = static_cast<uint32_t>(
      (static_cast<uint64_t>(record.base_plus_limit_mod_prime) +
       (origin % record.prime) * record.step_mod_prime) % record.prime);
  const uint32_t batch_period_base = static_cast<uint32_t>(
      (static_cast<uint64_t>(record.base_mod_period) +
       (origin % period) * record.step_mod_period) % period);
  uint32_t row = 0u;
  while (row < row_count) {
    if (modulo <= scan_limit) {
      const uint32_t offset = scan_limit - modulo;
      const uint32_t rank = rank_by_offset[offset];
      if (rank != UINT32_MAX && rank < pacer_rank_count) {
        if (!sparse_tail_event_is_euler_compatible(
                record, row, offset, batch_period_base, base_mod8, step_mod8,
                origin, integrity_error_count)) {
          const size_t word =
              static_cast<size_t>(row) * bitmap_words + (rank >> 5u);
          atomicOr(composite_bitmaps + word, 1u << (rank & 31u));
        }
      }
      ++row;
      if (row >= row_count)
        break;
      modulo += record.step_mod_prime;
      if (modulo >= record.prime)
        modulo -= record.prime;
      continue;
    }
    const uint32_t jump = sparse_tail_euclid_jump(
        record.prime, record.step_mod_prime, record.prime - modulo,
        record.prime - modulo + scan_limit);
    if (jump == 0u) {
      atomicAdd(integrity_error_count, 1u);
      return;
    }
    if (jump >= row_count - row)
      break;
    row += jump;
    modulo = static_cast<uint32_t>(
        (static_cast<uint64_t>(record.step_mod_prime) * row +
         record.base_plus_limit_mod_prime +
         (origin % record.prime) * record.step_mod_prime) % record.prime);
  }
}

constexpr uint32_t kPacerTailTapeConsumerRows = 512u;
constexpr uint32_t kPacerTailTapeRows = 8192u;
constexpr uint32_t kPacerTailTapePrefixPrimeCount = 262144u;
constexpr uint32_t kPacerTailTapeConsumers =
    kPacerTailTapeRows / kPacerTailTapeConsumerRows;
constexpr uint32_t kPacerTailTapeInvalidKey = UINT32_MAX;

struct SparseTailBitwiseOr {
  __host__ __device__ uint32_t operator()(uint32_t left,
                                          uint32_t right) const {
    return left | right;
  }
};

/*
 * Two deterministic producer passes replace sixteen independent tail walks.
 * Pass one only counts PACER-rank events.  Pass two emits a contiguous
 * (word-key, bit) stream; compatible events use one harmless sentinel key.
 */
__global__ void count_sparse_tail_word_events(
    const SparseTailCalendarRecord *records,
    uint32_t record_count,
    const uint32_t *rank_by_offset,
    uint32_t window_size,
    uint32_t pacer_rank_count,
    uint64_t origin,
    uint32_t row_count,
    uint32_t *event_counts,
    uint32_t *integrity_error_count) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= record_count)
    return;
  const SparseTailCalendarRecord record = records[index];
  if (record.prime <= window_size || record.step_mod_prime == 0u ||
      window_size == 0u) {
    atomicAdd(integrity_error_count, 1u);
    return;
  }
  const uint32_t scan_limit = window_size - 1u;
  uint32_t modulo = static_cast<uint32_t>(
      (static_cast<uint64_t>(record.base_plus_limit_mod_prime) +
       (origin % record.prime) * record.step_mod_prime) % record.prime);
  uint32_t row = 0u;
  uint32_t count = 0u;
  while (row < row_count) {
    if (modulo <= scan_limit) {
      const uint32_t offset = scan_limit - modulo;
      const uint32_t rank = rank_by_offset[offset];
      if (rank != UINT32_MAX && rank < pacer_rank_count)
        ++count;
      ++row;
      if (row >= row_count)
        break;
      modulo += record.step_mod_prime;
      if (modulo >= record.prime)
        modulo -= record.prime;
      continue;
    }
    const uint32_t jump = sparse_tail_euclid_jump(
        record.prime, record.step_mod_prime, record.prime - modulo,
        record.prime - modulo + scan_limit);
    if (jump == 0u) {
      atomicAdd(integrity_error_count, 1u);
      return;
    }
    if (jump >= row_count - row)
      break;
    row += jump;
    modulo = static_cast<uint32_t>(
        (static_cast<uint64_t>(record.step_mod_prime) * row +
         record.base_plus_limit_mod_prime +
         (origin % record.prime) * record.step_mod_prime) % record.prime);
  }
  event_counts[index] = count;
}

__global__ void emit_sparse_tail_word_events(
    const SparseTailCalendarRecord *records,
    uint32_t record_count,
    const uint32_t *rank_by_offset,
    uint32_t window_size,
    uint32_t pacer_rank_count,
    uint32_t bitmap_words,
    uint64_t origin,
    uint32_t row_count,
    uint32_t base_mod8,
    uint32_t step_mod8,
    const uint32_t *event_offsets,
    uint32_t event_capacity,
    uint32_t *event_keys,
    uint32_t *event_bits,
    uint32_t *integrity_error_count) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= record_count)
    return;
  const uint32_t begin = event_offsets[index];
  const uint32_t end = event_offsets[index + 1u];
  if (begin > end || end > event_capacity) {
    atomicAdd(integrity_error_count, 1u);
    return;
  }
  const SparseTailCalendarRecord record = records[index];
  const uint32_t scan_limit = window_size - 1u;
  const uint32_t period = 2u * (record.prime - 1u);
  const uint32_t batch_period_base = static_cast<uint32_t>(
      (static_cast<uint64_t>(record.base_mod_period) +
       (origin % period) * record.step_mod_period) % period);
  uint32_t modulo = static_cast<uint32_t>(
      (static_cast<uint64_t>(record.base_plus_limit_mod_prime) +
       (origin % record.prime) * record.step_mod_prime) % record.prime);
  uint32_t row = 0u;
  uint32_t cursor = begin;
  while (row < row_count) {
    if (modulo <= scan_limit) {
      const uint32_t offset = scan_limit - modulo;
      const uint32_t rank = rank_by_offset[offset];
      if (rank != UINT32_MAX && rank < pacer_rank_count) {
        if (cursor >= end) {
          atomicAdd(integrity_error_count, 1u);
          return;
        }
        uint32_t key = kPacerTailTapeInvalidKey;
        uint32_t bits = 0u;
        if (!sparse_tail_event_is_euler_compatible(
                record, row, offset, batch_period_base, base_mod8, step_mod8,
                origin, integrity_error_count)) {
          key = row * bitmap_words + (rank >> 5u);
          bits = 1u << (rank & 31u);
        }
        event_keys[cursor] = key;
        event_bits[cursor] = bits;
        ++cursor;
      }
      ++row;
      if (row >= row_count)
        break;
      modulo += record.step_mod_prime;
      if (modulo >= record.prime)
        modulo -= record.prime;
      continue;
    }
    const uint32_t jump = sparse_tail_euclid_jump(
        record.prime, record.step_mod_prime, record.prime - modulo,
        record.prime - modulo + scan_limit);
    if (jump == 0u) {
      atomicAdd(integrity_error_count, 1u);
      return;
    }
    if (jump >= row_count - row)
      break;
    row += jump;
    modulo = static_cast<uint32_t>(
        (static_cast<uint64_t>(record.step_mod_prime) * row +
         record.base_plus_limit_mod_prime +
         (origin % record.prime) * record.step_mod_prime) % record.prime);
  }
  if (cursor != end)
    atomicAdd(integrity_error_count, 1u);
}

/* Radix/reduce guarantees one writer per word; no hot-path atomic is needed. */
__global__ void serve_sparse_tail_word_slice(
    const uint32_t *reduced_keys,
    const uint32_t *reduced_bits,
    const uint32_t *reduced_count,
    uint32_t maximum_items,
    uint32_t slice,
    uint32_t bitmap_words,
    uint32_t *composite_bitmaps,
    uint32_t *integrity_error_count) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t count = *reduced_count;
  if (count > maximum_items) {
    if (index == 0u)
      atomicAdd(integrity_error_count, 1u);
    return;
  }
  if (index >= count)
    return;
  const uint32_t key = reduced_keys[index];
  const uint32_t bits = reduced_bits[index];
  if (key == kPacerTailTapeInvalidKey && bits == 0u)
    return;
  if (bits == 0u) {
    atomicAdd(integrity_error_count, 1u);
    return;
  }
  const uint32_t slice_words = kPacerTailTapeConsumerRows * bitmap_words;
  const uint32_t slice_begin = slice * slice_words;
  if (key < slice_begin || key - slice_begin >= slice_words)
    return;
  composite_bitmaps[key - slice_begin] |= bits;
}

}  // namespace gapminer_cuda_detail

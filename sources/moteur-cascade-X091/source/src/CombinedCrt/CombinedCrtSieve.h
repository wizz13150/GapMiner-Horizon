// SPDX-License-Identifier: GPL-3.0-or-later
//
// Batched CRT sieve kernel.  It is deliberately independent from ChineseSieve
// so it can be validated before being wired into the miner.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace gapcoin {
namespace combined_crt {

// For interval m and offset x the tested integer is
//     N(m, x) = base + m * K + x.
// These two residues are base % prime and K % prime respectively.
struct PrimeResidue {
  std::uint32_t prime;
  std::uint32_t base_mod;
  std::uint32_t step_mod;
};

/*
 * Stateful live kernel. Large-prime modulo searches are performed only when
 * that prime's remembered next strike is consumed, rather than once per
 * prime per 64-row batch. Dense primes retain the cache-friendly
 * prime-major traversal. Calls consume consecutive rows.
 */
class StatefulOddPackedSieve {
 public:
  StatefulOddPackedSieve(
      std::uint32_t sieve_size,
      const std::vector<PrimeResidue>& primes,
      std::uint32_t event_prime_threshold);

  void mark_next(std::uint32_t interval_count,
                 const std::uint64_t* presieve,
                 std::size_t presieve_words,
                 std::vector<std::uint64_t>* composite);

  std::uint64_t current_row() const { return current_row_; }
  std::size_t dense_prime_count() const { return dense_.size(); }
  std::size_t event_prime_count() const { return events_.size(); }

 private:
  struct EventPrime {
    std::uint32_t prime;
    std::uint32_t step_mod;
    std::uint64_t next_row;
    std::uint32_t rotated_at_event;
  };

  std::uint32_t sieve_size_;
  std::uint64_t current_row_;
  std::vector<PrimeResidue> dense_;
  std::vector<EventPrime> events_;

  void seek_next(EventPrime* event,
                 std::uint64_t row,
                 std::uint32_t rotated);
};

/*
 * Stateful second-stage kernel. It advances every deep prime across the full
 * batch, but computes and writes composite offsets only for selected rows.
 * Dense primes use addition-only residue progression; sparse primes keep a
 * next-strike event and never scan the rejected rows.
 */
class StatefulSelectedOddPackedSieve {
 public:
  StatefulSelectedOddPackedSieve(
      std::uint32_t sieve_size,
      const std::vector<PrimeResidue>& primes,
      std::uint32_t event_prime_threshold);

  void mark_next(
      std::uint32_t interval_count,
      const std::vector<std::uint32_t>& selected_rows,
      std::vector<std::uint64_t>* composite);

  std::uint64_t current_row() const { return current_row_; }

 private:
  struct EventPrime {
    std::uint32_t prime;
    std::uint32_t step_mod;
    std::uint64_t next_row;
    std::uint32_t rotated_at_event;
  };

  std::uint32_t sieve_size_;
  std::uint64_t current_row_;
  std::vector<PrimeResidue> dense_;
  std::vector<EventPrime> events_;
  std::vector<std::int32_t> selected_slot_;

  void seek_next(EventPrime* event,
                 std::uint64_t row,
                 std::uint32_t rotated);
};

/*
 * Same exact sieve expressed only over offsets that survived the CRT
 * presieve. This is a wheel-compressed domain: one output bit per candidate
 * offset instead of one bit per integer position in the whole interval.
 */
class StatefulCsetCompressedSieve {
 public:
  StatefulCsetCompressedSieve(
      std::uint32_t sieve_size,
      const std::vector<std::uint32_t>& candidate_offsets,
      const std::vector<PrimeResidue>& primes,
      std::uint32_t event_prime_threshold);

  void mark_next(std::uint32_t interval_count,
                 std::vector<std::uint64_t>* composite);

  std::uint64_t current_row() const { return current_row_; }
  std::size_t candidate_count() const {
    return candidate_offsets_.size();
  }

 private:
  struct EventPrime {
    std::uint32_t prime;
    std::uint32_t step_mod;
    std::uint64_t next_row;
    std::uint32_t rotated_at_event;
  };

  std::uint32_t sieve_size_;
  std::uint64_t current_row_;
  std::vector<std::uint32_t> candidate_offsets_;
  std::vector<std::int32_t> offset_to_index_;
  std::vector<PrimeResidue> dense_;
  std::vector<EventPrime> events_;

  void seek_next(EventPrime* event,
                 std::uint64_t row,
                 std::uint32_t rotated);
  void mark_offset(std::uint64_t* packed,
                   std::uint32_t offset) const;
};

// A row-major [interval][offset] composite map.  A zero byte is a survivor.
// `primes` must contain only primes not dividing K (step_mod != 0).
// This is the combined (prime-major) form: one prime updates a batch of CRT
// intervals before the next prime is loaded.  It has no false negatives or
// positives relative to scalar_mark(), including offset zero.
void combined_mark(std::uint32_t interval_count, std::uint32_t sieve_size,
                   const std::vector<PrimeResidue>& primes,
                   std::vector<std::uint8_t>* composite);

// Equivalent output using event skipping for primes larger than the interval.
// Such a prime can strike at most one offset in a row, so rows with no strike
// are skipped with an Euclidean modulo search instead of being visited.
void sparse_combined_mark(
    std::uint32_t interval_count, std::uint32_t sieve_size,
    const std::vector<PrimeResidue>& primes,
    std::vector<std::uint8_t>* composite);

// Same exact output, with an explicit crossover. Primes below
// `event_prime_threshold` use dense prime-major traversal; larger primes use
// modulo-event skipping. This is exposed so the crossover can be benchmarked
// on the host CPU instead of assumed.
void hybrid_combined_mark(
    std::uint32_t interval_count, std::uint32_t sieve_size,
    const std::vector<PrimeResidue>& primes,
    std::uint32_t event_prime_threshold,
    std::vector<std::uint8_t>* composite);

// Live-miner representation: copy one packed presieve into every row and
// mark only odd offsets. The output has
// `interval_count * ceil(sieve_size/64)` uint64 words.
void hybrid_mark_odd_packed(
    std::uint32_t interval_count, std::uint32_t sieve_size,
    const std::vector<PrimeResidue>& primes,
    std::uint32_t event_prime_threshold,
    const std::uint64_t* presieve, std::size_t presieve_words,
    std::vector<std::uint64_t>* composite);

// Complete only the selected rows of a shallow packed sieve with a second
// prime set. `row_indices` are sorted batch-local row numbers and
// `batch_start_row` is the global CRT row represented by local row zero.
// `composite` contains one packed row per selected index, in the same order.
void mark_selected_rows_odd_packed(
    std::uint32_t sieve_size,
    const std::vector<PrimeResidue>& primes,
    std::uint64_t batch_start_row,
    const std::vector<std::uint32_t>& row_indices,
    std::vector<std::uint64_t>* composite);

// Independent interval-major oracle used only by the differential test.
void scalar_mark(std::uint32_t interval_count, std::uint32_t sieve_size,
                 const std::vector<PrimeResidue>& primes,
                 std::vector<std::uint8_t>* composite);

}  // namespace combined_crt
}  // namespace gapcoin

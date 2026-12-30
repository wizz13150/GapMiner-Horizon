// SPDX-License-Identifier: GPL-3.0-or-later
#include "CombinedCrtSieve.h"
#include "ModuloEventSearch.h"

#include <cassert>
#include <cstring>
#include <limits>

namespace gapcoin {
namespace combined_crt {
namespace {
inline std::uint32_t advance(std::uint32_t r, std::uint32_t step,
                             std::uint32_t p) {
  // step < p and r < p; the addition cannot overflow uint32_t here.
  r += step;
  return r >= p ? r - p : r;
}

inline void mark_row(std::uint8_t* row, std::uint32_t sieve_size,
                     std::uint32_t p, std::uint32_t base_mod) {
  // x == -base_mod (mod p) iff p divides base + x.
  std::uint32_t first = base_mod == 0 ? 0 : p - base_mod;
  for (std::uint32_t x = first; x < sieve_size; x += p)
    row[x] = 1;
}

void validate(std::uint32_t interval_count, std::uint32_t sieve_size,
              const std::vector<PrimeResidue>& primes,
              const void* composite) {
  assert(composite != nullptr);
  assert(static_cast<std::uint64_t>(interval_count) * sieve_size <=
         std::numeric_limits<std::size_t>::max());
  for (const auto& item : primes) {
    assert(item.prime > 1);
    assert(item.base_mod < item.prime);
    assert(item.step_mod > 0 && item.step_mod < item.prime);
  }
}
}  // namespace

StatefulOddPackedSieve::StatefulOddPackedSieve(
    std::uint32_t sieve_size,
    const std::vector<PrimeResidue>& primes,
    std::uint32_t event_prime_threshold)
    : sieve_size_(sieve_size), current_row_(0) {
  assert(sieve_size_ > 0);
  dense_.reserve(primes.size());
  events_.reserve(primes.size());
  const std::uint32_t rotation = sieve_size_ - 1;
  for (std::vector<PrimeResidue>::const_iterator it = primes.begin();
       it != primes.end(); ++it) {
    assert(it->prime > 1);
    assert(it->base_mod < it->prime);
    assert(it->step_mod > 0 && it->step_mod < it->prime);
    if (it->prime <= sieve_size_ ||
        it->prime <= event_prime_threshold) {
      dense_.push_back(*it);
      continue;
    }

    EventPrime event;
    event.prime = it->prime;
    event.step_mod = it->step_mod;
    const std::uint32_t rotated =
        it->base_mod + rotation >= it->prime
            ? it->base_mod + rotation - it->prime
            : it->base_mod + rotation;
    seek_next(&event, 0, rotated);
    events_.push_back(event);
  }
}

void StatefulOddPackedSieve::seek_next(
    EventPrime* event, std::uint64_t row,
    std::uint32_t rotated) {
  assert(event != nullptr);
  assert(rotated < event->prime);
  if (rotated < sieve_size_) {
    event->next_row = row;
    event->rotated_at_event = rotated;
    return;
  }

  const std::uint32_t low = event->prime - rotated;
  const std::uint32_t high = low + sieve_size_ - 1;
  assert(low > 0 && high < event->prime);
  const std::uint32_t delta =
      first_multiplier_in_modulo_interval(
          event->prime, event->step_mod, low, high);
  if (row > std::numeric_limits<std::uint64_t>::max() - delta) {
    event->next_row = std::numeric_limits<std::uint64_t>::max();
    event->rotated_at_event = 0;
    return;
  }
  event->next_row = row + delta;
  event->rotated_at_event = static_cast<std::uint32_t>(
      (static_cast<std::uint64_t>(rotated) +
       static_cast<std::uint64_t>(delta) * event->step_mod) %
      event->prime);
  assert(event->rotated_at_event < sieve_size_);
}

void StatefulOddPackedSieve::mark_next(
    std::uint32_t interval_count,
    const std::uint64_t* presieve,
    std::size_t presieve_words,
    std::vector<std::uint64_t>* composite) {
  assert(interval_count > 0);
  assert(presieve != nullptr);
  assert(composite != nullptr);
  assert(current_row_ <=
         std::numeric_limits<std::uint64_t>::max() - interval_count);
  const std::size_t words =
      (static_cast<std::size_t>(sieve_size_) + 63u) / 64u;
  assert(presieve_words >= words);
  composite->resize(
      static_cast<std::size_t>(interval_count) * words);
  for (std::uint32_t row = 0; row < interval_count; ++row) {
    std::memcpy(
        composite->data() + static_cast<std::size_t>(row) * words,
        presieve, words * sizeof(std::uint64_t));
  }

  for (std::vector<PrimeResidue>::iterator it = dense_.begin();
       it != dense_.end(); ++it) {
    std::uint32_t residue = it->base_mod;
    for (std::uint32_t row = 0; row < interval_count; ++row) {
      std::uint32_t first =
          residue == 0 ? 0 : it->prime - residue;
      if ((first & 1u) == 0)
        first += it->prime;
      std::uint64_t* packed =
          composite->data() + static_cast<std::size_t>(row) * words;
      for (std::uint64_t x = first; x < sieve_size_;
           x += 2ull * it->prime)
        packed[x >> 6] |= UINT64_C(1) << (x & 63u);
      residue = advance(residue, it->step_mod, it->prime);
    }
    it->base_mod = residue;
  }

  const std::uint64_t batch_end = current_row_ + interval_count;
  const std::uint32_t rotation = sieve_size_ - 1;
  for (std::vector<EventPrime>::iterator it = events_.begin();
       it != events_.end(); ++it) {
    while (it->next_row < batch_end) {
      assert(it->next_row >= current_row_);
      const std::uint64_t local_row =
          it->next_row - current_row_;
      const std::uint32_t x =
          rotation - it->rotated_at_event;
      if ((x & 1u) != 0) {
        std::uint64_t* packed =
            composite->data() +
            static_cast<std::size_t>(local_row) * words;
        packed[x >> 6] |= UINT64_C(1) << (x & 63u);
      }

      if (it->next_row ==
          std::numeric_limits<std::uint64_t>::max())
        break;
      const std::uint64_t following_row = it->next_row + 1;
      const std::uint32_t following_rotated =
          advance(it->rotated_at_event, it->step_mod, it->prime);
      seek_next(&*it, following_row, following_rotated);
    }
  }
  current_row_ = batch_end;
}

StatefulSelectedOddPackedSieve::StatefulSelectedOddPackedSieve(
    std::uint32_t sieve_size,
    const std::vector<PrimeResidue>& primes,
    std::uint32_t event_prime_threshold)
    : sieve_size_(sieve_size), current_row_(0) {
  assert(sieve_size_ > 0);
  dense_.reserve(primes.size());
  events_.reserve(primes.size());
  const std::uint32_t rotation = sieve_size_ - 1u;
  for (std::vector<PrimeResidue>::const_iterator it = primes.begin();
       it != primes.end(); ++it) {
    assert(it->prime > 1);
    assert(it->base_mod < it->prime);
    assert(it->step_mod > 0 && it->step_mod < it->prime);
    if (it->prime <= sieve_size_ ||
        it->prime <= event_prime_threshold) {
      dense_.push_back(*it);
      continue;
    }
    EventPrime event;
    event.prime = it->prime;
    event.step_mod = it->step_mod;
    const std::uint32_t rotated =
        it->base_mod + rotation >= it->prime
            ? it->base_mod + rotation - it->prime
            : it->base_mod + rotation;
    seek_next(&event, 0u, rotated);
    events_.push_back(event);
  }
}

void StatefulSelectedOddPackedSieve::seek_next(
    EventPrime* event, std::uint64_t row,
    std::uint32_t rotated) {
  assert(event != nullptr);
  assert(rotated < event->prime);
  if (rotated < sieve_size_) {
    event->next_row = row;
    event->rotated_at_event = rotated;
    return;
  }
  const std::uint32_t low = event->prime - rotated;
  const std::uint32_t high = low + sieve_size_ - 1u;
  const std::uint32_t delta =
      first_multiplier_in_modulo_interval(
          event->prime, event->step_mod, low, high);
  if (row > std::numeric_limits<std::uint64_t>::max() - delta) {
    event->next_row = std::numeric_limits<std::uint64_t>::max();
    event->rotated_at_event = 0u;
    return;
  }
  event->next_row = row + delta;
  event->rotated_at_event = static_cast<std::uint32_t>(
      (static_cast<std::uint64_t>(rotated) +
       static_cast<std::uint64_t>(delta) * event->step_mod) %
      event->prime);
  assert(event->rotated_at_event < sieve_size_);
}

void StatefulSelectedOddPackedSieve::mark_next(
    std::uint32_t interval_count,
    const std::vector<std::uint32_t>& selected_rows,
    std::vector<std::uint64_t>* composite) {
  assert(interval_count > 0);
  assert(composite != nullptr);
  const std::size_t words =
      (static_cast<std::size_t>(sieve_size_) + 63u) / 64u;
  assert(composite->size() == selected_rows.size() * words);
  selected_slot_.assign(interval_count, -1);
  for (std::size_t i = 0; i < selected_rows.size(); ++i) {
    assert(selected_rows[i] < interval_count);
    if (i != 0u)
      assert(selected_rows[i - 1u] < selected_rows[i]);
    selected_slot_[selected_rows[i]] =
        static_cast<std::int32_t>(i);
  }

  for (std::vector<PrimeResidue>::iterator it = dense_.begin();
       it != dense_.end(); ++it) {
    std::uint32_t residue = it->base_mod;
    std::uint32_t cursor = 0u;
    for (std::size_t selected = 0;
         selected < selected_rows.size(); ++selected) {
      while (cursor < selected_rows[selected]) {
        residue = advance(residue, it->step_mod, it->prime);
        ++cursor;
      }
      std::uint32_t first =
          residue == 0u ? 0u : it->prime - residue;
      if ((first & 1u) == 0u)
        first += it->prime;
      std::uint64_t* packed =
          composite->data() + selected * words;
      for (std::uint64_t x = first; x < sieve_size_;
           x += 2ull * it->prime)
        packed[x >> 6] |= UINT64_C(1) << (x & 63u);
      residue = advance(residue, it->step_mod, it->prime);
      ++cursor;
    }
    while (cursor < interval_count) {
      residue = advance(residue, it->step_mod, it->prime);
      ++cursor;
    }
    it->base_mod = residue;
  }

  const std::uint64_t batch_end = current_row_ + interval_count;
  const std::uint32_t rotation = sieve_size_ - 1u;
  for (std::vector<EventPrime>::iterator it = events_.begin();
       it != events_.end(); ++it) {
    while (it->next_row < batch_end) {
      assert(it->next_row >= current_row_);
      const std::uint32_t local_row =
          static_cast<std::uint32_t>(
              it->next_row - current_row_);
      const std::int32_t slot = selected_slot_[local_row];
      if (slot >= 0) {
        const std::uint32_t x =
            rotation - it->rotated_at_event;
        if ((x & 1u) != 0u) {
          std::uint64_t* packed =
              composite->data() +
              static_cast<std::size_t>(slot) * words;
          packed[x >> 6] |= UINT64_C(1) << (x & 63u);
        }
      }
      if (it->next_row ==
          std::numeric_limits<std::uint64_t>::max())
        break;
      const std::uint64_t following_row = it->next_row + 1u;
      const std::uint32_t following_rotated =
          advance(it->rotated_at_event, it->step_mod, it->prime);
      seek_next(&*it, following_row, following_rotated);
    }
  }
  current_row_ = batch_end;
}

StatefulCsetCompressedSieve::StatefulCsetCompressedSieve(
    std::uint32_t sieve_size,
    const std::vector<std::uint32_t>& candidate_offsets,
    const std::vector<PrimeResidue>& primes,
    std::uint32_t event_prime_threshold)
    : sieve_size_(sieve_size),
      current_row_(0),
      candidate_offsets_(candidate_offsets),
      offset_to_index_(sieve_size, -1) {
  assert(sieve_size_ > 0);
  for (std::size_t i = 0; i < candidate_offsets_.size(); ++i) {
    assert(candidate_offsets_[i] < sieve_size_);
    if (i != 0u)
      assert(candidate_offsets_[i - 1u] < candidate_offsets_[i]);
    offset_to_index_[candidate_offsets_[i]] =
        static_cast<std::int32_t>(i);
  }
  dense_.reserve(primes.size());
  events_.reserve(primes.size());
  const std::uint32_t rotation = sieve_size_ - 1u;
  for (std::vector<PrimeResidue>::const_iterator it = primes.begin();
       it != primes.end(); ++it) {
    if (it->prime <= sieve_size_ ||
        it->prime <= event_prime_threshold) {
      dense_.push_back(*it);
      continue;
    }
    EventPrime event;
    event.prime = it->prime;
    event.step_mod = it->step_mod;
    const std::uint32_t rotated =
        it->base_mod + rotation >= it->prime
            ? it->base_mod + rotation - it->prime
            : it->base_mod + rotation;
    seek_next(&event, 0u, rotated);
    events_.push_back(event);
  }
}

void StatefulCsetCompressedSieve::seek_next(
    EventPrime* event, std::uint64_t row,
    std::uint32_t rotated) {
  assert(event != nullptr);
  if (rotated < sieve_size_) {
    event->next_row = row;
    event->rotated_at_event = rotated;
    return;
  }
  const std::uint32_t low = event->prime - rotated;
  const std::uint32_t high = low + sieve_size_ - 1u;
  const std::uint32_t delta =
      first_multiplier_in_modulo_interval(
          event->prime, event->step_mod, low, high);
  if (row > std::numeric_limits<std::uint64_t>::max() - delta) {
    event->next_row = std::numeric_limits<std::uint64_t>::max();
    event->rotated_at_event = 0u;
    return;
  }
  event->next_row = row + delta;
  event->rotated_at_event = static_cast<std::uint32_t>(
      (static_cast<std::uint64_t>(rotated) +
       static_cast<std::uint64_t>(delta) * event->step_mod) %
      event->prime);
  assert(event->rotated_at_event < sieve_size_);
}

inline void StatefulCsetCompressedSieve::mark_offset(
    std::uint64_t* packed, std::uint32_t offset) const {
  const std::int32_t index = offset_to_index_[offset];
  if (index >= 0) {
    const std::uint32_t bit = static_cast<std::uint32_t>(index);
    packed[bit >> 6] |= UINT64_C(1) << (bit & 63u);
  }
}

void StatefulCsetCompressedSieve::mark_next(
    std::uint32_t interval_count,
    std::vector<std::uint64_t>* composite) {
  assert(interval_count > 0);
  assert(composite != nullptr);
  const std::size_t words =
      (candidate_offsets_.size() + 63u) / 64u;
  composite->assign(
      static_cast<std::size_t>(interval_count) * words, 0u);

  for (std::vector<PrimeResidue>::iterator it = dense_.begin();
       it != dense_.end(); ++it) {
    std::uint32_t residue = it->base_mod;
    for (std::uint32_t row = 0; row < interval_count; ++row) {
      std::uint32_t first =
          residue == 0u ? 0u : it->prime - residue;
      if ((first & 1u) == 0u)
        first += it->prime;
      std::uint64_t* packed =
          composite->data() + static_cast<std::size_t>(row) * words;
      for (std::uint64_t x = first; x < sieve_size_;
           x += 2ull * it->prime)
        mark_offset(packed, static_cast<std::uint32_t>(x));
      residue = advance(residue, it->step_mod, it->prime);
    }
    it->base_mod = residue;
  }

  const std::uint64_t batch_end = current_row_ + interval_count;
  const std::uint32_t rotation = sieve_size_ - 1u;
  for (std::vector<EventPrime>::iterator it = events_.begin();
       it != events_.end(); ++it) {
    while (it->next_row < batch_end) {
      const std::uint64_t local_row =
          it->next_row - current_row_;
      const std::uint32_t x =
          rotation - it->rotated_at_event;
      if ((x & 1u) != 0u) {
        std::uint64_t* packed =
            composite->data() +
            static_cast<std::size_t>(local_row) * words;
        mark_offset(packed, x);
      }
      if (it->next_row ==
          std::numeric_limits<std::uint64_t>::max())
        break;
      const std::uint64_t following_row = it->next_row + 1u;
      const std::uint32_t following_rotated =
          advance(it->rotated_at_event, it->step_mod, it->prime);
      seek_next(&*it, following_row, following_rotated);
    }
  }
  current_row_ = batch_end;
}

void combined_mark(std::uint32_t interval_count, std::uint32_t sieve_size,
                   const std::vector<PrimeResidue>& primes,
                   std::vector<std::uint8_t>* composite) {
  validate(interval_count, sieve_size, primes, composite);
  composite->assign(static_cast<std::size_t>(interval_count) * sieve_size, 0);

  // Prime-major traversal is the adaptation point: one q's K%m progression
  // is carried through the whole batch, avoiding a GMP modulo per interval.
  for (const auto& item : primes) {
    std::uint32_t r = item.base_mod;
    for (std::uint32_t m = 0; m < interval_count; ++m) {
      mark_row(composite->data() + static_cast<std::size_t>(m) * sieve_size,
               sieve_size, item.prime, r);
      r = advance(r, item.step_mod, item.prime);
    }
  }
}

void hybrid_combined_mark(
    std::uint32_t interval_count, std::uint32_t sieve_size,
    const std::vector<PrimeResidue>& primes,
    std::uint32_t event_prime_threshold,
    std::vector<std::uint8_t>* composite) {
  validate(interval_count, sieve_size, primes, composite);
  composite->assign(static_cast<std::size_t>(interval_count) * sieve_size, 0);

  for (const auto& item : primes) {
    if (item.prime <= sieve_size ||
        item.prime <= event_prime_threshold) {
      std::uint32_t r = item.base_mod;
      for (std::uint32_t m = 0; m < interval_count; ++m) {
        mark_row(composite->data() +
                     static_cast<std::size_t>(m) * sieve_size,
                 sieve_size, item.prime, r);
        r = advance(r, item.step_mod, item.prime);
      }
      continue;
    }

    // A strike exists iff r == 0 or q-r < width. Rotating by width-1
    // turns that circular residue set into the contiguous range [0,width).
    const std::uint32_t rotation = sieve_size - 1;
    std::uint32_t rotated =
        item.base_mod + rotation >= item.prime
            ? item.base_mod + rotation - item.prime
            : item.base_mod + rotation;
    std::uint32_t m = 0;
    while (m < interval_count) {
      if (rotated < sieve_size) {
        const std::uint32_t residue =
            rotated >= rotation
                ? rotated - rotation
                : rotated + item.prime - rotation;
        const std::uint32_t x =
            residue == 0 ? 0 : item.prime - residue;
        assert(x < sieve_size);
        (*composite)[static_cast<std::size_t>(m) * sieve_size + x] = 1;
        ++m;
        rotated = advance(rotated, item.step_mod, item.prime);
        continue;
      }

      const std::uint32_t low = item.prime - rotated;
      const std::uint32_t high = low + sieve_size - 1;
      assert(low > 0 && high < item.prime);
      const std::uint32_t delta =
          first_multiplier_in_modulo_interval(
              item.prime, item.step_mod, low, high);
      if (delta >= interval_count - m)
        break;
      m += delta;
      rotated = static_cast<std::uint32_t>(
          (static_cast<std::uint64_t>(rotated) +
           static_cast<std::uint64_t>(delta) * item.step_mod) %
          item.prime);
      assert(rotated < sieve_size);
    }
  }
}

void sparse_combined_mark(
    std::uint32_t interval_count, std::uint32_t sieve_size,
    const std::vector<PrimeResidue>& primes,
    std::vector<std::uint8_t>* composite) {
  hybrid_combined_mark(
      interval_count, sieve_size, primes, sieve_size, composite);
}

void hybrid_mark_odd_packed(
    std::uint32_t interval_count, std::uint32_t sieve_size,
    const std::vector<PrimeResidue>& primes,
    std::uint32_t event_prime_threshold,
    const std::uint64_t* presieve, std::size_t presieve_words,
    std::vector<std::uint64_t>* composite) {
  assert(presieve != nullptr);
  assert(composite != nullptr);
  const std::size_t words =
      (static_cast<std::size_t>(sieve_size) + 63u) / 64u;
  assert(presieve_words >= words);
  validate(interval_count, sieve_size, primes,
           composite);
  composite->resize(static_cast<std::size_t>(interval_count) * words);
  for (std::uint32_t row = 0; row < interval_count; ++row)
    std::memcpy(composite->data() + static_cast<std::size_t>(row) * words,
                presieve, words * sizeof(std::uint64_t));

  for (const auto& item : primes) {
    if (item.prime <= sieve_size ||
        item.prime <= event_prime_threshold) {
      std::uint32_t residue = item.base_mod;
      for (std::uint32_t row = 0; row < interval_count; ++row) {
        std::uint32_t first =
            residue == 0 ? 0 : item.prime - residue;
        if ((first & 1u) == 0)
          first += item.prime;
        std::uint64_t* packed =
            composite->data() + static_cast<std::size_t>(row) * words;
        for (std::uint64_t x = first; x < sieve_size;
             x += 2ull * item.prime)
          packed[x >> 6] |= UINT64_C(1) << (x & 63u);
        residue = advance(residue, item.step_mod, item.prime);
      }
      continue;
    }

    const std::uint32_t rotation = sieve_size - 1;
    std::uint32_t rotated =
        item.base_mod + rotation >= item.prime
            ? item.base_mod + rotation - item.prime
            : item.base_mod + rotation;
    std::uint32_t row = 0;
    while (row < interval_count) {
      if (rotated < sieve_size) {
        const std::uint32_t residue =
            rotated >= rotation
                ? rotated - rotation
                : rotated + item.prime - rotation;
        const std::uint32_t x =
            residue == 0 ? 0 : item.prime - residue;
        assert(x < sieve_size);
        if ((x & 1u) != 0) {
          std::uint64_t* packed =
              composite->data() +
              static_cast<std::size_t>(row) * words;
          packed[x >> 6] |= UINT64_C(1) << (x & 63u);
        }
        ++row;
        rotated = advance(rotated, item.step_mod, item.prime);
        continue;
      }
      const std::uint32_t low = item.prime - rotated;
      const std::uint32_t high = low + sieve_size - 1;
      const std::uint32_t delta =
          first_multiplier_in_modulo_interval(
              item.prime, item.step_mod, low, high);
      if (delta >= interval_count - row)
        break;
      row += delta;
      rotated = static_cast<std::uint32_t>(
          (static_cast<std::uint64_t>(rotated) +
           static_cast<std::uint64_t>(delta) * item.step_mod) %
          item.prime);
      assert(rotated < sieve_size);
    }
  }
}

void mark_selected_rows_odd_packed(
    std::uint32_t sieve_size,
    const std::vector<PrimeResidue>& primes,
    std::uint64_t batch_start_row,
    const std::vector<std::uint32_t>& row_indices,
    std::vector<std::uint64_t>* composite) {
  assert(composite != nullptr);
  const std::size_t words =
      (static_cast<std::size_t>(sieve_size) + 63u) / 64u;
  assert(composite->size() == row_indices.size() * words);
  for (std::size_t row = 1; row < row_indices.size(); ++row)
    assert(row_indices[row - 1] < row_indices[row]);

  for (std::vector<PrimeResidue>::const_iterator it = primes.begin();
       it != primes.end(); ++it) {
    assert(it->prime > 1);
    assert(it->base_mod < it->prime);
    assert(it->step_mod > 0 && it->step_mod < it->prime);
    for (std::size_t selected = 0;
         selected < row_indices.size(); ++selected) {
      const std::uint64_t global_row =
          batch_start_row + row_indices[selected];
      const std::uint64_t row_mod = global_row % it->prime;
      const std::uint32_t residue =
          static_cast<std::uint32_t>(
              (it->base_mod + row_mod * it->step_mod) % it->prime);
      std::uint32_t first =
          residue == 0 ? 0 : it->prime - residue;
      if ((first & 1u) == 0)
        first += it->prime;
      std::uint64_t* packed =
          composite->data() + selected * words;
      for (std::uint64_t x = first; x < sieve_size;
           x += 2ull * it->prime)
        packed[x >> 6] |= UINT64_C(1) << (x & 63u);
    }
  }
}

void scalar_mark(std::uint32_t interval_count, std::uint32_t sieve_size,
                 const std::vector<PrimeResidue>& primes,
                 std::vector<std::uint8_t>* composite) {
  validate(interval_count, sieve_size, primes, composite);
  composite->assign(static_cast<std::size_t>(interval_count) * sieve_size, 0);
  for (std::uint32_t m = 0; m < interval_count; ++m) {
    std::uint8_t* row = composite->data() + static_cast<std::size_t>(m) * sieve_size;
    for (const auto& item : primes) {
      const std::uint64_t r64 = static_cast<std::uint64_t>(item.base_mod) +
          static_cast<std::uint64_t>(m) * item.step_mod;
      mark_row(row, sieve_size, item.prime,
               static_cast<std::uint32_t>(r64 % item.prime));
    }
  }
}

}  // namespace combined_crt
}  // namespace gapcoin

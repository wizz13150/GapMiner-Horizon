// SPDX-License-Identifier: GPL-3.0-or-later
//
// Isolated prototype for the CPU-CRT large-prime event scheduler.  It keeps
// the production StatefulOddPackedSieve untouched and checks every emitted
// packed row against it before reporting timings.
#include "../src/CombinedCrt/CombinedCrtSieve.h"
#include "../src/CombinedCrt/ModuloEventSearch.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using gapcoin::combined_crt::PrimeResidue;

const std::uint32_t kWheelSlots = 256;
const std::uint32_t kWheelLevels = 5;

std::uint32_t advance(std::uint32_t residue, std::uint32_t step,
                      std::uint32_t prime) {
  residue += step;
  return residue >= prime ? residue - prime : residue;
}

class HierarchicalEventWheel {
 public:
  explicit HierarchicalEventWheel(std::vector<std::uint64_t>* due_rows)
      : due_rows_(due_rows), now_(0), buckets_(
            kWheelLevels,
            std::vector<std::vector<std::uint32_t>>(kWheelSlots)) {}

  void schedule(std::uint32_t event) {
    const std::uint64_t due = (*due_rows_)[event];
    if (due < now_)
      throw std::runtime_error("event wheel scheduled in the past");
    const std::uint64_t distance = due - now_;
    std::uint32_t level = 0;
    std::uint64_t span = kWheelSlots;
    while (level + 1 < kWheelLevels && distance >= span) {
      ++level;
      span *= kWheelSlots;
    }
    const std::uint32_t slot = static_cast<std::uint32_t>(
        (due >> (level * 8u)) & (kWheelSlots - 1u));
    buckets_[level][slot].push_back(event);
  }

  template <typename DueHandler>
  void consume_rows(std::uint32_t rows, DueHandler handler) {
    for (std::uint32_t row = 0; row < rows; ++row) {
      cascade();
      std::vector<std::uint32_t> due;
      due.swap(buckets_[0][static_cast<std::uint32_t>(
          now_ & (kWheelSlots - 1u))]);
      for (std::size_t i = 0; i < due.size(); ++i) {
        const std::uint32_t event = due[i];
        if ((*due_rows_)[event] != now_)
          throw std::runtime_error("event wheel slot invariant failed");
        handler(event, row);
      }
      ++now_;
    }
  }

 private:
  void cascade() {
    for (std::uint32_t level = 1; level < kWheelLevels; ++level) {
      const std::uint32_t bits = level * 8u;
      if ((now_ & ((UINT64_C(1) << bits) - 1u)) != 0)
        break;
      std::vector<std::uint32_t> pending;
      pending.swap(buckets_[level][static_cast<std::uint32_t>(
          (now_ >> bits) & (kWheelSlots - 1u))]);
      for (std::size_t i = 0; i < pending.size(); ++i)
        schedule(pending[i]);
    }
  }

  std::vector<std::uint64_t>* due_rows_;
  std::uint64_t now_;
  std::vector<std::vector<std::vector<std::uint32_t>>> buckets_;
};

class WheelOddPackedSieve {
 public:
  WheelOddPackedSieve(std::uint32_t sieve_size,
                      const std::vector<PrimeResidue>& primes,
                      std::uint32_t event_prime_threshold)
      : sieve_size_(sieve_size), current_row_(0) {
    const std::uint32_t rotation = sieve_size_ - 1u;
    for (std::size_t i = 0; i < primes.size(); ++i) {
      const PrimeResidue& item = primes[i];
      if (item.prime <= sieve_size_ ||
          item.prime <= event_prime_threshold) {
        dense_.push_back(item);
        continue;
      }
      Event event;
      event.prime = item.prime;
      event.step_mod = item.step_mod;
      const std::uint32_t rotated =
          item.base_mod + rotation >= item.prime
              ? item.base_mod + rotation - item.prime
              : item.base_mod + rotation;
      seek_next(&event, 0, rotated);
      events_.push_back(event);
    }
    due_rows_.resize(events_.size());
    for (std::size_t i = 0; i < events_.size(); ++i)
      due_rows_[i] = events_[i].next_row;
    wheel_.reset(new HierarchicalEventWheel(&due_rows_));
    for (std::uint32_t i = 0; i < events_.size(); ++i)
      wheel_->schedule(i);
  }

  void mark_next(std::uint32_t rows, const std::uint64_t* presieve,
                 std::size_t presieve_words,
                 std::vector<std::uint64_t>* composite) {
    const std::size_t words =
        (static_cast<std::size_t>(sieve_size_) + 63u) / 64u;
    if (rows == 0 || presieve == NULL || presieve_words < words ||
        composite == NULL)
      throw std::runtime_error("invalid wheel prototype input");
    composite->resize(static_cast<std::size_t>(rows) * words);
    for (std::uint32_t row = 0; row < rows; ++row) {
      std::memcpy(composite->data() + static_cast<std::size_t>(row) * words,
                  presieve, words * sizeof(std::uint64_t));
    }

    for (std::size_t i = 0; i < dense_.size(); ++i) {
      PrimeResidue& item = dense_[i];
      std::uint32_t residue = item.base_mod;
      for (std::uint32_t row = 0; row < rows; ++row) {
        std::uint32_t first = residue == 0 ? 0 : item.prime - residue;
        if ((first & 1u) == 0)
          first += item.prime;
        std::uint64_t* packed = composite->data() +
            static_cast<std::size_t>(row) * words;
        for (std::uint64_t x = first; x < sieve_size_; x += 2ull * item.prime)
          packed[x >> 6] |= UINT64_C(1) << (x & 63u);
        residue = advance(residue, item.step_mod, item.prime);
      }
      item.base_mod = residue;
    }

    const std::uint32_t rotation = sieve_size_ - 1u;
    wheel_->consume_rows(rows, [&](std::uint32_t event_index,
                                   std::uint32_t local_row) {
      Event& event = events_[event_index];
      const std::uint32_t x = rotation - event.rotated_at_event;
      if ((x & 1u) != 0) {
        std::uint64_t* packed = composite->data() +
            static_cast<std::size_t>(local_row) * words;
        packed[x >> 6] |= UINT64_C(1) << (x & 63u);
      }
      if (event.next_row == std::numeric_limits<std::uint64_t>::max())
        return;
      const std::uint64_t following_row = event.next_row + 1u;
      const std::uint32_t following_rotated =
          advance(event.rotated_at_event, event.step_mod, event.prime);
      seek_next(&event, following_row, following_rotated);
      due_rows_[event_index] = event.next_row;
      wheel_->schedule(event_index);
    });
    current_row_ += rows;
  }

  std::size_t dense_prime_count() const { return dense_.size(); }
  std::size_t event_prime_count() const { return events_.size(); }

 private:
  struct Event {
    std::uint32_t prime;
    std::uint32_t step_mod;
    std::uint64_t next_row;
    std::uint32_t rotated_at_event;
  };

  void seek_next(Event* event, std::uint64_t row, std::uint32_t rotated) {
    if (rotated < sieve_size_) {
      event->next_row = row;
      event->rotated_at_event = rotated;
      return;
    }
    const std::uint32_t low = event->prime - rotated;
    const std::uint32_t high = low + sieve_size_ - 1u;
    const std::uint32_t delta =
        gapcoin::combined_crt::first_multiplier_in_modulo_interval(
            event->prime, event->step_mod, low, high);
    if (row > std::numeric_limits<std::uint64_t>::max() - delta) {
      event->next_row = std::numeric_limits<std::uint64_t>::max();
      event->rotated_at_event = 0;
      return;
    }
    event->next_row = row + delta;
    event->rotated_at_event = static_cast<std::uint32_t>(
        (static_cast<std::uint64_t>(rotated) +
         static_cast<std::uint64_t>(delta) * event->step_mod) % event->prime);
  }

  std::uint32_t sieve_size_;
  std::uint64_t current_row_;
  std::vector<PrimeResidue> dense_;
  std::vector<Event> events_;
  std::vector<std::uint64_t> due_rows_;
  std::unique_ptr<HierarchicalEventWheel> wheel_;
};

struct Geometry {
  const char* name;
  std::uint32_t width;
  std::uint32_t prime_count;
  std::uint32_t batch_rows;
  std::uint32_t threshold_factor;
};

std::vector<std::uint32_t> first_primes(std::uint32_t count) {
  // p_n < n(log n + log log n) for n >= 6.  The margin keeps this generator
  // simple and is paid once outside the timed section.
  const double n = static_cast<double>(std::max<std::uint32_t>(count, 6u));
  std::uint32_t limit = static_cast<std::uint32_t>(
      n * (std::log(n) + std::log(std::log(n))) + 64.0);
  for (;;) {
    std::vector<bool> composite(static_cast<std::size_t>(limit) + 1u, false);
    std::vector<std::uint32_t> primes;
    primes.reserve(count);
    for (std::uint32_t value = 2; value <= limit; ++value) {
      if (composite[value])
        continue;
      primes.push_back(value);
      if (primes.size() == count)
        return primes;
      if (static_cast<std::uint64_t>(value) * value <= limit)
        for (std::uint64_t multiple =
                 static_cast<std::uint64_t>(value) * value;
             multiple <= limit; multiple += value)
          composite[static_cast<std::size_t>(multiple)] = true;
    }
    limit *= 2u;
  }
}

std::uint64_t splitmix64(std::uint64_t* state) {
  *state += UINT64_C(0x9e3779b97f4a7c15);
  std::uint64_t value = *state;
  value = (value ^ (value >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
  value = (value ^ (value >> 27)) * UINT64_C(0x94d049bb133111eb);
  return value ^ (value >> 31);
}

std::vector<PrimeResidue> make_residues(const Geometry& geometry) {
  const std::vector<std::uint32_t> primes = first_primes(geometry.prime_count);
  std::vector<PrimeResidue> residues;
  residues.reserve(primes.size());
  std::uint64_t random = UINT64_C(0x4556454e5457484c);
  for (std::size_t i = 0; i < primes.size(); ++i) {
    const std::uint32_t prime = primes[i];
    if (prime == 2u)
      continue;
    const std::uint32_t base = static_cast<std::uint32_t>(
        splitmix64(&random) % prime);
    const std::uint32_t step = 1u + static_cast<std::uint32_t>(
        splitmix64(&random) % (prime - 1u));
    residues.push_back({prime, base, step});
  }
  return residues;
}

std::uint64_t checksum(const std::vector<std::uint64_t>& data) {
  std::uint64_t hash = UINT64_C(1469598103934665603);
  for (std::size_t i = 0; i < data.size(); ++i) {
    hash ^= data[i];
    hash *= UINT64_C(1099511628211);
  }
  return hash;
}

template <typename Sieve>
double measure_rows_per_second(Sieve* sieve, std::uint32_t batches,
                               std::uint32_t rows,
                               const std::vector<std::uint64_t>& presieve) {
  std::vector<std::uint64_t> output;
  const auto begin = std::chrono::steady_clock::now();
  for (std::uint32_t batch = 0; batch < batches; ++batch)
    sieve->mark_next(rows, presieve.data(), presieve.size(), &output);
  const double seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - begin).count();
  return static_cast<double>(batches) * rows / seconds;
}

void run_geometry(const Geometry& geometry, std::uint32_t batches) {
  const std::vector<PrimeResidue> residues = make_residues(geometry);
  const std::uint64_t threshold64 = static_cast<std::uint64_t>(geometry.width) *
      geometry.threshold_factor;
  const std::uint32_t threshold = static_cast<std::uint32_t>(
      std::min<std::uint64_t>(threshold64, UINT32_MAX));
  const std::size_t words = (static_cast<std::size_t>(geometry.width) + 63u) / 64u;
  std::vector<std::uint64_t> presieve(words, UINT64_C(0x5555555555555555));
  if ((geometry.width & 63u) != 0u)
    presieve.back() &= (UINT64_C(1) << (geometry.width & 63u)) - 1u;

  gapcoin::combined_crt::StatefulOddPackedSieve reference(
      geometry.width, residues, threshold);
  WheelOddPackedSieve wheel(geometry.width, residues, threshold);
  std::vector<std::uint64_t> reference_output;
  std::vector<std::uint64_t> wheel_output;
  std::uint64_t combined_checksum = 0;
  for (std::uint32_t batch = 0; batch < batches; ++batch) {
    reference.mark_next(geometry.batch_rows, presieve.data(), presieve.size(),
                        &reference_output);
    wheel.mark_next(geometry.batch_rows, presieve.data(), presieve.size(),
                    &wheel_output);
    if (reference_output != wheel_output)
      throw std::runtime_error(std::string("bit mismatch for ") + geometry.name +
                               " batch=" + std::to_string(batch));
    combined_checksum ^= checksum(reference_output) + batch;
  }

  // Timed instances begin from the same row and state as each other, after
  // correctness has been established above.
  gapcoin::combined_crt::StatefulOddPackedSieve timed_reference(
      geometry.width, residues, threshold);
  WheelOddPackedSieve timed_wheel(geometry.width, residues, threshold);
  const double reference_rows_s = measure_rows_per_second(
      &timed_reference, batches, geometry.batch_rows, presieve);
  const double wheel_rows_s = measure_rows_per_second(
      &timed_wheel, batches, geometry.batch_rows, presieve);

  std::cout << geometry.name
            << " width=" << geometry.width
            << " primes=" << residues.size()
            << " batch=" << geometry.batch_rows
            << " factor=" << geometry.threshold_factor
            << " dense=" << wheel.dense_prime_count()
            << " events=" << wheel.event_prime_count()
            << " checksum=0x" << std::hex << combined_checksum << std::dec
            << " reference_rows_s=" << reference_rows_s
            << " wheel_rows_s=" << wheel_rows_s
            << " speedup=" << wheel_rows_s / reference_rows_s
            << " bit_exact=PASS\n";
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const std::uint32_t batches = argc > 1
        ? static_cast<std::uint32_t>(std::strtoul(argv[1], NULL, 10))
        : 8u;
    if (batches == 0 || batches > 4096u)
      throw std::runtime_error("batches must be in [1, 4096]");
    const Geometry geometries[] = {
        {"shift512", 11711u, 98304u, 256u, 16u},
        {"shift1024", 18863u, 1536000u, 64u, 32u},
    };
    for (std::size_t i = 0; i < sizeof(geometries) / sizeof(geometries[0]); ++i)
      run_geometry(geometries[i], batches);
  } catch (const std::exception& error) {
    std::cerr << "event-wheel prototype failed: " << error.what() << '\n';
    return 1;
  }
  return 0;
}

#pragma once

#include "GpuTypes.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace gapminer {
namespace gpu {

// Bounded, exact host-side validation for values already produced by one
// authenticated GPU-CRT row batch.  This class does not generate candidates,
// sieve, or mine on the CPU.  It only applies the current Gapcoin host PRP gate
// (mpz_probab_prime_p(value, 25)) to the supplied values.
class ExactHostPrpBatchValidator {
 public:
  struct Options {
    // Zero selects an automatic budget.  An explicit value must not exceed
    // maximum_worker_threads(), which always leaves two logical CPUs unused
    // when the machine exposes at least three.
    std::size_t worker_threads = 0u;
    std::size_t maximum_values_per_batch = 65536u;
  };

  enum class Status {
    kComplete,
    kCancelled
  };

  struct BatchResult {
    Status status = Status::kCancelled;
    std::uint64_t generation = 0u;
    std::vector<std::uint8_t> probable_prime_in_input_order;
    std::vector<std::size_t> input_to_unique;
    std::size_t input_values = 0u;
    std::size_t unique_values = 0u;
    std::size_t duplicate_values = 0u;
    std::uint64_t exact_tests_started = 0u;
    std::uint64_t exact_tests_completed = 0u;
    std::size_t workers_used = 0u;
    std::size_t peak_concurrent_tests = 0u;
    double wall_seconds = 0.0;
  };

  struct Counters {
    std::uint64_t batches_started = 0u;
    std::uint64_t batches_completed = 0u;
    std::uint64_t batches_cancelled = 0u;
    std::uint64_t input_values = 0u;
    std::uint64_t unique_values = 0u;
    std::uint64_t duplicate_values = 0u;
    std::uint64_t exact_tests_started = 0u;
    std::uint64_t exact_tests_completed = 0u;
  };

  ExactHostPrpBatchValidator();
  explicit ExactHostPrpBatchValidator(const Options &options);
  ~ExactHostPrpBatchValidator();

  ExactHostPrpBatchValidator(const ExactHostPrpBatchValidator &) = delete;
  ExactHostPrpBatchValidator &operator=(
      const ExactHostPrpBatchValidator &) = delete;

  // Starts a new authenticated work generation and invalidates every batch
  // from the preceding generation, including a numerically equal generation.
  void begin_generation(std::uint64_t generation);

  // Invalidates generation only when it is still current.  A cancelled batch
  // never exposes partial verdicts.
  void cancel_generation(std::uint64_t generation);

  // Synchronous at the API boundary, parallel internally.  Mathematical
  // duplicates (including redundant high zero words) are tested once.  On
  // success verdicts are returned in exactly the original input order.
  BatchResult validate(
      std::uint64_t generation,
      const std::vector<LittleEndianWords> &values);

  std::size_t worker_threads() const;
  Counters counters() const;

  // Largest legal explicit worker count for this host.  The built-in cap
  // prevents a GPU validation helper from consuming the whole CPU.
  static std::size_t maximum_worker_threads();
  static std::size_t automatic_worker_threads();

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gpu
}  // namespace gapminer

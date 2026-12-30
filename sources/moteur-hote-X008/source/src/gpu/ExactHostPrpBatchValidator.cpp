#include "ExactHostPrpBatchValidator.h"

#include "GapcoinConsensusPrpValidator.h"
#include "plugin/v2/gapminer_gpu_executor_abi_v2.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <utility>

namespace gapminer {
namespace gpu {
namespace {

const std::size_t kWorkerHardCap = 8u;

LittleEndianWords canonical_words(const LittleEndianWords &input) {
  LittleEndianWords result = input;
  while (result.size() > 1u && result.back() == 0u)
    result.pop_back();
  if (result.empty())
    result.push_back(0u);
  return result;
}

struct WordsHash {
  std::size_t operator()(const LittleEndianWords &words) const {
    std::uint64_t hash = UINT64_C(1469598103934665603);
    for (std::uint32_t word : words) {
      hash ^= word;
      hash *= UINT64_C(1099511628211);
    }
    hash ^= words.size();
    hash *= UINT64_C(1099511628211);
    return static_cast<std::size_t>(hash);
  }
};

void update_peak(std::atomic<std::size_t> *peak, std::size_t value) {
  std::size_t observed = peak->load();
  while (observed < value &&
         !peak->compare_exchange_weak(observed, value)) {
  }
}

}  // namespace

class ExactHostPrpBatchValidator::Impl {
 public:
  struct Work {
    std::uint64_t generation = 0u;
    std::uint64_t revision = 0u;
    const std::vector<LittleEndianWords> *values = nullptr;
    std::vector<std::uint8_t> *verdicts = nullptr;
    std::atomic<std::size_t> next_index;
    std::atomic<std::uint64_t> tests_started;
    std::atomic<std::uint64_t> tests_completed;
    std::atomic<std::size_t> workers_used;
    std::atomic<std::size_t> concurrent_tests;
    std::atomic<std::size_t> peak_concurrent_tests;

    Work()
        : next_index(0u),
          tests_started(0u),
          tests_completed(0u),
          workers_used(0u),
          concurrent_tests(0u),
          peak_concurrent_tests(0u) {}
  };

  Impl(std::size_t worker_threads, std::size_t maximum_values_per_batch)
      : worker_threads_(worker_threads),
        maximum_values_per_batch_(maximum_values_per_batch),
        shutting_down_(false),
        work_serial_(0u),
        workers_remaining_(0u),
        work_(nullptr),
        active_generation_(0u),
        generation_revision_(0u),
        generation_cancelled_(true) {
    workers_.reserve(worker_threads_);
    try {
      for (std::size_t index = 0u; index < worker_threads_; ++index)
        workers_.push_back(std::thread(&Impl::worker_loop, this));
    } catch (...) {
      {
        std::lock_guard<std::mutex> lock(work_mutex_);
        shutting_down_ = true;
      }
      work_available_.notify_all();
      for (std::thread &worker : workers_) {
        if (worker.joinable())
          worker.join();
      }
      throw;
    }
  }

  ~Impl() {
    {
      std::lock_guard<std::mutex> lock(work_mutex_);
      shutting_down_ = true;
      ++work_serial_;
    }
    work_available_.notify_all();
    for (std::thread &worker : workers_) {
      if (worker.joinable())
        worker.join();
    }
  }

  void begin_generation(std::uint64_t generation) {
    // Cancellation first closes the transient window for an old batch whose
    // numeric generation is reused.  Revision is the final publication step.
    generation_cancelled_.store(true);
    active_generation_.store(generation);
    generation_cancelled_.store(false);
    generation_revision_.fetch_add(1u);
  }

  void cancel_generation(std::uint64_t generation) {
    if (active_generation_.load() == generation) {
      generation_cancelled_.store(true);
      generation_revision_.fetch_add(1u);
    }
  }

  bool is_current(std::uint64_t generation,
                  std::uint64_t revision) const {
    return !generation_cancelled_.load() &&
           active_generation_.load() == generation &&
           generation_revision_.load() == revision;
  }

  BatchResult validate(
      std::uint64_t generation,
      const std::vector<LittleEndianWords> &input) {
    std::lock_guard<std::mutex> api_lock(api_mutex_);
    if (input.size() > maximum_values_per_batch_)
      throw std::length_error("exact host PRP batch exceeds configured bound");

    const std::chrono::steady_clock::time_point started =
        std::chrono::steady_clock::now();
    BatchResult result;
    result.generation = generation;
    result.input_values = input.size();

    const std::uint64_t revision = generation_revision_.load();
    if (!is_current(generation, revision)) {
      increment_started_counters(result);
      finish_cancelled(&result, started);
      return result;
    }

    std::vector<LittleEndianWords> unique_values;
    unique_values.reserve(input.size());
    result.input_to_unique.reserve(input.size());
    std::unordered_map<LittleEndianWords, std::size_t, WordsHash>
        unique_index;
    unique_index.reserve(input.size());
    for (const LittleEndianWords &raw : input) {
      if (raw.size() > GM_GPU_V2_MAX_CANDIDATE_WORDS)
        throw std::length_error(
            "exact host PRP value exceeds authenticated GPU ABI bound");
      LittleEndianWords value = canonical_words(raw);
      const std::pair<
          std::unordered_map<LittleEndianWords,
                             std::size_t,
                             WordsHash>::iterator,
          bool> inserted = unique_index.insert(
              std::make_pair(value, unique_values.size()));
      if (inserted.second)
        unique_values.push_back(std::move(value));
      result.input_to_unique.push_back(inserted.first->second);
    }
    result.unique_values = unique_values.size();
    result.duplicate_values = input.size() - unique_values.size();

    increment_started_counters(result);
    if (!is_current(generation, revision)) {
      finish_cancelled(&result, started);
      return result;
    }

    if (unique_values.empty()) {
      result.status = Status::kComplete;
      result.wall_seconds = elapsed_seconds(started);
      increment_completed_counter();
      return result;
    }

    std::vector<std::uint8_t> unique_verdicts(unique_values.size(), 0u);
    Work work;
    work.generation = generation;
    work.revision = revision;
    work.values = &unique_values;
    work.verdicts = &unique_verdicts;

    {
      std::lock_guard<std::mutex> lock(work_mutex_);
      work_ = &work;
      workers_remaining_ = worker_threads_;
      ++work_serial_;
    }
    work_available_.notify_all();

    {
      std::unique_lock<std::mutex> lock(work_mutex_);
      work_finished_.wait(lock, [this]() {
        return workers_remaining_ == 0u;
      });
      work_ = nullptr;
    }

    result.exact_tests_started = work.tests_started.load();
    result.exact_tests_completed = work.tests_completed.load();
    result.workers_used = work.workers_used.load();
    result.peak_concurrent_tests = work.peak_concurrent_tests.load();
    add_exact_counters(result.exact_tests_started,
                       result.exact_tests_completed);

    if (!is_current(generation, revision) ||
        result.exact_tests_completed != unique_values.size()) {
      finish_cancelled(&result, started);
      return result;
    }

    result.probable_prime_in_input_order.resize(input.size(), 0u);
    for (std::size_t index = 0u; index < input.size(); ++index) {
      result.probable_prime_in_input_order[index] =
          unique_verdicts[result.input_to_unique[index]];
    }
    result.status = Status::kComplete;
    result.wall_seconds = elapsed_seconds(started);
    increment_completed_counter();
    return result;
  }

  Counters counters() const {
    std::lock_guard<std::mutex> lock(counters_mutex_);
    return counters_;
  }

  std::size_t worker_threads() const { return worker_threads_; }

 private:
  static double elapsed_seconds(
      const std::chrono::steady_clock::time_point &started) {
    return std::chrono::duration<double>(
               std::chrono::steady_clock::now() - started)
        .count();
  }

  void increment_started_counters(const BatchResult &result) {
    std::lock_guard<std::mutex> lock(counters_mutex_);
    ++counters_.batches_started;
    counters_.input_values += result.input_values;
    counters_.unique_values += result.unique_values;
    counters_.duplicate_values += result.duplicate_values;
  }

  void add_exact_counters(std::uint64_t started,
                          std::uint64_t completed) {
    std::lock_guard<std::mutex> lock(counters_mutex_);
    counters_.exact_tests_started += started;
    counters_.exact_tests_completed += completed;
  }

  void increment_completed_counter() {
    std::lock_guard<std::mutex> lock(counters_mutex_);
    ++counters_.batches_completed;
  }

  void finish_cancelled(
      BatchResult *result,
      const std::chrono::steady_clock::time_point &started) {
    result->status = Status::kCancelled;
    result->probable_prime_in_input_order.clear();
    result->wall_seconds = elapsed_seconds(started);
    std::lock_guard<std::mutex> lock(counters_mutex_);
    ++counters_.batches_cancelled;
  }

  void worker_loop() {
    std::uint64_t observed_serial = 0u;
    for (;;) {
      Work *work = nullptr;
      {
        std::unique_lock<std::mutex> lock(work_mutex_);
        work_available_.wait(lock, [this, observed_serial]() {
          return shutting_down_ || work_serial_ != observed_serial;
        });
        if (shutting_down_)
          return;
        observed_serial = work_serial_;
        work = work_;
      }

      bool used = false;
      while (is_current(work->generation, work->revision)) {
        const std::size_t index = work->next_index.fetch_add(1u);
        if (index >= work->values->size())
          break;
        used = true;
        work->tests_started.fetch_add(1u);
        const std::size_t concurrent =
            work->concurrent_tests.fetch_add(1u) + 1u;
        update_peak(&work->peak_concurrent_tests, concurrent);
        const bool verdict =
            validator_.passes_gapcoin_prp_gate((*work->values)[index]);
        (*work->verdicts)[index] = verdict ? 1u : 0u;
        work->concurrent_tests.fetch_sub(1u);
        work->tests_completed.fetch_add(1u);
      }
      if (used)
        work->workers_used.fetch_add(1u);

      {
        std::lock_guard<std::mutex> lock(work_mutex_);
        if (workers_remaining_ > 0u)
          --workers_remaining_;
        if (workers_remaining_ == 0u)
          work_finished_.notify_one();
      }
    }
  }

  const std::size_t worker_threads_;
  const std::size_t maximum_values_per_batch_;
  GapcoinConsensusPrpValidator validator_;
  std::vector<std::thread> workers_;

  std::mutex api_mutex_;
  std::mutex work_mutex_;
  std::condition_variable work_available_;
  std::condition_variable work_finished_;
  bool shutting_down_;
  std::uint64_t work_serial_;
  std::size_t workers_remaining_;
  Work *work_;

  std::atomic<std::uint64_t> active_generation_;
  std::atomic<std::uint64_t> generation_revision_;
  std::atomic<bool> generation_cancelled_;

  mutable std::mutex counters_mutex_;
  Counters counters_;
};

std::size_t ExactHostPrpBatchValidator::maximum_worker_threads() {
  const unsigned logical = std::thread::hardware_concurrency();
  if (logical <= 2u)
    return 1u;
  return (std::min)(kWorkerHardCap,
                    static_cast<std::size_t>(logical - 2u));
}

std::size_t ExactHostPrpBatchValidator::automatic_worker_threads() {
  // Four exact host validators are sufficient to overlap current GPU batches
  // without turning the helper into a competing CPU miner.
  return (std::min)(std::size_t(4u), maximum_worker_threads());
}

ExactHostPrpBatchValidator::ExactHostPrpBatchValidator(
    const Options &options) {
  if (options.maximum_values_per_batch == 0u)
    throw std::invalid_argument("exact host PRP batch bound must be positive");
  const std::size_t maximum = maximum_worker_threads();
  const std::size_t workers = options.worker_threads == 0u
                                  ? automatic_worker_threads()
                                  : options.worker_threads;
  if (workers == 0u || workers > maximum)
    throw std::invalid_argument(
        "exact host PRP worker count exceeds reserved CPU budget");
  impl_.reset(new Impl(workers, options.maximum_values_per_batch));
}

ExactHostPrpBatchValidator::ExactHostPrpBatchValidator()
    : ExactHostPrpBatchValidator(Options()) {}

ExactHostPrpBatchValidator::~ExactHostPrpBatchValidator() = default;

void ExactHostPrpBatchValidator::begin_generation(
    std::uint64_t generation) {
  impl_->begin_generation(generation);
}

void ExactHostPrpBatchValidator::cancel_generation(
    std::uint64_t generation) {
  impl_->cancel_generation(generation);
}

ExactHostPrpBatchValidator::BatchResult
ExactHostPrpBatchValidator::validate(
    std::uint64_t generation,
    const std::vector<LittleEndianWords> &values) {
  return impl_->validate(generation, values);
}

std::size_t ExactHostPrpBatchValidator::worker_threads() const {
  return impl_->worker_threads();
}

ExactHostPrpBatchValidator::Counters
ExactHostPrpBatchValidator::counters() const {
  return impl_->counters();
}

}  // namespace gpu
}  // namespace gapminer

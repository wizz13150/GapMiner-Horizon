#include "../plugin/v2/gapminer_gpu_executor_abi_v2.h"

#include <cuda_runtime.h>

#include "CudaArchitecturePolicy.h"
#include "CgbnPrecisionTiers.h"
#include "ExactFrontierRowClassifier.h"
#include "../plugin/v2/GpuJobAbiCompatibility.h"

#include <atomic>
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

/*
 * The imported research pipeline is compiled into this translation unit so
 * its CUDA kernels and internal Pipeline type cannot drift from the executor.
 * Its standalone main is excluded below.  The next refactor will split the
 * reusable engine into a normal header/source pair once the production ABI
 * path has passed the RTX 3060/3090 correctness gate.
 */
#ifndef GAPMINER_CUDA_PLUGIN_BUILD
#define GAPMINER_CUDA_PLUGIN_BUILD 1
#endif
#include "CudaCrtPipeline.cu"

namespace gapminer_cuda_plugin {

namespace {

constexpr std::uint64_t kCapabilities =
    GM_GPU_CAP_DISCOVERY |
    GM_GPU_CAP_EXECUTOR |
    GM_GPU_CAP_CANCELLATION |
    GM_GPU_CAP_COUNTERS |
    // CRT geometry remains externally constructed and host-authenticated.
    // The DLL never selects a START or evaluates PoW.
    GM_GPU_CAP_GPU_CRT |
    GM_GPU_CAP_GPU_CRT_ROW_BATCH |
    GM_GPU_CAP_GPU_CRT_GMP630_PRP |
    GM_GPU_CAP_GPU_CRT_COMPACT_OBSERVATIONS |
    GM_GPU_CAP_GPU_CRT_EMPTY_ROW_DECISIONS |
    GM_GPU_CAP_CRT_FRONTIER_CANDIDATE_RESULTS |
    GM_GPU_CAP_CRT_CERTIFIED_ENDPOINT_PAIRS |
    GM_GPU_CAP_SEARCH_TARGET_Q48;

/*
 * CGBN's cold report/runtime initialization is not reliable when two CUDA
 * contexts enter Pipeline::initialize()+verify() concurrently in one DLL.
 * Serialize only that one-time per-work construction gate; steady execute()
 * calls on separate devices remain fully concurrent.
 */
/*
 * CGBN cold verification and a steady unchecked launch must not overlap:
 * the CGBN report/runtime has process-global first-use state even when the
 * CUDA contexts target different devices.  Cold work takes the exclusive
 * side; steady launches share the gate and therefore remain multi-GPU.
 */
std::shared_mutex pipeline_runtime_mutex;
std::mutex compaction_trace_mutex;
std::uint32_t configured_crt_context_limit() {
  const char *const text =
      std::getenv("GAPMINER_GPU_CRT_INFLIGHT_CONTEXTS");
  std::uint32_t inflight = 1u;
  if (text != nullptr && *text != '\0') {
    errno = 0;
    char *end = nullptr;
    const unsigned long parsed = std::strtoul(text, &end, 10);
    if (errno == 0 && end != text && *end == '\0' &&
        parsed >= 1ul && parsed <= 4ul) {
      inflight = static_cast<std::uint32_t>(parsed);
    }
  }
  const char *const nonce_text =
      std::getenv("GAPMINER_GPU_CRT_NONCE_LANES");
  std::uint32_t nonce_lanes = 1u;
  if (nonce_text != nullptr && *nonce_text != '\0') {
    errno = 0;
    char *end = nullptr;
    const unsigned long parsed = std::strtoul(nonce_text, &end, 10);
    if (errno == 0 && end != nonce_text && *end == '\0' &&
        parsed >= 1ul && parsed <= 32ul) {
      nonce_lanes = static_cast<std::uint32_t>(parsed);
    }
  }
  const std::uint64_t total =
      static_cast<std::uint64_t>(inflight) * nonce_lanes;
  return total <= 32u ? static_cast<std::uint32_t>(total) : 1u;
}

/*
 * Same-device overlap remains fail-closed by default.  The explicit CRT lane
 * count reopens it only for the bounded row scheduler which owns disjoint
 * authenticated batches and ordered publication.  This is intentionally not
 * applied to independent-mode contexts.  Earlier overlap qualification still
 * used the now-removed synchronous PACER GMP630 classifier, so that crash is
 * evidence for the old causal fingerprint rather than authority to forbid the
 * changed exact path forever.
 */
class NativeCudaDeviceContextLeases final {
 public:
  bool acquire(std::uint32_t device_index, std::uint32_t limit) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (device_index >= leased_.size())
      leased_.resize(static_cast<std::size_t>(device_index) + 1u, 0u);
    if (limit == 0u || leased_[device_index] >= limit)
      return false;
    ++leased_[device_index];
    return true;
  }

  void release(std::uint32_t device_index) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (device_index < leased_.size() && leased_[device_index] != 0u)
      --leased_[device_index];
  }

 private:
  std::mutex mutex_;
  std::vector<std::uint32_t> leased_;
};

NativeCudaDeviceContextLeases &native_cuda_device_context_leases() {
  static NativeCudaDeviceContextLeases *const leases =
      new NativeCudaDeviceContextLeases();
  return *leases;
}
/*
 * Each executor context owns its Pipeline and the Pipeline's
 * gmp630_prp_mutex protects that instance's buffers.  It does not serialize
 * the CGBN GMP630 classifier across two CRT contexts aimed at the same CUDA
 * device.
 *
 * RTX 3090 qualification strongly implicated same-device overlap: one
 * context was stable, two crashed before first publication, while the much
 * slower SHADOW=all path was stable.  No dump was available, so the exact
 * faulting instruction and root cause remain unproven.  The classifier gate
 * is consequently keyed by CUDA ordinal: it excludes concurrent synchronous
 * GMP630 classifications on one GPU, but never makes an RTX 3060 wait for an
 * RTX 3090.  Candidate mpz storage remains owned by the caller until the
 * guarded call (including event synchronization and D2H copy) has returned.
 *
 * The registry itself is process-global only to create stable per-device
 * mutexes.  CGBN's actual process-global cold state remains protected by
 * pipeline_runtime_mutex below every classifier acquisition.
 */
class CgbnClassifierDeviceLocks final {
 public:
  std::mutex &for_device(std::uint32_t device_index) {
    std::lock_guard<std::mutex> registry_lock(registry_mutex_);
    if (device_index >= locks_.size())
      locks_.resize(static_cast<std::size_t>(device_index) + 1u);
    if (!locks_[device_index])
      locks_[device_index].reset(new std::mutex());
    return *locks_[device_index];
  }

 private:
  std::mutex registry_mutex_;
  std::vector<std::unique_ptr<std::mutex>> locks_;
};

/*
 * Deliberately process-lifetime.  Executor contexts can be destroyed during
 * DLL teardown, where a C++ global destructor is an unsafe place to destroy
 * synchronization primitives which may still be referenced by CGBN cleanup.
 */
CgbnClassifierDeviceLocks &cgbn_classifier_device_locks() {
  static CgbnClassifierDeviceLocks *const locks =
      new CgbnClassifierDeviceLocks();
  return *locks;
}

std::mutex &gmp630_classifier_runtime_mutex_for_device(
    std::uint32_t device_index) {
  return cgbn_classifier_device_locks().for_device(device_index);
}

class CrtOutputCapacityExceeded final : public std::runtime_error {
 public:
  CrtOutputCapacityExceeded()
      : std::runtime_error(
            "CUDA CRT blocker stream exceeds the submitted budget") {}
};

/*
 * Experimental exact endpoint predicate for already-sieved GPU survivors.
 *
 * GMP 6.3.0's mpz_nextprime(q-2) starts by testing q.  Once q has survived
 * every prime in nextprime's own one-number sieve, that path and
 * mpz_probab_prime_p(q,25) both reach the same internal
 * mpz_millerrabin(q,25) predicate.  Our normal GPU depths cover the first
 * 1M/5M primes; requiring a last active prime >=500,000 conservatively covers
 * GMP 6.3.0's maximum calculated nextprime sieve limit (472,719 for a
 * 1,280-bit q).
 *
 * This is deliberately opt-in while the real RTX corpus is being compared.
 * Any other GMP build, operand geometry, or sieve coverage falls back to the
 * canonical constructor.  "all" shadow mode evaluates both predicates on
 * every anchor and is used by the differential gate, never by a speed run.
 */
enum class EndpointPredicateMode : std::uint32_t {
  kCanonical = 0u,
  kGmp630Sieved = 1u,
  kCudaGmp630 = 2u,
};

EndpointPredicateMode endpoint_predicate_mode() {
  static const EndpointPredicateMode mode = []() {
    const char *value =
        std::getenv("GAPMINER_ENDPOINT_PREDICATE");
    if (value != nullptr &&
        std::strcmp(value, "gmp630-sieved") == 0) {
      return EndpointPredicateMode::kGmp630Sieved;
    }
    if (value != nullptr &&
        std::strcmp(value, "cuda-gmp630") == 0) {
      return EndpointPredicateMode::kCudaGmp630;
    }
    return EndpointPredicateMode::kCanonical;
  }();
  return mode;
}

bool shadow_every_endpoint_predicate() {
  static const bool enabled = []() {
    const char *value =
        std::getenv("GAPMINER_ENDPOINT_SHADOW");
    return value != nullptr &&
           std::strcmp(value, "all") == 0;
  }();
  return enabled;
}

/*
 * A closed sparse provisional already has a GPU-resident bitmap certificate:
 * no base-2-positive integer occurs before compaction_minimum_gap inside its
 * fully observed selected run.  Every odd prime is base-2 positive, so the
 * external host's mandatory PoW::evaluate() can safely perform the sole
 * authoritative PRP/next-prime evaluation.  The plugin may emit extra
 * pseudoprime records, but it cannot suppress a valid Gapcoin candidate.
 *
 * Keep this opt-in until the real-engine consensus differential has covered
 * all storage buckets.  Open tails remain on the canonical plugin path.
 */
bool defer_closed_candidates_to_authoritative_pow() {
  static const bool enabled = []() {
    const char *value =
        std::getenv("GAPMINER_DEFER_CLOSED_POW");
    return value != nullptr && std::strcmp(value, "1") == 0;
  }();
  return enabled;
}

bool full_prime_graph_enabled() {
  const char *const value =
      std::getenv("GAPMINER_CRT_FULL_PRIME_GRAPH");
  return value != nullptr && std::strcmp(value, "1") == 0;
}

bool external_exact_prime_graph_oracle() {
  const char *const value =
      std::getenv("GAPMINER_CRT_FULL_PRIME_GRAPH_EXTERNAL_ORACLE");
  return value != nullptr && std::strcmp(value, "1") == 0;
}

std::uint32_t sparse_rank_fermat_window_bits() {
  const char *const value =
      std::getenv("GAPMINER_CRT_SPARSE_FERMAT_WINDOW_BITS");
  if (value == nullptr || *value == '\0')
    return 5u;

  char *end = nullptr;
  const unsigned long parsed = std::strtoul(value, &end, 10);
  if (end == value || end == nullptr || *end != '\0' ||
      (parsed != 4u && parsed != 5u)) {
    throw std::invalid_argument(
        "GAPMINER_CRT_SPARSE_FERMAT_WINDOW_BITS must be 4 or 5");
  }
  return static_cast<std::uint32_t>(parsed);
}

constexpr bool kPinnedGmp630Build =
#if __GNU_MP_VERSION == 6 && \
    __GNU_MP_VERSION_MINOR == 3 && \
    __GNU_MP_VERSION_PATCHLEVEL == 0 && \
    GMP_LIMB_BITS == 64 && \
    GMP_NAIL_BITS == 0
    true;
#else
    false;
#endif

std::atomic<std::uint64_t> endpoint_fast_predicate_calls{0u};
std::atomic<std::uint64_t> endpoint_canonical_shadow_calls{0u};
std::atomic<std::uint64_t> endpoint_predicate_mismatches{0u};
std::atomic<bool> endpoint_fast_predicate_disabled{false};
std::atomic<std::uint64_t> endpoint_cuda_batches{0u};
std::atomic<std::uint64_t> endpoint_cuda_candidates{0u};
std::atomic<std::uint64_t> endpoint_cuda_unknowns{0u};
std::atomic<std::uint64_t> endpoint_cuda_shadow_candidates{0u};
std::atomic<std::uint64_t> crt_gmp630_batches{0u};
std::atomic<std::uint64_t> crt_gmp630_candidates{0u};
std::atomic<std::uint64_t> crt_gmp630_probable{0u};
std::atomic<std::uint64_t> crt_gmp630_composites{0u};
std::atomic<std::uint64_t> crt_gmp630_unknowns{0u};
std::atomic<std::uint64_t> crt_gmp630_unsupported{0u};
std::atomic<std::uint64_t> crt_gmp630_shadow_candidates{0u};
std::atomic<std::uint64_t> crt_gmp630_mismatches{0u};
std::atomic<std::uint64_t> crt_gmp630_exact_decisions{0u};
std::atomic<std::uint64_t> crt_gmp630_raw_fallback_decisions{0u};
std::atomic<bool> crt_gmp630_disabled{false};

bool shadow_every_crt_gmp630_predicate() {
  static const bool enabled = []() {
    const char *value =
        std::getenv("GAPMINER_CRT_GMP630_SHADOW");
    return value != nullptr && std::strcmp(value, "all") == 0;
  }();
  return enabled;
}

bool pinned_gmp630_runtime() {
  static const bool matches =
      gmp_version != nullptr &&
      std::strcmp(gmp_version, "6.3.0") == 0;
  return matches;
}

std::uint64_t runtime_capabilities() {
  std::uint64_t capabilities = kCapabilities;
  const char *const legacy_capabilities =
      std::getenv("GAPMINER_CUDA_LEGACY_CAPABILITIES");
  if (legacy_capabilities != nullptr &&
      std::strcmp(legacy_capabilities, "1") == 0) {
    capabilities &= ~static_cast<std::uint64_t>(
        GM_GPU_CAP_CRT_FRONTIER_CANDIDATE_RESULTS |
        GM_GPU_CAP_CRT_CERTIFIED_ENDPOINT_PAIRS |
        GM_GPU_CAP_SEARCH_TARGET_Q48);
  }
  if (!kPinnedGmp630Build || !pinned_gmp630_runtime()) {
    capabilities &= ~static_cast<std::uint64_t>(
        GM_GPU_CAP_GPU_CRT_GMP630_PRP);
  }
  return capabilities;
}

bool canonical_gap_endpoint(
    mpz_srcptr candidate,
    mpz_t before,
    mpz_t endpoint) {
  mpz_sub_ui(before, candidate, 2u);
  mpz_nextprime(endpoint, before);
  return mpz_cmp(endpoint, candidate) == 0;
}

bool supports_gmp630_candidate_geometry(
    const Pipeline &pipeline,
    mpz_srcptr candidate) {
  if (!kPinnedGmp630Build ||
      !pinned_gmp630_runtime() ||
      endpoint_fast_predicate_disabled.load(
          std::memory_order_acquire) ||
      mpz_sgn(candidate) <= 0 ||
      mpz_even_p(candidate) ||
      mpz_cmp_ui(candidate, 310243u) <= 0) {
    return false;
  }
  const std::size_t bits = mpz_sizeinbase(candidate, 2);
  if (bits < 270u || bits > 1280u ||
      pipeline.active_sieve_primes == 0u ||
      pipeline.active_sieve_primes > pipeline.primes.size()) {
    return false;
  }
  return pipeline.gmp630_prime_prefix_verified &&
         pipeline.primes[
             pipeline.active_sieve_primes - 1u] >=
         500000u;
}

bool supports_gmp630_sieved_endpoint(
    const Pipeline &pipeline,
    mpz_srcptr candidate) {
  return endpoint_predicate_mode() ==
             EndpointPredicateMode::kGmp630Sieved &&
         supports_gmp630_candidate_geometry(
             pipeline, candidate);
}

bool supports_cuda_gmp630_endpoint(
    const Pipeline &pipeline,
    mpz_srcptr candidate) {
  return endpoint_predicate_mode() ==
             EndpointPredicateMode::kCudaGmp630 &&
         supports_gmp630_candidate_geometry(
             pipeline, candidate);
}

const char *endpoint_predicate_name() {
  switch (endpoint_predicate_mode()) {
    case EndpointPredicateMode::kGmp630Sieved:
      return "gmp630-sieved";
    case EndpointPredicateMode::kCudaGmp630:
      return "cuda-gmp630";
    default:
      return "canonical-nextprime";
  }
}

bool confirmed_gap_endpoint(
    const Pipeline &pipeline,
    mpz_srcptr candidate,
    mpz_t before,
    mpz_t endpoint) {
  if (!supports_gmp630_sieved_endpoint(
          pipeline, candidate)) {
    return canonical_gap_endpoint(
        candidate, before, endpoint);
  }

  /*
   * Retain GMP's public wrapper here until the batched CGBN endpoint path is
   * validated.  Calling the exported mpz_millerrabin() directly is
   * boolean-equivalent under this guard, but the RTX A/B/B/A throughput gate
   * did not demonstrate a speed gain and therefore rejected that micro-path.
   */
  const bool fast =
      mpz_probab_prime_p(candidate, 25) != 0;
  const std::uint64_t call =
      endpoint_fast_predicate_calls.fetch_add(
          1u, std::memory_order_relaxed) +
      1u;
  const bool shadow =
      shadow_every_endpoint_predicate() ||
      call == 1u ||
      (call & 0xffffu) == 0u;
  if (!shadow)
    return fast;

  endpoint_canonical_shadow_calls.fetch_add(
      1u, std::memory_order_relaxed);
  const bool canonical = canonical_gap_endpoint(
      candidate, before, endpoint);
  if (canonical != fast) {
    endpoint_predicate_mismatches.fetch_add(
        1u, std::memory_order_relaxed);
    endpoint_fast_predicate_disabled.store(
        true, std::memory_order_release);
    /*
     * Return the canonical answer immediately.  The opt-in remains disabled
     * for all subsequent candidates in this process.
     */
    return canonical;
  }
  return fast;
}

/*
 * Share the host GMP budget across every GPU context while reserving one
 * logical processor for orchestration and display.  This avoids 2H workers
 * on a two-GPU machine without hard-coding a CPU model or GPU count.
 */
class CompactionWorkerBudget {
 public:
  CompactionWorkerBudget() {
    const unsigned reported = std::thread::hardware_concurrency();
    logical_processors_ =
        reported == 0u ? 1u : reported;
    capacity_ =
        logical_processors_ > 2u
            ? logical_processors_ - 1u
            : logical_processors_;
    const char *override_text =
        std::getenv("GAPMINER_COMPACTION_WORKERS");
    if (override_text != nullptr && override_text[0] != '\0') {
      char *end = nullptr;
      errno = 0;
      const unsigned long long parsed =
          std::strtoull(override_text, &end, 10);
      if (errno == 0 &&
          end != override_text &&
          *end == '\0' &&
          parsed >= 1u &&
          parsed <= logical_processors_) {
        capacity_ = static_cast<std::size_t>(parsed);
        override_applied_ = true;
      } else {
        override_invalid_ = true;
      }
    }
    available_ = capacity_;
  }

  std::size_t acquire(
      std::size_t requested,
      const std::atomic<std::uint64_t> *cancel_generation,
      std::uint64_t generation) {
    const auto cancelled = [&]() {
      return cancel_generation != nullptr &&
             cancel_generation->load(
                 std::memory_order_acquire) == generation;
    };
    std::unique_lock<std::mutex> lock(mutex_);
    ready_.wait(lock, [&]() {
      return available_ != 0u || cancelled();
    });
    if (cancelled())
      return 0u;
    const std::size_t granted =
        std::min(requested, available_);
    available_ -= granted;
    return granted;
  }

  void release(std::size_t count) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      available_ += count;
    }
    ready_.notify_all();
  }

  void notify_cancellation() {
    ready_.notify_all();
  }

  std::size_t capacity() const { return capacity_; }
  std::size_t logical_processors() const {
    return logical_processors_;
  }
  bool override_applied() const { return override_applied_; }
  bool override_invalid() const { return override_invalid_; }

 private:
  std::mutex mutex_;
  std::condition_variable ready_;
  std::size_t logical_processors_ = 1u;
  std::size_t capacity_ = 1u;
  std::size_t available_ = 1u;
  bool override_applied_ = false;
  bool override_invalid_ = false;
};

CompactionWorkerBudget compaction_worker_budget;

class CompactionWorkerLease {
 public:
  CompactionWorkerLease(
      std::size_t requested,
      const std::atomic<std::uint64_t> *cancel_generation,
      std::uint64_t generation)
      : count_(compaction_worker_budget.acquire(
            requested, cancel_generation, generation)) {}
  ~CompactionWorkerLease() {
    if (count_ != 0u)
      compaction_worker_budget.release(count_);
  }
  CompactionWorkerLease(const CompactionWorkerLease &) = delete;
  CompactionWorkerLease &operator=(
      const CompactionWorkerLease &) = delete;
  std::size_t count() const { return count_; }

 private:
  std::size_t count_;
};

struct CompactionPoolRunStats {
  std::size_t pool_tasks = 0u;
  std::uint64_t dispatch_microseconds = 0u;
  std::uint64_t wait_microseconds = 0u;
};

/*
 * Persistent process-global background workers for host GMP compaction.
 *
 * CompactionWorkerBudget continues to account for every participant across
 * all GPU contexts.  The submitting thread remains one of those participants;
 * this pool supplies only the granted count minus that caller.  A submitted
 * worker function is therefore identical to the former per-batch thread
 * function and retains its existing atomic work cursor and cancellation test.
 */
class PersistentCompactionWorkerPool {
 public:
  PersistentCompactionWorkerPool() = default;

  PersistentCompactionWorkerPool(
      const PersistentCompactionWorkerPool &) = delete;
  PersistentCompactionWorkerPool &operator=(
      const PersistentCompactionWorkerPool &) = delete;

  CompactionPoolRunStats run(
      std::size_t granted_workers,
      const std::function<void()> &function) {
    CompactionPoolRunStats stats;
    if (granted_workers <= 1u) {
      function();
      return stats;
    }

    const auto dispatch_started =
        std::chrono::steady_clock::now();
    std::shared_ptr<Job> job(new Job(function));
    std::size_t scheduled = 0u;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      stopped_.wait(lock, [&]() { return !stopping_; });
      ensure_started_locked();
      scheduled = std::min<std::size_t>(
          granted_workers - 1u, workers_.size());
      job->remaining.store(
          scheduled, std::memory_order_release);
      std::size_t enqueued = 0u;
      try {
        for (; enqueued < scheduled; ++enqueued) {
          queue_.push_back(job);
        }
      } catch (...) {
        const std::size_t unscheduled =
            scheduled - enqueued;
        if (unscheduled != 0u) {
          job->remaining.fetch_sub(
              unscheduled, std::memory_order_acq_rel);
        }
        job->record_failure(std::current_exception());
      }
      scheduled = enqueued;
    }
    ready_.notify_all();
    stats.pool_tasks = scheduled;
    stats.dispatch_microseconds =
        elapsed_microseconds(dispatch_started);

    try {
      function();
    } catch (...) {
      job->record_failure(std::current_exception());
    }

    const auto wait_started =
        std::chrono::steady_clock::now();
    job->wait();
    stats.wait_microseconds =
        elapsed_microseconds(wait_started);
    job->rethrow_failure();
    return stats;
  }

  void shutdown() noexcept {
    std::vector<std::thread> workers;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      if (stopping_) {
        stopped_.wait(lock, [&]() { return !stopping_; });
        return;
      }
      if (workers_.empty())
        return;
      stopping_ = true;
      workers.swap(workers_);
    }
    ready_.notify_all();
    for (std::thread &worker : workers) {
      if (worker.joinable())
        worker.join();
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stopping_ = false;
    }
    stopped_.notify_all();
  }

 private:
  struct Job {
    explicit Job(const std::function<void()> &submitted)
        : function(submitted) {}

    void record_failure(std::exception_ptr failure) noexcept {
      if (failure == nullptr)
        return;
      std::lock_guard<std::mutex> lock(failure_mutex);
      if (first_failure == nullptr)
        first_failure = failure;
    }

    void complete() noexcept {
      if (remaining.fetch_sub(
              1u, std::memory_order_acq_rel) == 1u) {
        std::lock_guard<std::mutex> lock(completion_mutex);
        completed.notify_all();
      }
    }

    void wait() {
      std::unique_lock<std::mutex> lock(completion_mutex);
      completed.wait(lock, [&]() {
        return remaining.load(
                   std::memory_order_acquire) == 0u;
      });
    }

    void rethrow_failure() {
      std::exception_ptr failure;
      {
        std::lock_guard<std::mutex> lock(failure_mutex);
        failure = first_failure;
      }
      if (failure != nullptr)
        std::rethrow_exception(failure);
    }

    std::function<void()> function;
    std::atomic<std::size_t> remaining{0u};
    std::mutex completion_mutex;
    std::condition_variable completed;
    std::mutex failure_mutex;
    std::exception_ptr first_failure;
  };

  static std::uint64_t elapsed_microseconds(
      std::chrono::steady_clock::time_point started) {
    const auto elapsed =
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - started).count();
    return elapsed <= 0
               ? 0u
               : static_cast<std::uint64_t>(elapsed);
  }

  void ensure_started_locked() {
    const std::size_t wanted =
        compaction_worker_budget.capacity() > 1u
            ? compaction_worker_budget.capacity() - 1u
            : 0u;
    if (workers_.size() >= wanted)
      return;
    workers_.reserve(wanted);
    while (workers_.size() < wanted) {
      try {
        workers_.emplace_back(
            &PersistentCompactionWorkerPool::worker_loop, this);
      } catch (const std::system_error &) {
        /*
         * Match the former per-batch behavior: retain workers already
         * created and let the caller/available pool threads drain the shared
         * work cursor rather than failing a mining round.
         */
        break;
      }
    }
  }

  void worker_loop() noexcept {
    for (;;) {
      std::shared_ptr<Job> job;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        ready_.wait(lock, [&]() {
          return stopping_ || !queue_.empty();
        });
        if (queue_.empty()) {
          if (stopping_)
            return;
          continue;
        }
        job = queue_.front();
        queue_.pop_front();
      }
      try {
        job->function();
      } catch (...) {
        job->record_failure(std::current_exception());
      }
      job->complete();
    }
  }

  std::mutex mutex_;
  std::condition_variable ready_;
  std::condition_variable stopped_;
  std::deque<std::shared_ptr<Job>> queue_;
  std::vector<std::thread> workers_;
  bool stopping_ = false;
};

/*
 * Deliberately process-lifetime: joining from a C++ global destructor can
 * deadlock under the Windows loader lock.  The last successfully destroyed
 * executor context performs the real shutdown/join before DLL detach.  The
 * ABI requires callers to destroy their contexts before unloading the DLL.
 */
PersistentCompactionWorkerPool &compaction_worker_pool() {
  static PersistentCompactionWorkerPool *const pool =
      new PersistentCompactionWorkerPool();
  return *pool;
}

std::atomic<std::size_t> live_executor_contexts{0u};

enum ContextLifecycle : std::uint32_t {
  kContextIdle = 0u,
  kContextRunning = 1u,
  kContextClosing = 2u
};

struct MpzValue {
  MpzValue() { mpz_init(value); }
  ~MpzValue() { mpz_clear(value); }
  MpzValue(const MpzValue &) = delete;
  MpzValue &operator=(const MpzValue &) = delete;
  mpz_t value;
};

/*
 * One independent GMP workspace per persistent pool thread and per submitting
 * caller thread.  Values are never shared between threads; base and step are
 * refreshed for each job while the limb allocations remain reusable.
 */
struct CompactionGmpScratch {
  MpzValue base;
  MpzValue step;
  MpzValue hazard;
  MpzValue delta;
  MpzValue anchor;
  MpzValue before;
  MpzValue endpoint;

  CompactionGmpScratch() {
    // Leave headroom for next-prime endpoints beyond the largest ABI
    // candidate. GMP retains these limb allocations across jobs.
    constexpr mp_bitcnt_t scratch_bits =
        static_cast<mp_bitcnt_t>(
            (GM_GPU_V2_MAX_CANDIDATE_WORDS + 2u) * 32u);
    mpz_realloc2(base.value, scratch_bits);
    mpz_realloc2(step.value, scratch_bits);
    mpz_realloc2(hazard.value, scratch_bits);
    mpz_realloc2(delta.value, scratch_bits);
    mpz_realloc2(anchor.value, scratch_bits);
    mpz_realloc2(before.value, scratch_bits);
    mpz_realloc2(endpoint.value, scratch_bits);
  }
};

CompactionGmpScratch &compaction_gmp_scratch() {
  thread_local CompactionGmpScratch scratch;
  return scratch;
}

__global__ void architecture_probe_kernel(
    std::uint32_t *value) {
  if (blockIdx.x == 0u && threadIdx.x == 0u)
    *value = 0x52354355u;
}

bool device_supported_by_this_build(
    const cudaDeviceProp &properties) {
  return gapminer_cuda_architecture::
      build_supports_architecture(
          properties.major, properties.minor);
}

cudaError_t probe_device_code_image(
    std::uint32_t device_index) {
  cudaError_t status =
      cudaSetDevice(static_cast<int>(device_index));
  if (status != cudaSuccess)
    return status;

  cudaStream_t stream = nullptr;
  std::uint32_t *device_value = nullptr;
  std::uint32_t host_value = 0u;
  status = cudaStreamCreateWithFlags(
      &stream, cudaStreamNonBlocking);
  if (status != cudaSuccess)
    return status;

  status = cudaMalloc(
      reinterpret_cast<void **>(&device_value),
      sizeof(*device_value));
  if (status == cudaSuccess) {
    architecture_probe_kernel<<<1, 1, 0, stream>>>(
        device_value);
    status = cudaGetLastError();
  }
  if (status == cudaSuccess) {
    status = cudaMemcpyAsync(
        &host_value,
        device_value,
        sizeof(host_value),
        cudaMemcpyDeviceToHost,
        stream);
  }
  if (status == cudaSuccess)
    status = cudaStreamSynchronize(stream);

  const cudaError_t free_status =
      device_value == nullptr
          ? cudaSuccess
          : cudaFree(device_value);
  const cudaError_t stream_status =
      cudaStreamDestroy(stream);
  if (status == cudaSuccess)
    status = free_status;
  if (status == cudaSuccess)
    status = stream_status;
  if (status == cudaSuccess &&
      host_value != 0x52354355u)
    return cudaErrorUnknown;
  return status;
}

template <typename T>
void initialize_abi(T *value) {
  std::memset(value, 0, sizeof(*value));
  value->struct_size = sizeof(*value);
  value->abi_version = GM_GPU_ABI_V2;
}

template <typename T>
bool has_abi_header(const T *value) {
  return value != nullptr &&
         value->struct_size >= sizeof(*value) &&
         value->abi_version == GM_GPU_ABI_V2;
}

bool canonical_words(const gm_gpu_words_v2 &value,
                     std::uint32_t maximum_words,
                     bool allow_zero_words) {
  if (!has_abi_header(&value) ||
      value.reserved0 != 0u ||
      value.word_count > maximum_words)
    return false;
  if (value.word_count == 0u)
    return allow_zero_words;
  if (value.word_count > 1u &&
      value.words_le[value.word_count - 1u] == 0u)
    return false;
  for (std::uint32_t index = value.word_count;
       index < GM_GPU_V2_MAX_CANDIDATE_WORDS;
       ++index) {
    if (value.words_le[index] != 0u)
      return false;
  }
  return true;
}

void import_words(mpz_t destination,
                  const gm_gpu_words_v2 &source) {
  mpz_import(destination,
             source.word_count,
             -1,
             sizeof(std::uint32_t),
             0,
             0,
             source.words_le);
}

void import_hash(mpz_t destination,
                 const gm_gpu_work_id_v2 &work) {
  mpz_import(destination,
             GM_GPU_V2_HEADER_HASH_WORDS,
             -1,
             sizeof(std::uint32_t),
             0,
             0,
             work.header_hash_words_le);
}

void export_words(gm_gpu_words_v2 *destination,
                  mpz_srcptr source,
                  std::uint32_t maximum_words,
                  const char *name) {
  if (mpz_sgn(source) < 0)
    throw std::runtime_error(std::string(name) + " is negative");
  const std::size_t required_words =
      mpz_sgn(source) == 0
          ? 1u
          : (mpz_sizeinbase(source, 2) + 31u) / 32u;
  if (required_words > maximum_words)
    throw std::runtime_error(
        std::string(name) + " exceeds the ABI word capacity");
  initialize_abi(destination);
  std::size_t written = 0u;
  mpz_export(destination->words_le,
             &written,
             -1,
             sizeof(std::uint32_t),
             0,
             0,
             source);
  destination->word_count =
      written == 0u ? 1u : static_cast<std::uint32_t>(written);
}

bool all_zero_after_header(
    const gm_gpu_crt_geometry_v2 &geometry) {
  const unsigned char *begin =
      reinterpret_cast<const unsigned char *>(&geometry) +
      offsetof(gm_gpu_crt_geometry_v2, generation);
  const std::size_t size =
      sizeof(geometry) -
      offsetof(gm_gpu_crt_geometry_v2, generation);
  for (std::size_t index = 0u; index < size; ++index) {
    if (begin[index] != 0u)
      return false;
  }
  return true;
}

bool all_zero_u64(const std::uint64_t *values,
                  std::size_t count) {
  for (std::size_t index = 0u; index < count; ++index) {
    if (values[index] != 0u)
      return false;
  }
  return true;
}

bool same_work(const gm_gpu_work_id_v2 &left,
               const gm_gpu_work_id_v2 &right) {
  return left.generation == right.generation &&
         left.device_index == right.device_index &&
         left.mode == right.mode &&
         left.shift == right.shift &&
         left.nonce == right.nonce &&
         left.exact_target == right.exact_target &&
         left.work_flags == right.work_flags &&
         std::memcmp(left.header_hash_words_le,
                     right.header_hash_words_le,
                     sizeof(left.header_hash_words_le)) == 0;
}

std::string hash_hex(const gm_gpu_work_id_v2 &work) {
  MpzValue hash;
  import_hash(hash.value, work);
  const std::size_t characters =
      mpz_sizeinbase(hash.value, 16) + 2u;
  std::vector<char> text(characters, '\0');
  mpz_get_str(text.data(), 16, hash.value);
  return std::string(text.data());
}

std::uint32_t words_to_u32(
    const gm_gpu_words_v2 &value,
    const char *name) {
  if (!canonical_words(value, 1u, false))
    throw std::invalid_argument(
        std::string(name) + " does not fit uint32");
  if (value.words_le[0] == 0u)
    throw std::invalid_argument(
        std::string(name) + " must be positive");
  return value.words_le[0];
}

std::uint64_t export_u64_exact(mpz_srcptr value, const char *name) {
  if (mpz_sgn(value) < 0 || mpz_sizeinbase(value, 2) > 64u)
    throw std::invalid_argument(std::string(name) + " does not fit uint64");
  std::uint64_t result = 0u;
  std::size_t written = 0u;
  mpz_export(&result, &written, -1, sizeof(result), 0, 0, value);
  return result;
}

struct ExecutorContext {
  explicit ExecutorContext(std::uint32_t selected_device)
      : device_index(selected_device) {
    initialize_abi(&counters);
  }

  std::uint32_t device_index;
  bool owns_device_context_lease = false;
  std::uint32_t mode = GM_GPU_MODE_INDEPENDENT;
  std::uint64_t negotiated_capabilities = 0u;
  std::mutex mutex;
  std::atomic<std::uint32_t> lifecycle{kContextIdle};
  std::atomic<std::uint64_t> cancel_generation{0u};
  std::uint64_t cancelled_generation = 0u;
  std::uint64_t last_round_id = 0u;
  std::uint64_t search_target_q48 = 0u;
  std::uint64_t next_hazard_origin = 0u;
  std::uint32_t identity_window_size = 0u;
  bool has_identity = false;
  bool has_work = false;
  bool has_executing_job = false;
  bool has_queued_job = false;
  gm_gpu_work_id_v2 work{};
  gm_gpu_job_v2 executing_job{};
  gm_gpu_job_v2 queued_job{};
  std::unique_ptr<Pipeline> pipeline;
  /*
   * A Gapcoin target change can move the active CRT scan width by only a
   * handful of positions.  Reconstructing the million-prime CUDA pipeline
   * for every such width costs about one second on Ampere, while an exact
   * base rebind costs less than one millisecond.  Keep a small, bounded set
   * of already-certified shapes so a recurring width reuses its allocations,
   * kernels and cold-start oracle instead of stalling the device again.
   */
  std::vector<std::unique_ptr<Pipeline>> crt_pipeline_cache;
  std::deque<gm_gpu_result_v2> results;
  gm_gpu_counters_v2 counters{};
  std::string last_error;
};

constexpr std::size_t kMaximumCachedCrtPipelineShapes = 8u;

class JobRunningReset {
 public:
  explicit JobRunningReset(
      std::atomic<std::uint32_t> *lifecycle)
      : lifecycle_(lifecycle) {}

  ~JobRunningReset() {
    lifecycle_->store(
        kContextIdle, std::memory_order_release);
  }

  JobRunningReset(const JobRunningReset &) = delete;
  JobRunningReset &operator=(const JobRunningReset &) = delete;

 private:
  std::atomic<std::uint32_t> *lifecycle_;
};

bool cancellable(const gm_gpu_job_v2 &job) {
  return (job.dispatch_flags & GM_GPU_JOB_CANCELLABLE) != 0u;
}

bool is_crt_row_batch(const gm_gpu_job_v2 &job) {
  return (job.crt_geometry.geometry_flags &
          GM_GPU_CRT_GEOMETRY_ROW_BATCH) != 0u;
}

std::uint32_t crt_row_count(const gm_gpu_job_v2 &job) {
  if (!is_crt_row_batch(job))
    return 1u;
  return GM_GPU_CRT_GEOMETRY_DECODE_ROW_COUNT(
      job.crt_geometry.geometry_flags);
}

std::uint32_t hazards_for_device(std::uint32_t device_index) {
  cudaDeviceProp properties{};
  const cudaError_t status =
      cudaGetDeviceProperties(&properties,
                              static_cast<int>(device_index));
  if (status != cudaSuccess)
    throw std::runtime_error(cuda_error_description(status));
  /*
   * These are the independently measured handoff starting points:
   * 128 rows on the 28-SM RTX 3060 and 256 on the 82-SM RTX 3090.
   * Production autotuning may replace them, but the default is already
   * architecture-scaled rather than hard-coded for one card.
   */
  return properties.multiProcessorCount >= 60 ? 256u : 128u;
}

std::uint32_t sieve_depth_for_shift(std::uint32_t shift) {
  /*
   * The handoff's physical sweeps selected about one million primes through
   * 768-bit candidates and five million for the 1280-bit path.  These are
   * only safe seeds; the future device profile will tune and cache them.
   */
  const std::uint32_t default_depth =
      shift > 768u ? 5000000u : 1000000u;
  const char *value =
      std::getenv("GAPMINER_CRT_SIEVE_PRIMES");
  // Explicit fallback for GPUs not selected by Horizon's per-UUID override.
  // Existing targeted values retain priority. Resolve before allocation and
  // apply the same numeric/domain validation; never change a live table size.
  if (value == nullptr || *value == '\0')
    value = std::getenv("GAPMINER_CRT_SIEVE_DEFAULT_PRIMES");
  if (value == nullptr || *value == '\0')
    return default_depth;

  for (const char *digit = value; *digit != '\0'; ++digit) {
    if (*digit < '0' || *digit > '9') {
      throw std::invalid_argument(
          "GAPMINER_CRT_SIEVE_PRIMES must be an unsigned decimal integer");
    }
  }
  errno = 0;
  char *end = nullptr;
  const unsigned long parsed = std::strtoul(value, &end, 10);
  if (errno == ERANGE || end == value || end == nullptr || *end != '\0' ||
      parsed < kCrtPrimeCount || parsed > kMaximumSievePrimes) {
    throw std::invalid_argument(
        "GAPMINER_CRT_SIEVE_PRIMES must be between 14 and 50000000");
  }
  return static_cast<std::uint32_t>(parsed);
}

bool crt_frontier_candidates_requested(
    const gm_gpu_job_v2 &job) {
  return (job.dispatch_flags &
          GM_GPU_JOB_ACCEPT_CRT_FRONTIER_CANDIDATES) != 0u;
}

bool crt_certified_endpoint_pairs_requested(
    const gm_gpu_job_v2 &job) {
  return (job.dispatch_flags &
          GM_GPU_JOB_ACCEPT_CRT_CERTIFIED_ENDPOINT_PAIRS) != 0u;
}

bool crt_anchored_endpoint_fallback_requested(
    const gm_gpu_job_v2 &job) {
  if (!crt_certified_endpoint_pairs_requested(job))
    return false;
  const char *const value =
      std::getenv("GAPMINER_GPU_CRT_ANCHORED_ENDPOINT_FALLBACK");
  return value != nullptr && std::strcmp(value, "1") == 0;
}

bool crt_single_anchor_dynamic_tail_requested(
    const gm_gpu_job_v2 &job) {
  if (!crt_anchored_endpoint_fallback_requested(job))
    return false;
  const char *const value =
      std::getenv("GAPMINER_CRT_SINGLE_ANCHOR_DYNAMIC_TAIL");
  return value != nullptr && std::strcmp(value, "1") == 0;
}

std::uint32_t cgbn_tpi_for_job(
    const gm_gpu_job_v2 &job) {
  /*
   * Select from the authenticated work domain, not from a nominal shift
   * label.  Every candidate owned by this work is strictly below
   * (hash + 1) << shift.  The inclusive maximum below that boundary gives
   * the exact bit width that every cached/rebound pipeline must support.
   */
  if (job.work.shift < 14u ||
      job.work.shift > GM_GPU_V2_MAX_SHIFT_BITS) {
    throw std::invalid_argument("invalid shift for CGBN precision");
  }
  MpzValue domain_maximum;
  import_hash(domain_maximum.value, job.work);
  mpz_add_ui(domain_maximum.value, domain_maximum.value, 1u);
  mpz_mul_2exp(
      domain_maximum.value,
      domain_maximum.value,
      job.work.shift);
  mpz_sub_ui(domain_maximum.value, domain_maximum.value, 1u);
  const std::uint32_t actual_bits =
      static_cast<std::uint32_t>(
          mpz_sizeinbase(domain_maximum.value, 2));
  const std::uint32_t bucket =
      gapminer::cuda::cgbn_precision_bits_for_candidate_bits(actual_bits);
  if (bucket == 0u)
    throw std::invalid_argument(
        "authenticated work domain has no CGBN precision tier");
  /*
   * The production sparse CRT rank queue is currently instantiated and
   * differentially qualified at TPI=8.  Selecting the otherwise faster
   * full-width TPI=4 path here makes Pipeline::execute reject the sparse
   * lowering before the first row is processed.  Keep the historical sparse
   * arithmetic contract until a dedicated TPI=4 sparse kernel wins an E2E
   * comparison against it.
   */
  const char *const sparse_rank_queue =
      std::getenv("GAPMINER_CRT_SPARSE_RANK_QUEUE");
  const char *const sparse_tpi4 =
      std::getenv("GAPMINER_CRT_SPARSE_TPI4");
  const char *const device_wavefront =
      std::getenv("GAPMINER_CRT_DEVICE_WAVEFRONT");
  if (sparse_tpi4 != nullptr &&
      std::strcmp(sparse_tpi4, "0") != 0 &&
      std::strcmp(sparse_tpi4, "1") != 0) {
    throw std::invalid_argument(
        "GAPMINER_CRT_SPARSE_TPI4 must be exactly 0 or 1");
  }
  /*
   * Engine selection precedes legacy sparse tuning.  Horizon releases may
   * inject their qualified sparse defaults into the child environment; an
   * explicit row-wavefront request is a different engine and must retain its
   * qualified 768/TPI8 shape regardless of those dormant values.
   */
  if (job.work.mode == GM_GPU_MODE_CRT &&
      device_wavefront != nullptr &&
      std::strcmp(device_wavefront, "1") == 0) {
    return 8u;
  }
  if (job.work.mode == GM_GPU_MODE_CRT &&
      sparse_rank_queue != nullptr &&
      std::strcmp(sparse_rank_queue, "1") == 0) {
    return sparse_tpi4 != nullptr &&
            std::strcmp(sparse_tpi4, "1") == 0
        ? 4u
        : 8u;
  }
  /*
   * The row-wavefront lowering is a distinct row engine from the sparse
   * queue, but the WIZZ S512-only binary deliberately contains only the
   * qualified 768/TPI8 Fermat specialization.  Select that physical shape
   * from the requested engine rather than accidentally falling through to
   * the generic full-width TPI4 policy.
   */
  /*
   * TPI=4 won the measured full-width 512/768/1280 paths.  A partial bucket
   * above 512 bits must retain TPI=8 because the fixed-base setup
   * explicitly rejects the TPI=4 partial-width case.
   */
  return bucket <= 512u || actual_bits == bucket ? 4u : 8u;
}

bool has_job_header(const gm_gpu_job_v2 *job) {
  return gapminer::gpu::plugin::v2::gpu_job_header_compatible(job);
}

std::uint64_t effective_search_target_q48(
    const gm_gpu_job_v2 &job) {
  if (!has_job_header(&job))
    throw std::invalid_argument("GPU job header is incompatible");
  return gapminer::gpu::plugin::v2::gpu_job_search_target_q48(job);
}

void validate_independent_job(
    const ExecutorContext &context,
    const gm_gpu_job_v2 &job) {
  const std::uint64_t search_target_q48 =
      effective_search_target_q48(job);
  if (!has_job_header(&job) ||
      !has_abi_header(&job.work) ||
      job.work.generation == 0u ||
      job.work.mode != GM_GPU_MODE_INDEPENDENT ||
      job.work.device_index != context.device_index ||
      job.work.shift < 14u ||
      job.work.shift > GM_GPU_V2_MAX_SHIFT_BITS ||
      job.work.exact_target == 0u || search_target_q48 == 0u ||
      (job.struct_size >= sizeof(gm_gpu_job_v2) &&
       job.search_target_q48 != 0u &&
       (context.negotiated_capabilities &
        GM_GPU_CAP_SEARCH_TARGET_Q48) == 0u) ||
      (job.work.header_hash_words_le[7] & UINT32_C(0x80000000)) == 0u ||
      job.work.work_flags != 0u ||
      job.work.reserved0 != 0u ||
      job.client_round_id == 0u ||
      job.requested_candidate_budget == 0u) {
    throw std::invalid_argument(
        "invalid independent CUDA job identity");
  }
  const std::uint32_t known_flags =
      GM_GPU_JOB_CANCELLABLE;
  if ((job.dispatch_flags & ~known_flags) != 0u)
    throw std::invalid_argument(
        "independent CUDA job has unknown flags");
  if (!canonical_words(job.base,
                       GM_GPU_V2_MAX_CANDIDATE_WORDS,
                       false) ||
      !canonical_words(job.step,
                       GM_GPU_V2_MAX_CANDIDATE_WORDS,
                       false) ||
      !canonical_words(job.canonical_adder,
                       GM_GPU_V2_MAX_ADDER_WORDS,
                       false) ||
      !has_abi_header(&job.crt_geometry) ||
      !all_zero_after_header(job.crt_geometry)) {
    throw std::invalid_argument(
        "independent CUDA job has invalid integer geometry");
  }

  MpzValue hash;
  MpzValue shifted_hash;
  MpzValue base;
  MpzValue adder;
  MpzValue expected_base;
  import_hash(hash.value, job.work);
  mpz_mul_2exp(
      shifted_hash.value,
      hash.value,
      job.work.shift);
  import_words(base.value, job.base);
  import_words(adder.value, job.canonical_adder);
  mpz_add(
      expected_base.value,
      shifted_hash.value,
      adder.value);
  const bool valid =
      mpz_cmp(base.value, expected_base.value) == 0 &&
      mpz_sizeinbase(adder.value, 2) <= job.work.shift;
  /*
   * Pipeline v1 begins at H<<shift and advances with hazard*step.  Supporting
   * a non-zero first adder requires recomputing the cached base residues;
   * fail closed until that path is implemented rather than mine the wrong
   * progression.
   */
  const bool supported_origin = mpz_sgn(adder.value) == 0;
  if (!valid)
    throw std::invalid_argument(
        "independent CUDA job violates base=hash<<shift+adder");
  if (!supported_origin)
    throw std::invalid_argument(
        "CUDA executor v1 requires canonical_adder zero");
}

/*
 * The host has already derived this geometry from ChineseSet and validates it
 * again while consuming the result stream.  The executor repeats every
 * arithmetic relation before using it as CUDA input: a malformed CRT job must
 * fail closed rather than be silently interpreted as an independent window.
 */
void validate_crt_job(const ExecutorContext &context,
                      const gm_gpu_job_v2 &job) {
  const std::uint64_t search_target_q48 =
      effective_search_target_q48(job);
  const std::uint32_t known_flags =
      GM_GPU_JOB_REQUIRE_COMPLETE_BLOCKER_STREAM |
      GM_GPU_JOB_CANCELLABLE |
      GM_GPU_JOB_ACCEPT_GMP630_PRP_BLOCKERS |
      GM_GPU_JOB_ACCEPT_COMPACT_CRT_OBSERVATIONS |
      GM_GPU_JOB_ACCEPT_CRT_EMPTY_ROW_DECISIONS |
      GM_GPU_JOB_ACCEPT_CRT_FRONTIER_CANDIDATES |
      GM_GPU_JOB_ACCEPT_CRT_CERTIFIED_ENDPOINT_PAIRS;
  const bool compact_observations =
      (job.dispatch_flags &
       GM_GPU_JOB_ACCEPT_COMPACT_CRT_OBSERVATIONS) != 0u;
  const bool gmp630_observations =
      (job.dispatch_flags &
       GM_GPU_JOB_ACCEPT_GMP630_PRP_BLOCKERS) != 0u;
  const bool empty_row_decisions =
      (job.dispatch_flags &
       GM_GPU_JOB_ACCEPT_CRT_EMPTY_ROW_DECISIONS) != 0u;
  const bool frontier_candidates =
      crt_frontier_candidates_requested(job);
  const bool certified_endpoint_pairs =
      crt_certified_endpoint_pairs_requested(job);
  const unsigned negotiated_formats =
      (compact_observations ? 1u : 0u) +
      (gmp630_observations ? 1u : 0u) +
      (empty_row_decisions ? 1u : 0u) +
      (frontier_candidates ? 1u : 0u) +
      (certified_endpoint_pairs ? 1u : 0u);
  const bool row_batch = is_crt_row_batch(job);
  if(mithril_minimal_witness_owners() && (!empty_row_decisions ||
      !row_batch || negotiated_formats!=1u || job.work.shift!=512u ||
      job.work.mode!=GM_GPU_MODE_CRT))
    throw std::runtime_error("X039 is opt-in S512 CRT empty-row decisions only");
  if (!has_job_header(&job) ||
      !has_abi_header(&job.work) ||
      job.work.generation == 0u ||
      job.work.mode != GM_GPU_MODE_CRT ||
      job.work.device_index != context.device_index ||
      job.work.shift < 14u ||
      job.work.shift > GM_GPU_V2_MAX_SHIFT_BITS ||
      job.work.exact_target == 0u || search_target_q48 == 0u ||
      (job.struct_size >= sizeof(gm_gpu_job_v2) &&
       job.search_target_q48 != 0u &&
       (context.negotiated_capabilities &
        GM_GPU_CAP_SEARCH_TARGET_Q48) == 0u) ||
      (job.work.header_hash_words_le[7] & UINT32_C(0x80000000)) == 0u ||
      job.work.work_flags != 0u ||
      job.work.reserved0 != 0u ||
      job.client_round_id == 0u ||
      job.requested_candidate_budget == 0u ||
      (job.dispatch_flags & ~known_flags) != 0u ||
      (job.dispatch_flags &
       GM_GPU_JOB_REQUIRE_COMPLETE_BLOCKER_STREAM) == 0u ||
      (((job.dispatch_flags &
         GM_GPU_JOB_ACCEPT_GMP630_PRP_BLOCKERS) != 0u) &&
       (context.negotiated_capabilities &
         GM_GPU_CAP_GPU_CRT_GMP630_PRP) == 0u) ||
      (compact_observations &&
       ((context.negotiated_capabilities &
         GM_GPU_CAP_GPU_CRT_COMPACT_OBSERVATIONS) == 0u ||
        gmp630_observations)) ||
      (empty_row_decisions &&
       ((context.negotiated_capabilities &
         GM_GPU_CAP_GPU_CRT_EMPTY_ROW_DECISIONS) == 0u ||
        !row_batch || negotiated_formats != 1u)) ||
      (frontier_candidates &&
       ((context.negotiated_capabilities &
         GM_GPU_CAP_CRT_FRONTIER_CANDIDATE_RESULTS) == 0u ||
        !row_batch || negotiated_formats != 1u ||
         crt_row_count(job) >
             GM_GPU_V2_MAX_CRT_FRONTIER_ROWS_PER_BATCH)) ||
      (certified_endpoint_pairs &&
       ((context.negotiated_capabilities &
         GM_GPU_CAP_CRT_CERTIFIED_ENDPOINT_PAIRS) == 0u ||
        !row_batch || negotiated_formats != 1u)) ||
      (negotiated_formats > 1u) ||
      !canonical_words(job.base,
                       GM_GPU_V2_MAX_CANDIDATE_WORDS,
                       false) ||
      !canonical_words(job.step,
                       GM_GPU_V2_MAX_CANDIDATE_WORDS,
                       false) ||
      !canonical_words(job.canonical_adder,
                       GM_GPU_V2_MAX_ADDER_WORDS,
                       false) ||
      !has_abi_header(&job.crt_geometry)) {
    throw std::invalid_argument("invalid CRT CUDA job identity");
  }

  const gm_gpu_crt_geometry_v2 &geometry = job.crt_geometry;
  const std::uint32_t rows = crt_row_count(job);
  const bool row_encoding_valid =
      row_batch
          ? rows >= 1u &&
                rows <= GM_GPU_V2_MAX_CRT_ROWS_PER_BATCH
          : rows == 1u && geometry.geometry_flags == 0u;
  const std::uint64_t row_positions =
      static_cast<std::uint64_t>(
           geometry.scan_end - geometry.scan_begin) * rows;
  const std::uint32_t certified_endpoint_gap =
      geometry.scan_end - geometry.scan_begin - 1u;
  if (geometry.generation != job.work.generation ||
      geometry.device_index != job.work.device_index ||
      geometry.nonce != job.work.nonce ||
      (geometry.geometry_flags &
       ~GM_GPU_CRT_GEOMETRY_KNOWN_MASK) != 0u ||
      !row_encoding_valid ||
      (compact_observations && !row_batch) ||
      (compact_observations &&
       rows > GM_GPU_V2_MAX_COMPACT_CRT_ROWS_PER_BATCH) ||
      geometry.reserved0 != 0u ||
      geometry.client_round_id != job.client_round_id ||
      geometry.scan_begin >= geometry.scan_end ||
       geometry.scan_end - geometry.scan_begin >
           GM_GPU_V2_MAX_CRT_SCAN_SPAN ||
      geometry.resume_cursor != geometry.scan_begin ||
      geometry.candidate_budget != job.requested_candidate_budget ||
      geometry.candidate_budget > row_positions ||
      (certified_endpoint_pairs &&
       ((geometry.scan_begin & 1u) == 0u ||
        certified_endpoint_gap <= 2u ||
        (certified_endpoint_gap & 1u) != 0u)) ||
      geometry.hazard_index >
          (std::numeric_limits<std::uint64_t>::max)() - (rows - 1u) ||
      !canonical_words(geometry.start,
                       GM_GPU_V2_MAX_CANDIDATE_WORDS,
                       false) ||
      !canonical_words(geometry.step,
                       GM_GPU_V2_MAX_CANDIDATE_WORDS,
                       false) ||
      !canonical_words(geometry.crt_modulus,
                       GM_GPU_V2_MAX_CANDIDATE_WORDS,
                       false) ||
      !canonical_words(geometry.crt_offset,
                       GM_GPU_V2_MAX_CANDIDATE_WORDS,
                       false)) {
    throw std::invalid_argument("invalid CRT CUDA geometry");
  }

  MpzValue hash;
  MpzValue shifted_hash;
  MpzValue base;
  MpzValue step;
  MpzValue adder;
  MpzValue modulus;
  MpzValue offset;
  MpzValue start;
  MpzValue expected_base;
  MpzValue expected_start;
  MpzValue quotient;
  MpzValue hazard;
  MpzValue interval_end;
  MpzValue shift_limit;
  import_hash(hash.value, job.work);
  mpz_mul_2exp(shifted_hash.value, hash.value, job.work.shift);
  import_words(base.value, job.base);
  import_words(step.value, job.step);
  import_words(adder.value, job.canonical_adder);
  import_words(modulus.value, geometry.crt_modulus);
  import_words(offset.value, geometry.crt_offset);
  import_words(start.value, geometry.start);
  import_words(expected_start.value, geometry.step);
  mpz_import(hazard.value,
             1u,
             -1,
             sizeof(geometry.hazard_index),
             0,
             0,
             &geometry.hazard_index);

  bool valid = mpz_sgn(modulus.value) > 0 &&
               mpz_even_p(modulus.value) != 0 &&
               mpz_sgn(offset.value) >= 0 &&
               mpz_even_p(offset.value) != 0 &&
               mpz_cmp(offset.value, modulus.value) < 0 &&
               mpz_cmp(step.value, modulus.value) == 0 &&
               mpz_cmp(expected_start.value, modulus.value) == 0 &&
               mpz_sgn(adder.value) >= 0 &&
               mpz_sizeinbase(adder.value, 2) <= job.work.shift;
  if (valid) {
    mpz_fdiv_q(quotient.value, shifted_hash.value, modulus.value);
    mpz_add_ui(quotient.value, quotient.value, 1u);
    mpz_mul(expected_base.value, quotient.value, modulus.value);
    mpz_add(expected_base.value, expected_base.value, offset.value);
    valid = mpz_cmp(base.value, expected_base.value) == 0;
  }
  if (valid) {
    mpz_sub(expected_base.value, base.value, shifted_hash.value);
    valid = mpz_cmp(adder.value, expected_base.value) == 0;
  }
  if (valid) {
    mpz_set(expected_start.value, base.value);
    mpz_addmul(expected_start.value, modulus.value, hazard.value);
    valid = mpz_cmp(start.value, expected_start.value) == 0;
  }
  if (valid) {
    mpz_set(interval_end.value, start.value);
    mpz_addmul_ui(interval_end.value, modulus.value, rows - 1u);
    mpz_add_ui(interval_end.value, interval_end.value, geometry.scan_end);
    mpz_set_ui(shift_limit.value, 1u);
    mpz_mul_2exp(shift_limit.value, shift_limit.value, job.work.shift);
    mpz_add(shift_limit.value, shift_limit.value, shifted_hash.value);
    valid = mpz_cmp(interval_end.value, shift_limit.value) <= 0;
  }
  if (!valid)
    throw std::invalid_argument(
        "CRT CUDA job violates the canonical lattice or shift interval");
}

void initialize_pipeline(ExecutorContext *context,
                         const gm_gpu_job_v2 &job,
                         std::uint32_t window_size) {
  Options options;
  options.mode = "gpu";
  options.device = static_cast<int>(context->device_index);
  options.shift = job.work.shift;
  options.hash_hex = hash_hex(job.work);
  options.window_size = window_size;
  options.target_merit = std::ldexp(
      static_cast<double>(effective_search_target_q48(job)), -48);
  options.exact_target_override =
      effective_search_target_q48(job);
  options.sieve_primes =
      sieve_depth_for_shift(job.work.shift);
  options.sieve_primes_explicit = true;
  if (const char* const cache =
          std::getenv("GAPMINER_CRT_PRIME_CACHE")) {
    if (*cache != '\0')
      options.prime_cache = cache;
  }
  options.hazards =
      hazards_for_device(context->device_index);
  options.hazards_explicit = true;
  options.sieve_core = "combined";
  options.residue_core = "reciprocal";
  /*
   * Do not select the fixed-width cuda320 core.  Its Montgomery
   * accumulator is not carry-safe for full-width 320-bit operands and can
   * reject valid shift-64 candidates.  Keep the consensus-safe CGBN path
   * for every shift until the specialized core has an exhaustive GMP
   * differential oracle.
   */
  options.fermat_core = "cgbn-window";
  options.cgbn_tpi =
      cgbn_tpi_for_job(job);
  options.verify = 256u;
  options.select_percent = 100.0;
  options.selection_policy = "ranked";

  std::unique_ptr<Pipeline> candidate(
      new Pipeline(options));
  std::uint32_t verification_mismatches = 0u;
  {
    std::unique_lock<std::shared_mutex> cold_start_lock(
        pipeline_runtime_mutex);
    candidate->initialize();
    if (candidate->report == nullptr) {
      throw std::runtime_error(
          "CGBN error report is null after CUDA pipeline initialization");
    }
    /*
     * The one-time GMP oracle is intentionally outside timed mining counters.
     * It certifies bitmap survivors and Fermat outputs for this exact work
     * geometry before the unchecked high-throughput kernel is accepted.
     */
    verification_mismatches =
        candidate->verify();
  }
  if (verification_mismatches != 0u) {
    throw std::runtime_error(
        "CUDA pipeline failed its GMP correctness oracle with " +
        std::to_string(verification_mismatches) +
        " mismatch(es)");
  }

  MpzValue wire_base;
  MpzValue wire_step;
  import_words(wire_base.value, job.base);
  import_words(wire_step.value, job.step);
  const bool exact =
      mpz_cmp(wire_base.value, candidate->base) == 0 &&
      mpz_cmp(wire_step.value, candidate->step_big) == 0;
  if (!exact)
    throw std::runtime_error(
        "CUDA pipeline geometry differs from the submitted job");

  {
    std::lock_guard<std::mutex> lock(context->mutex);
    context->pipeline = std::move(candidate);
    context->has_work = true;
  }
}

void compute_crt_row_binding(
    const gm_gpu_job_v2 &job,
    mpz_t pipeline_base,
    mpz_t shifted_hash,
    mpz_t wire_step,
    std::uint64_t *hazard_space) {
  if (hazard_space == nullptr)
    throw std::invalid_argument("CRT row binding output is null");
  const gm_gpu_crt_geometry_v2 &geometry = job.crt_geometry;
  const std::uint32_t rows = crt_row_count(job);
  MpzValue wire_base;
  MpzValue shift_limit;
  MpzValue available;
  import_words(wire_base.value, job.base);
  import_words(wire_step, job.step);
  if (mpz_sgn(wire_base.value) <= 0 || mpz_sgn(wire_step) <= 0)
    throw std::invalid_argument("CRT row binding is non-positive");
  mpz_set(pipeline_base, wire_base.value);
  mpz_add_ui(pipeline_base,
             pipeline_base,
             geometry.scan_begin);
  import_hash(shifted_hash, job.work);
  mpz_mul_2exp(shifted_hash,
               shifted_hash,
               job.work.shift);
  mpz_set_ui(shift_limit.value, 1u);
  mpz_mul_2exp(shift_limit.value,
               shift_limit.value,
               job.work.shift);
  mpz_add(shift_limit.value,
          shift_limit.value,
          shifted_hash);
  mpz_set(available.value, shift_limit.value);
  mpz_sub(available.value, available.value, wire_base.value);
  mpz_sub_ui(available.value,
             available.value,
             geometry.scan_end);
  if (mpz_sgn(available.value) < 0)
    throw std::invalid_argument("CRT row range has no complete hazard");
  mpz_fdiv_q(available.value, available.value, wire_step);
  mpz_add_ui(available.value, available.value, 1u);
  *hazard_space =
      mpz_sizeinbase(available.value, 2) > 64u
          ? (std::numeric_limits<std::uint64_t>::max)()
          : export_u64_exact(
                available.value, "CRT row hazard space");
  if (*hazard_space < rows ||
      geometry.hazard_index > *hazard_space - rows) {
    throw std::invalid_argument(
        "CRT row batch exceeds the authenticated hazard space");
  }
}

bool crt_pipeline_rebind_compatible(
    const Pipeline *pipeline,
    const gm_gpu_job_v2 &job) {
  if (pipeline == nullptr)
    return false;
  const gm_gpu_crt_geometry_v2 &geometry = job.crt_geometry;
  const std::uint32_t rows = crt_row_count(job);
  if (!pipeline->options.external_crt_range ||
      pipeline->options.force_generic_base_two ||
      pipeline->options.external_crt_independent_gap_rows !=
          crt_frontier_candidates_requested(job) ||
      pipeline->options.external_crt_certified_endpoint_pairs !=
          crt_certified_endpoint_pairs_requested(job) ||
      pipeline->options.external_crt_anchored_endpoint_fallback !=
          crt_anchored_endpoint_fallback_requested(job) ||
      pipeline->options.shift != job.work.shift ||
      pipeline->threads_per_instance != cgbn_tpi_for_job(job) ||
      pipeline->window_size !=
          geometry.scan_end - geometry.scan_begin ||
      pipeline->allocated_hazards < rows)
    return false;
  MpzValue expected_step;
  import_words(expected_step.value, job.step);
  return mpz_cmp(expected_step.value, pipeline->step_big) == 0;
}

bool crt_row_pipeline_rebind_compatible(
    const ExecutorContext *context,
    const gm_gpu_job_v2 &job) {
  return context != nullptr && context->has_work &&
         crt_pipeline_rebind_compatible(context->pipeline.get(), job);
}

void cache_crt_pipeline(
    ExecutorContext *context,
    std::unique_ptr<Pipeline> pipeline,
    std::unique_ptr<Pipeline> *evicted) {
  if (context == nullptr || !pipeline)
    return;
  if (context->crt_pipeline_cache.size() >=
      kMaximumCachedCrtPipelineShapes) {
    if (evicted != nullptr)
      *evicted = std::move(context->crt_pipeline_cache.front());
    context->crt_pipeline_cache.erase(
        context->crt_pipeline_cache.begin());
  }
  context->crt_pipeline_cache.push_back(std::move(pipeline));
}

bool activate_cached_crt_pipeline(
    ExecutorContext *context,
    const gm_gpu_job_v2 &job,
    std::unique_ptr<Pipeline> *evicted) {
  if (context == nullptr)
    return false;
  for (std::size_t index = 0u;
       index < context->crt_pipeline_cache.size();
       ++index) {
    if (!crt_pipeline_rebind_compatible(
            context->crt_pipeline_cache[index].get(), job)) {
      continue;
    }
    std::unique_ptr<Pipeline> selected =
        std::move(context->crt_pipeline_cache[index]);
    context->crt_pipeline_cache.erase(
        context->crt_pipeline_cache.begin() + index);
    cache_crt_pipeline(
        context, std::move(context->pipeline), evicted);
    context->pipeline = std::move(selected);
    context->has_work = true;
    return true;
  }
  return false;
}

void rebind_crt_row_pipeline(
    ExecutorContext *context,
    const gm_gpu_job_v2 &job) {
  if (!crt_row_pipeline_rebind_compatible(context, job))
    throw std::invalid_argument(
        "CRT row pipeline cannot rebind this generation");
  MpzValue pipeline_base;
  MpzValue shifted_hash;
  MpzValue wire_step;
  std::uint64_t hazard_space = 0u;
  compute_crt_row_binding(
      job,
      pipeline_base.value,
      shifted_hash.value,
      wire_step.value,
      &hazard_space);
  /*
   * A new authenticated header may expose fewer complete CRT rows than the
   * preceding generation.  The allocation is still reusable, but the active
   * row count must be shrunk before rebinding the range; otherwise the rebind
   * validates the stale previous count against the new, shorter domain and
   * fails even though this submitted batch fits exactly.
   */
  context->pipeline->set_active_hazards(crt_row_count(job));
  {
    std::shared_lock<std::shared_mutex> execution_lock(
        pipeline_runtime_mutex);
    context->pipeline->rebind_external_crt_range(
        pipeline_base.value,
        shifted_hash.value,
        hazard_space,
        effective_search_target_q48(job));
  }
  context->pipeline->options.hash_hex = hash_hex(job.work);
  if (mpz_cmp(context->pipeline->base, pipeline_base.value) != 0 ||
      mpz_cmp(context->pipeline->step_big, wire_step.value) != 0) {
    throw std::runtime_error(
        "CUDA CRT rebound pipeline differs from its submitted job");
  }
}

/*
 * Persistent authenticated CRT-row evaluator.  The imported Pipeline remains
 * in ordinary "gpu" mode, so the standalone file/progressive benchmark path
 * is unreachable.  Its fixed base is B+scan_begin and execute(origin) selects
 * consecutive CRT rows.  CUDA allocations and static residues therefore
 * survive every compatible batch in one work/template generation.
 */
void initialize_crt_row_pipeline(
    ExecutorContext *context,
    const gm_gpu_job_v2 &job) {
  const gm_gpu_crt_geometry_v2 &geometry = job.crt_geometry;
  const std::uint32_t span =
      geometry.scan_end - geometry.scan_begin;
  const std::uint32_t rows = crt_row_count(job);
  MpzValue pipeline_base;
  MpzValue shifted_hash;
  MpzValue shift_limit;
  MpzValue available;
  MpzValue wire_base;
  MpzValue wire_step;
  import_words(wire_base.value, job.base);
  import_words(wire_step.value, job.step);
  mpz_set(pipeline_base.value, wire_base.value);
  mpz_add_ui(pipeline_base.value,
             pipeline_base.value,
             geometry.scan_begin);
  import_hash(shifted_hash.value, job.work);
  mpz_mul_2exp(shifted_hash.value,
               shifted_hash.value,
               job.work.shift);
  mpz_set_ui(shift_limit.value, 1u);
  mpz_mul_2exp(shift_limit.value,
               shift_limit.value,
               job.work.shift);
  mpz_add(shift_limit.value,
          shift_limit.value,
          shifted_hash.value);
  mpz_set(available.value, shift_limit.value);
  mpz_sub(available.value, available.value, wire_base.value);
  mpz_sub_ui(available.value, available.value, geometry.scan_end);
  if (mpz_sgn(available.value) < 0)
    throw std::invalid_argument("CRT row range has no complete hazard");
  mpz_fdiv_q(available.value, available.value, wire_step.value);
  mpz_add_ui(available.value, available.value, 1u);
  const std::uint64_t hazard_space =
      mpz_sizeinbase(available.value, 2) > 64u
          ? (std::numeric_limits<std::uint64_t>::max)()
          : export_u64_exact(available.value, "CRT row hazard space");
  if (hazard_space < rows ||
      geometry.hazard_index > hazard_space - rows) {
    throw std::invalid_argument(
        "CRT row batch exceeds the authenticated hazard space");
  }
  gm_gpu_words_v2 encoded_pipeline_base;
  export_words(&encoded_pipeline_base,
               pipeline_base.value,
               GM_GPU_V2_MAX_CANDIDATE_WORDS,
               "CRT row pipeline base");

  Options options;
  options.mode = "gpu";
  options.device = static_cast<int>(context->device_index);
  options.shift = job.work.shift;
  options.hash_hex = hash_hex(job.work);
  options.window_size = span;
  options.target_merit = std::ldexp(
      static_cast<double>(effective_search_target_q48(job)), -48);
  options.exact_target_override = effective_search_target_q48(job);
  options.sieve_primes = sieve_depth_for_shift(job.work.shift);
  options.sieve_primes_explicit = true;
  if (const char* const cache =
          std::getenv("GAPMINER_CRT_PRIME_CACHE")) {
    if (*cache != '\0')
      options.prime_cache = cache;
  }
  options.hazards = rows;
  options.hazards_explicit = true;
  options.sieve_core = "combined";
  options.residue_core = "reciprocal";
  options.fermat_core = "cgbn-window";
  options.cgbn_tpi = cgbn_tpi_for_job(job);
  options.fermat_window_bits = sparse_rank_fermat_window_bits();
  options.verify = 256u;
  options.select_percent = 100.0;
  options.selection_policy = "ranked";
  options.external_crt_range = true;
  options.external_crt_minimal_witness_decisions =
      mithril_minimal_witness_owners()!=0u &&
      (job.dispatch_flags & GM_GPU_JOB_ACCEPT_CRT_EMPTY_ROW_DECISIONS)!=0u;
  options.external_crt_independent_gap_rows =
      crt_frontier_candidates_requested(job);
  options.external_crt_certified_endpoint_pairs =
      crt_certified_endpoint_pairs_requested(job);
  options.external_crt_anchored_endpoint_fallback =
      crt_anchored_endpoint_fallback_requested(job);
  /*
   * Permit the pipeline's certified fixed-base-two specialization whenever
   * the selected CGBN width is exactly full-width.  Unsupported geometries
   * still fall back to the generic path inside Pipeline::execute(); forcing
   * generic here disabled the 768-bit shift-512 specialization for every
   * GPU-CRT row despite Pipeline::verify() already differentially checking
   * that production kernel against GMP at cold start.
   */
  options.force_generic_base_two = false;
  options.external_hazard_space = hazard_space;
  options.external_base_words_le.assign(
      encoded_pipeline_base.words_le,
      encoded_pipeline_base.words_le + encoded_pipeline_base.word_count);
  options.external_step_words_le.assign(
      job.step.words_le, job.step.words_le + job.step.word_count);

  std::unique_ptr<Pipeline> candidate(new Pipeline(options));
  std::uint32_t verification_mismatches = 0u;
  {
    std::unique_lock<std::shared_mutex> cold_start_lock(
        pipeline_runtime_mutex);
    candidate->initialize();
    if (candidate->report == nullptr) {
      throw std::runtime_error(
          "CGBN error report is null after CRT range initialization");
    }
    /*
     * The certified endpoint kernel has its own exact differential build
     * gate.  Running the historical Pipeline::verify() here would execute an
     * unrelated interior sieve/PRP workload and hide that cost outside the
     * endpoint job counters.  Keep the cold runtime free of interior PRP work;
     * the submitted batch is still bound and count-checked below, and any
     * unsupported arithmetic shape uses the counted GMP endpoint fallback.
     */
    verification_mismatches =
        crt_certified_endpoint_pairs_requested(job)
            ? 0u
            : candidate->verify();
  }
  if (verification_mismatches != 0u) {
    throw std::runtime_error(
        "CUDA CRT range failed its GMP correctness oracle with " +
        std::to_string(verification_mismatches) + " mismatch(es)");
  }

  if (mpz_cmp(pipeline_base.value, candidate->base) != 0 ||
      mpz_cmp(wire_step.value, candidate->step_big) != 0 ||
      candidate->options.hazards != rows ||
      candidate->window_size != span ||
      candidate->options.external_crt_independent_gap_rows !=
          crt_frontier_candidates_requested(job) ||
      candidate->options.external_crt_certified_endpoint_pairs !=
          crt_certified_endpoint_pairs_requested(job) ||
      candidate->options.external_crt_anchored_endpoint_fallback !=
          crt_anchored_endpoint_fallback_requested(job) ||
      candidate->options.force_generic_base_two) {
    throw std::runtime_error(
        "CUDA CRT range pipeline geometry differs from its submitted job");
  }
  {
    std::lock_guard<std::mutex> lock(context->mutex);
    context->pipeline = std::move(candidate);
    context->has_work = true;
  }
}

bool crt_row_pipeline_compatible(
    const ExecutorContext *context,
    const gm_gpu_job_v2 &job) {
  if (context == nullptr || !context->has_work ||
      context->pipeline == nullptr)
    return false;
  const Pipeline *pipeline = context->pipeline.get();
  const gm_gpu_crt_geometry_v2 &geometry = job.crt_geometry;
  const std::uint32_t rows = crt_row_count(job);
  if (!pipeline->options.external_crt_range ||
      pipeline->options.force_generic_base_two ||
      pipeline->options.external_crt_independent_gap_rows !=
          crt_frontier_candidates_requested(job) ||
      pipeline->options.external_crt_certified_endpoint_pairs !=
          crt_certified_endpoint_pairs_requested(job) ||
      pipeline->options.external_crt_anchored_endpoint_fallback !=
          crt_anchored_endpoint_fallback_requested(job) ||
      pipeline->target_merit_encoded !=
          effective_search_target_q48(job) ||
      pipeline->window_size != geometry.scan_end - geometry.scan_begin ||
      pipeline->allocated_hazards < rows ||
      pipeline->options.external_hazard_space < rows ||
      geometry.hazard_index >
          pipeline->options.external_hazard_space - rows) {
    return false;
  }
  MpzValue expected_base;
  MpzValue expected_step;
  import_words(expected_base.value, job.base);
  mpz_add_ui(expected_base.value,
             expected_base.value,
             geometry.scan_begin);
  import_words(expected_step.value, job.step);
  return mpz_cmp(expected_base.value, pipeline->base) == 0 &&
         mpz_cmp(expected_step.value, pipeline->step_big) == 0;
}

void initialize_result(gm_gpu_result_v2 *result,
                       const gm_gpu_job_v2 &job,
                       std::uint32_t sequence) {
  initialize_abi(result);
  result->work = job.work;
  result->client_round_id = job.client_round_id;
  /*
   * hazard_index is part of the ABI result identity for every result kind,
   * including CANCELLED and STALE control terminals.  Initialising it to zero
   * made cancellation of any CRT row batch after the first one look foreign
   * to the fail-closed host adapter (for example expected 32, received 0).
   */
  result->hazard_index =
      job.work.mode == GM_GPU_MODE_CRT
          ? job.crt_geometry.hazard_index
          : 0u;
  result->chunk_sequence = sequence;
  result->backend_status = GM_GPU_OK;
}

void initialize_candidate(
    gm_gpu_candidate_record_v2 *record,
    const gm_gpu_job_v2 &job,
    const CandidateDescriptor &descriptor,
    std::uint32_t candidate_index,
    mpz_srcptr candidate,
    mpz_srcptr adder) {
  initialize_abi(record);
  record->generation = job.work.generation;
  record->device_index = job.work.device_index;
  record->mode = job.work.mode;
  record->shift = job.work.shift;
  record->nonce = job.work.nonce;
  record->hazard_index = descriptor.hazard;
  record->client_round_id = job.client_round_id;
  record->candidate_index = candidate_index;
  record->candidate_offset = descriptor.offset;
  export_words(&record->adder,
               adder,
               GM_GPU_V2_MAX_ADDER_WORDS,
               "candidate adder");
  export_words(&record->candidate,
               candidate,
               GM_GPU_V2_MAX_CANDIDATE_WORDS,
               "candidate integer");
}

void initialize_crt_blocker(
    gm_gpu_blocker_record_v2 *record,
    const gm_gpu_job_v2 &job,
    std::uint64_t hazard_index,
    std::uint32_t blocker_offset,
    mpz_srcptr blocker) {
  initialize_abi(record);
  record->generation = job.work.generation;
  record->device_index = job.work.device_index;
  record->mode = GM_GPU_MODE_CRT;
  record->shift = job.work.shift;
  record->nonce = job.work.nonce;
  record->hazard_index = hazard_index;
  record->client_round_id = job.client_round_id;
  record->blocker_offset = blocker_offset;
  export_words(&record->blocker,
               blocker,
               GM_GPU_V2_MAX_CANDIDATE_WORDS,
               "CRT blocker integer");
}

struct CrtBlockerCollection {
  enum class Disposition : std::uint8_t {
    Complete,
    Cancelled
  };

  struct StageProfile {
    bool enabled = false;
    std::uint64_t raw_prp = 0u;
    std::uint64_t prp_until_first = 0u;
    std::uint64_t positives = 0u;
    std::uint32_t empty_rows = 0u;
    std::uint32_t nonempty_rows = 0u;
    double qualification_wall_seconds = 0.0;
    double row_decision_kernel_gpu_seconds = 0.0;
    double row_decision_d2h_wall_seconds = 0.0;
  };
  std::vector<gm_gpu_blocker_record_v2> blockers;
  std::vector<CandidateDescriptor> compact_observations;
  std::vector<std::uint32_t> empty_row_words;
  bool gmp630_prp_validated = false;
  Disposition disposition = Disposition::Complete;
  StageProfile stage_profile;
};

struct CertifiedEndpointPairBatch {
  std::vector<std::uint32_t> pair_positive_words;
  std::uint32_t physical_tests = 0u;
  std::uint32_t left_positive_rows = 0u;
  std::uint32_t physical_positives = 0u;
  bool used_cuda = false;
};

std::uint32_t popcount_words(
    const std::vector<std::uint32_t> &words) {
  std::uint32_t count = 0u;
  for (std::uint32_t word : words) {
    while (word != 0u) {
      word &= word - 1u;
      ++count;
    }
  }
  return count;
}

void validate_certified_endpoint_pair_batch(
    const gm_gpu_job_v2 &job,
    const CertifiedEndpointPairBatch &batch) {
  if (!crt_certified_endpoint_pairs_requested(job) ||
      !is_crt_row_batch(job)) {
    throw std::logic_error(
        "certified endpoint-pair batch was not negotiated");
  }
  const std::uint32_t rows = crt_row_count(job);
  const std::uint32_t expected_words =
      (rows + GM_GPU_V2_CRT_ROW_DECISION_BITS_PER_WORD - 1u) /
      GM_GPU_V2_CRT_ROW_DECISION_BITS_PER_WORD;
  const bool anchored_fallback =
      crt_anchored_endpoint_fallback_requested(job);
  const std::uint64_t span =
      static_cast<std::uint64_t>(job.crt_geometry.scan_end) -
      job.crt_geometry.scan_begin;
  const std::uint64_t maximum_tests =
      static_cast<std::uint64_t>(rows) * span;
  const bool physical_work_invalid = anchored_fallback
      ? batch.physical_tests < rows ||
            static_cast<std::uint64_t>(batch.physical_tests) > maximum_tests
      : batch.physical_tests != rows + batch.left_positive_rows ||
            batch.physical_tests > rows * 2u;
  if (batch.pair_positive_words.size() != expected_words ||
      batch.left_positive_rows > rows || physical_work_invalid) {
    throw std::runtime_error(
        "certified endpoint-pair physical-work identity failed");
  }
  const std::uint32_t used_last_bits =
      rows % GM_GPU_V2_CRT_ROW_DECISION_BITS_PER_WORD;
  if (used_last_bits != 0u) {
    const std::uint32_t valid_mask =
        (UINT32_C(1) << used_last_bits) - 1u;
    if ((batch.pair_positive_words.back() & ~valid_mask) != 0u) {
      throw std::runtime_error(
          "certified endpoint-pair bitmap has non-zero unused bits");
    }
  }
  const std::uint32_t pair_positive_rows =
      popcount_words(batch.pair_positive_words);
  const std::uint32_t expected_physical_positives =
      crt_single_anchor_dynamic_tail_requested(job)
          ? batch.left_positive_rows
          : batch.left_positive_rows + pair_positive_rows;
  if (pair_positive_rows > batch.left_positive_rows ||
      batch.physical_positives != expected_physical_positives) {
    throw std::runtime_error(
        "certified endpoint-pair positive-count identity failed");
  }
}

CertifiedEndpointPairBatch evaluate_certified_endpoint_pairs_gmp(
    const gm_gpu_job_v2 &job) {
  if (crt_anchored_endpoint_fallback_requested(job)) {
    throw std::runtime_error(
        "anchored endpoint fallback requires its exact CUDA sparse-domain kernel");
  }
  const std::uint32_t rows = crt_row_count(job);
  const std::uint32_t right_delta =
      job.crt_geometry.scan_end -
      job.crt_geometry.scan_begin - 1u;
  CertifiedEndpointPairBatch batch;
  batch.pair_positive_words.assign(
      (rows + GM_GPU_V2_CRT_ROW_DECISION_BITS_PER_WORD - 1u) /
          GM_GPU_V2_CRT_ROW_DECISION_BITS_PER_WORD,
      0u);

  MpzValue left;
  MpzValue right;
  MpzValue step;
  MpzValue exponent;
  MpzValue residue;
  MpzValue expected;
  import_words(left.value, job.crt_geometry.start);
  import_words(step.value, job.crt_geometry.step);
  mpz_add_ui(
      left.value, left.value, job.crt_geometry.scan_begin);
  for (std::uint32_t row = 0u; row < rows; ++row) {
    if (row != 0u)
      mpz_add(left.value, left.value, step.value);
    ++batch.physical_tests;
    const bool left_positive = gmp_base_two_euler_jacobi(
        left.value,
        exponent.value,
        residue.value,
        expected.value);
    if (!left_positive)
      continue;
    ++batch.left_positive_rows;
    ++batch.physical_positives;
    ++batch.physical_tests;
    mpz_add_ui(right.value, left.value, right_delta);
    if (!gmp_base_two_euler_jacobi(
            right.value,
            exponent.value,
            residue.value,
            expected.value)) {
      continue;
    }
    ++batch.physical_positives;
    batch.pair_positive_words[row >> 5u] |=
        UINT32_C(1) << (row & 31u);
  }
  validate_certified_endpoint_pair_batch(job, batch);
  return batch;
}

CrtBlockerCollection cancelled_crt_collection() {
  CrtBlockerCollection cancelled;
  cancelled.disposition =
      CrtBlockerCollection::Disposition::Cancelled;
  return cancelled;
}

bool crt_stage_profile_enabled() {
  const char *const value = std::getenv("GAPMINER_CRT_STAGE_TRACE");
  return value != nullptr && std::strcmp(value, "1") == 0;
}

bool crt_causal_trace_enabled() {
  const char *const value = std::getenv("GAPMINER_CRT_CAUSAL_TRACE");
  return value != nullptr && std::strcmp(value, "1") == 0;
}

/*
 * Low-perturbation live trace for the production early-exit path.  Unlike
 * GAPMINER_CRT_STAGE_TRACE this does not reconstruct the exhaustive bitmap
 * oracle and is therefore compatible with the bitmap frontier.  Keep the
 * stream open and flush in bounded groups so the profiler does not create the
 * very host/device bubbles it is intended to measure.
 */
void write_crt_causal_trace(const std::string &line) noexcept {
  try {
    std::lock_guard<std::mutex> trace_lock(compaction_trace_mutex);
    const char *const path =
        std::getenv("GAPMINER_CRT_CAUSAL_TRACE_FILE");
    if (path == nullptr || path[0] == '\0') {
      std::cerr << line << '\n';
      return;
    }
    static std::string active_path;
    static std::unique_ptr<std::ofstream> output;
    static std::uint32_t buffered_lines = 0u;
    if (!output || active_path != path) {
      output.reset(new std::ofstream(
          path, std::ios::out | std::ios::app));
      active_path = path;
      buffered_lines = 0u;
    }
    if (!*output)
      return;
    *output << line << '\n';
    if (++buffered_lines >= 64u) {
      output->flush();
      buffered_lines = 0u;
    }
  } catch (...) {
    /* Diagnostics must never suppress, reject or delay a valid PoW result. */
  }
}

void write_crt_stage_profile(const std::string &line) {
  std::lock_guard<std::mutex> trace_lock(compaction_trace_mutex);
  const char *const path =
      std::getenv("GAPMINER_CRT_STAGE_TRACE_FILE");
  if (path != nullptr && path[0] != '\0') {
    std::ofstream output(path, std::ios::out | std::ios::app);
    if (!output)
      throw std::runtime_error("cannot open CUDA CRT stage trace file");
    output << line << '\n';
    output.flush();
    if (!output)
      throw std::runtime_error("cannot write CUDA CRT stage trace file");
  } else {
    std::cerr << line << '\n';
  }
}

/*
 * CRT has no device-selected STARTs.  The default remains a complete raw
 * base-2 observation stream.  When the host explicitly negotiates the pinned
 * GMP-6.3.0 predicate, CGBN classifies bounded chunks and only its probable
 * results are emitted; any unknown/error/differential mismatch falls the
 * whole job back to the raw stream and the canonical host gate.
 */
CrtBlockerCollection
collect_crt_blockers(Pipeline *pipeline,
                     const gm_gpu_job_v2 &job,
                     std::uint32_t device_index,
                     const std::atomic<std::uint64_t> *cancel_generation) {
  const auto cancellation_requested = [&]() {
    return cancel_generation != nullptr &&
           cancel_generation->load(std::memory_order_acquire) ==
               job.work.generation;
  };
  const std::uint32_t rows = crt_row_count(job);
  if (pipeline == nullptr || pipeline->options.hazards != rows ||
      pipeline->window_size !=
          job.crt_geometry.scan_end - job.crt_geometry.scan_begin) {
    throw std::runtime_error("CRT blocker collector received wrong pipeline");
  }
  if (job.work.device_index != device_index) {
    throw std::runtime_error(
        "CRT blocker collector received mismatched CUDA device");
  }
  if (cancellation_requested())
    return cancelled_crt_collection();

  if ((job.dispatch_flags &
       GM_GPU_JOB_ACCEPT_CRT_EMPTY_ROW_DECISIONS) != 0u) {
    if (pipeline->selected_hazards != rows) {
      throw std::runtime_error(
          "CUDA CRT row decisions require every requested row");
    }
    const std::uint32_t decision_words =
        (rows + GM_GPU_V2_CRT_ROW_DECISION_BITS_PER_WORD - 1u) /
        GM_GPU_V2_CRT_ROW_DECISION_BITS_PER_WORD;
    CrtBlockerCollection decisions;
    decisions.empty_row_words.resize(decision_words, 0u);
    if (crt_stage_profile_enabled()) {
      if (pipeline->crt_row_wavefront_enabled ||
          pipeline->crt_bitmap_row_frontier_enabled ||
          pipeline->crt_sparse_rank_queue_enabled) {
        throw std::runtime_error(
            "CUDA CRT full-bitmap profiler cannot benchmark an early-exit frontier");
      }
      decisions.stage_profile.enabled = true;
      const auto qualification_started =
          std::chrono::steady_clock::now();
      std::vector<std::uint32_t> survivors(rows, 0u);
      std::vector<std::uint32_t> first_positive_ranks(rows, 0u);
      std::vector<std::uint32_t> positives(rows, 0u);
      std::vector<std::uint32_t> membership_errors(rows, 0u);
      profile_crt_row_decision_work<<<
          (rows + 127u) / 128u, 128u>>>(
              pipeline->device_bitmaps,
              pipeline->device_prime_bitmaps,
              pipeline->device_selected_hazard_mask,
              rows,
              pipeline->window_size,
              pipeline->bitmap_words,
              pipeline->device_candidate_counts,
              pipeline->device_candidate_offsets,
              pipeline->device_candidate_cursors,
              pipeline->device_selected_candidate_counts);
      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaMemcpy(
          survivors.data(),
          pipeline->device_candidate_counts,
          survivors.size() * sizeof(std::uint32_t),
          cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(
          first_positive_ranks.data(),
          pipeline->device_candidate_offsets,
          first_positive_ranks.size() * sizeof(std::uint32_t),
          cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(
          positives.data(),
          pipeline->device_candidate_cursors,
          positives.size() * sizeof(std::uint32_t),
          cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(
          membership_errors.data(),
          pipeline->device_selected_candidate_counts,
          membership_errors.size() * sizeof(std::uint32_t),
          cudaMemcpyDeviceToHost));
      for (std::uint32_t row = 0u; row < rows; ++row) {
        const std::uint32_t row_survivors = survivors[row];
        const std::uint32_t row_positives = positives[row];
        const std::uint32_t first_rank = first_positive_ranks[row];
        if (membership_errors[row] != 0u) {
          throw std::runtime_error(
              "CUDA CRT positive bitmap is not a subset of sieve survivors");
        }
        decisions.stage_profile.raw_prp += row_survivors;
        decisions.stage_profile.positives += row_positives;
        if (row_positives == 0u) {
          if (first_rank != 0u) {
            throw std::runtime_error(
                "CUDA CRT profile gave EMPTY row a positive rank");
          }
          ++decisions.stage_profile.empty_rows;
          decisions.stage_profile.prp_until_first += row_survivors;
        } else {
          if (first_rank == 0u || first_rank > row_survivors) {
            throw std::runtime_error(
                "CUDA CRT profile positive rank is outside its row");
          }
          ++decisions.stage_profile.nonempty_rows;
          decisions.stage_profile.prp_until_first += first_rank;
        }
      }
      if (decisions.stage_profile.raw_prp !=
              pipeline->host_candidate_count ||
          decisions.stage_profile.positives !=
              pipeline->host_positive_count) {
        throw std::runtime_error(
            "CUDA CRT Stage-B profile differs from production counters");
      }
      decisions.stage_profile.qualification_wall_seconds =
          std::chrono::duration<double>(
              std::chrono::steady_clock::now() -
              qualification_started).count();
    }

    cudaEvent_t decision_start = nullptr;
    cudaEvent_t decision_end = nullptr;
    if (decisions.stage_profile.enabled) {
      CUDA_CHECK(cudaEventCreate(&decision_start));
      CUDA_CHECK(cudaEventCreate(&decision_end));
      CUDA_CHECK(cudaEventRecord(decision_start, cudaStreamPerThread));
    }
    const bool pacer_prepacked =
        pipeline->pacer_abi_row_decisions_ready;
    if(mithril_minimal_witness_owners() && pacer_prepacked)
      throw std::runtime_error("X039 cannot publish PACER prepacked decisions");
    if (pacer_prepacked && !pipeline->crt_sparse_rank_queue_enabled) {
      throw std::runtime_error(
          "PACER ABI row decisions escaped their sparse rank service");
    }
    if (!pacer_prepacked) {
      CUDA_CHECK(cudaMemset(
          pipeline->device_candidate_counts, 0, sizeof(std::uint32_t)));
      if (pipeline->crt_sparse_rank_queue_enabled) {
        CUDA_CHECK(cudaMemset(
            pipeline->device_sparse_crt_integrity_error_count,
            0,
            sizeof(std::uint32_t)));
        pack_sparse_crt_row_decisions<<<decision_words, 32u>>>(
            pipeline->device_sparse_crt_positive_bitmaps,
            rows,
            pipeline->sparse_crt_bitmap_words,
            pipeline->last_sparse_crt_generation,
            pipeline->device_sparse_crt_row_generations,
            pipeline->device_sparse_crt_row_dispositions,
            pipeline->device_candidate_offsets,
            pipeline->device_candidate_counts,
            pipeline->device_sparse_crt_integrity_error_count);
      } else {
        pack_empty_crt_row_decisions<<<decision_words, 32u>>>(
            pipeline->device_prime_bitmaps,
            rows,
            pipeline->window_size,
            pipeline->bitmap_words,
            pipeline->device_candidate_offsets,
            pipeline->device_candidate_counts);
      }
      CUDA_CHECK(cudaGetLastError());
    }
    if (decisions.stage_profile.enabled) {
      CUDA_CHECK(cudaEventRecord(decision_end, cudaStreamPerThread));
      CUDA_CHECK(cudaEventSynchronize(decision_end));
      float decision_milliseconds = 0.0f;
      CUDA_CHECK(cudaEventElapsedTime(
          &decision_milliseconds, decision_start, decision_end));
      decisions.stage_profile.row_decision_kernel_gpu_seconds =
          static_cast<double>(decision_milliseconds) / 1000.0;
      CUDA_CHECK(cudaEventDestroy(decision_end));
      CUDA_CHECK(cudaEventDestroy(decision_start));
    }
    std::uint32_t counted_positives =
        pacer_prepacked ? pipeline->host_positive_count : 0u;
    const auto decision_d2h_started =
        std::chrono::steady_clock::now();
    CUDA_CHECK(cudaMemcpy(
        decisions.empty_row_words.data(),
        pipeline->device_candidate_offsets,
        static_cast<std::size_t>(decision_words) *
            sizeof(std::uint32_t),
        cudaMemcpyDeviceToHost));
    if (!pacer_prepacked) {
      CUDA_CHECK(cudaMemcpy(
          &counted_positives,
          pipeline->device_candidate_counts,
          sizeof(counted_positives),
          cudaMemcpyDeviceToHost));
    }
    if (pipeline->crt_sparse_rank_queue_enabled && !pacer_prepacked) {
      std::uint32_t integrity_errors = 0u;
      CUDA_CHECK(cudaMemcpy(
          &integrity_errors,
          pipeline->device_sparse_crt_integrity_error_count,
          sizeof(integrity_errors),
          cudaMemcpyDeviceToHost));
      if (integrity_errors != 0u) {
        throw std::runtime_error(
            "sparse CRT rank queue produced non-terminal or inconsistent rows");
      }
    }
    if (decisions.stage_profile.enabled) {
      decisions.stage_profile.row_decision_d2h_wall_seconds =
          std::chrono::duration<double>(
              std::chrono::steady_clock::now() -
              decision_d2h_started).count();
    }
    if (counted_positives != pipeline->host_positive_count) {
      throw std::runtime_error(
          "CUDA CRT row-decision positive count differs from PRP counter");
    }
    return decisions;
  }

  count_marked_candidates<<<rows, 256u>>>(
      pipeline->device_prime_bitmaps,
      rows,
      pipeline->window_size,
      pipeline->bitmap_words,
      pipeline->device_candidate_counts);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemset(
      pipeline->device_candidate_counts + rows,
      0,
      sizeof(std::uint32_t)));
  CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
      pipeline->device_scan_temporary,
      pipeline->scan_temporary_bytes,
      pipeline->device_candidate_counts,
      pipeline->device_candidate_offsets,
      rows + 1u));
  std::uint32_t compacted_count = 0u;
  CUDA_CHECK(cudaMemcpy(
      &compacted_count,
      pipeline->device_candidate_offsets + rows,
      sizeof(compacted_count),
      cudaMemcpyDeviceToHost));
  if (compacted_count != pipeline->host_positive_count) {
    throw std::runtime_error(
        "CUDA CRT positive counter differs from GPU compaction count");
  }
  std::vector<CandidateDescriptor> descriptors(compacted_count);
  if (compacted_count != 0u) {
    pipeline->ensure_candidate_capacity(compacted_count);
    CUDA_CHECK(cudaMemset(
        pipeline->device_candidate_cursors,
        0,
        static_cast<std::size_t>(rows) * sizeof(std::uint32_t)));
    compact_marked_candidates_indexed<<<rows, 256u>>>(
        pipeline->device_prime_bitmaps,
        job.crt_geometry.hazard_index,
        rows,
        pipeline->device_descriptors,
        pipeline->device_candidate_offsets,
        pipeline->device_candidate_counts,
        pipeline->device_candidate_cursors,
        pipeline->window_size,
        pipeline->bitmap_words);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(
        descriptors.data(),
        pipeline->device_descriptors,
        descriptors.size() * sizeof(CandidateDescriptor),
        cudaMemcpyDeviceToHost));
  }
  std::sort(descriptors.begin(), descriptors.end(),
            [](const CandidateDescriptor &left,
               const CandidateDescriptor &right) {
              return left.hazard < right.hazard ||
                   (left.hazard == right.hazard &&
                    left.offset < right.offset);
            });

  const bool compact_requested =
      (job.dispatch_flags &
       GM_GPU_JOB_ACCEPT_COMPACT_CRT_OBSERVATIONS) != 0u;
  if (compact_requested) {
    for (std::size_t index = 0u; index < descriptors.size(); ++index) {
      const CandidateDescriptor &descriptor = descriptors[index];
      if (descriptor.hazard < job.crt_geometry.hazard_index) {
        throw std::runtime_error(
            "compact CUDA CRT observation precedes its row batch");
      }
      const std::uint64_t local_hazard =
          descriptor.hazard - job.crt_geometry.hazard_index;
      const bool strictly_ordered =
          index == 0u ||
          descriptors[index - 1u].hazard < descriptor.hazard ||
          (descriptors[index - 1u].hazard == descriptor.hazard &&
           descriptors[index - 1u].offset < descriptor.offset);
      if (local_hazard >= rows ||
          local_hazard > UINT32_C(255) ||
          descriptor.reserved != local_hazard ||
          descriptor.offset >= pipeline->window_size ||
          !strictly_ordered) {
        throw std::runtime_error(
            "compact CUDA CRT observation escaped its row batch");
      }
    }
    if (descriptors.size() > job.requested_candidate_budget)
      throw CrtOutputCapacityExceeded();
    CrtBlockerCollection compact;
    compact.compact_observations = std::move(descriptors);
    return compact;
  }

  MpzValue base;
  MpzValue step;
  import_words(base.value, job.base);
  import_words(step.value, job.step);
  CrtBlockerCollection raw;
  raw.blockers.reserve(descriptors.size());
  std::vector<gm_gpu_blocker_record_v2> validated;
  validated.reserve(descriptors.size());
  bool classify_on_cuda =
      (job.dispatch_flags &
       GM_GPU_JOB_ACCEPT_GMP630_PRP_BLOCKERS) != 0u &&
      kPinnedGmp630Build && pinned_gmp630_runtime() &&
      !crt_gmp630_disabled.load(std::memory_order_acquire);
  constexpr std::size_t kClassificationBatch = 4096u;

  if (classify_on_cuda && descriptors.empty()) {
    MpzValue representative;
    MpzValue first_hazard;
    mpz_import(first_hazard.value,
               1u,
               -1,
               sizeof(job.crt_geometry.hazard_index),
               0,
               0,
               &job.crt_geometry.hazard_index);
    mpz_set(representative.value, base.value);
    mpz_addmul(
        representative.value, step.value, first_hazard.value);
    mpz_add_ui(
        representative.value,
        representative.value,
        static_cast<unsigned long>(job.crt_geometry.scan_begin));
    if (!supports_gmp630_candidate_geometry(
            *pipeline, representative.value)) {
      classify_on_cuda = false;
      crt_gmp630_unsupported.fetch_add(
          1u, std::memory_order_relaxed);
    }
  }

  for (std::size_t begin = 0u;
       begin < descriptors.size();
       begin += kClassificationBatch) {
    if (cancellation_requested())
      return cancelled_crt_collection();
    const std::size_t end = (std::min)(
        descriptors.size(), begin + kClassificationBatch);
    std::vector<std::unique_ptr<MpzValue>> candidate_storage;
    std::vector<mpz_srcptr> candidate_pointers;
    candidate_storage.reserve(end - begin);
    candidate_pointers.reserve(end - begin);
    const std::size_t raw_begin = raw.blockers.size();

    for (std::size_t index = begin; index < end; ++index) {
      const CandidateDescriptor &descriptor = descriptors[index];
      const std::uint64_t local_hazard =
          descriptor.hazard - job.crt_geometry.hazard_index;
      const std::uint64_t absolute =
          static_cast<std::uint64_t>(
              job.crt_geometry.scan_begin) +
          descriptor.offset;
      if (descriptor.hazard < job.crt_geometry.hazard_index ||
          local_hazard >= rows ||
          descriptor.reserved != local_hazard ||
          descriptor.offset >= pipeline->window_size ||
          absolute >= job.crt_geometry.scan_end ||
          absolute > (std::numeric_limits<std::uint32_t>::max)()) {
        throw std::runtime_error(
            "CUDA CRT compacted descriptor escaped its row batch");
      }
      candidate_storage.emplace_back(
          std::make_unique<MpzValue>());
      MpzValue hazard;
      mpz_import(hazard.value,
                 1u,
                 -1,
                 sizeof(descriptor.hazard),
                 0,
                 0,
                 &descriptor.hazard);
      mpz_set(candidate_storage.back()->value, base.value);
      mpz_addmul(
          candidate_storage.back()->value,
          step.value,
          hazard.value);
      mpz_add_ui(
          candidate_storage.back()->value,
          candidate_storage.back()->value,
          static_cast<unsigned long>(absolute));
      candidate_pointers.push_back(
          candidate_storage.back()->value);
      if (classify_on_cuda &&
          !supports_gmp630_candidate_geometry(
              *pipeline,
              candidate_storage.back()->value)) {
        classify_on_cuda = false;
        crt_gmp630_unsupported.fetch_add(
            1u, std::memory_order_relaxed);
      }
      gm_gpu_blocker_record_v2 record;
      initialize_crt_blocker(
          &record,
          job,
          descriptor.hazard,
          static_cast<std::uint32_t>(absolute),
          candidate_storage.back()->value);
      raw.blockers.push_back(record);
    }

    if (!classify_on_cuda)
      continue;
    std::vector<Gmp630PrpClassification> classifications;
    try {
      std::lock_guard<std::mutex> classifier_lock(
          gmp630_classifier_runtime_mutex_for_device(device_index));
      std::shared_lock<std::shared_mutex> execution_lock(
          pipeline_runtime_mutex);
      classifications =
          pipeline->classify_gmp630_candidates(
              candidate_pointers);
    } catch (...) {
      classify_on_cuda = false;
      crt_gmp630_disabled.store(
          true, std::memory_order_release);
      crt_gmp630_unknowns.fetch_add(
          end - begin, std::memory_order_relaxed);
      continue;
    }
    const std::uint64_t batch =
        crt_gmp630_batches.fetch_add(
            1u, std::memory_order_relaxed) +
        1u;
    crt_gmp630_candidates.fetch_add(
        end - begin, std::memory_order_relaxed);
    if (classifications.size() != end - begin) {
      classify_on_cuda = false;
      crt_gmp630_disabled.store(
          true, std::memory_order_release);
      crt_gmp630_unknowns.fetch_add(
          end - begin, std::memory_order_relaxed);
      continue;
    }
    const bool shadow =
        shadow_every_crt_gmp630_predicate() ||
        batch == 1u || (batch & 0xffu) == 0u;
    for (std::size_t local = 0u;
         local < classifications.size();
         ++local) {
      const Gmp630PrpClassification &classification =
          classifications[local];
      if (classification.source_index != local ||
          classification.verdict == Gmp630PrpVerdict::Unknown ||
          classification.verdict ==
              Gmp630PrpVerdict::ArithmeticError) {
        crt_gmp630_unknowns.fetch_add(
            1u, std::memory_order_relaxed);
        classify_on_cuda = false;
        continue;
      }
      const bool probable =
          classification.verdict ==
          Gmp630PrpVerdict::Gmp630Probable;
      if (probable) {
        crt_gmp630_probable.fetch_add(
            1u, std::memory_order_relaxed);
        validated.push_back(raw.blockers[raw_begin + local]);
      } else {
        crt_gmp630_composites.fetch_add(
            1u, std::memory_order_relaxed);
      }
      if (shadow) {
        crt_gmp630_shadow_candidates.fetch_add(
            1u, std::memory_order_relaxed);
        const bool canonical =
            mpz_probab_prime_p(
                candidate_pointers[local], 25) != 0;
        if (canonical != probable) {
          crt_gmp630_mismatches.fetch_add(
              1u, std::memory_order_relaxed);
          classify_on_cuda = false;
        }
      }
    }
    if (!classify_on_cuda) {
      crt_gmp630_disabled.store(
          true, std::memory_order_release);
    }
  }

  /*
   * Another same-device lane may have opened the process-wide circuit
   * breaker while this lane was classifying.  No chunk has been published
   * yet, so force the still-complete whole-job raw fallback here.
   */
  if (crt_gmp630_disabled.load(std::memory_order_acquire) ||
      endpoint_fast_predicate_disabled.load(
          std::memory_order_acquire))
    classify_on_cuda = false;
  CrtBlockerCollection output;
  output.gmp630_prp_validated = classify_on_cuda;
  output.blockers = classify_on_cuda
                        ? std::move(validated)
                        : std::move(raw.blockers);
  const bool gmp630_requested =
      (job.dispatch_flags &
       GM_GPU_JOB_ACCEPT_GMP630_PRP_BLOCKERS) != 0u;
  if (gmp630_requested) {
    (classify_on_cuda ? crt_gmp630_exact_decisions
                      : crt_gmp630_raw_fallback_decisions)
        .fetch_add(1u, std::memory_order_relaxed);
    const char *trace =
        std::getenv("GAPMINER_CRT_GMP630_TRACE");
    if (trace != nullptr && std::strcmp(trace, "1") == 0) {
      std::lock_guard<std::mutex> trace_lock(
          compaction_trace_mutex);
      std::cerr
          << "CUDA_CRT_GMP630"
          << " mode=" << (classify_on_cuda ? "exact" : "raw_fallback")
          << " raw_base2=" << descriptors.size()
          << " emitted=" << output.blockers.size()
          << " attempted_total="
          << crt_gmp630_candidates.load(std::memory_order_relaxed)
          << " probable_total="
          << crt_gmp630_probable.load(std::memory_order_relaxed)
          << " composite_total="
          << crt_gmp630_composites.load(std::memory_order_relaxed)
          << " unknown_total="
          << crt_gmp630_unknowns.load(std::memory_order_relaxed)
          << " unsupported_total="
          << crt_gmp630_unsupported.load(std::memory_order_relaxed)
          << " shadow_total="
          << crt_gmp630_shadow_candidates.load(
                 std::memory_order_relaxed)
          << " mismatch_total="
          << crt_gmp630_mismatches.load(std::memory_order_relaxed)
          << " exact_decision_total="
          << crt_gmp630_exact_decisions.load(std::memory_order_relaxed)
          << " raw_fallback_decision_total="
          << crt_gmp630_raw_fallback_decisions.load(
                 std::memory_order_relaxed)
          << " circuit_breaker="
          << (crt_gmp630_disabled.load(std::memory_order_relaxed) ? 1 : 0)
          << '\n';
    }
  }
  if (output.blockers.size() > job.requested_candidate_budget)
    throw CrtOutputCapacityExceeded();
  return output;
}

/*
 * The frontier candidate stream must coexist with the historical external
 * CRT predecessor rule.  A row with no base-2-positive observation retains
 * that predecessor candidate, while non-empty rows may additionally emit
 * exact internal gap starts.  Base-2 positives are only a screening stream:
 * a row containing only base-2 pseudoprimes is still exactly empty for the
 * pinned host predicate and must retain its historical predecessor candidate.
 * Copy the bounded resident bitmap and classify only until the first GMP
 * positive per row.  This is not a replay of gap selection and no
 * PACER/first-positive bitmap is accepted here.
 */
std::vector<std::uint32_t> collect_frontier_empty_row_words(
    Pipeline *pipeline,
    const gm_gpu_job_v2 &job,
    const std::atomic<std::uint64_t> *cancel_generation) {
  const auto cancellation_requested = [&]() {
    return cancel_generation != nullptr &&
           cancel_generation->load(std::memory_order_acquire) ==
               job.work.generation;
  };
  const std::uint32_t rows = crt_row_count(job);
  if (pipeline == nullptr ||
      !pipeline->options.external_crt_independent_gap_rows ||
      pipeline->options.hazards != rows ||
      pipeline->selected_hazards != rows ||
      pipeline->pacer_abi_row_decisions_ready) {
    throw std::runtime_error(
        "CRT frontier empty-row collector received an incomplete bitmap");
  }
  const std::uint32_t decision_words =
      (rows + GM_GPU_V2_CRT_ROW_DECISION_BITS_PER_WORD - 1u) /
      GM_GPU_V2_CRT_ROW_DECISION_BITS_PER_WORD;
  if (decision_words == 0u ||
      decision_words > GM_GPU_V2_MAX_CRT_FRONTIER_ROW_WORDS) {
    throw std::runtime_error(
        "CRT frontier empty-row bitmap exceeds result storage");
  }
  std::vector<std::uint32_t> empty_row_words(decision_words, 0u);
  const bool certified_frontier =
      pipeline->persistent_edge_frontier_ready &&
      pipeline->crt_two_anchor_frontier_enabled;
  if (certified_frontier) {
    if (pipeline->host_persistent_edge_row_dispositions.size() != rows ||
        pipeline->host_persistent_edge_covered_rows +
                pipeline->host_persistent_edge_fallback_rows != rows) {
      throw std::runtime_error(
          "exact empty-row classifier lacks conserved certificates");
    }
    if (pipeline->host_persistent_edge_covered_rows == rows) {
      if (!std::all_of(
              pipeline->host_persistent_edge_row_dispositions.begin(),
              pipeline->host_persistent_edge_row_dispositions.end(),
              [](std::uint32_t value) { return value == 1u; })) {
        throw std::runtime_error(
            "exact empty-row classifier found inconsistent covered rows");
      }
      return empty_row_words;
    }
  }
  const std::size_t bitmap_words =
      static_cast<std::size_t>(rows) * pipeline->bitmap_words;
  std::vector<std::uint32_t> probable_bitmaps(bitmap_words, 0u);
  CUDA_CHECK(cudaMemcpy(
      probable_bitmaps.data(),
      pipeline->device_prime_bitmaps,
      bitmap_words *
          sizeof(std::uint32_t),
      cudaMemcpyDeviceToHost));

  MpzValue base;
  MpzValue step;
  MpzValue hazard;
  MpzValue row_base;
  MpzValue candidate;
  import_words(base.value, job.base);
  import_words(step.value, job.step);
  std::uint64_t counted_positives = 0u;
  for (std::uint32_t local_row = 0u;
       local_row < rows;
       ++local_row) {
    if (cancellation_requested())
      return {};
    const std::uint64_t absolute_hazard =
        job.crt_geometry.hazard_index + local_row;
    mpz_import(hazard.value,
               1u,
               -1,
               sizeof(absolute_hazard),
               0,
               0,
               &absolute_hazard);
    mpz_mul(row_base.value, hazard.value, step.value);
    mpz_add(row_base.value, row_base.value, base.value);
    mpz_add_ui(
        row_base.value, row_base.value, job.crt_geometry.scan_begin);

    const std::uint32_t *const row =
        probable_bitmaps.data() +
        static_cast<std::size_t>(local_row) *
            pipeline->bitmap_words;
    const bool certified_nonempty =
        certified_frontier &&
        pipeline->host_persistent_edge_row_dispositions[local_row] == 1u;
    const gapminer::gpu::cuda::ExactFrontierRowClassification
        classification =
            gapminer::gpu::cuda::classify_exact_frontier_row(
                row,
                pipeline->bitmap_words,
                pipeline->window_size,
                [&](std::uint32_t local_offset) {
          if (certified_nonempty)
            return true;
          mpz_set(candidate.value, row_base.value);
          mpz_add_ui(candidate.value, candidate.value, local_offset);
          return mpz_probab_prime_p(candidate.value, 25) > 0;
        });
    counted_positives += classification.raw_positive_count;
    if (certified_nonempty && !classification.exact_nonempty) {
      throw std::runtime_error(
          "certified nonempty row lacks a positive bitmap witness");
    }
    if (!classification.exact_nonempty) {
      empty_row_words[
          local_row / GM_GPU_V2_CRT_ROW_DECISION_BITS_PER_WORD] |=
          UINT32_C(1) <<
          (local_row % GM_GPU_V2_CRT_ROW_DECISION_BITS_PER_WORD);
    }
  }
  if (counted_positives != pipeline->host_positive_count) {
    throw std::runtime_error(
        "CRT frontier exact row classifier differs from the PRP counter");
  }
  const std::uint32_t used_last_bits =
      rows % GM_GPU_V2_CRT_ROW_DECISION_BITS_PER_WORD;
  if (used_last_bits != 0u) {
    const std::uint32_t valid_mask =
        (UINT32_C(1) << used_last_bits) - 1u;
    if ((empty_row_words.back() & ~valid_mask) != 0u) {
      throw std::runtime_error(
          "CRT frontier row bitmap set an unused high bit");
    }
  }
  return empty_row_words;
}

std::vector<gm_gpu_candidate_record_v2>
collect_positive_records_full_bitmap(
    Pipeline *pipeline,
    const gm_gpu_job_v2 &job,
    std::uint32_t tested_candidates,
    std::uint64_t batch_origin,
    std::uint32_t batch_hazards,
    std::uint32_t candidate_offset_bias,
    const std::atomic<std::uint64_t> *cancel_generation) {
  (void)tested_candidates;
  const auto cancellation_requested = [&]() {
    return cancel_generation != nullptr &&
           cancel_generation->load(
               std::memory_order_acquire) ==
               job.work.generation;
  };
  const auto compaction_started =
      std::chrono::steady_clock::now();
  if (pipeline == nullptr ||
      candidate_offset_bias >
          (std::numeric_limits<std::uint32_t>::max)() -
              pipeline->window_size) {
    throw std::invalid_argument(
        "positive-record coordinate bias exceeds uint32");
  }
  const std::uint64_t predicate_mismatches_before =
      endpoint_predicate_mismatches.load(
          std::memory_order_acquire);
  const std::size_t bitmap_size =
      static_cast<std::size_t>(batch_hazards) *
      pipeline->bitmap_words;
  std::vector<std::uint32_t> probable_bitmaps(bitmap_size);
  std::vector<std::uint8_t> selected_mask(batch_hazards);
  std::vector<CandidateDescriptor> provisional(
      pipeline->host_gap_start_count);
  if (bitmap_size != 0u) {
    CUDA_CHECK(cudaMemcpy(
        probable_bitmaps.data(),
        pipeline->device_prime_bitmaps,
        bitmap_size * sizeof(std::uint32_t),
        cudaMemcpyDeviceToHost));
  }
  if (batch_hazards != 0u) {
    CUDA_CHECK(cudaMemcpy(
        selected_mask.data(),
        pipeline->device_selected_hazard_mask,
        selected_mask.size() * sizeof(std::uint8_t),
        cudaMemcpyDeviceToHost));
  }
  if (!provisional.empty()) {
    CUDA_CHECK(cudaMemcpy(
        provisional.data(),
        pipeline->device_gap_start_descriptors,
        provisional.size() * sizeof(CandidateDescriptor),
        cudaMemcpyDeviceToHost));
  }

  std::vector<CandidateDescriptor> probable;
  probable.reserve(pipeline->host_positive_count);
  for (std::uint32_t local_hazard = 0u;
       local_hazard < batch_hazards;
       ++local_hazard) {
    if (cancellation_requested())
      return {};
    if (selected_mask[local_hazard] == 0u)
      continue;
    const std::uint32_t *row =
        probable_bitmaps.data() +
        static_cast<std::size_t>(local_hazard) *
            pipeline->bitmap_words;
    for (std::uint32_t word_index = 0u;
         word_index < pipeline->bitmap_words;
         ++word_index) {
      std::uint32_t word = row[word_index];
      while (word != 0u) {
        std::uint32_t bit = 0u;
        std::uint32_t shifted = word;
        while ((shifted & 1u) == 0u) {
          shifted >>= 1u;
          ++bit;
        }
        const std::uint32_t offset =
            word_index * 32u + bit;
        if (offset >= pipeline->window_size)
          break;
        probable.push_back(CandidateDescriptor{
            batch_origin + local_hazard,
            offset,
            local_hazard});
        word &= word - 1u;
      }
    }
  }
  if (probable.size() != pipeline->host_positive_count) {
    throw std::runtime_error(
        "CUDA positive counter differs from its probable-prime bitmap");
  }

  MpzValue base;
  MpzValue step;
  MpzValue shifted_hash;
  MpzValue hazard;
  MpzValue candidate;
  MpzValue adder;
  import_words(base.value, job.base);
  mpz_add_ui(base.value, base.value, candidate_offset_bias);
  import_words(step.value, job.step);
  import_hash(shifted_hash.value, job.work);
  mpz_mul_2exp(
      shifted_hash.value,
      shifted_hash.value,
      job.work.shift);

  const auto global_position =
      [&](const CandidateDescriptor &descriptor) {
        return static_cast<std::uint64_t>(
                   descriptor.reserved) *
                   pipeline->window_size +
               descriptor.offset;
      };
  const auto reconstruct =
      [&](mpz_t output,
          const CandidateDescriptor &descriptor,
          mpz_t hazard_value,
          mpz_t delta_value) {
        mpz_import(hazard_value,
                   1u,
                   -1,
                   sizeof(descriptor.hazard),
                   0,
                   0,
                   &descriptor.hazard);
        mpz_mul(delta_value, hazard_value, step.value);
        mpz_set(output, base.value);
        mpz_add(output, output, delta_value);
        mpz_add_ui(output, output, descriptor.offset);
      };

  /*
   * Sparse exact blocker repair.
   *
   * A base-2 pseudoprime cannot be used as a gap barrier.  Instead of
   * re-running GMP on every base-2 positive, greedily confirm a blocker near
   * the right edge of each [start,start+minimum_gap) interval.  One confirmed
   * q invalidates every earlier start in (q-minimum_gap,q).  A failed q is
   * cached as a pseudoprime and the search moves left, so arbitrary chains of
   * false blockers are handled.  A start is never discarded without a
   * confirmed q; unresolved neighborhoods fail open.
   *
   * A blocker only needs to satisfy the endpoint constructor used by PoW:
   * mpz_nextprime(q-2)==q.  Re-running mpz_probab_prime_p(q,25) first is
   * redundant for this purpose and used to double the cost of every anchor.
   * A rejected endpoint is never assumed to be a composite start; ambiguous
   * starts remain fail-open and are checked by the full predicate below.
   *
   * The normal no-pseudoprime path first chooses the same greedy right-edge
   * anchors as the serial sweep and verifies those independent integers in
   * parallel.  The serial sweep then consumes the certified cache and repairs
   * any failed anchor by walking left.  Thus parallelism changes scheduling,
   * not the rejection proof.
   */
  std::vector<std::int8_t> blocker_state(
      probable.size(), -1);
  std::uint32_t bridge_checks = 0u;
  std::uint32_t gmp_anchor_tests = 0u;
  std::uint32_t confirmed_blockers = 0u;
  std::uint32_t rejected_anchor_pseudoprimes = 0u;
  std::size_t compaction_workers_granted = 0u;
  CompactionPoolRunStats compaction_pool_stats;
  MpzValue anchor;
  MpzValue anchor_minus_two;
  MpzValue endpoint;
  MpzValue hazard_value;
  MpzValue delta_value;
  const auto confirm_blocker =
      [&](std::size_t index) {
        if (blocker_state[index] >= 0)
          return blocker_state[index] == 1;
        reconstruct(anchor.value,
                    probable[index],
                    hazard_value.value,
                    delta_value.value);
        ++gmp_anchor_tests;
        const bool confirmed = confirmed_gap_endpoint(
            *pipeline,
            anchor.value,
            anchor_minus_two.value,
            endpoint.value);
        blocker_state[index] = confirmed ? 1 : 0;
        if (confirmed)
          ++confirmed_blockers;
        else
          ++rejected_anchor_pseudoprimes;
        return confirmed;
      };

  std::vector<CandidateDescriptor> fail_open;
  fail_open.reserve(
      static_cast<std::size_t>(
          pipeline->host_gap_start_count) + 16u);
  std::size_t observation = 0u;
  bool run_active = false;
  std::size_t run_begin = 0u;
  std::vector<std::pair<std::size_t, std::size_t>>
      selected_runs;
  for (std::uint32_t local_hazard = 0u;
       local_hazard < batch_hazards;
       ++local_hazard) {
    const std::size_t row_begin = observation;
    while (observation < probable.size() &&
           probable[observation].reserved == local_hazard) {
      ++observation;
    }
    if (pipeline->options.external_crt_independent_gap_rows) {
      const bool certified_no_gap =
          pipeline->persistent_edge_frontier_ready &&
          pipeline->crt_two_anchor_frontier_enabled &&
          pipeline->host_persistent_edge_row_dispositions[local_hazard] == 1u;
      if (selected_mask[local_hazard] != 0u &&
          !certified_no_gap)
        selected_runs.emplace_back(row_begin, observation);
      continue;
    }
    if (selected_mask[local_hazard] == 0u) {
      if (run_active)
        selected_runs.emplace_back(run_begin, row_begin);
      run_active = false;
      continue;
    }
    if (!run_active) {
      run_begin = row_begin;
      run_active = true;
    }
  }
  if (!pipeline->options.external_crt_independent_gap_rows &&
      run_active)
    selected_runs.emplace_back(run_begin, observation);
  if (observation != probable.size())
    throw std::runtime_error(
        "CUDA probable-prime rows are not ordered");

  /*
   * E03c6 full prime graph.
   *
   * The legacy collector spends almost all of its wall time asking
   * mpz_nextprime() the same local question independently for hundreds of
   * base-2 positives.  Under the pinned GMP-6.3.0 contract, classify the
   * complete resident positive set once with the already differential-tested
   * CUDA predicate, then derive every interior gap edge by adjacency.  Only
   * the final probable prime of each selected run lacks a right-hand witness
   * in the finite bitmap and therefore pays the canonical next-prime repair.
   *
   * This is deliberately opt-in until the external exhaustive replay and a
   * production shadow corpus have both passed.  Any unsupported operand,
   * unknown verdict, arithmetic error, or shadow mismatch falls through to
   * the canonical collector below.
   */
  if (full_prime_graph_enabled() &&
      endpoint_predicate_mode() ==
          EndpointPredicateMode::kCudaGmp630 &&
      !probable.empty()) {
    constexpr std::size_t kGraphChunkCandidates = 4096u;
    std::vector<std::uint8_t> exact_prime(
        probable.size(), 0u);
    MpzValue graph_hazard;
    MpzValue graph_delta;
    bool graph_exact = true;
    const char *graph_fallback_reason = "none";
    bool shadow =
        !external_exact_prime_graph_oracle() &&
        shadow_every_endpoint_predicate();
    std::uint64_t classified_candidates = 0u;
    std::uint64_t classifier_chunks = 0u;
    std::uint64_t unknowns = 0u;
    for (const auto &run : selected_runs) {
      if (run.first > run.second ||
          run.second > probable.size()) {
        graph_exact = false;
        graph_fallback_reason = "invalid_run_bounds";
        break;
      }
      for (std::size_t chunk_begin = run.first;
           chunk_begin < run.second;
           chunk_begin += kGraphChunkCandidates) {
        if (cancellation_requested())
          return {};
        const std::size_t chunk_end =
            std::min<std::size_t>(
                run.second,
                chunk_begin + kGraphChunkCandidates);
        std::vector<std::unique_ptr<MpzValue>> graph_storage;
        std::vector<mpz_srcptr> graph_inputs;
        graph_storage.reserve(chunk_end - chunk_begin);
        graph_inputs.reserve(chunk_end - chunk_begin);
        for (std::size_t index = chunk_begin;
             index < chunk_end;
             ++index) {
          graph_storage.emplace_back(
              std::make_unique<MpzValue>());
          reconstruct(graph_storage.back()->value,
                      probable[index],
                      graph_hazard.value,
                      graph_delta.value);
          if (!supports_cuda_gmp630_endpoint(
                  *pipeline,
                  graph_storage.back()->value)) {
            graph_exact = false;
            graph_fallback_reason = "unsupported_operand";
            break;
          }
          graph_inputs.push_back(
              graph_storage.back()->value);
        }
        if (!graph_exact)
          break;

        std::vector<Gmp630PrpClassification>
            classifications;
        {
          std::lock_guard<std::mutex> classifier_lock(
              gmp630_classifier_runtime_mutex_for_device(
                  job.work.device_index));
          std::shared_lock<std::shared_mutex> execution_lock(
              pipeline_runtime_mutex);
          classifications =
              pipeline->classify_gmp630_candidates(
                  graph_inputs);
        }
        ++classifier_chunks;
        const std::uint64_t graph_batch =
            ++pipeline->gmp630_prp_batch_calls;
        if (!external_exact_prime_graph_oracle() &&
            (graph_batch == 1u ||
             (graph_batch & 0xffu) == 0u)) {
          shadow = true;
        }
        if (classifications.size() !=
            graph_inputs.size()) {
          graph_exact = false;
          graph_fallback_reason = "classification_size";
          break;
        }
        for (std::size_t local_index = 0u;
             local_index < classifications.size();
             ++local_index) {
          const Gmp630PrpClassification &classification =
              classifications[local_index];
          if (classification.source_index != local_index ||
              classification.verdict ==
                  Gmp630PrpVerdict::Unknown ||
              classification.verdict ==
                  Gmp630PrpVerdict::ArithmeticError) {
            ++unknowns;
            graph_exact = false;
            graph_fallback_reason =
                classification.source_index != local_index
                    ? "classification_source_index"
                    : (classification.verdict ==
                               Gmp630PrpVerdict::Unknown
                           ? "classification_unknown"
                           : "classification_arithmetic_error");
            continue;
          }
          exact_prime[chunk_begin + local_index] =
              classification.verdict ==
                      Gmp630PrpVerdict::Gmp630Probable
                  ? 1u
                  : 0u;
        }
        classified_candidates += graph_inputs.size();
        if (!graph_exact)
          break;
      }
      if (!graph_exact)
        break;
    }

    endpoint_cuda_batches.fetch_add(
        classifier_chunks, std::memory_order_relaxed);
    endpoint_cuda_candidates.fetch_add(
        classified_candidates, std::memory_order_relaxed);
    endpoint_cuda_unknowns.fetch_add(
        unknowns, std::memory_order_relaxed);

    if (graph_exact) {
      const bool do_shadow =
          !external_exact_prime_graph_oracle() && shadow;
      if (do_shadow) {
        std::uint64_t mismatches = 0u;
        for (const auto &run : selected_runs) {
          for (std::size_t index = run.first;
               index < run.second;
               ++index) {
            reconstruct(graph_hazard.value,
                        probable[index],
                        graph_delta.value,
                        adder.value);
            const bool canonical =
                mpz_probab_prime_p(
                    graph_hazard.value, 25) != 0;
            if (canonical != (exact_prime[index] != 0u))
              ++mismatches;
          }
        }
        endpoint_canonical_shadow_calls.fetch_add(
            classified_candidates, std::memory_order_relaxed);
        endpoint_cuda_shadow_candidates.fetch_add(
            classified_candidates, std::memory_order_relaxed);
        if (mismatches != 0u) {
          endpoint_predicate_mismatches.fetch_add(
              mismatches, std::memory_order_relaxed);
          endpoint_fast_predicate_disabled.store(
              true, std::memory_order_release);
          graph_exact = false;
          graph_fallback_reason = "shadow_mismatch";
        }
      }

      if (graph_exact) {
        std::vector<CandidateDescriptor> retained;
        retained.reserve(probable.size());
        std::uint32_t tail_repairs = 0u;
        MpzValue tail_candidate;
        MpzValue tail_endpoint;
        MpzValue tail_gap;
        for (const auto &run : selected_runs) {
          std::vector<std::size_t> primes_in_run;
          primes_in_run.reserve(run.second - run.first);
          for (std::size_t index = run.first;
               index < run.second;
               ++index) {
            if (exact_prime[index] != 0u)
              primes_in_run.push_back(index);
          }
          for (std::size_t rank = 0u;
               rank < primes_in_run.size();
               ++rank) {
            const std::size_t index = primes_in_run[rank];
            bool qualifies = false;
            if (rank + 1u < primes_in_run.size()) {
              qualifies =
                  global_position(
                      probable[primes_in_run[rank + 1u]]) -
                      global_position(probable[index]) >=
                  pipeline->compaction_minimum_gap;
            } else {
              ++tail_repairs;
              reconstruct(tail_candidate.value,
                          probable[index],
                          graph_hazard.value,
                          graph_delta.value);
              mpz_nextprime(
                  tail_endpoint.value,
                  tail_candidate.value);
              mpz_sub(tail_gap.value,
                      tail_endpoint.value,
                      tail_candidate.value);
              qualifies =
                  mpz_cmp_ui(
                      tail_gap.value,
                      pipeline->compaction_minimum_gap) >= 0;
            }
            if (qualifies)
              retained.push_back(probable[index]);
          }
        }

        std::vector<gm_gpu_candidate_record_v2> records;
        records.reserve(retained.size());
        MpzValue record_candidate;
        MpzValue record_adder;
        MpzValue record_hazard;
        MpzValue record_delta;
        for (const CandidateDescriptor &descriptor : retained) {
          reconstruct(record_candidate.value,
                      descriptor,
                      record_hazard.value,
                      record_delta.value);
          mpz_sub(record_adder.value,
                  record_candidate.value,
                  shifted_hash.value);
          if (mpz_sgn(record_adder.value) < 0 ||
              mpz_sizeinbase(record_adder.value, 2) >
                  job.work.shift) {
            throw std::runtime_error(
                "full prime graph candidate escaped the shift interval");
          }
          CandidateDescriptor wire_descriptor = descriptor;
          wire_descriptor.offset += candidate_offset_bias;
          gm_gpu_candidate_record_v2 record;
          initialize_candidate(
              &record,
              job,
              wire_descriptor,
              static_cast<std::uint32_t>(records.size()),
              record_candidate.value,
              record_adder.value);
          records.push_back(record);
        }

        pipeline->host_gap_bridge_checks =
            static_cast<std::uint32_t>(probable.size());
        pipeline->host_gap_gmp_anchor_tests = tail_repairs;
        pipeline->host_gap_confirmed_blockers =
            static_cast<std::uint32_t>(
                probable.size() - retained.size());
        pipeline->host_gap_rejected_anchor_pseudoprimes = 0u;
        pipeline->host_gap_fail_open_start_checks = tail_repairs;
        pipeline->host_gap_hidden_start_repairs = 0u;
        pipeline->host_gap_provisional_start_rejections = 0u;
        pipeline->host_gap_final_start_count =
            static_cast<std::uint32_t>(records.size());
        pipeline->host_gap_compaction_seconds =
            std::chrono::duration<double>(
                std::chrono::steady_clock::now() -
                compaction_started).count();
        if (crt_causal_trace_enabled()) {
          std::ostringstream trace;
          trace << "CUDA_CRT_FULL_GRAPH"
                << " probable=" << probable.size()
                << " selected_candidates="
                << classified_candidates
                << " chunks=" << classifier_chunks
                << " shadow=" << (do_shadow ? 1 : 0)
                << " tail_repairs=" << tail_repairs
                << " retained=" << records.size()
                << " collect_s="
                << pipeline->host_gap_compaction_seconds;
          write_crt_causal_trace(trace.str());
        }
        return records;
      }
    }
    if (crt_causal_trace_enabled()) {
      std::ostringstream trace;
      trace << "CUDA_CRT_FULL_GRAPH_FALLBACK"
            << " reason=" << graph_fallback_reason
            << " probable=" << probable.size()
            << " selected_runs=" << selected_runs.size()
            << " classified=" << classified_candidates
            << " chunks=" << classifier_chunks
            << " unknowns=" << unknowns;
      write_crt_causal_trace(trace.str());
    }
  } else if (full_prime_graph_enabled() &&
             !probable.empty() &&
             crt_causal_trace_enabled()) {
    std::ostringstream trace;
    trace << "CUDA_CRT_FULL_GRAPH_FALLBACK"
          << " reason=predicate_mode"
          << " mode="
          << static_cast<unsigned>(endpoint_predicate_mode())
          << " probable=" << probable.size();
    write_crt_causal_trace(trace.str());
  }

  /*
   * Preselect the anchors that the serial greedy sweep would use when they
   * all confirm.  If one fails, process_run() below follows the original
   * right-to-left repair path using the same blocker_state cache.
   */
  std::vector<std::size_t> parallel_anchors;
  for (const auto &run : selected_runs) {
    std::size_t start = run.first;
    while (start < run.second) {
      const std::uint64_t start_position =
          global_position(probable[start]);
      std::size_t upper = start + 1u;
      while (upper < run.second &&
             global_position(probable[upper]) -
                     start_position <
                 pipeline->compaction_minimum_gap) {
        ++upper;
      }
      if (upper <= start + 1u) {
        ++start;
        continue;
      }
      const std::size_t blocker = upper - 1u;
      parallel_anchors.push_back(blocker);
      start = blocker;
    }
  }
  std::sort(parallel_anchors.begin(), parallel_anchors.end());
  parallel_anchors.erase(
      std::unique(
          parallel_anchors.begin(), parallel_anchors.end()),
      parallel_anchors.end());

  if (!parallel_anchors.empty()) {
    CompactionWorkerLease worker_lease(
        parallel_anchors.size(),
        cancel_generation,
        job.work.generation);
    const std::size_t worker_count =
        worker_lease.count();
    if (worker_count == 0u)
      return {};
    compaction_workers_granted = worker_count;
    std::atomic<std::size_t> next_anchor{0u};
    const auto run_worker = [&]() {
        CompactionGmpScratch &scratch =
            compaction_gmp_scratch();
        mpz_set(scratch.base.value, base.value);
        mpz_set(scratch.step.value, step.value);
        for (;;) {
          if (cancellation_requested())
            break;
          const std::size_t selected =
              next_anchor.fetch_add(
                  1u, std::memory_order_relaxed);
          if (selected >= parallel_anchors.size())
            break;
          const std::size_t index =
              parallel_anchors[selected];
          const CandidateDescriptor &descriptor =
              probable[index];
          mpz_import(scratch.hazard.value,
                     1u,
                     -1,
                     sizeof(descriptor.hazard),
                     0,
                     0,
                     &descriptor.hazard);
          mpz_mul(scratch.delta.value,
                  scratch.hazard.value,
                  scratch.step.value);
          mpz_set(scratch.anchor.value, scratch.base.value);
          mpz_add(scratch.anchor.value,
                  scratch.anchor.value,
                  scratch.delta.value);
          mpz_add_ui(scratch.anchor.value,
                     scratch.anchor.value,
                     descriptor.offset);
          blocker_state[index] =
              confirmed_gap_endpoint(
                  *pipeline,
                  scratch.anchor.value,
                  scratch.before.value,
                  scratch.endpoint.value)
                  ? 1
                  : 0;
        }
    };
    compaction_pool_stats =
        compaction_worker_pool().run(worker_count, run_worker);
    if (cancellation_requested())
      return {};
    gmp_anchor_tests +=
        static_cast<std::uint32_t>(
            parallel_anchors.size());
    for (const std::size_t index : parallel_anchors) {
      if (blocker_state[index] == 1)
        ++confirmed_blockers;
      else
        ++rejected_anchor_pseudoprimes;
    }
  }

  const auto process_run =
      [&](std::size_t begin, std::size_t end) {
        if (begin >= end)
          return;
        std::size_t active_blocker = end;
        for (std::size_t start = begin;
             start < end;
             ++start) {
          const std::uint64_t start_position =
              global_position(probable[start]);
          if (active_blocker < end &&
              active_blocker > start &&
              blocker_state[active_blocker] == 1 &&
              global_position(probable[active_blocker]) -
                      start_position <
                  pipeline->compaction_minimum_gap) {
            ++bridge_checks;
            continue;
          }
          std::size_t upper = start + 1u;
          while (upper < end &&
                 global_position(probable[upper]) -
                         start_position <
                     pipeline->compaction_minimum_gap) {
            ++upper;
          }
          bool blocked = false;
          for (std::size_t candidate = upper;
               candidate > start + 1u;
               --candidate) {
            const std::size_t blocker = candidate - 1u;
            ++bridge_checks;
            if (blocker_state[blocker] == 0)
              continue;
            if (confirm_blocker(blocker)) {
              active_blocker = blocker;
              blocked = true;
              break;
            }
          }
          if (!blocked)
            fail_open.push_back(probable[start]);
        }
      };
  for (const auto &run : selected_runs) {
    if (!cancellation_requested())
      process_run(run.first, run.second);
  }
  if (cancellation_requested())
    return {};

  /*
   * The sparse blocker pass is only a proof of safe rejection.  Resolve its
   * small fail-open set exactly so emitted records are actual Gapcoin starts
   * with a next GMP endpoint at least the conservative threshold away.
   * PoW::evaluate() remains the authoritative difficulty/refinement gate.
   */
  std::vector<CandidateDescriptor> retained;
  retained.reserve(fail_open.size());
  const char *const full_bitmap_lookahead_value =
      std::getenv("GAPMINER_CRT_LOOKAHEAD");
  const bool full_bitmap_lookahead =
      full_bitmap_lookahead_value != nullptr &&
      std::strcmp(full_bitmap_lookahead_value, "1") == 0;
  const std::uint32_t full_bitmap_report_span =
      full_bitmap_lookahead
          ? (pipeline->window_size - 1u) / 2u
          : pipeline->window_size;
  if (full_bitmap_lookahead &&
      (pipeline->window_size < 3u ||
       (pipeline->window_size & 1u) == 0u ||
       job.crt_geometry.scan_begin != 1u ||
       static_cast<std::uint64_t>(full_bitmap_report_span) +
               pipeline->compaction_minimum_gap >
           pipeline->window_size)) {
    throw std::runtime_error(
        "CUDA full-bitmap collector has invalid lookahead geometry");
  }
  MpzValue start_value;
  for (const CandidateDescriptor &descriptor : fail_open) {
    if (cancellation_requested())
      return {};
    if (descriptor.offset >= full_bitmap_report_span)
      continue;
    reconstruct(start_value.value,
                descriptor,
                hazard_value.value,
                delta_value.value);
    if (mpz_probab_prime_p(start_value.value, 25) == 0)
      continue;
    mpz_nextprime(endpoint.value, start_value.value);
    mpz_sub(endpoint.value, endpoint.value, start_value.value);
    if (mpz_cmp_ui(
            endpoint.value,
            pipeline->compaction_minimum_gap) >= 0) {
      retained.push_back(descriptor);
    }
  }

  std::vector<std::uint64_t> provisional_keys;
  provisional_keys.reserve(provisional.size());
  for (const CandidateDescriptor &descriptor : provisional) {
    if (descriptor.reserved >= batch_hazards ||
        descriptor.hazard !=
            batch_origin + descriptor.reserved ||
        descriptor.offset >= pipeline->window_size) {
      throw std::runtime_error(
          "CUDA provisional gap descriptor has invalid geometry");
    }
    provisional_keys.push_back(
        (static_cast<std::uint64_t>(descriptor.reserved) << 32u) |
        descriptor.offset);
  }
  std::sort(provisional_keys.begin(), provisional_keys.end());
  if (std::adjacent_find(
          provisional_keys.begin(),
          provisional_keys.end()) !=
      provisional_keys.end()) {
    throw std::runtime_error(
        "CUDA provisional gap descriptor stream contains duplicates");
  }
  std::vector<std::uint64_t> retained_keys;
  retained_keys.reserve(retained.size());
  for (const CandidateDescriptor &descriptor : retained) {
    retained_keys.push_back(
        (static_cast<std::uint64_t>(descriptor.reserved) << 32u) |
        descriptor.offset);
  }
  std::sort(retained_keys.begin(), retained_keys.end());
  std::uint32_t hidden_repairs = 0u;
  for (const std::uint64_t key : retained_keys) {
    hidden_repairs +=
        !std::binary_search(
             provisional_keys.begin(),
             provisional_keys.end(),
             key)
            ? 1u
            : 0u;
  }
  std::uint32_t provisional_rejections = 0u;
  for (const std::uint64_t key : provisional_keys) {
    provisional_rejections +=
        !std::binary_search(
             retained_keys.begin(),
             retained_keys.end(),
             key)
            ? 1u
            : 0u;
  }

  if (endpoint_predicate_mismatches.load(
          std::memory_order_acquire) !=
      predicate_mismatches_before) {
    /*
     * A parallel anchor exposed a broken fast-path premise.  The global gate
     * is now disabled; discard every decision made in this pass and rebuild
     * the complete bitmap result canonically.
     */
    return collect_positive_records_full_bitmap(
        pipeline,
        job,
        tested_candidates,
        batch_origin,
        batch_hazards,
        candidate_offset_bias,
        cancel_generation);
  }

  std::vector<gm_gpu_candidate_record_v2> records;
  records.reserve(retained.size());
  for (const CandidateDescriptor descriptor : retained) {
    if (descriptor.offset >= pipeline->window_size)
      throw std::runtime_error(
          "CUDA descriptor escaped its window");
    if (descriptor.reserved >= batch_hazards ||
        descriptor.hazard !=
            batch_origin + descriptor.reserved) {
      throw std::runtime_error(
          "CUDA descriptor hazard identity is inconsistent");
    }
    mpz_import(hazard.value,
               1u,
               -1,
               sizeof(descriptor.hazard),
               0,
               0,
               &descriptor.hazard);
    mpz_mul(candidate.value, hazard.value, step.value);
    mpz_add(candidate.value, candidate.value, base.value);
    mpz_add_ui(
        candidate.value,
        candidate.value,
        descriptor.offset);
    mpz_sub(
        adder.value,
        candidate.value,
        shifted_hash.value);
    if (mpz_sgn(adder.value) < 0 ||
        mpz_sizeinbase(adder.value, 2) > job.work.shift) {
      throw std::runtime_error(
          "CUDA candidate adder escaped the shift interval");
    }
    CandidateDescriptor wire_descriptor = descriptor;
    wire_descriptor.offset += candidate_offset_bias;
    gm_gpu_candidate_record_v2 record;
    initialize_candidate(
        &record,
        job,
        wire_descriptor,
        static_cast<std::uint32_t>(records.size()),
        candidate.value,
        adder.value);
    records.push_back(record);
  }
  pipeline->host_gap_bridge_checks =
      bridge_checks;
  pipeline->host_gap_gmp_anchor_tests =
      gmp_anchor_tests;
  pipeline->host_gap_confirmed_blockers =
      confirmed_blockers;
  pipeline->host_gap_rejected_anchor_pseudoprimes =
      rejected_anchor_pseudoprimes;
  pipeline->host_gap_fail_open_start_checks =
      static_cast<std::uint32_t>(fail_open.size());
  pipeline->host_gap_hidden_start_repairs =
      hidden_repairs;
  pipeline->host_gap_provisional_start_rejections =
      provisional_rejections;
  pipeline->host_gap_final_start_count =
      static_cast<std::uint32_t>(records.size());
  pipeline->host_gap_compaction_seconds =
      std::chrono::duration<double>(
          std::chrono::steady_clock::now() -
          compaction_started).count();
  const char *trace =
      std::getenv("GAPMINER_COMPACTION_TRACE");
  if (trace != nullptr && std::strcmp(trace, "1") == 0) {
    std::lock_guard<std::mutex> trace_lock(
        compaction_trace_mutex);
    std::cerr
        << "CUDA_GAP_COMPACTION"
        << " base2_positive=" << probable.size()
        << " provisional_starts=" << provisional.size()
        << " bridge_checks=" << bridge_checks
        << " gmp_anchor_tests=" << gmp_anchor_tests
        << " confirmed_blockers=" << confirmed_blockers
         << " removed_pseudoprimes="
         << rejected_anchor_pseudoprimes
         << " endpoint_predicate="
         << endpoint_predicate_name()
         << " endpoint_fast_calls="
         << endpoint_fast_predicate_calls.load(
                std::memory_order_relaxed)
         << " endpoint_shadow_calls="
         << endpoint_canonical_shadow_calls.load(
                std::memory_order_relaxed)
         << " endpoint_mismatches="
         << endpoint_predicate_mismatches.load(
                std::memory_order_relaxed)
         << " compaction_logical_processors="
         << compaction_worker_budget.logical_processors()
         << " compaction_worker_capacity="
         << compaction_worker_budget.capacity()
         << " compaction_worker_override_applied="
         << (compaction_worker_budget.override_applied() ? 1 : 0)
         << " compaction_worker_override_invalid="
         << (compaction_worker_budget.override_invalid() ? 1 : 0)
         << " compaction_workers_granted="
         << compaction_workers_granted
         << " compaction_pool_tasks="
         << compaction_pool_stats.pool_tasks
         << " compaction_pool_dispatch_us="
         << compaction_pool_stats.dispatch_microseconds
         << " compaction_pool_wait_us="
         << compaction_pool_stats.wait_microseconds
         << " fail_open_start_checks=" << fail_open.size()
        << " hidden_start_repairs=" << hidden_repairs
         << " final_gap_starts=" << records.size()
         << " sieve_gpu_seconds="
         << pipeline->last_sieve_gpu_seconds
         << " prp_gpu_seconds="
         << pipeline->last_fermat_gpu_seconds
         << " host_compaction_seconds="
         << pipeline->host_gap_compaction_seconds
        << '\n';
  }
  return records;
}

/*
 * Stage-1 sparse compaction.
 *
 * The GPU selects greedy right-edge anchors and provisional tails while its
 * base-2-positive bitmap is resident.  In the common all-anchor-confirmed
 * case the host receives only those sparse descriptors.  A failed anchor,
 * an overflow, or any descriptor/shadow invariant falls back to the older
 * complete-bitmap repair path above.  This deliberately favours coverage over
 * speed until the local-neighbourhood repair stage is implemented.
 */
std::vector<gm_gpu_candidate_record_v2>
collect_positive_records(
    Pipeline *pipeline,
    const gm_gpu_job_v2 &job,
    std::uint32_t device_index,
    std::uint32_t tested_candidates,
    std::uint64_t batch_origin,
    std::uint32_t batch_hazards,
    std::uint32_t candidate_offset_bias,
    const std::atomic<std::uint64_t> *cancel_generation) {
  const auto cancellation_requested = [&]() {
    return cancel_generation != nullptr &&
           cancel_generation->load(
               std::memory_order_acquire) ==
               job.work.generation;
  };
  const auto fallback = [&]() {
    ++pipeline->host_gap_sparse_fallbacks;
    return collect_positive_records_full_bitmap(
        pipeline,
        job,
        tested_candidates,
        batch_origin,
        batch_hazards,
        candidate_offset_bias,
        cancel_generation);
  };
  const auto started = std::chrono::steady_clock::now();
  if (pipeline == nullptr ||
      candidate_offset_bias >
          (std::numeric_limits<std::uint32_t>::max)() -
              pipeline->window_size) {
    throw std::invalid_argument(
        "positive-record coordinate bias exceeds uint32");
  }
  if (job.work.device_index != device_index) {
    throw std::runtime_error(
        "positive-record collector received mismatched CUDA device");
  }
  const std::uint64_t predicate_mismatches_before =
      endpoint_predicate_mismatches.load(
          std::memory_order_acquire);
  if (cancellation_requested())
    return {};
  const char *const row_score_trace =
      std::getenv("GAPMINER_ROW_SCORE_TRACE");
  if (row_score_trace != nullptr &&
      std::strcmp(row_score_trace, "1") == 0) {
    static std::atomic<std::uint64_t> traced_batches{0u};
    if (traced_batches.fetch_add(
            1u, std::memory_order_relaxed) < 500u) {
      if (pipeline->host_row_candidate_counts.size() <
          batch_hazards) {
        throw std::runtime_error(
            "row-score trace lacks sieve candidate counts");
      }
      const std::size_t words =
          static_cast<std::size_t>(batch_hazards) *
          pipeline->bitmap_words;
      std::vector<std::uint32_t> positives(words);
      std::vector<std::uint32_t> sieve_scores(batch_hazards);
      std::vector<std::uint8_t> selected(batch_hazards);
      CUDA_CHECK(cudaMemcpy(
          positives.data(), pipeline->device_prime_bitmaps,
          words * sizeof(std::uint32_t),
          cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(
          sieve_scores.data(),
          pipeline->device_hazard_scores,
          sieve_scores.size() * sizeof(std::uint32_t),
          cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(
          selected.data(),
          pipeline->device_selected_hazard_mask,
          selected.size() * sizeof(std::uint8_t),
          cudaMemcpyDeviceToHost));
      const char *const lookahead_mode =
          std::getenv("GAPMINER_CRT_LOOKAHEAD");
      const bool lookahead =
          lookahead_mode != nullptr &&
          std::strcmp(lookahead_mode, "1") == 0;
      const std::uint32_t report_span = lookahead
          ? (pipeline->window_size - 1u) / 2u
          : pipeline->window_size;
      std::ostringstream trace;
      trace << "CUDA_ROW_SCORE"
            << " generation=" << job.work.generation
            << " origin=" << batch_origin
            << " scan=" << pipeline->window_size
            << " report=" << report_span
            << " rows=";
      for (std::uint32_t row = 0u;
           row < batch_hazards; ++row) {
        std::uint32_t positive_count = 0u;
        std::uint32_t prefix_positive_count = 0u;
        std::uint32_t maximum_gap = 0u;
        std::uint32_t previous =
            (std::numeric_limits<std::uint32_t>::max)();
        const std::uint32_t *const bitmap =
            positives.data() +
            static_cast<std::size_t>(row) *
                pipeline->bitmap_words;
        for (std::uint32_t word_index = 0u;
             word_index < pipeline->bitmap_words;
             ++word_index) {
          std::uint32_t word = bitmap[word_index];
          while (word != 0u) {
            std::uint32_t bit = 0u;
            std::uint32_t shifted = word;
            while ((shifted & 1u) == 0u) {
              shifted >>= 1u;
              ++bit;
            }
            const std::uint32_t offset =
                word_index * 32u + bit;
            if (offset >= pipeline->window_size)
              break;
            ++positive_count;
            if (offset < report_span)
              ++prefix_positive_count;
            if (previous < report_span)
              maximum_gap = (std::max)(
                  maximum_gap, offset - previous);
            previous = offset;
            word &= word - 1u;
          }
        }
        if (row != 0u)
          trace << ';';
        trace << static_cast<unsigned int>(selected[row]) << ':'
              << pipeline->host_row_candidate_counts[row]
              << ':' << prefix_positive_count
              << ':' << positive_count
              << ':' << maximum_gap
              << ':' << (sieve_scores[row] >> 16u);
      }
      std::lock_guard<std::mutex> trace_lock(
          compaction_trace_mutex);
      std::cerr << trace.str() << '\n';
    }
  }
  const char *const band_oracle_trace =
      std::getenv("GAPMINER_BAND_ORACLE_TRACE");
  if (band_oracle_trace != nullptr &&
      std::strcmp(band_oracle_trace, "1") == 0) {
    static std::atomic<std::uint64_t> traced_band_batches{0u};
    if (traced_band_batches.fetch_add(
            1u, std::memory_order_relaxed) < 500u) {
      const char *const lookahead_mode =
          std::getenv("GAPMINER_CRT_LOOKAHEAD");
      if (lookahead_mode == nullptr ||
          std::strcmp(lookahead_mode, "1") != 0) {
        throw std::runtime_error(
            "band oracle requires the certified lookahead layout");
      }
      const std::uint32_t minimum_gap =
          pipeline->compaction_minimum_gap;
      const std::uint32_t report_span =
          (pipeline->window_size - 1u) / 2u;
      if (minimum_gap < 3u || report_span == 0u ||
          pipeline->host_row_candidate_counts.size() <
              batch_hazards) {
        throw std::runtime_error(
            "band oracle received invalid target geometry");
      }
      const std::uint32_t band_width =
          (minimum_gap - 1u) / 2u;
      const std::uint32_t band_count =
          (report_span + band_width - 1u) /
              band_width + 1u;
      if (band_count < 2u || band_count > 8u ||
          static_cast<std::uint64_t>(band_count - 1u) *
              band_width >= pipeline->window_size) {
        throw std::runtime_error(
            "band oracle has no complete anchor layout");
      }
      const std::size_t words =
          static_cast<std::size_t>(batch_hazards) *
          pipeline->bitmap_words;
      std::vector<std::uint32_t> sieve(words);
      std::vector<std::uint32_t> positives(words);
      CUDA_CHECK(cudaMemcpy(
          sieve.data(), pipeline->device_bitmaps,
          words * sizeof(std::uint32_t),
          cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(
          positives.data(), pipeline->device_prime_bitmaps,
          words * sizeof(std::uint32_t),
          cudaMemcpyDeviceToHost));
      const auto bit_count = [](std::uint32_t bits) {
        std::uint32_t count = 0u;
        while (bits != 0u) {
          bits &= bits - 1u;
          ++count;
        }
        return count;
      };
      std::uint64_t full_prp = 0u;
      std::uint64_t planned_prp = 0u;
      std::uint64_t two_anchor_planned_prp = 0u;
      std::uint32_t covered_rows = 0u;
      std::uint32_t two_anchor_covered_rows = 0u;
      for (std::uint32_t row = 0u;
           row < batch_hazards; ++row) {
        const std::uint32_t row_full =
            pipeline->host_row_candidate_counts[row];
        full_prp += row_full;
        std::uint32_t row_probes = 0u;
        std::uint32_t first_anchor = 0u;
        std::uint32_t previous_anchor = 0u;
        bool covered = true;
        const std::uint32_t *const row_sieve =
            sieve.data() + static_cast<std::size_t>(row) *
                pipeline->bitmap_words;
        const std::uint32_t *const row_positives =
            positives.data() + static_cast<std::size_t>(row) *
                pipeline->bitmap_words;
        for (std::uint32_t band = 0u;
             band < band_count; ++band) {
          const std::uint32_t begin = band * band_width;
          const std::uint32_t end = (std::min)(
              pipeline->window_size,
              (band + 1u) * band_width);
          bool found = false;
          for (std::uint32_t word = begin >> 5u;
               word <= (end - 1u) >> 5u;
               ++word) {
            std::uint32_t valid = UINT32_MAX;
            if (word == (begin >> 5u))
              valid &= UINT32_MAX << (begin & 31u);
            if (word == ((end - 1u) >> 5u) &&
                (end & 31u) != 0u)
              valid &= (1u << (end & 31u)) - 1u;
            const std::uint32_t survivors =
                (~row_sieve[word]) & valid;
            const std::uint32_t positive =
                row_positives[word] & survivors;
            if (positive == 0u) {
              row_probes += bit_count(survivors);
              continue;
            }
            std::uint32_t first_bit = 0u;
            while ((positive & (1u << first_bit)) == 0u)
              ++first_bit;
            const std::uint32_t through_first =
                first_bit == 31u
                    ? UINT32_MAX
                    : (1u << (first_bit + 1u)) - 1u;
            row_probes += bit_count(
                survivors & through_first);
            const std::uint32_t anchor =
                (word << 5u) + first_bit;
            if (band == 0u)
              first_anchor = anchor;
            else if (anchor - previous_anchor >= minimum_gap)
              covered = false;
            previous_anchor = anchor;
            found = true;
            break;
          }
          if (!found || !covered) {
            covered = false;
            break;
          }
        }
        if (row_probes > row_full) {
          throw std::runtime_error(
              "band oracle exceeded finite-sieve candidate count");
        }
        if (covered && first_anchor < minimum_gap &&
            previous_anchor >= report_span) {
          ++covered_rows;
          planned_prp += row_probes;
        } else {
          planned_prp += row_full;
        }
        /* A sharper certificate for this R≈D shape needs only one
         * authenticated prime before D and another at/after R, with
         * separation <D.  This is an exhaustive-result oracle only;
         * no live primality work is skipped by this trace. */
        const auto probe_first = [&](std::uint32_t begin,
                                     std::uint32_t end,
                                     std::uint32_t *probes,
                                     std::uint32_t *anchor) {
          *probes = 0u;
          *anchor = UINT32_MAX;
          if (begin >= end)
            return;
          for (std::uint32_t word = begin >> 5u;
               word <= (end - 1u) >> 5u; ++word) {
            std::uint32_t valid = UINT32_MAX;
            if (word == (begin >> 5u))
              valid &= UINT32_MAX << (begin & 31u);
            if (word == ((end - 1u) >> 5u) &&
                (end & 31u) != 0u)
              valid &= (1u << (end & 31u)) - 1u;
            const std::uint32_t survivors =
                (~row_sieve[word]) & valid;
            const std::uint32_t positive =
                row_positives[word] & survivors;
            if (positive == 0u) {
              *probes += bit_count(survivors);
              continue;
            }
            std::uint32_t first_bit = 0u;
            while ((positive & (1u << first_bit)) == 0u)
              ++first_bit;
            const std::uint32_t through_first =
                first_bit == 31u
                    ? UINT32_MAX
                    : (1u << (first_bit + 1u)) - 1u;
            *probes += bit_count(survivors & through_first);
            *anchor = (word << 5u) + first_bit;
            return;
          }
        };
        std::uint32_t left_probes = 0u;
        std::uint32_t right_probes = 0u;
        std::uint32_t left_anchor = UINT32_MAX;
        std::uint32_t right_anchor = UINT32_MAX;
        probe_first(report_span / 2u,
                    (std::min)(minimum_gap, report_span),
                    &left_probes, &left_anchor);
        probe_first(report_span, pipeline->window_size,
                    &right_probes, &right_anchor);
        if (left_probes + right_probes > row_full)
          throw std::runtime_error(
              "two-anchor oracle exceeded finite-sieve candidate count");
        if (left_anchor != UINT32_MAX &&
            right_anchor != UINT32_MAX &&
            left_anchor < minimum_gap &&
            right_anchor >= report_span &&
            right_anchor - left_anchor < minimum_gap) {
          ++two_anchor_covered_rows;
          two_anchor_planned_prp += left_probes + right_probes;
        } else {
          two_anchor_planned_prp += row_full;
        }
      }
      std::lock_guard<std::mutex> trace_lock(
          compaction_trace_mutex);
      std::cerr << "CUDA_BAND_ORACLE"
                << " generation=" << job.work.generation
                << " origin=" << batch_origin
                << " rows=" << batch_hazards
                << " scan=" << pipeline->window_size
                << " report=" << report_span
                << " minimum_gap=" << minimum_gap
                << " bands=" << band_count
                << " covered=" << covered_rows
                << " full_prp=" << full_prp
                << " planned_prp=" << planned_prp
                << " two_anchor_covered=" << two_anchor_covered_rows
                << " two_anchor_planned_prp=" << two_anchor_planned_prp
                << '\n';
    }
  }
  /*
   * E03c3 has already constructed the complete consequence-preserving
   * positive bitmap before this collector runs: exhaustive results outside
   * each authenticated short bracket, its two anchors, and exhaustive whole
   * rows for every fallback/repair.  The older sparse stage-1 descriptors are
   * post-PRP products and cannot describe candidates that were intentionally
   * never materialized.  Reuse the exact full-bitmap collector instead of
   * silently interpreting an empty legacy descriptor stream as no result.
   */
  if (pipeline->persistent_edge_frontier_ready &&
      pipeline->crt_two_anchor_frontier_enabled) {
    if (pipeline->host_persistent_edge_row_dispositions.size() !=
            batch_hazards ||
        pipeline->host_persistent_edge_covered_rows +
                pipeline->host_persistent_edge_fallback_rows !=
            batch_hazards) {
      throw std::runtime_error(
          "two-anchor collector lacks a conserved row certificate");
    }
    if (pipeline->host_persistent_edge_covered_rows ==
        batch_hazards) {
      if (pipeline->host_gap_start_count != 0u ||
          pipeline->host_gap_provisional_count != 0u ||
          !std::all_of(
              pipeline->host_persistent_edge_row_dispositions.begin(),
              pipeline->host_persistent_edge_row_dispositions.end(),
              [](std::uint32_t value) { return value == 1u; })) {
        throw std::runtime_error(
            "two-anchor collector found inconsistent covered rows");
      }
      pipeline->host_gap_bridge_checks = 0u;
      pipeline->host_gap_gmp_anchor_tests = 0u;
      pipeline->host_gap_confirmed_blockers = 0u;
      pipeline->host_gap_rejected_anchor_pseudoprimes = 0u;
      pipeline->host_gap_fail_open_start_checks = 0u;
      pipeline->host_gap_hidden_start_repairs = 0u;
      pipeline->host_gap_provisional_start_rejections = 0u;
      pipeline->host_gap_final_start_count = 0u;
      pipeline->host_gap_compaction_seconds = 0.0;
      return {};
    }
  }
  if (full_prime_graph_enabled() ||
      pipeline->persistent_edge_frontier_ready) {
    return collect_positive_records_full_bitmap(
        pipeline,
        job,
        tested_candidates,
        batch_origin,
        batch_hazards,
        candidate_offset_bias,
        cancel_generation);
  }
  if (pipeline->host_gap_sparse_overflow != 0u ||
      pipeline->host_gap_selected_run_count > batch_hazards ||
      pipeline->host_gap_anchor_count > pipeline->capacity ||
      pipeline->host_gap_provisional_count > pipeline->capacity ||
      pipeline->host_gap_start_count > pipeline->capacity) {
    return fallback();
  }

  std::vector<GapSelectedRun> runs(
      pipeline->host_gap_selected_run_count);
  std::vector<GapSparseDescriptor> anchors(
      pipeline->host_gap_anchor_count);
  std::vector<GapSparseDescriptor> provisionals(
      pipeline->host_gap_provisional_count);
  std::vector<CandidateDescriptor> legacy_provisionals(
      pipeline->host_gap_start_count);
  if (!runs.empty()) {
    CUDA_CHECK(cudaMemcpy(
        runs.data(),
        pipeline->device_gap_selected_runs,
        runs.size() * sizeof(GapSelectedRun),
        cudaMemcpyDeviceToHost));
  }
  if (!anchors.empty()) {
    CUDA_CHECK(cudaMemcpy(
        anchors.data(),
        pipeline->device_gap_anchor_descriptors,
        anchors.size() * sizeof(GapSparseDescriptor),
        cudaMemcpyDeviceToHost));
  }
  if (!provisionals.empty()) {
    CUDA_CHECK(cudaMemcpy(
        provisionals.data(),
        pipeline->device_gap_provisional_descriptors,
        provisionals.size() * sizeof(GapSparseDescriptor),
        cudaMemcpyDeviceToHost));
  }
  /* A sparse descriptor-sized shadow is cheap and catches selector drift. */
  if (!legacy_provisionals.empty()) {
    CUDA_CHECK(cudaMemcpy(
        legacy_provisionals.data(),
        pipeline->device_gap_start_descriptors,
        legacy_provisionals.size() * sizeof(CandidateDescriptor),
        cudaMemcpyDeviceToHost));
  }

  const auto key = [](const CandidateDescriptor &descriptor) {
    return (static_cast<std::uint64_t>(descriptor.reserved) << 32u) |
           descriptor.offset;
  };
  const auto descriptor_valid =
      [&](const CandidateDescriptor &descriptor) {
        return descriptor.reserved < batch_hazards &&
               descriptor.hazard ==
                   batch_origin + descriptor.reserved &&
               descriptor.offset < pipeline->window_size;
      };
  bool invalid = false;
  for (std::size_t index = 0u; index < runs.size(); ++index) {
    const GapSelectedRun &run = runs[index];
    if (run.first_hazard >= run.end_hazard ||
        run.end_hazard > batch_hazards ||
        (index != 0u &&
         (runs[index - 1u].end_hazard > run.first_hazard ||
          (!pipeline->options.external_crt_independent_gap_rows &&
           runs[index - 1u].end_hazard == run.first_hazard)))) {
      invalid = true;
      break;
    }
  }
  const auto sparse_valid =
      [&](const GapSparseDescriptor &descriptor) {
        return descriptor.run_id < runs.size() &&
               descriptor_valid(descriptor.candidate) &&
               descriptor.candidate.reserved >=
                   runs[descriptor.run_id].first_hazard &&
               descriptor.candidate.reserved <
                   runs[descriptor.run_id].end_hazard &&
               (descriptor.flags & ~kGapSparseOpenTail) == 0u;
      };
  for (const GapSparseDescriptor &descriptor : anchors)
    invalid = invalid || !sparse_valid(descriptor);
  for (const GapSparseDescriptor &descriptor : provisionals)
    invalid = invalid || !sparse_valid(descriptor);
  if (invalid)
    return fallback();

  const auto sparse_less = [&](const GapSparseDescriptor &left,
                               const GapSparseDescriptor &right) {
    if (left.run_id != right.run_id)
      return left.run_id < right.run_id;
    return key(left.candidate) < key(right.candidate);
  };
  std::sort(anchors.begin(), anchors.end(), sparse_less);
  std::sort(provisionals.begin(), provisionals.end(), sparse_less);
  const auto sparse_duplicate = [&](const std::vector<GapSparseDescriptor> &v) {
    for (std::size_t index = 1u; index < v.size(); ++index) {
      if (v[index - 1u].run_id == v[index].run_id &&
          key(v[index - 1u].candidate) == key(v[index].candidate))
        return true;
    }
    return false;
  };
  if (sparse_duplicate(anchors) || sparse_duplicate(provisionals))
    return fallback();

  std::vector<std::uint64_t> sparse_keys;
  sparse_keys.reserve(provisionals.size());
  for (const GapSparseDescriptor &descriptor : provisionals)
    sparse_keys.push_back(key(descriptor.candidate));
  std::sort(sparse_keys.begin(), sparse_keys.end());
  std::vector<std::uint64_t> shadow_keys;
  shadow_keys.reserve(legacy_provisionals.size());
  for (const CandidateDescriptor &descriptor : legacy_provisionals) {
    if (!descriptor_valid(descriptor)) {
      invalid = true;
      break;
    }
    shadow_keys.push_back(key(descriptor));
  }
  std::sort(shadow_keys.begin(), shadow_keys.end());
  if (invalid || sparse_keys != shadow_keys) {
    ++pipeline->host_gap_sparse_shadow_mismatches;
    return fallback();
  }

  MpzValue base;
  MpzValue step;
  MpzValue shifted_hash;
  import_words(base.value, job.base);
  mpz_add_ui(base.value, base.value, candidate_offset_bias);
  import_words(step.value, job.step);
  import_hash(shifted_hash.value, job.work);
  mpz_mul_2exp(
      shifted_hash.value,
      shifted_hash.value,
      job.work.shift);
  const auto reconstruct =
      [&](mpz_t output,
          const CandidateDescriptor &descriptor,
          mpz_t hazard_value,
          mpz_t delta_value) {
        mpz_import(hazard_value,
                   1u,
                   -1,
                   sizeof(descriptor.hazard),
                   0,
                   0,
                   &descriptor.hazard);
        mpz_mul(delta_value, hazard_value, step.value);
        mpz_set(output, base.value);
        mpz_add(output, output, delta_value);
        mpz_add_ui(output, output, descriptor.offset);
      };

  std::vector<std::int8_t> anchor_state(anchors.size(), -1);
  std::size_t compaction_workers_granted = 0u;
  CompactionPoolRunStats compaction_pool_stats;
  bool cuda_endpoint_attempted = false;
  bool cuda_endpoint_shadowed = false;
  std::uint64_t cuda_endpoint_batch = 0u;

  /*
   * Canonical classifier used both by the ordinary path and by the mandatory
   * first/periodic shadow of the CUDA predicate.  It reconstructs values in
   * each worker so no mpz object crosses a thread boundary.
   */
  const auto classify_anchors_canonically =
      [&](std::vector<std::int8_t> *states) {
    CompactionWorkerLease lease(
        anchors.size(),
        cancel_generation,
        job.work.generation);
    const std::size_t worker_count = lease.count();
    if (worker_count == 0u)
      return false;
    compaction_workers_granted = worker_count;
    std::atomic<std::size_t> next{0u};
    const auto worker = [&]() {
      CompactionGmpScratch &scratch =
          compaction_gmp_scratch();
      mpz_set(scratch.base.value, base.value);
      mpz_set(scratch.step.value, step.value);
      for (;;) {
        if (cancellation_requested())
          return;
        const std::size_t index = next.fetch_add(
            1u, std::memory_order_relaxed);
        if (index >= anchors.size())
          return;
        const CandidateDescriptor &descriptor =
            anchors[index].candidate;
        mpz_import(scratch.hazard.value,
                   1u,
                   -1,
                   sizeof(descriptor.hazard),
                   0,
                   0,
                   &descriptor.hazard);
        mpz_mul(scratch.delta.value,
                scratch.hazard.value,
                scratch.step.value);
        mpz_set(scratch.anchor.value, scratch.base.value);
        mpz_add(scratch.anchor.value,
                scratch.anchor.value,
                scratch.delta.value);
        mpz_add_ui(scratch.anchor.value,
                   scratch.anchor.value,
                   descriptor.offset);
        (*states)[index] =
            confirmed_gap_endpoint(
                *pipeline,
                scratch.anchor.value,
                scratch.before.value,
                scratch.endpoint.value)
                ? 1
                : 0;
      }
    };
    compaction_pool_stats =
        compaction_worker_pool().run(worker_count, worker);
    return !cancellation_requested();
  };

  if (!anchors.empty() &&
      endpoint_predicate_mode() ==
          EndpointPredicateMode::kCudaGmp630) {
    std::vector<std::unique_ptr<MpzValue>> candidate_storage;
    std::vector<mpz_srcptr> candidate_pointers;
    MpzValue cuda_hazard;
    MpzValue cuda_delta;
    candidate_storage.reserve(anchors.size());
    candidate_pointers.reserve(anchors.size());
    bool supported = true;
    for (const GapSparseDescriptor &anchor : anchors) {
      if (cancellation_requested())
        return {};
      candidate_storage.emplace_back(
          std::make_unique<MpzValue>());
      reconstruct(
          candidate_storage.back()->value,
          anchor.candidate,
          cuda_hazard.value,
          cuda_delta.value);
      if (!supports_cuda_gmp630_endpoint(
              *pipeline,
              candidate_storage.back()->value)) {
        supported = false;
        break;
      }
      candidate_pointers.push_back(
          candidate_storage.back()->value);
    }
    if (supported &&
        candidate_pointers.size() == anchors.size()) {
      cuda_endpoint_attempted = true;
      if (cancellation_requested())
        return {};
      std::vector<Gmp630PrpClassification>
          classifications;
      {
        /*
         * The device-local classifier lock excludes only same-GPU calls;
         * this shared runtime lock separately excludes process-global cold
         * CGBN initialize/verify.  Sieve and base-2 launches remain
         * lane-parallel across CUDA devices.
         */
        std::lock_guard<std::mutex> classifier_lock(
            gmp630_classifier_runtime_mutex_for_device(device_index));
        std::shared_lock<std::shared_mutex> execution_lock(
            pipeline_runtime_mutex);
        classifications =
            pipeline->classify_gmp630_candidates(
                candidate_pointers);
      }
      if (cancellation_requested())
        return {};
      cuda_endpoint_batch =
          ++pipeline->gmp630_prp_batch_calls;
      endpoint_cuda_batches.fetch_add(
          1u, std::memory_order_relaxed);
      endpoint_cuda_candidates.fetch_add(
          anchors.size(), std::memory_order_relaxed);
      if (classifications.size() != anchors.size())
        return fallback();

      std::uint64_t unknowns = 0u;
      for (std::size_t index = 0u;
           index < classifications.size();
           ++index) {
        const Gmp630PrpClassification &classification =
            classifications[index];
        if (classification.source_index != index ||
            classification.verdict ==
                Gmp630PrpVerdict::Unknown ||
            classification.verdict ==
                Gmp630PrpVerdict::ArithmeticError) {
          ++unknowns;
          continue;
        }
        anchor_state[index] =
            classification.verdict ==
                    Gmp630PrpVerdict::Gmp630Probable
                ? 1
                : 0;
      }
      endpoint_cuda_unknowns.fetch_add(
          unknowns, std::memory_order_relaxed);
      if (unknowns != 0u) {
        endpoint_fast_predicate_disabled.store(
            true, std::memory_order_release);
        return fallback();
      }

      /*
       * Compare every result in the first batch and then roughly every
       * 65k anchors (256 normal sparse batches).  GAPMINER_ENDPOINT_SHADOW
       * =all keeps the exhaustive differential gate enabled.
       */
      cuda_endpoint_shadowed =
          shadow_every_endpoint_predicate() ||
          cuda_endpoint_batch == 1u ||
          (cuda_endpoint_batch & 0xffu) == 0u;
      if (cuda_endpoint_shadowed) {
        std::vector<std::int8_t> canonical_state(
            anchors.size(), -1);
        if (!classify_anchors_canonically(
                &canonical_state)) {
          return {};
        }
        endpoint_canonical_shadow_calls.fetch_add(
            anchors.size(), std::memory_order_relaxed);
        endpoint_cuda_shadow_candidates.fetch_add(
            anchors.size(), std::memory_order_relaxed);
        std::uint64_t mismatches = 0u;
        for (std::size_t index = 0u;
             index < anchors.size();
             ++index) {
          if (anchor_state[index] !=
              canonical_state[index]) {
            ++mismatches;
          }
        }
        if (mismatches != 0u) {
          endpoint_predicate_mismatches.fetch_add(
              mismatches, std::memory_order_relaxed);
          endpoint_fast_predicate_disabled.store(
              true, std::memory_order_release);
          return fallback();
        }
      }
    }
  }

  if (!anchors.empty() && !cuda_endpoint_attempted) {
    if (!classify_anchors_canonically(&anchor_state))
      return {};
  }
  if (cancellation_requested())
    return {};
  if (endpoint_predicate_mismatches.load(
          std::memory_order_acquire) !=
      predicate_mismatches_before) {
    return fallback();
  }
  std::uint32_t confirmed = 0u;
  bool failed_anchor = false;
  for (const std::int8_t state : anchor_state) {
    if (state == 1)
      ++confirmed;
    else
      failed_anchor = true;
  }
  if (failed_anchor)
    return fallback();

  std::vector<gm_gpu_candidate_record_v2> records;
  records.reserve(provisionals.size());
  std::uint32_t deferred_closed_starts = 0u;
  const char *const lookahead_mode =
      std::getenv("GAPMINER_CRT_LOOKAHEAD");
  const bool lookahead = lookahead_mode != nullptr &&
      std::strcmp(lookahead_mode, "1") == 0;
  std::uint32_t report_span = pipeline->window_size;
  if (lookahead) {
    if (job.crt_geometry.scan_begin != 1u ||
        pipeline->window_size < 3u ||
        (pipeline->window_size & 1u) == 0u) {
      throw std::runtime_error(
          "GPU-CRT lookahead has invalid doubled core geometry");
    }
    report_span = (pipeline->window_size - 1u) / 2u;
    if (static_cast<std::uint64_t>(report_span) +
            pipeline->compaction_minimum_gap >
        pipeline->window_size) {
      throw std::runtime_error(
          "GPU-CRT lookahead halo cannot close the report prefix");
    }
  }
  const std::size_t reportable_provisionals =
      static_cast<std::size_t>(std::count_if(
          provisionals.begin(), provisionals.end(),
          [&](const GapSparseDescriptor &sparse) {
            return sparse.candidate.offset < report_span;
          }));
  const std::size_t lookahead_skipped =
      provisionals.size() - reportable_provisionals;
  std::vector<std::uint8_t> qualified(provisionals.size(), 0u);
  std::size_t provisional_workers_granted = 0u;
  CompactionPoolRunStats provisional_pool_stats;
  std::atomic<std::uint32_t> provisional_prime_starts{0u};
  const auto provisional_checks_started =
      std::chrono::steady_clock::now();
  if (reportable_provisionals != 0u) {
    CompactionWorkerLease lease(
        reportable_provisionals, cancel_generation,
        job.work.generation);
    provisional_workers_granted = lease.count();
    if (provisional_workers_granted == 0u)
      return {};
    std::atomic<std::size_t> next{0u};
    const auto worker = [&]() {
      CompactionGmpScratch &scratch =
          compaction_gmp_scratch();
      mpz_set(scratch.base.value, base.value);
      mpz_set(scratch.step.value, step.value);
      for (;;) {
        if (cancellation_requested())
          return;
        const std::size_t index =
            next.fetch_add(1u, std::memory_order_relaxed);
        if (index >= provisionals.size())
          return;
        const GapSparseDescriptor &sparse =
            provisionals[index];
        if (sparse.candidate.offset >= report_span)
          continue;
        if (defer_closed_candidates_to_authoritative_pow() &&
            (sparse.flags & kGapSparseOpenTail) == 0u) {
          qualified[index] = 2u;
          continue;
        }
        const CandidateDescriptor &descriptor =
            sparse.candidate;
        mpz_import(scratch.hazard.value,
                   1u, -1, sizeof(descriptor.hazard),
                   0, 0, &descriptor.hazard);
        mpz_mul(scratch.delta.value,
                scratch.hazard.value,
                scratch.step.value);
        mpz_set(scratch.anchor.value,
                scratch.base.value);
        mpz_add(scratch.anchor.value,
                scratch.anchor.value,
                scratch.delta.value);
        mpz_add_ui(scratch.anchor.value,
                   scratch.anchor.value,
                   descriptor.offset);
        if (mpz_probab_prime_p(
                scratch.anchor.value, 25) == 0)
          continue;
        provisional_prime_starts.fetch_add(
            1u, std::memory_order_relaxed);
        mpz_nextprime(scratch.endpoint.value,
                      scratch.anchor.value);
        mpz_sub(scratch.endpoint.value,
                scratch.endpoint.value,
                scratch.anchor.value);
        if (mpz_cmp_ui(
                scratch.endpoint.value,
                pipeline->compaction_minimum_gap) >= 0)
          qualified[index] = 1u;
      }
    };
    provisional_pool_stats =
        compaction_worker_pool().run(
            provisional_workers_granted, worker);
    if (cancellation_requested())
      return {};
  }
  const double provisional_checks_seconds =
      std::chrono::duration<double>(
          std::chrono::steady_clock::now() -
          provisional_checks_started).count();
  MpzValue start;
  MpzValue hazard;
  MpzValue delta;
  MpzValue adder;
  for (std::size_t index = 0u;
       index < provisionals.size(); ++index) {
    if (cancellation_requested())
      return {};
    if (qualified[index] == 0u)
      continue;
    const GapSparseDescriptor &sparse =
        provisionals[index];
    const CandidateDescriptor &descriptor = sparse.candidate;
    reconstruct(start.value, descriptor, hazard.value, delta.value);
    if (qualified[index] == 2u) {
      ++deferred_closed_starts;
    }
    mpz_sub(adder.value, start.value, shifted_hash.value);
    if (mpz_sgn(adder.value) < 0 ||
        mpz_sizeinbase(adder.value, 2) > job.work.shift) {
      return fallback();
    }
    CandidateDescriptor wire_descriptor = descriptor;
    wire_descriptor.offset += candidate_offset_bias;
    gm_gpu_candidate_record_v2 record;
    initialize_candidate(
        &record,
        job,
        wire_descriptor,
        static_cast<std::uint32_t>(records.size()),
        start.value,
        adder.value);
    records.push_back(record);
  }
  pipeline->host_gap_bridge_checks = 0u;
  pipeline->host_gap_gmp_anchor_tests =
      static_cast<std::uint32_t>(anchors.size());
  pipeline->host_gap_confirmed_blockers = confirmed;
  pipeline->host_gap_rejected_anchor_pseudoprimes = 0u;
  pipeline->host_gap_fail_open_start_checks =
      static_cast<std::uint32_t>(provisionals.size());
  pipeline->host_gap_hidden_start_repairs = 0u;
  pipeline->host_gap_provisional_start_rejections = 0u;
  pipeline->host_gap_final_start_count =
      static_cast<std::uint32_t>(records.size());
  pipeline->host_gap_compaction_seconds =
      std::chrono::duration<double>(
          std::chrono::steady_clock::now() - started).count();
  const char *trace = std::getenv("GAPMINER_COMPACTION_TRACE");
  if (trace != nullptr && std::strcmp(trace, "1") == 0) {
    std::lock_guard<std::mutex> trace_lock(compaction_trace_mutex);
    std::cerr
        << "CUDA_GAP_COMPACTION"
        << " sparse_stage1=1"
        << " base2_positive=" << pipeline->host_positive_count
        << " selected_runs=" << runs.size()
        << " anchors=" << anchors.size()
         << " provisional_starts=" << provisionals.size()
         << " lookahead=" << (lookahead ? 1 : 0)
         << " report_span=" << report_span
         << " lookahead_skipped=" << lookahead_skipped
         << " deferred_closed_starts="
         << deferred_closed_starts
         << " gmp_anchor_tests=" << anchors.size()
         << " endpoint_predicate="
         << endpoint_predicate_name()
         << " endpoint_cuda_attempted="
         << (cuda_endpoint_attempted ? 1 : 0)
         << " endpoint_cuda_batch=" << cuda_endpoint_batch
         << " endpoint_cuda_shadowed="
         << (cuda_endpoint_shadowed ? 1 : 0)
         << " endpoint_cuda_batches_global_total="
         << endpoint_cuda_batches.load(
                std::memory_order_relaxed)
         << " endpoint_cuda_candidates_total="
         << endpoint_cuda_candidates.load(
                std::memory_order_relaxed)
         << " endpoint_cuda_unknowns_total="
         << endpoint_cuda_unknowns.load(
                std::memory_order_relaxed)
         << " endpoint_cuda_shadow_candidates_total="
         << endpoint_cuda_shadow_candidates.load(
                std::memory_order_relaxed)
         << " endpoint_fast_calls="
         << endpoint_fast_predicate_calls.load(
                std::memory_order_relaxed)
         << " endpoint_shadow_calls="
         << endpoint_canonical_shadow_calls.load(
                std::memory_order_relaxed)
         << " endpoint_mismatches="
         << endpoint_predicate_mismatches.load(
                std::memory_order_relaxed)
         << " compaction_logical_processors="
         << compaction_worker_budget.logical_processors()
         << " compaction_worker_capacity="
         << compaction_worker_budget.capacity()
         << " compaction_worker_override_applied="
         << (compaction_worker_budget.override_applied() ? 1 : 0)
         << " compaction_worker_override_invalid="
         << (compaction_worker_budget.override_invalid() ? 1 : 0)
         << " compaction_workers_granted="
         << compaction_workers_granted
         << " compaction_pool_tasks="
         << compaction_pool_stats.pool_tasks
         << " compaction_pool_dispatch_us="
         << compaction_pool_stats.dispatch_microseconds
         << " compaction_pool_wait_us="
         << compaction_pool_stats.wait_microseconds
         << " provisional_workers_granted="
         << provisional_workers_granted
         << " provisional_prime_starts="
         << provisional_prime_starts.load(
                std::memory_order_relaxed)
         << " provisional_pool_tasks="
         << provisional_pool_stats.pool_tasks
         << " provisional_pool_wait_us="
         << provisional_pool_stats.wait_microseconds
         << " provisional_checks_seconds="
         << provisional_checks_seconds
         << " final_gap_starts=" << records.size()
         << " sieve_gpu_seconds="
         << pipeline->last_sieve_gpu_seconds
         << " prp_gpu_seconds="
         << pipeline->last_fermat_gpu_seconds
         << " endpoint_cuda_prepare_seconds="
         << pipeline->last_gmp630_prp_prepare_seconds
         << " endpoint_cuda_launch_total_seconds="
         << pipeline->last_gmp630_prp_total_seconds
         << " endpoint_cuda_h2d_seconds="
         << pipeline->last_gmp630_prp_h2d_seconds
         << " endpoint_cuda_gpu_seconds="
         << pipeline->last_gmp630_prp_gpu_seconds
         << " endpoint_cuda_d2h_seconds="
         << pipeline->last_gmp630_prp_d2h_seconds
         << " host_compaction_seconds="
         << pipeline->host_gap_compaction_seconds
        << '\n';
  }
  return records;
}

std::deque<gm_gpu_result_v2> make_results(
    const gm_gpu_job_v2 &job,
    const std::vector<gm_gpu_candidate_record_v2> &records) {
  std::deque<gm_gpu_result_v2> results;
  std::size_t cursor = 0u;
  std::uint32_t sequence = 0u;
  do {
    gm_gpu_result_v2 result;
    initialize_result(&result, job, sequence++);
    const std::size_t remaining = records.size() - cursor;
    const std::size_t count = std::min<std::size_t>(
        remaining,
        GM_GPU_V2_MAX_RECORDS_PER_RESULT);
    result.candidate_count =
        static_cast<std::uint32_t>(count);
    for (std::size_t index = 0u; index < count; ++index)
      result.candidates[index] = records[cursor + index];
    cursor += count;
    const bool more = cursor < records.size();
    if (more) {
      result.result_kind =
          GM_GPU_RESULT_OBSERVATIONS;
      result.result_flags =
          GM_GPU_RESULT_FLAG_MORE;
      if (count ==
          GM_GPU_V2_MAX_RECORDS_PER_RESULT) {
        result.result_flags |=
            GM_GPU_RESULT_FLAG_OUTPUT_FULL;
      }
    } else {
      result.result_kind =
          GM_GPU_RESULT_ROUND_COMPLETE;
      result.result_flags =
          GM_GPU_RESULT_FLAG_TERMINAL;
    }
    results.push_back(result);
  } while (cursor < records.size() || results.empty());
  return results;
}

void store_frontier_empty_row_word(
    gm_gpu_result_v2 *result,
    std::size_t index,
    std::uint32_t word) {
  if (result == nullptr ||
      index >= GM_GPU_V2_MAX_RECORDS_PER_RESULT) {
    throw std::runtime_error(
        "CRT frontier row word is outside blocker storage");
  }
  unsigned char *const destination =
      reinterpret_cast<unsigned char *>(&result->blockers[0]) +
      index * sizeof(word);
  destination[0] = static_cast<unsigned char>(word & 0xffu);
  destination[1] = static_cast<unsigned char>((word >> 8u) & 0xffu);
  destination[2] = static_cast<unsigned char>((word >> 16u) & 0xffu);
  destination[3] = static_cast<unsigned char>((word >> 24u) & 0xffu);
}

void store_crt_payload_word(gm_gpu_result_v2 *result,
                            std::size_t index,
                            std::uint32_t word);

std::deque<gm_gpu_result_v2> make_crt_frontier_candidate_results(
    const gm_gpu_job_v2 &job,
    const std::vector<gm_gpu_candidate_record_v2> &records,
    const std::vector<std::uint32_t> &empty_row_words) {
  if (!is_crt_row_batch(job) ||
      !crt_frontier_candidates_requested(job)) {
    throw std::logic_error(
        "CRT frontier candidate result was not negotiated");
  }
  const std::uint32_t rows = crt_row_count(job);
  const std::uint32_t expected_words =
      (rows + GM_GPU_V2_CRT_ROW_DECISION_BITS_PER_WORD - 1u) /
      GM_GPU_V2_CRT_ROW_DECISION_BITS_PER_WORD;
  if (empty_row_words.size() != expected_words ||
      expected_words > GM_GPU_V2_MAX_CRT_FRONTIER_ROW_WORDS) {
    throw std::runtime_error(
        "CRT frontier candidate result has an invalid row bitmap");
  }

  std::deque<gm_gpu_result_v2> results;
  std::size_t cursor = 0u;
  std::uint32_t sequence = 0u;
  if (rows > GM_GPU_V2_MAX_RECORDS_PER_RESULT *
                 GM_GPU_V2_CRT_ROW_DECISION_BITS_PER_WORD) {
    while (cursor < records.size()) {
      gm_gpu_result_v2 result;
      initialize_result(&result, job, sequence++);
      result.hazard_index = job.crt_geometry.hazard_index;
      result.scan_begin = job.crt_geometry.scan_begin;
      result.tested_end = job.crt_geometry.scan_end;
      result.resume_cursor = job.crt_geometry.scan_end;
      result.candidate_count = GM_GPU_V2_MAX_RECORDS_PER_RESULT;
      if (records.size() - cursor < result.candidate_count) {
        result.candidate_count = static_cast<std::uint32_t>(
            records.size() - cursor);
      }
      for (std::size_t index = 0u; index < result.candidate_count; ++index)
        result.candidates[index] = records[cursor + index];
      cursor += result.candidate_count;
      result.result_kind = GM_GPU_RESULT_OBSERVATIONS;
      result.result_flags =
          GM_GPU_RESULT_FLAG_CRT_FRONTIER_CANDIDATES |
          GM_GPU_RESULT_FLAG_MORE |
          (result.candidate_count == GM_GPU_V2_MAX_RECORDS_PER_RESULT
               ? GM_GPU_RESULT_FLAG_OUTPUT_FULL : 0u);
      results.push_back(result);
    }
    gm_gpu_result_v2 terminal;
    initialize_result(&terminal, job, sequence);
    terminal.hazard_index = job.crt_geometry.hazard_index;
    terminal.scan_begin = job.crt_geometry.scan_begin;
    terminal.tested_end = job.crt_geometry.scan_end;
    terminal.resume_cursor = job.crt_geometry.scan_end;
    terminal.result_kind = GM_GPU_RESULT_ROUND_COMPLETE;
    terminal.result_flags =
        GM_GPU_RESULT_FLAG_CRT_FRONTIER_CANDIDATES |
        GM_GPU_RESULT_FLAG_TERMINAL;
    terminal.blocker_count = expected_words;
    for (std::size_t index = 0u; index < empty_row_words.size(); ++index)
      store_crt_payload_word(&terminal, index, empty_row_words[index]);
    results.push_back(terminal);
    return results;
  }
  do {
    gm_gpu_result_v2 result;
    initialize_result(&result, job, sequence++);
    result.hazard_index = job.crt_geometry.hazard_index;
    result.scan_begin = job.crt_geometry.scan_begin;
    result.tested_end = job.crt_geometry.scan_end;
    result.resume_cursor = job.crt_geometry.scan_end;
    const std::size_t remaining = records.size() - cursor;
    const std::size_t count = (std::min<std::size_t>)(
        remaining, GM_GPU_V2_MAX_RECORDS_PER_RESULT);
    result.candidate_count = static_cast<std::uint32_t>(count);
    for (std::size_t index = 0u; index < count; ++index)
      result.candidates[index] = records[cursor + index];
    cursor += count;
    const bool more = cursor < records.size();
    if (more && count != GM_GPU_V2_MAX_RECORDS_PER_RESULT) {
      throw std::logic_error(
          "CRT frontier MORE chunk did not fill candidate storage");
    }
    result.result_kind =
        more ? GM_GPU_RESULT_OBSERVATIONS
             : GM_GPU_RESULT_ROUND_COMPLETE;
    result.result_flags =
        GM_GPU_RESULT_FLAG_CRT_FRONTIER_CANDIDATES |
        (more ? GM_GPU_RESULT_FLAG_MORE |
                    GM_GPU_RESULT_FLAG_OUTPUT_FULL
              : GM_GPU_RESULT_FLAG_TERMINAL);
    if (!more) {
      result.blocker_count = expected_words;
      for (std::size_t index = 0u;
           index < empty_row_words.size();
           ++index) {
        store_frontier_empty_row_word(
            &result, index, empty_row_words[index]);
      }
    }
    results.push_back(result);
  } while (cursor < records.size() || results.empty());
  return results;
}

unsigned char *compact_crt_payload(
    gm_gpu_result_v2 *result) {
  return reinterpret_cast<unsigned char *>(
      &result->candidates[0]);
}

void store_crt_payload_word(
    gm_gpu_result_v2 *result,
    std::size_t index,
    std::uint32_t word) {
  if (result == nullptr ||
      index >= GM_GPU_V2_MAX_COMPACT_CRT_OBSERVATIONS) {
    throw std::runtime_error(
        "CUDA CRT payload word is outside its fixed result storage");
  }
  unsigned char *const destination =
      compact_crt_payload(result) + index * sizeof(word);
  destination[0] = static_cast<unsigned char>(word & 0xffu);
  destination[1] = static_cast<unsigned char>((word >> 8u) & 0xffu);
  destination[2] = static_cast<unsigned char>((word >> 16u) & 0xffu);
  destination[3] = static_cast<unsigned char>((word >> 24u) & 0xffu);
}

void store_compact_crt_observation(
    gm_gpu_result_v2 *result,
    std::size_t index,
    std::uint32_t word) {
  if (result == nullptr ||
      index >= GM_GPU_V2_MAX_COMPACT_CRT_OBSERVATIONS ||
      (word & GM_GPU_V2_COMPACT_CRT_RESERVED_MASK) != 0u) {
    throw std::runtime_error(
        "compact CUDA CRT observation is outside its payload");
  }
  store_crt_payload_word(result, index, word);
}

std::deque<gm_gpu_result_v2> make_compact_crt_results(
    const gm_gpu_job_v2 &job,
    const std::vector<CandidateDescriptor> &observations) {
  if (!is_crt_row_batch(job) ||
      (job.dispatch_flags &
       GM_GPU_JOB_ACCEPT_COMPACT_CRT_OBSERVATIONS) == 0u ||
      (job.dispatch_flags &
       GM_GPU_JOB_ACCEPT_GMP630_PRP_BLOCKERS) != 0u) {
    throw std::logic_error(
        "compact CUDA CRT result was not negotiated as a raw row batch");
  }
  std::deque<gm_gpu_result_v2> results;
  const gm_gpu_crt_geometry_v2 &geometry = job.crt_geometry;
  const std::uint32_t rows = crt_row_count(job);
  std::size_t cursor = 0u;
  std::uint32_t sequence = 0u;
  do {
    gm_gpu_result_v2 result;
    initialize_result(&result, job, sequence++);
    result.hazard_index = geometry.hazard_index;
    result.scan_begin = geometry.scan_begin;
    result.tested_end = geometry.scan_end;
    result.resume_cursor = geometry.scan_end;
    const std::size_t remaining = observations.size() - cursor;
    const std::size_t count = (std::min<std::size_t>)(
        remaining,
        GM_GPU_V2_MAX_COMPACT_CRT_OBSERVATIONS);
    result.blocker_count = static_cast<std::uint32_t>(count);
    for (std::size_t index = 0u; index < count; ++index) {
      const CandidateDescriptor &observation =
          observations[cursor + index];
      if (observation.hazard < geometry.hazard_index) {
        throw std::runtime_error(
            "compact CUDA CRT observation has a foreign hazard");
      }
      const std::uint64_t local_hazard =
          observation.hazard - geometry.hazard_index;
      if (local_hazard >= rows || local_hazard > UINT32_C(255) ||
          observation.offset >=
              geometry.scan_end - geometry.scan_begin ||
          (observation.offset &
           ~GM_GPU_V2_COMPACT_CRT_OFFSET_MASK) != 0u) {
        throw std::runtime_error(
            "compact CUDA CRT observation cannot be encoded losslessly");
      }
      const std::uint32_t word =
          GM_GPU_V2_COMPACT_CRT_ENCODE(
              static_cast<std::uint32_t>(local_hazard),
              observation.offset);
      store_compact_crt_observation(&result, index, word);
    }
    cursor += count;
    const bool more = cursor < observations.size();
    result.result_kind =
        more ? GM_GPU_RESULT_OBSERVATIONS
             : GM_GPU_RESULT_ROUND_COMPLETE;
    result.result_flags =
        GM_GPU_RESULT_FLAG_COMPACT_CRT_OBSERVATIONS |
        (more ? GM_GPU_RESULT_FLAG_MORE |
                    GM_GPU_RESULT_FLAG_OUTPUT_FULL
              : GM_GPU_RESULT_FLAG_TERMINAL);
    results.push_back(result);
  } while (cursor < observations.size() || results.empty());
  return results;
}

std::deque<gm_gpu_result_v2> make_crt_empty_row_decision_results(
    const gm_gpu_job_v2 &job,
    const std::vector<std::uint32_t> &empty_row_words) {
  if (!is_crt_row_batch(job) ||
      (job.dispatch_flags &
       GM_GPU_JOB_ACCEPT_CRT_EMPTY_ROW_DECISIONS) == 0u ||
      (job.dispatch_flags &
       (GM_GPU_JOB_ACCEPT_COMPACT_CRT_OBSERVATIONS |
        GM_GPU_JOB_ACCEPT_GMP630_PRP_BLOCKERS)) != 0u) {
    throw std::logic_error(
        "CUDA CRT empty-row decisions were not negotiated exclusively");
  }
  const std::uint32_t rows = crt_row_count(job);
  const std::uint32_t expected_words =
      (rows + GM_GPU_V2_CRT_ROW_DECISION_BITS_PER_WORD - 1u) /
      GM_GPU_V2_CRT_ROW_DECISION_BITS_PER_WORD;
  if (empty_row_words.size() != expected_words) {
    throw std::runtime_error(
        "CUDA CRT empty-row bitmap has the wrong word count");
  }
  const std::uint32_t used_last_bits =
      rows % GM_GPU_V2_CRT_ROW_DECISION_BITS_PER_WORD;
  if (used_last_bits != 0u) {
    const std::uint32_t valid_mask =
        (UINT32_C(1) << used_last_bits) - 1u;
    if ((empty_row_words.back() & ~valid_mask) != 0u) {
      throw std::runtime_error(
          "CUDA CRT empty-row bitmap has non-zero unused bits");
    }
  }
  gm_gpu_result_v2 result;
  initialize_result(&result, job, 0u);
  result.hazard_index = job.crt_geometry.hazard_index;
  result.scan_begin = job.crt_geometry.scan_begin;
  result.tested_end = job.crt_geometry.scan_end;
  result.resume_cursor = job.crt_geometry.scan_end;
  result.result_kind = GM_GPU_RESULT_ROUND_COMPLETE;
  result.result_flags =
      GM_GPU_RESULT_FLAG_CRT_EMPTY_ROW_DECISIONS |
      GM_GPU_RESULT_FLAG_TERMINAL;
  result.blocker_count = expected_words;
  for (std::size_t index = 0u;
       index < empty_row_words.size();
       ++index) {
    store_crt_payload_word(&result, index, empty_row_words[index]);
  }
  std::deque<gm_gpu_result_v2> results;
  results.push_back(result);
  return results;
}

std::deque<gm_gpu_result_v2>
make_crt_certified_endpoint_pair_results(
    const gm_gpu_job_v2 &job,
    const CertifiedEndpointPairBatch &batch) {
  validate_certified_endpoint_pair_batch(job, batch);
  const std::uint32_t rows = crt_row_count(job);
  const std::uint32_t expected_words =
      (rows + GM_GPU_V2_CRT_ROW_DECISION_BITS_PER_WORD - 1u) /
      GM_GPU_V2_CRT_ROW_DECISION_BITS_PER_WORD;
  gm_gpu_result_v2 result;
  initialize_result(&result, job, 0u);
  result.hazard_index = job.crt_geometry.hazard_index;
  result.scan_begin = job.crt_geometry.scan_begin;
  result.tested_end = job.crt_geometry.scan_end;
  result.resume_cursor = job.crt_geometry.scan_end;
  result.result_kind = GM_GPU_RESULT_ROUND_COMPLETE;
  result.result_flags =
      GM_GPU_RESULT_FLAG_CRT_CERTIFIED_ENDPOINT_PAIRS |
      GM_GPU_RESULT_FLAG_TERMINAL;
  result.blocker_count = expected_words;
  for (std::size_t index = 0u;
       index < batch.pair_positive_words.size();
       ++index) {
    store_crt_payload_word(
        &result, index, batch.pair_positive_words[index]);
  }
  std::deque<gm_gpu_result_v2> results;
  results.push_back(result);
  return results;
}

std::deque<gm_gpu_result_v2> make_crt_results(
    const gm_gpu_job_v2 &job,
    const std::vector<gm_gpu_blocker_record_v2> &blockers,
    bool gmp630_prp_validated) {
  std::deque<gm_gpu_result_v2> results;
  const gm_gpu_crt_geometry_v2 &geometry = job.crt_geometry;
  std::size_t cursor = 0u;
  std::uint32_t sequence = 0u;
  if (is_crt_row_batch(job)) {
    do {
      gm_gpu_result_v2 result;
      initialize_result(&result, job, sequence++);
      result.hazard_index = geometry.hazard_index;
      result.scan_begin = geometry.scan_begin;
      result.tested_end = geometry.scan_end;
      result.resume_cursor = geometry.scan_end;
      const std::size_t remaining = blockers.size() - cursor;
      const std::size_t count = std::min<std::size_t>(
          remaining, GM_GPU_V2_MAX_RECORDS_PER_RESULT);
      result.blocker_count = static_cast<std::uint32_t>(count);
      for (std::size_t index = 0u; index < count; ++index) {
        result.blockers[index] = blockers[cursor + index];
        result.blockers[index].scan_begin = geometry.scan_begin;
        result.blockers[index].tested_end = geometry.scan_end;
        result.blockers[index].resume_cursor = geometry.scan_end;
      }
      cursor += count;
      const bool more = cursor < blockers.size();
      result.result_kind =
          more ? GM_GPU_RESULT_OBSERVATIONS
               : GM_GPU_RESULT_ROUND_COMPLETE;
      result.result_flags =
          more ? GM_GPU_RESULT_FLAG_MORE |
                     GM_GPU_RESULT_FLAG_OUTPUT_FULL
               : GM_GPU_RESULT_FLAG_TERMINAL;
      if (gmp630_prp_validated) {
        result.result_flags |=
            GM_GPU_RESULT_FLAG_GMP630_PRP_VALIDATED;
      }
      results.push_back(result);
    } while (cursor < blockers.size() || results.empty());
    return results;
  }
  std::uint32_t previous_end = geometry.scan_begin;
  do {
    gm_gpu_result_v2 result;
    initialize_result(&result, job, sequence++);
    result.hazard_index = geometry.hazard_index;
    result.scan_begin = geometry.scan_begin;
    const std::size_t remaining = blockers.size() - cursor;
    const std::size_t count = std::min<std::size_t>(
        remaining, GM_GPU_V2_MAX_RECORDS_PER_RESULT);
    const bool more = cursor + count < blockers.size();
    std::uint32_t tested_end = geometry.scan_end;
    if (more) {
      const std::uint64_t end =
          static_cast<std::uint64_t>(
              blockers[cursor + count - 1u].blocker_offset) +
          1u;
      if (end > geometry.scan_end ||
          end > std::numeric_limits<std::uint32_t>::max()) {
        throw std::runtime_error("CRT blocker chunk has invalid cursor");
      }
      tested_end = static_cast<std::uint32_t>(end);
    }
    if (tested_end <= previous_end) {
      throw std::runtime_error("CRT blocker chunks are not progressive");
    }
    result.tested_end = tested_end;
    result.resume_cursor = tested_end;
    result.blocker_count = static_cast<std::uint32_t>(count);
    for (std::size_t index = 0u; index < count; ++index) {
      result.blockers[index] = blockers[cursor + index];
      result.blockers[index].scan_begin = geometry.scan_begin;
      result.blockers[index].tested_end = tested_end;
      result.blockers[index].resume_cursor = tested_end;
    }
    cursor += count;
    previous_end = tested_end;
    if (more) {
      result.result_kind = GM_GPU_RESULT_OBSERVATIONS;
      result.result_flags = GM_GPU_RESULT_FLAG_MORE |
                            GM_GPU_RESULT_FLAG_OUTPUT_FULL;
    } else {
      result.result_kind = GM_GPU_RESULT_ROUND_COMPLETE;
      result.result_flags = GM_GPU_RESULT_FLAG_TERMINAL;
    }
    if (gmp630_prp_validated) {
      result.result_flags |=
          GM_GPU_RESULT_FLAG_GMP630_PRP_VALIDATED;
    }
    results.push_back(result);
  } while (cursor < blockers.size() || results.empty());
  return results;
}

gm_gpu_result_v2 make_cancelled_result(
    const gm_gpu_job_v2 &job,
    std::uint32_t sequence = 0u) {
  gm_gpu_result_v2 result;
  initialize_result(&result, job, sequence);
  result.result_kind = GM_GPU_RESULT_CANCELLED;
  result.result_flags =
      GM_GPU_RESULT_FLAG_TERMINAL |
      GM_GPU_RESULT_FLAG_CANCELLED;
  /*
   * backend_status reports an executor failure.  Cancellation is a normal
   * terminal control result and is encoded by result_kind/result_flags.
   * Keeping this OK is required by the host result-envelope validator.
   */
  result.backend_status = GM_GPU_OK;
  return result;
}

int32_t plugin_info(
    gm_gpu_plugin_info_v2 *out_info) {
  if (!has_abi_header(out_info))
    return GM_GPU_E_INVALID_ARGUMENT;
  gm_gpu_plugin_info_v2 result;
  initialize_abi(&result);
  result.capabilities = runtime_capabilities();
  result.word_order = GM_GPU_V2_WORD_ORDER_LE32;
  std::strncpy(result.plugin_name,
               "GapMiner native CUDA executor",
               sizeof(result.plugin_name) - 1u);
  std::strncpy(result.plugin_build,
               "cuda-executor-v2-fatbin",
               sizeof(result.plugin_build) - 1u);
  *out_info = result;
  return GM_GPU_OK;
}

int32_t enumerate_devices(
    std::uint32_t device_index,
    gm_gpu_device_info_v2 *out_info) {
  if (!has_abi_header(out_info))
    return GM_GPU_E_INVALID_ARGUMENT;
  int count = 0;
  const cudaError_t count_status =
      cudaGetDeviceCount(&count);
  if (count_status != cudaSuccess)
    return GM_GPU_E_INTERNAL;
  if (device_index >= static_cast<std::uint32_t>(count))
    return GM_GPU_E_NO_RESULT;
  cudaDeviceProp properties{};
  const cudaError_t property_status =
      cudaGetDeviceProperties(
          &properties,
          static_cast<int>(device_index));
  if (property_status != cudaSuccess)
    return GM_GPU_E_INTERNAL;
  gm_gpu_device_info_v2 result;
  initialize_abi(&result);
  result.device_index = device_index;
  result.cuda_ordinal = device_index;
  result.compute_major =
      static_cast<std::uint32_t>(properties.major);
  result.compute_minor =
      static_cast<std::uint32_t>(properties.minor);
  result.capabilities =
      device_supported_by_this_build(properties)
          ? runtime_capabilities()
          : 0u;
  std::memcpy(result.device_uuid,
              properties.uuid.bytes,
              sizeof(result.device_uuid));
  std::strncpy(result.device_name,
               properties.name,
               sizeof(result.device_name) - 1u);
  *out_info = result;
  return GM_GPU_OK;
}

int32_t create_context(
    const gm_gpu_context_create_v2 *request,
    gm_gpu_context_handle_v2 *out_context) {
  if (!has_abi_header(request) ||
      out_context == nullptr ||
      (request->requested_mode != GM_GPU_MODE_INDEPENDENT &&
       request->requested_mode != GM_GPU_MODE_CRT) ||
      request->maximum_inflight_jobs != 1u ||
      request->context_flags != 0u ||
      !all_zero_u64(
          request->reserved,
          sizeof(request->reserved) /
              sizeof(request->reserved[0])) ||
      (request->required_capabilities &
       ~runtime_capabilities()) != 0u) {
    return GM_GPU_E_INVALID_ARGUMENT;
  }
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess ||
      request->device_index >=
           static_cast<std::uint32_t>(device_count))
    return GM_GPU_E_INVALID_ARGUMENT;
  cudaDeviceProp properties{};
  if (cudaGetDeviceProperties(
          &properties,
          static_cast<int>(request->device_index)) != cudaSuccess)
    return GM_GPU_E_INTERNAL;
  if (!device_supported_by_this_build(properties))
    return GM_GPU_E_UNSUPPORTED;
  const cudaError_t probe_status =
      probe_device_code_image(request->device_index);
  if (probe_status == cudaErrorNoKernelImageForDevice ||
      probe_status == cudaErrorInvalidDeviceFunction)
    return GM_GPU_E_UNSUPPORTED;
  if (probe_status != cudaSuccess)
    return GM_GPU_E_INTERNAL;
  const std::uint32_t context_limit =
      request->requested_mode == GM_GPU_MODE_CRT
          ? configured_crt_context_limit()
          : 1u;
  if (!native_cuda_device_context_leases().acquire(
          request->device_index, context_limit))
    return GM_GPU_E_BUSY;
  try {
    std::unique_ptr<ExecutorContext> context(
        new ExecutorContext(request->device_index));
    context->owns_device_context_lease = true;
    context->mode = request->requested_mode;
    context->negotiated_capabilities =
        request->required_capabilities;
    *out_context = context.release();
    live_executor_contexts.fetch_add(
        1u, std::memory_order_acq_rel);
    return GM_GPU_OK;
  } catch (...) {
    native_cuda_device_context_leases().release(request->device_index);
    return GM_GPU_E_INTERNAL;
  }
}

int32_t destroy_context(
    gm_gpu_context_handle_v2 handle) {
  ExecutorContext *context =
      static_cast<ExecutorContext *>(handle);
  if (context == nullptr)
    return GM_GPU_E_INVALID_ARGUMENT;
  std::uint32_t expected = kContextIdle;
  if (!context->lifecycle.compare_exchange_strong(
          expected,
          kContextClosing,
          std::memory_order_acq_rel))
    return GM_GPU_E_BUSY;
  if (cudaSetDevice(static_cast<int>(context->device_index)) !=
      cudaSuccess) {
    context->lifecycle.store(
        kContextIdle, std::memory_order_release);
    return GM_GPU_E_INTERNAL;
  }
  {
    std::unique_lock<std::shared_mutex> teardown_lock(
        pipeline_runtime_mutex);
    const std::uint32_t device_index = context->device_index;
    const bool owns_lease = context->owns_device_context_lease;
    delete context;
    if (owns_lease)
      native_cuda_device_context_leases().release(device_index);
  }
  if (live_executor_contexts.fetch_sub(
          1u, std::memory_order_acq_rel) == 1u) {
    /*
     * Normal DLL unload closes every executor context first.  Joining here
     * keeps background threads out of the Windows loader-lock teardown path.
     */
    compaction_worker_pool().shutdown();
  }
  return GM_GPU_OK;
}

int32_t submit_crt_job(ExecutorContext *context,
                       const gm_gpu_job_v2 &job) {
  const auto causal_total_started = std::chrono::steady_clock::now();
  const bool causal_trace = crt_causal_trace_enabled();
  const bool endpoint_first_trace = []() {
    const char *const value =
        std::getenv("GAPMINER_CRT_ENDPOINT_FIRST_TRACE");
    return value != nullptr && std::strcmp(value, "1") == 0;
  }();
  const auto trace_endpoint_first = [&](const char *stage) {
    if (endpoint_first_trace) {
      std::cerr << "ENDPOINT_FIRST_PLUGIN_TRACE stage=" << stage
                << " rows=" << crt_row_count(job)
                << " span="
                << (job.crt_geometry.scan_end -
                    job.crt_geometry.scan_begin)
                << std::endl;
    }
  };
  trace_endpoint_first("submit_begin");
  bool job_published = false;
  bool batch_executed = false;
  bool physical_accounted = false;
  bool pipeline_rebind_required = false;
  bool pipeline_cache_hit = false;
  bool new_generation_job = false;
  bool pipeline_initialized = false;
  std::uint32_t tested_candidates = 0u;
  std::uint64_t physical_positives = 0u;
  double validate_wall_seconds = 0.0;
  double identity_wall_seconds = 0.0;
  double retire_wall_seconds = 0.0;
  double rebind_wall_seconds = 0.0;
  double initialize_wall_seconds = 0.0;
  double execute_wall_seconds = 0.0;
  double stream_sync_wall_seconds = 0.0;
  double collect_wall_seconds = 0.0;
  double publish_wall_seconds = 0.0;
  std::unique_ptr<Pipeline> retired_pipeline;
  const std::uint32_t span =
      job.crt_geometry.scan_end - job.crt_geometry.scan_begin;
  const std::uint32_t rows = crt_row_count(job);
  const bool certified_endpoint_pairs =
      crt_certified_endpoint_pairs_requested(job);
  CertifiedEndpointPairBatch certified_endpoint_batch;
  bool certified_endpoint_batch_ready = false;
  const auto account_physical_locked = [&]() {
    if (!batch_executed || physical_accounted)
      return;
    if (!certified_endpoint_pairs) {
      context->counters.sieve_positions_tested +=
          static_cast<std::uint64_t>(span) * rows;
    }
    context->counters.fermat_base2_tests += tested_candidates;
    context->counters.fermat_base2_positive += physical_positives;
    physical_accounted = true;
  };

  try {
    CUDA_CHECK(cudaSetDevice(static_cast<int>(context->device_index)));
    const auto validate_started = std::chrono::steady_clock::now();
    validate_crt_job(*context, job);
    trace_endpoint_first("validated");
    const std::uint64_t job_search_target_q48 =
        effective_search_target_q48(job);
    validate_wall_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - validate_started).count();
    const auto identity_started = std::chrono::steady_clock::now();
    {
      std::lock_guard<std::mutex> lock(context->mutex);
      if (!context->results.empty()) {
        throw std::runtime_error(
            "previous CUDA result stream has not been drained");
      }
      if (job.work.generation <= context->cancelled_generation) {
        context->counters.stale_jobs_rejected++;
        return GM_GPU_E_STALE_GENERATION;
      }
      if (context->has_identity &&
          job.work.generation < context->work.generation) {
        context->counters.stale_jobs_rejected++;
        return GM_GPU_E_STALE_GENERATION;
      }
      if (context->has_identity &&
          job.work.generation == context->work.generation &&
          (!same_work(context->work, job.work) ||
           context->search_target_q48 != job_search_target_q48 ||
           job.client_round_id <= context->last_round_id)) {
        throw std::invalid_argument(
            "CRT CUDA job reuses or changes an active work identity");
      }
      const bool new_generation =
          !context->has_identity ||
          job.work.generation > context->work.generation;
      new_generation_job = new_generation;
      if (new_generation) {
        bool can_rebind =
            crt_row_pipeline_rebind_compatible(context, job);
        if (!can_rebind) {
          can_rebind = activate_cached_crt_pipeline(
              context, job, &retired_pipeline);
          pipeline_cache_hit = can_rebind;
        }
        context->work = job.work;
        context->search_target_q48 = job_search_target_q48;
        context->identity_window_size = 0u;
        context->has_identity = true;
        context->next_hazard_origin = 0u;
        context->last_round_id = 0u;
        if (can_rebind) {
          pipeline_rebind_required = true;
        } else {
          context->has_work = false;
          cache_crt_pipeline(
              context,
              std::move(context->pipeline),
              &retired_pipeline);
        }
      }
      if (!new_generation &&
          !crt_row_pipeline_compatible(context, job)) {
        context->has_work = false;
        if (context->pipeline != nullptr)
          retired_pipeline = std::move(context->pipeline);
      }
      context->cancel_generation.store(0u, std::memory_order_release);
      context->executing_job = job;
      context->has_executing_job = true;
      context->last_round_id = job.client_round_id;
      context->counters.active_generation = job.work.generation;
      context->counters.jobs_submitted++;
      job_published = true;
    }
    identity_wall_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - identity_started).count();
    if (retired_pipeline) {
      const auto retire_started = std::chrono::steady_clock::now();
      std::unique_lock<std::shared_mutex> teardown_lock(
          pipeline_runtime_mutex);
      retired_pipeline.reset();
      retire_wall_seconds = std::chrono::duration<double>(
          std::chrono::steady_clock::now() - retire_started).count();
    }
    if (pipeline_rebind_required) {
      const auto rebind_started = std::chrono::steady_clock::now();
      rebind_crt_row_pipeline(context, job);
      rebind_wall_seconds = std::chrono::duration<double>(
          std::chrono::steady_clock::now() - rebind_started).count();
    }

    const auto cancellation_requested = [&]() {
      return context->cancel_generation.load(std::memory_order_acquire) ==
             job.work.generation;
    };
    std::deque<gm_gpu_result_v2> output;
    if (cancellation_requested()) {
      if (context->pipeline != nullptr)
        context->pipeline->invalidate_sparse_crt_macro_sieve_cache();
      output.push_back(make_cancelled_result(job));
    } else {
      if (!crt_row_pipeline_compatible(context, job)) {
        const auto initialize_started = std::chrono::steady_clock::now();
        trace_endpoint_first("initialize_begin");
        initialize_crt_row_pipeline(context, job);
        trace_endpoint_first("initialize_end");
        initialize_wall_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - initialize_started).count();
        pipeline_initialized = true;
      }
      context->pipeline->set_active_hazards(rows);
      if (cancellation_requested()) {
        context->pipeline->invalidate_sparse_crt_macro_sieve_cache();
        output.push_back(make_cancelled_result(job));
      } else {
        {
          std::shared_lock<std::shared_mutex> execution_lock(
              pipeline_runtime_mutex);
          const auto execute_started =
              std::chrono::steady_clock::now();
          trace_endpoint_first("execute_begin");
          if (certified_endpoint_pairs &&
              context->pipeline->
                  supports_certified_endpoint_pair_kernel()) {
            tested_candidates =
                context->pipeline->execute_certified_endpoint_pairs(
                    job.crt_geometry.hazard_index,
                    span - 1u);
            certified_endpoint_batch.pair_positive_words =
                context->pipeline->
                    host_certified_endpoint_pair_words;
            certified_endpoint_batch.physical_tests =
                tested_candidates;
            certified_endpoint_batch.left_positive_rows =
                context->pipeline->
                    host_certified_endpoint_left_positive_rows;
            certified_endpoint_batch.physical_positives =
                context->pipeline->host_positive_count;
            certified_endpoint_batch.used_cuda = true;
            validate_certified_endpoint_pair_batch(
                job, certified_endpoint_batch);
            certified_endpoint_batch_ready = true;
          } else if (!certified_endpoint_pairs) {
            tested_candidates = context->pipeline->execute(
                job.crt_geometry.hazard_index,
                false,
                true,
                (job.dispatch_flags &
                 GM_GPU_JOB_ACCEPT_CRT_EMPTY_ROW_DECISIONS) != 0u ||
                    (crt_frontier_candidates_requested(job) &&
                     context->pipeline->
                         crt_persistent_edge_frontier_enabled));
          }
          execute_wall_seconds =
              std::chrono::duration<double>(
                  std::chrono::steady_clock::now() -
                  execute_started).count();
          trace_endpoint_first("execute_end");
          /*
           * The plugin is compiled with per-thread default streams.  Each
           * bounded host lane therefore waits only for its own CUDA work;
           * a device-wide barrier here would serialize otherwise independent
           * same-device contexts and defeat the row-batch double buffer.
           */
          const auto stream_sync_started =
              std::chrono::steady_clock::now();
          CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
          stream_sync_wall_seconds =
              std::chrono::duration<double>(
                  std::chrono::steady_clock::now() -
                  stream_sync_started).count();
        }
        if (certified_endpoint_pairs &&
            !certified_endpoint_batch_ready) {
          if (crt_anchored_endpoint_fallback_requested(job)) {
            throw std::runtime_error(
                "anchored endpoint fallback CUDA kernel is unavailable");
          }
          const auto fallback_started =
              std::chrono::steady_clock::now();
          certified_endpoint_batch =
              evaluate_certified_endpoint_pairs_gmp(job);
          tested_candidates =
              certified_endpoint_batch.physical_tests;
          execute_wall_seconds +=
              std::chrono::duration<double>(
                  std::chrono::steady_clock::now() -
                  fallback_started).count();
          certified_endpoint_batch_ready = true;
          context->pipeline->last_sieve_gpu_seconds = 0.0;
          context->pipeline->last_fermat_gpu_seconds = 0.0;
          context->pipeline->last_native_output_d2h_wall_seconds = 0.0;
        }
        batch_executed = true;
        physical_positives = certified_endpoint_pairs
            ? certified_endpoint_batch.physical_positives
            : context->pipeline->host_positive_count;
        if (cancellation_requested()) {
          context->pipeline->invalidate_sparse_crt_macro_sieve_cache();
          output.push_back(make_cancelled_result(job));
        } else {
          if (certified_endpoint_pairs) {
            if (!certified_endpoint_batch_ready) {
              throw std::logic_error(
                  "certified endpoint-pair batch completed without output");
            }
            output = make_crt_certified_endpoint_pair_results(
                job, certified_endpoint_batch);
          } else if (crt_frontier_candidates_requested(job)) {
            const auto collect_started =
                std::chrono::steady_clock::now();
            const std::vector<gm_gpu_candidate_record_v2> records =
                collect_positive_records(
                    context->pipeline.get(),
                    job,
                    context->device_index,
                    tested_candidates,
                    job.crt_geometry.hazard_index,
                    rows,
                    job.crt_geometry.scan_begin,
                    &context->cancel_generation);
            const std::vector<std::uint32_t> empty_row_words =
                cancellation_requested()
                    ? std::vector<std::uint32_t>()
                    : collect_frontier_empty_row_words(
                          context->pipeline.get(),
                          job,
                          &context->cancel_generation);
            collect_wall_seconds =
                std::chrono::duration<double>(
                    std::chrono::steady_clock::now() -
                    collect_started).count();
            if (cancellation_requested()) {
              context->pipeline->invalidate_sparse_crt_macro_sieve_cache();
              output.push_back(make_cancelled_result(job));
            } else {
              if (records.size() > job.requested_candidate_budget)
                throw CrtOutputCapacityExceeded();
              output = make_crt_frontier_candidate_results(
                  job, records, empty_row_words);
            }
          } else {
          const auto collect_started =
              std::chrono::steady_clock::now();
          const CrtBlockerCollection blockers =
              collect_crt_blockers(context->pipeline.get(),
                                   job,
                                   context->device_index,
                                   &context->cancel_generation);
          collect_wall_seconds =
              std::chrono::duration<double>(
                  std::chrono::steady_clock::now() -
                  collect_started).count();
          if (blockers.disposition ==
                  CrtBlockerCollection::Disposition::Cancelled ||
              cancellation_requested()) {
            context->pipeline->invalidate_sparse_crt_macro_sieve_cache();
            output.push_back(make_cancelled_result(job));
          } else if (blockers.stage_profile.enabled) {
            const double ideal_reduction =
                blockers.stage_profile.prp_until_first == 0u
                    ? 0.0
                    : static_cast<double>(
                          blockers.stage_profile.raw_prp) /
                          static_cast<double>(
                              blockers.stage_profile.prp_until_first);
            std::ostringstream trace;
            trace << std::setprecision(17)
                  << "CUDA_CRT_STAGE_PROFILE"
                  << " generation=" << job.work.generation
                  << " round=" << job.client_round_id
                  << " shift=" << job.work.shift
                  << " rows=" << rows
                  << " scan=" << span
                  << " raw_prp="
                  << blockers.stage_profile.raw_prp
                  << " prp_until_first="
                  << blockers.stage_profile.prp_until_first
                  << " ideal_reduction=" << ideal_reduction
                  << " positives="
                  << blockers.stage_profile.positives
                  << " empty_rows="
                  << blockers.stage_profile.empty_rows
                  << " nonempty_rows="
                  << blockers.stage_profile.nonempty_rows
                  << " sieve_input_gpu_s="
                  << context->pipeline->last_sieve_gpu_seconds
                  << " base2_scatter_gpu_s="
                  << context->pipeline->last_fermat_gpu_seconds
                  << " input_count_d2h_wait_s="
                  << context->pipeline->last_input_count_d2h_wall_seconds
                  << " native_output_d2h_wait_s="
                  << context->pipeline->last_native_output_d2h_wall_seconds
                  << " execute_wall_s=" << execute_wall_seconds
                  << " stream_sync_wait_s=" << stream_sync_wall_seconds
                  << " collect_wall_s=" << collect_wall_seconds
                  << " profile_qualification_wall_s="
                  << blockers.stage_profile.qualification_wall_seconds
                  << " row_decision_kernel_gpu_s="
                  << blockers.stage_profile.row_decision_kernel_gpu_seconds
                  << " row_decision_d2h_wait_s="
                  << blockers.stage_profile.row_decision_d2h_wall_seconds;
            write_crt_stage_profile(trace.str());
          }
          if (!output.empty() &&
              (output.back().result_flags &
               GM_GPU_RESULT_FLAG_CANCELLED) != 0u) {
            // Cancellation is already terminal.  Never reinterpret an empty
            // collection as an authenticated EMPTY-row bitmap.
          } else if ((job.dispatch_flags &
                      GM_GPU_JOB_ACCEPT_CRT_EMPTY_ROW_DECISIONS) != 0u) {
            output = make_crt_empty_row_decision_results(
                job, blockers.empty_row_words);
          } else if ((job.dispatch_flags &
                      GM_GPU_JOB_ACCEPT_COMPACT_CRT_OBSERVATIONS) != 0u) {
            output = make_compact_crt_results(
                job, blockers.compact_observations);
          } else {
            output = make_crt_results(
                job,
                blockers.blockers,
                blockers.gmp630_prp_validated);
          }
          }
        }
      }
    }

    const auto publish_started = std::chrono::steady_clock::now();
    {
      std::lock_guard<std::mutex> lock(context->mutex);
      if (context->cancel_generation.load(std::memory_order_acquire) ==
          job.work.generation) {
        if (context->pipeline != nullptr)
          context->pipeline->invalidate_sparse_crt_macro_sieve_cache();
        output.clear();
        output.push_back(make_cancelled_result(job));
      }
      context->results.swap(output);
      context->queued_job = job;
      context->has_queued_job = true;
      context->has_executing_job = false;
      account_physical_locked();
      if (context->results.front().result_kind != GM_GPU_RESULT_CANCELLED) {
        context->counters.crt_hazards_dispatched += rows;
        context->counters.crt_ranges_completed += rows;
      }
      context->last_error.clear();
    }
    publish_wall_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - publish_started).count();
    if (causal_trace) {
      const double total_wall_seconds = std::chrono::duration<double>(
          std::chrono::steady_clock::now() - causal_total_started).count();
      std::ostringstream trace;
      trace << std::setprecision(17)
            << "CUDA_CRT_CAUSAL"
            << " generation=" << job.work.generation
            << " round=" << job.client_round_id
            << " shift=" << job.work.shift
            << " rows=" << rows
            << " scan=" << span
            << " new_generation=" << (new_generation_job ? 1 : 0)
            << " initialized=" << (pipeline_initialized ? 1 : 0)
            << " rebound=" << (pipeline_rebind_required ? 1 : 0)
            << " cache_hit=" << (pipeline_cache_hit ? 1 : 0)
            << " cache_shapes=" << context->crt_pipeline_cache.size()
            << " sparse_macro_action="
            << context->pipeline->last_sparse_crt_macro_action
            << " sparse_macro_slice="
            << context->pipeline->last_sparse_crt_macro_slice
            << " sparse_macro_rows="
            << context->pipeline->sparse_crt_macro_sieve_cache.producer_rows()
            << " sparse_macro_productions="
            << context->pipeline->sparse_crt_macro_productions
            << " sparse_macro_serves="
            << context->pipeline->sparse_crt_macro_serves
            << " sparse_macro_legacy_batches="
            << context->pipeline->sparse_crt_macro_legacy_batches
            << " occ_repair_action="
            << context->pipeline->last_occ_zero_repair_action
            << " occ_repair_slice="
            << context->pipeline->last_occ_zero_repair_slice
            << " occ_repair_rows="
            << context->pipeline->occ_zero_repair_cache.producer_rows()
            << " occ_repair_productions="
            << context->pipeline->occ_zero_repair_productions
            << " occ_repair_serves="
            << context->pipeline->occ_zero_repair_serves
            << " occ_repair_legacy_batches="
            << context->pipeline->occ_zero_repair_legacy_batches
            << " sparse_tail_enabled="
            << (context->pipeline->crt_sparse_two_tier_tail_enabled ? 1 : 0)
            << " frontier_ready="
            << (context->pipeline->persistent_edge_frontier_ready ? 1 : 0)
            << " frontier_dual_queue="
            << (context->pipeline->crt_two_anchor_global_queue_enabled ? 1 : 0)
            << " frontier_covered="
            << context->pipeline->host_persistent_edge_covered_rows
            << " frontier_fallback="
            << context->pipeline->host_persistent_edge_fallback_rows
            << " frontier_skipped="
            << context->pipeline->host_persistent_edge_certified_candidates
            << " frontier_replay_tests="
            << context->pipeline->host_persistent_edge_hostile_replay_tests
            << " tests=" << tested_candidates
            << " positives=" << physical_positives
            << " validate_wall_s=" << validate_wall_seconds
            << " identity_wall_s=" << identity_wall_seconds
            << " retire_wall_s=" << retire_wall_seconds
            << " rebind_wall_s=" << rebind_wall_seconds
            << " rebind_incremental_residues="
            << (context->pipeline->last_rebind_incremental_residues ? 1 : 0)
            << " rebind_quotient_words="
            << context->pipeline->last_rebind_quotient_words
            << " initialize_wall_s=" << initialize_wall_seconds
            << " sieve_gpu_s="
            << context->pipeline->last_sieve_gpu_seconds
            << " prp_gpu_s="
            << context->pipeline->last_fermat_gpu_seconds
            << " input_count_d2h_wall_s="
            << context->pipeline->last_input_count_d2h_wall_seconds
            << " native_output_d2h_wall_s="
            << context->pipeline->last_native_output_d2h_wall_seconds
            << " execute_wall_s=" << execute_wall_seconds
            << " stream_sync_wall_s=" << stream_sync_wall_seconds
            << " collect_wall_s=" << collect_wall_seconds
            << " publish_wall_s=" << publish_wall_seconds
            << " total_wall_s=" << total_wall_seconds;
      write_crt_causal_trace(trace.str());
    }
    return GM_GPU_OK;
  } catch (const CrtOutputCapacityExceeded &error) {
    if (context->pipeline != nullptr)
      context->pipeline->invalidate_sparse_crt_macro_sieve_cache();
    std::lock_guard<std::mutex> lock(context->mutex);
    account_physical_locked();
    context->counters.output_full_events++;
    context->last_error = error.what();
    context->has_executing_job = false;
    return GM_GPU_E_OUTPUT_FULL;
  } catch (const std::invalid_argument &error) {
    if (context->pipeline != nullptr)
      context->pipeline->invalidate_sparse_crt_macro_sieve_cache();
    std::lock_guard<std::mutex> lock(context->mutex);
    account_physical_locked();
    context->last_error = error.what();
    if (job_published)
      context->has_executing_job = false;
    return GM_GPU_E_INVALID_ARGUMENT;
  } catch (const std::exception &error) {
    std::unique_ptr<Pipeline> damaged_pipeline;
    {
      std::lock_guard<std::mutex> lock(context->mutex);
      account_physical_locked();
      context->last_error = error.what();
      context->counters.backend_errors++;
      context->has_executing_job = false;
      context->has_work = false;
      damaged_pipeline = std::move(context->pipeline);
    }
    {
      std::unique_lock<std::shared_mutex> teardown_lock(
          pipeline_runtime_mutex);
      damaged_pipeline.reset();
    }
    return GM_GPU_E_INTERNAL;
  } catch (...) {
    std::unique_ptr<Pipeline> damaged_pipeline;
    {
      std::lock_guard<std::mutex> lock(context->mutex);
      account_physical_locked();
      context->last_error = "unknown CRT CUDA executor failure";
      context->counters.backend_errors++;
      context->has_executing_job = false;
      context->has_work = false;
      damaged_pipeline = std::move(context->pipeline);
    }
    {
      std::unique_lock<std::shared_mutex> teardown_lock(
          pipeline_runtime_mutex);
      damaged_pipeline.reset();
    }
    return GM_GPU_E_INTERNAL;
  }
}

int32_t submit_job(
    gm_gpu_context_handle_v2 handle,
    const gm_gpu_job_v2 *job) {
  ExecutorContext *context =
      static_cast<ExecutorContext *>(handle);
  if (context == nullptr || !has_job_header(job))
    return GM_GPU_E_INVALID_ARGUMENT;

  /*
   * Never copy a forward or legacy caller object by value before bounding the
   * advertised prefix.  A legacy job is exactly 1400 bytes; partial tail
   * extensions are invalid.  Zero-initialization makes the missing optional
   * search target inherit the consensus target without reading byte 1400.
   */
  gm_gpu_job_v2 normalized_job{};
  if (!gapminer::gpu::plugin::v2::normalize_gpu_job(
          job, &normalized_job)) {
    return GM_GPU_E_INVALID_ARGUMENT;
  }
  job = &normalized_job;

  std::uint32_t expected = kContextIdle;
  if (!context->lifecycle.compare_exchange_strong(
          expected,
          kContextRunning,
          std::memory_order_acq_rel))
    return GM_GPU_E_BUSY;
  JobRunningReset running_reset(&context->lifecycle);

  if (job->work.mode == GM_GPU_MODE_CRT)
    return submit_crt_job(context, *job);

  bool job_published = false;
  bool batch_executed = false;
  bool physical_accounted = false;
  bool origin_committed = false;
  std::uint32_t tested_candidates = 0u;
  std::uint64_t physical_positives = 0u;
  std::uint32_t batch_hazards = 0u;
  std::uint32_t batch_window = 0u;
  std::uint64_t batch_origin = 0u;
  std::unique_ptr<Pipeline> retired_pipeline;

  const auto account_physical_locked = [&]() {
    if (!batch_executed || physical_accounted)
      return;
    context->counters.sieve_positions_tested +=
        static_cast<std::uint64_t>(batch_hazards) *
        batch_window;
    context->counters.fermat_base2_tests +=
        tested_candidates;
    context->counters.fermat_base2_positive +=
        physical_positives;
    physical_accounted = true;
  };
  const auto commit_origin_locked = [&]() {
    if (!batch_executed || origin_committed)
      return;
    context->next_hazard_origin += batch_hazards;
    origin_committed = true;
  };

  try {
    CUDA_CHECK(cudaSetDevice(
        static_cast<int>(context->device_index)));
    validate_independent_job(*context, *job);
    const std::uint64_t job_search_target_q48 =
        effective_search_target_q48(*job);
    const std::uint32_t window_size =
        words_to_u32(job->step, "GPU window stride");
    if (window_size > (1u << 20u))
      throw std::invalid_argument(
          "GPU window stride exceeds the executor limit");
    {
      std::lock_guard<std::mutex> lock(context->mutex);
      if (!context->results.empty())
        throw std::runtime_error(
            "previous CUDA result stream has not been drained");
      if (job->work.generation <=
          context->cancelled_generation) {
        context->counters.stale_jobs_rejected++;
        return GM_GPU_E_STALE_GENERATION;
      }
      if (context->has_identity &&
          job->work.generation <
              context->work.generation) {
        context->counters.stale_jobs_rejected++;
        return GM_GPU_E_STALE_GENERATION;
      }
      if (context->has_identity &&
          job->work.generation ==
              context->work.generation &&
          (!same_work(context->work, job->work) ||
           context->search_target_q48 != job_search_target_q48 ||
           context->identity_window_size != window_size ||
           job->client_round_id <=
               context->last_round_id)) {
        throw std::invalid_argument(
            "CUDA job reuses or changes an active work identity");
      }
      if (!context->has_identity ||
          job->work.generation >
              context->work.generation) {
        /*
         * Identity/progress survives backend reconstruction.  It is reset
         * only by a genuinely newer generation, never by Pipeline::initialize
         * or an error recovery path.
         */
        context->work = job->work;
        context->search_target_q48 = job_search_target_q48;
        context->identity_window_size = window_size;
        context->has_identity = true;
        context->has_work = false;
        retired_pipeline =
            std::move(context->pipeline);
        context->next_hazard_origin = 0u;
        context->last_round_id = 0u;
      }
      context->cancel_generation.store(
          0u, std::memory_order_release);
      context->executing_job = *job;
      context->has_executing_job = true;
      context->last_round_id = job->client_round_id;
      context->counters.active_generation =
          job->work.generation;
      context->counters.jobs_submitted++;
      job_published = true;
    }
    /*
     * Release the previous generation outside the state mutex and before
     * allocating the replacement, avoiding a transient double-sized CUDA
     * footprint on lower-memory community GPUs.
     */
    {
      std::unique_lock<std::shared_mutex> teardown_lock(
          pipeline_runtime_mutex);
      retired_pipeline.reset();
    }

    const auto cancellation_requested = [&]() {
      return context->cancel_generation.load(
                 std::memory_order_acquire) ==
             job->work.generation;
    };

    if (!cancellation_requested()) {
      if (!context->has_work ||
          !same_work(context->work, job->work)) {
        initialize_pipeline(context, *job, window_size);
      } else if (context->pipeline->window_size !=
                 window_size) {
        throw std::invalid_argument(
            "CUDA window stride changed within one work generation");
      }
    }

    std::deque<gm_gpu_result_v2> output;
    if (cancellation_requested()) {
      output.push_back(make_cancelled_result(*job));
    } else {
      if (context->next_hazard_origin >
              context->pipeline->hazard_space ||
          context->pipeline->options.hazards >
              context->pipeline->hazard_space -
                  context->next_hazard_origin) {
        throw std::runtime_error(
            "CUDA work exhausted the active shift interval");
      }
      batch_origin =
          context->next_hazard_origin;
      batch_hazards =
          context->pipeline->options.hazards;
      batch_window = context->pipeline->window_size;
      {
        std::shared_lock<std::shared_mutex> execution_lock(
            pipeline_runtime_mutex);
        tested_candidates =
            context->pipeline->execute(
                batch_origin, false, true);
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
      }
      batch_executed = true;
      physical_positives =
          context->pipeline->host_positive_count;

      if (cancellation_requested()) {
        output.push_back(make_cancelled_result(*job));
      } else {
      const std::vector<
          gm_gpu_candidate_record_v2> records =
          collect_positive_records(
              context->pipeline.get(),
              *job,
              context->device_index,
               tested_candidates,
               batch_origin,
               batch_hazards,
               0u,
               &context->cancel_generation);
      if (records.size() >
          job->requested_candidate_budget) {
          std::lock_guard<std::mutex> lock(context->mutex);
          account_physical_locked();
          context->counters.output_full_events++;
          context->last_error =
              "CUDA positive stream exceeds the submitted candidate budget";
          context->has_executing_job = false;
          return GM_GPU_E_OUTPUT_FULL;
      }
      output = make_results(*job, records);
      }
    }

    {
      std::lock_guard<std::mutex> lock(context->mutex);
      /*
       * cancel_generation() uses the same mutex.  It can therefore either
       * set the request before this final publication check or replace the
       * queued stream afterwards; no completed stream can slip through the
       * cancellation boundary.
       */
      if (context->cancel_generation.load(
              std::memory_order_acquire) ==
          job->work.generation) {
        output.clear();
        output.push_back(make_cancelled_result(*job));
      }
      context->results.swap(output);
      context->queued_job = *job;
      context->has_queued_job = true;
      context->has_executing_job = false;
      account_physical_locked();
      if (context->results.front().result_kind !=
          GM_GPU_RESULT_CANCELLED) {
        commit_origin_locked();
      }
      context->last_error.clear();
    }
    return GM_GPU_OK;
  } catch (const std::invalid_argument &error) {
    {
      std::lock_guard<std::mutex> lock(context->mutex);
      account_physical_locked();
      context->last_error = error.what();
      if (job_published)
        context->has_executing_job = false;
    }
    return GM_GPU_E_INVALID_ARGUMENT;
  } catch (const std::exception &error) {
    std::unique_ptr<Pipeline> damaged_pipeline;
    {
      std::lock_guard<std::mutex> lock(context->mutex);
      account_physical_locked();
      context->last_error = error.what();
      context->counters.backend_errors++;
      context->has_executing_job = false;
      context->has_work = false;
      damaged_pipeline = std::move(context->pipeline);
    }
    /*
     * The active device was rebound at submit entry.  Destroying a pipeline
     * that survived a CUDA/allocation failure is therefore safe here and it
     * can never be reused in a partially freed state.
     */
    {
      std::unique_lock<std::shared_mutex> teardown_lock(
          pipeline_runtime_mutex);
      damaged_pipeline.reset();
    }
    return GM_GPU_E_INTERNAL;
  } catch (...) {
    std::unique_ptr<Pipeline> damaged_pipeline;
    {
      std::lock_guard<std::mutex> lock(context->mutex);
      account_physical_locked();
      context->last_error =
          "unknown CUDA executor failure";
      context->counters.backend_errors++;
      context->has_executing_job = false;
      context->has_work = false;
      damaged_pipeline = std::move(context->pipeline);
    }
    {
      std::unique_lock<std::shared_mutex> teardown_lock(
          pipeline_runtime_mutex);
      damaged_pipeline.reset();
    }
    return GM_GPU_E_INTERNAL;
  }
}

int32_t poll_result(
    gm_gpu_context_handle_v2 handle,
    gm_gpu_result_v2 *out_result) {
  ExecutorContext *context =
      static_cast<ExecutorContext *>(handle);
  if (context == nullptr ||
      !has_abi_header(out_result))
    return GM_GPU_E_INVALID_ARGUMENT;
  std::lock_guard<std::mutex> lock(context->mutex);
  if (context->results.empty())
    return GM_GPU_E_NO_RESULT;
  *out_result = context->results.front();
  context->results.pop_front();
  context->counters.candidate_records_emitted +=
      out_result->candidate_count;
  context->counters.blocker_records_emitted +=
      out_result->blocker_count;
  context->counters.result_chunks_emitted++;
  if ((out_result->result_flags &
       GM_GPU_RESULT_FLAG_OUTPUT_FULL) != 0u) {
    context->counters.output_full_events++;
  }
  if ((out_result->result_flags &
       GM_GPU_RESULT_FLAG_TERMINAL) != 0u) {
    context->counters.terminal_results_emitted++;
  }
  if (out_result->result_kind ==
      GM_GPU_RESULT_STALE) {
    context->counters.stale_results_observed++;
  }
  if (context->results.empty())
    context->has_queued_job = false;
  return GM_GPU_OK;
}

int32_t cancel_generation(
    gm_gpu_context_handle_v2 handle,
    const gm_gpu_cancel_request_v2 *request) {
  ExecutorContext *context =
      static_cast<ExecutorContext *>(handle);
  if (context == nullptr || !has_abi_header(request) ||
      request->device_index != context->device_index ||
      request->generation == 0u ||
      request->cancellation_id == 0u ||
      request->cancel_flags != 0u ||
      !all_zero_u64(
          request->reserved,
          sizeof(request->reserved) /
              sizeof(request->reserved[0])))
    return GM_GPU_E_INVALID_ARGUMENT;

  std::lock_guard<std::mutex> lock(context->mutex);
  /*
   * Cancellation is monotonic by generation.  Retrying an already accepted
   * request remains successful even after the corresponding result stream
   * has been drained or a newer work generation has been installed.
   */
  if (context->cancelled_generation >= request->generation)
    return GM_GPU_OK;

  const gm_gpu_job_v2 *matching_job = nullptr;
  if (context->has_executing_job &&
      context->executing_job.work.generation ==
          request->generation) {
    matching_job = &context->executing_job;
  } else if (context->has_queued_job &&
             context->queued_job.work.generation ==
                 request->generation) {
    matching_job = &context->queued_job;
  } else if (context->has_identity &&
             context->work.generation ==
                 request->generation) {
    /*
     * The previous stream may have been drained, or OUTPUT_FULL may have
     * left no queued stream.  executing_job retains the most recently
     * validated job identity for this active generation.
     */
    if (context->executing_job.work.generation ==
        request->generation) {
      matching_job = &context->executing_job;
    } else if (context->queued_job.work.generation ==
               request->generation) {
      matching_job = &context->queued_job;
    }
  }

  if (matching_job == nullptr)
    return GM_GPU_E_NO_RESULT;
  if (!cancellable(*matching_job))
    return GM_GPU_E_UNSUPPORTED;

  context->cancel_generation.store(
      request->generation, std::memory_order_release);
  if (!context->has_executing_job && context->pipeline != nullptr)
    context->pipeline->invalidate_sparse_crt_macro_sieve_cache();
  compaction_worker_budget.notify_cancellation();
  context->cancelled_generation =
      request->generation;
  context->counters.jobs_cancelled++;

  if (context->has_queued_job &&
      context->queued_job.work.generation ==
          request->generation) {
    /*
     * Preserve the result-stream sequence if one or more chunks have already
     * been consumed.  Re-emitting sequence zero here would duplicate an
     * acknowledged chunk and violate the host envelope contract.
     */
    const std::uint32_t next_sequence =
        context->results.empty()
            ? 0u
            : context->results.front().chunk_sequence;
    /*
     * has_queued_job implies an existing result buffer.  Replace it in
     * place, then discard trailing chunks, so cancellation cannot allocate
     * and let std::bad_alloc escape across the C ABI boundary.
     */
    if (context->results.empty())
      return GM_GPU_E_INTERNAL;
    context->results.front() =
        make_cancelled_result(
            context->queued_job, next_sequence);
    while (context->results.size() > 1u)
      context->results.pop_back();
  }
  return GM_GPU_OK;
}

int32_t get_counters(
    gm_gpu_context_handle_v2 handle,
    gm_gpu_counters_v2 *out_counters) {
  ExecutorContext *context =
      static_cast<ExecutorContext *>(handle);
  if (context == nullptr ||
      !has_abi_header(out_counters))
    return GM_GPU_E_INVALID_ARGUMENT;
  std::lock_guard<std::mutex> lock(context->mutex);
  *out_counters = context->counters;
  return GM_GPU_OK;
}

int32_t get_context_state(
    gm_gpu_context_handle_v2 handle,
    gm_gpu_context_state_v2 *out_state) {
  ExecutorContext *context =
      static_cast<ExecutorContext *>(handle);
  if (context == nullptr ||
      !has_abi_header(out_state))
    return GM_GPU_E_INVALID_ARGUMENT;
  gm_gpu_context_state_v2 state;
  initialize_abi(&state);
  {
    std::lock_guard<std::mutex> lock(context->mutex);
    state.result_ready =
        context->results.empty() ? 0u : 1u;
    state.active_generation =
        context->has_executing_job
            ? context->executing_job.work.generation
            : context->has_queued_job
                  ? context->queued_job.work.generation
                  : context->has_identity
                        ? context->work.generation
                        : 0u;
    state.cancelled_generation =
        context->cancelled_generation;
    /*
     * Snapshot the running flag while holding the publication mutex.  The
     * submit scope guard clears it only after publishing results under this
     * mutex, so this ordering cannot report idle while a result is queued.
     */
    state.outstanding_jobs =
        context->lifecycle.load(
            std::memory_order_acquire) ==
                kContextRunning
            ? 1u : 0u;
    state.is_idle =
        state.outstanding_jobs == 0u &&
                state.result_ready == 0u
            ? 1u
            : 0u;
  }
  *out_state = state;
  return GM_GPU_OK;
}

int32_t copy_last_error(
    gm_gpu_context_handle_v2 handle,
    char *destination,
    std::uint32_t destination_bytes,
    std::uint32_t *out_bytes) {
  ExecutorContext *context =
      static_cast<ExecutorContext *>(handle);
  if (context == nullptr || out_bytes == nullptr)
    return GM_GPU_E_INVALID_ARGUMENT;
  std::lock_guard<std::mutex> lock(context->mutex);
  const std::uint32_t required =
      static_cast<std::uint32_t>(
          context->last_error.size() + 1u);
  *out_bytes = required;
  if (destination == nullptr || destination_bytes == 0u)
    return GM_GPU_OK;
  if (destination_bytes < required)
    return GM_GPU_E_OUTPUT_FULL;
  std::memcpy(destination,
              context->last_error.c_str(),
              required);
  return GM_GPU_OK;
}

}  // namespace

}  // namespace gapminer_cuda_plugin

extern "C" GM_GPU_EXPORT int32_t GM_GPU_CALL
gapminer_gpu_get_api_v2(
    std::uint32_t requested_abi_version,
    gm_gpu_api_v2 *out_api) {
  if (requested_abi_version != GM_GPU_ABI_V2 ||
      out_api == nullptr ||
      out_api->struct_size < sizeof(*out_api) ||
      out_api->abi_version != GM_GPU_ABI_V2) {
    return GM_GPU_E_INVALID_ARGUMENT;
  }
  gm_gpu_api_v2 api;
  gapminer_cuda_plugin::initialize_abi(&api);
  api.capabilities =
      gapminer_cuda_plugin::runtime_capabilities();
  api.get_plugin_info =
      gapminer_cuda_plugin::plugin_info;
  api.enumerate_devices =
      gapminer_cuda_plugin::enumerate_devices;
  api.create_context =
      gapminer_cuda_plugin::create_context;
  api.destroy_context =
      gapminer_cuda_plugin::destroy_context;
  api.submit_job =
      gapminer_cuda_plugin::submit_job;
  api.poll_result =
      gapminer_cuda_plugin::poll_result;
  api.cancel_generation =
      gapminer_cuda_plugin::cancel_generation;
  api.get_counters =
      gapminer_cuda_plugin::get_counters;
  api.get_context_state =
      gapminer_cuda_plugin::get_context_state;
  api.copy_last_error =
      gapminer_cuda_plugin::copy_last_error;
  *out_api = api;
  return GM_GPU_OK;
}

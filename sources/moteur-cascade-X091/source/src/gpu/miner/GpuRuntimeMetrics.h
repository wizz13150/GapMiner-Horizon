#ifndef GAPMINER_GPU_PHYSICAL_METRICS_H
#define GAPMINER_GPU_PHYSICAL_METRICS_H

#include "../plugin/v2/gapminer_gpu_executor_abi_v2.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace gapminer {
namespace gpu {
namespace miner {

/*
 * Only measurements actually emitted by the GPU executor.  These are
 * cumulative physical events, not estimates and not network-equivalent work.
 */
struct GpuPhysicalCounterValues {
  std::uint64_t crt_hazards_dispatched = 0;
  std::uint64_t crt_ranges_completed = 0;
  std::uint64_t sieve_positions_tested = 0;
  std::uint64_t physical_base2_prp_tests = 0;
  std::uint64_t base2_positive = 0;
  std::uint64_t jobs = 0;
  std::uint64_t cancellations = 0;
  std::uint64_t stale = 0;
  std::uint64_t candidate_records_emitted = 0;
  std::uint64_t blocker_records_emitted = 0;
  std::uint64_t output_full_events = 0;
  std::uint64_t result_chunks_emitted = 0;
  std::uint64_t terminal_results_emitted = 0;
  std::uint64_t backend_errors = 0;
};

struct GpuPhysicalRates {
  double crt_ranges_completed_per_second = 0.0;
  double sieve_positions_tested_per_second = 0.0;
  double physical_base2_prp_tests_per_second = 0.0;
  double base2_positive_per_second = 0.0;
  double candidate_records_emitted_per_second = 0.0;
};

enum class GpuCounterSnapshotResult {
  kBaseline,
  kAccepted,
  kCounterReset,
  kTimestampRegression
};

/* A device is keyed solely by device_uuid; ordinal is informational only. */
struct GpuPhysicalDeviceMetrics {
  std::string device_uuid;
  std::uint32_t last_seen_ordinal = 0;
  /* Last ABI sample value; a gauge, never summed into total. */
  std::uint64_t active_generation = 0;
  GpuPhysicalCounterValues cumulative;
  GpuPhysicalCounterValues delta;
  GpuPhysicalRates rates;
  std::uint64_t counter_resets = 0;
  std::uint64_t timestamp_regressions = 0;
};

/*
 * These are supplied by the authoritative host gate.  They deliberately live
 * outside the CUDA counter path: GPU positives are not host PoW evaluations,
 * exact gaps, or merit observations.
 */
struct GpuHostGateDelta {
  std::uint64_t host_pow_evaluation_attempts = 0;
  /*
   * PoW::evaluate() succeeded and measured_difficulty met the captured work
   * target. Dispatch/currentness can still classify it stale afterwards.
   */
  std::uint64_t target_eligible_pow_pre_stale = 0;
  std::map<std::uint32_t, std::uint64_t> merit_buckets;
};

struct GpuHostGateMetrics {
  std::uint64_t host_pow_evaluation_attempts = 0;
  std::uint64_t target_eligible_pow_pre_stale = 0;
  std::map<std::uint32_t, std::uint64_t> merit_buckets;
};

struct GpuRuntimeMetricsSnapshot {
  GpuPhysicalDeviceMetrics total;
  std::vector<GpuPhysicalDeviceMetrics> devices;
  GpuHostGateMetrics host_gate;
};

/*
 * Thread-safe sampler for the v2 executor's monotone counters.  A backwards
 * counter sample is treated as a device reset: it establishes a new baseline
 * and contributes no delta or rate, so it cannot manufacture work.
 */
class GpuRuntimeMetrics {
 public:
  using Clock = std::chrono::steady_clock;
  using TimePoint = Clock::time_point;

  GpuRuntimeMetrics() = default;
  GpuRuntimeMetrics(const GpuRuntimeMetrics &) = delete;
  GpuRuntimeMetrics &operator=(const GpuRuntimeMetrics &) = delete;

  GpuCounterSnapshotResult observe(
      const std::string &device_uuid,
      std::uint32_t cuda_ordinal,
      const gm_gpu_counters_v2 &counters,
      TimePoint observed_at);

  /* Separate host-gate hook; values are deltas, never CUDA observations. */
  void add_host_gate_delta(const GpuHostGateDelta &delta);

  GpuRuntimeMetricsSnapshot snapshot() const;
  std::size_t device_count() const;

 private:
  struct DeviceState {
    GpuPhysicalDeviceMetrics metrics;
    GpuPhysicalCounterValues previous_raw;
    TimePoint previous_at;
    bool has_baseline = false;
  };

  mutable std::mutex mutex_;
  std::map<std::string, DeviceState> devices_;
  GpuHostGateMetrics host_gate_;
};

}  // namespace miner
}  // namespace gpu
}  // namespace gapminer

#endif  // GAPMINER_GPU_PHYSICAL_METRICS_H

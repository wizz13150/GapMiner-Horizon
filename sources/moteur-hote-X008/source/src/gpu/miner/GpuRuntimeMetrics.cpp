#include "GpuRuntimeMetrics.h"

#include <limits>
#include <stdexcept>
#include <utility>

namespace gapminer {
namespace gpu {
namespace miner {
namespace {

std::uint64_t checked_add(std::uint64_t left, std::uint64_t right) {
  if (right > (std::numeric_limits<std::uint64_t>::max)() - left)
    throw std::overflow_error("GPU physical metric counter overflow");
  return left + right;
}

GpuPhysicalCounterValues counter_values_from_abi(
    const gm_gpu_counters_v2 &counters) {
  GpuPhysicalCounterValues values;
  values.crt_hazards_dispatched = counters.crt_hazards_dispatched;
  values.crt_ranges_completed = counters.crt_ranges_completed;
  values.sieve_positions_tested = counters.sieve_positions_tested;
  values.physical_base2_prp_tests = counters.fermat_base2_tests;
  values.base2_positive = counters.fermat_base2_positive;
  values.jobs = counters.jobs_submitted;
  values.cancellations = counters.jobs_cancelled;
  values.stale = checked_add(counters.stale_results_observed,
                             counters.stale_jobs_rejected);
  values.candidate_records_emitted = counters.candidate_records_emitted;
  values.blocker_records_emitted = counters.blocker_records_emitted;
  values.output_full_events = counters.output_full_events;
  values.result_chunks_emitted = counters.result_chunks_emitted;
  values.terminal_results_emitted = counters.terminal_results_emitted;
  values.backend_errors = counters.backend_errors;
  return values;
}

bool is_monotone(const GpuPhysicalCounterValues &before,
                 const GpuPhysicalCounterValues &after) {
  return after.crt_hazards_dispatched >= before.crt_hazards_dispatched &&
         after.crt_ranges_completed >= before.crt_ranges_completed &&
         after.sieve_positions_tested >= before.sieve_positions_tested &&
         after.physical_base2_prp_tests >=
             before.physical_base2_prp_tests &&
         after.base2_positive >= before.base2_positive &&
         after.jobs >= before.jobs &&
         after.cancellations >= before.cancellations &&
         after.stale >= before.stale &&
         after.candidate_records_emitted >=
             before.candidate_records_emitted &&
         after.blocker_records_emitted >= before.blocker_records_emitted &&
         after.output_full_events >= before.output_full_events &&
         after.result_chunks_emitted >= before.result_chunks_emitted &&
         after.terminal_results_emitted >= before.terminal_results_emitted &&
         after.backend_errors >= before.backend_errors;
}

GpuPhysicalCounterValues difference(
    const GpuPhysicalCounterValues &after,
    const GpuPhysicalCounterValues &before) {
  GpuPhysicalCounterValues result;
  result.crt_hazards_dispatched =
      after.crt_hazards_dispatched - before.crt_hazards_dispatched;
  result.crt_ranges_completed =
      after.crt_ranges_completed - before.crt_ranges_completed;
  result.sieve_positions_tested =
      after.sieve_positions_tested - before.sieve_positions_tested;
  result.physical_base2_prp_tests =
      after.physical_base2_prp_tests - before.physical_base2_prp_tests;
  result.base2_positive = after.base2_positive - before.base2_positive;
  result.jobs = after.jobs - before.jobs;
  result.cancellations = after.cancellations - before.cancellations;
  result.stale = after.stale - before.stale;
  result.candidate_records_emitted =
      after.candidate_records_emitted - before.candidate_records_emitted;
  result.blocker_records_emitted =
      after.blocker_records_emitted - before.blocker_records_emitted;
  result.output_full_events =
      after.output_full_events - before.output_full_events;
  result.result_chunks_emitted =
      after.result_chunks_emitted - before.result_chunks_emitted;
  result.terminal_results_emitted =
      after.terminal_results_emitted - before.terminal_results_emitted;
  result.backend_errors = after.backend_errors - before.backend_errors;
  return result;
}

GpuPhysicalCounterValues added(
    const GpuPhysicalCounterValues &left,
    const GpuPhysicalCounterValues &right) {
  GpuPhysicalCounterValues result;
  result.crt_hazards_dispatched = checked_add(left.crt_hazards_dispatched,
                                              right.crt_hazards_dispatched);
  result.crt_ranges_completed = checked_add(left.crt_ranges_completed,
                                            right.crt_ranges_completed);
  result.sieve_positions_tested = checked_add(left.sieve_positions_tested,
                                              right.sieve_positions_tested);
  result.physical_base2_prp_tests = checked_add(
      left.physical_base2_prp_tests, right.physical_base2_prp_tests);
  result.base2_positive = checked_add(left.base2_positive,
                                      right.base2_positive);
  result.jobs = checked_add(left.jobs, right.jobs);
  result.cancellations = checked_add(left.cancellations, right.cancellations);
  result.stale = checked_add(left.stale, right.stale);
  result.candidate_records_emitted = checked_add(
      left.candidate_records_emitted, right.candidate_records_emitted);
  result.blocker_records_emitted = checked_add(
      left.blocker_records_emitted, right.blocker_records_emitted);
  result.output_full_events = checked_add(left.output_full_events,
                                          right.output_full_events);
  result.result_chunks_emitted = checked_add(left.result_chunks_emitted,
                                             right.result_chunks_emitted);
  result.terminal_results_emitted = checked_add(
      left.terminal_results_emitted, right.terminal_results_emitted);
  result.backend_errors = checked_add(left.backend_errors,
                                      right.backend_errors);
  return result;
}

GpuPhysicalRates rates_for(const GpuPhysicalCounterValues &delta,
                              double seconds) {
  GpuPhysicalRates rates;
  if (seconds <= 0.0)
    return rates;
  rates.crt_ranges_completed_per_second =
      static_cast<double>(delta.crt_ranges_completed) / seconds;
  rates.sieve_positions_tested_per_second =
      static_cast<double>(delta.sieve_positions_tested) / seconds;
  rates.physical_base2_prp_tests_per_second =
      static_cast<double>(delta.physical_base2_prp_tests) / seconds;
  rates.base2_positive_per_second =
      static_cast<double>(delta.base2_positive) / seconds;
  rates.candidate_records_emitted_per_second =
      static_cast<double>(delta.candidate_records_emitted) / seconds;
  return rates;
}

void add_rates(GpuPhysicalRates *destination,
               const GpuPhysicalRates &source) {
  destination->crt_ranges_completed_per_second +=
      source.crt_ranges_completed_per_second;
  destination->sieve_positions_tested_per_second +=
      source.sieve_positions_tested_per_second;
  destination->physical_base2_prp_tests_per_second +=
      source.physical_base2_prp_tests_per_second;
  destination->base2_positive_per_second +=
      source.base2_positive_per_second;
  destination->candidate_records_emitted_per_second +=
      source.candidate_records_emitted_per_second;
}

}  // namespace

GpuCounterSnapshotResult GpuRuntimeMetrics::observe(
    const std::string &device_uuid,
    std::uint32_t cuda_ordinal,
    const gm_gpu_counters_v2 &counters,
    TimePoint observed_at) {
  if (device_uuid.empty())
    throw std::invalid_argument("GPU physical metrics require a UUID");
  if (counters.struct_size < sizeof(gm_gpu_counters_v2) ||
      counters.abi_version != GM_GPU_ABI_V2) {
    throw std::invalid_argument("invalid GPU v2 counter snapshot");
  }

  const GpuPhysicalCounterValues current = counter_values_from_abi(counters);
  std::lock_guard<std::mutex> lock(mutex_);
  DeviceState &state = devices_[device_uuid];
  state.metrics.device_uuid = device_uuid;
  state.metrics.last_seen_ordinal = cuda_ordinal;
  state.metrics.active_generation = counters.active_generation;

  if (!state.has_baseline) {
    state.previous_raw = current;
    state.previous_at = observed_at;
    state.has_baseline = true;
    state.metrics.delta = GpuPhysicalCounterValues();
    state.metrics.rates = GpuPhysicalRates();
    return GpuCounterSnapshotResult::kBaseline;
  }

  if (!is_monotone(state.previous_raw, current)) {
    state.previous_raw = current;
    state.previous_at = observed_at;
    state.metrics.delta = GpuPhysicalCounterValues();
    state.metrics.rates = GpuPhysicalRates();
    ++state.metrics.counter_resets;
    return GpuCounterSnapshotResult::kCounterReset;
  }

  if (observed_at < state.previous_at) {
    state.metrics.delta = GpuPhysicalCounterValues();
    state.metrics.rates = GpuPhysicalRates();
    ++state.metrics.timestamp_regressions;
    return GpuCounterSnapshotResult::kTimestampRegression;
  }

  const GpuPhysicalCounterValues delta =
      difference(current, state.previous_raw);
  const GpuPhysicalCounterValues cumulative =
      added(state.metrics.cumulative, delta);
  const double seconds = std::chrono::duration<double>(
      observed_at - state.previous_at).count();

  state.metrics.cumulative = cumulative;
  state.metrics.delta = delta;
  state.metrics.rates = rates_for(delta, seconds);
  state.previous_raw = current;
  state.previous_at = observed_at;
  return GpuCounterSnapshotResult::kAccepted;
}

void GpuRuntimeMetrics::add_host_gate_delta(const GpuHostGateDelta &delta) {
  std::lock_guard<std::mutex> lock(mutex_);
  const std::uint64_t pow = checked_add(
      host_gate_.host_pow_evaluation_attempts,
      delta.host_pow_evaluation_attempts);
  const std::uint64_t target_eligible = checked_add(
      host_gate_.target_eligible_pow_pre_stale,
      delta.target_eligible_pow_pre_stale);
  std::map<std::uint32_t, std::uint64_t> buckets = host_gate_.merit_buckets;
  for (std::map<std::uint32_t, std::uint64_t>::const_iterator it =
           delta.merit_buckets.begin();
       it != delta.merit_buckets.end(); ++it) {
    buckets[it->first] = checked_add(buckets[it->first], it->second);
  }
  host_gate_.host_pow_evaluation_attempts = pow;
  host_gate_.target_eligible_pow_pre_stale =
      target_eligible;
  host_gate_.merit_buckets.swap(buckets);
}

GpuRuntimeMetricsSnapshot GpuRuntimeMetrics::snapshot() const {
  std::lock_guard<std::mutex> lock(mutex_);
  GpuRuntimeMetricsSnapshot result;
  result.host_gate = host_gate_;
  result.devices.reserve(devices_.size());
  for (std::map<std::string, DeviceState>::const_iterator it = devices_.begin();
       it != devices_.end(); ++it) {
    const GpuPhysicalDeviceMetrics &device = it->second.metrics;
    result.devices.push_back(device);
    result.total.cumulative = added(result.total.cumulative, device.cumulative);
    result.total.delta = added(result.total.delta, device.delta);
    add_rates(&result.total.rates, device.rates);
    result.total.counter_resets = checked_add(result.total.counter_resets,
                                              device.counter_resets);
    result.total.timestamp_regressions = checked_add(
        result.total.timestamp_regressions, device.timestamp_regressions);
  }
  return result;
}

std::size_t GpuRuntimeMetrics::device_count() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return devices_.size();
}

}  // namespace miner
}  // namespace gpu
}  // namespace gapminer

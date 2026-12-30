#ifndef GAPMINER_GPU_MINER_ENGINE_H
#define GAPMINER_GPU_MINER_ENGINE_H

#include "GpuRuntimeMetrics.h"

#include "../GpuBackend.h"

#include "../../BlockHeader.h"
#include "../../PoWCore/src/PoWProcessor.h"

#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace gapminer {
namespace gpu {
namespace miner {

/*
 * Immutable, host-validated CRT geometry.  The miner trunk constructs this
 * from ChineseSet; the optional executor never chooses or edits it.
 */
struct GpuCrtGeometry {
  LittleEndianWords modulus;
  LittleEndianWords offset;
  std::vector<std::uint32_t> candidate_offsets;
  std::uint32_t interval_size = 0;
};

struct GpuMiningEngineOptions {
  std::wstring plugin_path;
  std::vector<std::uint32_t> cuda_ordinals;
  GpuMiningMode mode = GpuMiningMode::kGpu;
  /* Zero inherits each template's exact consensus target. */
  std::uint64_t scientific_search_target_q48 = 0u;
  bool allow_synthetic_test_plugin = false;
  /*
   * This is an output-record capacity, not a request for less mining work.
   * The production shift-512 batches already emit several thousand base-2
   * positives, so start above that range and grow only on OUTPUT_FULL.
   */
  std::uint32_t initial_candidate_budget = 16384u;
  std::uint32_t minimum_candidate_budget = 256u;
  std::uint32_t maximum_candidate_budget = UINT32_C(1) << 20u;
  std::uint32_t target_size_safety_margin = 64u;
  std::uint32_t maximum_window_stride = UINT32_C(1) << 20u;
  /* Used only when the optional executor advertises CRT row batching. */
  std::uint32_t crt_rows_per_batch = 32u;
  /*
   * One native CUDA executor context per selected device.  The ABI can
   * describe more than one context, but qualification on real hardware must
   * not turn that theoretical capability into a same-device overlap: every
   * selected GPU gets its own independent lane, and a backend may explicitly
   * opt into a stronger concurrency contract only after it has passed its own
   * differential and stability qualification.
   */
  std::uint32_t crt_inflight_contexts = 1u;
  /*
   * Independent nonce work identities resident on one physical GPU.  This is
   * distinct from crt_inflight_contexts, which only splits one nonce's rows.
   * The allocator partitions nonce space, so lanes never duplicate work.
   */
  std::uint32_t crt_nonce_lanes = 1u;
  /*
   * Optional exact host-PRP batch width per selected GPU.  Zero preserves the
   * scalar host oracle.  This is not CPU mining: it only validates START
   * values already emitted by an authenticated GPU-CRT row batch.  The caller
   * must distribute one global CPU budget across all selected devices.
   */
  std::uint32_t crt_host_prp_threads_per_device = 0u;
  /*
   * Treat the authenticated GPU probable-prime stream as the historical CRT
   * search filter and reserve the complete host PoW gate for final gaps.
   * This can discard a gap on a filter pseudoprime (as the official miner
   * could), but it can never submit an invalid block.  The bundled CUDA
   * executor uses base-2 Euler-Jacobi, stronger than legacy base-2 Fermat.
   * Keep false for strict GMP25 coverage/shadow qualification.
   */
  bool crt_trust_authenticated_gpu_prp_filter = false;
  GpuCrtGeometry crt_geometry;
  std::chrono::milliseconds idle_poll_interval =
      std::chrono::milliseconds(10);
  /*
   * Soft cancellation-drain deadline.  Exceeding it is counted in telemetry;
   * the worker still waits for a terminal drain and never reuses a live
   * context for a newer generation.
   */
  std::chrono::milliseconds cancellation_drain_timeout =
      std::chrono::milliseconds(2000);
};

struct GpuMinerDevice {
  std::uint32_t device_index = 0;
  std::uint32_t cuda_ordinal = 0;
  std::uint64_t capabilities = 0;
  std::string device_uuid;
  std::string device_name;
};

struct GpuMinerDeviceState {
  GpuMinerDevice device;
  std::uint64_t active_generation = 0;
  std::uint32_t active_nonce = 0;
  std::uint32_t candidate_budget = 0;
  std::uint64_t rounds_completed = 0;
  std::uint64_t jobs_submitted = 0;
  std::uint64_t output_full_retries = 0;
  std::uint64_t cancellations_requested = 0;
  /* Soft deadline exceeded; draining still continues fail-closed. */
  std::uint64_t cancellation_drain_timeouts = 0;
  std::uint64_t stale_results_discarded = 0;
  std::uint64_t hits_dispatched = 0;
  /*
   * Row-batch-only host work counters.  "screened" counts candidate offsets
   * checked against the authenticated GPU observation index; "materialized"
   * counts exact GMP candidate plans constructed after a surviving START.
   */
  std::uint64_t crt_candidate_offsets_screened = 0;
  std::uint64_t crt_candidate_plans_materialized = 0;
  std::uint64_t crt_empty_rows_observed = 0;
  std::uint64_t crt_empty_rows_forwarded_to_pow = 0;
  std::uint64_t crt_cpu_start_prp_tests = 0;
  std::uint64_t crt_cpu_blocker_prp_tests = 0;
  std::uint64_t crt_gpu_filter_starts = 0;
  std::uint64_t crt_gpu_filter_blockers = 0;
  std::uint64_t crt_gpu_validated_starts = 0;
  std::uint64_t crt_gpu_validated_blockers = 0;
  /* Completed negotiated batches, including zero-blocker exact streams. */
  std::uint64_t crt_gmp630_exact_stream_batches = 0;
  std::uint64_t crt_gmp630_raw_fallback_batches = 0;
  std::uint32_t crt_pipeline_capacity = 0;
  std::uint32_t crt_executor_queue_depth = 0;
  std::uint32_t crt_executor_queue_depth_peak = 0;
  std::uint32_t crt_host_backlog_batches = 0;
  std::uint32_t crt_host_backlog_batches_peak = 0;
  /* Union wall time, never a sum across concurrently executing contexts. */
  std::uint64_t crt_executor_busy_nanoseconds = 0;
  std::uint64_t crt_executor_idle_host_backpressure_nanoseconds = 0;
  std::uint64_t crt_executor_idle_submission_gap_nanoseconds = 0;
  std::uint64_t worker_errors = 0;
};

struct GpuMiningEngineSnapshot {
  bool running = false;
  std::uint64_t template_serial = 0;
  std::vector<GpuMinerDeviceState> devices;
  GpuRuntimeMetricsSnapshot physical_metrics;
  std::string last_error;
};

/*
 * GPU/GPU-CRT host engine for the optional GPU ABI-v2 executor.
 *
 * The loader is owned by the engine and outlives every per-device Session.
 * publish_template() takes a complete CPU-path BlockHeader and never retains
 * the caller's pointer.  Each worker receives its own exact clone.
 *
 * GPU-CRT is enabled only when the loaded plugin advertises CAP_GPU_CRT and
 * the caller supplies validated ChineseSet geometry.
 */
class GpuMiningEngine {
 public:
  explicit GpuMiningEngine(
      PoWProcessor *processor,
      const GapcoinPrpValidator *prp_gate = nullptr,
      const TrunkPowValidGate *pow_valid_gate = nullptr);
  ~GpuMiningEngine();

  GpuMiningEngine(const GpuMiningEngine &) = delete;
  GpuMiningEngine &operator=(const GpuMiningEngine &) = delete;

  bool start(const GpuMiningEngineOptions &options,
             std::string *error);

  /*
   * Returns true only for a changed fingerprint.  The fingerprint contains
   * version, prevblock, merkle, time, difficulty, exact target and shift;
   * nonce and adder are intentionally excluded.
   */
  bool publish_template(BlockHeader *header,
                        std::string *error);

  void stop();
  bool running() const;
  std::vector<GpuMinerDevice> devices() const;
  GpuMiningEngineSnapshot snapshot() const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace miner
}  // namespace gpu
}  // namespace gapminer

#endif

#pragma once

#include "GpuBackend.h"
#include "GpuPipelineCandidateDescriptor.h"

#include <cstdint>
#include <vector>

namespace gapminer {
namespace gpu {

struct GpuPipelineStartContext {
  std::uint64_t generation = 0;
  std::uint32_t device_index = 0;
  std::uint64_t hazard_index = 0;
  std::uint32_t nonce = 0;
  bool gmp630_prp_validated = false;
  LittleEndianWords adder;
  LittleEndianWords start;
};

struct GpuPipelinePrpBlockerContext {
  std::uint64_t generation = 0;
  std::uint32_t device_index = 0;
  std::uint64_t hazard_index = 0;
  std::uint32_t nonce = 0;
  std::uint32_t blocker_offset = 0;
  bool gmp630_prp_validated = false;
  LittleEndianWords blocker;
};

struct GpuPipelineNonCrtCandidateContext {
  std::uint64_t generation = 0;
  std::uint32_t device_index = 0;
  std::uint32_t nonce = 0;
  LittleEndianWords adder;
};

struct GpuPipelineCrtCandidateContext {
  std::uint64_t generation = 0;
  std::uint32_t device_index = 0;
  std::uint32_t nonce = 0;
  LittleEndianWords adder;
};

struct GpuPipelineRoundContext {
  std::uint64_t generation = 0;
  std::uint32_t device_index = 0;
  std::uint64_t hazard_index = 0;
  std::uint32_t scan_begin = 0;
  std::uint32_t tested_end = 0;
};

// Explicit seam between a CUDA executor and the host coordinator. It does not
// derive or invent a nonce, hash, START, adder, blocker, or byte order.
class GpuPipelineBridge {
 public:
  explicit GpuPipelineBridge(GpuBackend *backend);

  void activate_work(GpuWork work);
  void cancel_generation(std::uint64_t generation);

  bool begin_crt_hazard(
      const GpuPipelineStartContext &start,
      std::uint32_t search_begin,
      std::uint32_t search_end);
  GpuCrtRoundRequest next_crt_round(
      std::uint64_t hazard_index,
      std::uint32_t maximum_span) const;
  BackendDisposition submit_crt_round(
      const GpuPipelineRoundContext &round,
      const std::vector<GpuPipelinePrpBlockerContext> &blockers);

  BackendDisposition submit_crt_candidate(
      const GpuPipelineCrtCandidateContext &candidate);

  BackendDisposition submit_non_crt_candidate(
      const GpuPipelineNonCrtCandidateContext &candidate);

  std::vector<GpuHit> drain_hits();
  GpuPhysicalCounters counters() const;

 private:
  void require_active_identity(
      std::uint64_t generation,
      std::uint32_t device_index) const;
  void require_active_device(std::uint32_t device_index) const;
  static void require_start_context(
      const GpuPipelineStartContext &start);
  static void require_blocker_context(
      const GpuPipelinePrpBlockerContext &blocker);
  static void require_non_crt_context(
      const GpuPipelineNonCrtCandidateContext &candidate);
  static void require_crt_candidate_context(
      const GpuPipelineCrtCandidateContext &candidate);

  GpuBackend *backend_;
  bool has_work_ = false;
  GpuWork work_;
};

}  // namespace gpu
}  // namespace gapminer

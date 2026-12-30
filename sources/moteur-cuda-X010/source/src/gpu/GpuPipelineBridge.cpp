#include "GpuPipelineBridge.h"

#include <stdexcept>
#include <utility>

namespace gapminer {
namespace gpu {

GpuPipelineBridge::GpuPipelineBridge(GpuBackend *backend)
    : backend_(backend) {
  if (backend_ == nullptr)
    throw std::invalid_argument(
        "GpuPipelineBridge requires a backend");
}

void GpuPipelineBridge::activate_work(GpuWork work) {
  backend_->activate_work(work);
  work_ = std::move(work);
  has_work_ = true;
}

void GpuPipelineBridge::cancel_generation(
    std::uint64_t generation) {
  backend_->cancel_generation(generation);
  if (has_work_ && work_.generation == generation)
    has_work_ = false;
}

bool GpuPipelineBridge::begin_crt_hazard(
    const GpuPipelineStartContext &start,
    std::uint32_t search_begin,
    std::uint32_t search_end) {
  require_active_identity(
      start.generation, start.device_index);
  if (work_.mode != GpuMiningMode::kGpuCrt)
    throw std::logic_error(
        "CRT hazard supplied for non-CRT pipeline work");
  require_start_context(start);
  CrtHazardSeed seed;
  seed.generation = start.generation;
  seed.device_index = start.device_index;
  seed.hazard_index = start.hazard_index;
  seed.nonce = start.nonce;
  seed.gmp630_prp_validated =
      start.gmp630_prp_validated;
  seed.adder = start.adder;
  seed.start = start.start;
  seed.search_begin = search_begin;
  seed.search_end = search_end;
  return backend_->begin_crt_hazard(std::move(seed));
}

GpuCrtRoundRequest GpuPipelineBridge::next_crt_round(
    std::uint64_t hazard_index,
    std::uint32_t maximum_span) const {
  if (!has_work_)
    throw std::logic_error("pipeline bridge has no active work");
  return backend_->next_crt_round(hazard_index, maximum_span);
}

BackendDisposition GpuPipelineBridge::submit_crt_round(
    const GpuPipelineRoundContext &round,
    const std::vector<GpuPipelinePrpBlockerContext> &blockers) {
  if (!has_work_ ||
      round.generation != work_.generation) {
    GpuCrtRoundResult stale;
    stale.generation = round.generation;
    stale.device_index = round.device_index;
    stale.hazard_index = round.hazard_index;
    stale.scan_begin = round.scan_begin;
    stale.tested_end = round.tested_end;
    return backend_->submit_crt_round(std::move(stale));
  }
  require_active_device(round.device_index);
  if (work_.mode != GpuMiningMode::kGpuCrt)
    throw std::logic_error(
        "CRT round supplied for non-CRT pipeline work");
  if (round.tested_end <= round.scan_begin)
    throw std::invalid_argument(
        "pipeline CRT round has an empty or reversed range");

  GpuCrtRoundResult result;
  result.generation = round.generation;
  result.device_index = round.device_index;
  result.hazard_index = round.hazard_index;
  result.scan_begin = round.scan_begin;
  result.tested_end = round.tested_end;
  result.probable_prime_blockers.reserve(blockers.size());
  for (const GpuPipelinePrpBlockerContext &blocker : blockers) {
    require_blocker_context(blocker);
    require_active_identity(
        blocker.generation, blocker.device_index);
    if (blocker.hazard_index != round.hazard_index)
      throw std::invalid_argument(
          "pipeline CRT blocker has a foreign hazard");
    if (blocker.nonce != work_.nonce)
      throw std::invalid_argument(
          "pipeline CRT blocker has a foreign nonce");
    if (blocker.blocker_offset < round.scan_begin ||
        blocker.blocker_offset >= round.tested_end)
      throw std::invalid_argument(
          "pipeline CRT blocker lies outside the tested range");

    GpuPrpBlocker output;
    output.generation = blocker.generation;
    output.device_index = blocker.device_index;
    output.hazard_index = blocker.hazard_index;
    output.nonce = blocker.nonce;
    output.blocker_offset = blocker.blocker_offset;
    output.scan_cursor = round.scan_begin;
    output.resume_cursor = round.tested_end;
    output.gmp630_prp_validated =
        blocker.gmp630_prp_validated;
    output.blocker = blocker.blocker;
    result.probable_prime_blockers.push_back(std::move(output));
  }
  return backend_->submit_crt_round(std::move(result));
}

BackendDisposition GpuPipelineBridge::submit_non_crt_candidate(
    const GpuPipelineNonCrtCandidateContext &candidate) {
  if (!has_work_ ||
      candidate.generation != work_.generation) {
    GpuPowCandidate stale;
    stale.generation = candidate.generation;
    stale.device_index = candidate.device_index;
    stale.nonce = candidate.nonce;
    return backend_->submit_non_crt_candidate(std::move(stale));
  }
  require_non_crt_context(candidate);
  require_active_device(candidate.device_index);
  if (work_.mode != GpuMiningMode::kGpu)
    throw std::logic_error(
        "non-CRT candidate supplied for CRT pipeline work");
  GpuPowCandidate pow_candidate;
  pow_candidate.generation = candidate.generation;
  pow_candidate.device_index = candidate.device_index;
  pow_candidate.nonce = candidate.nonce;
  pow_candidate.adder = candidate.adder;
  return backend_->submit_non_crt_candidate(std::move(pow_candidate));
}

BackendDisposition GpuPipelineBridge::submit_crt_candidate(
    const GpuPipelineCrtCandidateContext &candidate) {
  if (!has_work_ ||
      candidate.generation != work_.generation) {
    GpuPowCandidate stale;
    stale.generation = candidate.generation;
    stale.device_index = candidate.device_index;
    stale.nonce = candidate.nonce;
    return backend_->submit_crt_candidate(std::move(stale));
  }
  require_crt_candidate_context(candidate);
  require_active_device(candidate.device_index);
  if (work_.mode != GpuMiningMode::kGpuCrt)
    throw std::logic_error(
        "CRT candidate supplied for non-CRT pipeline work");
  GpuPowCandidate pow_candidate;
  pow_candidate.generation = candidate.generation;
  pow_candidate.device_index = candidate.device_index;
  pow_candidate.nonce = candidate.nonce;
  pow_candidate.adder = candidate.adder;
  return backend_->submit_crt_candidate(std::move(pow_candidate));
}

std::vector<GpuHit> GpuPipelineBridge::drain_hits() {
  return backend_->drain_hits();
}

GpuPhysicalCounters GpuPipelineBridge::counters() const {
  return backend_->counters();
}

void GpuPipelineBridge::require_active_identity(
    std::uint64_t generation,
    std::uint32_t device_index) const {
  if (!has_work_)
    throw std::logic_error("pipeline bridge has no active work");
  if (generation != work_.generation ||
      device_index != work_.device_index)
    throw std::invalid_argument(
        "pipeline context generation or device mismatch");
}

void GpuPipelineBridge::require_active_device(
    std::uint32_t device_index) const {
  if (!has_work_)
    throw std::logic_error("pipeline bridge has no active work");
  if (device_index != work_.device_index)
    throw std::invalid_argument(
        "pipeline context device mismatch");
}

void GpuPipelineBridge::require_start_context(
    const GpuPipelineStartContext &start) {
  if (start.adder.empty())
    throw std::invalid_argument(
        "pipeline START is missing adder words");
  if (start.start.empty())
    throw std::invalid_argument(
        "pipeline START is missing value words");
}

void GpuPipelineBridge::require_blocker_context(
    const GpuPipelinePrpBlockerContext &blocker) {
  if (blocker.blocker.empty())
    throw std::invalid_argument(
        "pipeline blocker is missing value words");
}

void GpuPipelineBridge::require_non_crt_context(
    const GpuPipelineNonCrtCandidateContext &candidate) {
  if (candidate.adder.empty())
    throw std::invalid_argument(
        "pipeline non-CRT candidate is missing adder words");
}

void GpuPipelineBridge::require_crt_candidate_context(
    const GpuPipelineCrtCandidateContext &candidate) {
  if (candidate.adder.empty())
    throw std::invalid_argument(
        "pipeline CRT candidate is missing predecessor adder words");
}

}  // namespace gpu
}  // namespace gapminer

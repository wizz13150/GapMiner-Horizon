#include "GpuBackend.h"

#include <stdexcept>
#include <utility>

namespace gapminer {
namespace gpu {

GpuBackendCoordinator::GpuBackendCoordinator(
    const GapcoinPrpValidator &prp_gate,
    const TrunkPowValidGate &pow_valid_gate,
    bool trust_authenticated_gpu_prp_filter)
    : prp_gate_(prp_gate),
      pow_valid_gate_(pow_valid_gate),
      trust_authenticated_gpu_prp_filter_(
          trust_authenticated_gpu_prp_filter) {}

void GpuBackendCoordinator::activate_work(GpuWork work) {
  if (has_seen_generation_ &&
      work.generation <= highest_generation_seen_)
    throw std::invalid_argument(
        "GPU work generation must increase monotonically");
  highest_generation_seen_ = work.generation;
  has_seen_generation_ = true;
  work_ = std::move(work);
  has_work_ = true;
  hazards_.clear();
  hits_.clear();
}

void GpuBackendCoordinator::cancel_generation(
    std::uint64_t generation) {
  if (!has_work_ || work_.generation != generation)
    return;
  for (auto &entry : hazards_)
    entry.second->cancel(generation);
  hazards_.clear();
  hits_.clear();
  has_work_ = false;
}

bool GpuBackendCoordinator::begin_crt_hazard(
    CrtHazardSeed seed) {
  if (!has_work_)
    throw std::logic_error("no active GPU work");
  if (work_.mode != GpuMiningMode::kGpuCrt)
    throw std::logic_error("CRT hazard submitted to non-CRT work");
  if (seed.generation != work_.generation ||
      seed.device_index != work_.device_index)
    throw std::invalid_argument("CRT hazard has foreign work identity");
  if (seed.nonce != work_.nonce)
    throw std::invalid_argument(
        "CRT START nonce does not match work hash nonce");
  if (seed.search_begin >= seed.search_end)
    throw std::invalid_argument(
        "CRT hazard search range must be non-empty");
  if (hazards_.find(seed.hazard_index) != hazards_.end())
    throw std::invalid_argument("duplicate CRT hazard");
  if (seed.adder.empty() || seed.start.empty())
    throw std::invalid_argument(
        "CRT hazard requires START adder and value words");

  if (seed.gmp630_prp_validated) {
    ++counters_.gpu_validated_starts;
  } else if (trust_authenticated_gpu_prp_filter_) {
    /*
     * The executor's authenticated blocker stream has already passed its
     * negotiated probable-prime filter.  This is an early search decision,
     * never a consensus decision: every surviving gap still goes through the
     * trunk's complete PoW::valid() gate below.
     */
    ++counters_.gpu_filter_accepted_starts;
  } else {
    ++counters_.cpu_start_prp_tests;
    if (!prp_gate_.passes_gapcoin_prp_gate(seed.start))
      return false;
    ++counters_.cpu_accepted_starts;
  }

  std::unique_ptr<GpuCrtProgress> progress(
      new GpuCrtProgress(&counters_));
  progress->reset(
      seed.generation,
      seed.device_index,
      seed.hazard_index,
      seed.nonce,
      std::move(seed.adder),
      seed.search_begin,
      seed.search_end);
  hazards_.emplace(seed.hazard_index, std::move(progress));
  return true;
}

GpuCrtRoundRequest GpuBackendCoordinator::next_crt_round(
    std::uint64_t hazard_index,
    std::uint32_t maximum_span) const {
  return hazard(hazard_index).next_round(maximum_span);
}

BackendDisposition GpuBackendCoordinator::submit_crt_round(
    GpuCrtRoundResult result) {
  if (!has_work_ || result.generation != work_.generation) {
    ++counters_.stale_results_discarded;
    return BackendDisposition::kStaleResultDiscarded;
  }
  const std::uint64_t hazard_index = result.hazard_index;
  GpuCrtProgress &progress = hazard(hazard_index);
  progress.complete_round(std::move(result));
  while (progress.status() ==
         CrtHazardStatus::kAwaitingBlockerValidation) {
    const CrtValidationAction action = progress.validate_next(
        prp_gate_, trust_authenticated_gpu_prp_filter_);
    if (action ==
        CrtValidationAction::kCandidateRejectedByBlockingPrp) {
      hazards_.erase(hazard_index);
      return BackendDisposition::kCandidateRejectedByBlockingPrp;
    }
  }
  if (progress.status() ==
      CrtHazardStatus::kTailExhaustedCandidateReady) {
    const BackendDisposition disposition =
        pass_authoritative_pow_gate(progress.start_candidate());
    hazards_.erase(hazard_index);
    return disposition;
  }
  return BackendDisposition::kResumeGpu;
}

BackendDisposition GpuBackendCoordinator::submit_non_crt_candidate(
    GpuPowCandidate candidate) {
  if (!has_work_ ||
      candidate.generation != work_.generation) {
    ++counters_.stale_results_discarded;
    return BackendDisposition::kStaleResultDiscarded;
  }
  return pass_authoritative_pow_gate(candidate);
}

BackendDisposition GpuBackendCoordinator::submit_crt_candidate(
    GpuPowCandidate candidate) {
  if (!has_work_ ||
      candidate.generation != work_.generation) {
    ++counters_.stale_results_discarded;
    return BackendDisposition::kStaleResultDiscarded;
  }
  if (work_.mode != GpuMiningMode::kGpuCrt)
    throw std::logic_error(
        "CRT candidate supplied for non-CRT work");
  return pass_authoritative_pow_gate(candidate);
}

std::vector<GpuHit> GpuBackendCoordinator::drain_hits() {
  std::vector<GpuHit> result;
  result.reserve(hits_.size());
  while (!hits_.empty()) {
    result.push_back(std::move(hits_.front()));
    hits_.pop_front();
  }
  return result;
}

BackendDisposition GpuBackendCoordinator::pass_authoritative_pow_gate(
    const GpuPowCandidate &candidate) {
  if (candidate.device_index != work_.device_index)
    throw std::invalid_argument(
        "GPU candidate has foreign device identity");
  if (candidate.generation != work_.generation)
    throw std::invalid_argument(
        "GPU candidate has foreign generation");
  if (candidate.nonce != work_.nonce)
    throw std::invalid_argument(
        "GPU candidate nonce does not match work hash nonce");
  if (candidate.adder.empty())
    throw std::invalid_argument("GPU candidate has no adder words");

  ++counters_.pow_valid_calls;
  if (!pow_valid_gate_.pow_valid(work_, candidate))
    return BackendDisposition::kCandidateRejectedByPowValid;

  ++counters_.pow_valid_accepts;
  ++counters_.validated_hits_emitted;
  GpuHit hit;
  hit.generation = candidate.generation;
  hit.device_index = candidate.device_index;
  hit.nonce = candidate.nonce;
  hit.adder = candidate.adder;
  hits_.push_back(std::move(hit));
  return BackendDisposition::kHitReady;
}

GpuCrtProgress &GpuBackendCoordinator::hazard(
    std::uint64_t hazard_index) {
  const auto found = hazards_.find(hazard_index);
  if (found == hazards_.end())
    throw std::invalid_argument("unknown CRT hazard");
  return *found->second;
}

const GpuCrtProgress &GpuBackendCoordinator::hazard(
    std::uint64_t hazard_index) const {
  const auto found = hazards_.find(hazard_index);
  if (found == hazards_.end())
    throw std::invalid_argument("unknown CRT hazard");
  return *found->second;
}

}  // namespace gpu
}  // namespace gapminer

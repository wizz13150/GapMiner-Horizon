#include "GpuCrtProgress.h"

#include <algorithm>
#include <limits>
#include <string>
#include <utility>

namespace gapminer {
namespace gpu {

GpuCrtProgress::GpuCrtProgress(GpuPhysicalCounters *counters)
    : counters_(counters) {
  if (counters_ == nullptr)
    throw std::invalid_argument("GpuCrtProgress requires counters");
}

void GpuCrtProgress::reset(std::uint64_t generation,
                           std::uint32_t device_index,
                           std::uint64_t hazard_index,
                           std::uint32_t nonce,
                           LittleEndianWords adder,
                           std::uint32_t search_begin,
                           std::uint32_t search_end) {
  if (search_begin > search_end)
    throw std::invalid_argument("CRT search_begin exceeds search_end");
  generation_ = generation;
  device_index_ = device_index;
  hazard_index_ = hazard_index;
  nonce_ = nonce;
  adder_ = std::move(adder);
  cursor_ = search_begin;
  search_end_ = search_end;
  pending_resume_cursor_ = search_begin;
  pending_.clear();
  has_candidate_ = false;
  candidate_ = GpuPowCandidate{};
  candidate_.generation = generation;
  candidate_.device_index = device_index;
  candidate_.nonce = nonce;
  candidate_.adder = adder_;
  status_ = search_begin == search_end
                ? CrtHazardStatus::kTailExhaustedCandidateReady
                : CrtHazardStatus::kReady;
  has_candidate_ = search_begin == search_end;
}

GpuCrtRoundRequest GpuCrtProgress::next_round(
    std::uint32_t maximum_span) const {
  require_status(CrtHazardStatus::kReady, "next_round");
  if (maximum_span == 0)
    throw std::invalid_argument("CRT maximum_span must be positive");
  const std::uint64_t end =
      std::min<std::uint64_t>(
          search_end_,
          static_cast<std::uint64_t>(cursor_) + maximum_span);
  GpuCrtRoundRequest request;
  request.generation = generation_;
  request.device_index = device_index_;
  request.hazard_index = hazard_index_;
  request.scan_begin = cursor_;
  request.scan_end = static_cast<std::uint32_t>(end);
  return request;
}

void GpuCrtProgress::complete_round(GpuCrtRoundResult result) {
  require_status(CrtHazardStatus::kReady, "complete_round");
  if (result.generation != generation_ ||
      result.device_index != device_index_ ||
      result.hazard_index != hazard_index_)
    throw std::invalid_argument("stale or foreign CRT round result");
  if (result.scan_begin != cursor_)
    throw std::invalid_argument("CRT result does not start at cursor");
  if (result.tested_end <= result.scan_begin ||
      result.tested_end > search_end_)
    throw std::invalid_argument("invalid CRT tested range");

  std::sort(
      result.probable_prime_blockers.begin(),
      result.probable_prime_blockers.end(),
      [](const GpuPrpBlocker &left,
         const GpuPrpBlocker &right) {
        return left.blocker_offset < right.blocker_offset;
      });

  std::uint32_t previous_offset = 0;
  bool have_previous = false;
  for (GpuPrpBlocker &blocker :
       result.probable_prime_blockers) {
    if (blocker.generation != generation_ ||
        blocker.device_index != device_index_ ||
        blocker.hazard_index != hazard_index_)
      throw std::invalid_argument("foreign CRT PRP blocker");
    if (blocker.nonce != nonce_)
      throw std::invalid_argument(
          "CRT PRP blocker nonce does not match START nonce");
    if (blocker.blocker.empty())
      throw std::invalid_argument("CRT PRP blocker has no value");
    if (blocker.scan_cursor != result.scan_begin ||
        blocker.resume_cursor != result.tested_end)
      throw std::invalid_argument(
          "CRT PRP blocker cursor metadata mismatch");
    if (blocker.blocker_offset < result.scan_begin ||
        blocker.blocker_offset >= result.tested_end)
      throw std::invalid_argument(
          "CRT PRP blocker outside tested range");
    if (have_previous &&
        blocker.blocker_offset == previous_offset)
      throw std::invalid_argument("duplicate CRT PRP blocker");
    previous_offset = blocker.blocker_offset;
    have_previous = true;
  }

  ++counters_->crt_gpu_ranges_tested;
  pending_resume_cursor_ = result.tested_end;
  pending_.assign(
      std::make_move_iterator(
          result.probable_prime_blockers.begin()),
      std::make_move_iterator(
          result.probable_prime_blockers.end()));
  if (pending_.empty()) {
    finish_range_without_accepted_blocker();
    return;
  }
  status_ = CrtHazardStatus::kAwaitingBlockerValidation;
}

CrtValidationAction GpuCrtProgress::validate_next(
    const GapcoinPrpValidator &validator,
    bool trust_authenticated_gpu_prp_filter) {
  require_status(
      CrtHazardStatus::kAwaitingBlockerValidation,
      "validate_next");
  if (pending_.empty())
    throw std::logic_error("CRT validation queue is empty");

  GpuPrpBlocker blocker = std::move(pending_.front());
  pending_.pop_front();
  bool accepted = blocker.gmp630_prp_validated;
  if (accepted) {
    ++counters_->gpu_validated_blockers;
  } else if (trust_authenticated_gpu_prp_filter) {
    accepted = true;
    ++counters_->gpu_filter_accepted_blockers;
  } else {
    ++counters_->cpu_blocker_prp_tests;
    accepted = validator.passes_gapcoin_prp_gate(blocker.blocker);
    if (accepted)
      ++counters_->cpu_accepted_blockers;
  }
  if (accepted) {
    ++counters_->candidates_rejected_by_blocking_prp;
    has_candidate_ = false;
    pending_.clear();
    status_ = CrtHazardStatus::kRejectedByBlockingPrp;
    return CrtValidationAction::kCandidateRejectedByBlockingPrp;
  }

  if (!pending_.empty())
    return CrtValidationAction::kCompositeTryNextPendingBlocker;

  finish_range_without_accepted_blocker();
  return status_ == CrtHazardStatus::kTailExhaustedCandidateReady
             ? CrtValidationAction::
                   kCompositeTailExhaustedCandidateReady
             : CrtValidationAction::kCompositeResumeGpu;
}

void GpuCrtProgress::cancel(std::uint64_t generation) {
  if (generation != generation_)
    return;
  pending_.clear();
  has_candidate_ = false;
  status_ = CrtHazardStatus::kCancelled;
}

const GpuPowCandidate &GpuCrtProgress::start_candidate() const {
  if (!has_candidate_)
    throw std::logic_error(
        "CRT tail has not promoted its START candidate");
  return candidate_;
}

void GpuCrtProgress::require_status(
    CrtHazardStatus expected,
    const char *operation) const {
  if (status_ != expected)
    throw std::logic_error(
        std::string(operation) +
        " called in an invalid CRT hazard state");
}

void GpuCrtProgress::finish_range_without_accepted_blocker() {
  pending_.clear();
  cursor_ = pending_resume_cursor_;
  ++counters_->crt_ranges_cleared_without_accepted_blocker;
  if (cursor_ >= search_end_) {
    has_candidate_ = true;
    status_ = CrtHazardStatus::kTailExhaustedCandidateReady;
  } else {
    status_ = CrtHazardStatus::kReady;
  }
}

}  // namespace gpu
}  // namespace gapminer

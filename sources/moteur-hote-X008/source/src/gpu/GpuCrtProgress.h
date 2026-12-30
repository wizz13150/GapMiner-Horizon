#pragma once

#include "GpuTypes.h"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <stdexcept>
#include <vector>

namespace gapminer {
namespace gpu {

// This gate is deliberately generic: both a canonical START and every
// base-2-positive tail blocker must pass the same current Gapcoin host test.
class GapcoinPrpValidator {
 public:
  virtual ~GapcoinPrpValidator() = default;

  // Mirrors mpz_probab_prime_p(value, 25). It is probabilistic and is not a
  // primality proof or a replacement for the trunk's PoW::valid().
  virtual bool passes_gapcoin_prp_gate(
      const LittleEndianWords &value) const = 0;
};

enum class CrtHazardStatus {
  kIdle,
  kReady,
  kAwaitingBlockerValidation,
  kRejectedByBlockingPrp,
  kTailExhaustedCandidateReady,
  kCancelled
};

enum class CrtValidationAction {
  kCompositeTryNextPendingBlocker,
  kCompositeResumeGpu,
  kCompositeTailExhaustedCandidateReady,
  kCandidateRejectedByBlockingPrp
};

struct GpuCrtRoundRequest {
  std::uint64_t generation = 0;
  std::uint32_t device_index = 0;
  std::uint64_t hazard_index = 0;
  std::uint32_t scan_begin = 0;
  std::uint32_t scan_end = 0;
};

struct GpuCrtRoundResult {
  std::uint64_t generation = 0;
  std::uint32_t device_index = 0;
  std::uint64_t hazard_index = 0;
  std::uint32_t scan_begin = 0;
  std::uint32_t tested_end = 0;
  std::vector<GpuPrpBlocker> probable_prime_blockers;
};

// State machine for one canonical CRT START. The GPU returns all base-2
// positive values, or an opt-in pinned-GMP630 subset, in each tested tail
// range. Raw observations are host-validated in ascending offset order;
// authenticated GMP630 positives can reject without duplicating GMP. Only complete
// tail exhaustion promotes START to the authoritative PoW gate.
class GpuCrtProgress {
 public:
  explicit GpuCrtProgress(GpuPhysicalCounters *counters);

  void reset(std::uint64_t generation,
             std::uint32_t device_index,
             std::uint64_t hazard_index,
             std::uint32_t nonce,
             LittleEndianWords adder,
             std::uint32_t search_begin,
             std::uint32_t search_end);

  GpuCrtRoundRequest next_round(std::uint32_t maximum_span) const;
  void complete_round(GpuCrtRoundResult result);
  CrtValidationAction validate_next(
      const GapcoinPrpValidator &validator,
      bool trust_authenticated_gpu_prp_filter = false);
  void cancel(std::uint64_t generation);

  CrtHazardStatus status() const { return status_; }
  std::uint32_t cursor() const { return cursor_; }
  std::uint32_t search_end() const { return search_end_; }
  std::size_t pending_blockers() const { return pending_.size(); }
  bool has_start_candidate() const { return has_candidate_; }
  const GpuPowCandidate &start_candidate() const;

 private:
  void require_status(CrtHazardStatus expected,
                      const char *operation) const;
  void finish_range_without_accepted_blocker();

  GpuPhysicalCounters *counters_;
  CrtHazardStatus status_ = CrtHazardStatus::kIdle;
  std::uint64_t generation_ = 0;
  std::uint32_t device_index_ = 0;
  std::uint64_t hazard_index_ = 0;
  std::uint32_t nonce_ = 0;
  LittleEndianWords adder_;
  std::uint32_t cursor_ = 0;
  std::uint32_t search_end_ = 0;
  std::uint32_t pending_resume_cursor_ = 0;
  std::deque<GpuPrpBlocker> pending_;
  bool has_candidate_ = false;
  GpuPowCandidate candidate_;
};

}  // namespace gpu
}  // namespace gapminer

#pragma once

#include "GpuCrtProgress.h"
#include "GpuTypes.h"

#include <array>
#include <cstdint>
#include <deque>
#include <memory>
#include <unordered_map>
#include <vector>

namespace gapminer {
namespace gpu {

enum class GpuMiningMode {
  kGpu,
  kGpuCrt
};

struct GpuWork {
  std::uint64_t generation = 0;
  std::uint32_t device_index = 0;
  GpuMiningMode mode = GpuMiningMode::kGpu;
  std::uint16_t shift = 0;
  // Exact fixed-point uint64 target from the work provider. The backend must
  // never round-trip it through decimal merit.
  std::uint64_t target = 0;
  /*
   * Search-policy target in the same exact Q48 representation.  Zero means
   * inherit `target`, preserving every legacy/default mining path.  This is
   * never a consensus identity field: final PoW validation and submission
   * continue to use `target` exclusively.
   */
  std::uint64_t search_target_q48 = 0;
  // The hash words belong to this exact nonce. Another nonce is rejected
  // before PoW::valid().
  std::uint32_t nonce = 0;
  std::array<std::uint32_t, 8> header_hash_words_le{};
};

inline std::uint64_t effective_search_target_q48(
    const GpuWork &work) noexcept {
  return work.search_target_q48 == 0u
             ? work.target
             : work.search_target_q48;
}

struct CrtHazardSeed {
  std::uint64_t generation = 0;
  std::uint32_t device_index = 0;
  std::uint64_t hazard_index = 0;
  std::uint32_t nonce = 0;
  bool gmp630_prp_validated = false;
  LittleEndianWords adder;
  // Canonical START value for the host PRP gate. PoW::valid() reconstructs
  // it from the work hash, shift, and candidate adder.
  LittleEndianWords start;
  std::uint32_t search_begin = 0;
  // Half-open blocker bound: PoWUtils::target_size(exact_start, target)
  // rounded down to even, matching the historical PoWCore sieve.  A prime
  // exactly at this distance is an endpoint for the final PoW gate, not an
  // interior blocker.
  std::uint32_t search_end = 0;
};

// Implemented by the miner trunk with its existing PoW class. Neither the GPU
// executor nor the coordinator may duplicate the final consensus decision.
class TrunkPowValidGate {
 public:
  virtual ~TrunkPowValidGate() = default;
  virtual bool pow_valid(const GpuWork &work,
                         const GpuPowCandidate &candidate) const = 0;
};

enum class BackendDisposition {
  kResumeGpu,
  kCandidateRejectedByBlockingPrp,
  kCandidateRejectedByPowValid,
  kHitReady,
  kStaleResultDiscarded
};

class GpuBackend {
 public:
  virtual ~GpuBackend() = default;

  virtual void activate_work(GpuWork work) = 0;
  virtual void cancel_generation(std::uint64_t generation) = 0;

  /*
   * Returns false when START fails the authoritative host PRP gate.  That is
   * an ordinary search outcome, not a malformed-job exception.
   */
  virtual bool begin_crt_hazard(CrtHazardSeed seed) = 0;
  virtual GpuCrtRoundRequest next_crt_round(
      std::uint64_t hazard_index,
      std::uint32_t maximum_span) const = 0;
  virtual BackendDisposition submit_crt_round(
      GpuCrtRoundResult result) = 0;

  /*
   * A complete authenticated CRT row with no interior probable-prime
   * observation represents one historical CRT interval.  Its predecessor
   * adder is already reconstructed by the host geometry layer; send it
   * directly to the sole authoritative PoW gate without pretending it is a
   * non-CRT candidate or a progressive START/tail hazard.
   */
  virtual BackendDisposition submit_crt_candidate(
      GpuPowCandidate candidate) = 0;

  virtual BackendDisposition submit_non_crt_candidate(
      GpuPowCandidate candidate) = 0;

  virtual std::vector<GpuHit> drain_hits() = 0;
  virtual GpuPhysicalCounters counters() const = 0;
};

class GpuBackendCoordinator final : public GpuBackend {
 public:
  GpuBackendCoordinator(
      const GapcoinPrpValidator &prp_gate,
      const TrunkPowValidGate &pow_valid_gate,
      bool trust_authenticated_gpu_prp_filter = false);

  void activate_work(GpuWork work) override;
  void cancel_generation(std::uint64_t generation) override;

  bool begin_crt_hazard(CrtHazardSeed seed) override;
  GpuCrtRoundRequest next_crt_round(
      std::uint64_t hazard_index,
      std::uint32_t maximum_span) const override;
  BackendDisposition submit_crt_round(
      GpuCrtRoundResult result) override;

  BackendDisposition submit_crt_candidate(
      GpuPowCandidate candidate) override;

  BackendDisposition submit_non_crt_candidate(
      GpuPowCandidate candidate) override;

  std::vector<GpuHit> drain_hits() override;
  GpuPhysicalCounters counters() const override {
    return counters_;
  }

 private:
  BackendDisposition pass_authoritative_pow_gate(
      const GpuPowCandidate &candidate);
  GpuCrtProgress &hazard(std::uint64_t hazard_index);
  const GpuCrtProgress &hazard(
      std::uint64_t hazard_index) const;

  const GapcoinPrpValidator &prp_gate_;
  const TrunkPowValidGate &pow_valid_gate_;
  const bool trust_authenticated_gpu_prp_filter_;
  bool has_work_ = false;
  bool has_seen_generation_ = false;
  std::uint64_t highest_generation_seen_ = 0;
  GpuWork work_;
  GpuPhysicalCounters counters_;
  std::unordered_map<
      std::uint64_t,
      std::unique_ptr<GpuCrtProgress>> hazards_;
  std::deque<GpuHit> hits_;
};

}  // namespace gpu
}  // namespace gapminer

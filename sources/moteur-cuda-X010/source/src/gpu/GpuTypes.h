#pragma once

#include <cstdint>
#include <vector>

namespace gapminer {
namespace gpu {

// Every multi-precision integer crossing the host/GPU boundary is encoded as
// little-endian 32-bit words. This representation is independent of the host
// byte order and can be imported directly by the GMP adapter.
using LittleEndianWords = std::vector<std::uint32_t>;

struct GpuPrpBlocker {
  std::uint64_t generation = 0;
  std::uint32_t device_index = 0;
  std::uint64_t hazard_index = 0;
  std::uint32_t nonce = 0;
  std::uint32_t blocker_offset = 0;
  std::uint32_t scan_cursor = 0;
  std::uint32_t resume_cursor = 0;
  bool gmp630_prp_validated = false;
  LittleEndianWords blocker;
};

// A candidate may reach this structure only after all mode-specific filters.
// It is not a share or a hit until the trunk's authoritative PoW::valid()
// accepts the exact nonce and adder.
struct GpuPowCandidate {
  std::uint64_t generation = 0;
  std::uint32_t device_index = 0;
  std::uint32_t nonce = 0;
  LittleEndianWords adder;
};

struct GpuHit {
  std::uint64_t generation = 0;
  std::uint32_t device_index = 0;
  std::uint32_t nonce = 0;
  LittleEndianWords adder;
};

// Cumulative physical counters. Rates are computed from counter deltas and
// measured wall time. Model-equivalent PPS does not belong in this structure.
struct GpuPhysicalCounters {
  std::uint64_t sieve_positions_tested = 0;
  std::uint64_t fermat_base2_tests = 0;
  std::uint64_t fermat_base2_prps = 0;
  std::uint64_t crt_gpu_ranges_tested = 0;
  std::uint64_t crt_ranges_cleared_without_accepted_blocker = 0;
  std::uint64_t cpu_start_prp_tests = 0;
  std::uint64_t cpu_accepted_starts = 0;
  std::uint64_t gpu_filter_accepted_starts = 0;
  std::uint64_t gpu_validated_starts = 0;
  std::uint64_t cpu_blocker_prp_tests = 0;
  std::uint64_t cpu_accepted_blockers = 0;
  std::uint64_t gpu_filter_accepted_blockers = 0;
  std::uint64_t gpu_validated_blockers = 0;
  std::uint64_t candidates_rejected_by_blocking_prp = 0;
  std::uint64_t pow_valid_calls = 0;
  std::uint64_t pow_valid_accepts = 0;
  std::uint64_t validated_hits_emitted = 0;
  std::uint64_t stale_results_discarded = 0;
};

}  // namespace gpu
}  // namespace gapminer

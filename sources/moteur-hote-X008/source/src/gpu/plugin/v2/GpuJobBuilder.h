#ifndef GAPMINER_GPU_JOB_BUILDER_H
#define GAPMINER_GPU_JOB_BUILDER_H

#include "../../GpuBackend.h"
#include "../../GpuCrtProgress.h"
#include "../../GpuPipelineCandidateDescriptor.h"
#include "gapminer_gpu_executor_abi_v2.h"

#include <cstdint>

namespace gapminer {
namespace gpu {
namespace plugin {
namespace v2 {

/*
 * Inputs deliberately absent from the legacy miner objects.  The builder
 * does not guess a stride, CRT modulus, CRT offset, or dispatch size: those
 * values have to come from a future production scheduler/CRT geometry
 * provider.  All integers use canonical little-endian 32-bit words.
 */
struct GpuIndependentJobRequest {
  std::uint64_t client_round_id = 0;
  std::uint32_t candidate_budget = 0;
  LittleEndianWords canonical_adder;
  LittleEndianWords window_stride;
  bool cancellable = true;
};

struct GpuCrtJobRequest {
  std::uint64_t client_round_id = 0;
  std::uint32_t candidate_budget = 0;
  /* Consecutive CRT rows beginning at round.hazard_index. */
  std::uint32_t row_count = 1;
  /*
   * Explicitly selects the negotiated row-batch result protocol.  This is
   * needed for a final one-row batch; row_count==1 with row_batch==false keeps
   * the original zero-flags ABI-v2 job/result contract.
   */
  bool row_batch = false;
  GpuCrtRoundRequest round;
  LittleEndianWords crt_modulus;
  LittleEndianWords crt_offset;
  bool accept_gmp630_prp_blockers = false;
  bool accept_compact_crt_observations = false;
  bool accept_crt_empty_row_decisions = false;
  bool accept_crt_frontier_candidates = false;
  bool accept_crt_certified_endpoint_pairs = false;
  bool cancellable = true;
};

/*
 * Build a complete ABI-v2 independent-GPU job.  The ABI does not carry an
 * input GpuPipelineCandidateDescriptor or a hazard-range field: descriptors
 * identify observations/results, not an individual dispatch.  A scheduler
 * must therefore define its executor's hazard allocation separately.
 */
gm_gpu_job_v2 build_gpu_independent_job(
    const GpuWork &work,
    const GpuIndependentJobRequest &request);

/*
 * Build one CRT range job.  row_count==1 and row_batch==false preserves the
 * original ABI-v2 single-row contract.  row_batch==true (or row_count>1)
 * encodes the capability-gated consecutive-row extension and applies the
 * same exact scan range to every row.  The canonical CRT base, adder and first
 * row START are derived and checked rather than accepted from an untrusted
 * caller.
 */
gm_gpu_job_v2 build_gpu_crt_job(
    const GpuWork &work,
    const GpuCrtJobRequest &request);

/*
 * Validate a compacted independent descriptor against an already-built job.
 * This validates its arithmetic domain but intentionally cannot claim that
 * the ABI selected this descriptor: ABI-v2 has no dispatch hazard-range.
 */
void validate_gpu_independent_descriptor(
    const gm_gpu_job_v2 &job,
    const GpuPipelineCandidateDescriptor &descriptor);

}  // namespace v2
}  // namespace plugin
}  // namespace gpu
}  // namespace gapminer

#endif

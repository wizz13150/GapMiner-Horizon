#ifndef GAPMINER_GPU_RESULT_ADAPTER_H
#define GAPMINER_GPU_RESULT_ADAPTER_H

#include "gapminer_gpu_executor_abi_v2.h"

#include "../../GpuPipelineBridge.h"

#include <cstdint>
#include <vector>

namespace gapminer {
namespace gpu {
namespace plugin {
namespace v2 {

struct GpuCrtFrontierCandidateResult {
  std::uint64_t hazard_index = 0;
  std::uint32_t candidate_offset = 0;
  GpuPipelineCrtCandidateContext candidate;
};

enum class GpuResultDisposition {
  kChunkBuffered,
  kRoundForwarded,
  kCrtRowBatchReady,
  kCancelled,
  kStale,
  kBackendError
};

/*
 * Authenticated output of one consecutive-row CUDA job.  Every blocker has
 * already crossed the ABI trust boundary and was reconstructed from the
 * authoritative job.  Records marked GMP630-validated may skip the duplicate
 * host PRP call; the final host PoW gate remains mandatory.
 */
struct GpuCrtRowBatchResult {
  std::uint64_t generation = 0;
  std::uint32_t device_index = 0;
  std::uint64_t first_hazard_index = 0;
  std::uint32_t row_count = 0;
  std::uint32_t scan_begin = 0;
  std::uint32_t tested_end = 0;
  /* True even when the exact stream contains zero blocker records. */
  bool gmp630_prp_validated = false;
  /*
   * When true, empty_row_words is the complete fail-closed row bitmap and
   * blockers is empty. Bit i=1 means the authenticated scan for row i was
   * EMPTY; a clear bit rejects the row.
   */
  bool empty_row_decisions_authenticated = false;
  /*
   * True only after the complete candidate stream and its terminal historical
   * empty-row bitmap have crossed the ABI trust boundary atomically.
   */
  bool frontier_candidates_authenticated = false;
  /*
   * When true, endpoint_pair_words is the complete authenticated bitmap.
   * Bit i=1 means both certified endpoints of row i passed base two.
   */
  bool certified_endpoint_pairs_authenticated = false;
  std::vector<std::uint32_t> empty_row_words;
  std::vector<std::uint32_t> endpoint_pair_words;
  std::vector<GpuCrtFrontierCandidateResult> frontier_candidates;
  std::vector<GpuPipelinePrpBlockerContext> blockers;
};

/*
 * Strict host-side trust boundary for ABI-v2 executor output.
 *
 * No record reaches GpuPipelineBridge until the complete ordered result
 * stream has terminated successfully.  Every returned bigint is reconstructed
 * from the authoritative work and submitted job geometry; a plugin cannot
 * smuggle an arbitrary candidate or blocker through this adapter.
 */
class GpuResultAdapter {
 public:
  GpuResultAdapter(GpuPipelineBridge *bridge,
                     bool synthetic_plugin,
                     bool allow_synthetic_plugin);

  void activate_work(const GpuWork &work,
                     bool activate_bridge = true);
  void register_submitted_job(const gm_gpu_job_v2 &job);
  GpuResultDisposition consume_result(
      const gm_gpu_result_v2 &result);
  bool has_completed_crt_row_batch() const {
    return has_completed_crt_row_batch_;
  }
  GpuCrtRowBatchResult take_completed_crt_row_batch();
  void discard_active_job();

  bool has_active_job() const { return has_job_; }
  std::uint32_t expected_chunk_sequence() const {
    return expected_chunk_sequence_;
  }

 private:
  void validate_job(const gm_gpu_job_v2 &job) const;
  void validate_result_envelope(
      const gm_gpu_result_v2 &result) const;
  void buffer_candidates(const gm_gpu_result_v2 &result);
  void buffer_blockers(const gm_gpu_result_v2 &result);
  GpuResultDisposition forward_completed_round(
      const gm_gpu_result_v2 &result);

  GpuPipelineBridge *bridge_;
  bool synthetic_plugin_;
  bool allow_synthetic_plugin_;
  bool has_work_;
  bool has_job_;
  GpuWork work_;
  gm_gpu_job_v2 job_;
  std::uint32_t expected_chunk_sequence_;
  std::uint32_t next_candidate_index_;
  std::uint32_t previous_tested_end_;
  std::uint64_t previous_blocker_hazard_;
  std::uint32_t previous_blocker_offset_;
  bool have_previous_blocker_;
  bool have_result_prp_mode_;
  bool result_prp_mode_;
  bool have_result_compact_mode_;
  bool result_compact_mode_;
  bool have_result_empty_row_mode_;
  bool result_empty_row_mode_;
  bool have_result_frontier_mode_;
  bool result_frontier_mode_;
  bool have_result_endpoint_pair_mode_;
  bool result_endpoint_pair_mode_;
  std::uint64_t previous_candidate_hazard_;
  std::uint32_t previous_candidate_offset_;
  bool have_previous_candidate_;
  std::vector<std::uint32_t> empty_row_words_;
  std::vector<std::uint32_t> endpoint_pair_words_;
  std::vector<GpuPipelineNonCrtCandidateContext> candidates_;
  std::vector<GpuCrtFrontierCandidateResult> crt_candidates_;
  std::vector<GpuPipelinePrpBlockerContext> blockers_;
  bool has_completed_crt_row_batch_;
  GpuCrtRowBatchResult completed_crt_row_batch_;
};

}  // namespace v2
}  // namespace plugin
}  // namespace gpu
}  // namespace gapminer

#endif

#ifndef GAPMINER_GPU_EXECUTOR_SESSION_H
#define GAPMINER_GPU_EXECUTOR_SESSION_H

#include "GpuResultAdapter.h"
#include "gapminer_gpu_executor_abi_v2.h"

#include <cstdint>
#include <string>

namespace gapminer {
namespace gpu {
namespace plugin {
namespace v2 {

enum class GpuExecutorCallStatus {
  kOk,
  kNoResult,
  kOutputFull,
  kBusy,
  kStaleGeneration,
  kCancelled,
  kError
};

/*
 * One non-busy-polling host session for one executor context/device.
 *
 * The scheduler decides when to call poll_once(); this class never starts a
 * CPU spin thread.  ABI v2 intentionally allows only one in-flight job per
 * context.  GPU-CRT can compose a small bounded group of contexts on one
 * device while retaining that per-context invariant.
 */
class GpuExecutorSession {
 public:
  GpuExecutorSession(
      const gm_gpu_api_v2 *api,
      GpuPipelineBridge *bridge,
      bool synthetic_plugin,
      bool allow_synthetic_plugin);
  ~GpuExecutorSession();

  GpuExecutorSession(const GpuExecutorSession &) = delete;
  GpuExecutorSession &operator=(
      const GpuExecutorSession &) = delete;

  bool open(std::uint32_t device_index,
            GpuMiningMode mode,
            std::uint64_t required_capabilities,
            std::string *error);
  /*
   * On failure the context handle remains live and the caller must keep the
   * plugin module loaded.  There is intentionally no result-discarding
   * overload: every explicit close must inspect this result.
   */
  bool close(std::string *error);
  bool opened() const { return context_ != NULL; }

  /*
   * Only the first session in a same-device CRT lane group activates the
   * shared host bridge.  Every other session still authenticates the exact
   * work identity, but cannot reset the host coordinator to the same
   * generation.
   */
  void activate_work(const GpuWork &work,
                     bool activate_bridge = true);
  GpuExecutorCallStatus submit_job_status(
      const gm_gpu_job_v2 &job,
      std::string *error);
  bool submit_job(const gm_gpu_job_v2 &job,
                  std::string *error);

  /*
   * Returns true when one result was consumed.  GM_GPU_E_NO_RESULT is a
   * normal false return with an empty diagnostic, not an error.
   */
  GpuExecutorCallStatus poll_once_status(
      GpuResultDisposition *disposition,
      std::string *error);
  bool poll_once(GpuResultDisposition *disposition,
                 std::string *error);
  bool has_completed_crt_row_batch() const {
    return adapter_.has_completed_crt_row_batch();
  }
  GpuCrtRowBatchResult take_completed_crt_row_batch() {
    return adapter_.take_completed_crt_row_batch();
  }
  bool cancel_generation(std::uint64_t generation,
                         std::uint64_t cancellation_id,
                         std::string *error);
  bool get_state(gm_gpu_context_state_v2 *state,
                 std::string *error) const;
  bool get_counters(gm_gpu_counters_v2 *counters,
                    std::string *error) const;

  std::uint32_t device_index() const { return device_index_; }

 private:
  bool status_error(int32_t status,
                    const char *operation,
                    std::string *error) const;
  std::string plugin_error() const;

  const gm_gpu_api_v2 *api_;
  gm_gpu_context_handle_v2 context_;
  GpuResultAdapter adapter_;
  std::uint32_t device_index_;
  GpuMiningMode mode_;
};

}  // namespace v2
}  // namespace plugin
}  // namespace gpu
}  // namespace gapminer

#endif

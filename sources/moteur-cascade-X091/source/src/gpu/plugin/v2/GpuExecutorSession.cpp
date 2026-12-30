#include "GpuExecutorSession.h"
#include "GpuExecutorLoader.h"

#include <cstring>
#include <exception>
#include <sstream>
#include <stdexcept>

namespace gapminer {
namespace gpu {
namespace plugin {
namespace v2 {
namespace {

template <typename T>
void init_header(T *value) {
  std::memset(value, 0, sizeof(*value));
  value->struct_size = sizeof(*value);
  value->abi_version = GM_GPU_ABI_V2;
}

}  // namespace

GpuExecutorSession::GpuExecutorSession(
    const gm_gpu_api_v2 *api,
    GpuPipelineBridge *bridge,
    bool synthetic_plugin,
    bool allow_synthetic_plugin)
    : api_(api),
      context_(NULL),
      adapter_(
          bridge,
          synthetic_plugin,
          allow_synthetic_plugin),
      device_index_(0u),
      mode_(GpuMiningMode::kGpu) {
  if (api_ == NULL)
    throw std::invalid_argument(
        "GPU executor session requires an API table");
}

GpuExecutorSession::~GpuExecutorSession() {
  std::string error;
  if (!close(&error)) {
    /*
     * Destructors cannot report a recoverable error.  Quarantining the exact
     * loader API table makes its subsequent unload deliberately leak the DLL
     * mapping rather than execute FreeLibrary with a live CUDA context.
     */
    GpuExecutorLoader::quarantine_api_without_unload(api_);
  }
}

bool GpuExecutorSession::open(
    std::uint32_t device_index,
    GpuMiningMode mode,
    std::uint64_t required_capabilities,
    std::string *error) {
  if (error == NULL)
    return false;
  error->clear();
  if (opened()) {
    *error = "GPU executor session is already open";
    return false;
  }
  if (api_->create_context == NULL) {
    *error = "GPU executor API has no create_context function";
    return false;
  }

  gm_gpu_context_create_v2 request;
  init_header(&request);
  request.device_index = device_index;
  request.requested_mode =
      mode == GpuMiningMode::kGpu
          ? GM_GPU_MODE_INDEPENDENT
          : GM_GPU_MODE_CRT;
  request.required_capabilities =
      required_capabilities | GM_GPU_CAP_EXECUTOR;
  /*
   * Deliberately one: result stream validation is atomic per round.  A caller
   * that needs a bounded same-device double buffer creates distinct contexts,
   * each with its own adapter and ordered result stream.
   */
  request.maximum_inflight_jobs = 1u;
  gm_gpu_context_handle_v2 context = NULL;
  const int32_t status =
      api_->create_context(&request, &context);
  if (status != GM_GPU_OK || context == NULL)
    return status_error(status, "create_context", error);

  context_ = context;
  device_index_ = device_index;
  mode_ = mode;
  return true;
}

bool GpuExecutorSession::close(std::string *error) {
  if (error == NULL)
    return false;
  error->clear();
  if (!opened())
    return true;
  if (api_->destroy_context == NULL) {
    *error = "GPU executor API has no destroy_context function";
    return false;
  }
  const int32_t status = api_->destroy_context(context_);
  if (status != GM_GPU_OK)
    return status_error(status, "destroy_context", error);
  context_ = NULL;
  adapter_.discard_active_job();
  if (adapter_.has_completed_crt_row_batch())
    (void)adapter_.take_completed_crt_row_batch();
  return true;
}

void GpuExecutorSession::activate_work(
    const GpuWork &work,
    bool activate_bridge) {
  if (!opened())
    throw std::logic_error(
        "cannot activate work on a closed GPU session");
  if (work.device_index != device_index_ ||
      work.mode != mode_) {
    throw std::invalid_argument(
        "GPU work does not match the session device/mode");
  }
  adapter_.activate_work(work, activate_bridge);
}

GpuExecutorCallStatus GpuExecutorSession::submit_job_status(
    const gm_gpu_job_v2 &job,
    std::string *error) {
  if (error == NULL)
    return GpuExecutorCallStatus::kError;
  error->clear();
  if (!opened()) {
    *error = "cannot submit to a closed GPU session";
    return GpuExecutorCallStatus::kError;
  }
  if (api_->submit_job == NULL) {
    *error = "GPU executor API has no submit_job function";
    return GpuExecutorCallStatus::kError;
  }
  try {
    adapter_.register_submitted_job(job);
  } catch (const std::exception &exception) {
    *error = exception.what();
    return GpuExecutorCallStatus::kError;
  }
  const int32_t status = api_->submit_job(context_, &job);
  if (status == GM_GPU_OK)
    return GpuExecutorCallStatus::kOk;
  adapter_.discard_active_job();
  if (status == GM_GPU_E_OUTPUT_FULL)
    return GpuExecutorCallStatus::kOutputFull;
  if (status == GM_GPU_E_BUSY)
    return GpuExecutorCallStatus::kBusy;
  if (status == GM_GPU_E_STALE_GENERATION)
    return GpuExecutorCallStatus::kStaleGeneration;
  if (status == GM_GPU_E_CANCELLED)
    return GpuExecutorCallStatus::kCancelled;
  status_error(status, "submit_job", error);
  return GpuExecutorCallStatus::kError;
}

bool GpuExecutorSession::submit_job(
    const gm_gpu_job_v2 &job,
    std::string *error) {
  return submit_job_status(job, error) ==
         GpuExecutorCallStatus::kOk;
}

GpuExecutorCallStatus GpuExecutorSession::poll_once_status(
    GpuResultDisposition *disposition,
    std::string *error) {
  if (error == NULL || disposition == NULL)
    return GpuExecutorCallStatus::kError;
  error->clear();
  if (!opened()) {
    *error = "cannot poll a closed GPU session";
    return GpuExecutorCallStatus::kError;
  }
  if (api_->poll_result == NULL) {
    *error = "GPU executor API has no poll_result function";
    return GpuExecutorCallStatus::kError;
  }

  gm_gpu_result_v2 result;
  init_header(&result);
  const int32_t status =
      api_->poll_result(context_, &result);
  if (status == GM_GPU_E_NO_RESULT)
    return GpuExecutorCallStatus::kNoResult;
  if (status != GM_GPU_OK) {
    if (status == GM_GPU_E_OUTPUT_FULL) {
      adapter_.discard_active_job();
      return GpuExecutorCallStatus::kOutputFull;
    }
    if (status == GM_GPU_E_BUSY)
      return GpuExecutorCallStatus::kBusy;
    if (status == GM_GPU_E_STALE_GENERATION) {
      adapter_.discard_active_job();
      return GpuExecutorCallStatus::kStaleGeneration;
    }
    if (status == GM_GPU_E_CANCELLED) {
      adapter_.discard_active_job();
      return GpuExecutorCallStatus::kCancelled;
    }
    status_error(status, "poll_result", error);
    return GpuExecutorCallStatus::kError;
  }
  try {
    *disposition = adapter_.consume_result(result);
  } catch (const std::exception &exception) {
    adapter_.discard_active_job();
    *error = exception.what();
    return GpuExecutorCallStatus::kError;
  }
  return GpuExecutorCallStatus::kOk;
}

bool GpuExecutorSession::poll_once(
    GpuResultDisposition *disposition,
    std::string *error) {
  return poll_once_status(disposition, error) ==
         GpuExecutorCallStatus::kOk;
}

bool GpuExecutorSession::cancel_generation(
    std::uint64_t generation,
    std::uint64_t cancellation_id,
    std::string *error) {
  if (error == NULL)
    return false;
  error->clear();
  if (!opened()) {
    *error = "cannot cancel a closed GPU session";
    return false;
  }
  if (api_->cancel_generation == NULL) {
    *error = "GPU executor does not support cancellation";
    return false;
  }
  gm_gpu_cancel_request_v2 request;
  init_header(&request);
  request.generation = generation;
  request.device_index = device_index_;
  request.cancellation_id = cancellation_id;
  const int32_t status =
      api_->cancel_generation(context_, &request);
  if (status == GM_GPU_OK)
    return true;
  return status_error(status, "cancel_generation", error);
}

bool GpuExecutorSession::get_state(
    gm_gpu_context_state_v2 *state,
    std::string *error) const {
  if (error == NULL || state == NULL)
    return false;
  error->clear();
  if (!opened() || api_->get_context_state == NULL) {
    *error = "GPU context state is unavailable";
    return false;
  }
  init_header(state);
  const int32_t status =
      api_->get_context_state(context_, state);
  if (status == GM_GPU_OK)
    return true;
  return status_error(status, "get_context_state", error);
}

bool GpuExecutorSession::get_counters(
    gm_gpu_counters_v2 *counters,
    std::string *error) const {
  if (error == NULL || counters == NULL)
    return false;
  error->clear();
  if (!opened() || api_->get_counters == NULL) {
    *error = "GPU physical counters are unavailable";
    return false;
  }
  init_header(counters);
  const int32_t status =
      api_->get_counters(context_, counters);
  if (status == GM_GPU_OK)
    return true;
  return status_error(status, "get_counters", error);
}

bool GpuExecutorSession::status_error(
    int32_t status,
    const char *operation,
    std::string *error) const {
  if (error == NULL)
    return false;
  std::ostringstream stream;
  stream << "GPU " << operation
         << " failed with status " << status;
  const std::string detail = plugin_error();
  if (!detail.empty())
    stream << ": " << detail;
  *error = stream.str();
  return false;
}

std::string GpuExecutorSession::plugin_error() const {
  if (!opened() || api_->copy_last_error == NULL)
    return std::string();
  std::uint32_t required = 0u;
  api_->copy_last_error(context_, NULL, 0u, &required);
  if (required == 0u || required > 65536u)
    return std::string();
  std::string result(required, '\0');
  std::uint32_t written = 0u;
  if (api_->copy_last_error(
          context_,
          &result[0],
          required,
          &written) != GM_GPU_OK ||
      written == 0u ||
      written > required) {
    return std::string();
  }
  result.resize(written);
  while (!result.empty() && result[result.size() - 1u] == '\0')
    result.resize(result.size() - 1u);
  return result;
}

}  // namespace v2
}  // namespace plugin
}  // namespace gpu
}  // namespace gapminer

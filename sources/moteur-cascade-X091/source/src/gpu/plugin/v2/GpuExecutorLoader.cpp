#include "GpuExecutorLoader.h"

#include <cstring>
#include <mutex>
#include <set>

#if defined(_WIN32)
#include <windows.h>

#include <vector>
#endif

namespace gapminer {
namespace gpu {
namespace plugin {
namespace v2 {
namespace {

std::mutex quarantined_api_mutex;
std::set<const gm_gpu_api_v2 *> quarantined_apis;

bool consume_api_quarantine(const gm_gpu_api_v2 *api) {
  std::lock_guard<std::mutex> lock(quarantined_api_mutex);
  const std::set<const gm_gpu_api_v2 *>::iterator found =
      quarantined_apis.find(api);
  if (found == quarantined_apis.end())
    return false;
  quarantined_apis.erase(found);
  return true;
}

bool fail(std::string *error, const char *message) {
  if (error != NULL)
    *error = message;
  return false;
}

bool valid_api(const gm_gpu_api_v2 &api,
               std::uint64_t required,
               std::string *error) {
  if (api.abi_version != GM_GPU_ABI_V2 ||
      api.struct_size < sizeof(gm_gpu_api_v2)) {
    return fail(
        error,
        "GPU plugin ABI version or table size is incompatible");
  }
  if ((api.capabilities & required) != required)
    return fail(error, "GPU plugin lacks a required capability");
  if (api.get_plugin_info == NULL ||
      api.copy_last_error == NULL) {
    return fail(
        error,
        "GPU plugin API omits a mandatory function");
  }
  if ((api.capabilities & GM_GPU_CAP_DISCOVERY) != 0u &&
      api.enumerate_devices == NULL) {
    return fail(
        error,
        "GPU plugin advertises discovery without enumeration");
  }
  if ((api.capabilities & GM_GPU_CAP_EXECUTOR) != 0u &&
      (api.create_context == NULL ||
       api.destroy_context == NULL ||
       api.submit_job == NULL ||
       api.poll_result == NULL ||
       api.get_context_state == NULL)) {
    return fail(
        error,
        "GPU plugin advertises execution with an incomplete API");
  }
  if ((api.capabilities & GM_GPU_CAP_CANCELLATION) != 0u &&
      api.cancel_generation == NULL) {
    return fail(
        error,
        "GPU plugin advertises cancellation without its function");
  }
  if ((api.capabilities & GM_GPU_CAP_COUNTERS) != 0u &&
      api.get_counters == NULL) {
    return fail(
        error,
        "GPU plugin advertises counters without their function");
  }
  if ((api.capabilities & GM_GPU_CAP_GPU_CRT) != 0u &&
      (api.capabilities & GM_GPU_CAP_EXECUTOR) == 0u) {
    return fail(
        error,
        "GPU plugin advertises GPU-CRT without execution support");
  }
  if ((api.capabilities &
       GM_GPU_CAP_GPU_CRT_GMP630_PRP) != 0u &&
      (api.capabilities & GM_GPU_CAP_GPU_CRT) == 0u) {
    return fail(
        error,
        "GPU plugin advertises GMP630 CRT PRP without GPU-CRT");
  }
  if ((api.capabilities &
       GM_GPU_CAP_GPU_CRT_EMPTY_ROW_DECISIONS) != 0u &&
      ((api.capabilities & GM_GPU_CAP_GPU_CRT) == 0u ||
       (api.capabilities & GM_GPU_CAP_GPU_CRT_ROW_BATCH) == 0u)) {
    return fail(
        error,
        "GPU plugin advertises CRT row decisions without row-batch GPU-CRT");
  }
  if ((api.capabilities &
       GM_GPU_CAP_CRT_FRONTIER_CANDIDATE_RESULTS) != 0u &&
      ((api.capabilities & GM_GPU_CAP_GPU_CRT) == 0u ||
       (api.capabilities & GM_GPU_CAP_GPU_CRT_ROW_BATCH) == 0u)) {
    return fail(
        error,
        "GPU plugin advertises CRT frontier candidates without row-batch "
        "GPU-CRT");
  }
  if ((api.capabilities &
       GM_GPU_CAP_CRT_CERTIFIED_ENDPOINT_PAIRS) != 0u &&
      ((api.capabilities & GM_GPU_CAP_GPU_CRT) == 0u ||
       (api.capabilities & GM_GPU_CAP_GPU_CRT_ROW_BATCH) == 0u)) {
    return fail(
        error,
        "GPU plugin advertises certified endpoint pairs without row-batch "
        "GPU-CRT");
  }
  return true;
}

#if defined(_WIN32)
std::wstring canonical_path(const std::wstring &path) {
  const DWORD required =
      GetFullPathNameW(path.c_str(), 0u, NULL, NULL);
  if (required == 0u)
    return std::wstring();
  std::vector<wchar_t> buffer(
      static_cast<std::size_t>(required) + 1u, L'\0');
  const DWORD written = GetFullPathNameW(
      path.c_str(),
      static_cast<DWORD>(buffer.size()),
      buffer.data(),
      NULL);
  if (written == 0u || written >= buffer.size())
    return std::wstring();
  return std::wstring(buffer.data(), written);
}
#endif

}  // namespace

GpuExecutorLoader::GpuExecutorLoader()
    : module_(NULL), api_(), info_() {}

GpuExecutorLoader::~GpuExecutorLoader() {
  unload();
}

bool GpuExecutorLoader::load(
    const std::wstring &path,
    std::uint64_t required_capabilities,
    bool allow_synthetic_test_plugin,
    std::string *error) {
  unload();
  if (error == NULL)
    return false;
  error->clear();

#if !defined(_WIN32)
  (void)path;
  (void)required_capabilities;
  (void)allow_synthetic_test_plugin;
  return fail(
      error,
      "the optional GPU plugin is supported only on Windows x64");
#else
  const std::wstring absolute = canonical_path(path);
  if (absolute.empty())
    return fail(error, "could not resolve the GPU plugin path");

  const DWORD search_flags =
      LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR |
      LOAD_LIBRARY_SEARCH_DEFAULT_DIRS;
  HMODULE module =
      LoadLibraryExW(absolute.c_str(), NULL, search_flags);
  if (module == NULL)
    return fail(error, "could not load the optional GPU plugin");

  const FARPROC raw_entry =
      GetProcAddress(module, "gapminer_gpu_get_api_v2");
  if (raw_entry == NULL) {
    FreeLibrary(module);
    return fail(error, "GPU plugin entry point is missing");
  }
  static_assert(
      sizeof(raw_entry) == sizeof(gm_gpu_get_api_fn_v2),
      "Windows function pointer sizes differ");
  gm_gpu_get_api_fn_v2 get_api = NULL;
  std::memcpy(&get_api, &raw_entry, sizeof(get_api));

  gm_gpu_api_v2 candidate;
  std::memset(&candidate, 0, sizeof(candidate));
  candidate.struct_size = sizeof(candidate);
  candidate.abi_version = GM_GPU_ABI_V2;
  const int32_t api_status =
      get_api(GM_GPU_ABI_V2, &candidate);
  if (api_status != GM_GPU_OK ||
      !valid_api(candidate, required_capabilities, error)) {
    FreeLibrary(module);
    return false;
  }

  gm_gpu_plugin_info_v2 info;
  std::memset(&info, 0, sizeof(info));
  info.struct_size = sizeof(info);
  info.abi_version = GM_GPU_ABI_V2;
  const int32_t info_status =
      candidate.get_plugin_info(&info);
  if (info_status != GM_GPU_OK ||
      info.abi_version != GM_GPU_ABI_V2 ||
      info.struct_size < sizeof(info) ||
      info.word_order != GM_GPU_V2_WORD_ORDER_LE32 ||
      (info.capabilities & required_capabilities) !=
          required_capabilities ||
      info.capabilities != candidate.capabilities) {
    FreeLibrary(module);
    return fail(
        error,
        "GPU plugin returned inconsistent plugin information");
  }
  if (!allow_synthetic_test_plugin &&
      (info.capabilities & GM_GPU_CAP_SYNTHETIC_TEST) != 0u) {
    FreeLibrary(module);
    return fail(
        error,
        "synthetic GPU plugins are forbidden in production");
  }
  if (info.plugin_name[sizeof(info.plugin_name) - 1u] != '\0' ||
      info.plugin_build[sizeof(info.plugin_build) - 1u] != '\0') {
    FreeLibrary(module);
    return fail(
        error,
        "GPU plugin returned unterminated identity strings");
  }

  module_ = module;
  api_ = candidate;
  info_ = info;
  return true;
#endif
}

void GpuExecutorLoader::unload() {
#if defined(_WIN32)
  if (module_ != NULL) {
    /*
     * A failed context destruction may leave plugin code referenced by the
     * CUDA runtime.  In that case retain the mapping until process exit.
     */
    if (!consume_api_quarantine(&api_))
      FreeLibrary(static_cast<HMODULE>(module_));
  }
#endif
  module_ = NULL;
  std::memset(&api_, 0, sizeof(api_));
  std::memset(&info_, 0, sizeof(info_));
}

void GpuExecutorLoader::abandon_without_unload() {
  consume_api_quarantine(&api_);
  module_ = NULL;
  std::memset(&api_, 0, sizeof(api_));
  std::memset(&info_, 0, sizeof(info_));
}

void GpuExecutorLoader::quarantine_api_without_unload(
    const gm_gpu_api_v2 *api) {
  if (api == NULL)
    return;
  std::lock_guard<std::mutex> lock(quarantined_api_mutex);
  quarantined_apis.insert(api);
}

bool GpuExecutorLoader::loaded() const {
  return module_ != NULL;
}

const gm_gpu_api_v2 *GpuExecutorLoader::api() const {
  return loaded() ? &api_ : NULL;
}

const gm_gpu_plugin_info_v2 *
GpuExecutorLoader::plugin_info() const {
  return loaded() ? &info_ : NULL;
}

}  // namespace v2
}  // namespace plugin
}  // namespace gpu
}  // namespace gapminer

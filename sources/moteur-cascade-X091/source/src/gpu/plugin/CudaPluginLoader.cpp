#include "CudaPluginLoader.h"

#include <cstring>

#if defined(_WIN32)
#include <windows.h>

#include <vector>
#endif

namespace gapminer {
namespace cuda_plugin {
namespace {

bool fail(std::string *error, const char *message) {
  if (error != NULL)
    *error = message;
  return false;
}

bool valid_api(const gm_cuda_api_v1 &api,
               std::uint64_t required,
               std::string *error) {
  if (api.api_version != GM_CUDA_ABI_V1 ||
      api.struct_size < sizeof(gm_cuda_api_v1)) {
    return fail(
        error,
        "CUDA plugin ABI version or table size is incompatible");
  }
  if ((api.capabilities & required) != required)
    return fail(error, "CUDA plugin lacks a required capability");
  if (api.get_plugin_info == NULL ||
      api.get_context_state == NULL ||
      api.copy_last_error == NULL) {
    return fail(
        error,
        "CUDA plugin API table omits a mandatory function");
  }
  if ((api.capabilities & GM_CUDA_CAP_DISCOVERY) != 0u &&
      api.enumerate_devices == NULL) {
    return fail(
        error,
        "CUDA plugin advertises discovery without enumerate_devices");
  }
  if ((api.capabilities & GM_CUDA_CAP_ROUND_ENVELOPE) != 0u &&
      (api.create_context == NULL ||
       api.destroy_context == NULL ||
       api.cancel_generation == NULL ||
       api.submit_round == NULL ||
       api.poll_event == NULL ||
       api.copy_event_payload == NULL ||
       api.release_event == NULL)) {
    return fail(
        error,
        "CUDA plugin advertises rounds with incomplete functions");
  }
  if ((api.capabilities & GM_CUDA_CAP_GPU_CRT) != 0u &&
      (api.capabilities & GM_CUDA_CAP_ROUND_ENVELOPE) == 0u) {
    return fail(
        error,
        "CUDA plugin advertises GPU-CRT without round support");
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

Loader::Loader() : module_(NULL), api_(), info_() {}

Loader::~Loader() {
  unload();
}

bool Loader::load(const std::wstring &path,
                  std::uint64_t required_capabilities,
                  std::string *error) {
  unload();
  if (error == NULL)
    return false;
  error->clear();

#if !defined(_WIN32)
  (void)path;
  (void)required_capabilities;
  return fail(
      error,
      "the optional CUDA plugin is supported only on Windows x64");
#else
  const std::wstring absolute = canonical_path(path);
  if (absolute.empty())
    return fail(error, "could not resolve the CUDA plugin path");

  const DWORD search_flags =
      LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR |
      LOAD_LIBRARY_SEARCH_DEFAULT_DIRS;
  HMODULE module =
      LoadLibraryExW(absolute.c_str(), NULL, search_flags);
  if (module == NULL)
    return fail(error, "could not load the optional CUDA plugin");

  const FARPROC raw_entry =
      GetProcAddress(module, "gapminer_cuda_get_api_v1");
  if (raw_entry == NULL) {
    FreeLibrary(module);
    return fail(error, "CUDA plugin entry point is missing");
  }
  static_assert(
      sizeof(raw_entry) == sizeof(gm_cuda_get_api_fn_v1),
      "Windows function pointer sizes differ");
  gm_cuda_get_api_fn_v1 get_api = NULL;
  std::memcpy(&get_api, &raw_entry, sizeof(get_api));

  gm_cuda_api_v1 candidate;
  std::memset(&candidate, 0, sizeof(candidate));
  candidate.struct_size = sizeof(candidate);
  const int32_t api_status =
      get_api(GM_CUDA_ABI_V1, &candidate);
  if (api_status != GM_CUDA_OK ||
      !valid_api(candidate, required_capabilities, error)) {
    FreeLibrary(module);
    return false;
  }

  gm_cuda_plugin_info_v1 info;
  std::memset(&info, 0, sizeof(info));
  info.struct_size = sizeof(info);
  const int32_t info_status =
      candidate.get_plugin_info(&info);
  if (info_status != GM_CUDA_OK ||
      info.api_version != GM_CUDA_ABI_V1 ||
      info.struct_size < sizeof(info) ||
      info.abi_word_order != 1u ||
      (info.capabilities & required_capabilities) !=
          required_capabilities ||
      (info.capabilities & candidate.capabilities) !=
          candidate.capabilities) {
    FreeLibrary(module);
    return fail(
        error,
        "CUDA plugin returned inconsistent plugin information");
  }
  if (info.plugin_name[sizeof(info.plugin_name) - 1u] != '\0' ||
      info.plugin_build[sizeof(info.plugin_build) - 1u] != '\0') {
    FreeLibrary(module);
    return fail(
        error,
        "CUDA plugin returned unterminated identity strings");
  }

  module_ = module;
  api_ = candidate;
  info_ = info;
  return true;
#endif
}

void Loader::unload() {
#if defined(_WIN32)
  if (module_ != NULL)
    FreeLibrary(static_cast<HMODULE>(module_));
#endif
  module_ = NULL;
  std::memset(&api_, 0, sizeof(api_));
  std::memset(&info_, 0, sizeof(info_));
}

bool Loader::loaded() const {
  return module_ != NULL;
}

const gm_cuda_api_v1 *Loader::api() const {
  return loaded() ? &api_ : NULL;
}

const gm_cuda_plugin_info_v1 *Loader::plugin_info() const {
  return loaded() ? &info_ : NULL;
}

}  // namespace cuda_plugin
}  // namespace gapminer

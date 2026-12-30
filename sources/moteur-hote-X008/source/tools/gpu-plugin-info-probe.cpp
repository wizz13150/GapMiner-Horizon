#include <windows.h>

#include <cstdint>
#include <cstring>
#include <iostream>

#include "../src/gpu/plugin/v2/gapminer_gpu_executor_abi_v2.h"

int wmain(int argc, wchar_t **argv) {
  if (argc != 2) {
    std::cerr << "usage: gpu-plugin-info-probe <dll>\n";
    return 2;
  }
  HMODULE module = LoadLibraryExW(
      argv[1], nullptr,
      LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
  if (module == nullptr) {
    std::cout << "load=FAIL win32=" << GetLastError() << "\n";
    return 1;
  }
  auto raw = GetProcAddress(module, "gapminer_gpu_get_api_v2");
  if (raw == nullptr) {
    std::cout << "entry=FAIL win32=" << GetLastError() << "\n";
    return 1;
  }
  gm_gpu_get_api_fn_v2 get_api = nullptr;
  std::memcpy(&get_api, &raw, sizeof(get_api));
  gm_gpu_api_v2 api{};
  api.struct_size = sizeof(api);
  api.abi_version = GM_GPU_ABI_V2;
  const int32_t api_status = get_api(GM_GPU_ABI_V2, &api);
  std::cout << "api_status=" << api_status
            << " api_struct=" << api.struct_size
            << " probe_api_struct=" << sizeof(api)
            << " abi=" << api.abi_version
            << " capabilities=" << api.capabilities << "\n";
  if (api_status != GM_GPU_OK || api.get_plugin_info == nullptr)
    return 1;
  gm_gpu_plugin_info_v2 info{};
  info.struct_size = sizeof(info);
  info.abi_version = GM_GPU_ABI_V2;
  const int32_t info_status = api.get_plugin_info(&info);
  std::cout << "info_status=" << info_status
            << " info_struct=" << info.struct_size
            << " probe_info_struct=" << sizeof(info)
            << " info_capabilities=" << info.capabilities
            << " word_order=" << info.word_order
            << " name=" << info.plugin_name
            << " build=" << info.plugin_build << "\n";
  return info_status == GM_GPU_OK ? 0 : 1;
}

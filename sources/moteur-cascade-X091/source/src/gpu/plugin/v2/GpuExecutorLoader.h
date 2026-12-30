#ifndef GAPMINER_GPU_EXECUTOR_LOADER_H
#define GAPMINER_GPU_EXECUTOR_LOADER_H

#include "gapminer_gpu_executor_abi_v2.h"

#include <cstdint>
#include <string>

namespace gapminer {
namespace gpu {
namespace plugin {
namespace v2 {

/*
 * Optional native loader for the production GPU executor.
 *
 * CPU and CPU-CRT binaries do not instantiate this class and therefore keep
 * no CUDA runtime dependency. The plugin path is canonicalized before loading:
 * restricted DLL search on Windows, RTLD_NOW | RTLD_LOCAL on POSIX.
 */
class GpuExecutorLoader {
 public:
  GpuExecutorLoader();
  ~GpuExecutorLoader();

  GpuExecutorLoader(const GpuExecutorLoader &) = delete;
  GpuExecutorLoader &operator=(
      const GpuExecutorLoader &) = delete;

  bool load(const std::wstring &path,
            std::uint64_t required_capabilities,
            bool allow_synthetic_test_plugin,
            std::string *error);
  void unload();
  /*
   * Forget the module handle without calling FreeLibrary.  This is a
   * last-resort teardown path when a plugin refuses to destroy a live
   * context: leaking the mapping until process exit is safer than unloading
   * code that the context may still reference.
   */
  void abandon_without_unload();
  /*
   * Mark the module owning this exact API table as unsafe to unload.  A
   * Session destructor uses this only when destroy_context failed and the
   * caller did not get a chance to perform an explicit controlled teardown.
   */
  static void quarantine_api_without_unload(
      const gm_gpu_api_v2 *api);

  bool loaded() const;
  const gm_gpu_api_v2 *api() const;
  const gm_gpu_plugin_info_v2 *plugin_info() const;

 private:
  void *module_;
  gm_gpu_api_v2 api_;
  gm_gpu_plugin_info_v2 info_;
};

}  // namespace v2
}  // namespace plugin
}  // namespace gpu
}  // namespace gapminer

#endif

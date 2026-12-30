#ifndef GAPMINER_CUDA_PLUGIN_LOADER_H
#define GAPMINER_CUDA_PLUGIN_LOADER_H

#include "gapminer_cuda_plugin_abi_v1.h"

#include <cstdint>
#include <string>

namespace gapminer {
namespace cuda_plugin {

class Loader {
 public:
  Loader();
  ~Loader();
  Loader(const Loader &) = delete;
  Loader &operator=(const Loader &) = delete;

  /*
   * Loading is optional. CPU modes never call this and therefore have no
   * CUDA runtime dependency. The path is canonicalized before Windows loads
   * it with a restricted DLL search policy.
   */
  bool load(const std::wstring &path,
            std::uint64_t required_capabilities,
            std::string *error);
  void unload();

  bool loaded() const;
  const gm_cuda_api_v1 *api() const;
  const gm_cuda_plugin_info_v1 *plugin_info() const;

 private:
  void *module_;
  gm_cuda_api_v1 api_;
  gm_cuda_plugin_info_v1 info_;
};

}  // namespace cuda_plugin
}  // namespace gapminer

#endif

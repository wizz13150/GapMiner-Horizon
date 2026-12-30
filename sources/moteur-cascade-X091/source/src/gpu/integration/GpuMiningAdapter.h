#ifndef GAPMINER_GPU_MINING_ADAPTER_H
#define GAPMINER_GPU_MINING_ADAPTER_H

#include "../miner/GpuMiningEngine.h"
#include "../miner/GpuTemplateEpochGate.h"

#include <cstdint>
#include <memory>
#include <string>

class BlockHeader;
class ShareProcessor;

namespace gapminer {
namespace gpu {
namespace integration {

/*
 * GPU integration boundary around the imported GPU-CRT engine.  It deliberately owns
 * no RPC or submission code: ShareProcessor remains the one submission path
 * for CPU and GPU results alike.
 */
struct GpuMiningAdapterOptions {
  std::wstring plugin_path;
  std::uint32_t cuda_ordinal = 0u;
  bool use_crt = false;
  bool allow_synthetic_test_plugin = false;
  bool trust_authenticated_gpu_prp_filter = false;
  /* Zero keeps the consensus target as the search target. */
  std::uint64_t scientific_search_target_q48 = 0u;
  std::uint32_t crt_rows_per_batch = 32u;
  miner::GpuCrtGeometry crt_geometry;
};

/*
 * A no-work GPU identity record.  It is populated directly through the ABI
 * discovery call: no executor context, work template, ShareProcessor, RPC
 * request, or CUDA job is created by this operation.
 */
struct GpuProbeResult {
  std::string plugin_name;
  std::string plugin_build;
  std::uint64_t plugin_capabilities = 0u;
  std::uint32_t device_index = 0u;
  std::uint32_t cuda_ordinal = 0u;
  std::string device_uuid;
  std::string device_name;
  std::uint64_t device_capabilities = 0u;
};

class GpuMiningAdapter final {
 public:
  GpuMiningAdapter();
  ~GpuMiningAdapter();

  GpuMiningAdapter(const GpuMiningAdapter &) = delete;
  GpuMiningAdapter &operator=(const GpuMiningAdapter &) = delete;

  bool start(const GpuMiningAdapterOptions &options, std::string *error);

  /*
   * Requires CUDA_VISIBLE_DEVICES to have been bound by the caller before
   * loading the plugin.  It accepts exactly one visible GPU and verifies its
   * remapped ordinal and UUID before returning.
   */
  static bool probe(const std::wstring &plugin_path,
                    const std::string &expected_uuid,
                    GpuProbeResult *result,
                    std::string *error);

  /*
   * Establishes the processor epoch before publishing a template.  The
   * engine cannot dispatch a hit into an obsolete ShareProcessor header.
   */
  bool publish(BlockHeader *header,
               ShareProcessor *share_processor,
               std::string *error);

  void stop();
  bool running() const;
  miner::GpuMiningEngineSnapshot snapshot() const;

 private:
  miner::GpuTemplateEpochGate epoch_gate_;
  std::unique_ptr<miner::GpuMiningEngine> engine_;
  std::unique_ptr<BlockHeader> active_epoch_header_;
  bool coalesce_soft_template_refreshes_ = false;
};

}  // namespace integration
}  // namespace gpu
}  // namespace gapminer

#endif

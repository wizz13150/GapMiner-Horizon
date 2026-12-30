#include "GpuMiningAdapter.h"

#include "../plugin/v2/GpuExecutorLoader.h"

#include "../../BlockHeader.h"
#include "../../PoWCore/src/PoWProcessor.h"
#include "../../ShareProcessor.h"

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace gapminer {
namespace gpu {
namespace integration {
namespace {

std::string gpu_uuid_string(const std::uint8_t *bytes,
                               std::size_t size) {
  if (bytes == NULL || size != 16u)
    return std::string();
  std::ostringstream result;
  result << "GPU-" << std::hex << std::nouppercase << std::setfill('0');
  for (std::size_t index = 0u; index < size; ++index) {
    if (index == 4u || index == 6u || index == 8u || index == 10u)
      result << '-';
    result << std::setw(2) << static_cast<unsigned>(bytes[index]);
  }
  return result.str();
}

bool gpu_probe_fail(std::string *error, const std::string &message) {
  if (error != NULL)
    *error = message;
  return false;
}

bool configured_crt_inflight_contexts(std::uint32_t *contexts,
                                      std::string *error) {
  if (contexts == NULL || error == NULL)
    return false;
  *contexts = 1u;
  const char *const raw =
      std::getenv("GAPMINER_GPU_CRT_INFLIGHT_CONTEXTS");
  if (raw == NULL)
    return true;
  if (*raw == '\0') {
    *error = "GAPMINER_GPU_CRT_INFLIGHT_CONTEXTS is empty";
    return false;
  }
  errno = 0;
  char *end = NULL;
  const unsigned long parsed = std::strtoul(raw, &end, 10);
  if (errno != 0 || end == raw || *end != '\0' ||
      parsed < 1ul || parsed > 4ul) {
    *error =
        "GAPMINER_GPU_CRT_INFLIGHT_CONTEXTS must be an integer in [1,4]";
    return false;
  }
  *contexts = static_cast<std::uint32_t>(parsed);
  return true;
}

bool configured_crt_nonce_lanes(std::uint32_t *lanes,
                                std::string *error) {
  if (lanes == NULL || error == NULL)
    return false;
  *lanes = 1u;
  const char *const raw =
      std::getenv("GAPMINER_GPU_CRT_NONCE_LANES");
  if (raw == NULL)
    return true;
  if (*raw == '\0') {
    *error = "GAPMINER_GPU_CRT_NONCE_LANES is empty";
    return false;
  }
  errno = 0;
  char *end = NULL;
  const unsigned long parsed = std::strtoul(raw, &end, 10);
  if (errno != 0 || end == raw || *end != '\0' ||
      parsed < 1ul || parsed > 32ul) {
    *error =
        "GAPMINER_GPU_CRT_NONCE_LANES must be an integer in [1,32]";
    return false;
  }
  *lanes = static_cast<std::uint32_t>(parsed);
  return true;
}

/*
 * A solo GBT refresh can change nTime, the coinbase and therefore the Merkle
 * root while leaving the current block opportunity valid.  Those fields
 * identify one concrete header, but they do not invalidate the preceding
 * header.  Restarting CUDA for each such refresh made the host poll cadence
 * part of GPU throughput.
 *
 * Keep this deliberately stricter than "same height": version, parent,
 * network difficulty, share target and shift all remain hard epoch
 * boundaries.  The active concrete header itself stays in ShareProcessor,
 * so a result can never be attached to a newer Merkle root or timestamp.
 */
bool same_stable_tip_epoch(const BlockHeader &active,
                           const BlockHeader &incoming) {
  return active.version == incoming.version &&
         std::memcmp(active.hash_prev_block,
                     incoming.hash_prev_block,
                     sizeof(active.hash_prev_block)) == 0 &&
         active.difficulty == incoming.difficulty &&
         active.target == incoming.target &&
         active.shift == incoming.shift;
}

}  // namespace

GpuMiningAdapter::GpuMiningAdapter() = default;

GpuMiningAdapter::~GpuMiningAdapter() {
  stop();
}

bool GpuMiningAdapter::probe(const std::wstring &plugin_path,
                            const std::string &expected_uuid,
                            GpuProbeResult *result,
                            std::string *error) {
  if (error != NULL)
    error->clear();
  if (result == NULL)
    return gpu_probe_fail(error, "GPU probe result is null");
  *result = GpuProbeResult();
  if (plugin_path.empty())
    return gpu_probe_fail(error, "GPU probe plugin path is empty");
  if (expected_uuid.empty())
    return gpu_probe_fail(error, "GPU probe expected UUID is empty");

  plugin::v2::GpuExecutorLoader loader;
  const std::uint64_t required_capabilities =
      GM_GPU_CAP_DISCOVERY |
      GM_GPU_CAP_EXECUTOR |
      GM_GPU_CAP_GPU_CRT;
  std::string local_error;
  if (!loader.load(plugin_path,
                   required_capabilities,
                   false,
                   &local_error)) {
    return gpu_probe_fail(
        error,
        local_error.empty() ? "GPU probe could not load CUDA plugin"
                            : local_error);
  }
  const gm_gpu_api_v2 *api = loader.api();
  const gm_gpu_plugin_info_v2 *plugin_info = loader.plugin_info();
  if (api == NULL || plugin_info == NULL || api->enumerate_devices == NULL) {
    return gpu_probe_fail(error, "GPU probe discovery API is unavailable");
  }

  gm_gpu_device_info_v2 device;
  std::memset(&device, 0, sizeof(device));
  device.struct_size = sizeof(device);
  device.abi_version = GM_GPU_ABI_V2;
  const int32_t first_status = api->enumerate_devices(0u, &device);
  if (first_status == GM_GPU_E_NO_RESULT ||
      first_status == GM_GPU_E_INVALID_ARGUMENT) {
    return gpu_probe_fail(
        error, "GPU probe found no CUDA device after UUID isolation");
  }
  if (first_status != GM_GPU_OK ||
      device.struct_size < sizeof(device) ||
      device.abi_version != GM_GPU_ABI_V2 ||
      device.device_name[sizeof(device.device_name) - 1u] != '\0') {
    return gpu_probe_fail(error, "GPU probe received invalid device data");
  }

  const std::string observed_uuid =
      gpu_uuid_string(device.device_uuid, sizeof(device.device_uuid));
  if (device.cuda_ordinal != 0u || observed_uuid != expected_uuid) {
    return gpu_probe_fail(
        error,
        "GPU probe UUID/ordinal mismatch after CUDA visibility binding");
  }

  gm_gpu_device_info_v2 second;
  std::memset(&second, 0, sizeof(second));
  second.struct_size = sizeof(second);
  second.abi_version = GM_GPU_ABI_V2;
  const int32_t second_status = api->enumerate_devices(1u, &second);
  if (second_status == GM_GPU_OK) {
    return gpu_probe_fail(
        error, "GPU probe saw more than one CUDA device after isolation");
  }
  if (second_status != GM_GPU_E_NO_RESULT &&
      second_status != GM_GPU_E_INVALID_ARGUMENT) {
    return gpu_probe_fail(
        error, "GPU probe could not verify CUDA device isolation");
  }

  result->plugin_name = plugin_info->plugin_name;
  result->plugin_build = plugin_info->plugin_build;
  result->plugin_capabilities = plugin_info->capabilities;
  result->device_index = device.device_index;
  result->cuda_ordinal = device.cuda_ordinal;
  result->device_uuid = observed_uuid;
  result->device_name = device.device_name;
  result->device_capabilities = device.capabilities;
  return true;
}

bool GpuMiningAdapter::start(const GpuMiningAdapterOptions &options,
                            std::string *error) {
  if (error != nullptr)
    error->clear();
  if (options.plugin_path.empty()) {
    if (error != nullptr)
      *error = "GPU executor plugin path is empty";
    return false;
  }
  if (engine_.get() != nullptr) {
    if (error != nullptr)
      *error = "GPU-CRT adapter is already started";
    return false;
  }

  const char *const stable_tip_epoch =
      std::getenv("GAPMINER_GPU_CRT_STABLE_TIP_EPOCH");
  coalesce_soft_template_refreshes_ =
      options.use_crt && stable_tip_epoch != nullptr &&
      std::strcmp(stable_tip_epoch, "1") == 0;
  active_epoch_header_.reset();

  miner::GpuMiningEngineOptions engine_options;
  engine_options.plugin_path = options.plugin_path;
  engine_options.cuda_ordinals.push_back(options.cuda_ordinal);
  engine_options.mode = options.use_crt
                            ? GpuMiningMode::kGpuCrt
                            : GpuMiningMode::kGpu;
  engine_options.allow_synthetic_test_plugin =
      options.allow_synthetic_test_plugin;
  engine_options.crt_trust_authenticated_gpu_prp_filter =
      options.trust_authenticated_gpu_prp_filter;
  engine_options.scientific_search_target_q48 =
      options.scientific_search_target_q48;
  engine_options.crt_rows_per_batch = options.crt_rows_per_batch;
  if (options.use_crt &&
      !configured_crt_inflight_contexts(
          &engine_options.crt_inflight_contexts, error)) {
    return false;
  }
  if (options.use_crt &&
      !configured_crt_nonce_lanes(
          &engine_options.crt_nonce_lanes, error)) {
    return false;
  }
  if (options.use_crt)
    engine_options.crt_geometry = options.crt_geometry;

  std::unique_ptr<miner::GpuMiningEngine> candidate(
      new miner::GpuMiningEngine(&epoch_gate_));
  std::string local_error;
  if (!candidate->start(engine_options, &local_error)) {
    if (error != nullptr)
      *error = local_error.empty()
                   ? "GPU executor refused to start"
                   : local_error;
    return false;
  }
  engine_ = std::move(candidate);
  return true;
}

bool GpuMiningAdapter::publish(BlockHeader *header,
                              ShareProcessor *share_processor,
                              std::string *error) {
  if (error != nullptr)
    error->clear();
  if (header == nullptr || share_processor == nullptr ||
      engine_.get() == nullptr) {
    if (error != nullptr)
      *error = "GPU-CRT publication requires header, processor, and engine";
    return false;
  }
  if (coalesce_soft_template_refreshes_ &&
      active_epoch_header_.get() != nullptr &&
      same_stable_tip_epoch(*active_epoch_header_, *header)) {
    /*
     * Preserve both sides of the identity pair: CUDA continues the old
     * header hash and ShareProcessor continues the matching concrete header.
     * A mempool/time-only refresh is still available to the CPU/RPC layer;
     * it simply cannot cancel useful GPU work.
     */
    return true;
  }
  try {
    epoch_gate_.publish_epoch(
        (PoWProcessor *) share_processor, header->target, header->shift);
  } catch (const std::exception &exception) {
    if (error != nullptr)
      *error = exception.what();
    return false;
  }

  /*
   * The epoch gate is published first.  It serializes old GPU dispatches
   * against the old header before the singleton ShareProcessor changes its
   * header, matching the CPU miner's target transition invariant.
   */
  share_processor->update_header(header);

  std::string local_error;
  const bool changed = engine_->publish_template(header, &local_error);
  /*
   * The engine deliberately returns false with an empty error when the
   * template fingerprint is unchanged. RPC refreshes publish periodically,
   * so that result is a successful no-op rather than a fatal mining error.
   */
  if (!changed && !local_error.empty()) {
    if (error != nullptr)
      *error = local_error;
    return false;
  }
  if (changed || active_epoch_header_.get() == nullptr)
    active_epoch_header_.reset(header->clone());
  return true;
}

void GpuMiningAdapter::stop() {
  if (engine_.get() != nullptr) {
    engine_->stop();
    engine_.reset();
  }
  epoch_gate_.clear();
  active_epoch_header_.reset();
}

bool GpuMiningAdapter::running() const {
  return engine_.get() != nullptr && engine_->running();
}

miner::GpuMiningEngineSnapshot GpuMiningAdapter::snapshot() const {
  if (engine_.get() == nullptr)
    return miner::GpuMiningEngineSnapshot();
  return engine_->snapshot();
}

}  // namespace integration
}  // namespace gpu
}  // namespace gapminer

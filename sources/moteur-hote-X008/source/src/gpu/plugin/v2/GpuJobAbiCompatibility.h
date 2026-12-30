#ifndef GAPMINER_GPU_JOB_ABI_COMPATIBILITY_H
#define GAPMINER_GPU_JOB_ABI_COMPATIBILITY_H

#include "gapminer_gpu_executor_abi_v2.h"

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace gapminer {
namespace gpu {
namespace plugin {
namespace v2 {

constexpr std::size_t kLegacyGpuJobV2Size =
    offsetof(gm_gpu_job_v2, search_target_q48);

static_assert(kLegacyGpuJobV2Size == 1400u,
              "legacy GPU job prefix changed");
static_assert(sizeof(gm_gpu_job_v2) == 1408u,
              "extended GPU job size changed");

inline bool gpu_job_header_compatible(
    const gm_gpu_job_v2 *job) noexcept {
  if (job == nullptr || job->abi_version != GM_GPU_ABI_V2)
    return false;
  return job->struct_size == kLegacyGpuJobV2Size ||
         job->struct_size >= sizeof(gm_gpu_job_v2);
}

/*
 * Copy only the advertised, supported prefix into owned storage.  Missing
 * extension bytes are zero, so a legacy job inherits work.exact_target.
 * Partial extensions are rejected instead of being guessed.
 */
inline bool normalize_gpu_job(
    const gm_gpu_job_v2 *source,
    gm_gpu_job_v2 *destination) noexcept {
  if (destination == nullptr || !gpu_job_header_compatible(source))
    return false;
  gm_gpu_job_v2 normalized{};
  const std::size_t copied_size =
      source->struct_size < sizeof(normalized)
          ? static_cast<std::size_t>(source->struct_size)
          : sizeof(normalized);
  std::memcpy(&normalized, source, copied_size);
  normalized.struct_size = sizeof(normalized);
  normalized.abi_version = GM_GPU_ABI_V2;
  *destination = normalized;
  return true;
}

inline std::uint64_t gpu_job_search_target_q48(
    const gm_gpu_job_v2 &job) noexcept {
  if (!gpu_job_header_compatible(&job))
    return 0u;
  if (job.struct_size >= sizeof(gm_gpu_job_v2) &&
      job.search_target_q48 != 0u) {
    return job.search_target_q48;
  }
  return job.work.exact_target;
}

}  // namespace v2
}  // namespace plugin
}  // namespace gpu
}  // namespace gapminer

#endif

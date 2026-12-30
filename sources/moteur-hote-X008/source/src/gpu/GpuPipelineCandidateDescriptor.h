#pragma once

#include <cstddef>
#include <cstdint>

namespace gapminer {
namespace gpu {

// Shared descriptor for CUDA compaction/Fermat kernels. `hazard` is global;
// `reserved` indexes the current device batch. Keep this layout outside any
// benchmark monolith so production and test executors cannot diverge.
struct GpuPipelineCandidateDescriptor {
  std::uint64_t hazard;
  std::uint32_t offset;
  std::uint32_t reserved;
};

static_assert(sizeof(GpuPipelineCandidateDescriptor) == 16,
              "unexpected GPU candidate descriptor size");
static_assert(offsetof(GpuPipelineCandidateDescriptor, hazard) == 0,
              "unexpected GPU candidate hazard offset");
static_assert(offsetof(GpuPipelineCandidateDescriptor, offset) == 8,
              "unexpected GPU candidate position offset");
static_assert(
    offsetof(GpuPipelineCandidateDescriptor, reserved) == 12,
    "unexpected GPU candidate local-hazard offset");

}  // namespace gpu
}  // namespace gapminer

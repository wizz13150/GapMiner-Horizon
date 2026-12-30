#pragma once

#include "GpuBackend.h"

#include "../BlockHeader.h"

#include <cstdint>

namespace gapminer {
namespace gpu {

// Creates the only supported GpuWork representation from the same BlockHeader
// object used by the CPU miner. This prevents a CUDA frontend from inventing
// a hash/nonce pair or silently using a different header encoding.
GpuWork make_gpu_work(BlockHeader *header,
                      std::uint64_t generation,
                      std::uint32_t device_index,
                      GpuMiningMode mode,
                      std::uint64_t search_target_q48 = 0u);

}  // namespace gpu
}  // namespace gapminer

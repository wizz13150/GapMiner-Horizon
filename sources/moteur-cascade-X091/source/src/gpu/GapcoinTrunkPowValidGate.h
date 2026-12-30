#pragma once

#include "GpuBackend.h"

namespace gapminer {
namespace gpu {

// Final host-side authority for GPU and GPU-CRT candidates. This adapter
// deliberately calls the existing PoW implementation instead of reproducing
// any consensus arithmetic in the backend or CUDA plugin.
class GapcoinTrunkPowValidGate final : public TrunkPowValidGate {
 public:
  bool pow_valid(const GpuWork &work,
                 const GpuPowCandidate &candidate) const override;
};

}  // namespace gpu
}  // namespace gapminer

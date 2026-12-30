#pragma once

#include "GpuBackend.h"

#include "../PoWCore/src/PoWProcessor.h"

namespace gapminer {
namespace gpu {

enum class GpuHitDispatchStatus {
  kStaleOrForeign,
  kMalformed,
  kDispatched
};

struct GpuHitDispatchResult {
  GpuHitDispatchStatus status =
      GpuHitDispatchStatus::kMalformed;
  // PoWProcessor::process() requests the current search to reset when true.
  // It does not report network acceptance; RPC submission is asynchronous.
  bool reset_requested = false;
};

// Final host boundary between a GpuHit emitted by GpuBackendCoordinator and
// the miner's existing share path. The coordinator has already performed the
// single authoritative trunk PoW::valid() call. This adapter reconstructs
// that exact PoW from fixed-width work identity plus the validated adder and
// passes it to the same PoWProcessor used by CPU modes.
class GpuHitDispatcher {
 public:
  explicit GpuHitDispatcher(PoWProcessor *processor);

  GpuHitDispatchResult dispatch(const GpuWork &work,
                                const GpuHit &hit) const;

 private:
  PoWProcessor *processor_;
};

}  // namespace gpu
}  // namespace gapminer

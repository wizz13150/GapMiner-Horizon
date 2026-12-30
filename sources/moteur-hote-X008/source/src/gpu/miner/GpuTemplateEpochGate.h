#ifndef GAPMINER_GPU_TEMPLATE_EPOCH_GATE_H
#define GAPMINER_GPU_TEMPLATE_EPOCH_GATE_H

#include "../../PoWCore/src/PoWProcessor.h"

#include <cstdint>
#include <mutex>

namespace gapminer {
namespace gpu {
namespace miner {

/*
 * Serializes an GPU template handoff with any dispatch already entering the
 * legacy PoWProcessor path.  Header identity is still checked by
 * ShareProcessor; target and shift live outside BlockHeader::get_hash(), so
 * they are the explicit epoch invariants enforced here.
 */
class GpuTemplateEpochGate final : public PoWProcessor {
 public:
  GpuTemplateEpochGate();

  std::uint64_t publish_epoch(PoWProcessor *delegate,
                              std::uint64_t target,
                              std::uint16_t shift);
  void clear();

  bool process(PoW *pow) override;

  std::uint64_t epoch() const;

 private:
  mutable std::mutex mutex_;
  PoWProcessor *delegate_;
  std::uint64_t target_;
  std::uint16_t shift_;
  std::uint64_t epoch_;
  bool active_;
};

}  // namespace miner
}  // namespace gpu
}  // namespace gapminer

#endif

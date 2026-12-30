#pragma once

#include "GpuCrtProgress.h"

namespace gapminer {
namespace gpu {

// Host PRP gate matching the current Gapcoin implementation. GMP's 25-round
// result remains probabilistic. Final authority remains trunk PoW::valid().
class GapcoinConsensusPrpValidator final
    : public GapcoinPrpValidator {
 public:
  bool passes_gapcoin_prp_gate(
      const LittleEndianWords &value) const override;
};

}  // namespace gpu
}  // namespace gapminer

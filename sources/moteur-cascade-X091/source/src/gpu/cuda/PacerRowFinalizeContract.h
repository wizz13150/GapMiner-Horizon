#pragma once

#include <cstdint>

namespace gapminer_cuda_detail {

#if defined(__CUDACC__)
#define GAPMINER_PACER_HOST_DEVICE __host__ __device__
#else
#define GAPMINER_PACER_HOST_DEVICE
#endif

/*
 * Pure terminal-state contract shared by the CUDA emitter and its bounded
 * host oracle.  An invalid row always encodes as NONEMPTY (clear bit), so a
 * corrupt or incomplete state can never manufacture a candidate-producing
 * EMPTY row.
 */
struct PacerRowFinalization {
  bool empty;
  bool invalid;
};

GAPMINER_PACER_HOST_DEVICE constexpr PacerRowFinalization
evaluate_pacer_row_finalization(
    bool generation_matches,
    std::uint32_t remaining,
    std::uint32_t disposition,
    std::uint32_t empty_disposition,
    std::uint32_t nonempty_disposition,
    std::uint32_t positive_count,
    std::uint32_t rank_count,
    bool complete_domain) noexcept {
  const bool terminal = disposition == empty_disposition ||
                        disposition == nonempty_disposition;
  const bool empty = disposition == empty_disposition;
  const bool invalid =
      !generation_matches || !terminal || remaining > rank_count ||
      (empty && (!complete_domain || remaining != 0u ||
                 positive_count != 0u)) ||
      (!empty && disposition == nonempty_disposition &&
       positive_count == 0u);
  return PacerRowFinalization{empty && !invalid, invalid};
}

#undef GAPMINER_PACER_HOST_DEVICE

}  // namespace gapminer_cuda_detail

#pragma once
#include <cstdint>
#include <stdexcept>

// Configuration is negotiated before the controller qualifies any kernels.
// Only the per-batch execution domain changes after qualification; do not make
// the configured-owner getter depend on the current shared controller mode.
inline uint32_t mithril_qualified_owners(uint32_t requested, bool authenticated,
    bool selected_sieve, int batch_mode, bool rank_queue, bool pacer) {
  if (!requested) return 0u;
  if (!authenticated || !rank_queue || pacer)
    throw std::runtime_error("X041 requires authenticated G4 row decisions, no PACER");
  if (batch_mode == 0 || batch_mode == 2) {
    if (selected_sieve)
      throw std::runtime_error("X041 qualification batch cannot use selected sieve");
    return 0u; // Preserve the independent exhaustive reference/shadow path.
  }
  if (batch_mode != 1 || !selected_sieve)
    throw std::runtime_error("X041 minimal witnesses require sampled G4 active mode");
  return requested;
}

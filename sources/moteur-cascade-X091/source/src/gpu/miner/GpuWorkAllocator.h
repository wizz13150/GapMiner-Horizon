#ifndef GAPMINER_GPU_WORK_ALLOCATOR_H
#define GAPMINER_GPU_WORK_ALLOCATOR_H

#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace gapminer {
namespace gpu {
namespace miner {

/*
 * Caller-defined, opaque template identity.
 *
 * identity_bytes are only compared for exact equality.  They are not a
 * Gapcoin consensus hash and this allocator performs no PoW/hash validation.
 * The exact target is separate but participates in template equality.
 */
struct GpuTemplateFingerprint {
  std::vector<std::uint8_t> identity_bytes;
  std::uint64_t exact_target = 0;

  bool operator==(const GpuTemplateFingerprint &other) const;
  bool operator!=(const GpuTemplateFingerprint &other) const {
    return !(*this == other);
  }
};

struct GpuWorkAllocatorOptions {
  std::uint32_t first_nonce = 0;
  std::uint32_t last_nonce =
      (std::numeric_limits<std::uint32_t>::max)();

  /*
   * Recovery/test seeds.  The next created work identity and round use
   * seed + 1.  Production callers normally leave these at zero.
   */
  std::uint64_t initial_generation = 0;
  std::uint64_t initial_round_id = 0;
};

enum class GpuAllocationStatus {
  kAllocated,
  kNonceSpaceExhausted
};

/*
 * One stable executor work identity.  Repeated acquire_current_work() calls
 * return the same generation and nonce until rotate_nonce() succeeds or the
 * template changes.
 */
struct GpuWorkAllocation {
  GpuAllocationStatus status =
      GpuAllocationStatus::kNonceSpaceExhausted;
  std::string stable_device_key;
  std::uint64_t generation = 0;
  std::uint32_t nonce = 0;

  bool allocated() const {
    return status == GpuAllocationStatus::kAllocated;
  }
};

/*
 * One client batch/round for the device's current work.  Round ids are
 * per-device monotonic counters and are independent of nonce rotation.
 */
struct GpuRoundAllocation {
  std::string stable_device_key;
  std::uint64_t generation = 0;
  std::uint32_t nonce = 0;
  std::uint64_t round_id = 0;
};

/*
 * Thread-safe host-only allocator for a fixed logical GPU topology.
 *
 * Stable device keys (normally UUID strings) are sorted once.  Lane L uses:
 *
 *   first_nonce + L + rotation_index * device_count
 *
 * Consequently, no nonce is duplicated between devices or rotations within
 * one template.  CUDA ordinals never participate in persistent identity.
 *
 * A template refresh with identical opaque identity and target changes
 * nothing.  A new template invalidates every current work; the next acquire
 * creates fresh, globally increasing work generations.  Per-device round ids
 * continue increasing across nonce rotations and template changes.
 */
class GpuWorkAllocator {
 public:
  explicit GpuWorkAllocator(
      std::vector<std::string> stable_device_keys,
      GpuWorkAllocatorOptions options =
          GpuWorkAllocatorOptions());

  GpuWorkAllocator(const GpuWorkAllocator &) = delete;
  GpuWorkAllocator &operator=(const GpuWorkAllocator &) = delete;

  /*
   * Returns true only when the identity changed.  A true result invalidates
   * all previously acquired work; callers must cancel it in their sessions.
   */
  bool activate_template(
      const GpuTemplateFingerprint &fingerprint);

  /*
   * Lazily creates one work identity for this device, then returns that same
   * identity until explicit rotation or a changed template.
   */
  GpuWorkAllocation acquire_current_work(
      const std::string &stable_device_key);

  /*
   * Advances only client_round_id for the current work.
   */
  GpuRoundAllocation next_round(
      const std::string &stable_device_key);

  /*
   * Called by the host only after the device exhausts its current hazard
   * space.  A successful rotation creates a new nonce and generation without
   * resetting round ids.  Exhaustion is returned explicitly and invalidates
   * the exhausted current work.
   */
  GpuWorkAllocation rotate_nonce(
      const std::string &stable_device_key);

  std::size_t device_count() const;

 private:
  struct DeviceState {
    std::uint64_t lane = 0;
    std::uint64_t next_rotation_index = 0;
    std::uint64_t last_round_id = 0;
    bool has_current_work = false;
    bool nonce_space_exhausted = false;
    std::uint64_t generation = 0;
    std::uint32_t nonce = 0;
  };

  DeviceState &find_device(const std::string &stable_device_key);
  GpuWorkAllocation assign_new_work(
      const std::string &stable_device_key,
      DeviceState &device);
  GpuWorkAllocation exhausted_allocation(
      const std::string &stable_device_key) const;

  mutable std::mutex mutex_;
  std::map<std::string, DeviceState> devices_;
  GpuWorkAllocatorOptions options_;
  bool has_template_;
  GpuTemplateFingerprint fingerprint_;
  std::uint64_t last_generation_;
};

}  // namespace miner
}  // namespace gpu
}  // namespace gapminer

#endif

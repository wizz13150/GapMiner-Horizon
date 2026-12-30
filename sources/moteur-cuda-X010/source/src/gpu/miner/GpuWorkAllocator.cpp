#include "GpuWorkAllocator.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace gapminer {
namespace gpu {
namespace miner {

bool GpuTemplateFingerprint::operator==(
    const GpuTemplateFingerprint &other) const {
  return exact_target == other.exact_target &&
         identity_bytes == other.identity_bytes;
}

GpuWorkAllocator::GpuWorkAllocator(
    std::vector<std::string> stable_device_keys,
    GpuWorkAllocatorOptions options)
    : options_(options),
      has_template_(false),
      fingerprint_(),
      last_generation_(options.initial_generation) {
  if (stable_device_keys.empty())
    throw std::invalid_argument(
        "GPU work allocator requires at least one stable device key");
  if (options_.first_nonce > options_.last_nonce)
    throw std::invalid_argument(
        "GPU nonce range is empty or reversed");

  std::sort(stable_device_keys.begin(), stable_device_keys.end());
  for (std::size_t lane = 0;
       lane < stable_device_keys.size();
       ++lane) {
    const std::string &key = stable_device_keys[lane];
    if (key.empty())
      throw std::invalid_argument(
          "GPU stable device key must not be empty");
    DeviceState state;
    state.lane = static_cast<std::uint64_t>(lane);
    state.last_round_id = options_.initial_round_id;
    const std::pair<std::map<std::string, DeviceState>::iterator, bool>
        inserted = devices_.emplace(key, state);
    if (!inserted.second)
      throw std::invalid_argument(
          "GPU stable device keys must be unique");
  }
}

bool GpuWorkAllocator::activate_template(
    const GpuTemplateFingerprint &fingerprint) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (has_template_ && fingerprint_ == fingerprint)
    return false;

  fingerprint_ = fingerprint;
  has_template_ = true;
  for (std::map<std::string, DeviceState>::iterator it =
           devices_.begin();
       it != devices_.end();
       ++it) {
    DeviceState &device = it->second;
    device.next_rotation_index = 0;
    device.has_current_work = false;
    device.nonce_space_exhausted = false;
    device.generation = 0;
    device.nonce = 0;
  }
  return true;
}

GpuWorkAllocation GpuWorkAllocator::acquire_current_work(
    const std::string &stable_device_key) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!has_template_)
    throw std::logic_error(
        "GPU work acquisition requires an active template");

  DeviceState &device = find_device(stable_device_key);
  if (device.has_current_work) {
    GpuWorkAllocation allocation;
    allocation.status = GpuAllocationStatus::kAllocated;
    allocation.stable_device_key = stable_device_key;
    allocation.generation = device.generation;
    allocation.nonce = device.nonce;
    return allocation;
  }
  if (device.nonce_space_exhausted)
    return exhausted_allocation(stable_device_key);
  return assign_new_work(stable_device_key, device);
}

GpuRoundAllocation GpuWorkAllocator::next_round(
    const std::string &stable_device_key) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!has_template_)
    throw std::logic_error(
        "GPU round allocation requires an active template");

  DeviceState &device = find_device(stable_device_key);
  if (!device.has_current_work)
    throw std::logic_error(
        "GPU round allocation requires current device work");
  if (device.last_round_id ==
      (std::numeric_limits<std::uint64_t>::max)()) {
    throw std::overflow_error(
        "GPU per-device round id space is exhausted");
  }

  ++device.last_round_id;
  GpuRoundAllocation allocation;
  allocation.stable_device_key = stable_device_key;
  allocation.generation = device.generation;
  allocation.nonce = device.nonce;
  allocation.round_id = device.last_round_id;
  return allocation;
}

GpuWorkAllocation GpuWorkAllocator::rotate_nonce(
    const std::string &stable_device_key) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!has_template_)
    throw std::logic_error(
        "GPU nonce rotation requires an active template");

  DeviceState &device = find_device(stable_device_key);
  if (!device.has_current_work) {
    if (device.nonce_space_exhausted)
      return exhausted_allocation(stable_device_key);
    throw std::logic_error(
        "GPU nonce rotation requires current device work");
  }

  device.has_current_work = false;
  return assign_new_work(stable_device_key, device);
}

std::size_t GpuWorkAllocator::device_count() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return devices_.size();
}

GpuWorkAllocator::DeviceState &GpuWorkAllocator::find_device(
    const std::string &stable_device_key) {
  std::map<std::string, DeviceState>::iterator found =
      devices_.find(stable_device_key);
  if (found == devices_.end())
    throw std::invalid_argument(
        "unknown GPU stable device key");
  return found->second;
}

GpuWorkAllocation GpuWorkAllocator::assign_new_work(
    const std::string &stable_device_key,
    DeviceState &device) {
  const std::uint64_t span =
      static_cast<std::uint64_t>(options_.last_nonce) -
      static_cast<std::uint64_t>(options_.first_nonce);
  const std::uint64_t stride =
      static_cast<std::uint64_t>(devices_.size());

  if (device.lane > span ||
      device.next_rotation_index >
          (span - device.lane) / stride) {
    device.nonce_space_exhausted = true;
    device.has_current_work = false;
    return exhausted_allocation(stable_device_key);
  }
  if (last_generation_ ==
      (std::numeric_limits<std::uint64_t>::max)()) {
    throw std::overflow_error(
        "GPU work generation space is exhausted");
  }

  const std::uint64_t nonce =
      static_cast<std::uint64_t>(options_.first_nonce) +
      device.lane + device.next_rotation_index * stride;
  ++last_generation_;
  ++device.next_rotation_index;
  device.generation = last_generation_;
  device.nonce = static_cast<std::uint32_t>(nonce);
  device.has_current_work = true;

  GpuWorkAllocation allocation;
  allocation.status = GpuAllocationStatus::kAllocated;
  allocation.stable_device_key = stable_device_key;
  allocation.generation = device.generation;
  allocation.nonce = device.nonce;
  return allocation;
}

GpuWorkAllocation GpuWorkAllocator::exhausted_allocation(
    const std::string &stable_device_key) const {
  GpuWorkAllocation allocation;
  allocation.status =
      GpuAllocationStatus::kNonceSpaceExhausted;
  allocation.stable_device_key = stable_device_key;
  return allocation;
}

}  // namespace miner
}  // namespace gpu
}  // namespace gapminer

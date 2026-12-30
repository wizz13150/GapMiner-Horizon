#include "GpuTemplateEpochGate.h"

#include <limits>
#include <stdexcept>

namespace gapminer {
namespace gpu {
namespace miner {

GpuTemplateEpochGate::GpuTemplateEpochGate()
    : delegate_(nullptr),
      target_(0u),
      shift_(0u),
      epoch_(0u),
      active_(false) {}

std::uint64_t GpuTemplateEpochGate::publish_epoch(
    PoWProcessor *delegate,
    std::uint64_t target,
    std::uint16_t shift) {
  if (delegate == nullptr)
    throw std::invalid_argument(
        "GPU template epoch requires a PoWProcessor");

  std::lock_guard<std::mutex> lock(mutex_);
  if (epoch_ == (std::numeric_limits<std::uint64_t>::max)())
    throw std::overflow_error(
        "GPU template epoch space is exhausted");
  delegate_ = delegate;
  target_ = target;
  shift_ = shift;
  active_ = true;
  return ++epoch_;
}

void GpuTemplateEpochGate::clear() {
  std::lock_guard<std::mutex> lock(mutex_);
  active_ = false;
  delegate_ = nullptr;
}

bool GpuTemplateEpochGate::process(PoW *pow) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!active_ || delegate_ == nullptr || pow == nullptr ||
      pow->get_target() != target_ ||
      pow->get_shift() != shift_) {
    return true;
  }
  /*
   * Keep the epoch lock through the delegate call.  publish_epoch() can
   * therefore return only after every dispatch admitted by the preceding
   * epoch has finished validation/enqueue against the preceding header.
   */
  return delegate_->process(pow);
}

std::uint64_t GpuTemplateEpochGate::epoch() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return epoch_;
}

}  // namespace miner
}  // namespace gpu
}  // namespace gapminer

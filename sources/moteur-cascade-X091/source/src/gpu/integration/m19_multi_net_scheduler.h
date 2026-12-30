#pragma once

#include "m19_adaptive_prime_net.h"

#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace frontier_m19 {

// A routed probe keeps the scheduling identity out of the CUDA arithmetic
// payload.  The GPU still receives the compact global odd-number index; the
// host uses net_id only to return the verdict to the correct independent net.
struct routed_probe {
  uint32_t net_id = 0;
  scheduled_probe probe{};
};

// Fair work-conserving coordinator for independent M19 nets.  A probable in
// one net intentionally stalls that dependent interval, but must never stall
// unrelated windows.  schedule_ready() therefore walks every net round-robin
// and fills the complete device batch from whatever work is currently ready.
//
// Windows must use disjoint global indices.  This makes the device queue a
// compact uint32 index array and lets result routing fail closed on ambiguity.
class multi_net_scheduler {
 public:
  explicit multi_net_scheduler(std::vector<adaptive_prime_net> nets)
      : nets_(std::move(nets)) {
    if (nets_.empty())
      throw std::invalid_argument("M19 multi-net scheduler needs a net");
    for (size_t item = 1; item < nets_.size(); ++item) {
      // Adjacent nets may share their exact boundary anchor, but their open
      // survivor windows must never overlap.  Reject malformed generic
      // callers before any GPU work is scheduled rather than discovering a
      // collision only if both happen to probe the same index concurrently.
      if (nets_[item].left_anchor_index() <
          nets_[item - 1].right_anchor_index())
        throw std::invalid_argument(
            "M19 multi-net windows overlap or are out of order");
    }
  }

  std::vector<routed_probe> schedule_ready(uint32_t capacity) {
    std::vector<routed_probe> result;
    if (capacity == 0) return result;
    result.reserve(capacity);

    // More than one pass is useful when a single net has multiple independent
    // anchor intervals ready.  Stop after a pass with no admitted work.
    while (result.size() < capacity) {
      bool admitted = false;
      for (size_t offset = 0;
           offset < nets_.size() && result.size() < capacity; ++offset) {
        const size_t slot = (cursor_ + offset) % nets_.size();
        auto probes = nets_[slot].schedule_greedy_right_round(1);
        if (probes.empty()) continue;
        const scheduled_probe probe = probes.front();
        const uint32_t net_id = static_cast<uint32_t>(slot);
        const auto inserted = route_by_index_.emplace(probe.index, net_id);
        if (!inserted.second)
          throw std::logic_error("M19 global probe index belongs to two nets");
        result.push_back({net_id, probe});
        admitted = true;
      }
      cursor_ = (cursor_ + 1) % nets_.size();
      if (!admitted) break;
    }
    return result;
  }

  void apply_fermat_result(uint32_t global_index, bool base2_probable) {
    const uint32_t net_id = routed_net(global_index);
    nets_.at(net_id).apply_fermat_result(global_index, base2_probable);
    if (!base2_probable) route_by_index_.erase(global_index);
  }

  void apply_exact_result(uint32_t global_index, bool is_prime,
                          uint32_t safe_close_below_even = 0) {
    const uint32_t net_id = routed_net(global_index);
    nets_.at(net_id).apply_exact_result(global_index, is_prime,
                                        safe_close_below_even);
    route_by_index_.erase(global_index);
  }

  void admit_speculative_anchor(uint32_t global_index,
                                uint32_t safe_close_below_even) {
    const uint32_t net_id = routed_net(global_index);
    nets_.at(net_id).admit_speculative_anchor(global_index,
                                               safe_close_below_even);
    route_by_index_.erase(global_index);
    if (!speculative_net_by_index_.emplace(global_index, net_id).second)
      throw std::logic_error("duplicate speculative M19 route");
  }

  void confirm_speculative_anchor(uint32_t global_index, bool is_prime) {
    const auto found = speculative_net_by_index_.find(global_index);
    if (found == speculative_net_by_index_.end())
      throw std::logic_error("M19 speculative verdict has no route");
    nets_.at(found->second).confirm_speculative_anchor(global_index, is_prime);
    speculative_net_by_index_.erase(found);
  }

  bool speculative_complete() {
    if (!route_by_index_.empty()) return false;
    for (auto &net : nets_)
      if (!net.speculative_complete()) return false;
    return true;
  }

  bool complete() {
    if (!route_by_index_.empty()) return false;
    for (auto &net : nets_)
      if (!net.complete()) return false;
    return true;
  }

  size_t inflight_count() const { return route_by_index_.size(); }
  size_t net_count() const { return nets_.size(); }
  const adaptive_prime_net &net(size_t index) const { return nets_.at(index); }

 private:
  uint32_t routed_net(uint32_t global_index) const {
    const auto found = route_by_index_.find(global_index);
    if (found == route_by_index_.end())
      throw std::logic_error("M19 verdict has no routed in-flight probe");
    return found->second;
  }

  std::vector<adaptive_prime_net> nets_;
  std::unordered_map<uint32_t, uint32_t> route_by_index_;
  std::unordered_map<uint32_t, uint32_t> speculative_net_by_index_;
  size_t cursor_ = 0;
};

}  // namespace frontier_m19

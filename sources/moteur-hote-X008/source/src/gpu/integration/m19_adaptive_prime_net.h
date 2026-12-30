#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

// Lossless post-sieve scheduler for an adjustable prime-gap merit objective.
//
// Coordinates are odd-number indices: value(index) = n0 + 2*index.  Every
// actual prime in an owned interval must therefore occur either as a verified
// anchor or in sieve_survivors.  A sieve survivor is never treated as prime
// until the exact verifier says so.  A failed Fermat base-2 test, on the other
// hand,
// is a sound composite verdict.
//
// Let L<R be verified primes and T(L)=even_ceiling(19*ln(L)).  If
// R-L<T(L), then R-L<19*ln(L) because R-L is even.  Every consecutive-prime
// gap inside [L,R] has no larger numerator and a no smaller logarithmic
// denominator, so its merit is <19.  All unresolved interior survivors can be
// discarded without modular exponentiation.  Otherwise the scheduler probes
// the farthest survivor that can still close a strict-below-M19 interval from
// the left anchor.  If that safe region contains no untested survivor, it
// advances from the left in gap mode until the next verified prime.  This
// right-cover order avoids the near-2x over-certification of midpoint trees.
// Composite results remove candidates until the interval closes or proves an
// exact M19+ gap.  This is scheduling, not an egress filter.

namespace frontier_m19 {

namespace detail {

// Tiny portable unsigned-128 helper used only to bind the exact network Q48
// merit target without floating-point rounding. MSVC has no standard
// unsigned __int128, and the largest intermediate is below 2^112.
struct uint128_words {
  uint32_t limb[4]{};  // little-endian base 2^32
};

inline uint128_words uint128_from_u64(uint64_t value) {
  uint128_words out{};
  out.limb[0] = static_cast<uint32_t>(value);
  out.limb[1] = static_cast<uint32_t>(value >> 32);
  return out;
}

inline bool uint128_multiply_u32(uint128_words *value, uint32_t factor) {
  uint64_t carry = 0;
  for (uint32_t &word : value->limb) {
    const uint64_t product = static_cast<uint64_t>(word) * factor + carry;
    word = static_cast<uint32_t>(product);
    carry = product >> 32;
  }
  return carry == 0;
}

inline int uint128_compare(const uint128_words &left,
                           const uint128_words &right) {
  for (size_t i = 4; i-- > 0;) {
    if (left.limb[i] != right.limb[i])
      return left.limb[i] < right.limb[i] ? -1 : 1;
  }
  return 0;
}

// value*2^48. Callers cap value below 2^63, so the result fits in 112 bits.
inline uint128_words uint128_shift48_from_u64(uint64_t value) {
  const uint32_t low = static_cast<uint32_t>(value);
  const uint32_t high = static_cast<uint32_t>(value >> 32);
  uint128_words out{};
  out.limb[1] = low << 16;
  out.limb[2] = (low >> 16) | (high << 16);
  out.limb[3] = high >> 16;
  return out;
}

}  // namespace detail

enum class candidate_state : uint8_t {
  untested,
  scheduled_fermat,
  pending_exact,
  composite,
  verified_prime,
  skipped_below_floor,
};

struct verified_anchor {
  uint32_t index = 0;
  // An even threshold no greater than even_ceiling(19*ln(value(index))).
  // Exact services should supply the exact ceiling.  A smaller certified
  // value is safe and only gives up a little pruning.
  uint32_t safe_close_below_even = 0;
};

struct scheduled_probe {
  uint32_t index = 0;
  uint32_t left_anchor = 0;
  uint32_t right_anchor = 0;
};

struct exact_gap {
  uint32_t left_index = 0;
  uint32_t right_index = 0;
  uint64_t gap_even = 0;
};

struct scheduler_stats {
  uint64_t sieve_survivors = 0;
  uint64_t fermat_tests_scheduled = 0;
  uint64_t fermat_composites = 0;
  uint64_t fermat_probables_pending = 0;
  uint64_t exact_tests_resolved = 0;
  uint64_t exact_primes_discovered = 0;
  uint64_t fermat_tests_deleted_by_floor = 0;
  uint64_t terminal_below_floor_intervals = 0;
  uint64_t terminal_exact_gap_intervals = 0;
};

// Fully rigorous fallback for bit sizes 2..147000 and an integer merit target.
// It uses only
// L >= 2^(bits-1) and the strict rational lower bound
// 693147180/1e9 < ln(2).  It is deliberately conservative because the exact
// service can replace it with even_ceiling(target_merit*ln(L)).
inline uint32_t conservative_merit_even_threshold_from_bits(
    uint32_t bits, uint32_t target_merit) {
  if (bits < 2 || bits > 147000)
    throw std::invalid_argument("merit-filter bit length outside 2..147000");
  if (target_merit == 0)
    throw std::invalid_argument("merit-filter target must be positive");
  constexpr uint64_t kLn2LowerNumerator = 693147180ULL;
  constexpr uint64_t kLn2LowerDenominator = 1000000000ULL;
  const uint64_t bit_log_scale =
      static_cast<uint64_t>(bits - 1) * kLn2LowerNumerator;
  if (target_merit > std::numeric_limits<uint64_t>::max() / bit_log_scale)
    throw std::overflow_error("merit-filter threshold product overflow");
  const uint64_t numerator =
      static_cast<uint64_t>(target_merit) * bit_log_scale;
  const uint64_t twice_denominator = 2ULL * kLn2LowerDenominator;
  const uint64_t half_ceiling = numerator / twice_denominator +
      (numerator % twice_denominator != 0 ? 1ULL : 0ULL);
  const uint64_t threshold = 2ULL * half_ceiling;
  if (threshold > std::numeric_limits<uint32_t>::max())
    throw std::overflow_error("merit-filter threshold overflow");
  return static_cast<uint32_t>(threshold);
}

// Exact Q48 binding used by the authenticated network target and by manual UI
// targets after their one-time decimal-to-Q48 conversion. This returns an even
// threshold no greater than even_ceiling(target_merit*ln(N)) for every N with
// the requested bit length. No CPU work is introduced in the mining hot loop.
inline uint32_t conservative_merit_q48_even_threshold_from_bits(
    uint32_t bits, uint64_t target_merit_q48) {
  if (bits < 2 || bits > 147000)
    throw std::invalid_argument("merit-filter bit length outside 2..147000");
  if (target_merit_q48 == 0)
    throw std::invalid_argument("merit-filter Q48 target must be positive");
  constexpr uint32_t kLn2LowerNumerator = 693147180U;
  detail::uint128_words numerator =
      detail::uint128_from_u64(target_merit_q48);
  if (!detail::uint128_multiply_u32(&numerator, bits - 1U) ||
      !detail::uint128_multiply_u32(&numerator, kLn2LowerNumerator))
    throw std::overflow_error("merit-filter Q48 numerator overflow");

  // Find ceil(numerator / (2*1e9*2^48)) without a non-portable 128-bit divide.
  // The quotient is exactly half of the required even threshold.
  constexpr uint32_t kMaxHalf = std::numeric_limits<uint32_t>::max() / 2U;
  const auto scaled_denominator = [](uint32_t multiple) {
    return detail::uint128_shift48_from_u64(
        2000000000ULL * static_cast<uint64_t>(multiple));
  };
  if (detail::uint128_compare(scaled_denominator(kMaxHalf), numerator) < 0)
    throw std::overflow_error("merit-filter Q48 threshold overflow");
  uint32_t low = 1U, high = kMaxHalf;
  while (low < high) {
    const uint32_t middle = low + (high - low) / 2U;
    if (detail::uint128_compare(scaled_denominator(middle), numerator) >= 0)
      high = middle;
    else
      low = middle + 1U;
  }
  return 2U * low;
}

// Compatibility surface for the historical M19 callers. New code should pass
// the authenticated network target (default) or an explicit user target to the
// generic function above.
inline uint32_t conservative_m19_even_threshold_from_bits(uint32_t bits) {
  return conservative_merit_even_threshold_from_bits(bits, 19U);
}

class adaptive_prime_net {
 public:
  adaptive_prime_net(std::vector<uint32_t> sieve_survivors,
                     verified_anchor left, verified_anchor right)
      : survivors_(std::move(sieve_survivors)) {
    validate_anchor(left);
    validate_anchor(right);
    if (left.index >= right.index)
      throw std::invalid_argument("M19 anchors must be strictly ordered");
    std::sort(survivors_.begin(), survivors_.end());
    survivors_.erase(std::unique(survivors_.begin(), survivors_.end()),
                     survivors_.end());
    survivors_.erase(
        std::remove_if(survivors_.begin(), survivors_.end(),
                       [&](uint32_t index) {
                         return index <= left.index || index >= right.index;
                       }),
        survivors_.end());
    states_.assign(survivors_.size(), candidate_state::untested);
    for (size_t slot = 0; slot < survivors_.size(); ++slot) {
      slot_by_index_.emplace(survivors_[slot], slot);
      untested_.insert(survivors_[slot]);
    }
    anchors_.emplace(left.index, left.safe_close_below_even);
    anchors_.emplace(right.index, right.safe_close_below_even);
    stats_.sieve_survivors = survivors_.size();
    settle_terminal_intervals();
  }

  std::vector<scheduled_probe> schedule_greedy_right_round(
      uint32_t capacity) {
    std::vector<scheduled_probe> probes;
    if (capacity == 0) return probes;
    settle_terminal_intervals();
    probes.reserve(std::min<size_t>(capacity, anchors_.size()));
    auto left = anchors_.begin();
    auto right = std::next(left);
    for (; right != anchors_.end() && probes.size() < capacity;
         ++left, ++right) {
      const uint64_t span = even_span(left->first, right->first);
      if (span < left->second) continue;
      if (exact_gaps_.count({left->first, right->first}) != 0) continue;
      // A probable result must be resolved exactly before this interval is
      // split or probed again.  This is the adaptive dependency that deletes
      // work; speculative probes inside an unresolved interval would merely
      // recreate the exhaustive Fermat queue.
      if (has_inflight(left->first, right->first)) continue;
      const auto candidate = farthest_safe_then_gap_untested(
          left->first, right->first, left->second);
      if (candidate == untested_.end()) continue;
      const uint32_t index = *candidate;
      untested_.erase(candidate);
      scheduled_.insert(index);
      state(index) = candidate_state::scheduled_fermat;
      ++stats_.fermat_tests_scheduled;
      probes.push_back({index, left->first, right->first});
    }
    return probes;
  }

  // Source-compatibility bridge for older experimental callers.  The old
  // name no longer describes the algorithm; all new code should use
  // schedule_greedy_right_round().
  std::vector<scheduled_probe> schedule_midpoint_round(uint32_t capacity) {
    return schedule_greedy_right_round(capacity);
  }

  // base2_probable=false is a mathematical composite proof.  A positive
  // Fermat pass is quarantined pending exact verification and is never an
  // anchor by itself.
  void apply_fermat_result(uint32_t index, bool base2_probable) {
    require_state(index, candidate_state::scheduled_fermat);
    scheduled_.erase(index);
    if (base2_probable) {
      state(index) = candidate_state::pending_exact;
      pending_exact_.insert(index);
      ++stats_.fermat_probables_pending;
    } else {
      state(index) = candidate_state::composite;
      ++stats_.fermat_composites;
    }
    settle_terminal_intervals();
  }

  void apply_exact_result(uint32_t index, bool is_prime,
                          uint32_t safe_close_below_even = 0) {
    const candidate_state before = state(index);
    if (before != candidate_state::pending_exact &&
        before != candidate_state::scheduled_fermat)
      throw std::logic_error("exact result for non-pending M19 candidate");
    pending_exact_.erase(index);
    scheduled_.erase(index);
    if (before == candidate_state::pending_exact) {
      if (stats_.fermat_probables_pending == 0)
        throw std::logic_error("M19 pending counter underflow");
      --stats_.fermat_probables_pending;
    }
    ++stats_.exact_tests_resolved;
    if (is_prime) {
      verified_anchor anchor{index, safe_close_below_even};
      validate_anchor(anchor);
      state(index) = candidate_state::verified_prime;
      anchors_.emplace(index, safe_close_below_even);
      ++stats_.exact_primes_discovered;
    } else {
      state(index) = candidate_state::composite;
    }
    settle_terminal_intervals();
  }

  // Admit a Fermat-positive as a provisional anchor so independent GPU work
  // can continue.  Its threshold is a rigorous lower bound; no result is
  // promotable until confirm_speculative_anchor() validates every such anchor.
  void admit_speculative_anchor(uint32_t index,
                                uint32_t safe_close_below_even) {
    require_state(index, candidate_state::pending_exact);
    verified_anchor anchor{index, safe_close_below_even};
    validate_anchor(anchor);
    if (!anchors_.emplace(index, safe_close_below_even).second)
      throw std::logic_error("duplicate speculative M19 anchor");
    settle_terminal_intervals();
  }

  void confirm_speculative_anchor(uint32_t index, bool is_prime) {
    require_state(index, candidate_state::pending_exact);
    if (!is_prime)
      throw std::logic_error("speculative M19 anchor requires field replay");
    pending_exact_.erase(index);
    if (stats_.fermat_probables_pending == 0)
      throw std::logic_error("M19 pending counter underflow");
    --stats_.fermat_probables_pending;
    ++stats_.exact_tests_resolved;
    ++stats_.exact_primes_discovered;
    state(index) = candidate_state::verified_prime;
  }

  bool speculative_complete() {
    settle_terminal_intervals();
    return scheduled_.empty() && untested_.empty();
  }

  bool complete() {
    settle_terminal_intervals();
    if (!scheduled_.empty() || !pending_exact_.empty() || !untested_.empty())
      return false;
    return true;
  }

  const scheduler_stats &stats() const { return stats_; }
  const std::vector<exact_gap> &exact_gaps() const { return exact_gaps_list_; }
  uint32_t left_anchor_index() const { return anchors_.begin()->first; }
  uint32_t right_anchor_index() const { return anchors_.rbegin()->first; }
  uint64_t terminal_intervals() const {
    return stats_.terminal_below_floor_intervals +
           stats_.terminal_exact_gap_intervals;
  }

 private:
  using anchor_map = std::map<uint32_t, uint32_t>;

  static uint64_t even_span(uint32_t left, uint32_t right) {
    return 2ULL * static_cast<uint64_t>(right - left);
  }

  static void validate_anchor(const verified_anchor &anchor) {
    if (anchor.safe_close_below_even < 2 ||
        (anchor.safe_close_below_even & 1U) != 0)
      throw std::invalid_argument("M19 anchor threshold must be positive/even");
  }

  candidate_state &state(uint32_t index) {
    const auto found = slot_by_index_.find(index);
    if (found == slot_by_index_.end())
      throw std::out_of_range("M19 candidate is not a sieve survivor");
    return states_[found->second];
  }

  void require_state(uint32_t index, candidate_state expected) {
    if (state(index) != expected)
      throw std::logic_error("M19 candidate state transition mismatch");
  }

  std::set<uint32_t>::iterator farthest_safe_then_gap_untested(
      uint32_t left, uint32_t right, uint32_t safe_close_below_even) {
    if (untested_.empty()) return untested_.end();
    auto first = untested_.upper_bound(left);
    if (first == untested_.end() || *first >= right) return untested_.end();

    // Values are n0+2*index and closure is strict:
    //   2*(candidate-left) < safe_close_below_even.
    // For an even threshold T, the largest admissible index delta is T/2-1.
    const uint64_t max_safe_delta =
        static_cast<uint64_t>(safe_close_below_even / 2U) - 1ULL;
    const uint64_t safe_limit64 =
        static_cast<uint64_t>(left) + max_safe_delta;
    const uint32_t safe_limit = static_cast<uint32_t>(std::min<uint64_t>(
        safe_limit64, static_cast<uint64_t>(right - 1U)));
    auto after_safe = untested_.upper_bound(safe_limit);
    if (after_safe != untested_.begin()) {
      auto farthest = std::prev(after_safe);
      if (*farthest > left && *farthest < right) return farthest;
    }

    // No safe closing probe remains.  Every survivor up to the safe limit has
    // already received a composite verdict, so advance in ascending gap mode.
    return first;
  }

  bool has_inflight(uint32_t left, uint32_t right) const {
    auto pending = pending_exact_.upper_bound(left);
    if (pending != pending_exact_.end() && *pending < right) return true;
    auto scheduled = scheduled_.upper_bound(left);
    return scheduled != scheduled_.end() && *scheduled < right;
  }

  void settle_terminal_intervals() {
    // Repeat because deleting/marking work is monotone; anchors are only added
    // by apply_exact_result between calls.
    auto left = anchors_.begin();
    auto right = std::next(left);
    for (; right != anchors_.end(); ++left, ++right) {
      const uint64_t span = even_span(left->first, right->first);
      if (span < left->second) {
        uint64_t deleted = 0;
        auto candidate = untested_.upper_bound(left->first);
        while (candidate != untested_.end() && *candidate < right->first) {
          const uint32_t index = *candidate;
          candidate = untested_.erase(candidate);
          state(index) = candidate_state::skipped_below_floor;
          ++deleted;
        }
        if (deleted != 0) {
          stats_.fermat_tests_deleted_by_floor += deleted;
          ++stats_.terminal_below_floor_intervals;
        } else if (terminal_below_floor_.insert(
                       {left->first, right->first}).second) {
          ++stats_.terminal_below_floor_intervals;
        }
        terminal_below_floor_.insert({left->first, right->first});
        continue;
      }
      if (has_inflight(left->first, right->first)) continue;
      const auto unresolved = untested_.upper_bound(left->first);
      if (unresolved != untested_.end() && *unresolved < right->first) continue;
      const std::pair<uint32_t, uint32_t> key{left->first, right->first};
      if (exact_gaps_.insert(key).second) {
        exact_gaps_list_.push_back(
            {left->first, right->first, span});
        ++stats_.terminal_exact_gap_intervals;
      }
    }
  }

  std::vector<uint32_t> survivors_;
  std::vector<candidate_state> states_;
  std::unordered_map<uint32_t, size_t> slot_by_index_;
  std::set<uint32_t> untested_;
  std::set<uint32_t> scheduled_;
  std::set<uint32_t> pending_exact_;
  anchor_map anchors_;
  std::set<std::pair<uint32_t, uint32_t>> terminal_below_floor_;
  std::set<std::pair<uint32_t, uint32_t>> exact_gaps_;
  std::vector<exact_gap> exact_gaps_list_;
  scheduler_stats stats_{};
};

// Public non-M19 name for new integrations; the implementation is entirely
// threshold-driven and is valid for every positive merit target.
using adaptive_merit_prime_net = adaptive_prime_net;

}  // namespace frontier_m19

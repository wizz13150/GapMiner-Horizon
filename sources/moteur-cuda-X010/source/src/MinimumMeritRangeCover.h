#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace gapminer {
namespace minimum_merit {

// A bracket whose endpoints satisfy the caller's canonical prime predicate.
// The endpoints are consecutive with respect to every supplied survivor: the
// range-cover evaluated all unresolved survivors unless a sound below-target
// certificate made their exact state irrelevant.
struct CandidateGapBracket {
  std::uint64_t left;
  std::uint64_t right;

  bool operator==(const CandidateGapBracket& other) const noexcept {
    return left == other.left && right == other.right;
  }
};

struct RangeCoverStats {
  std::uint64_t oracle_calls = 0u;
  std::uint64_t skipped_unknown_candidates = 0u;
  std::uint64_t certified_brackets = 0u;
  std::uint64_t unresolved_brackets = 0u;
};

struct RangeCoverResult {
  std::vector<CandidateGapBracket> gaps_to_examine;
  RangeCoverStats stats;
};

// Certificate-first divide and cover.
//
// left_anchor and right_anchor have already passed the caller's canonical
// prime predicate. survivor_positions is the complete ordered survivor set
// strictly between them. safe_span(left) returns the largest integer span
// that is proven below target for a gap starting at left. prime_oracle(index,
// position) is called lazily and memoized.
//
// The algorithm first seeks a separating prime near the middle of each unsafe
// bracket. A found prime splits the proof problem. A bracket small enough for
// safe_span is certified without evaluating its remaining survivors. If no
// interior survivor passes the oracle, the exact consecutive endpoint bracket
// is emitted for the canonical randomized-difficulty check.
template <class SafeSpanProvider, class PrimeOracle>
RangeCoverResult certificate_first_range_cover(
    std::uint64_t left_anchor,
    std::uint64_t right_anchor,
    const std::vector<std::uint64_t>& survivor_positions,
    SafeSpanProvider safe_span,
    PrimeOracle prime_oracle) {
  if (right_anchor <= left_anchor)
    throw std::invalid_argument("range-cover anchors are reversed");
  if (!std::is_sorted(survivor_positions.begin(),
                      survivor_positions.end()))
    throw std::invalid_argument("range-cover survivors are not sorted");
  for (std::size_t i = 0; i < survivor_positions.size(); ++i) {
    if (survivor_positions[i] <= left_anchor ||
        survivor_positions[i] >= right_anchor ||
        (i != 0u && survivor_positions[i] == survivor_positions[i - 1u])) {
      throw std::invalid_argument(
          "range-cover survivor is outside anchors or duplicated");
    }
  }

  enum class State : std::uint8_t { unknown, composite, prime };
  std::vector<State> states(survivor_positions.size(), State::unknown);
  RangeCoverResult result;

  auto test = [&](std::size_t index) {
    if (states[index] == State::unknown) {
      states[index] = prime_oracle(index, survivor_positions[index])
                          ? State::prime
                          : State::composite;
      ++result.stats.oracle_calls;
    }
    return states[index] == State::prime;
  };

  auto find_middle_prime = [&](std::size_t begin,
                               std::size_t end) -> std::size_t {
    if (begin == end) return end;
    const std::size_t middle = begin + (end - begin) / 2u;
    if (test(middle)) return middle;
    for (std::size_t distance = 1u; distance < end - begin; ++distance) {
      if (middle >= begin + distance && test(middle - distance))
        return middle - distance;
      if (middle + distance < end && test(middle + distance))
        return middle + distance;
    }
    return end;
  };

  struct Task {
    std::uint64_t left;
    std::uint64_t right;
    std::size_t begin;
    std::size_t end;
  };
  std::vector<Task> stack;
  stack.push_back({left_anchor, right_anchor, 0u,
                   survivor_positions.size()});

  while (!stack.empty()) {
    const Task task = stack.back();
    stack.pop_back();
    if (task.right <= task.left)
      throw std::logic_error("range-cover internal bracket reversed");

    const std::uint64_t certified_span = safe_span(task.left);
    const std::uint64_t width = task.right - task.left;
    if (certified_span >= 2u && width <= certified_span) {
      for (std::size_t i = task.begin; i < task.end; ++i) {
        if (states[i] == State::unknown)
          ++result.stats.skipped_unknown_candidates;
      }
      ++result.stats.certified_brackets;
      continue;
    }

    const std::size_t pivot = find_middle_prime(task.begin, task.end);
    if (pivot == task.end) {
      result.gaps_to_examine.push_back({task.left, task.right});
      ++result.stats.unresolved_brackets;
      continue;
    }

    // LIFO: push right first so emitted brackets remain left-to-right.
    stack.push_back({survivor_positions[pivot], task.right,
                     pivot + 1u, task.end});
    stack.push_back({task.left, survivor_positions[pivot],
                     task.begin, pivot});
  }

  return result;
}

}  // namespace minimum_merit
}  // namespace gapminer


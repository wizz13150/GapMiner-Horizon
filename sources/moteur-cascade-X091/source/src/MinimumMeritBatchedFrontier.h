#pragma once

#include "MinimumMeritFilter.h"
#include "MinimumMeritRangeCover.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace gapminer {
namespace minimum_merit {

// Coordinates use the production row's exact integer-offset unit.  For the
// current GPU-CRT rows this is an even offset from the authenticated left
// prime.  The factor is zero when the sieve has no exact compositeness
// certificate; zero never means prime.
struct BatchedFrontierCandidate {
  std::uint64_t position = 0u;
  std::uint64_t factor = 0u;
};

struct BatchedFrontierRange {
  std::uint64_t identity = 0u;
  std::uint64_t left_anchor = 0u;
  std::uint64_t right_anchor = 0u;
  EndpointProof left_proof = EndpointProof::unknown_or_probable;
  EndpointProof right_proof = EndpointProof::unknown_or_probable;
  std::vector<BatchedFrontierCandidate> candidates;
};

struct CertifiedCoordinateSpan {
  bool available = false;
  std::uint64_t greatest_rejectable_span = 0u;
};

enum class FrontierTerminalKind : std::uint8_t {
  factor_composite,
  oracle_composite,
  oracle_prime,
  certified_below_target,
  routed_to_exhaustive,
};

struct FrontierTerminal {
  std::size_t candidate_index = 0u;
  std::uint64_t position = 0u;
  FrontierTerminalKind kind = FrontierTerminalKind::routed_to_exhaustive;
};

struct BatchedFrontierQuery {
  std::size_t range_index = 0u;
  std::size_t candidate_index = 0u;
  std::uint64_t range_identity = 0u;
  std::uint64_t position = 0u;
};

struct BatchedFrontierRangeResult {
  std::uint64_t identity = 0u;
  bool fallback_exhaustive = false;
  std::vector<CandidateGapBracket> gaps_to_examine;
  // Appended only by a monotone prefix drain.  This is therefore the original
  // candidate order without a final sort, even though oracle work completes
  // out of order across ranges and within speculative waves.
  std::vector<FrontierTerminal> ordered_terminals;
};

struct BatchedFrontierStats {
  std::uint64_t generated_candidates = 0u;
  std::uint64_t completed_candidates = 0u;
  std::uint64_t factor_certified = 0u;
  std::uint64_t oracle_tested = 0u;
  std::uint64_t oracle_primes = 0u;
  std::uint64_t oracle_composites = 0u;
  std::uint64_t range_skipped = 0u;
  std::uint64_t routed_to_exhaustive = 0u;
  std::uint64_t certified_brackets = 0u;
  std::uint64_t emitted_brackets = 0u;
  std::uint64_t fallback_ranges = 0u;
  std::uint64_t batch_launches = 0u;
  std::uint64_t maximum_batch = 0u;
};

struct BatchedFrontierResult {
  std::vector<BatchedFrontierRangeResult> ranges;
  BatchedFrontierStats stats;
};

// Multi-range, certificate-first exact frontier.
//
// The single-range prototype produced tiny batches because every dependent
// prime-anchor search launched independently.  Here each live range exposes a
// bounded center-out wave; all waves are coalesced into one oracle launch.
// Only one leftmost task advances per range, which preserves online bracket
// order, while round-robin launch ownership prevents a large row from starving
// the others.
//
// safe_span(range_index, exact_left_anchor) returns a span in the same units as
// candidate.position.  unavailable is fail-open: that task is exhaustively
// resolved by the canonical oracle.  factor_validator is mandatory evidence
// that a nonzero factor really divides the production mpz coordinate.
// batch_prime_oracle returns 0/1 decisions in query order.
template <class SafeSpanProvider,
          class FactorValidator,
          class BatchPrimeOracle>
BatchedFrontierResult certificate_first_batched_frontier(
    const std::vector<BatchedFrontierRange>& ranges,
    std::size_t maximum_queries_per_launch,
    std::size_t probes_per_range,
    SafeSpanProvider safe_span,
    FactorValidator factor_validator,
    BatchPrimeOracle batch_prime_oracle) {
  if (maximum_queries_per_launch == 0u || probes_per_range == 0u)
    throw std::invalid_argument("batched frontier launch bounds must be positive");

  enum class State : std::uint8_t {
    unresolved,
    oracle_pending,
    factor_composite,
    oracle_composite,
    oracle_prime,
    certified_below_target,
    routed_to_exhaustive,
  };
  struct Task {
    std::uint64_t left = 0u;
    std::uint64_t right = 0u;
    std::size_t begin = 0u;
    std::size_t end = 0u;
  };
  struct Search {
    bool active = false;
    std::vector<std::size_t> order;
    std::size_t cursor = 0u;
  };
  struct WorkingRange {
    std::deque<Task> tasks;
    Search search;
    std::vector<State> states;
    std::size_t terminal_cursor = 0u;
  };

  BatchedFrontierResult result;
  result.ranges.resize(ranges.size());
  std::vector<WorkingRange> working(ranges.size());

  const auto terminal_kind = [](State state) {
    switch (state) {
      case State::factor_composite:
        return FrontierTerminalKind::factor_composite;
      case State::oracle_composite:
        return FrontierTerminalKind::oracle_composite;
      case State::oracle_prime:
        return FrontierTerminalKind::oracle_prime;
      case State::certified_below_target:
        return FrontierTerminalKind::certified_below_target;
      case State::routed_to_exhaustive:
        return FrontierTerminalKind::routed_to_exhaustive;
      case State::unresolved:
      case State::oracle_pending:
        throw std::logic_error("attempted to drain a nonterminal candidate");
    }
    throw std::logic_error("unknown frontier terminal state");
  };

  const auto drain = [&](std::size_t range_index) {
    WorkingRange& live = working[range_index];
    BatchedFrontierRangeResult& out = result.ranges[range_index];
    const auto& input = ranges[range_index];
    while (live.terminal_cursor < live.states.size()) {
      const State state = live.states[live.terminal_cursor];
      if (state == State::unresolved || state == State::oracle_pending)
        break;
      const auto& candidate = input.candidates[live.terminal_cursor];
      out.ordered_terminals.push_back(
          {live.terminal_cursor, candidate.position, terminal_kind(state)});
      ++live.terminal_cursor;
    }
  };

  for (std::size_t r = 0u; r < ranges.size(); ++r) {
    const auto& input = ranges[r];
    auto& live = working[r];
    auto& out = result.ranges[r];
    out.identity = input.identity;
    if (r != 0u && input.identity <= ranges[r - 1u].identity)
      throw std::invalid_argument("batched frontier identities are not strictly ordered");
    if (input.right_anchor <= input.left_anchor)
      throw std::invalid_argument("batched frontier anchors are reversed");

    live.states.assign(input.candidates.size(), State::unresolved);
    result.stats.generated_candidates += input.candidates.size();
    for (std::size_t i = 0u; i < input.candidates.size(); ++i) {
      const auto& candidate = input.candidates[i];
      if (candidate.position <= input.left_anchor ||
          candidate.position >= input.right_anchor ||
          (i != 0u &&
           candidate.position <= input.candidates[i - 1u].position)) {
        throw std::invalid_argument(
            "batched frontier candidate is outside anchors or unordered");
      }
      if (candidate.factor != 0u) {
        if (candidate.factor <= 1u ||
            !factor_validator(r, i, candidate.position, candidate.factor)) {
          throw std::invalid_argument("invalid production composite certificate");
        }
        live.states[i] = State::factor_composite;
      }
    }

    if (input.left_proof != EndpointProof::exact_prime ||
        input.right_proof != EndpointProof::exact_prime) {
      out.fallback_exhaustive = true;
      ++result.stats.fallback_ranges;
      for (State& state : live.states) {
        if (state == State::unresolved)
          state = State::routed_to_exhaustive;
      }
    } else {
      live.tasks.push_back({input.left_anchor, input.right_anchor, 0u,
                            input.candidates.size()});
    }
    drain(r);
  }

  const auto reset_search = [](Search* search) {
    search->active = false;
    search->order.clear();
    search->cursor = 0u;
  };

  const auto make_order = [](std::size_t begin, std::size_t end) {
    std::vector<std::size_t> order;
    order.reserve(end - begin);
    if (begin == end) return order;
    const std::size_t middle = begin + (end - begin) / 2u;
    order.push_back(middle);
    for (std::size_t distance = 1u; distance < end - begin; ++distance) {
      if (middle >= begin + distance)
        order.push_back(middle - distance);
      if (middle + distance < end)
        order.push_back(middle + distance);
    }
    return order;
  };

  const auto split_on_prime = [&](std::size_t range_index,
                                  std::size_t pivot) {
    auto& live = working[range_index];
    if (live.tasks.empty())
      throw std::logic_error("batched frontier split without task");
    const Task task = live.tasks.front();
    live.tasks.pop_front();
    const std::uint64_t position = ranges[range_index].candidates[pivot].position;
    live.tasks.push_front({position, task.right, pivot + 1u, task.end});
    live.tasks.push_front({task.left, position, task.begin, pivot});
    reset_search(&live.search);
  };

  const auto settle_without_queries = [&](std::size_t range_index) {
    auto& live = working[range_index];
    auto& out = result.ranges[range_index];
    while (!live.tasks.empty()) {
      const Task task = live.tasks.front();
      if (task.right <= task.left)
        throw std::logic_error("batched frontier internal bracket reversed");
      if (!live.search.active) {
        const CertifiedCoordinateSpan certified =
            safe_span(range_index, task.left);
        const std::uint64_t width = task.right - task.left;
        if (certified.available &&
            certified.greatest_rejectable_span >= 2u &&
            width <= certified.greatest_rejectable_span) {
          for (std::size_t i = task.begin; i < task.end; ++i) {
            if (live.states[i] == State::unresolved)
              live.states[i] = State::certified_below_target;
            else if (live.states[i] == State::oracle_pending)
              throw std::logic_error("pending oracle inside certified bracket");
          }
          ++result.stats.certified_brackets;
          live.tasks.pop_front();
          drain(range_index);
          continue;
        }
        live.search.active = true;
        live.search.order = make_order(task.begin, task.end);
        live.search.cursor = 0u;
      }

      bool split = false;
      while (live.search.cursor < live.search.order.size()) {
        const std::size_t index =
            live.search.order[live.search.cursor];
        const State state = live.states[index];
        if (state == State::oracle_prime) {
          split_on_prime(range_index, index);
          split = true;
          break;
        }
        if (state == State::unresolved || state == State::oracle_pending)
          return;
        ++live.search.cursor;
      }
      if (split) continue;
      if (live.search.cursor == live.search.order.size()) {
        if (!out.gaps_to_examine.empty() &&
            task.left < out.gaps_to_examine.back().right) {
          throw std::logic_error("batched frontier emitted out of order");
        }
        out.gaps_to_examine.push_back({task.left, task.right});
        ++result.stats.emitted_brackets;
        live.tasks.pop_front();
        reset_search(&live.search);
        continue;
      }
      return;
    }
  };

  std::size_t round_robin_start = 0u;
  while (true) {
    bool any_tasks = false;
    for (std::size_t r = 0u; r < ranges.size(); ++r) {
      settle_without_queries(r);
      any_tasks = any_tasks || !working[r].tasks.empty();
    }
    if (!any_tasks) break;

    std::vector<BatchedFrontierQuery> queries;
    queries.reserve(maximum_queries_per_launch);
    std::size_t last_visited = round_robin_start;
    for (std::size_t offset = 0u;
         offset < ranges.size() &&
         queries.size() < maximum_queries_per_launch;
         ++offset) {
      const std::size_t r = (round_robin_start + offset) % ranges.size();
      last_visited = r;
      auto& live = working[r];
      if (live.tasks.empty() || !live.search.active) continue;
      std::size_t owned = 0u;
      while (live.search.cursor < live.search.order.size() &&
             owned < probes_per_range &&
             queries.size() < maximum_queries_per_launch) {
        const std::size_t index = live.search.order[live.search.cursor++];
        State& state = live.states[index];
        if (state == State::oracle_prime) {
          --live.search.cursor;
          break;
        }
        if (state != State::unresolved) continue;
        state = State::oracle_pending;
        const auto& candidate = ranges[r].candidates[index];
        queries.push_back({r, index, ranges[r].identity, candidate.position});
        ++owned;
      }
    }
    if (!ranges.empty())
      round_robin_start = (last_visited + 1u) % ranges.size();
    if (queries.empty())
      throw std::logic_error("batched frontier made no finite progress");

    const std::vector<std::uint8_t> answers = batch_prime_oracle(queries);
    if (answers.size() != queries.size())
      throw std::runtime_error("batched prime oracle size mismatch");
    ++result.stats.batch_launches;
    result.stats.maximum_batch = std::max<std::uint64_t>(
        result.stats.maximum_batch, queries.size());
    for (std::size_t i = 0u; i < queries.size(); ++i) {
      if (answers[i] > 1u)
        throw std::runtime_error("batched prime oracle returned invalid state");
      const auto& query = queries[i];
      State& state = working[query.range_index].states[query.candidate_index];
      if (state != State::oracle_pending)
        throw std::logic_error("batched candidate completed more than once");
      state = answers[i] != 0u ? State::oracle_prime
                               : State::oracle_composite;
      ++result.stats.oracle_tested;
      drain(query.range_index);
    }

    // A speculative wave may contain several primes.  Rewind each active
    // search to the first resolved member of its center-out order so the
    // deterministic earliest pivot is selected without retesting anything.
    for (std::size_t r = 0u; r < ranges.size(); ++r) {
      Search& search = working[r].search;
      if (search.active) search.cursor = 0u;
    }
  }

  for (std::size_t r = 0u; r < ranges.size(); ++r) {
    drain(r);
    auto& live = working[r];
    auto& out = result.ranges[r];
    if (live.terminal_cursor != live.states.size() ||
        out.ordered_terminals.size() != live.states.size()) {
      throw std::logic_error("batched frontier terminal drain mismatch");
    }
    for (std::size_t i = 0u; i < live.states.size(); ++i) {
      if (out.ordered_terminals[i].candidate_index != i ||
          out.ordered_terminals[i].position != ranges[r].candidates[i].position)
        throw std::logic_error("batched frontier terminal order mismatch");
      switch (live.states[i]) {
        case State::factor_composite:
          ++result.stats.factor_certified;
          break;
        case State::oracle_composite:
          ++result.stats.oracle_composites;
          break;
        case State::oracle_prime:
          ++result.stats.oracle_primes;
          break;
        case State::certified_below_target:
          ++result.stats.range_skipped;
          break;
        case State::routed_to_exhaustive:
          ++result.stats.routed_to_exhaustive;
          break;
        case State::unresolved:
        case State::oracle_pending:
          throw std::logic_error("batched frontier unresolved terminal");
      }
    }
  }

  result.stats.completed_candidates =
      result.stats.factor_certified + result.stats.oracle_composites +
      result.stats.oracle_primes + result.stats.range_skipped +
      result.stats.routed_to_exhaustive;
  if (result.stats.completed_candidates != result.stats.generated_candidates ||
      result.stats.oracle_tested != result.stats.oracle_composites +
                                        result.stats.oracle_primes) {
    throw std::logic_error("batched frontier conservation mismatch");
  }
  return result;
}

}  // namespace minimum_merit
}  // namespace gapminer

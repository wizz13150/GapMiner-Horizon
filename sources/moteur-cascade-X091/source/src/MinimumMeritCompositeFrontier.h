#pragma once

#include "MinimumMeritRangeCover.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace gapminer {
namespace minimum_merit {

struct CompositeFrontierStats {
  std::uint64_t generated_candidates = 0u;
  std::uint64_t completed_candidates = 0u;
  std::uint64_t factor_certified = 0u;
  std::uint64_t oracle_tested = 0u;
  std::uint64_t oracle_primes = 0u;
  std::uint64_t oracle_composites = 0u;
  std::uint64_t range_skipped = 0u;
  std::uint64_t certified_brackets = 0u;
  std::uint64_t emitted_brackets = 0u;
  std::uint64_t batch_launches = 0u;
  std::uint64_t maximum_batch = 0u;
};

struct CompositeFrontierResult {
  std::vector<CandidateGapBracket> gaps_to_examine;
  CompositeFrontierStats stats;
};

// Exact composite certificates plus a breadth-first prime-anchor frontier.
//
// factor_certificates[i] is either zero (unresolved) or a proper factor of
// candidate_positions[i]. A nonzero certificate is checked before use. A zero
// never means prime. The batch oracle receives only unresolved candidates and
// must return the caller's canonical exact-prime decision for each one.
//
// Every input candidate reaches exactly one terminal state: factor-certified
// composite, oracle composite, oracle prime anchor, or range-irrelevant under
// a sound below-target certificate. No Top-K, replacement, early-positive gap
// decision, or probabilistic score exists in this contract.
template <class SafeSpanProvider, class BatchPrimeOracle>
CompositeFrontierResult certificate_first_composite_frontier(
    std::uint64_t left_anchor,
    std::uint64_t right_anchor,
    const std::vector<std::uint64_t>& candidate_positions,
    const std::vector<std::uint64_t>& factor_certificates,
    SafeSpanProvider safe_span,
    BatchPrimeOracle batch_prime_oracle) {
  if (right_anchor <= left_anchor)
    throw std::invalid_argument("composite-frontier anchors are reversed");
  if (candidate_positions.size() != factor_certificates.size())
    throw std::invalid_argument("composite-frontier certificate size mismatch");
  if (!std::is_sorted(candidate_positions.begin(), candidate_positions.end()))
    throw std::invalid_argument("composite-frontier candidates are not sorted");

  enum class State : std::uint8_t {
    unresolved,
    factor_composite,
    oracle_composite,
    oracle_prime,
    range_skipped,
  };
  std::vector<State> states(candidate_positions.size(), State::unresolved);
  CompositeFrontierResult result;
  result.stats.generated_candidates = candidate_positions.size();

  for (std::size_t i = 0u; i < candidate_positions.size(); ++i) {
    const std::uint64_t value = candidate_positions[i];
    if (value <= left_anchor || value >= right_anchor ||
        (i != 0u && value == candidate_positions[i - 1u])) {
      throw std::invalid_argument(
          "composite-frontier candidate is outside anchors or duplicated");
    }
    const std::uint64_t factor = factor_certificates[i];
    if (factor != 0u) {
      if (factor <= 1u || factor >= value || value % factor != 0u)
        throw std::invalid_argument("invalid exact composite certificate");
      states[i] = State::factor_composite;
    }
  }

  struct Task {
    std::uint64_t left;
    std::uint64_t right;
    std::size_t begin;
    std::size_t end;
  };
  struct Search {
    Task task;
    std::vector<std::size_t> order;
    std::size_t cursor = 0u;
    std::size_t pivot = 0u;
    bool found = false;
    bool exhausted = false;
  };

  std::vector<Task> tasks{{left_anchor, right_anchor, 0u,
                           candidate_positions.size()}};
  while (!tasks.empty()) {
    std::vector<Search> searches;
    searches.reserve(tasks.size());
    for (const Task& task : tasks) {
      if (task.right <= task.left)
        throw std::logic_error("composite-frontier internal bracket reversed");
      const std::uint64_t span = task.right - task.left;
      const std::uint64_t certified = safe_span(task.left);
      if (certified >= 2u && span <= certified) {
        for (std::size_t i = task.begin; i < task.end; ++i) {
          if (states[i] == State::unresolved)
            states[i] = State::range_skipped;
        }
        ++result.stats.certified_brackets;
        continue;
      }

      Search search;
      search.task = task;
      search.pivot = task.end;
      search.order.reserve(task.end - task.begin);
      if (task.begin != task.end) {
        const std::size_t middle =
            task.begin + (task.end - task.begin) / 2u;
        search.order.push_back(middle);
        for (std::size_t distance = 1u;
             distance < task.end - task.begin; ++distance) {
          if (middle >= task.begin + distance)
            search.order.push_back(middle - distance);
          if (middle + distance < task.end)
            search.order.push_back(middle + distance);
        }
      }
      searches.push_back(std::move(search));
    }

    while (true) {
      std::vector<std::size_t> query_indices;
      std::vector<std::uint64_t> query_positions;
      std::vector<std::size_t> query_owners;
      for (std::size_t owner = 0u; owner < searches.size(); ++owner) {
        Search& search = searches[owner];
        if (search.found || search.exhausted) continue;
        while (search.cursor < search.order.size() &&
               states[search.order[search.cursor]] != State::unresolved) {
          ++search.cursor;
        }
        if (search.cursor == search.order.size()) {
          search.exhausted = true;
          continue;
        }
        const std::size_t index = search.order[search.cursor++];
        query_indices.push_back(index);
        query_positions.push_back(candidate_positions[index]);
        query_owners.push_back(owner);
      }
      if (query_indices.empty()) break;

      const std::vector<std::uint8_t> answers =
          batch_prime_oracle(query_indices, query_positions);
      if (answers.size() != query_indices.size())
        throw std::runtime_error("batch prime oracle size mismatch");
      ++result.stats.batch_launches;
      result.stats.maximum_batch = std::max<std::uint64_t>(
          result.stats.maximum_batch, query_indices.size());
      for (std::size_t i = 0u; i < query_indices.size(); ++i) {
        if (answers[i] > 1u)
          throw std::runtime_error("batch prime oracle returned invalid state");
        const std::size_t index = query_indices[i];
        if (states[index] != State::unresolved)
          throw std::logic_error("candidate completed more than once");
        ++result.stats.oracle_tested;
        if (answers[i] != 0u) {
          states[index] = State::oracle_prime;
          Search& owner = searches[query_owners[i]];
          if (!owner.found) {
            owner.found = true;
            owner.pivot = index;
          }
        } else {
          states[index] = State::oracle_composite;
        }
      }
    }

    std::vector<Task> next_tasks;
    next_tasks.reserve(searches.size() * 2u);
    for (const Search& search : searches) {
      if (!search.found) {
        result.gaps_to_examine.push_back(
            {search.task.left, search.task.right});
        continue;
      }
      const std::size_t pivot = search.pivot;
      next_tasks.push_back({search.task.left, candidate_positions[pivot],
                            search.task.begin, pivot});
      next_tasks.push_back({candidate_positions[pivot], search.task.right,
                            pivot + 1u, search.task.end});
    }
    tasks = std::move(next_tasks);
  }

  std::sort(result.gaps_to_examine.begin(), result.gaps_to_examine.end(),
            [](const CandidateGapBracket& a, const CandidateGapBracket& b) {
              return a.left < b.left ||
                     (a.left == b.left && a.right < b.right);
            });
  for (std::size_t i = 1u; i < result.gaps_to_examine.size(); ++i) {
    if (result.gaps_to_examine[i] == result.gaps_to_examine[i - 1u])
      throw std::logic_error("duplicate emitted bracket");
  }

  for (const State state : states) {
    switch (state) {
      case State::factor_composite:
        ++result.stats.factor_certified;
        break;
      case State::oracle_composite:
        ++result.stats.oracle_composites;
        break;
      case State::oracle_prime:
        ++result.stats.oracle_primes;
        break;
      case State::range_skipped:
        ++result.stats.range_skipped;
        break;
      case State::unresolved:
        throw std::logic_error("unresolved candidate escaped terminal drain");
    }
  }
  result.stats.completed_candidates =
      result.stats.factor_certified + result.stats.oracle_composites +
      result.stats.oracle_primes + result.stats.range_skipped;
  result.stats.emitted_brackets = result.gaps_to_examine.size();
  if (result.stats.completed_candidates != result.stats.generated_candidates ||
      result.stats.oracle_tested != result.stats.oracle_composites +
                                        result.stats.oracle_primes) {
    throw std::logic_error("composite-frontier conservation mismatch");
  }
  return result;
}

}  // namespace minimum_merit
}  // namespace gapminer

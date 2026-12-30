#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gapminer {
namespace minimum_merit {
namespace device_frontier {

constexpr std::uint64_t unavailable_safe_span = ~std::uint64_t{0u};

enum TerminalState : std::uint8_t {
  unresolved = 0u,
  oracle_pending = 1u,
  factor_composite = 2u,
  oracle_composite = 3u,
  oracle_prime = 4u,
  certified_below_target = 5u,
  routed_to_exhaustive = 6u,
};

enum ErrorCode : std::uint32_t {
  success = 0u,
  invalid_launch_contract = 1u,
  invalid_range_identity = 2u,
  invalid_range_geometry = 3u,
  invalid_candidate_geometry = 4u,
  invalid_candidate_evidence = 5u,
  task_capacity_exhausted = 6u,
  query_capacity_exhausted = 7u,
  gap_capacity_exhausted = 8u,
  stale_generation = 9u,
  no_finite_progress = 10u,
  iteration_guard_exhausted = 11u,
  terminal_conservation_mismatch = 12u,
};

struct DeviceRange {
  std::uint64_t identity;
  std::uint64_t left_anchor;
  std::uint64_t right_anchor;
  std::uint32_t candidate_begin;
  std::uint32_t candidate_count;
  std::uint32_t safe_span_begin;
  std::uint32_t task_begin;
  std::uint32_t task_capacity;
  std::uint32_t gap_begin;
  std::uint32_t gap_capacity;
  std::uint64_t generation;
  std::uint8_t exact_endpoints;
};

struct DeviceTask {
  std::uint64_t left;
  std::uint64_t right;
  std::int32_t left_candidate;
  std::uint32_t begin;
  std::uint32_t end;
};

struct DeviceRangeState {
  std::uint32_t task_size;
  std::uint32_t search_cursor;
  std::uint8_t search_active;
};

struct DeviceStats {
  std::uint64_t generated_candidates;
  std::uint64_t completed_candidates;
  std::uint64_t factor_certified;
  std::uint64_t oracle_tested;
  std::uint64_t oracle_primes;
  std::uint64_t oracle_composites;
  std::uint64_t range_skipped;
  std::uint64_t routed_to_exhaustive;
  std::uint64_t certified_brackets;
  std::uint64_t emitted_brackets;
  std::uint64_t fallback_ranges;
  std::uint64_t batch_launches;
  std::uint64_t maximum_batch;
};

__device__ inline std::uint32_t center_out_index(
    std::uint32_t begin,
    std::uint32_t end,
    std::uint32_t cursor) {
  const std::uint32_t length = end - begin;
  const std::uint32_t middle = begin + length / 2u;
  if (cursor == 0u) return middle;

  const std::uint32_t left_count = middle - begin;
  const std::uint32_t right_count = end - middle - 1u;
  const std::uint32_t paired =
      2u * (left_count < right_count ? left_count : right_count);
  const std::uint32_t tail = cursor - 1u;
  if (tail < paired) {
    const std::uint32_t distance = tail / 2u + 1u;
    return (tail & 1u) == 0u ? middle - distance : middle + distance;
  }

  const std::uint32_t remainder = tail - paired;
  const std::uint32_t common = paired / 2u;
  return left_count > right_count ? middle - (common + remainder + 1u)
                                  : middle + (common + remainder + 1u);
}

__device__ inline void reset_search(DeviceRangeState* state) {
  state->search_active = 0u;
  state->search_cursor = 0u;
}

__device__ inline bool push_task(
    const DeviceRange& range,
    DeviceRangeState* state,
    DeviceTask* storage,
    const DeviceTask& task,
    std::uint32_t* error) {
  if (state->task_size >= range.task_capacity) {
    *error = task_capacity_exhausted;
    return false;
  }
  storage[range.task_begin + state->task_size++] = task;
  return true;
}

__device__ inline bool settle_range(
    const DeviceRange& range,
    const std::uint64_t* candidate_positions,
    const std::uint64_t* safe_spans,
    std::uint8_t* states,
    DeviceTask* tasks,
    DeviceRangeState* live,
    std::uint64_t* gap_left,
    std::uint64_t* gap_right,
    std::uint32_t* gap_counts,
    DeviceStats* stats,
    std::uint32_t* error) {
  while (live->task_size != 0u) {
    const std::uint32_t slot = range.task_begin + live->task_size - 1u;
    const DeviceTask task = tasks[slot];
    if (task.right <= task.left || task.end < task.begin ||
        task.end > range.candidate_count) {
      *error = invalid_range_geometry;
      return false;
    }

    if (live->search_active == 0u) {
      const std::uint32_t span_index =
          range.safe_span_begin +
          static_cast<std::uint32_t>(task.left_candidate + 1);
      const std::uint64_t safe_span = safe_spans[span_index];
      const std::uint64_t width = task.right - task.left;
      if (safe_span >= 2u && width <= safe_span) {
        for (std::uint32_t i = task.begin; i < task.end; ++i) {
          std::uint8_t& state = states[range.candidate_begin + i];
          if (state == unresolved) {
            state = certified_below_target;
            ++stats->range_skipped;
          } else if (state == oracle_pending) {
            *error = terminal_conservation_mismatch;
            return false;
          }
        }
        ++stats->certified_brackets;
        --live->task_size;
        reset_search(live);
        continue;
      }
      live->search_active = 1u;
      live->search_cursor = 0u;
    }

    bool split = false;
    const std::uint32_t length = task.end - task.begin;
    while (live->search_cursor < length) {
      const std::uint32_t local = center_out_index(
          task.begin, task.end, live->search_cursor);
      const std::uint8_t state = states[range.candidate_begin + local];
      if (state == oracle_prime) {
        const std::uint64_t position =
            candidate_positions[range.candidate_begin + local];
        --live->task_size;
        const DeviceTask right = {
            position, task.right, static_cast<std::int32_t>(local),
            local + 1u, task.end};
        const DeviceTask left = {
            task.left, position, task.left_candidate, task.begin, local};
        if (!push_task(range, live, tasks, right, error) ||
            !push_task(range, live, tasks, left, error)) {
          return false;
        }
        reset_search(live);
        split = true;
        break;
      }
      if (state == unresolved || state == oracle_pending) return true;
      ++live->search_cursor;
    }
    if (split) continue;

    if (live->search_cursor == length) {
      const std::uint32_t count = gap_counts[0];
      if (count >= range.gap_capacity) {
        *error = gap_capacity_exhausted;
        return false;
      }
      gap_left[range.gap_begin + count] = task.left;
      gap_right[range.gap_begin + count] = task.right;
      gap_counts[0] = count + 1u;
      ++stats->emitted_brackets;
      --live->task_size;
      reset_search(live);
      continue;
    }
    return true;
  }
  return true;
}

// Single persistent control lane is deliberate for the closed contract: the
// state, scheduling, task stack, query ledger and terminal publication all
// reside on the device, while avoiding a premature claim about the production
// parallel mapping. E03c3 may replace this physical mapping without changing
// the verified arrays or terminal semantics.
__global__ void run_device_frontier(
    const DeviceRange* ranges,
    std::uint32_t range_count,
    std::uint64_t expected_generation,
    const std::uint64_t* candidate_positions,
    const std::uint8_t* factor_certificates,
    const std::uint8_t* oracle_truth,
    const std::uint64_t* safe_spans,
    std::uint8_t* states,
    DeviceTask* tasks,
    DeviceRangeState* range_states,
    std::uint32_t* query_indices,
    std::uint32_t query_capacity,
    std::uint64_t* gap_left,
    std::uint64_t* gap_right,
    std::uint32_t* gap_counts,
    DeviceStats* stats,
    std::uint32_t* error) {
  if (blockIdx.x != 0u || threadIdx.x != 0u) return;

  *error = success;
  if (range_count == 0u || query_capacity == 0u) {
    *error = invalid_launch_contract;
    return;
  }

  // Validate every ownership epoch before writing any terminal or gap output.
  // A stale batch therefore cannot partially publish a newer generation.
  for (std::uint32_t r = 0u; r < range_count; ++r) {
    if (ranges[r].generation != expected_generation) {
      *error = stale_generation;
      return;
    }
  }
  *stats = DeviceStats{};

  for (std::uint32_t r = 0u; r < range_count; ++r) {
    const DeviceRange& range = ranges[r];
    DeviceRangeState& live = range_states[r];
    live = DeviceRangeState{};
    gap_counts[r] = 0u;
    stats->generated_candidates += range.candidate_count;

    if (r != 0u && range.identity <= ranges[r - 1u].identity) {
      *error = invalid_range_identity;
      return;
    }
    if (range.right_anchor <= range.left_anchor ||
        range.task_capacity < range.candidate_count + 1u) {
      *error = invalid_range_geometry;
      return;
    }

    bool incomplete_evidence = false;
    for (std::uint32_t i = 0u; i <= range.candidate_count; ++i) {
      incomplete_evidence =
          incomplete_evidence ||
          safe_spans[range.safe_span_begin + i] == unavailable_safe_span;
    }
    std::uint64_t previous = range.left_anchor;
    for (std::uint32_t i = 0u; i < range.candidate_count; ++i) {
      const std::uint32_t global = range.candidate_begin + i;
      const std::uint64_t position = candidate_positions[global];
      if (position <= previous || position >= range.right_anchor) {
        *error = invalid_candidate_geometry;
        return;
      }
      previous = position;
      incomplete_evidence = incomplete_evidence ||
                            factor_certificates[global] > 1u ||
                            oracle_truth[global] > 1u;
      states[global] = factor_certificates[global] != 0u
                           ? factor_composite
                           : unresolved;
    }

    if (range.exact_endpoints == 0u || incomplete_evidence) {
      ++stats->fallback_ranges;
      for (std::uint32_t i = 0u; i < range.candidate_count; ++i) {
        states[range.candidate_begin + i] = routed_to_exhaustive;
      }
      continue;
    }

    const DeviceTask root = {range.left_anchor, range.right_anchor, -1,
                             0u, range.candidate_count};
    if (!push_task(range, &live, tasks, root, error)) return;
  }

  std::uint32_t round_robin_start = 0u;
  std::uint64_t guard = 0u;
  while (true) {
    bool any_tasks = false;
    for (std::uint32_t r = 0u; r < range_count; ++r) {
      if (!settle_range(
              ranges[r], candidate_positions, safe_spans, states, tasks,
              &range_states[r], gap_left, gap_right, &gap_counts[r], stats,
              error)) {
        return;
      }
      any_tasks = any_tasks || range_states[r].task_size != 0u;
    }
    if (!any_tasks) break;

    std::uint32_t query_count = 0u;
    std::uint32_t last_visited = round_robin_start;
    for (std::uint32_t offset = 0u;
         offset < range_count && query_count < query_capacity; ++offset) {
      const std::uint32_t r = (round_robin_start + offset) % range_count;
      last_visited = r;
      const DeviceRange& range = ranges[r];
      DeviceRangeState& live = range_states[r];
      if (live.task_size == 0u || live.search_active == 0u) continue;

      const DeviceTask task =
          tasks[range.task_begin + live.task_size - 1u];
      const std::uint32_t length = task.end - task.begin;
      std::uint32_t owned = 0u;
      while (live.search_cursor < length && owned < 8u &&
             query_count < query_capacity) {
        const std::uint32_t local = center_out_index(
            task.begin, task.end, live.search_cursor++);
        std::uint8_t& state = states[range.candidate_begin + local];
        if (state == oracle_prime) {
          --live.search_cursor;
          break;
        }
        if (state != unresolved) continue;
        state = oracle_pending;
        query_indices[query_count++] = range.candidate_begin + local;
        ++owned;
      }
    }
    round_robin_start = (last_visited + 1u) % range_count;
    if (query_count == 0u) {
      *error = no_finite_progress;
      return;
    }
    if (query_count > query_capacity) {
      *error = query_capacity_exhausted;
      return;
    }

    ++stats->batch_launches;
    if (stats->maximum_batch < query_count) stats->maximum_batch = query_count;
    for (std::uint32_t i = 0u; i < query_count; ++i) {
      const std::uint32_t global = query_indices[i];
      if (states[global] != oracle_pending) {
        *error = terminal_conservation_mismatch;
        return;
      }
      states[global] = oracle_truth[global] != 0u
                           ? oracle_prime
                           : oracle_composite;
      ++stats->oracle_tested;
    }
    for (std::uint32_t r = 0u; r < range_count; ++r) {
      if (range_states[r].search_active != 0u)
        range_states[r].search_cursor = 0u;
    }

    ++guard;
    if (guard > stats->generated_candidates + range_count + 1u) {
      *error = iteration_guard_exhausted;
      return;
    }
  }

  for (std::uint32_t r = 0u; r < range_count; ++r) {
    const DeviceRange& range = ranges[r];
    for (std::uint32_t i = 0u; i < range.candidate_count; ++i) {
      switch (states[range.candidate_begin + i]) {
        case factor_composite:
          ++stats->factor_certified;
          break;
        case oracle_composite:
          ++stats->oracle_composites;
          break;
        case oracle_prime:
          ++stats->oracle_primes;
          break;
        case certified_below_target:
          break;
        case routed_to_exhaustive:
          ++stats->routed_to_exhaustive;
          break;
        default:
          *error = terminal_conservation_mismatch;
          return;
      }
    }
  }
  stats->completed_candidates =
      stats->factor_certified + stats->oracle_composites +
      stats->oracle_primes + stats->range_skipped +
      stats->routed_to_exhaustive;
  if (stats->completed_candidates != stats->generated_candidates ||
      stats->oracle_tested !=
          stats->oracle_composites + stats->oracle_primes) {
    *error = terminal_conservation_mismatch;
  }
}

}  // namespace device_frontier
}  // namespace minimum_merit
}  // namespace gapminer

#pragma once

#include "MinimumMeritFilter.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

namespace gapminer {
namespace minimum_merit {

// All coordinates are even integer offsets from an authenticated odd prime.
// The finite domain is [left_anchor, domain_end_exclusive).  Only the initial
// left anchor is supplied; every later anchor is discovered and charged to
// the candidate.  A domain boundary is never treated as a prime.
struct LazyAnchorRange {
  std::uint64_t identity = 0u;
  std::uint64_t left_anchor = 0u;
  std::uint64_t domain_end_exclusive = 0u;
  EndpointProof left_proof = EndpointProof::unknown_or_probable;
};

struct LazyAnchorCertifiedSpan {
  std::uint64_t begin = 0u;
  std::uint64_t end_exclusive = 0u;
};

enum class LazyAnchorProbeKind : std::uint8_t {
  factor_composite,
  oracle_composite,
  oracle_prime,
};

struct LazyAnchorProbeQuery {
  std::size_t range_index = 0u;
  std::uint64_t range_identity = 0u;
  std::uint64_t offset = 0u;
};

struct LazyAnchorProbeAnswer {
  LazyAnchorProbeKind kind = LazyAnchorProbeKind::oracle_composite;
  std::uint64_t factor = 0u;
  std::uint64_t factor_checks = 0u;
};

struct LazyAnchorProbeTerminal {
  std::uint64_t offset = 0u;
  LazyAnchorProbeKind kind = LazyAnchorProbeKind::oracle_composite;
  std::uint64_t factor = 0u;
};

struct LazyAnchorGap {
  std::uint64_t left = 0u;
  std::uint64_t right = 0u;
};

struct LazyAnchorRangeResult {
  std::uint64_t identity = 0u;
  bool fallback_exhaustive = false;
  std::vector<std::uint64_t> exact_anchors;
  std::vector<LazyAnchorGap> gaps_to_examine;
  std::vector<LazyAnchorProbeTerminal> probe_terminals;
  std::vector<LazyAnchorCertifiedSpan> certified_unprobed;
  std::vector<LazyAnchorCertifiedSpan> routed_unprobed;
};

struct LazyAnchorMeshStats {
  std::uint64_t generated_coordinates = 0u;
  std::uint64_t completed_coordinates = 0u;
  std::uint64_t coordinate_probes = 0u;
  std::uint64_t factor_checks = 0u;
  std::uint64_t factor_certified = 0u;
  std::uint64_t oracle_tested = 0u;
  std::uint64_t oracle_primes = 0u;
  std::uint64_t oracle_composites = 0u;
  std::uint64_t certified_unprobed = 0u;
  std::uint64_t routed_to_exhaustive = 0u;
  std::uint64_t anchors_discovered = 0u;
  std::uint64_t gaps_emitted = 0u;
  std::uint64_t batch_launches = 0u;
  std::uint64_t maximum_batch = 0u;
  std::uint64_t expansion_levels_visited = 0u;
  std::uint64_t maximum_expansion_level = 0u;
};

struct LazyAnchorMeshResult {
  std::vector<LazyAnchorRangeResult> ranges;
  LazyAnchorMeshStats stats;
};

struct LazyAnchorSafeSpan {
  bool available = false;
  std::uint64_t greatest_rejectable_span = 0u;
};

// Exact lazy anchor walk.  It first probes a small tile at the far edge of
// the sound span, then expands geometrically toward the current anchor.  Any
// exact prime found inside the span certifies the whole prefix.  If the span
// contains no prime, the walk becomes sequential until the first exact prime;
// only that path emits a candidate gap.  Unknown proof, invalid span or
// overflow routes every still-unprobed coordinate to exhaustive processing.
// No score, rank, eviction or probabilistic negative decision exists here.
template <class SafeSpanProvider,
          class FactorValidator,
          class BatchProbe>
LazyAnchorMeshResult lazy_exact_anchor_mesh(
    const std::vector<LazyAnchorRange>& ranges,
    std::size_t initial_tile,
    std::size_t maximum_queries_per_launch,
    SafeSpanProvider safe_span,
    FactorValidator factor_validator,
    BatchProbe batch_probe) {
  if (initial_tile == 0u || maximum_queries_per_launch == 0u ||
      initial_tile > maximum_queries_per_launch) {
    throw std::invalid_argument("lazy anchor launch bounds are invalid");
  }

  const auto checked_add = [](std::uint64_t* value,
                              std::uint64_t delta,
                              const char* message) {
    if (delta > (std::numeric_limits<std::uint64_t>::max)() - *value)
      throw std::overflow_error(message);
    *value += delta;
  };

  LazyAnchorMeshResult result;
  result.ranges.resize(ranges.size());

  for (std::size_t r = 0u; r < ranges.size(); ++r) {
    const LazyAnchorRange& input = ranges[r];
    LazyAnchorRangeResult& output = result.ranges[r];
    output.identity = input.identity;
    if (r != 0u && input.identity <= ranges[r - 1u].identity)
      throw std::invalid_argument("lazy anchor identities are not ordered");
    if ((input.left_anchor & 1u) != 0u ||
        (input.domain_end_exclusive & 1u) != 0u ||
        input.domain_end_exclusive <= input.left_anchor + 2u) {
      throw std::invalid_argument("lazy anchor domain is invalid");
    }

    const std::uint64_t coordinate_count =
        (input.domain_end_exclusive - input.left_anchor) / 2u - 1u;
    checked_add(&result.stats.generated_coordinates, coordinate_count,
                "lazy anchor generated counter overflow");
    output.exact_anchors.push_back(input.left_anchor);

    std::map<std::uint64_t, LazyAnchorProbeAnswer> cache;

    const auto append_unprobed_runs = [&](std::uint64_t begin,
                                          std::uint64_t end,
                                          bool certified) {
      if (begin >= end) return;
      if ((begin & 1u) != 0u || (end & 1u) != 0u)
        throw std::logic_error("lazy anchor terminal run is misaligned");
      std::uint64_t cursor = begin;
      auto it = cache.lower_bound(begin);
      while (it != cache.end() && it->first < end) {
        if (cursor < it->first) {
          const LazyAnchorCertifiedSpan run{cursor, it->first};
          const std::uint64_t count = (it->first - cursor) / 2u;
          if (certified) {
            output.certified_unprobed.push_back(run);
            checked_add(&result.stats.certified_unprobed, count,
                        "lazy anchor certified counter overflow");
          } else {
            output.routed_unprobed.push_back(run);
            checked_add(&result.stats.routed_to_exhaustive, count,
                        "lazy anchor routed counter overflow");
          }
        }
        if (it->first > (std::numeric_limits<std::uint64_t>::max)() - 2u)
          throw std::overflow_error("lazy anchor terminal cursor overflow");
        cursor = it->first + 2u;
        ++it;
      }
      if (cursor < end) {
        const LazyAnchorCertifiedSpan run{cursor, end};
        const std::uint64_t count = (end - cursor) / 2u;
        if (certified) {
          output.certified_unprobed.push_back(run);
          checked_add(&result.stats.certified_unprobed, count,
                      "lazy anchor certified counter overflow");
        } else {
          output.routed_unprobed.push_back(run);
          checked_add(&result.stats.routed_to_exhaustive, count,
                      "lazy anchor routed counter overflow");
        }
      }
    };

    const auto probe_offsets = [&](const std::vector<std::uint64_t>& offsets) {
      std::vector<LazyAnchorProbeQuery> queries;
      queries.reserve(offsets.size());
      std::uint64_t previous = 0u;
      bool have_previous = false;
      for (const std::uint64_t offset : offsets) {
        if ((offset & 1u) != 0u || offset <= input.left_anchor ||
            offset >= input.domain_end_exclusive ||
            (have_previous && offset <= previous)) {
          throw std::logic_error("lazy anchor query order is invalid");
        }
        previous = offset;
        have_previous = true;
        if (cache.find(offset) == cache.end())
          queries.push_back({r, input.identity, offset});
      }
      if (queries.empty()) return;
      if (queries.size() > maximum_queries_per_launch)
        throw std::logic_error("lazy anchor batch exceeds launch bound");
      const std::vector<LazyAnchorProbeAnswer> answers = batch_probe(queries);
      if (answers.size() != queries.size())
        throw std::runtime_error("lazy anchor probe answer size mismatch");
      ++result.stats.batch_launches;
      result.stats.maximum_batch = (std::max)(
          result.stats.maximum_batch,
          static_cast<std::uint64_t>(queries.size()));
      for (std::size_t i = 0u; i < queries.size(); ++i) {
        const LazyAnchorProbeAnswer& answer = answers[i];
        if (answer.kind == LazyAnchorProbeKind::factor_composite) {
          if (answer.factor <= 1u ||
              !factor_validator(r, queries[i].offset, answer.factor)) {
            throw std::invalid_argument(
                "lazy anchor factor certificate is invalid");
          }
          ++result.stats.factor_certified;
        } else {
          if (answer.factor != 0u)
            throw std::invalid_argument(
                "lazy anchor oracle answer carries a factor");
          ++result.stats.oracle_tested;
          if (answer.kind == LazyAnchorProbeKind::oracle_prime)
            ++result.stats.oracle_primes;
          else if (answer.kind == LazyAnchorProbeKind::oracle_composite)
            ++result.stats.oracle_composites;
          else
            throw std::invalid_argument("lazy anchor probe kind is invalid");
        }
        checked_add(&result.stats.factor_checks, answer.factor_checks,
                    "lazy anchor factor-check counter overflow");
        if (!cache.emplace(queries[i].offset, answer).second)
          throw std::logic_error("lazy anchor coordinate completed twice");
        ++result.stats.coordinate_probes;
      }
    };

    const auto prime_in = [&](std::uint64_t low,
                              std::uint64_t high,
                              bool rightmost) {
      std::uint64_t prime = 0u;
      auto it = cache.lower_bound(low);
      while (it != cache.end() && it->first <= high) {
        if (it->second.kind == LazyAnchorProbeKind::oracle_prime) {
          prime = it->first;
          if (!rightmost) break;
        }
        ++it;
      }
      return prime;
    };

    if (input.left_proof != EndpointProof::exact_prime) {
      output.fallback_exhaustive = true;
      append_unprobed_runs(input.left_anchor + 2u,
                           input.domain_end_exclusive, false);
    } else {
      std::uint64_t left = input.left_anchor;
      bool done = false;
      while (!done && left + 2u < input.domain_end_exclusive) {
        const LazyAnchorSafeSpan certified = safe_span(r, left);
        if (!certified.available ||
            certified.greatest_rejectable_span < 2u ||
            (certified.greatest_rejectable_span & 1u) != 0u) {
          output.fallback_exhaustive = true;
          append_unprobed_runs(left + 2u,
                               input.domain_end_exclusive, false);
          break;
        }
        const std::uint64_t last = input.domain_end_exclusive - 2u;
        const std::uint64_t remaining = last - left;
        const std::uint64_t safe_limit =
            certified.greatest_rejectable_span >= remaining
                ? last
                : left + certified.greatest_rejectable_span;

        std::uint64_t search_high = safe_limit;
        std::size_t wave = initial_tile;
        std::uint64_t discovered = 0u;
        std::uint64_t level = 0u;
        while (search_high > left) {
          ++level;
          ++result.stats.expansion_levels_visited;
          result.stats.maximum_expansion_level = (std::max)(
              result.stats.maximum_expansion_level, level);
          const std::uint64_t available = (search_high - left) / 2u;
          const std::uint64_t count = (std::min<std::uint64_t>)(
              available,
              (std::min<std::uint64_t>)(
                  static_cast<std::uint64_t>(wave),
                  static_cast<std::uint64_t>(maximum_queries_per_launch)));
          const std::uint64_t low = search_high - 2u * (count - 1u);
          std::vector<std::uint64_t> offsets;
          offsets.reserve(static_cast<std::size_t>(count));
          for (std::uint64_t offset = low; offset <= search_high;
               offset += 2u) {
            offsets.push_back(offset);
            if (offset == search_high) break;
          }
          probe_offsets(offsets);
          discovered = prime_in(low, search_high, true);
          if (discovered != 0u) break;
          if (low == left + 2u) {
            search_high = left;
          } else {
            search_high = low - 2u;
          }
          if (wave <= maximum_queries_per_launch / 2u)
            wave *= 2u;
          else
            wave = maximum_queries_per_launch;
        }

        if (discovered != 0u) {
          append_unprobed_runs(left + 2u, discovered, true);
          left = discovered;
          output.exact_anchors.push_back(left);
          ++result.stats.anchors_discovered;
          continue;
        }

        std::uint64_t cursor = safe_limit + 2u;
        while (cursor < input.domain_end_exclusive) {
          const std::uint64_t available =
              (input.domain_end_exclusive - cursor + 1u) / 2u;
          const std::uint64_t count = (std::min<std::uint64_t>)(
              available,
              static_cast<std::uint64_t>(maximum_queries_per_launch));
          const std::uint64_t high = cursor + 2u * (count - 1u);
          std::vector<std::uint64_t> offsets;
          offsets.reserve(static_cast<std::size_t>(count));
          for (std::uint64_t offset = cursor; offset <= high; offset += 2u) {
            offsets.push_back(offset);
            if (offset == high) break;
          }
          probe_offsets(offsets);
          discovered = prime_in(cursor, high, false);
          if (discovered != 0u) break;
          if (high > (std::numeric_limits<std::uint64_t>::max)() - 2u)
            throw std::overflow_error("lazy anchor scan cursor overflow");
          cursor = high + 2u;
        }
        if (discovered == 0u) {
          done = true;
        } else {
          output.gaps_to_examine.push_back({left, discovered});
          ++result.stats.gaps_emitted;
          left = discovered;
          output.exact_anchors.push_back(left);
          ++result.stats.anchors_discovered;
        }
      }
    }

    output.probe_terminals.reserve(cache.size());
    for (const auto& entry : cache) {
      output.probe_terminals.push_back(
          {entry.first, entry.second.kind, entry.second.factor});
    }
  }

  result.stats.completed_coordinates =
      result.stats.coordinate_probes +
      result.stats.certified_unprobed +
      result.stats.routed_to_exhaustive;
  if (result.stats.completed_coordinates !=
          result.stats.generated_coordinates ||
      result.stats.coordinate_probes !=
          result.stats.factor_certified + result.stats.oracle_tested ||
      result.stats.oracle_tested !=
          result.stats.oracle_primes + result.stats.oracle_composites) {
    throw std::logic_error("lazy anchor global conservation mismatch");
  }
  return result;
}

}  // namespace minimum_merit
}  // namespace gapminer


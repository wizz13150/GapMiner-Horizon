// SPDX-License-Identifier: GPL-3.0-or-later
#include "CrtOffsetOptimizer.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <exception>
#include <limits>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {

struct Candidate {
  std::vector<std::uint32_t> offsets;
  std::vector<std::uint16_t> coverage;
  std::uint32_t survivors;
};

struct SearchRun {
  Candidate candidate;
  std::uint64_t evaluated_residues;
  std::uint64_t accepted_moves;
};

void validate(const CrtOffsetOptimizerConfig& config) {
  if (config.primes.empty() || config.primes.front() != 2)
    throw std::runtime_error("CRT optimizer requires an initial prime 2");
  if (config.primes.size() >
      std::numeric_limits<std::uint16_t>::max())
    throw std::runtime_error("too many CRT primes for coverage counters");
  if (config.interval_size == 0)
    throw std::runtime_error("CRT optimizer interval is empty");
  if (config.restarts == 0)
    throw std::runtime_error("CRT optimizer requires at least one restart");
  if (config.threads == 0)
    throw std::runtime_error("CRT optimizer requires at least one thread");
  if (config.fixed_prefix > config.primes.size())
    throw std::runtime_error("CRT optimizer fixed prefix is out of range");
  for (std::size_t i = 0; i < config.primes.size(); ++i) {
    if (config.primes[i] < 2)
      throw std::runtime_error("CRT optimizer prime is invalid");
    if (i > 0 && config.primes[i] <= config.primes[i - 1])
      throw std::runtime_error("CRT optimizer primes are not increasing");
  }
  if (!config.initial_offsets.empty() &&
      config.initial_offsets.size() != config.primes.size())
    throw std::runtime_error("CRT optimizer initial offset count mismatch");
}

Candidate build_candidate(
    const CrtOffsetOptimizerConfig& config,
    const std::vector<std::uint32_t>& offsets) {
  Candidate candidate;
  candidate.offsets = offsets;
  candidate.coverage.assign(config.interval_size, 0);
  for (std::size_t j = 0; j < config.primes.size(); ++j) {
    const std::uint32_t p = config.primes[j];
    if (candidate.offsets[j] >= p)
      throw std::runtime_error("CRT optimizer offset is out of range");
    for (std::uint32_t x = candidate.offsets[j];
         x < config.interval_size;) {
      ++candidate.coverage[x];
      if (p > config.interval_size - x)
        break;
      x += p;
    }
  }
  candidate.survivors = static_cast<std::uint32_t>(
      std::count(candidate.coverage.begin(),
                 candidate.coverage.end(),
                 static_cast<std::uint16_t>(0)));
  return candidate;
}

template <typename Visitor>
void visit_residue_positions(std::uint32_t interval_size,
                             std::uint32_t residue,
                             std::uint32_t prime,
                             Visitor visitor) {
  // `x` advances by prime, but every individual update remains exact.  The
  // subtraction form keeps the final increment from wrapping uint32_t when
  // callers use a large interval.
  for (std::uint32_t x = residue; x < interval_size;) {
    visitor(x);
    if (prime > interval_size - x)
      break;
    x += prime;
  }
}

void add_prime(const CrtOffsetOptimizerConfig& config, std::size_t index,
               std::uint32_t offset, Candidate* candidate) {
  const std::uint32_t p = config.primes[index];
  if (offset >= p)
    throw std::runtime_error("CRT optimizer offset is out of range");
  candidate->offsets[index] = offset;
  visit_residue_positions(config.interval_size, offset, p,
                          [&](std::uint32_t x) {
    if (candidate->coverage[x] == 0)
      --candidate->survivors;
    ++candidate->coverage[x];
  });
}

void remove_prime(const CrtOffsetOptimizerConfig& config, std::size_t index,
                  Candidate* candidate) {
  const std::uint32_t p = config.primes[index];
  const std::uint32_t offset = candidate->offsets[index];
  visit_residue_positions(config.interval_size, offset, p,
                          [&](std::uint32_t x) {
    if (candidate->coverage[x] == 0)
      throw std::runtime_error("CRT optimizer coverage underflow");
    --candidate->coverage[x];
    if (candidate->coverage[x] == 0)
      ++candidate->survivors;
  });
}

void score_uncovered_residues_contiguously(
    const Candidate& candidate, std::uint32_t p,
    std::vector<std::uint32_t>* scores) {
  // Coverage is walked linearly for locality.  Keeping the residue counter
  // avoids an expensive division for every interval position.
  scores->assign(p, 0);
  std::uint32_t residue = 0;
  for (std::size_t x = 0; x < candidate.coverage.size(); ++x) {
    if (candidate.coverage[x] == 0)
      ++(*scores)[residue];
    ++residue;
    if (residue == p)
      residue = 0;
  }
}

std::uint32_t choose_best_residue(
    const std::vector<std::uint32_t>& scores, std::mt19937_64* random) {
  std::uint32_t best = 0;
  std::uint32_t best_count = 0;
  std::uint32_t ties = 0;
  for (std::size_t residue = 0; residue < scores.size(); ++residue) {
    const std::uint32_t uncovered = scores[residue];
    if (uncovered > best_count) {
      best = static_cast<std::uint32_t>(residue);
      best_count = uncovered;
      ties = 1;
    } else if (uncovered == best_count) {
      ++ties;
      if ((*random)() % ties == 0)
        best = static_cast<std::uint32_t>(residue);
    }
  }
  return best;
}

std::uint32_t best_uncovered_residue(
    const Candidate& candidate, std::uint32_t p,
    std::mt19937_64* random, std::vector<std::uint32_t>* scores) {
  score_uncovered_residues_contiguously(candidate, p, scores);
  return choose_best_residue(*scores, random);
}

Candidate greedy_candidate(const CrtOffsetOptimizerConfig& config,
                           std::mt19937_64* random,
                           bool random_start) {
  Candidate candidate;
  candidate.offsets.assign(config.primes.size(), 0);
  candidate.coverage.assign(config.interval_size, 0);
  candidate.survivors = config.interval_size;
  std::vector<std::uint32_t> scores;

  std::vector<std::size_t> order;
  order.reserve(config.primes.size());
  const std::size_t fixed =
      std::max<std::size_t>(1, config.fixed_prefix);
  for (std::size_t j = 0; j < fixed; ++j)
    order.push_back(j);
  std::vector<std::size_t> tail;
  for (std::size_t j = fixed; j < config.primes.size(); ++j)
    tail.push_back(j);
  std::shuffle(tail.begin(), tail.end(), *random);
  order.insert(order.end(), tail.begin(), tail.end());

  for (std::size_t position = 0; position < order.size(); ++position) {
    const std::size_t j = order[position];
    const std::uint32_t p = config.primes[j];
    std::uint32_t offset = 0;
    if (j < fixed && !config.initial_offsets.empty()) {
      // A supplied seed defines the values which --ctr-fixed promises to
      // keep.  All restarts must begin with the same prefix.
      offset = config.initial_offsets[j];
    } else {
      offset = random_start && j >= fixed
                   ? static_cast<std::uint32_t>((*random)() % p)
                   : best_uncovered_residue(candidate, p, random, &scores);
    }
    add_prime(config, j, offset, &candidate);
  }
  return candidate;
}

void coordinate_descent(const CrtOffsetOptimizerConfig& config,
                        Candidate* candidate,
                        std::mt19937_64* random,
                        std::uint64_t* evaluated_residues,
                        std::uint64_t* accepted_moves) {
  const std::size_t first_movable =
      std::max<std::size_t>(1, config.fixed_prefix);
  std::vector<std::size_t> order;
  for (std::size_t j = first_movable; j < config.primes.size(); ++j)
    order.push_back(j);
  std::vector<std::uint32_t> scores;

  bool improved = true;
  while (improved) {
    improved = false;
    std::shuffle(order.begin(), order.end(), *random);
    for (std::size_t oi = 0; oi < order.size(); ++oi) {
      const std::size_t j = order[oi];
      const std::uint32_t p = config.primes[j];
      const std::uint32_t old_offset = candidate->offsets[j];
      remove_prime(config, j, candidate);
      score_uncovered_residues_contiguously(*candidate, p, &scores);
      const std::uint32_t old_uncovered = scores[old_offset];
      const std::uint32_t best_offset =
          choose_best_residue(scores, random);
      *evaluated_residues += p - 1;
      if (scores[best_offset] > old_uncovered) {
        add_prime(config, j, best_offset, candidate);
        ++*accepted_moves;
        improved = true;
      } else {
        add_prime(config, j, old_offset, candidate);
      }
    }
  }
}

bool better(const Candidate& left, const Candidate& right) {
  return left.survivors < right.survivors ||
         (left.survivors == right.survivors &&
          left.offsets < right.offsets);
}

std::vector<std::size_t> choose_distinct_indices(
    std::size_t first, std::size_t end, unsigned requested,
    std::mt19937_64* random) {
  std::vector<std::size_t> indices;
  for (std::size_t j = first; j < end; ++j)
    indices.push_back(j);
  std::shuffle(indices.begin(), indices.end(), *random);
  if (indices.size() > requested)
    indices.resize(requested);
  return indices;
}

void ruin_and_recreate(
    const CrtOffsetOptimizerConfig& config,
    const std::vector<std::size_t>& selected,
    Candidate* candidate, std::mt19937_64* random) {
  for (std::size_t si = 0; si < selected.size(); ++si)
    remove_prime(config, selected[si], candidate);

  std::vector<std::size_t> order = selected;
  std::vector<std::uint32_t> scores;
  std::shuffle(order.begin(), order.end(), *random);
  for (std::size_t si = 0; si < order.size(); ++si) {
    const std::size_t j = order[si];
    const std::uint32_t p = config.primes[j];
    const std::uint32_t offset =
        best_uncovered_residue(*candidate, p, random, &scores);
    add_prime(config, j, offset, candidate);
  }
}

bool exact_two_prime_move(
    const CrtOffsetOptimizerConfig& config,
    std::size_t first_index,
    std::size_t second_index,
    Candidate* candidate,
    std::mt19937_64* random,
    std::uint64_t* evaluated_residues,
    std::uint64_t* accepted_moves) {
  if (first_index == second_index)
    return false;
  if (second_index < first_index)
    std::swap(first_index, second_index);

  const std::uint32_t first_prime =
      config.primes[first_index];
  const std::uint32_t second_prime =
      config.primes[second_index];
  const std::uint64_t pair_count =
      static_cast<std::uint64_t>(first_prime) * second_prime;

  /*
   * Automatic Gapcoin geometries are far below this guard (the 130th prime
   * is 733). It prevents a manual thousand-prime request from allocating a
   * quadratic table hundreds of megabytes large.
   */
  if (pair_count > UINT64_C(4000000))
    return false;

  const std::uint32_t old_first =
      candidate->offsets[first_index];
  const std::uint32_t old_second =
      candidate->offsets[second_index];
  remove_prime(config, first_index, candidate);
  remove_prime(config, second_index, candidate);

  std::vector<std::uint32_t> first_scores(first_prime, 0u);
  std::vector<std::uint32_t> second_scores(second_prime, 0u);
  std::vector<std::uint16_t> overlap(
      static_cast<std::size_t>(pair_count), 0u);
  std::uint32_t first_residue = 0u;
  std::uint32_t second_residue = 0u;
  for (std::size_t x = 0; x < candidate->coverage.size(); ++x) {
    if (candidate->coverage[x] == 0u) {
      ++first_scores[first_residue];
      ++second_scores[second_residue];
      std::uint16_t& joint =
          overlap[static_cast<std::size_t>(first_residue) *
                      second_prime +
                  second_residue];
      if (joint != std::numeric_limits<std::uint16_t>::max())
        ++joint;
    }
    if (++first_residue == first_prime)
      first_residue = 0u;
    if (++second_residue == second_prime)
      second_residue = 0u;
  }

  const auto covered_by_pair =
      [&](std::uint32_t a, std::uint32_t b) {
        return first_scores[a] + second_scores[b] -
               overlap[static_cast<std::size_t>(a) *
                           second_prime +
                       b];
      };
  const std::uint32_t old_covered =
      covered_by_pair(old_first, old_second);
  std::uint32_t best_covered = old_covered;
  std::uint32_t best_first = old_first;
  std::uint32_t best_second = old_second;
  std::uint64_t ties = 1u;
  for (std::uint32_t a = 0u; a < first_prime; ++a) {
    for (std::uint32_t b = 0u; b < second_prime; ++b) {
      const std::uint32_t covered = covered_by_pair(a, b);
      if (covered > best_covered) {
        best_covered = covered;
        best_first = a;
        best_second = b;
        ties = 1u;
      } else if (covered == best_covered) {
        ++ties;
        if ((*random)() % ties == 0u) {
          best_first = a;
          best_second = b;
        }
      }
    }
  }
  *evaluated_residues += pair_count;

  if (best_covered > old_covered) {
    add_prime(config, first_index, best_first, candidate);
    add_prime(config, second_index, best_second, candidate);
    ++*accepted_moves;
    return true;
  }

  add_prime(config, first_index, old_first, candidate);
  add_prime(config, second_index, old_second, candidate);
  return false;
}

std::uint64_t restart_seed(std::uint64_t seed, std::uint64_t index) {
  std::uint64_t value = seed +
      UINT64_C(0x9e3779b97f4a7c15) * (index + 1u);
  value = (value ^ (value >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
  value = (value ^ (value >> 27)) * UINT64_C(0x94d049bb133111eb);
  return value ^ (value >> 31);
}

SearchRun optimize_restart(const CrtOffsetOptimizerConfig& config,
                           unsigned restart) {
  SearchRun result;
  result.evaluated_residues = 0;
  result.accepted_moves = 0;
  std::mt19937_64 random(restart_seed(config.seed, restart));
  result.candidate = greedy_candidate(config, &random, restart % 4 == 3);
  coordinate_descent(config, &result.candidate, &random,
                     &result.evaluated_residues, &result.accepted_moves);
  return result;
}

}  // namespace

CrtOffsetOptimizerResult CrtOffsetOptimizer::optimize(
    const CrtOffsetOptimizerConfig& config) {
  validate(config);
  const auto begin = std::chrono::steady_clock::now();
  std::uint64_t evaluated_residues = 0;
  std::uint64_t accepted_moves = 0;

  Candidate best;
  bool have_best = false;
  std::uint32_t initial_survivors = 0;
  if (!config.initial_offsets.empty()) {
    Candidate initial =
        build_candidate(config, config.initial_offsets);
    initial_survivors = initial.survivors;
    std::mt19937_64 initial_random(
        restart_seed(config.seed, UINT64_C(0x494e495449414c)));
    coordinate_descent(config, &initial, &initial_random,
                       &evaluated_residues, &accepted_moves);
    best = initial;
    have_best = true;
  }

  std::vector<SearchRun> restarts(config.restarts);
  const unsigned workers = std::min<unsigned>(config.threads, config.restarts);
  if (workers == 1) {
    for (unsigned restart = 0; restart < config.restarts; ++restart)
      restarts[restart] = optimize_restart(config, restart);
  } else {
    std::vector<std::thread> threads;
    std::vector<std::exception_ptr> errors(workers);
    threads.reserve(workers);
    for (unsigned worker = 0; worker < workers; ++worker) {
      threads.push_back(std::thread([&, worker]() {
        try {
          // Static scheduling plus a restart-indexed seed makes the work
          // itself independent of the number of workers.  The reduction
          // below remains deliberately ordered by restart index.
          for (unsigned restart = worker; restart < config.restarts;
               restart += workers) {
            restarts[restart] = optimize_restart(config, restart);
          }
        } catch (...) {
          errors[worker] = std::current_exception();
        }
      }));
    }
    for (std::size_t worker = 0; worker < threads.size(); ++worker)
      threads[worker].join();
    for (std::size_t worker = 0; worker < errors.size(); ++worker)
      if (errors[worker])
        std::rethrow_exception(errors[worker]);
  }

  for (unsigned restart = 0; restart < config.restarts; ++restart) {
    evaluated_residues += restarts[restart].evaluated_residues;
    accepted_moves += restarts[restart].accepted_moves;
    if (!have_best || better(restarts[restart].candidate, best)) {
      best = restarts[restart].candidate;
      have_best = true;
    }
  }

  const std::size_t first_movable =
      std::max<std::size_t>(1, config.fixed_prefix);
  if (first_movable < config.primes.size()) {
    std::mt19937_64 random(
        restart_seed(config.seed, UINT64_C(0x4b49434b53)));
    for (unsigned kick = 0; kick < config.kicks; ++kick) {
      Candidate candidate = best;
      const unsigned available = static_cast<unsigned>(
          config.primes.size() - first_movable);
      const unsigned changed = std::min<unsigned>(
          available, 2 + static_cast<unsigned>(random() % 7));
      const std::vector<std::size_t> selected =
          choose_distinct_indices(first_movable, config.primes.size(),
                                  changed, &random);
      if ((kick & 1u) == 0) {
        ruin_and_recreate(config, selected, &candidate, &random);
      } else {
        for (std::size_t k = 0; k < selected.size(); ++k) {
          const std::size_t j = selected[k];
          candidate.offsets[j] = static_cast<std::uint32_t>(
            random() % config.primes[j]);
        }
        candidate = build_candidate(config, candidate.offsets);
      }
      coordinate_descent(config, &candidate, &random,
                         &evaluated_residues, &accepted_moves);
      if (better(candidate, best))
        best = candidate;
    }

    /*
     * A one-coordinate optimum can still contain an improving two-prime
     * exchange. Resolve a bounded deterministic sample of those exchanges
     * exactly, including overlap between both residue classes, and descend
     * again after every accepted 2-opt move.
     */
    if (config.primes.size() - first_movable >= 2u) {
      const unsigned pair_attempts =
          std::min<unsigned>(
              128u, std::max<unsigned>(8u, config.kicks / 4u));
      for (unsigned attempt = 0;
           attempt < pair_attempts; ++attempt) {
        const std::vector<std::size_t> selected =
            choose_distinct_indices(
                first_movable, config.primes.size(), 2u, &random);
        if (selected.size() != 2u)
          break;
        if (exact_two_prime_move(
                config, selected[0], selected[1], &best, &random,
                &evaluated_residues, &accepted_moves)) {
          coordinate_descent(
              config, &best, &random,
              &evaluated_residues, &accepted_moves);
        }
      }
    }
  }

  const Candidate verified = build_candidate(config, best.offsets);
  if (verified.survivors != best.survivors)
    throw std::runtime_error("CRT optimizer coverage verification failed");

  CrtOffsetOptimizerResult result;
  result.offsets = best.offsets;
  result.initial_survivors = initial_survivors;
  result.survivors = verified.survivors;
  result.evaluated_residues = evaluated_residues;
  result.accepted_moves = accepted_moves;
  result.elapsed_seconds =
      std::chrono::duration<double>(
          std::chrono::steady_clock::now() - begin).count();
  return result;
}

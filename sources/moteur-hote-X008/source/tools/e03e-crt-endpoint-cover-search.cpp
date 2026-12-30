// SPDX-License-Identifier: GPL-3.0-or-later
//
// Exact structural screen for the two-PRP CRT lane.  Unlike the historical
// CRT optimizer, this does not minimize the number of survivors in a whole
// file.  It fixes two admissible endpoints at distance `gap` and minimizes the
// number of factor-uncovered integers strictly between them.  Zero interior
// survivors is precisely the static certificate required by the endpoint-pair
// engine; every non-zero result is only an upper bound, never an impossibility
// proof.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <gmpxx.h>

namespace {

struct State {
  std::vector<std::uint32_t> residues;
  std::vector<std::uint16_t> coverage;
  std::uint32_t survivors = 0;
};

std::uint64_t parse_u64(int argc, char** argv, const char* name,
                        std::uint64_t fallback) {
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::string(argv[i]) != name) continue;
    char* end = nullptr;
    const unsigned long long value = std::strtoull(argv[i + 1], &end, 10);
    if (end == argv[i + 1] || *end != '\0')
      throw std::runtime_error(std::string("invalid ") + name);
    return value;
  }
  return fallback;
}

std::vector<std::uint32_t> first_primes(std::uint32_t count) {
  std::vector<std::uint32_t> primes;
  for (std::uint32_t candidate = 2; primes.size() < count; ++candidate) {
    bool prime = true;
    for (std::uint32_t p : primes) {
      if (static_cast<std::uint64_t>(p) * p > candidate) break;
      if (candidate % p == 0) {
        prime = false;
        break;
      }
    }
    if (prime) primes.push_back(candidate);
  }
  return primes;
}

bool endpoint_residue(std::uint32_t residue, std::uint32_t prime,
                      std::uint32_t gap) {
  return residue == 0u || residue == gap % prime;
}

template <class Visitor>
void visit_positions(std::uint32_t gap, std::uint32_t prime,
                     std::uint32_t residue, Visitor visitor) {
  std::uint32_t x = residue == 0u ? prime : residue;
  for (; x < gap;) {
    visitor(x);
    if (prime >= gap - x) break;
    x += prime;
  }
}

void add(std::uint32_t gap, const std::vector<std::uint32_t>& primes,
         std::size_t index, std::uint32_t residue, State* state) {
  state->residues[index] = residue;
  visit_positions(gap, primes[index], residue, [&](std::uint32_t x) {
    if (state->coverage[x] == 0u) --state->survivors;
    ++state->coverage[x];
  });
}

void remove(std::uint32_t gap, const std::vector<std::uint32_t>& primes,
            std::size_t index, State* state) {
  const std::uint32_t residue = state->residues[index];
  visit_positions(gap, primes[index], residue, [&](std::uint32_t x) {
    if (state->coverage[x] == 0u)
      throw std::runtime_error("coverage underflow");
    --state->coverage[x];
    if (state->coverage[x] == 0u) ++state->survivors;
  });
}

std::uint32_t best_residue(std::uint32_t gap, std::uint32_t prime,
                           const State& state, std::mt19937_64* random) {
  std::vector<std::uint32_t> scores(prime, 0u);
  for (std::uint32_t x = 1; x < gap; ++x)
    if (state.coverage[x] == 0u) ++scores[x % prime];
  std::uint32_t best = 0u;
  std::uint32_t best_score = 0u;
  std::uint64_t ties = 0u;
  for (std::uint32_t residue = 0; residue < prime; ++residue) {
    if (endpoint_residue(residue, prime, gap)) continue;
    if (scores[residue] > best_score) {
      best = residue;
      best_score = scores[residue];
      ties = 1u;
    } else if (scores[residue] == best_score && ++ties != 0u &&
               (*random)() % ties == 0u) {
      best = residue;
    }
  }
  if (ties == 0u)
    throw std::runtime_error("prime has no endpoint-safe residue");
  return best;
}

State greedy(std::uint32_t gap, const std::vector<std::uint32_t>& primes,
             std::mt19937_64* random) {
  State state;
  state.residues.resize(primes.size(), 0u);
  state.coverage.assign(static_cast<std::size_t>(gap) + 1u, 0u);
  state.survivors = gap - 1u;

  std::vector<std::size_t> order(primes.size() - 1u);
  std::iota(order.begin(), order.end(), 1u);
  std::shuffle(order.begin(), order.end(), *random);

  // The canonical CRT base is even.  Relative to an odd left endpoint,
  // prime two therefore covers exactly the odd interior coordinates.
  add(gap, primes, 0u, 1u, &state);
  for (std::size_t index : order)
    add(gap, primes, index,
        best_residue(gap, primes[index], state, random), &state);
  return state;
}

bool coordinate_pass(std::uint32_t gap,
                     const std::vector<std::uint32_t>& primes,
                     State* state, std::mt19937_64* random) {
  bool improved = false;
  std::vector<std::size_t> order(primes.size() - 1u);
  std::iota(order.begin(), order.end(), 1u);
  std::shuffle(order.begin(), order.end(), *random);
  for (std::size_t index : order) {
    const std::uint32_t old_residue = state->residues[index];
    const std::uint32_t old_survivors = state->survivors;
    remove(gap, primes, index, state);
    const std::uint32_t candidate =
        best_residue(gap, primes[index], *state, random);
    add(gap, primes, index, candidate, state);
    if (state->survivors < old_survivors) {
      improved = true;
    } else if (state->survivors > old_survivors) {
      remove(gap, primes, index, state);
      add(gap, primes, index, old_residue, state);
    }
  }
  return improved;
}

void ruin_recreate(std::uint32_t gap,
                   const std::vector<std::uint32_t>& primes,
                   State* state, std::mt19937_64* random,
                   std::uint32_t width) {
  State original = *state;
  std::vector<std::size_t> indices(primes.size() - 1u);
  std::iota(indices.begin(), indices.end(), 1u);
  std::shuffle(indices.begin(), indices.end(), *random);
  if (indices.size() > width) indices.resize(width);
  for (std::size_t index : indices) remove(gap, primes, index, state);
  std::shuffle(indices.begin(), indices.end(), *random);
  for (std::size_t index : indices)
    add(gap, primes, index,
        best_residue(gap, primes[index], *state, random), state);
  while (coordinate_pass(gap, primes, state, random)) {}
  if (state->survivors > original.survivors) *state = std::move(original);
}

std::uint64_t digest(const State& state) {
  std::uint64_t hash = UINT64_C(1469598103934665603);
  for (std::uint32_t value : state.residues) {
    for (unsigned byte = 0; byte < 4u; ++byte) {
      hash ^= static_cast<unsigned char>(value >> (byte * 8u));
      hash *= UINT64_C(1099511628211);
    }
  }
  return hash;
}

std::uint32_t inverse_mod(std::uint32_t value, std::uint32_t modulus) {
  std::int64_t old_r = value;
  std::int64_t r = modulus;
  std::int64_t old_s = 1;
  std::int64_t s = 0;
  while (r != 0) {
    const std::int64_t quotient = old_r / r;
    const std::int64_t next_r = old_r - quotient * r;
    old_r = r;
    r = next_r;
    const std::int64_t next_s = old_s - quotient * s;
    old_s = s;
    s = next_s;
  }
  if (old_r != 1) throw std::runtime_error("CRT inverse does not exist");
  old_s %= static_cast<std::int64_t>(modulus);
  if (old_s < 0) old_s += modulus;
  return static_cast<std::uint32_t>(old_s);
}

/*
 * Convert the endpoint-relative construction into the historical ChineseSet
 * coordinate system.  The production file requires an even origin, so the
 * odd endpoints live at offsets 1 and gap+1.  A relative composite class r
 * therefore becomes r+1 in the file, while the stored CRT origin is -class.
 */
mpz_class production_crt_offset(
    const std::vector<std::uint32_t>& primes,
    const State& state) {
  mpz_class offset = 0;
  mpz_class modulus = 1;
  for (std::size_t index = 0; index < primes.size(); ++index) {
    const std::uint32_t prime = primes[index];
    const std::uint32_t file_class =
        (state.residues[index] + 1u) % prime;
    const std::uint32_t target =
        (prime - file_class) % prime;
    const std::uint32_t current =
        static_cast<std::uint32_t>(mpz_fdiv_ui(offset.get_mpz_t(), prime));
    const std::uint32_t modulus_residue =
        static_cast<std::uint32_t>(mpz_fdiv_ui(modulus.get_mpz_t(), prime));
    const std::uint32_t delta =
        (target + prime - current) % prime;
    const std::uint32_t multiplier = static_cast<std::uint32_t>(
        static_cast<std::uint64_t>(delta) *
        inverse_mod(modulus_residue, prime) % prime);
    offset += modulus * multiplier;
    modulus *= prime;
  }
  if (mpz_odd_p(offset.get_mpz_t()) != 0)
    throw std::runtime_error("production CRT origin is not even");
  return offset;
}

void validate(std::uint32_t gap, const std::vector<std::uint32_t>& primes,
              const State& state) {
  if (state.coverage.front() != 0u || state.coverage.back() != 0u)
    throw std::runtime_error("endpoint was covered");
  std::uint32_t survivors = 0u;
  for (std::uint32_t x = 1; x < gap; ++x)
    survivors += state.coverage[x] == 0u;
  if (survivors != state.survivors)
    throw std::runtime_error("survivor recount mismatch");
  for (std::size_t i = 0; i < primes.size(); ++i)
    if (endpoint_residue(state.residues[i], primes[i], gap))
      throw std::runtime_error("endpoint residue invariant failed");
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const std::uint32_t gap = static_cast<std::uint32_t>(
        parse_u64(argc, argv, "--gap", 11696u));
    const std::uint32_t prime_count = static_cast<std::uint32_t>(
        parse_u64(argc, argv, "--primes", 74u));
    const std::uint32_t threads = static_cast<std::uint32_t>(
        parse_u64(argc, argv, "--threads",
                  std::max(1u, std::thread::hardware_concurrency())));
    const std::uint32_t seconds = static_cast<std::uint32_t>(
        parse_u64(argc, argv, "--seconds", 20u));
    const std::uint64_t seed =
        parse_u64(argc, argv, "--seed", UINT64_C(0x4530334543525432));
    if (gap < 4u || (gap & 1u) != 0u || prime_count < 2u ||
        prime_count > 1000u || threads == 0u || threads > 128u ||
        seconds == 0u || seconds > 3600u)
      throw std::runtime_error("arguments out of range");

    const std::vector<std::uint32_t> primes = first_primes(prime_count);
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::seconds(seconds);
    std::atomic<bool> solved(false);
    std::atomic<std::uint64_t> restarts(0u);
    std::atomic<std::uint64_t> kicks(0u);
    std::mutex best_mutex;
    State best;
    best.survivors = std::numeric_limits<std::uint32_t>::max();

    std::vector<std::thread> workers;
    workers.reserve(threads);
    for (std::uint32_t worker = 0; worker < threads; ++worker) {
      workers.emplace_back([&, worker] {
        std::mt19937_64 random(seed ^
            (UINT64_C(0x9e3779b97f4a7c15) * (worker + 1u)));
        while (!solved.load(std::memory_order_relaxed) &&
               std::chrono::steady_clock::now() < deadline) {
          State state = greedy(gap, primes, &random);
          while (coordinate_pass(gap, primes, &state, &random)) {}
          ++restarts;
          for (unsigned kick = 0u; kick < 64u && state.survivors != 0u &&
                                      std::chrono::steady_clock::now() < deadline;
               ++kick) {
            const std::uint32_t width = 2u +
                static_cast<std::uint32_t>(random() %
                    std::min<std::size_t>(24u, primes.size() - 1u));
            ruin_recreate(gap, primes, &state, &random, width);
            ++kicks;
          }
          {
            std::lock_guard<std::mutex> lock(best_mutex);
            if (state.survivors < best.survivors ||
                (state.survivors == best.survivors &&
                 state.residues < best.residues))
              best = state;
          }
          if (state.survivors == 0u)
            solved.store(true, std::memory_order_relaxed);
        }
      });
    }
    for (std::thread& worker : workers) worker.join();
    validate(gap, primes, best);

    long double primorial_bits = 0.0L;
    for (std::uint32_t prime : primes)
      primorial_bits += std::log2(static_cast<long double>(prime));
    const mpz_class crt_offset =
        production_crt_offset(primes, best);
    std::cout << "E03E_CRT_ENDPOINT_COVER status="
              << (best.survivors == 0u ? "EXACT_TWO_PRP" : "BEST_FOUND")
              << " gap=" << gap
              << " primes=" << prime_count
              << " primorial_bits=" << std::fixed << std::setprecision(3)
              << static_cast<double>(primorial_bits)
              << " interior_survivors=" << best.survivors
              << " physical_prp=" << best.survivors + 2u
              << " covered_interior=" << gap - 1u - best.survivors
              << " coverage_fraction=" << std::setprecision(12)
              << (1.0 - static_cast<double>(best.survivors) /
                            static_cast<double>(gap - 1u))
              << " restarts=" << restarts.load()
              << " kicks=" << kicks.load()
              << " seconds=" << seconds
              << " seed=" << seed
              << " residue_fnv64=" << digest(best)
              << " chinese_size=" << gap + 2u
              << " chinese_candidates=" << best.survivors + 2u
              << " left_offset=1 right_offset=" << gap + 1u
              << " crt_offset=" << crt_offset
              << " endpoints_uncovered=1 exact_recount=1 e2e_claim=0\n";
    return best.survivors == 0u ? 0 : 3;
  } catch (const std::exception& error) {
    std::cerr << "E03E_CRT_ENDPOINT_COVER FAIL " << error.what() << '\n';
    return 1;
  }
}

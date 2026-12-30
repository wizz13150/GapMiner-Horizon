// SPDX-License-Identifier: GPL-3.0-or-later
//
// Exact host falsifier for a prime-major, multi-pattern, multi-scale CRT
// program.  Independent CRT lanes traditionally reduce the same 256-bit work
// hash modulo every sieve prime once per lane.  The scale lattice reduces the
// hash once per prime, derives every shifted hash residue by multiplication by
// a precomputed power of two, then adds a precomputed pattern residue.
//
// This is a component/representation experiment, never an E2E mining claim.

#include <gmp.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

struct Pattern {
  std::string path;
  std::uint32_t n_primes = 0;
  std::uint32_t span = 0;
  std::uint32_t declared_candidates = 0;
  mpz_t offset;

  Pattern() { mpz_init(offset); }
  ~Pattern() { mpz_clear(offset); }
  Pattern(const Pattern&) = delete;
  Pattern& operator=(const Pattern&) = delete;
  Pattern(Pattern&& other) noexcept
      : path(std::move(other.path)),
        n_primes(other.n_primes),
        span(other.span),
        declared_candidates(other.declared_candidates) {
    mpz_init(offset);
    mpz_swap(offset, other.offset);
  }
  Pattern& operator=(Pattern&& other) noexcept {
    if (this != &other) {
      path = std::move(other.path);
      n_primes = other.n_primes;
      span = other.span;
      declared_candidates = other.declared_candidates;
      mpz_swap(offset, other.offset);
    }
    return *this;
  }
};

struct Lane {
  std::size_t pattern = 0;
  std::uint32_t shift = 0;
};

struct TrialResult {
  double seconds = 0.0;
  std::vector<std::uint64_t> digests;
};

void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

std::string trim(std::string value) {
  const auto first = value.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) return {};
  const auto last = value.find_last_not_of(" \t\r\n");
  return value.substr(first, last - first + 1u);
}

Pattern read_pattern(const std::string& path) {
  std::ifstream stream(path);
  require(stream.good(), "cannot open CRT pattern: " + path);
  Pattern pattern;
  pattern.path = path;
  std::string line;
  bool have_primes = false;
  bool have_span = false;
  bool have_candidates = false;
  bool have_offset = false;
  while (std::getline(stream, line)) {
    const auto separator = line.find(':');
    if (separator == std::string::npos) continue;
    const std::string key = trim(line.substr(0u, separator));
    const std::string value = trim(line.substr(separator + 1u));
    if (key == "n_primes") {
      pattern.n_primes = static_cast<std::uint32_t>(std::stoul(value));
      have_primes = true;
    } else if (key == "size") {
      pattern.span = static_cast<std::uint32_t>(std::stoul(value));
      have_span = true;
    } else if (key == "n_candidates") {
      pattern.declared_candidates =
          static_cast<std::uint32_t>(std::stoul(value));
      have_candidates = true;
    } else if (key == "offset") {
      require(mpz_set_str(pattern.offset, value.c_str(), 10) == 0,
              "invalid CRT offset: " + path);
      have_offset = true;
    }
  }
  require(have_primes && have_span && have_candidates && have_offset,
          "incomplete CRT pattern: " + path);
  require(pattern.n_primes >= 2u && pattern.span >= 2u &&
              mpz_sgn(pattern.offset) >= 0,
          "invalid CRT pattern geometry: " + path);
  return pattern;
}

std::vector<std::uint32_t> first_primes(std::uint32_t count) {
  if (count == 0u) return {};
  // p_n < n(log n + log log n) for n >= 6; leave generous headroom.
  std::uint64_t bound = 16u;
  if (count >= 6u) {
    const double n = static_cast<double>(count);
    bound = static_cast<std::uint64_t>(
        n * (std::log(n) + std::log(std::log(n))) + 64.0);
  }
  for (;;) {
    std::vector<bool> composite(static_cast<std::size_t>(bound + 1u), false);
    for (std::uint64_t p = 2u; p * p <= bound; ++p) {
      if (composite[p]) continue;
      for (std::uint64_t multiple = p * p; multiple <= bound;
           multiple += p) {
        composite[multiple] = true;
      }
    }
    std::vector<std::uint32_t> primes;
    primes.reserve(count);
    for (std::uint64_t value = 2u; value <= bound && primes.size() < count;
         ++value) {
      if (!composite[value])
        primes.push_back(static_cast<std::uint32_t>(value));
    }
    if (primes.size() == count) return primes;
    bound *= 2u;
  }
}

std::uint32_t pow_mod(std::uint32_t base,
                      std::uint32_t exponent,
                      std::uint32_t modulus) {
  std::uint64_t result = 1u;
  std::uint64_t factor = base % modulus;
  while (exponent != 0u) {
    if ((exponent & 1u) != 0u) result = (result * factor) % modulus;
    factor = (factor * factor) % modulus;
    exponent >>= 1u;
  }
  return static_cast<std::uint32_t>(result);
}

std::uint64_t mix(std::uint64_t digest,
                  std::uint32_t prime_index,
                  std::uint32_t residue) {
  digest ^= static_cast<std::uint64_t>(prime_index) << 32u | residue;
  digest *= UINT64_C(1099511628211);
  return digest;
}

void make_work_hash(mpz_t output, std::uint32_t work_index) {
  // Four SplitMix64 words give a deterministic full 256-bit work identity.
  std::array<std::uint64_t, 4> words{};
  std::uint64_t state = UINT64_C(0x6a09e667f3bcc909) + work_index;
  for (std::uint64_t& word : words) {
    state += UINT64_C(0x9e3779b97f4a7c15);
    std::uint64_t z = state;
    z = (z ^ (z >> 30u)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27u)) * UINT64_C(0x94d049bb133111eb);
    word = z ^ (z >> 31u);
  }
  // Force the authenticated-domain shape used by Gapcoin work hashes.
  words.back() |= UINT64_C(1) << 63u;
  mpz_import(output, words.size(), -1, sizeof(words[0]), 0, 0, words.data());
  require(mpz_sizeinbase(output, 2u) == 256u,
          "deterministic work hash is not 256-bit");
}

TrialResult run_independent(const std::vector<Pattern>& patterns,
                            const std::vector<Lane>& lanes,
                            const std::vector<std::uint32_t>& primes,
                            std::uint32_t first_sieve_prime,
                            std::uint32_t work_count) {
  TrialResult result;
  result.digests.assign(lanes.size(), UINT64_C(1469598103934665603));
  mpz_t hash;
  mpz_t base;
  mpz_inits(hash, base, nullptr);
  const auto begin = std::chrono::steady_clock::now();
  for (std::uint32_t work = 0u; work < work_count; ++work) {
    make_work_hash(hash, work);
    for (std::size_t lane_index = 0u; lane_index < lanes.size(); ++lane_index) {
      const Lane& lane = lanes[lane_index];
      mpz_mul_2exp(base, hash, lane.shift);
      mpz_add(base, base, patterns[lane.pattern].offset);
      for (std::uint32_t i = first_sieve_prime; i < primes.size(); ++i) {
        const auto residue = static_cast<std::uint32_t>(
            mpz_fdiv_ui(base, primes[i]));
        result.digests[lane_index] =
            mix(result.digests[lane_index], i, residue);
      }
    }
  }
  const auto end = std::chrono::steady_clock::now();
  result.seconds = std::chrono::duration<double>(end - begin).count();
  mpz_clears(base, hash, nullptr);
  return result;
}

TrialResult run_scale_lattice(const std::vector<Lane>& lanes,
                              const std::vector<std::uint32_t>& primes,
                              std::uint32_t first_sieve_prime,
                              std::uint32_t work_count,
                              const std::vector<std::uint32_t>& powers,
                              const std::vector<std::uint32_t>& offsets) {
  TrialResult result;
  result.digests.assign(lanes.size(), UINT64_C(1469598103934665603));
  mpz_t hash;
  mpz_init(hash);
  const std::size_t sieve_count = primes.size() - first_sieve_prime;
  const auto begin = std::chrono::steady_clock::now();
  for (std::uint32_t work = 0u; work < work_count; ++work) {
    make_work_hash(hash, work);
    for (std::uint32_t i = first_sieve_prime; i < primes.size(); ++i) {
      const std::uint32_t prime = primes[i];
      const std::uint64_t hash_residue = mpz_fdiv_ui(hash, prime);
      const std::size_t prime_slot = i - first_sieve_prime;
      for (std::size_t lane_index = 0u; lane_index < lanes.size(); ++lane_index) {
        const std::size_t slot = lane_index * sieve_count + prime_slot;
        const std::uint32_t shifted = static_cast<std::uint32_t>(
            hash_residue * powers[slot] % prime);
        std::uint32_t residue = shifted + offsets[slot];
        if (residue >= prime) residue -= prime;
        result.digests[lane_index] =
            mix(result.digests[lane_index], i, residue);
      }
    }
  }
  const auto end = std::chrono::steady_clock::now();
  result.seconds = std::chrono::duration<double>(end - begin).count();
  mpz_clear(hash);
  return result;
}

double median4(std::array<double, 4> values) {
  std::sort(values.begin(), values.end());
  return (values[1] + values[2]) * 0.5;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::uint32_t prime_count = 250000u;
    std::uint32_t work_count = 4u;
    std::vector<std::uint32_t> shifts{512u, 768u, 1024u};
    std::vector<std::string> paths;
    for (int i = 1; i < argc; ++i) {
      const std::string argument = argv[i];
      if (argument == "--primes" && i + 1 < argc) {
        prime_count = static_cast<std::uint32_t>(std::stoul(argv[++i]));
      } else if (argument == "--works" && i + 1 < argc) {
        work_count = static_cast<std::uint32_t>(std::stoul(argv[++i]));
      } else if (argument == "--shifts" && i + 1 < argc) {
        shifts.clear();
        std::string value = argv[++i];
        std::size_t begin = 0u;
        while (begin <= value.size()) {
          const auto end = value.find(',', begin);
          shifts.push_back(static_cast<std::uint32_t>(
              std::stoul(value.substr(begin, end - begin))));
          if (end == std::string::npos) break;
          begin = end + 1u;
        }
      } else if (argument == "--crt" && i + 1 < argc) {
        paths.push_back(argv[++i]);
      } else {
        throw std::invalid_argument("unknown or incomplete argument: " + argument);
      }
    }
    require(!paths.empty(), "at least one --crt pattern is required");
    require(!shifts.empty() && work_count > 0u,
            "shifts and works must be non-empty");
    require(std::is_sorted(shifts.begin(), shifts.end()) &&
                std::adjacent_find(shifts.begin(), shifts.end()) == shifts.end(),
            "shifts must be strictly increasing");

    std::vector<Pattern> patterns;
    patterns.reserve(paths.size());
    std::uint32_t first_sieve_prime = 0u;
    for (const std::string& path : paths) {
      patterns.push_back(read_pattern(path));
      first_sieve_prime = std::max(first_sieve_prime,
                                   patterns.back().n_primes);
    }
    require(prime_count > first_sieve_prime,
            "prime universe must extend beyond every CRT prefix");

    std::vector<Lane> lanes;
    for (std::size_t pattern = 0u; pattern < patterns.size(); ++pattern) {
      for (const std::uint32_t shift : shifts)
        lanes.push_back({pattern, shift});
    }
    const std::vector<std::uint32_t> primes = first_primes(prime_count);
    const std::size_t sieve_count = primes.size() - first_sieve_prime;

    // Load-time compilation of immutable scale and CRT-pattern terms.  These
    // costs are intentionally outside the per-work timings for both engines.
    std::vector<std::uint32_t> powers(lanes.size() * sieve_count);
    std::vector<std::uint32_t> offsets(lanes.size() * sieve_count);
    for (std::size_t lane_index = 0u; lane_index < lanes.size(); ++lane_index) {
      const Lane& lane = lanes[lane_index];
      for (std::uint32_t i = first_sieve_prime; i < primes.size(); ++i) {
        const std::size_t slot =
            lane_index * sieve_count + (i - first_sieve_prime);
        powers[slot] = pow_mod(2u, lane.shift, primes[i]);
        offsets[slot] = static_cast<std::uint32_t>(
            mpz_fdiv_ui(patterns[lane.pattern].offset, primes[i]));
      }
    }

    // Warm both physical orders, then ABBA twice.  The digest gate makes any
    // arithmetic or lane-identity drift terminal.
    const TrialResult warm_a = run_independent(
        patterns, lanes, primes, first_sieve_prime, 1u);
    const TrialResult warm_b = run_scale_lattice(
        lanes, primes, first_sieve_prime, 1u, powers, offsets);
    require(warm_a.digests == warm_b.digests,
            "warmup residue digests differ");

    std::array<double, 4> independent_seconds{};
    std::array<double, 4> lattice_seconds{};
    std::vector<std::uint64_t> sealed_digest;
    for (std::uint32_t round = 0u; round < 4u; ++round) {
      const bool lattice_first = round == 1u || round == 2u;
      TrialResult first = lattice_first
          ? run_scale_lattice(lanes, primes, first_sieve_prime,
                              work_count, powers, offsets)
          : run_independent(patterns, lanes, primes, first_sieve_prime,
                            work_count);
      TrialResult second = lattice_first
          ? run_independent(patterns, lanes, primes, first_sieve_prime,
                            work_count)
          : run_scale_lattice(lanes, primes, first_sieve_prime,
                              work_count, powers, offsets);
      require(first.digests == second.digests,
              "independent/lattice residue digests differ");
      if (sealed_digest.empty()) sealed_digest = first.digests;
      require(first.digests == sealed_digest,
              "residue digest changed across deterministic replay");
      if (lattice_first) {
        lattice_seconds[round] = first.seconds;
        independent_seconds[round] = second.seconds;
      } else {
        independent_seconds[round] = first.seconds;
        lattice_seconds[round] = second.seconds;
      }
    }

    const double independent_median = median4(independent_seconds);
    const double lattice_median = median4(lattice_seconds);
    const double ratio = independent_median / lattice_median;
    std::uint64_t aggregate = UINT64_C(1469598103934665603);
    for (std::uint64_t lane_digest : sealed_digest) {
      aggregate ^= lane_digest;
      aggregate *= UINT64_C(1099511628211);
    }
    const std::uint64_t independent_divisions =
        static_cast<std::uint64_t>(work_count) * lanes.size() * sieve_count;
    const std::uint64_t lattice_divisions =
        static_cast<std::uint64_t>(work_count) * sieve_count;

    std::cout << std::fixed << std::setprecision(9)
              << "D23L_SCALE_LATTICE status=EXACT_PASS"
              << " patterns=" << patterns.size()
              << " shifts=" << shifts.size()
              << " lanes=" << lanes.size()
              << " primes=" << prime_count
              << " sieve_primes=" << sieve_count
              << " works=" << work_count
              << " independent_big_divisions=" << independent_divisions
              << " lattice_big_divisions=" << lattice_divisions
              << " physical_big_division_ratio="
              << static_cast<double>(independent_divisions) /
                     static_cast<double>(lattice_divisions)
              << " independent_median_seconds=" << independent_median
              << " lattice_median_seconds=" << lattice_median
              << " wall_ratio=" << ratio
              << " residue_fnv64=" << aggregate
              << " residue_mismatches=0"
              << " true_multiscale_shared_work=1"
              << " e2e_claim=0\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "D23L_SCALE_LATTICE status=FAIL reason=\""
              << error.what() << "\"\n";
    return 1;
  }
}

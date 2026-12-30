// SPDX-License-Identifier: GPL-3.0-or-later
// Standalone, default-off discriminator for a free-boundary CRT x exact-factor
// witness representation.  This tool never launches Horizon or publishes work.

#include "../src/PoWCore/src/PoWUtils.h"

#include <gmpxx.h>
#include <openssl/sha.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

constexpr std::uint32_t kShift = 512;
constexpr std::uint64_t kM22Q48 = UINT64_C(22) << 48;
constexpr std::uint64_t kM30Q48 = UINT64_C(30) << 48;

void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

std::string trim(const std::string& value) {
  const auto first = value.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) return {};
  return value.substr(first, value.find_last_not_of(" \t\r\n") - first + 1);
}

std::string read_all(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  require(input.good(), "cannot open CRT: " + path.string());
  std::ostringstream bytes;
  bytes << input.rdbuf();
  require(!input.bad(), "cannot read CRT: " + path.string());
  return bytes.str();
}

std::string sha256_hex(const std::string& bytes) {
  unsigned char digest[SHA256_DIGEST_LENGTH];
  SHA256(reinterpret_cast<const unsigned char*>(bytes.data()), bytes.size(), digest);
  std::ostringstream output;
  output << std::hex << std::setfill('0');
  for (unsigned char byte : digest) output << std::setw(2) << unsigned(byte);
  return output.str();
}

std::uint32_t parse_u32(const std::string& text, const char* field) {
  std::size_t consumed = 0;
  const unsigned long value = std::stoul(trim(text), &consumed, 10);
  require(consumed == trim(text).size() && value <= std::numeric_limits<std::uint32_t>::max(),
          std::string("invalid ") + field);
  return static_cast<std::uint32_t>(value);
}

struct Seed {
  std::filesystem::path path;
  std::string content_sha256;
  std::uint32_t n_primes = 0;
  std::uint32_t size = 0;
  std::uint32_t declared_candidates = 0;
  mpz_class offset;
};

Seed load_seed(const std::filesystem::path& path) {
  const std::string bytes = read_all(path);
  std::istringstream lines(bytes);
  std::string line;
  require(bool(std::getline(lines, line)) && trim(line) == "|== ChineseSet ==|",
          "invalid CRT header");
  auto field = [&](const char* name) {
    require(bool(std::getline(lines, line)), std::string("missing CRT field ") + name);
    const std::string prefix = std::string(name) + ':';
    const std::string clean = trim(line);
    require(clean.rfind(prefix, 0) == 0, std::string("invalid CRT field ") + name);
    return trim(clean.substr(prefix.size()));
  };
  Seed seed;
  seed.path = path;
  seed.content_sha256 = sha256_hex(bytes);
  seed.n_primes = parse_u32(field("n_primes"), "n_primes");
  seed.size = parse_u32(field("size"), "size");
  seed.declared_candidates = parse_u32(field("n_candidates"), "n_candidates");
  const std::string offset = field("offset");
  require(seed.offset.set_str(offset, 10) == 0 && seed.offset >= 0, "invalid CRT offset");
  while (std::getline(lines, line)) require(trim(line).empty(), "trailing CRT content");
  require(seed.n_primes >= 2 && seed.n_primes <= 4096 && seed.size > 0,
          "CRT dimensions outside gate bounds");
  return seed;
}

std::vector<std::uint32_t> first_primes(std::uint32_t count) {
  require(count >= 2, "prime count too small");
  double n = static_cast<double>(count);
  std::uint64_t limit = count < 6 ? 32 : static_cast<std::uint64_t>(n * (std::log(n) + std::log(std::log(n))) + 32);
  for (;;) {
    std::vector<bool> composite(limit + 1, false);
    std::vector<std::uint32_t> primes;
    primes.reserve(count);
    for (std::uint64_t value = 2; value <= limit; ++value) {
      if (composite[value]) continue;
      primes.push_back(static_cast<std::uint32_t>(value));
      if (primes.size() == count) return primes;
      if (value * value <= limit)
        for (std::uint64_t multiple = value * value; multiple <= limit; multiple += value)
          composite[multiple] = true;
    }
    limit *= 2;
  }
}

mpz_class primorial(const std::vector<std::uint32_t>& primes, std::uint32_t count) {
  mpz_class value = 1;
  for (std::uint32_t index = 0; index < count; ++index) value *= primes[index];
  return value;
}

std::vector<std::uint32_t> complete_support(const mpz_class& offset,
                                            const std::vector<std::uint32_t>& primes,
                                            std::uint32_t n_primes,
                                            std::uint32_t size) {
  std::vector<std::uint32_t> support;
  for (std::uint32_t position = 0; position < size; ++position) {
    bool candidate = true;
    for (std::uint32_t index = 0; index < n_primes; ++index) {
      const std::uint32_t prime = primes[index];
      if ((mpz_fdiv_ui(offset.get_mpz_t(), prime) + position % prime) % prime == 0) {
        candidate = false;
        break;
      }
    }
    if (candidate) support.push_back(position);
  }
  return support;
}

std::uint32_t inverse_mod(std::uint32_t value, std::uint32_t modulus) {
  std::int64_t t = 0, next_t = 1;
  std::int64_t r = modulus, next_r = value;
  while (next_r != 0) {
    const std::int64_t quotient = r / next_r;
    std::tie(t, next_t) = std::make_tuple(next_t, t - quotient * next_t);
    std::tie(r, next_r) = std::make_tuple(next_r, r - quotient * next_r);
  }
  require(r == 1, "non-invertible CRT component");
  t %= modulus;
  if (t < 0) t += modulus;
  return static_cast<std::uint32_t>(t);
}

struct Geometry {
  std::string label;
  mpz_class offset;
  mpz_class delta;
  std::vector<std::uint32_t> support;
  std::vector<std::uint8_t> support_mask;
};

Geometry make_geometry(std::string label, const mpz_class& offset,
                       const Seed& seed, const mpz_class& seed_offset,
                       const std::vector<std::uint32_t>& primes) {
  Geometry geometry;
  geometry.label = std::move(label);
  geometry.offset = offset;
  geometry.delta = offset - seed_offset;
  geometry.support = complete_support(offset, primes, seed.n_primes, seed.size);
  geometry.support_mask.assign(seed.size, 0);
  for (std::uint32_t position : geometry.support) geometry.support_mask[position] = 1;
  return geometry;
}

std::vector<Geometry> generate_geometries(const Seed& seed,
                                          const std::vector<std::uint32_t>& primes,
                                          const mpz_class& product,
                                          std::uint32_t requested) {
  std::vector<Geometry> result;
  result.push_back(make_geometry("seed", seed.offset, seed, seed.offset, primes));
  require(result.front().support.size() == seed.declared_candidates,
          "seed complete support differs from declaration");
  const std::uint32_t tolerance = std::max<std::uint32_t>(1, seed.declared_candidates / 100);
  std::unordered_set<std::string> seen{seed.offset.get_str(16)};
  for (std::uint32_t index = 1; index < seed.n_primes && result.size() < requested + 1; ++index) {
    const std::uint32_t prime = primes[index];
    const mpz_class component = product / prime;
    const std::uint32_t inverse = inverse_mod(static_cast<std::uint32_t>(mpz_fdiv_ui(component.get_mpz_t(), prime)), prime);
    const std::uint32_t old_residue = static_cast<std::uint32_t>(mpz_fdiv_ui(seed.offset.get_mpz_t(), prime));
    for (std::uint32_t step = 1; step < prime && result.size() < requested + 1; ++step) {
      const std::uint32_t new_residue = (old_residue + step) % prime;
      const std::uint32_t residue_delta = (new_residue + prime - old_residue) % prime;
      const std::uint32_t coefficient = static_cast<std::uint32_t>((std::uint64_t(residue_delta) * inverse) % prime);
      mpz_class offset = (seed.offset + component * coefficient) % product;
      if (mpz_odd_p(offset.get_mpz_t())) continue;
      if (!seen.insert(offset.get_str(16)).second) continue;
      Geometry geometry = make_geometry("p" + std::to_string(prime) + "r" + std::to_string(new_residue),
                                        offset, seed, seed.offset, primes);
      const std::uint32_t count = static_cast<std::uint32_t>(geometry.support.size());
      if (count + tolerance < seed.declared_candidates || count > seed.declared_candidates + tolerance)
        continue;
      result.push_back(std::move(geometry));
    }
  }
  require(result.size() >= std::min<std::uint32_t>(requested + 1, 9),
          "insufficient count-neutral CRT neighbours");
  return result;
}

mpz_class deterministic_hash(std::uint32_t work) {
  const std::string input = "gapminer-crt-witness-hypergraph-v1/work/" + std::to_string(work);
  unsigned char digest[SHA256_DIGEST_LENGTH];
  SHA256(reinterpret_cast<const unsigned char*>(input.data()), input.size(), digest);
  mpz_class result;
  mpz_import(result.get_mpz_t(), sizeof(digest), 1, 1, 1, 0, digest);
  mpz_setbit(result.get_mpz_t(), 255);
  return result;
}

struct WorkBase {
  mpz_class value;
  std::vector<std::uint32_t> tail_mod;
};

std::vector<WorkBase> make_work_bases(std::uint32_t works, const mpz_class& product,
                                      const mpz_class& seed_offset,
                                      const std::vector<std::uint32_t>& tail) {
  std::vector<WorkBase> result;
  result.reserve(works);
  for (std::uint32_t work = 0; work < works; ++work) {
    mpz_class scaled = deterministic_hash(work) << kShift;
    mpz_class base = (scaled / product) * product + seed_offset;
    WorkBase item;
    item.value = base;
    item.tail_mod.reserve(tail.size());
    for (std::uint32_t prime : tail)
      item.tail_mod.push_back(static_cast<std::uint32_t>(mpz_fdiv_ui(base.get_mpz_t(), prime)));
    result.push_back(std::move(item));
  }
  return result;
}

struct Stats {
  std::uint64_t works = 0;
  std::uint64_t prime_mod_tests = 0;
  std::uint64_t support_candidates = 0;
  std::uint64_t factor_events = 0;
  std::uint64_t unique_witnesses = 0;
  std::uint64_t witness_mismatches = 0;
  std::uint64_t remaining_candidates = 0;
  std::uint64_t free_boundary_pairs = 0;
  std::uint64_t m22 = 0;
  std::uint64_t m30 = 0;
  std::uint64_t maximum_merit_q48 = 0;
  double wall_seconds = 0;
};

Stats evaluate(const Geometry& geometry, const std::vector<WorkBase>& bases,
               std::uint32_t first_work, std::uint32_t count,
               const std::vector<std::uint32_t>& tail,
               const std::vector<std::uint32_t>& delta_mod) {
  const auto started = std::chrono::steady_clock::now();
  Stats stats;
  stats.works = count;
  stats.support_candidates = std::uint64_t(count) * geometry.support.size();
  PoWUtils merit;
  for (std::uint32_t local = 0; local < count; ++local) {
    const WorkBase& work = bases[first_work + local];
    std::vector<std::uint8_t> survivor = geometry.support_mask;
    std::vector<std::uint32_t> witness_prime(geometry.support_mask.size(), 0);
    for (std::size_t tail_index = 0; tail_index < tail.size(); ++tail_index) {
      const std::uint32_t prime = tail[tail_index];
      ++stats.prime_mod_tests;
      const std::uint32_t base_mod = (std::uint64_t(work.tail_mod[tail_index]) + delta_mod[tail_index]) % prime;
      const std::uint32_t residue = base_mod == 0 ? 0 : prime - base_mod;
      for (std::uint32_t position = residue; position < survivor.size(); position += prime) {
        if (!geometry.support_mask[position]) continue;
        ++stats.factor_events;
        if (survivor[position]) {
          survivor[position] = 0;
          witness_prime[position] = prime;
          ++stats.unique_witnesses;
        }
      }
    }
    std::vector<std::uint32_t> remaining;
    remaining.reserve(geometry.support.size());
    const mpz_class base = work.value + geometry.delta;
    for (std::uint32_t position : geometry.support) {
      if (survivor[position]) {
        remaining.push_back(position);
      } else {
        mpz_class candidate = base + position;
        if (witness_prime[position] == 0 ||
            mpz_fdiv_ui(candidate.get_mpz_t(), witness_prime[position]) != 0)
          ++stats.witness_mismatches;
      }
    }
    stats.remaining_candidates += remaining.size();
    if (remaining.size() < 2) continue;
    stats.free_boundary_pairs += remaining.size() - 1;
    for (std::size_t index = 1; index < remaining.size(); ++index) {
      mpz_class left = base + remaining[index - 1];
      mpz_class right = base + remaining[index];
      const std::uint64_t value = merit.merit(left.get_mpz_t(), right.get_mpz_t());
      stats.maximum_merit_q48 = std::max(stats.maximum_merit_q48, value);
      if (value >= kM22Q48) ++stats.m22;
      if (value >= kM30Q48) ++stats.m30;
    }
  }
  stats.wall_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
  return stats;
}

double ratio(std::uint64_t numerator, std::uint64_t denominator) {
  return denominator ? double(numerator) / double(denominator) : 0.0;
}

double cross_ratio(double candidate, double baseline) {
  if (baseline == 0.0) return candidate > 0.0 ? std::numeric_limits<double>::infinity() : 1.0;
  return candidate / baseline;
}

void print_stats(const char* split, const Geometry& geometry, const Stats& stats) {
  const std::uint64_t cost = stats.prime_mod_tests + stats.factor_events;
  std::cout << "RESULT split=" << split << " geometry=" << geometry.label
            << " support=" << geometry.support.size()
            << " works=" << stats.works
            << " mod_tests=" << stats.prime_mod_tests
            << " factor_events=" << stats.factor_events
            << " unique_witnesses=" << stats.unique_witnesses
            << " remaining=" << stats.remaining_candidates
            << " free_pairs=" << stats.free_boundary_pairs
            << " m22=" << stats.m22 << " m30=" << stats.m30
            << " max_merit=" << std::fixed << std::setprecision(6)
            << (double(stats.maximum_merit_q48) / double(UINT64_C(1) << 48))
            << " witness_per_cost=" << std::scientific << ratio(stats.unique_witnesses, cost)
            << " m22_per_cost=" << ratio(stats.m22, cost)
            << " witness_mismatch=" << stats.witness_mismatches
            << " wall_s=" << std::fixed << std::setprecision(6) << stats.wall_seconds << '\n';
}

std::uint32_t argument_u32(int argc, char** argv, const std::string& name,
                           std::uint32_t fallback, std::uint32_t maximum) {
  for (int index = 1; index + 1 < argc; ++index)
    if (argv[index] == name) {
      const std::uint32_t value = parse_u32(argv[index + 1], name.c_str());
      require(value > 0 && value <= maximum, name + " outside gate bounds");
      return value;
    }
  return fallback;
}

std::filesystem::path argument_path(int argc, char** argv, const std::string& name,
                                    std::filesystem::path fallback) {
  for (int index = 1; index + 1 < argc; ++index)
    if (argv[index] == name) return argv[index + 1];
  return fallback;
}

int run(int argc, char** argv) {
  const auto seed_path = argument_path(argc, argv, "--seed", "crt/crt-22m-512s-761-verified.txt");
  const std::uint32_t neighbours = argument_u32(argc, argv, "--neighbours", 32, 128);
  const std::uint32_t tail_count = argument_u32(argc, argv, "--tail-primes", 50000, 1000000);
  const std::uint32_t train_works = argument_u32(argc, argv, "--train-works", 32, 4096);
  const std::uint32_t holdout_works = argument_u32(argc, argv, "--holdout-works", 32, 4096);
  const Seed seed = load_seed(seed_path);
  const auto primes = first_primes(seed.n_primes + tail_count);
  const mpz_class product = primorial(primes, seed.n_primes);
  require(seed.offset < product && mpz_even_p(seed.offset.get_mpz_t()), "seed offset contract failed");
  const std::vector<std::uint32_t> tail(primes.begin() + seed.n_primes, primes.end());
  auto geometries = generate_geometries(seed, primes, product, neighbours);
  auto bases = make_work_bases(train_works + holdout_works, product, seed.offset, tail);

  std::cout << "GATE_BEGIN schema=gapminer-crt-witness-hypergraph-v1 shift=" << kShift
            << " seed_sha256=" << seed.content_sha256 << " geometries=" << geometries.size()
            << " tail_primes=" << tail_count << " train=" << train_works
            << " holdout=" << holdout_works << '\n';

  std::vector<Stats> train;
  train.reserve(geometries.size());
  std::size_t best = 0;
  for (std::size_t index = 0; index < geometries.size(); ++index) {
    std::vector<std::uint32_t> delta_mod;
    delta_mod.reserve(tail.size());
    for (std::uint32_t prime : tail)
      delta_mod.push_back(static_cast<std::uint32_t>(mpz_fdiv_ui(geometries[index].delta.get_mpz_t(), prime)));
    train.push_back(evaluate(geometries[index], bases, 0, train_works, tail, delta_mod));
    print_stats("train", geometries[index], train.back());
    const auto key = [&](std::size_t value) {
      return std::make_pair(train[value].m22, train[value].maximum_merit_q48);
    };
    if (key(index) > key(best)) best = index;
  }

  auto delta_mod_for = [&](const Geometry& geometry) {
    std::vector<std::uint32_t> values;
    values.reserve(tail.size());
    for (std::uint32_t prime : tail)
      values.push_back(static_cast<std::uint32_t>(mpz_fdiv_ui(geometry.delta.get_mpz_t(), prime)));
    return values;
  };
  const auto seed_delta = delta_mod_for(geometries[0]);
  const auto best_delta = delta_mod_for(geometries[best]);
  const Stats seed_holdout = evaluate(geometries[0], bases, train_works, holdout_works, tail, seed_delta);
  const Stats best_holdout = evaluate(geometries[best], bases, train_works, holdout_works, tail, best_delta);
  print_stats("holdout", geometries[0], seed_holdout);
  if (best != 0) print_stats("holdout", geometries[best], best_holdout);

  const auto cost = [](const Stats& value) { return value.prime_mod_tests + value.factor_events; };
  const double opportunity_ratio = cross_ratio(ratio(best_holdout.m22, cost(best_holdout)),
                                               ratio(seed_holdout.m22, cost(seed_holdout)));
  const double witness_ratio = cross_ratio(ratio(best_holdout.unique_witnesses, cost(best_holdout)),
                                           ratio(seed_holdout.unique_witnesses, cost(seed_holdout)));
  const bool exact = seed_holdout.witness_mismatches == 0 && best_holdout.witness_mismatches == 0;
  const bool promote = exact && best_holdout.m22 > 0 && opportunity_ratio >= 2.0 && witness_ratio >= 1.25;
  std::cout << "SELECTION train_best=" << geometries[best].label
            << " holdout_m22_cost_ratio=" << opportunity_ratio
            << " holdout_witness_cost_ratio=" << witness_ratio
            << " exact=" << (exact ? 1 : 0)
            << " promote=" << (promote ? 1 : 0) << '\n';
  std::cout << "GATE_END status=" << (exact ? "PASS_EXACT" : "FAIL_CLOSED")
            << " production_mutated=0 e2e_claim=0\n";
  return exact ? 0 : 3;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception& error) {
    std::cerr << "GATE_FAIL fail_closed=1 production_mutated=0 reason=" << error.what() << '\n';
    return 3;
  }
}

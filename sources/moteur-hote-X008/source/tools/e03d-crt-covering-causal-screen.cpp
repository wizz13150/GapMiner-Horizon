// SPDX-License-Identifier: GPL-3.0-or-later
#include "../src/ChineseRemainder.h"
#include "../src/ChineseSet.h"
#include "../src/CrtOffsetOptimizer.h"
#include "../src/utils.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

const char* argument(int argc, char** argv, const char* name) {
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::strcmp(argv[i], name) == 0)
      return argv[i + 1];
  }
  return NULL;
}

std::uint64_t parse_u64(int argc, char** argv, const char* name,
                        std::uint64_t fallback) {
  const char* text = argument(argc, argv, name);
  if (text == NULL)
    return fallback;
  if (*text == '\0' || *text == '-')
    throw std::runtime_error(std::string("invalid ") + name);
  errno = 0;
  char* end = NULL;
  const unsigned long long value = std::strtoull(text, &end, 0);
  if (errno != 0 || end == text || *end != '\0')
    throw std::runtime_error(std::string("invalid ") + name);
  return static_cast<std::uint64_t>(value);
}

bool file_exists(const std::string& path) {
  std::ifstream stream(path.c_str(), std::ios::in | std::ios::binary);
  return stream.good();
}

std::vector<std::uint32_t> offsets_from_base(
    const mpz_t base, const std::vector<std::uint32_t>& primes) {
  std::vector<std::uint32_t> offsets;
  offsets.reserve(primes.size());
  for (std::size_t i = 0; i < primes.size(); ++i) {
    const std::uint32_t p = primes[i];
    const std::uint32_t residue =
        static_cast<std::uint32_t>(mpz_fdiv_ui(base, p));
    offsets.push_back(residue == 0u ? 0u : p - residue);
  }
  return offsets;
}

std::uint32_t independent_survivor_count(
    std::uint32_t interval_size,
    const std::vector<std::uint32_t>& primes,
    const std::vector<std::uint32_t>& offsets) {
  if (primes.size() != offsets.size())
    throw std::runtime_error("independent recount shape mismatch");
  std::vector<unsigned char> covered(interval_size, 0u);
  for (std::size_t j = 0; j < primes.size(); ++j) {
    const std::uint32_t p = primes[j];
    if (p < 2u || offsets[j] >= p)
      throw std::runtime_error("independent recount invalid residue");
    for (std::uint32_t x = offsets[j]; x < interval_size;) {
      covered[x] = 1u;
      if (p > interval_size - x)
        break;
      x += p;
    }
  }
  std::uint32_t survivors = 0u;
  for (std::size_t x = 0; x < covered.size(); ++x)
    survivors += covered[x] == 0u ? 1u : 0u;
  return survivors;
}

void verify_congruences(const mpz_t base,
                        const std::vector<std::uint32_t>& primes,
                        const std::vector<std::uint32_t>& offsets) {
  for (std::size_t i = 0; i < primes.size(); ++i) {
    const std::uint32_t p = primes[i];
    const std::uint32_t expected = (p - offsets[i]) % p;
    if (mpz_fdiv_ui(base, p) != expected)
      throw std::runtime_error("CRT congruence mismatch");
  }
}

}  // namespace

int main(int argc, char** argv) {
  const char* input_text = argument(argc, argv, "--input");
  const char* output_text = argument(argc, argv, "--output");
  if (input_text == NULL || output_text == NULL) {
    std::cerr << "usage: e03d-crt-covering-causal-screen --input CRT "
                 "--output FRESH_CRT [--restarts N] [--kicks N] "
                 "[--threads N] [--seed N]\n";
    return 2;
  }

  const std::string input(input_text);
  const std::string output(output_text);
  const std::string temporary = output + ".tmp";
  try {
    if (file_exists(output) || file_exists(temporary))
      throw std::runtime_error("output or temporary path already exists");

    ChineseSet source(input.c_str());
    if (source.n_primes == 0u || source.n_primes > 1000u)
      throw std::runtime_error("reference prime count is out of range");

    CrtOffsetOptimizerConfig config;
    config.interval_size = static_cast<std::uint32_t>(source.size);
    config.fixed_prefix = 1u;
    config.restarts = static_cast<unsigned>(
        parse_u64(argc, argv, "--restarts", 16u));
    config.kicks = static_cast<unsigned>(
        parse_u64(argc, argv, "--kicks", 64u));
    config.threads = static_cast<unsigned>(
        parse_u64(argc, argv, "--threads", 4u));
    config.seed = parse_u64(
        argc, argv, "--seed", UINT64_C(0x4530334443525431));
    if (config.restarts == 0u || config.restarts > 4096u ||
        config.kicks > 65536u || config.threads == 0u ||
        config.threads > 64u)
      throw std::runtime_error("bounded work parameter is out of range");

    config.primes.reserve(source.n_primes);
    for (sieve_t i = 0; i < source.n_primes; ++i)
      config.primes.push_back(static_cast<std::uint32_t>(first_primes[i]));
    config.initial_offsets = offsets_from_base(source.mpz_offset,
                                                config.primes);

    const std::uint32_t official_recount = independent_survivor_count(
        config.interval_size, config.primes, config.initial_offsets);
    if (official_recount != source.n_candidates)
      throw std::runtime_error("official survivor recount mismatch");

    const CrtOffsetOptimizerResult result =
        CrtOffsetOptimizer::optimize(config);
    const std::uint32_t optimized_recount = independent_survivor_count(
        config.interval_size, config.primes, result.offsets);
    if (result.initial_survivors != official_recount ||
        result.survivors != optimized_recount ||
        result.offsets.size() != config.primes.size() ||
        result.offsets.front() != 0u)
      throw std::runtime_error("optimizer/recount mismatch");

    std::vector<sieve_t> reminders(config.primes.size());
    for (std::size_t i = 0; i < config.primes.size(); ++i)
      reminders[i] = static_cast<sieve_t>(
          (config.primes[i] - result.offsets[i]) % config.primes[i]);
    ChineseRemainder remainder(first_primes, reminders.data(),
                               static_cast<sieve_t>(reminders.size()));
    verify_congruences(remainder.mpz_target, config.primes, result.offsets);

    ChineseSet candidate(
        static_cast<sieve_t>(config.primes.size()),
        static_cast<sieve_t>(config.interval_size),
        static_cast<sieve_t>(result.survivors), remainder.mpz_target);
    if (candidate.n_candidates != result.survivors)
      throw std::runtime_error("ChineseSet in-memory recount mismatch");
    candidate.save(temporary.c_str());

    ChineseSet roundtrip(temporary.c_str());
    const std::vector<std::uint32_t> roundtrip_offsets =
        offsets_from_base(roundtrip.mpz_offset, config.primes);
    const std::uint32_t roundtrip_recount = independent_survivor_count(
        config.interval_size, config.primes, roundtrip_offsets);
    if (roundtrip.n_primes != source.n_primes ||
        roundtrip.size != source.size ||
        roundtrip.n_candidates != result.survivors ||
        roundtrip_recount != result.survivors ||
        roundtrip_offsets != result.offsets ||
        mpz_cmp(roundtrip.mpz_offset, remainder.mpz_target) != 0)
      throw std::runtime_error("canonical ChineseSet round-trip mismatch");
    verify_congruences(roundtrip.mpz_offset, config.primes, result.offsets);

    if (std::rename(temporary.c_str(), output.c_str()) != 0)
      throw std::runtime_error("cannot atomically publish candidate CRT");

    const double unresolved_fraction =
        static_cast<double>(result.survivors) /
        static_cast<double>(config.interval_size);
    const bool causal_pass =
        static_cast<std::uint64_t>(result.survivors) * 100u <
        static_cast<std::uint64_t>(config.interval_size) * 3u;
    std::cout << std::fixed << std::setprecision(12)
              << "status=" << (causal_pass ? "PASS_CAUSAL" : "REJECT_CAUSAL")
              << " official_survivors=" << official_recount
              << " optimized_survivors=" << result.survivors
              << " interval=" << config.interval_size
              << " unresolved_fraction=" << unresolved_fraction
              << " coverage_fraction=" << (1.0 - unresolved_fraction)
              << " reduction_fraction="
              << (1.0 - static_cast<double>(result.survivors) /
                            static_cast<double>(official_recount))
              << " evaluated_residues=" << result.evaluated_residues
              << " accepted_moves=" << result.accepted_moves
              << " optimizer_seconds=" << result.elapsed_seconds
              << " restarts=" << config.restarts
              << " kicks=" << config.kicks
              << " threads=" << config.threads
              << " seed=" << config.seed
              << " exact_recounts=3 roundtrip=1 scores_used=0\n";
    return causal_pass ? 0 : 3;
  } catch (const std::exception& error) {
    std::remove(temporary.c_str());
    std::cerr << "E03d CRT covering screen failed: " << error.what() << '\n';
    return 1;
  }
}

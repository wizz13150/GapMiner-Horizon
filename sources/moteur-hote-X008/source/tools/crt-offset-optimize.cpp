// SPDX-License-Identifier: GPL-3.0-or-later
#include "../src/ChineseRemainder.h"
#include "../src/ChineseSet.h"
#include "../src/CrtOffsetOptimizer.h"
#include "../src/utils.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

const char* value(int argc, char** argv, const char* name) {
  for (int i = 1; i + 1 < argc; ++i)
    if (std::strcmp(argv[i], name) == 0)
      return argv[i + 1];
  return 0;
}

std::uint64_t u64(int argc, char** argv, const char* name,
                  std::uint64_t fallback) {
  const char* text = value(argc, argv, name);
  if (!text)
    return fallback;
  char* end = 0;
  const unsigned long long parsed = std::strtoull(text, &end, 10);
  if (end == text || *end != '\0')
    throw std::runtime_error(std::string("invalid ") + name);
  return static_cast<std::uint64_t>(parsed);
}

double real(int argc, char** argv, const char* name, double fallback) {
  const char* text = value(argc, argv, name);
  if (!text)
    return fallback;
  char* end = 0;
  const double parsed = std::strtod(text, &end);
  if (end == text || *end != '\0' || !std::isfinite(parsed))
    throw std::runtime_error(std::string("invalid ") + name);
  return parsed;
}

}  // namespace

int main(int argc, char** argv) {
  const char* input = value(argc, argv, "--input");
  const char* output = value(argc, argv, "--output");
  if (!input || !output) {
    std::cerr << "usage: crt-offset-optimize --input CRT --output CRT "
                 "[--restarts N] [--kicks N] [--fixed N] "
                 "[--threads N] [--seed N] [--merit M]\n";
    return 2;
  }

  try {
    ChineseSet source(input);
    if (source.n_primes > 1000)
      throw std::runtime_error("CRT has more than 1000 bundled primes");

    CrtOffsetOptimizerConfig config;
    config.interval_size = static_cast<std::uint32_t>(source.size);
    config.fixed_prefix =
        static_cast<std::uint32_t>(u64(argc, argv, "--fixed", 1));
    config.restarts =
        static_cast<unsigned>(u64(argc, argv, "--restarts", 32));
    config.kicks =
        static_cast<unsigned>(u64(argc, argv, "--kicks", 128));
    const unsigned detected_threads = std::max<unsigned>(
        1, std::thread::hardware_concurrency());
    config.threads = static_cast<unsigned>(
        u64(argc, argv, "--threads", detected_threads));
    config.seed = u64(argc, argv, "--seed",
                      UINT64_C(0x4741504352543236));
    config.primes.reserve(source.n_primes);
    config.initial_offsets.reserve(source.n_primes);
    for (sieve_t i = 0; i < source.n_primes; ++i) {
      const std::uint32_t p =
          static_cast<std::uint32_t>(first_primes[i]);
      config.primes.push_back(p);
      const std::uint32_t base_mod =
          static_cast<std::uint32_t>(
              mpz_fdiv_ui(source.mpz_offset, p));
      config.initial_offsets.push_back(
          base_mod == 0 ? 0 : p - base_mod);
    }

    const CrtOffsetOptimizerResult result =
        CrtOffsetOptimizer::optimize(config);
    std::vector<sieve_t> reminders(source.n_primes);
    for (sieve_t i = 0; i < source.n_primes; ++i) {
      const sieve_t p = first_primes[i];
      reminders[i] =
          (p - static_cast<sieve_t>(result.offsets[i])) % p;
    }
    ChineseRemainder remainder(
        first_primes, reminders.data(), source.n_primes);
    ChineseSet optimized(source.n_primes, source.size,
                         result.survivors, remainder.mpz_target);
    optimized.save(output);

    const double merit = real(argc, argv, "--merit", 22.0);
    const double safe_average =
        std::max(1e-12, source.avg_candidates);
    const double q = -std::expm1(-merit / safe_average);
    const double model_quality_multiplier =
        std::exp(
            (static_cast<double>(source.n_candidates) -
             static_cast<double>(result.survivors)) *
            -std::log1p(-q));
    const double survivor_reduction =
        source.n_candidates == 0
            ? 0.0
            : (1.0 -
               static_cast<double>(result.survivors) /
                   source.n_candidates) *
                  100.0;

    std::cout << std::fixed << std::setprecision(3)
              << "input=" << input
              << " output=" << output
              << " primes=" << source.n_primes
              << " size=" << source.size
              << " old_survivors=" << source.n_candidates
              << " verified_initial_survivors="
              << result.initial_survivors
              << " new_survivors=" << result.survivors
              << " survivor_reduction_percent="
              << survivor_reduction
              << " model_quality_multiplier_at_merit_"
              << merit << "=" << model_quality_multiplier
              << " seconds=" << result.elapsed_seconds
              << " evaluated_residues="
              << result.evaluated_residues
              << " accepted_moves=" << result.accepted_moves
              << " threads=" << config.threads
              << '\n';
  } catch (const std::exception& error) {
    std::cerr << "CRT optimization failed: " << error.what() << '\n';
    return 1;
  }
  return 0;
}

// SPDX-License-Identifier: GPL-3.0-or-later
#include "CrtOffsetCommand.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <sstream>
#include <thread>
#include <vector>

#include "ChineseRemainder.h"
#include "ChineseSet.h"
#include "CrtOffsetOptimizer.h"
#include "Opts.h"
#include "utils.h"

namespace {

std::uint64_t parse_u64(const std::string& text, const char* name) {
  if (text.empty() || text[0] == '-')
    throw std::runtime_error(std::string("invalid ") + name);
  char* end = NULL;
  const unsigned long long value =
      std::strtoull(text.c_str(), &end, 10);
  if (end == text.c_str() || *end != '\0')
    throw std::runtime_error(std::string("invalid ") + name);
  return static_cast<std::uint64_t>(value);
}

double parse_real(const std::string& text, const char* name) {
  char* end = NULL;
  const double value = std::strtod(text.c_str(), &end);
  if (end == text.c_str() || *end != '\0' ||
      !std::isfinite(value) || value <= 0.0)
    throw std::runtime_error(std::string("invalid ") + name);
  return value;
}

double parse_nonnegative_real(const std::string& text,
                              const char* name) {
  char* end = NULL;
  const double value = std::strtod(text.c_str(), &end);
  if (end == text.c_str() || *end != '\0' ||
      !std::isfinite(value) || value < 0.0)
    throw std::runtime_error(std::string("invalid ") + name);
  return value;
}

std::uint32_t interval_for(std::uint32_t prime_count,
                           double merit,
                           std::uint64_t bits) {
  mpz_t primorial;
  mpz_init_set_ui(primorial, 1);
  for (std::uint32_t i = 0; i < prime_count; ++i)
    mpz_mul_ui(primorial, primorial, first_primes[i]);
  const long double interval =
      static_cast<long double>(merit) *
      (static_cast<long double>(mpz_log(primorial)) +
       static_cast<long double>(bits) * std::log(2.0L));
  mpz_clear(primorial);
  if (!std::isfinite(interval) || interval < 1.0L ||
      interval >
          static_cast<long double>(
              std::numeric_limits<std::uint32_t>::max()))
    throw std::runtime_error("requested CRT interval is out of range");
  return static_cast<std::uint32_t>(interval);
}

std::uint32_t interval_for_shift(std::uint32_t shift, double merit) {
  const long double interval =
      static_cast<long double>(merit) *
      static_cast<long double>(256u + shift) *
      std::log(2.0L);
  if (!std::isfinite(interval) || interval < 1.0L ||
      interval >
          static_cast<long double>(
              std::numeric_limits<std::uint32_t>::max()))
    throw std::runtime_error("requested CRT interval is out of range");
  return static_cast<std::uint32_t>(interval);
}

double geometry_priority(const CrtOffsetOptimizerConfig& config,
                         std::uint32_t survivors,
                         std::uint32_t shift,
                         double target_merit) {
  long double survival_probability = 1.0L;
  for (std::size_t i = 0; i < config.primes.size(); ++i) {
    survival_probability *=
        1.0L - 1.0L / static_cast<long double>(config.primes[i]);
  }
  const long double average_candidates =
      static_cast<long double>(config.interval_size) *
      survival_probability;
  const long double log_number =
      static_cast<long double>(256u + shift) * std::log(2.0L);
  const long double interval_merit =
      static_cast<long double>(config.interval_size) / log_number;
  const long double q =
      -std::expm1(-interval_merit / average_candidates);
  const long double log_empty =
      static_cast<long double>(survivors) * std::log1p(-q);
  const long double valid_probability =
      std::exp(log_empty -
               std::max(0.0L,
                        static_cast<long double>(target_merit) -
                            interval_merit));
  const long double expected_tests =
      q > 0.0L ? -std::expm1(log_empty) / q
               : static_cast<long double>(survivors);
  if (!(expected_tests > 0.0L) ||
      !std::isfinite(valid_probability) ||
      !std::isfinite(expected_tests))
    return 0.0;
  return static_cast<double>(valid_probability / expected_tests);
}

std::uint32_t primorial_bits(std::uint32_t prime_count) {
  mpz_t primorial;
  mpz_init_set_ui(primorial, 1);
  for (std::uint32_t i = 0; i < prime_count; ++i)
    mpz_mul_ui(primorial, primorial, first_primes[i]);
  const std::uint32_t bits =
      static_cast<std::uint32_t>(
          mpz_sizeinbase(primorial, 2));
  mpz_clear(primorial);
  return bits;
}

std::uint32_t automatic_prime_count(std::uint32_t shift) {
  /*
   * Preserve at least 2^10 CRT rows per nonce lane. This reproduces the
   * established 14/74/130-prime geometry for shifts 64/512/1024 while
   * deriving it instead of requiring the user to know it.
   */
  if (shift < 14 || shift > 1024)
    throw std::runtime_error("--shift must be between 14 and 1024");
  const std::uint32_t target_bits =
      shift > 10 ? shift - 10 : 1;
  mpz_t primorial;
  mpz_init_set_ui(primorial, 1);
  std::uint32_t count = 0;
  for (; count < 1000; ++count) {
    mpz_mul_ui(primorial, primorial, first_primes[count]);
    if (mpz_sizeinbase(primorial, 2) > target_bits) {
      break;
    }
  }
  mpz_clear(primorial);
  if (count == 0)
    throw std::runtime_error(
        "shift is too small for automatic CRT geometry");
  return count;
}

std::string automatic_seed_path(Opts* opts,
                                 std::uint32_t shift,
                                 double merit,
                                 std::uint32_t expected_prime_count) {
  const double rounded = std::round(merit);
  if (std::fabs(merit - rounded) > 1e-9)
    return std::string();
  const std::string directory =
      opts->has_crt_dir() ? opts->get_crt_dir() : "crt";
  std::ostringstream prefix;
  prefix << directory;
  if (!directory.empty() &&
      directory[directory.size() - 1] != '/' &&
      directory[directory.size() - 1] != '\\')
    prefix << '/';
  const std::string base = prefix.str() + "crt-" +
      std::to_string(static_cast<unsigned long long>(rounded)) + "m-";
  std::vector<std::string> candidates;
  {
    std::ostringstream exact;
    exact << base << shift << 's';
    candidates.push_back(exact.str() + "-next.txt");
    candidates.push_back(exact.str() + "-auto.txt");
    candidates.push_back(exact.str() + ".txt");
    candidates.push_back(
        prefix.str() + "generated/crt-" +
        std::to_string(static_cast<unsigned long long>(rounded)) +
        "m-" + std::to_string(shift) + "s-auto-geometry.txt");
    candidates.push_back(
        prefix.str() + "generated/crt-" +
        std::to_string(static_cast<unsigned long long>(rounded)) +
        "m-" + std::to_string(shift) + "s-incremental.txt");
  }
  if (shift > 14) {
    std::ostringstream previous;
    previous << base << (shift - 1u) << 's';
    candidates.push_back(previous.str() + "-next.txt");
    candidates.push_back(previous.str() + "-auto.txt");
    candidates.push_back(previous.str() + ".txt");
  }

  std::string best_path;
  double best_priority = -1.0;
  std::uint32_t best_survivors =
      std::numeric_limits<std::uint32_t>::max();
  for (std::size_t i = 0; i < candidates.size(); ++i) {
    std::ifstream probe(candidates[i].c_str(), std::ios::binary);
    if (!probe.good())
      continue;
    probe.close();

    std::unique_ptr<ChineseSet> candidate(
        new ChineseSet(candidates[i].c_str()));
    if (candidate->n_primes != expected_prime_count)
      continue;
    CrtOffsetOptimizerConfig candidate_config;
    candidate_config.interval_size =
        static_cast<std::uint32_t>(candidate->size);
    candidate_config.primes.assign(
        first_primes, first_primes + candidate->n_primes);
    const double priority = geometry_priority(
        candidate_config,
        static_cast<std::uint32_t>(candidate->n_candidates),
        shift, merit);
    if (priority > best_priority ||
        (priority == best_priority &&
         candidate->n_candidates < best_survivors)) {
      best_priority = priority;
      best_survivors =
          static_cast<std::uint32_t>(candidate->n_candidates);
      best_path = candidates[i];
    }
  }
  return best_path;
}

void load_seed_offsets(const ChineseSet& source,
                       CrtOffsetOptimizerConfig* config) {
  config->initial_offsets.clear();
  config->initial_offsets.reserve(source.n_primes);
  for (sieve_t i = 0; i < source.n_primes; ++i) {
    const std::uint32_t prime =
        static_cast<std::uint32_t>(first_primes[i]);
    const std::uint32_t base_mod =
        static_cast<std::uint32_t>(
            mpz_fdiv_ui(source.mpz_offset, prime));
    config->initial_offsets.push_back(
        base_mod == 0 ? 0 : prime - base_mod);
  }
}

}  // namespace

void CrtOffsetCommand::run(Opts* opts, std::ostream& out) {
  if (opts == NULL || !opts->has_calc_ctr())
    throw std::runtime_error("CRT command was not requested");
  if (!opts->has_ctr_file())
    throw std::runtime_error("--calc-ctr requires --ctr-file OUTPUT");

  const unsigned detected_threads =
      std::max<unsigned>(1, std::thread::hardware_concurrency());
  const unsigned threads = opts->has_threads()
      ? static_cast<unsigned>(
            parse_u64(opts->get_threads(), "--threads"))
      : detected_threads;
  if (threads == 0 || threads > 1024)
    throw std::runtime_error("--threads is out of range");

  const unsigned restarts = opts->has_ctr_n_ivs()
      ? static_cast<unsigned>(
            parse_u64(opts->get_ctr_n_ivs(), "--ctr-ivs"))
      // Work amount is intentionally independent of --threads so a fixed
      // seed produces the same CRT offsets on every worker count.
      : 64u;
  const unsigned kicks = opts->has_ctr_strength()
      ? static_cast<unsigned>(
            parse_u64(opts->get_ctr_strength(), "--ctr-strength"))
      : 512u;
  const std::uint32_t fixed = opts->has_ctr_fixed()
      ? static_cast<std::uint32_t>(
            parse_u64(opts->get_ctr_fixed(), "--ctr-fixed"))
      : 1u;
  if (restarts == 0 || restarts > 1000000 ||
      kicks > 10000000)
    throw std::runtime_error("CRT search effort is out of range");

  std::unique_ptr<ChineseSet> source;
  CrtOffsetOptimizerConfig config;
  CrtOffsetOptimizerResult result;
  bool have_result = false;
  double merit = opts->has_ctr_merit()
      ? parse_real(opts->get_ctr_merit(), "--ctr-merit")
      : 22.0;

  if (opts->has_cset()) {
    source.reset(new ChineseSet(opts->get_cset().c_str()));
    config.interval_size =
        static_cast<std::uint32_t>(source->size);
    config.primes.reserve(source->n_primes);
    config.initial_offsets.reserve(source->n_primes);
    for (sieve_t i = 0; i < source->n_primes; ++i) {
      const std::uint32_t prime =
          static_cast<std::uint32_t>(first_primes[i]);
      config.primes.push_back(prime);
      const std::uint32_t base_mod =
          static_cast<std::uint32_t>(
              mpz_fdiv_ui(source->mpz_offset, prime));
      config.initial_offsets.push_back(
          base_mod == 0 ? 0 : prime - base_mod);
    }
  } else {
    if (!opts->has_ctr_merit())
      throw std::runtime_error(
          "new CRT creation requires --ctr-merit");
    const bool shift_given = opts->has_shift();
    const bool automatic_geometry =
        shift_given && !opts->has_ctr_primes() &&
        !opts->has_ctr_bits();
    const std::uint32_t requested_shift = shift_given
        ? static_cast<std::uint32_t>(
              parse_u64(opts->get_shift(), "--shift"))
        : 0u;
    const std::uint64_t requested_primes =
        opts->has_ctr_primes()
            ? parse_u64(opts->get_ctr_primes(), "--ctr-primes")
            : automatic_prime_count(requested_shift);
    if (requested_primes == 0 || requested_primes > 1000)
      throw std::runtime_error("--ctr-primes must be between 1 and 1000");
    std::uint64_t extra_bits = 0;
    if (opts->has_ctr_bits()) {
      extra_bits =
          parse_u64(opts->get_ctr_bits(), "--ctr-bits");
    } else if (shift_given) {
      const std::uint32_t product_bits =
          primorial_bits(
              static_cast<std::uint32_t>(requested_primes));
      extra_bits = requested_shift > product_bits
          ? requested_shift - product_bits
          : 0u;
    }
    const std::uint64_t bits = 256u + extra_bits;
    config.interval_size = interval_for(
        static_cast<std::uint32_t>(requested_primes), merit, bits);
    config.primes.assign(
        first_primes, first_primes + requested_primes);
    std::uint32_t seed_interval_size = 0;
    std::uint32_t seed_survivors = 0;

    /*
     * An existing official CRT is only a verified seed, never an oracle:
     * independent randomized restarts still compete with it. This keeps
     * automatic generation from regressing years of search effort.
     */
    if (shift_given && !opts->has_ctr_bits()) {
      const std::string seed_path =
          automatic_seed_path(
              opts, requested_shift, merit,
              static_cast<std::uint32_t>(requested_primes));
      if (!seed_path.empty()) {
        std::unique_ptr<ChineseSet> candidate(
            new ChineseSet(seed_path.c_str()));
        if (candidate->n_primes == config.primes.size()) {
          seed_survivors =
              static_cast<std::uint32_t>(candidate->n_candidates);
          seed_interval_size =
              static_cast<std::uint32_t>(candidate->size);
          load_seed_offsets(*candidate, &config);
          out << "CRT optimizer: verified seed=" << seed_path
              << " survivors=" << seed_survivors << '\n';
          source.swap(candidate);
        }
      }
    }

    if (automatic_geometry) {
      const std::vector<std::uint32_t> seed_offsets =
          config.initial_offsets;
      CrtOffsetOptimizerConfig best_config;
      CrtOffsetOptimizerResult best_screen;
      double best_priority = -1.0;
      double best_interval_merit = merit;
      std::vector<double> interval_merits;
      for (unsigned step = 0; step <= 10; ++step)
        interval_merits.push_back(
            std::max(1.0, merit - 0.125 * step));
      if (seed_interval_size != 0) {
        const double seed_merit =
            static_cast<double>(seed_interval_size) /
            (static_cast<double>(256u + requested_shift) *
             std::log(2.0));
        bool already_present = false;
        for (std::size_t i = 0; i < interval_merits.size(); ++i) {
          if (std::fabs(interval_merits[i] - seed_merit) < 1e-6) {
            already_present = true;
            break;
          }
        }
        if (!already_present)
          interval_merits.push_back(seed_merit);
      }

      /*
       * A CRT interval exactly at the requested merit is often inferior:
       * the additional candidates can cost more Fermat work than the longer
       * interval gains in useful hazard. Screen a bounded deterministic
       * portfolio, then spend the full search budget only on the winner.
       */
      for (std::size_t step = 0; step < interval_merits.size(); ++step) {
        const double interval_merit = interval_merits[step];
        CrtOffsetOptimizerConfig screen = config;
        screen.interval_size =
            interval_for_shift(requested_shift, interval_merit);
        screen.initial_offsets = seed_offsets;
        screen.fixed_prefix = fixed;
        screen.restarts = std::min<unsigned>(restarts, 8u);
        screen.kicks = std::min<unsigned>(kicks, 64u);
        screen.threads = threads;
        screen.seed =
            UINT64_C(0x4741504352543236) +
            static_cast<std::uint64_t>(step);
        const CrtOffsetOptimizerResult screened =
            CrtOffsetOptimizer::optimize(screen);
        const double priority =
            geometry_priority(screen, screened.survivors,
                              requested_shift, merit);
        out << std::fixed << std::setprecision(3)
            << "CRT geometry screen:"
            << " interval_merit=" << interval_merit
            << " interval=" << screen.interval_size
            << " survivors=" << screened.survivors
            << " priority=" << std::scientific << priority
            << std::fixed << '\n';
        if (priority > best_priority) {
          best_priority = priority;
          best_interval_merit = interval_merit;
          best_config = screen;
          best_screen = screened;
        }
      }

      bool preserve_seed = false;
      double seed_priority = 0.0;
      if (seed_interval_size != 0 && seed_survivors != 0 &&
          !seed_offsets.empty()) {
        CrtOffsetOptimizerConfig seed_config = config;
        seed_config.interval_size = seed_interval_size;
        seed_config.initial_offsets = seed_offsets;
        seed_priority =
            geometry_priority(seed_config, seed_survivors,
                              requested_shift, merit);
        /*
         * Candidate counts are an analytical proxy, while a community seed
         * has already survived real mining. Require a material modeled gain
         * before replacing it automatically. Manual --crt improvement does
         * not use this conservative gate.
         */
        preserve_seed =
            best_priority < seed_priority * 1.05;
        if (preserve_seed) {
          config = seed_config;
          result.offsets = seed_offsets;
          result.initial_survivors = seed_survivors;
          result.survivors = seed_survivors;
          result.evaluated_residues = 0;
          result.accepted_moves = 0;
          result.elapsed_seconds = 0.0;
          have_result = true;
          best_interval_merit =
              static_cast<double>(seed_interval_size) /
              (static_cast<double>(256u + requested_shift) *
               std::log(2.0));
          best_priority = seed_priority;
          best_screen = result;
        }
      }
      if (!preserve_seed) {
        config = best_config;
        config.initial_offsets = best_screen.offsets;
        config.restarts = restarts;
        config.kicks = kicks;
        config.threads = threads;
        config.seed = UINT64_C(0x4741504352543236);
        result = CrtOffsetOptimizer::optimize(config);
        have_result = true;
      }
      out << std::fixed << std::setprecision(3)
          << "CRT geometry selected:"
          << " interval_merit=" << best_interval_merit
          << " interval=" << config.interval_size
          << " screened_survivors=" << best_screen.survivors
          << " priority=" << std::scientific << best_priority
          << " preserved_seed=" << (preserve_seed ? "yes" : "no")
          << std::fixed << '\n';
    }
  }

  if (fixed > config.primes.size())
    throw std::runtime_error("--ctr-fixed exceeds --ctr-primes");
  config.fixed_prefix = fixed;
  config.restarts = restarts;
  config.kicks = kicks;
  config.threads = threads;
  config.seed = UINT64_C(0x4741504352543236);

  if (opts->has_ctr_evolution()) {
    out << "CRT optimizer: --ctr-evolution is a compatibility alias; "
           "using parallel ruin/recreate + exact coordinate descent\n";
  }
  if (opts->has_ctr_range() &&
      parse_nonnegative_real(
          opts->get_ctr_range(), "--ctr-range") != 0.0) {
    out << "CRT optimizer: --ctr-range is retained for compatibility; "
           "the modern solver keeps the exact requested prime count\n";
  }

  if (!have_result)
    result = CrtOffsetOptimizer::optimize(config);
  std::vector<sieve_t> reminders(config.primes.size());
  for (std::size_t i = 0; i < config.primes.size(); ++i) {
    reminders[i] = static_cast<sieve_t>(
        (config.primes[i] - result.offsets[i]) %
        config.primes[i]);
  }
  ChineseRemainder remainder(
      first_primes, reminders.data(), config.primes.size());
  ChineseSet optimized(
      static_cast<sieve_t>(config.primes.size()),
      static_cast<sieve_t>(config.interval_size),
      static_cast<sieve_t>(result.survivors),
      remainder.mpz_target);
  optimized.save(opts->get_ctr_file().c_str());

  const double safe_average =
      std::max(1e-12, optimized.avg_candidates);
  const double q = -std::expm1(-merit / safe_average);
  const bool comparable_source =
      source.get() != NULL &&
      source->n_primes == optimized.n_primes &&
      source->size == optimized.size;
  const double reference_survivors = comparable_source
      ? static_cast<double>(source->n_candidates)
      : safe_average;
  const double quality_multiplier =
      std::exp(
          (reference_survivors -
           static_cast<double>(result.survivors)) *
          -std::log1p(-q));
  const double reduction = reference_survivors > 0.0
      ? (1.0 -
         static_cast<double>(result.survivors) /
             reference_survivors) *
            100.0
      : 0.0;

  out << std::fixed << std::setprecision(3)
      << "CRT optimizer complete:"
      << " output=" << opts->get_ctr_file()
      << " primes=" << config.primes.size()
      << " interval=" << config.interval_size
      << " reference_survivors=" << reference_survivors
      << " survivors=" << result.survivors
      << " reduction=" << reduction << "%"
      << " model_quality_x=" << quality_multiplier
      << " restarts=" << config.restarts
      << " kicks=" << config.kicks
      << " threads=" << config.threads
      << " evaluated_residues=" << result.evaluated_residues
      << " accepted_moves=" << result.accepted_moves
      << " seconds=" << result.elapsed_seconds << '\n';
}

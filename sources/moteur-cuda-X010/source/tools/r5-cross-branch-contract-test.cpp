#include <gmp.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "../src/ChineseSet.h"
#include "../src/GapCandidate.h"
#include "../src/PoWCore/src/PoWProcessor.h"
#include "../src/Prp/Avx512Fermat.h"
#include "../src/ResultJournal.h"

/* Expose only the production scheduler entry and its queue to this test. */
#define private public
#include "../src/ChineseSieve.h"
#undef private

namespace {

void require(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error(message);
}

void write_crt(const std::string &path,
               const std::string &prime_count,
               const std::string &offset) {
  std::ofstream output(path.c_str(),
                       std::ios::out | std::ios::binary | std::ios::trunc);
  require(output.good(), "cannot create CRT boundary fixture");
  output << "|== ChineseSet ==|\n"
         << "n_primes: " << prime_count << "\n"
         << "size: 1\n"
         << "n_candidates: 0\n"
         << "offset: " << offset << "\n";
  require(output.good(), "cannot write CRT boundary fixture");
}

void require_runtime_rejects(const std::string &path,
                             const std::string &label) {
  bool rejected = false;
  try {
    ChineseSet invalid(path.c_str());
  } catch (const std::runtime_error &) {
    rejected = true;
  }
  require(rejected, label + " CRT unexpectedly reached runtime allocation");
}

class NullProcessor : public PoWProcessor {
 public:
  bool process(PoW *) override { return false; }
};

enum WalkMode {
  kAscendingDelta,
  kDescendingFallback,
  kWideShiftFallback
};

struct WalkScenario {
  WalkMode mode;
  std::uint16_t shift;
  std::vector<std::uint32_t> offsets;
  GapCandidate *gap;
  mpz_t expected_base;
  std::size_t calls;
  bool done;
  std::string error;
  std::mutex mutex;
  std::condition_variable condition;

  WalkScenario(WalkMode selected_mode,
               std::uint16_t selected_shift,
               const std::vector<std::uint32_t> &selected_offsets)
      : mode(selected_mode),
        shift(selected_shift),
        offsets(selected_offsets),
        gap(NULL),
        calls(0u),
        done(false) {
    mpz_init(expected_base);
  }

  ~WalkScenario() { mpz_clear(expected_base); }
};

WalkScenario *active_scenario = NULL;

void mutate_gap_base(WalkScenario *scenario,
                     std::size_t transition,
                     bool update_oracle_base) {
  mpz_t mutation;
  mpz_init_set_ui(mutation, static_cast<unsigned long>(transition + 3u));
  mpz_mul_2exp(mutation, mutation,
               static_cast<mp_bitcnt_t>(160u + transition * 29u));
  mpz_add(scenario->gap->mpz_gap_start,
          scenario->gap->mpz_gap_start, mutation);
  if (update_oracle_base)
    mpz_add(scenario->expected_base,
            scenario->expected_base, mutation);
  mpz_clear(mutation);
}

bool capture_batch(const mpz_srcptr modulus[8],
                   std::uint8_t *probable_prime_mask) {
  WalkScenario *scenario = active_scenario;
  if (scenario == NULL || probable_prime_mask == NULL)
    return false;

  std::lock_guard<std::mutex> lock(scenario->mutex);
  const std::size_t call = scenario->calls;
  if (call >= scenario->offsets.size()) {
    scenario->error = "production scheduler emitted an extra batch";
    scenario->done = true;
    scenario->condition.notify_all();
    *probable_prime_mask = 0xffu;
    return true;
  }

  mpz_t expected;
  mpz_init_set(expected, scenario->expected_base);
  mpz_add_ui(expected, expected, scenario->offsets[call]);
  for (unsigned lane = 0u; lane < 8u; ++lane) {
    if (mpz_cmp(modulus[lane], expected) != 0 && scenario->error.empty())
      scenario->error = "delta-walk value differs from direct GMP oracle";
  }
  mpz_clear(expected);

  if (call + 1u < scenario->offsets.size()) {
    if (scenario->mode == kAscendingDelta && call == 0u) {
      /* A true delta walk must ignore this later base mutation. */
      mutate_gap_base(scenario, call, false);
    } else if (scenario->mode == kDescendingFallback && call == 0u) {
      /* The descending edge must force reconstruction from the new base. */
      mutate_gap_base(scenario, call, true);
    } else if (scenario->mode == kDescendingFallback && call == 1u) {
      /* After reconstruction, the following ascending edge resumes delta. */
      mutate_gap_base(scenario, call, false);
    } else if (scenario->mode == kWideShiftFallback) {
      /* Every >512 transition must reconstruct from the current base. */
      mutate_gap_base(scenario, call, true);
    }
  }

  ++scenario->calls;
  const bool last = scenario->calls == scenario->offsets.size();
  *probable_prime_mask = last ? 0x01u : 0x00u;
  if (last || !scenario->error.empty()) {
    scenario->done = true;
    scenario->condition.notify_all();
  }
  return true;
}

void run_walk_scenario(WalkMode mode,
                       std::uint16_t shift,
                       const std::vector<std::uint32_t> &offsets) {
  require(offsets.size() >= 3u, "walk fixture is too small");
  ChineseSieve::reset();

  ChineseSet cset(1u, 64u, 32u, "0");
  NullProcessor processor;
  ChineseSieve sieve(&processor, 2u, &cset, shift, false);

  mpz_t base;
  mpz_init_set_ui(base, 1u);
  mpz_mul_2exp(base, base,
               static_cast<mp_bitcnt_t>(255u + shift));
  mpz_add_ui(base, base, 0x13579u);

  WalkScenario scenario(mode, shift, offsets);
  mpz_set(scenario.expected_base, base);
  std::vector<std::uint32_t> owned_offsets(offsets);
  scenario.gap = new GapCandidate(
      7u, UINT64_C(1) << 48, base, std::move(owned_offsets),
      (std::numeric_limits<std::uint32_t>::max)(),
      static_cast<double>(offsets.size()), 22.0, 22.0);
  mpz_clear(base);

  pthread_mutex_lock(&ChineseSieve::mutex);
  ChineseSieve::gaps.insert(scenario.gap);
  pthread_mutex_unlock(&ChineseSieve::mutex);

  active_scenario = &scenario;
  std::string worker_error;
  std::thread worker([&]() {
    try {
      sieve.run_fermat_avx512();
    } catch (const std::exception &exception) {
      std::lock_guard<std::mutex> lock(scenario.mutex);
      worker_error = exception.what();
      scenario.done = true;
      scenario.condition.notify_all();
    }
  });

  bool completed = false;
  {
    std::unique_lock<std::mutex> lock(scenario.mutex);
    completed = scenario.condition.wait_for(
        lock, std::chrono::seconds(10), [&]() { return scenario.done; });
  }
  sieve.stop();
  worker.join();
  active_scenario = NULL;

  require(completed, "production delta-walk scenario timed out");
  require(worker_error.empty(), "production worker failed: " + worker_error);
  require(scenario.error.empty(), scenario.error);
  require(scenario.calls == offsets.size(),
          "production scheduler did not consume every offset exactly once");
  require(sieve.get_processed_intervals() == 1u,
          "production scheduler did not terminate exactly one interval");
  require(sieve.get_primality_tests() == offsets.size(),
          "production scheduler PRP count differs from offset count");
  require(ChineseSieve::gaplist_size() == 0u,
          "production scheduler left an in-flight interval");
}

void verify_identity_and_runtime_boundaries(const std::string &directory) {
  const std::string p1000 = directory + "/crt-n1000.txt";
  const std::string p1001 = directory + "/crt-n1001.txt";
  const std::string pmax = directory + "/crt-nmax.txt";
  const std::string journal = directory + "/crt-nmax-journal.jsonl";
  std::remove(journal.c_str());

  write_crt(p1000, "1000", "00042");
  write_crt(p1001, "1001", "00042");
  write_crt(pmax, "18446744073709551615", "00042");

  const CrtGeometryIdentity identity1000 =
      load_crt_geometry_identity(p1000);
  const CrtGeometryIdentity identity1001 =
      load_crt_geometry_identity(p1001);
  const CrtGeometryIdentity identity_max =
      load_crt_geometry_identity(pmax);
  require(identity1000.n_primes == 1000u && identity1000.valid(),
          "identity rejected the legacy table boundary");
  require(identity1001.n_primes == 1001u && identity1001.valid(),
          "identity retained the arbitrary 1000 provenance ceiling");
  require(identity_max.n_primes ==
              (std::numeric_limits<std::uint64_t>::max)() &&
              identity_max.valid(),
          "identity failed to parse the complete uint64 provenance domain");

  {
    ChineseSet accepted(p1000.c_str());
    require(accepted.n_primes == 1000u,
            "runtime rejected its exact fixed-prime-table boundary");
  }
  require_runtime_rejects(p1001, "n_primes=1001");
  require_runtime_rejects(pmax, "n_primes=UINT64_MAX");

#ifdef _WIN32
  _putenv_s("GAPMINER_RESULT_JOURNAL", journal.c_str());
#else
  setenv("GAPMINER_RESULT_JOURNAL", journal.c_str(), 1);
#endif
  MiningRunIdentity run;
  run.mode = "GPU_CRT";
  run.shift = 512u;
  run.crt_geometry = identity_max;
  require(ResultJournal::instance().bind_run_identity(run),
          "journal rejected allocation-free uint64 CRT provenance");

  std::ifstream input(journal.c_str(), std::ios::in | std::ios::binary);
  require(input.good(), "journal did not publish the high-count identity");
  std::string line;
  require(static_cast<bool>(std::getline(input, line)),
          "journal high-count identity record is empty");
  require(line.find("\"n_primes\":18446744073709551615") !=
              std::string::npos &&
              line.find(identity_max.content_sha256) != std::string::npos &&
              line.find(identity_max.offset_sha256) != std::string::npos,
          "journal truncated or detached the high-count CRT identity");
}

}  // namespace

namespace gapcoin {
namespace prp {

bool avx512_fermat_batch8(
    const mpz_srcptr modulus[AVX512_FERMAT_LANES],
    std::uint8_t *probable_prime_mask) {
  return capture_batch(modulus, probable_prime_mask);
}

bool avx512_euler_batch8(
    const mpz_srcptr modulus[AVX512_FERMAT_LANES],
    std::uint8_t *probable_prime_mask) {
  return capture_batch(modulus, probable_prime_mask);
}

bool avx512_fermat_batch8_clang(
    const mpz_srcptr modulus[AVX512_FERMAT_LANES],
    std::uint8_t *probable_prime_mask) {
  return capture_batch(modulus, probable_prime_mask);
}

bool avx512_euler_batch8_clang(
    const mpz_srcptr modulus[AVX512_FERMAT_LANES],
    std::uint8_t *probable_prime_mask) {
  return capture_batch(modulus, probable_prime_mask);
}

bool avx512_fermat_batch8_clang_column(
    const mpz_srcptr modulus[AVX512_FERMAT_LANES],
    std::uint8_t *probable_prime_mask) {
  return capture_batch(modulus, probable_prime_mask);
}

bool avx512_euler_batch8_clang_column(
    const mpz_srcptr modulus[AVX512_FERMAT_LANES],
    std::uint8_t *probable_prime_mask) {
  return capture_batch(modulus, probable_prime_mask);
}

bool avx512_fermat_batch8_intel_ams30(
    const mpz_srcptr modulus[AVX512_FERMAT_LANES],
    std::uint8_t *probable_prime_mask) {
  return capture_batch(modulus, probable_prime_mask);
}

bool avx512_fermat_batch16(
    const mpz_srcptr[AVX512_FERMAT_PAIRED_LANES], std::uint16_t *) {
  return false;
}

bool avx512_fermat_batch16_clang(
    const mpz_srcptr[AVX512_FERMAT_PAIRED_LANES], std::uint16_t *) {
  return false;
}

}  // namespace prp
}  // namespace gapcoin

int main(int argc, char **argv) {
  try {
    require(argc == 2, "usage: r5-cross-branch-contract-test ARTIFACT_DIR");
    verify_identity_and_runtime_boundaries(argv[1]);
    run_walk_scenario(kAscendingDelta, 512u,
                      {1u, 3u, 19u, UINT32_C(4294967295)});
    run_walk_scenario(kDescendingFallback, 512u,
                      {41u, 5u, 17u, 31u});
    run_walk_scenario(kWideShiftFallback, 513u,
                      {1u, 3u, UINT32_C(4294967293)});
    run_walk_scenario(kWideShiftFallback, 1024u,
                      {1u, 127u, UINT32_C(4294967295)});
    std::cout
        << "R5 cross-branch contract PASS: actual production scheduler, "
        << "14 exact GMP lane values, ascending delta reuse, descending "
        << "fallback+resume, shift 513/1024 direct fallback; identity/journal "
        << "accept uint64 provenance while runtime safely rejects >1000 "
        << "fixed-table geometries\n";
    return EXIT_SUCCESS;
  } catch (const std::exception &exception) {
    std::cerr << "R5 cross-branch contract FAIL: "
              << exception.what() << '\n';
    return EXIT_FAILURE;
  }
}

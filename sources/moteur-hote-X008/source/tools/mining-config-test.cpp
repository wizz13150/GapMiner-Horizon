#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/MiningConfig.h"
#include "../src/Opts.h"
#include "../src/Prp/CpuFeatures.h"
#include "../src/ScientificSearchTarget.h"

namespace {

MiningConfig resolve(std::vector<std::string> values) {
  std::vector<char *> argv;
  for (size_t i = 0; i < values.size(); ++i)
    argv.push_back(&values[i][0]);
  Opts::only_instance = NULL;
  Opts *opts =
      Opts::get_instance(static_cast<int>(argv.size()), argv.data());
  return MiningConfig::resolve(opts, "bin/gapminer.exe");
}

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

}  // namespace

int main() {
  try {
    const bool ifma =
        gapcoin::prp::avx512_ifma_runtime_supported();
    MiningConfig automatic =
        resolve({"gapminer", "--mode", "cpu", "--lowering", "crt", "--shift", "512"});
    require(automatic.mode == MiningMode::CPU && automatic.uses_crt(),
            "CPU CRT lowering was not selected");
    require(automatic.crt_file.find("512s") != std::string::npos,
            "automatic CRT selection did not choose shift 512");
    require(automatic.crt_file.find("verified") != std::string::npos,
            "automatic CRT selection admitted an unverified geometry");
    require(automatic.threads >= 2, "automatic thread count is invalid");
    require(automatic.fermat_threads > 0 &&
                automatic.fermat_threads < automatic.threads,
            "automatic CRT worker split is invalid");
    require(automatic.crt_queue == 10000,
            "automatic queue seed is not 10000");
    require(automatic.autotune && automatic.autotune_seconds == 3,
            "automatic one-time tuning budget is not three seconds");
    require(automatic.fermat_backend ==
                (ifma ? "avx512-ifma" : "openssl") &&
                !automatic.fermat_backend_override,
            "shift-512 auto backend does not match CPU features");
    require(automatic.prp_filter == "fermat" &&
                !automatic.prp_filter_override,
            "automatic PRP filter is not the measured Fermat default");
    require(automatic.sieve_primes == 98304u,
            "shift-512 sieve-depth seed does not match backend");
    require(!automatic.crt_topk &&
                !automatic.crt_queue_policy_override,
            "automatic CRT queue policy is not lossless blocking");
    require(automatic.crt_stateful_events &&
                !automatic.crt_events_override,
            "automatic CRT event scheduler is not stateful");
    require(automatic.crt_batch_rows == (ifma ? 256u : 64u) &&
                !automatic.crt_batch_rows_override,
            "automatic CRT batch seed does not match backend");
    require(automatic.crt_event_threshold == (ifma ? 16u : 32u) &&
                !automatic.crt_event_threshold_override,
            "automatic CRT event-threshold seed does not match backend");
    require(!automatic.scientific_search_target_override &&
                automatic.scientific_search_target_q48 == 0u,
            "missing --search-merit did not preserve network inheritance");

    MiningConfig scientific_override =
        resolve({"gapminer", "--mode", "cpu", "--lowering", "crt",
                 "--shift", "512", "--search-merit", "30.125"});
    require(scientific_override.scientific_search_target_override &&
                scientific_override.scientific_search_target_q48 ==
                    UINT64_C(30) * gapminer::search_target::kQ48One +
                    gapminer::search_target::kQ48One / 8u,
            "exact scientific search target was not preserved");
    require(scientific_override.crt_file == automatic.crt_file,
            "scientific target changed CRT geometry selection");

    MiningConfig low_shift_auto =
        resolve({"gapminer", "--mode", "cpu", "--lowering", "auto", "--shift", "64"});
    require(low_shift_auto.mode == MiningMode::CPU && !low_shift_auto.uses_crt(),
            "automatic lowering should retain direct search below shift 129");
    require(low_shift_auto.sieve_primes == 900000u,
            "direct shift-64 sieve seed changed unexpectedly");

    MiningConfig high_shift_direct =
        resolve({"gapminer", "--mode", "cpu", "--lowering", "direct", "--shift", "1024"});
    require(!high_shift_direct.uses_crt() &&
                high_shift_direct.fermat_backend == "gmp",
            "explicit direct lowering was not retained at shift 1024");

    if (ifma) {
      MiningConfig ifma_override =
          resolve({"gapminer", "--mode", "cpu", "--lowering", "crt", "--shift", "512",
                   "--crt", "crt/crt-22m-512s-761-verified.txt",
                   "--fermat-backend", "avx512-ifma"});
      require(ifma_override.fermat_backend == "avx512-ifma" &&
                  ifma_override.fermat_backend_override,
              "explicit IFMA backend override was not preserved");
    }

    MiningConfig gmp_override =
        resolve({"gapminer", "--mode", "cpu", "--lowering", "crt", "--shift", "512",
                 "--crt", "crt/crt-22m-512s-761-verified.txt",
                 "--fermat-backend", "gmp"});
    require(gmp_override.fermat_backend == "gmp" &&
                gmp_override.fermat_backend_override,
            "explicit GMP backend override was not preserved");
    require(gmp_override.sieve_primes == 512000,
            "GMP override did not retain the GMP sieve-depth seed");

    MiningConfig fermat_override =
        resolve({"gapminer", "--mode", "cpu", "--lowering", "crt", "--shift", "512",
                 "--crt", "crt/crt-22m-512s-761-verified.txt",
                 "--prp-filter", "fermat"});
    require(fermat_override.prp_filter == "fermat" &&
                fermat_override.prp_filter_override,
            "explicit legacy Fermat filter override was not preserved");

    MiningConfig tuning_override =
        resolve({"gapminer", "--mode", "cpu", "--lowering", "crt", "--shift", "512",
                 "--crt", "crt/crt-22m-512s-761-verified.txt",
                 "--autotune-seconds", "7"});
    require(tuning_override.autotune_seconds == 7,
            "autotune duration override was not preserved");

    MiningConfig plain =
        resolve({"gapminer", "--mode", "cpu", "--lowering", "direct", "--shift", "512"});
    require(plain.mode == MiningMode::CPU && !plain.uses_crt(),
            "plain CPU mode unexpectedly enabled CRT");

    MiningConfig legacy_overrides = resolve(
        {"gapminer", "--mode", "cpu", "--lowering", "crt", "--shift", "512",
         "--crt", "crt/crt-22m-512s.txt",
         "--threads", "6", "--fermat-threads", "4",
         "--sieve-primes", "64000", "--crt-queue", "12345",
         "--crt-queue-policy", "blocking",
         "--crt-events", "stateless",
         "--crt-batch-rows", "128",
         "--crt-event-threshold", "16"});
    require(legacy_overrides.threads == 6 &&
                legacy_overrides.fermat_threads == 4 &&
                legacy_overrides.sieve_primes == 64000 &&
                legacy_overrides.crt_queue == 12345 &&
                !legacy_overrides.crt_topk &&
                !legacy_overrides.crt_stateful_events &&
                legacy_overrides.crt_batch_rows == 128 &&
                legacy_overrides.crt_event_threshold == 16,
            "an expert override was not preserved");
    require(legacy_overrides.threads_override &&
                legacy_overrides.fermat_threads_override &&
                legacy_overrides.sieve_primes_override &&
                legacy_overrides.crt_queue_override &&
                legacy_overrides.crt_queue_policy_override &&
                legacy_overrides.crt_events_override &&
                legacy_overrides.crt_batch_rows_override &&
                legacy_overrides.crt_event_threshold_override &&
                legacy_overrides.crt_file_override,
            "an expert override lost its source marker");

    bool rejected_conflict = false;
    try {
      (void) resolve(
          {"gapminer", "--mode", "cpu", "--lowering", "direct", "--shift", "512",
           "--crt", "crt/crt-22m-512s.txt"});
    } catch (const std::exception &) {
      rejected_conflict = true;
    }
    require(rejected_conflict,
            "direct lowering plus --crt conflict should be explicit");

    bool rejected_higher_shift_crt = false;
    try {
      (void) resolve(
          {"gapminer", "--mode", "cpu", "--lowering", "crt", "--shift", "64",
           "--crt", "crt/crt-22m-512s-761-verified.txt"});
    } catch (const std::exception &) {
      rejected_higher_shift_crt = true;
    }
    require(rejected_higher_shift_crt,
            "a shift-512 CRT file was accepted for shift 64");

    bool rejected_invalid_lowering = false;
    try {
      (void) resolve(
          {"gapminer", "--mode", "cpu", "--lowering", "maybe", "--shift", "512"});
    } catch (const std::exception &) {
      rejected_invalid_lowering = true;
    }
    require(rejected_invalid_lowering,
            "an invalid lowering value was accepted");

    bool rejected_lossy_topk = false;
    try {
      (void) resolve(
          {"gapminer", "--mode", "cpu", "--lowering", "crt", "--shift", "512",
           "--crt", "crt/crt-22m-512s-761-verified.txt",
           "--crt-queue-policy", "topk"});
    } catch (const std::exception &) {
      rejected_lossy_topk = true;
    }
    require(rejected_lossy_topk,
            "lossy Top-K queue policy was accepted by the mining path");

    bool rejected_invalid_search_merit = false;
    try {
      (void) resolve(
          {"gapminer", "--mode", "cpu", "--lowering", "crt",
           "--shift", "512", "--search-merit", "3e1"});
    } catch (const std::exception &) {
      rejected_invalid_search_merit = true;
    }
    require(rejected_invalid_search_merit,
            "non-decimal scientific search target was accepted");

    bool rejected_overflow_search_merit = false;
    try {
      (void) resolve(
          {"gapminer", "--mode", "cpu", "--lowering", "crt",
           "--shift", "512", "--search-merit", "65536"});
    } catch (const std::exception &) {
      rejected_overflow_search_merit = true;
    }
    require(rejected_overflow_search_merit,
            "overflowing scientific search target was accepted");

    std::cout << "mining-config tests: PASS\n";
    return EXIT_SUCCESS;
  } catch (const std::exception &error) {
    std::cerr << "mining-config tests: FAIL: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}

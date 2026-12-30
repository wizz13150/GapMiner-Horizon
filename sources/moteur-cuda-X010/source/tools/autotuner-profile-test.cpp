// SPDX-License-Identifier: GPL-3.0-or-later
#include "../src/CpuCrtAutotuner.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {

MiningConfig initial_config() {
  MiningConfig config = {};
  config.requested_mode = MiningMode::CPU_CRT;
  config.mode = MiningMode::CPU_CRT;
  config.shift = 129u;
  config.sieve_size = 33554432u;
  config.sieve_primes = 65536u;
  config.crt_queue = 10000u;
  config.crt_batch_rows = 64u;
  config.crt_event_threshold = 32u;
  config.crt_topk = true;
  config.crt_stateful_events = true;
  config.fermat_backend = "gmp";
  config.prp_filter = "euler";
  config.threads = 4u;
  config.fermat_threads = 2u;
  /*
   * This test validates backend selection and profile persistence, not the
   * quality of every tuning dimension. Lock unrelated dimensions so CI does
   * not spend tens of seconds repeating the full geometric search.
   */
  config.fermat_threads_override = true;
  config.sieve_primes_override = true;
  config.crt_queue_override = true;
  config.crt_batch_rows_override = true;
  config.crt_event_threshold_override = true;
  config.crt_file = "crt/crt-22m-128s-next.txt";
  config.autotune = true;
  /* Profile persistence test: keep screening short; confirmation still
     uses the autotuner's independent four-second minimum. */
  config.autotune_seconds = 1u;
  return config;
}

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

bool contains_backend(const std::string &path,
                      const std::string &backend) {
  std::ifstream file(path.c_str());
  std::ostringstream text;
  text << file.rdbuf();
  const std::string expected = "fermat_backend=" + backend;
  return text.str().find(expected) != std::string::npos;
}

}  // namespace

int main() {
  try {
    std::ostringstream log;
    MiningConfig first_config = initial_config();
    CpuCrtAutotuneReport first =
        CpuCrtAutotuner::tune(
            &first_config, "bin/autotuner-profile-test.exe",
            22.0, log);
    if (first.used_profile) {
      std::remove(first.profile_path.c_str());
      first_config = initial_config();
      first = CpuCrtAutotuner::tune(
          &first_config, "bin/autotuner-profile-test.exe",
          22.0, log);
    }

    require(!first.used_profile,
            "fresh calibration unexpectedly used a profile");
    require(first.samples >= 3u,
            "fresh calibration did not compare Fermat backends");
    require(contains_backend(
                first.profile_path,
                first_config.fermat_backend),
            "profile did not persist selected Fermat backend");

    MiningConfig loaded_config = initial_config();
    const CpuCrtAutotuneReport loaded =
        CpuCrtAutotuner::tune(
            &loaded_config, "bin/autotuner-profile-test.exe",
            22.0, log);
    require(loaded.used_profile,
            "second calibration did not reuse the profile");
    require(loaded_config.fermat_backend ==
                first_config.fermat_backend,
            "profile did not restore selected Fermat backend");
    require(loaded_config.fermat_threads ==
                first_config.fermat_threads &&
            loaded_config.sieve_primes ==
                first_config.sieve_primes &&
            loaded_config.crt_queue ==
                first_config.crt_queue &&
            loaded_config.crt_batch_rows ==
                first_config.crt_batch_rows &&
            loaded_config.crt_event_threshold ==
                first_config.crt_event_threshold,
            "profile did not restore selected tuning dimensions");

    std::remove(first.profile_path.c_str());
    std::cout
        << "CPU-CRT autotuner profile v16: PASS (backend="
        << first_config.fermat_backend
        << ", samples=" << first.samples << ")\n";
    return EXIT_SUCCESS;
  } catch (const std::exception &error) {
    std::cerr << "CPU-CRT autotuner profile v16: FAIL: "
              << error.what() << '\n';
    return EXIT_FAILURE;
  }
}

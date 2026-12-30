#ifndef __CPU_CRT_BENCHMARK_H__
#define __CPU_CRT_BENCHMARK_H__

#include <stdint.h>
#include <string>
#include "ChineseSieve.h"

struct CpuCrtBenchmarkConfig {
  uint16_t shift;
  std::string crt_file;
  uint64_t sieve_primes;
  unsigned fermat_threads;
  unsigned producer_threads;
  uint64_t queue_limit;
  uint32_t batch_rows;
  uint32_t event_threshold;
  unsigned seconds;
  double target_merit;
  bool combined_sieve;
  bool topk_queue;
  bool stateful_events;
  std::string fermat_backend;
  std::string prp_filter;
};

struct CpuCrtBenchmarkResult {
  double elapsed_seconds;
  double mining_pps;
  double current_mining_pps;
  uint64_t intervals;
  double intervals_per_second;
  uint64_t primality_tests;
  double primality_tests_per_second;
  uint64_t prime_free_intervals;
  uint64_t valid_gap_intervals;
  double observed_prime_free_per_second;
  double observed_valid_gaps_per_second;
  double expected_prime_free_intervals;
  double observed_to_expected;
  double observed_to_expected_std_error;
  double calibration_factor;
  uint64_t queue_size;
  CrtQueueStats queue_stats;
  double expected_work_percent;
  double expected_work_percent_per_second;
  double block_hazard_per_second;
  double calibrated_hazard_per_second;
  double block_probability_percent;
};

class CpuCrtBenchmark {
 public:
  static CpuCrtBenchmarkResult run(const CpuCrtBenchmarkConfig &config);
};

#endif

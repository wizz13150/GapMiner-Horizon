#include "CpuCrtBenchmark.h"

#include <atomic>
#include <chrono>
#include <cstring>
#include <memory>
#include <cmath>
#include <stdexcept>
#include <thread>
#include <vector>

#include "ChineseSet.h"
#include "ChineseSieve.h"
#include "PoWCore/src/PoWProcessor.h"
#include "utils.h"

namespace {

class NullProcessor : public PoWProcessor {
 public:
  bool process(PoW *) override { return false; }
};

void validate(const CpuCrtBenchmarkConfig &config) {
  if (config.shift < 14 || config.shift > 1024)
    throw std::runtime_error("benchmark shift is out of range");
  if (config.crt_file.empty())
    throw std::runtime_error("benchmark CRT file is empty");
  if (config.sieve_primes == 0 || config.fermat_threads == 0 ||
      config.producer_threads == 0 || config.seconds == 0 ||
      config.batch_rows < 8 || config.batch_rows > 1024 ||
      config.event_threshold < 1 || config.event_threshold > 1024)
    throw std::runtime_error("benchmark configuration contains zero");
  if (config.queue_limit < 64 || config.queue_limit > 1000000)
    throw std::runtime_error("benchmark queue is out of range");
  if (!std::isfinite(config.target_merit) || config.target_merit <= 0.0)
    throw std::runtime_error("benchmark target merit is invalid");
}

}  // namespace

CpuCrtBenchmarkResult CpuCrtBenchmark::run(
    const CpuCrtBenchmarkConfig &config) {
  validate(config);
  ChineseSieve::set_combined_sieve_enabled(config.combined_sieve);
  ChineseSieve::set_stateful_events_enabled(config.stateful_events);
  ChineseSieve::set_combined_batch_rows(config.batch_rows);
  ChineseSieve::set_combined_event_threshold_multiplier(
      config.event_threshold);
  ChineseSieve::set_two_stage_sieve(false, 32768u, 50u);
  ChineseSieve::set_compressed_cset_enabled(false);
  ChineseSieve::set_fermat_backend(config.fermat_backend);
  ChineseSieve::set_prp_filter(config.prp_filter);
  ChineseSieve::set_topk_queue_enabled(config.topk_queue);
  ChineseSieve::set_gap_queue_limit(config.queue_limit);
  ChineseSieve::reset();

  NullProcessor processor;
  std::vector<std::unique_ptr<ChineseSet>> sets;
  std::vector<std::unique_ptr<ChineseSieve>> producers;
  std::vector<std::unique_ptr<ChineseSieve>> consumers;

  for (unsigned i = 0; i < config.producer_threads; ++i) {
    sets.emplace_back(new ChineseSet(config.crt_file.c_str()));
    producers.emplace_back(
        new ChineseSieve(&processor, config.sieve_primes, sets.back().get(),
                         config.shift, true));
  }
  for (unsigned i = 0; i < config.fermat_threads; ++i) {
    sets.emplace_back(new ChineseSet(config.crt_file.c_str()));
    consumers.emplace_back(
        new ChineseSieve(&processor, config.sieve_primes, sets.back().get(),
                         config.shift, false));
  }

  uint8_t work_hash[SHA256_DIGEST_LENGTH] = {0};
  std::memcpy(ChineseSieve::hash_prev_block, work_hash,
              SHA256_DIGEST_LENGTH);

  mpz_t hash;
  mpz_init_set_ui(hash, 1u);
  mpz_mul_2exp(hash, hash, 255u);
  mpz_add_ui(hash, hash, 0x12345u);
  const uint64_t target =
      static_cast<uint64_t>(config.target_merit * TWO_POW48);

  std::vector<std::thread> fermat_workers;
  for (size_t i = 0; i < consumers.size(); ++i) {
    ChineseSieve *consumer = consumers[i].get();
    fermat_workers.push_back(
        std::thread([consumer]() { consumer->run_fermat(); }));
  }

  std::atomic<bool> keep_producing(true);
  std::atomic<uint64_t> next_job(1);
  std::vector<std::thread> sieve_workers;
  for (size_t i = 0; i < producers.size(); ++i) {
    ChineseSieve *producer = producers[i].get();
    sieve_workers.push_back(std::thread([&, producer]() {
      mpz_t job_hash;
      mpz_init(job_hash);
      while (keep_producing.load(std::memory_order_acquire)) {
        const uint64_t job =
            next_job.fetch_add(1, std::memory_order_relaxed);
        mpz_set(job_hash, hash);
        mpz_add_ui(job_hash, job_hash, static_cast<unsigned long>(job));
        PoW job_pow(job_hash, config.shift, NULL, target,
                    static_cast<uint32_t>(job));
        producer->run_sieve(&job_pow, work_hash);
      }
      mpz_clear(job_hash);
    }));
  }

  const std::chrono::steady_clock::time_point begin =
      std::chrono::steady_clock::now();
  std::this_thread::sleep_for(std::chrono::seconds(config.seconds));
  keep_producing.store(false, std::memory_order_release);
  for (size_t i = 0; i < producers.size(); ++i)
    producers[i]->stop();
  for (size_t i = 0; i < consumers.size(); ++i)
    consumers[i]->stop();
  for (size_t i = 0; i < sieve_workers.size(); ++i)
    sieve_workers[i].join();
  for (size_t i = 0; i < fermat_workers.size(); ++i)
    fermat_workers[i].join();
  const std::chrono::steady_clock::time_point end =
      std::chrono::steady_clock::now();

  CpuCrtBenchmarkResult result = {};
  for (size_t i = 0; i < consumers.size(); ++i) {
    result.intervals += consumers[i]->get_processed_intervals();
    result.primality_tests += consumers[i]->get_primality_tests();
    result.prime_free_intervals +=
        consumers[i]->get_prime_free_intervals();
    result.valid_gap_intervals +=
        consumers[i]->get_valid_gap_intervals();
    result.mining_pps += consumers[i]->avg_primes_per_sec();
    result.current_mining_pps += consumers[i]->primes_per_sec();
  }
  result.elapsed_seconds =
      std::chrono::duration<double>(end - begin).count();
  if (result.elapsed_seconds > 0.0) {
    result.intervals_per_second =
        result.intervals / result.elapsed_seconds;
    result.primality_tests_per_second =
        result.primality_tests / result.elapsed_seconds;
    result.observed_prime_free_per_second =
        result.prime_free_intervals / result.elapsed_seconds;
    result.observed_valid_gaps_per_second =
        result.valid_gap_intervals / result.elapsed_seconds;
  }
  result.queue_size = ChineseSieve::gaplist_size();
  result.queue_stats = ChineseSieve::get_queue_stats();
  result.expected_work_percent =
      ChineseSieve::total_expected_work_percent();
  result.expected_prime_free_intervals =
      result.expected_work_percent / 100.0;
  if (result.expected_prime_free_intervals > 0.0) {
    result.observed_to_expected =
        result.prime_free_intervals /
        result.expected_prime_free_intervals;
    result.observed_to_expected_std_error =
        std::sqrt(
            static_cast<double>(result.prime_free_intervals) + 0.5) /
        result.expected_prime_free_intervals;
  }
  // Gamma(4,4) shrinkage: neutral for short/rare-event samples, but lets
  // repeated observed empty intervals correct the absolute Poisson model.
  result.calibration_factor =
      (static_cast<double>(result.prime_free_intervals) + 4.0) /
      (result.expected_prime_free_intervals + 4.0);
  if (result.elapsed_seconds > 0.0) {
    result.expected_work_percent_per_second =
        result.expected_work_percent / result.elapsed_seconds;
    result.block_hazard_per_second =
        result.expected_work_percent_per_second / 100.0;
    result.calibrated_hazard_per_second =
        result.block_hazard_per_second *
        result.calibration_factor;
  }
  result.block_probability_percent =
      -std::expm1(-result.expected_work_percent / 100.0) * 100.0;

  ChineseSieve::reset();
  ChineseSieve::set_topk_queue_enabled(false);
  ChineseSieve::set_combined_sieve_enabled(true);
  ChineseSieve::set_stateful_events_enabled(true);
  ChineseSieve::set_combined_batch_rows(64u);
  ChineseSieve::set_combined_event_threshold_multiplier(32u);
  ChineseSieve::set_two_stage_sieve(false, 32768u, 50u);
  ChineseSieve::set_compressed_cset_enabled(false);
  mpz_clear(hash);
  return result;
}

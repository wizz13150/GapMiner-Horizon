#include <chrono>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

#include "../src/ChineseSet.h"
#include "../src/ChineseSieve.h"
#include "../src/Opts.h"
#include "../src/PoWCore/src/PoWProcessor.h"
#include "../src/Prp/CpuFeatures.h"
#include "../src/utils.h"

namespace {

const char *find_arg(int argc, char **argv, const char *name) {
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::strcmp(argv[i], name) == 0)
      return argv[i + 1];
  }
  return nullptr;
}

bool has_flag(int argc, char **argv, const char *name) {
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], name) == 0)
      return true;
  }
  return false;
}

double parse_double_arg(int argc, char **argv,
                        const char *name, double fallback) {
  const char *value = find_arg(argc, argv, name);
  return value ? std::strtod(value, nullptr) : fallback;
}

std::string hex_bytes(const std::vector<uint8_t> &bytes) {
  static const char digits[] = "0123456789abcdef";
  std::string out;
  out.reserve(bytes.size() * 2u);
  for (const uint8_t byte : bytes) {
    out.push_back(digits[byte >> 4u]);
    out.push_back(digits[byte & 0x0fu]);
  }
  return out;
}

std::string hex_little_endian_integer(const std::vector<uint8_t> &bytes) {
  static const char digits[] = "0123456789abcdef";
  std::string out;
  out.reserve(bytes.size() * 2u);
  for (std::vector<uint8_t>::const_reverse_iterator it = bytes.rbegin();
       it != bytes.rend(); ++it) {
    out.push_back(digits[*it >> 4u]);
    out.push_back(digits[*it & 0x0fu]);
  }
  return out;
}

std::string sha256_hex(const std::string &value) {
  unsigned char digest[SHA256_DIGEST_LENGTH] = {};
  SHA256(reinterpret_cast<const unsigned char *>(value.data()),
         value.size(), digest);
  std::vector<uint8_t> bytes(
      digest, digest + SHA256_DIGEST_LENGTH);
  return hex_bytes(bytes);
}

std::string json_escape(const std::string &value) {
  std::ostringstream out;
  for (const unsigned char c : value) {
    switch (c) {
      case '\\': out << "\\\\"; break;
      case '"': out << "\\\""; break;
      case '\n': out << "\\n"; break;
      case '\r': out << "\\r"; break;
      case '\t': out << "\\t"; break;
      default:
        if (c < 0x20u) {
          out << "\\u00" << std::hex << std::setw(2)
              << std::setfill('0') << static_cast<unsigned>(c)
              << std::dec << std::setfill(' ');
        } else {
          out << static_cast<char>(c);
        }
    }
  }
  return out.str();
}

class RecordingProcessor : public PoWProcessor {
 public:
  RecordingProcessor(std::string path, std::string campaign_id)
      : path_(std::move(path)), campaign_id_(std::move(campaign_id)) {}

  bool process(PoW *pow) override {
    try {
      std::vector<uint8_t> start;
      std::vector<uint8_t> end;
      if (pow == nullptr || !pow->get_gap(&start, &end))
        throw std::runtime_error("PoW result has no reproducible endpoints");

      mpz_t hash;
      mpz_t adder;
      mpz_init(hash);
      mpz_init(adder);
      pow->get_hash(hash);
      pow->get_adder(adder);
      char *hash_raw = mpz_get_str(nullptr, 16, hash);
      char *adder_raw = mpz_get_str(nullptr, 16, adder);
      if (hash_raw == nullptr || adder_raw == nullptr) {
        std::free(hash_raw);
        std::free(adder_raw);
        mpz_clear(hash);
        mpz_clear(adder);
        throw std::runtime_error("GMP failed to encode result identity");
      }
      const std::string hash_hex(hash_raw);
      const std::string adder_hex(adder_raw);
      std::free(hash_raw);
      std::free(adder_raw);
      mpz_clear(hash);
      mpz_clear(adder);

      // PoWCore's historical byte-vector API is little-endian.  Scientific
      // identity is a canonical minimal unsigned big-endian hexadecimal value.
      const std::string start_hex = hex_little_endian_integer(start);
      const std::string end_hex = hex_little_endian_integer(end);
      std::string relation_preimage("gapcoin/scientific/consecutive-gap/v0");
      relation_preimage.push_back('\0');
      relation_preimage += start_hex;
      relation_preimage.push_back('\0');
      relation_preimage += end_hex;
      const std::string relation_id = sha256_hex(relation_preimage);
      const uint64_t merit_q48 = pow->merit();
      const uint64_t gap = pow->gap_len();
      const int64_t observed_unix_ms =
          std::chrono::duration_cast<std::chrono::milliseconds>(
              std::chrono::system_clock::now().time_since_epoch()).count();

      std::ostringstream record;
      record << "{\"schema\":\"gapcoin-scientific-result-v0\","
             << "\"relation_id\":\"" << relation_id << "\","
             << "\"campaign_id\":\"" << json_escape(campaign_id_) << "\","
             << "\"observed_unix_ms\":" << observed_unix_ms << ','
             << "\"start_hex\":\"" << start_hex << "\","
             << "\"end_hex\":\"" << end_hex << "\","
             << "\"gap\":" << gap << ','
             << "\"merit_q48\":" << merit_q48 << ','
             << "\"target_q48\":" << pow->get_target() << ','
             << "\"shift\":" << pow->get_shift() << ','
             << "\"nonce\":" << pow->get_nonce() << ','
             << "\"hash_hex\":\"" << hash_hex << "\","
             << "\"adder_hex\":\"" << adder_hex << "\","
             << "\"verification_strength\":"
                "\"gmp-probable-prime-25-plus-nextprime\"}"
             << '\n';
      append_durable(record.str());
      const uint64_t count = results_.fetch_add(1u) + 1u;
      std::cout << "SCIENTIFIC_RESULT relation=" << relation_id
                << " merit=M" << std::fixed << std::setprecision(8)
                << static_cast<double>(merit_q48) / TWO_POW48
                << " gap=" << gap << " retained=" << path_
                << " count=" << count << std::endl;
    } catch (const std::exception &error) {
      failed_.store(true, std::memory_order_release);
      std::lock_guard<std::mutex> lock(error_mutex_);
      failure_ = error.what();
      std::cerr << "scientific result capture FAILED: "
                << failure_ << std::endl;
    }
    return false;
  }

  uint64_t results() const {
    return results_.load(std::memory_order_acquire);
  }

  bool failed() const {
    return failed_.load(std::memory_order_acquire);
  }

  std::string failure() const {
    std::lock_guard<std::mutex> lock(error_mutex_);
    return failure_;
  }

 private:
  void append_durable(const std::string &record) {
    std::lock_guard<std::mutex> lock(write_mutex_);
    FILE *file = std::fopen(path_.c_str(), "ab");
    if (file == nullptr)
      throw std::runtime_error("cannot open result journal: " + path_);
    bool ok = std::fwrite(record.data(), 1u, record.size(), file) ==
              record.size();
    ok = std::fflush(file) == 0 && ok;
#ifdef _WIN32
    ok = _commit(_fileno(file)) == 0 && ok;
#else
    ok = fsync(fileno(file)) == 0 && ok;
#endif
    ok = std::fclose(file) == 0 && ok;
    if (!ok)
      throw std::runtime_error("durable result-journal append failed: " + path_);
  }

  const std::string path_;
  const std::string campaign_id_;
  mutable std::mutex write_mutex_;
  mutable std::mutex error_mutex_;
  std::atomic<uint64_t> results_{0u};
  std::atomic<bool> failed_{false};
  std::string failure_;
};

}  // namespace

int main(int argc, char **argv) {
  if (has_flag(argc, argv, "--capture-selftest")) {
    const char *results_arg = find_arg(argc, argv, "--results");
    const std::string results_path =
        results_arg ? results_arg : "scientific-gap-results.jsonl";
    const char *campaign_arg = find_arg(argc, argv, "--campaign-id");
    const std::string campaign_id =
        campaign_arg ? campaign_arg : "capture-selftest";
    RecordingProcessor processor(results_path, campaign_id);

    mpz_t hash;
    mpz_t base;
    mpz_t start;
    mpz_t adder;
    mpz_init_set_ui(hash, 1u);
    mpz_mul_2exp(hash, hash, 255u);
    mpz_add_ui(hash, hash, 0x12345u);
    mpz_init(base);
    mpz_mul_2exp(base, hash, 14u);
    mpz_init(start);
    mpz_nextprime(start, base);
    mpz_init(adder);
    mpz_sub(adder, start, base);
    if (mpz_sizeinbase(adder, 2) > 14u) {
      std::cerr << "capture selftest could not construct a bounded adder\n";
      mpz_clear(hash);
      mpz_clear(base);
      mpz_clear(start);
      mpz_clear(adder);
      return 1;
    }
    PoW pow(hash, 14u, adder, 0u, 0x5eedu);
    processor.process(&pow);
    mpz_clear(hash);
    mpz_clear(base);
    mpz_clear(start);
    mpz_clear(adder);
    if (processor.failed() || processor.results() != 1u) {
      std::cerr << "capture selftest failed: " << processor.failure() << '\n';
      return 1;
    }
    std::cout << "scientific capture selftest PASS\n";
    return 0;
  }

  Opts *opts = Opts::get_instance(argc, argv);
  if (!opts->has_shift() || !opts->has_cset()) {
    std::cerr << "usage: cpu-crt-bench --shift N --crt FILE "
                 "[--sieve-primes N] [--fermat-threads N] "
                 "[--producer-threads N] [--queue-limit N] [--seconds N] "
                 "[--target-merit M] [--crt-sieve scalar|combined] "
                 "[--crt-queue-policy legacy|blocking|topk] "
                 "[--fermat-backend auto|gmp|openssl|openssl-word|avx512-ifma] "
                 "[--prp-filter auto|euler|fermat] "
                 "[--crt-events stateless|stateful] "
                 "[--crt-batch-rows N] "
                 "[--crt-event-threshold N] "
                 "[--crt-prefilter-primes N --crt-keep-percent N] "
                 "[--crt-packed-domain full|cset] "
                 "[--results FILE] [--campaign-id ID] "
                 "[--stop-after-results N] "
                 "[--capture-selftest] "
                 "[--live-stats]\n";
    return 2;
  }

  const unsigned shift =
      static_cast<unsigned>(std::strtoul(opts->get_shift().c_str(), nullptr, 10));
  const uint64_t sieve_primes =
      opts->has_primes()
          ? std::strtoull(opts->get_primes().c_str(), nullptr, 10)
          : 32000u;
  const unsigned fermat_threads =
      opts->has_fermat_threads()
          ? static_cast<unsigned>(
                std::strtoul(opts->get_fermat_threads().c_str(), nullptr, 10))
          : 1u;
  const char *producer_threads_arg =
      find_arg(argc, argv, "--producer-threads");
  const unsigned producer_threads =
      producer_threads_arg
          ? static_cast<unsigned>(
                std::strtoul(producer_threads_arg, nullptr, 10))
          : 1u;
  const char *seconds_arg = find_arg(argc, argv, "--seconds");
  const unsigned seconds =
      seconds_arg
          ? static_cast<unsigned>(std::strtoul(seconds_arg, nullptr, 10))
          : 10u;
  const char *stop_after_arg = find_arg(argc, argv, "--stop-after-results");
  const uint64_t stop_after_results =
      stop_after_arg ? std::strtoull(stop_after_arg, nullptr, 10) : 0u;
  const char *results_arg = find_arg(argc, argv, "--results");
  const std::string results_path =
      results_arg ? results_arg : "scientific-gap-results.jsonl";
  const char *campaign_arg = find_arg(argc, argv, "--campaign-id");
  const std::string campaign_id =
      campaign_arg ? campaign_arg : "unsealed-benchmark";
  const double target_merit =
      parse_double_arg(argc, argv, "--target-merit", 20.0);
  const char *crt_sieve_arg = find_arg(argc, argv, "--crt-sieve");
  const std::string crt_sieve =
      crt_sieve_arg ? crt_sieve_arg : "combined";
  if (crt_sieve != "scalar" && crt_sieve != "combined") {
    std::cerr << "invalid --crt-sieve (expected scalar or combined)\n";
    return 2;
  }
  ChineseSieve::set_combined_sieve_enabled(crt_sieve == "combined");
  const char *queue_policy_arg =
      find_arg(argc, argv, "--crt-queue-policy");
  const std::string queue_policy =
      queue_policy_arg ? queue_policy_arg : "blocking";
  if (queue_policy != "legacy" &&
      queue_policy != "blocking" && queue_policy != "topk") {
    std::cerr << "invalid --crt-queue-policy "
                 "(expected legacy, blocking, or topk)\n";
    return 2;
  }
  ChineseSieve::set_topk_queue_enabled(queue_policy == "topk");
  ChineseSieve::set_legacy_candidate_order_enabled(
      queue_policy == "legacy");
  const char *events_arg = find_arg(argc, argv, "--crt-events");
  const std::string events =
      events_arg ? events_arg : "stateful";
  if (events != "stateless" && events != "stateful") {
    std::cerr << "invalid --crt-events "
                 "(expected stateless or stateful)\n";
    return 2;
  }
  ChineseSieve::set_stateful_events_enabled(events == "stateful");
  const char *fermat_backend_arg =
      find_arg(argc, argv, "--fermat-backend");
  std::string fermat_backend =
      fermat_backend_arg ? fermat_backend_arg : "auto";
  if (fermat_backend == "auto") {
    if (gapcoin::prp::avx512_ifma_runtime_supported())
      fermat_backend = "avx512-ifma";
    else if (shift < 256u)
      fermat_backend = "gmp";
    else if (shift < 768u)
      fermat_backend = "openssl";
    else
      fermat_backend = "openssl-word";
  }
  if (fermat_backend != "gmp" &&
      fermat_backend != "openssl" &&
      fermat_backend != "openssl-word" &&
      fermat_backend != "avx512-ifma") {
    std::cerr << "invalid --fermat-backend "
                 "(expected auto, gmp, openssl, openssl-word, "
                 "or avx512-ifma)\n";
    return 2;
  }
  ChineseSieve::set_fermat_backend(fermat_backend);
  const char *prp_filter_arg = find_arg(argc, argv, "--prp-filter");
  std::string prp_filter =
      prp_filter_arg ? prp_filter_arg : "auto";
  if (prp_filter == "auto")
    prp_filter = "fermat";
  if (prp_filter != "euler" && prp_filter != "fermat") {
    std::cerr << "invalid --prp-filter "
                 "(expected auto, euler, or fermat)\n";
    return 2;
  }
  ChineseSieve::set_prp_filter(prp_filter);
  const char *batch_rows_arg = find_arg(argc, argv, "--crt-batch-rows");
  const uint32_t batch_rows =
      batch_rows_arg
          ? static_cast<uint32_t>(
                std::strtoul(batch_rows_arg, nullptr, 10))
          : 64u;
  ChineseSieve::set_combined_batch_rows(batch_rows);
  const char *event_threshold_arg =
      find_arg(argc, argv, "--crt-event-threshold");
  const uint32_t event_threshold =
      event_threshold_arg
          ? static_cast<uint32_t>(
                std::strtoul(event_threshold_arg, nullptr, 10))
          : 32u;
  ChineseSieve::set_combined_event_threshold_multiplier(
      event_threshold);
  const char *prefilter_primes_arg =
      find_arg(argc, argv, "--crt-prefilter-primes");
  const uint32_t prefilter_primes =
      prefilter_primes_arg
          ? static_cast<uint32_t>(
                std::strtoul(prefilter_primes_arg, nullptr, 10))
          : 0u;
  const char *keep_percent_arg =
      find_arg(argc, argv, "--crt-keep-percent");
  const uint32_t keep_percent =
      keep_percent_arg
          ? static_cast<uint32_t>(
                std::strtoul(keep_percent_arg, nullptr, 10))
          : 50u;
  const bool two_stage = prefilter_primes > 0u;
  ChineseSieve::set_two_stage_sieve(
      two_stage, prefilter_primes, keep_percent);
  const char *packed_domain_arg =
      find_arg(argc, argv, "--crt-packed-domain");
  const std::string packed_domain =
      packed_domain_arg ? packed_domain_arg : "full";
  if (packed_domain != "full" && packed_domain != "cset") {
    std::cerr << "invalid --crt-packed-domain "
                 "(expected full or cset)\n";
    return 2;
  }
  if (packed_domain == "cset" && two_stage) {
    std::cerr << "--crt-packed-domain cset cannot be combined with "
                 "the experimental two-stage sieve\n";
    return 2;
  }
  ChineseSieve::set_compressed_cset_enabled(
      packed_domain == "cset");
  const bool live_stats = has_flag(argc, argv, "--live-stats");
  if (shift < 14 || shift > 1024 || fermat_threads == 0 ||
      producer_threads == 0 ||
      !std::isfinite(target_merit) || target_merit <= 0.0) {
    std::cerr << "invalid benchmark parameters\n";
    return 2;
  }
  const char *queue_limit_arg = find_arg(argc, argv, "--queue-limit");
  const uint64_t queue_limit =
      queue_limit_arg ? std::strtoull(queue_limit_arg, nullptr, 10) : 10000u;
  ChineseSieve::set_gap_queue_limit(queue_limit);

  RecordingProcessor processor(results_path, campaign_id);
  std::vector<std::unique_ptr<ChineseSet>> sets;
  std::vector<std::unique_ptr<ChineseSieve>> producers;
  std::vector<std::unique_ptr<ChineseSieve>> consumers;

  for (unsigned i = 0; i < producer_threads; ++i) {
    sets.emplace_back(new ChineseSet(opts->get_cset().c_str()));
    producers.emplace_back(
        new ChineseSieve(&processor, sieve_primes, sets.back().get(),
                         static_cast<uint16_t>(shift), true));
  }

  for (unsigned i = 0; i < fermat_threads; ++i) {
    sets.emplace_back(new ChineseSet(opts->get_cset().c_str()));
    consumers.emplace_back(
        new ChineseSieve(&processor, sieve_primes, sets.back().get(),
                         static_cast<uint16_t>(shift), false));
  }

  ChineseSieve::reset();
  uint8_t work_hash[SHA256_DIGEST_LENGTH] = {0};
  std::memcpy(ChineseSieve::hash_prev_block, work_hash,
              SHA256_DIGEST_LENGTH);

  mpz_t hash;
  mpz_init_set_ui(hash, 1u);
  mpz_mul_2exp(hash, hash, 255u);
  mpz_add_ui(hash, hash, 0x12345u);
  const uint64_t target =
      static_cast<uint64_t>(target_merit * TWO_POW48);

  std::vector<std::thread> fermat_workers;
  for (auto &consumer : consumers) {
    fermat_workers.emplace_back([&consumer]() { consumer->run_fermat(); });
  }
  std::atomic<bool> keep_producing(true);
  std::atomic<uint64_t> next_job(1);
  std::vector<std::thread> sieve_workers;
  for (unsigned i = 0; i < producer_threads; ++i) {
    sieve_workers.emplace_back([&, i]() {
      mpz_t job_hash;
      mpz_init(job_hash);
      while (keep_producing.load(std::memory_order_acquire)) {
        const uint64_t job =
            next_job.fetch_add(1, std::memory_order_relaxed);
        mpz_set(job_hash, hash);
        mpz_add_ui(job_hash, job_hash, static_cast<unsigned long>(job));
        PoW job_pow(job_hash,
                    static_cast<uint16_t>(shift),
                    nullptr,
                    target,
                    static_cast<uint32_t>(job));
        producers[i]->run_sieve(&job_pow, work_hash);
      }
      mpz_clear(job_hash);
    });
  }

  const auto begin = std::chrono::steady_clock::now();
  for (uint64_t elapsed_second = 0;
       seconds == 0u || elapsed_second < seconds; ++elapsed_second) {
    std::this_thread::sleep_for(std::chrono::seconds(1));
    if (processor.failed() ||
        (stop_after_results != 0u &&
         processor.results() >= stop_after_results))
      break;

    if (live_stats) {
      double mining_pps_window = 0.0;
      double mining_pps_average = 0.0;
      double fermat_window = 0.0;
      double fermat_average = 0.0;
      double intervals_window = 0.0;
      double intervals_average = 0.0;
      for (const auto &consumer : consumers) {
        mining_pps_window += consumer->primes_per_sec();
        mining_pps_average += consumer->avg_primes_per_sec();
        fermat_window += consumer->tests_per_second();
        fermat_average += consumer->avg_tests_per_second();
        intervals_window += consumer->gaps_per_second();
        intervals_average += consumer->avg_gaps_per_second();
      }

      const std::string timestamp = get_time();
      std::cout << timestamp << "Physical Fermat tests/s "
                << format_count(static_cast<uint64_t>(fermat_window))
                << " (average "
                << format_count(static_cast<uint64_t>(fermat_average))
                << ") | Intervals tested/s "
                << format_count(static_cast<uint64_t>(intervals_window))
                << " (average "
                << format_count(static_cast<uint64_t>(intervals_average))
                << ")"
                << std::endl;
      for (std::size_t i = 1; i < timestamp.length(); ++i)
        std::cout << ' ';
      std::cout << "Model-equivalent PPS "
                << format_count(static_cast<uint64_t>(mining_pps_window))
                << " (average "
                << format_count(static_cast<uint64_t>(mining_pps_average))
                << ") | Queue "
                << format_count(ChineseSieve::gaplist_size())
                << " | Block chance " << std::defaultfloat
                << std::setprecision(4)
                << ChineseSieve::block_probability_percent() << " %"
                << std::endl;
    }
  }
  keep_producing.store(false, std::memory_order_release);
  for (auto &producer : producers)
    producer->stop();
  for (auto &consumer : consumers)
    consumer->stop();

  for (auto &worker : sieve_workers)
    worker.join();
  for (auto &worker : fermat_workers)
    worker.join();
  const auto end = std::chrono::steady_clock::now();

  uint64_t intervals = 0;
  uint64_t primality_tests = 0;
  uint64_t prime_free = 0;
  uint64_t valid_gaps = 0;
  double mining_pps = 0.0;
  double current_mining_pps = 0.0;
  for (const auto &consumer : consumers) {
    intervals += consumer->get_processed_intervals();
    primality_tests += consumer->get_primality_tests();
    prime_free += consumer->get_prime_free_intervals();
    valid_gaps += consumer->get_valid_gap_intervals();
    mining_pps += consumer->avg_primes_per_sec();
    current_mining_pps += consumer->primes_per_sec();
  }

  const double elapsed = std::chrono::duration<double>(end - begin).count();
  const double expected_work_percent =
      ChineseSieve::total_expected_work_percent();
  const double expected_prime_free =
      expected_work_percent / 100.0;
  const double observed_to_expected =
      expected_prime_free > 0.0
          ? prime_free / expected_prime_free
          : 0.0;
  const double observed_to_expected_se =
      expected_prime_free > 0.0
          ? std::sqrt(static_cast<double>(prime_free) + 0.5) /
                expected_prime_free
          : 0.0;
  const double calibration_factor =
      (static_cast<double>(prime_free) + 4.0) /
      (expected_prime_free + 4.0);
  const double model_hazard_s =
      expected_work_percent / (100.0 * elapsed);
  const CrtQueueStats queue_stats = ChineseSieve::get_queue_stats();
  if (!live_stats) {
    std::cout << std::fixed << std::setprecision(3)
            << "shift=" << shift
            << " target_merit=" << target_merit
            << " seconds=" << elapsed
            << " sieve_primes=" << sieve_primes
            << " fermat_threads=" << fermat_threads
            << " producer_threads=" << producer_threads
            << " queue_limit=" << queue_limit
            << " queue_policy=" << queue_policy
            << " crt_events=" << events
            << " fermat_backend=" << fermat_backend
            << " prp_filter=" << prp_filter
            << " crt_sieve=" << crt_sieve
            << " crt_batch_rows=" << batch_rows
            << " crt_event_threshold=" << event_threshold
            << " crt_two_stage=" << (two_stage ? 1 : 0)
            << " crt_prefilter_primes=" << prefilter_primes
            << " crt_keep_percent=" << keep_percent
            << " crt_packed_domain=" << packed_domain
            << " effective_mining_pps_mean=" << mining_pps
            << " effective_mining_pps_last_window="
            << current_mining_pps
            << " intervals=" << intervals
            << " intervals_tested_s=" << (intervals / elapsed)
            << " primality_tests=" << primality_tests
            << " physical_fermat_tests_s="
            << (primality_tests / elapsed)
            /* Backward-compatible aliases for existing benchmark parsers. */
            << " mining_pps_mean=" << mining_pps
            << " mining_pps_last_window=" << current_mining_pps
            << " intervals_s=" << (intervals / elapsed)
            << " primality_tests_s=" << (primality_tests / elapsed)
            << " prime_free_intervals=" << prime_free
            << " prime_free_intervals_s=" << (prime_free / elapsed)
            << " valid_gap_intervals=" << valid_gaps
            << " valid_gap_intervals_s=" << (valid_gaps / elapsed)
            << " expected_prime_free_intervals="
            << expected_prime_free
            << " observed_to_expected=" << observed_to_expected
            << " observed_to_expected_se="
            << observed_to_expected_se
            << " calibration_factor=" << calibration_factor
            << " queue=" << ChineseSieve::gaplist_size()
            << " queue_generated=" << queue_stats.generated
            << " queue_admitted=" << queue_stats.admitted
            << " queue_replaced=" << queue_stats.replaced
            << " queue_rejected=" << queue_stats.rejected
            << " queue_popped=" << queue_stats.popped
            << " queue_peak=" << queue_stats.peak_size
            << " prefilter_rows=" << queue_stats.prefilter_rows
            << " deep_sieve_rows=" << queue_stats.deep_sieve_rows
            << " start_residue_setup_us="
            << queue_stats.start_residue_setup_us
            << " combined_kernel_setup_us="
            << queue_stats.combined_kernel_setup_us
            << " expected_work_percent="
            << expected_work_percent
            << " expected_work_percent_s="
            << (expected_work_percent / elapsed)
            << " model_hazard_s=" << std::scientific
            << model_hazard_s
            << " calibrated_hazard_s="
            << model_hazard_s * calibration_factor
            << std::fixed
            << " model_block_probability_percent="
            << (-std::expm1(-expected_work_percent / 100.0) * 100.0)
              << '\n';
  } else {
    std::cout << get_time() << "benchmark complete: shift=" << shift
              << " mining PPS average="
              << static_cast<uint64_t>(mining_pps)
              << " physical Fermat/s average="
              << static_cast<uint64_t>(primality_tests / elapsed)
              << " intervals/s average="
              << static_cast<uint64_t>(intervals / elapsed)
              << std::endl;
  }

  ChineseSieve::reset();
  mpz_clear(hash);
  if (processor.failed()) {
    std::cerr << "scientific search stopped because durable capture failed: "
              << processor.failure() << '\n';
    return 1;
  }
  return 0;
}

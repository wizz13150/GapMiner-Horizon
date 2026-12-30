#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "../src/ChineseSet.h"
#include "../src/ChineseSieve.h"
#include "../src/PoWCore/src/PoWProcessor.h"
#include "../src/Prp/CpuFeatures.h"
#include "../src/utils.h"

namespace {

struct WorkRecord {
  std::string record_id;
  uint32_t source_index;
  std::string header_hex;
};

class NullProcessor : public PoWProcessor {
 public:
  bool process(PoW *) override { return false; }
};

const char *arg_value(int argc, char **argv, const char *name) {
  for (int i = 1; i + 1 < argc; ++i)
    if (std::strcmp(argv[i], name) == 0)
      return argv[i + 1];
  return NULL;
}

uint64_t parse_u64(int argc, char **argv, const char *name,
                   uint64_t fallback) {
  const char *raw = arg_value(argc, argv, name);
  if (raw == NULL)
    return fallback;
  char *end = NULL;
  const unsigned long long value = std::strtoull(raw, &end, 10);
  if (end == raw || *end != '\0')
    throw std::runtime_error(std::string("invalid integer for ") + name);
  return static_cast<uint64_t>(value);
}

double parse_double(int argc, char **argv, const char *name,
                    double fallback) {
  const char *raw = arg_value(argc, argv, name);
  if (raw == NULL)
    return fallback;
  char *end = NULL;
  const double value = std::strtod(raw, &end);
  if (end == raw || *end != '\0' || !std::isfinite(value))
    throw std::runtime_error(std::string("invalid number for ") + name);
  return value;
}

std::vector<std::string> split_tabs(const std::string &line) {
  std::vector<std::string> fields;
  std::size_t begin = 0u;
  for (;;) {
    const std::size_t tab = line.find('\t', begin);
    fields.push_back(line.substr(begin, tab - begin));
    if (tab == std::string::npos)
      break;
    begin = tab + 1u;
  }
  return fields;
}

std::vector<WorkRecord> load_b02_work(const std::string &path,
                                      uint16_t shift) {
  std::ifstream input(path.c_str(), std::ios::in | std::ios::binary);
  if (!input)
    throw std::runtime_error("cannot open bounded B04 input: " + path);
  std::vector<WorkRecord> result;
  std::string line;
  bool saw_header = false;
  while (std::getline(input, line)) {
    if (!line.empty() && line[line.size() - 1u] == '\r')
      line.resize(line.size() - 1u);
    if (line.empty() || line[0] == '#')
      continue;
    const std::vector<std::string> fields = split_tabs(line);
    if (!saw_header) {
      if (fields.size() != 9u || fields[0] != "record_id" ||
          fields[7] != "adder_hex" || fields[8] != "candidate_hex")
        throw std::runtime_error("unexpected B04 input header");
      saw_header = true;
      continue;
    }
    if (fields.size() != 9u)
      throw std::runtime_error("malformed B04 input row");
    const uint64_t row_shift = std::strtoull(fields[3].c_str(), NULL, 10);
    if (fields[2] != "B02" || row_shift != shift)
      continue;
    if (fields[6].size() != 64u)
      throw std::runtime_error("B02 header is not 256 bits");
    WorkRecord record;
    record.record_id = fields[0];
    record.source_index = static_cast<uint32_t>(
        std::strtoul(fields[4].c_str(), NULL, 10));
    record.header_hex = fields[6];
    result.push_back(record);
  }
  if (!saw_header || result.size() != 64u)
    throw std::runtime_error("bounded input must contain exactly 64 B02 rows");
  for (std::size_t i = 0; i < result.size(); ++i)
    if (result[i].source_index != i)
      throw std::runtime_error("B02 work order/index drift");
  return result;
}

void usage() {
  std::cerr
      << "usage: horizon-b06-cpu-crt-replay --input B04.tsv --shift N "
         "--crt FILE --rows-per-work N --repetitions N "
         "[--sieve-primes N] [--producer-threads N] "
         "[--fermat-threads N] [--queue-limit N] "
         "[--target-merit M] [--minimum-runtime-seconds N] "
         "[--drain-timeout-seconds N] [--fermat-backend NAME] "
         "[--prp-filter fermat|euler] [--progress-seconds N]\n";
}

}  // namespace

int main(int argc, char **argv) {
  try {
    const char *input_path = arg_value(argc, argv, "--input");
    const char *crt_path = arg_value(argc, argv, "--crt");
    const uint64_t shift_raw = parse_u64(argc, argv, "--shift", 0u);
    const uint64_t rows_per_work =
        parse_u64(argc, argv, "--rows-per-work", 0u);
    const uint64_t repetitions =
        parse_u64(argc, argv, "--repetitions", 0u);
    if (input_path == NULL || crt_path == NULL || shift_raw < 14u ||
        shift_raw > 1024u || rows_per_work == 0u || repetitions == 0u) {
      usage();
      return 2;
    }
    if (repetitions > UINT32_MAX / 64u)
      throw std::runtime_error("finite schedule exceeds nonce identity space");

    const uint16_t shift = static_cast<uint16_t>(shift_raw);
    const uint64_t sieve_primes =
        parse_u64(argc, argv, "--sieve-primes", 32000u);
    const unsigned producer_threads = static_cast<unsigned>(
        parse_u64(argc, argv, "--producer-threads", 1u));
    const unsigned fermat_threads = static_cast<unsigned>(
        parse_u64(argc, argv, "--fermat-threads", 1u));
    const uint64_t queue_limit =
        parse_u64(argc, argv, "--queue-limit", 10000u);
    const uint64_t minimum_runtime_seconds =
        parse_u64(argc, argv, "--minimum-runtime-seconds", 150u);
    const uint64_t drain_timeout_seconds =
        parse_u64(argc, argv, "--drain-timeout-seconds", 900u);
    const uint64_t progress_seconds =
        parse_u64(argc, argv, "--progress-seconds", 0u);
    const double target_merit =
        parse_double(argc, argv, "--target-merit", 22.0);
    const char *backend_arg = arg_value(argc, argv, "--fermat-backend");
    std::string backend = backend_arg == NULL ? "auto" : backend_arg;
    if (backend == "auto") {
      if (gapcoin::prp::avx512_ifma_runtime_supported())
        backend = "avx512-ifma";
      else if (shift < 256u)
        backend = "gmp";
      else if (shift < 768u)
        backend = "openssl";
      else
        backend = "openssl-word";
    }
    const char *filter_arg = arg_value(argc, argv, "--prp-filter");
    const std::string filter = filter_arg == NULL ? "fermat" : filter_arg;
    if (producer_threads == 0u || fermat_threads == 0u ||
        sieve_primes == 0u || queue_limit < 64u ||
        minimum_runtime_seconds < 30u || drain_timeout_seconds < 30u ||
        !std::isfinite(target_merit) || target_merit <= 0.0)
      throw std::runtime_error("invalid finite replay configuration");
    if (filter != "fermat" && filter != "euler")
      throw std::runtime_error("invalid PRP filter");

    const std::vector<WorkRecord> work =
        load_b02_work(input_path, shift);
    const uint64_t total_jobs = work.size() * repetitions;
    const uint64_t target_q48 =
        static_cast<uint64_t>(target_merit * TWO_POW48);

    ChineseSieve::set_topk_queue_enabled(false);
    ChineseSieve::set_legacy_candidate_order_enabled(false);
    ChineseSieve::set_gap_queue_limit(queue_limit);
    ChineseSieve::set_combined_sieve_enabled(true);
    ChineseSieve::set_stateful_events_enabled(true);
    ChineseSieve::set_combined_batch_rows(64u);
    ChineseSieve::set_combined_event_threshold_multiplier(32u);
    ChineseSieve::set_two_stage_sieve(false, 32768u, 100u);
    ChineseSieve::set_compressed_cset_enabled(false);
    ChineseSieve::set_fermat_backend(backend);
    ChineseSieve::set_prp_filter(filter);
    ChineseSieve::reset();

    NullProcessor processor;
    std::vector<std::unique_ptr<ChineseSet> > sets;
    std::vector<std::unique_ptr<ChineseSieve> > producers;
    std::vector<std::unique_ptr<ChineseSieve> > consumers;
    for (unsigned i = 0; i < producer_threads; ++i) {
      sets.emplace_back(new ChineseSet(crt_path));
      producers.emplace_back(new ChineseSieve(
          &processor, sieve_primes, sets.back().get(), shift, true));
    }
    for (unsigned i = 0; i < fermat_threads; ++i) {
      sets.emplace_back(new ChineseSet(crt_path));
      consumers.emplace_back(new ChineseSieve(
          &processor, sieve_primes, sets.back().get(), shift, false));
    }

    uint8_t epoch_hash[SHA256_DIGEST_LENGTH] = {};
    std::memcpy(ChineseSieve::hash_prev_block, epoch_hash,
                SHA256_DIGEST_LENGTH);
    const std::chrono::steady_clock::time_point begin =
        std::chrono::steady_clock::now();

    std::vector<std::thread> consumer_threads;
    for (std::size_t i = 0; i < consumers.size(); ++i) {
      ChineseSieve *consumer = consumers[i].get();
      consumer_threads.push_back(
          std::thread([consumer]() { consumer->run_fermat(); }));
    }

    std::atomic<uint64_t> next_job(0u);
    std::atomic<uint64_t> producer_failures(0u);
    std::vector<std::thread> producer_workers;
    for (std::size_t i = 0; i < producers.size(); ++i) {
      ChineseSieve *producer = producers[i].get();
      producer_workers.push_back(std::thread([&, producer]() {
        mpz_t header;
        mpz_init(header);
        for (;;) {
          const uint64_t ordinal =
              next_job.fetch_add(1u, std::memory_order_relaxed);
          if (ordinal >= total_jobs)
            break;
          const WorkRecord &record = work[ordinal % work.size()];
          if (mpz_set_str(header, record.header_hex.c_str(), 16) != 0) {
            producer_failures.fetch_add(1u, std::memory_order_relaxed);
            break;
          }
          PoW pow(header, shift, NULL, target_q48,
                  static_cast<uint32_t>(ordinal + 1u));
          producer->run_sieve_bounded(&pow, epoch_hash, rows_per_work);
        }
        mpz_clear(header);
      }));
    }

    std::atomic<bool> progress_stop(false);
    std::thread progress_thread;
    if (progress_seconds != 0u) {
      progress_thread = std::thread([&]() {
        uint64_t next_emit_ms = progress_seconds * 1000u;
        while (!progress_stop.load(std::memory_order_acquire)) {
          std::this_thread::sleep_for(std::chrono::milliseconds(100));
          const uint64_t elapsed_ms = static_cast<uint64_t>(
              std::chrono::duration_cast<std::chrono::milliseconds>(
                  std::chrono::steady_clock::now() - begin).count());
          if (elapsed_ms < next_emit_ms)
            continue;
          const CrtQueueStats progress = ChineseSieve::get_queue_stats();
          std::cerr << "B06_PROGRESS"
                    << " elapsed_ms=" << elapsed_ms
                    << " next_job="
                    << std::min<uint64_t>(
                           next_job.load(std::memory_order_acquire), total_jobs)
                    << " total_jobs=" << total_jobs
                    << " generated=" << progress.generated
                    << " admitted=" << progress.admitted
                    << " popped=" << progress.popped
                    << " queue_size=" << ChineseSieve::gaplist_size()
                    << std::endl;
          next_emit_ms += progress_seconds * 1000u;
        }
      });
    }
    const auto stop_progress = [&]() {
      progress_stop.store(true, std::memory_order_release);
      if (progress_thread.joinable())
        progress_thread.join();
    };
    const auto stop_consumers = [&]() {
      for (std::size_t i = 0; i < consumers.size(); ++i)
        consumers[i]->stop();
      for (std::size_t i = 0; i < consumer_threads.size(); ++i)
        if (consumer_threads[i].joinable())
          consumer_threads[i].join();
    };

    for (std::size_t i = 0; i < producer_workers.size(); ++i)
      producer_workers[i].join();
    if (producer_failures.load(std::memory_order_acquire) != 0u) {
      stop_progress();
      stop_consumers();
      throw std::runtime_error("finite producer failed to decode work");
    }

    const std::chrono::steady_clock::time_point drain_begin =
        std::chrono::steady_clock::now();
    for (;;) {
      const CrtQueueStats stats = ChineseSieve::get_queue_stats();
      if (stats.admitted == stats.popped &&
          ChineseSieve::gaplist_size() == 0u)
        break;
      if (std::chrono::duration_cast<std::chrono::seconds>(
              std::chrono::steady_clock::now() - drain_begin).count() >=
          static_cast<long long>(drain_timeout_seconds)) {
        stop_progress();
        stop_consumers();
        throw std::runtime_error("finite terminal drain timed out");
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }

    stop_progress();
    stop_consumers();
    const std::chrono::steady_clock::time_point end =
        std::chrono::steady_clock::now();

    uint64_t intervals = 0u;
    uint64_t tests = 0u;
    uint64_t pairs = 0u;
    uint64_t exact_gaps = 0u;
    for (std::size_t i = 0; i < consumers.size(); ++i) {
      intervals += consumers[i]->get_processed_intervals();
      tests += consumers[i]->get_primality_tests();
      pairs += consumers[i]->get_prime_free_intervals();
      exact_gaps += consumers[i]->get_valid_gap_intervals();
    }
    const CrtQueueStats stats = ChineseSieve::get_queue_stats();
    const uint64_t in_flight = stats.popped - intervals;
    const double elapsed =
        std::chrono::duration<double>(end - begin).count();
    const bool conservation =
        stats.generated == stats.admitted &&
        stats.replaced == 0u && stats.rejected == 0u &&
        stats.admitted == stats.popped && stats.popped == intervals &&
        ChineseSieve::gaplist_size() == 0u && in_flight == 0u;
    const bool duration_pass =
        elapsed >= static_cast<double>(minimum_runtime_seconds);

    std::cout << std::fixed << std::setprecision(9)
              << "B06_CPU_FINITE schema=horizon-b06-cpu-finite-v1"
              << " shift=" << shift
              << " actual_bits=" << (256u + shift)
              << " work_records=" << work.size()
              << " repetitions=" << repetitions
              << " jobs=" << total_jobs
              << " rows_per_work=" << rows_per_work
              << " elapsed_seconds=" << elapsed
              << " intervals=" << intervals
              << " intervals_s=" << (intervals / elapsed)
              << " prp_tests=" << tests
              << " prp_s=" << (tests / elapsed)
              << " complete_pairs=" << pairs
              << " complete_pairs_s=" << (pairs / elapsed)
              << " exact_gaps=" << exact_gaps
              << " queue_generated=" << stats.generated
              << " queue_admitted=" << stats.admitted
              << " queue_popped=" << stats.popped
              << " queue_replaced=" << stats.replaced
              << " queue_rejected=" << stats.rejected
              << " in_flight_after_drain=" << in_flight
              << " duration_pass=" << (duration_pass ? 1 : 0)
              << " conservation_pass=" << (conservation ? 1 : 0)
              << '\n';

    ChineseSieve::reset();
    if (!duration_pass) {
      std::cerr << "B06 finite replay rejected: runtime was below the "
                   "precommitted minimum\n";
      return 4;
    }
    if (!conservation) {
      std::cerr << "B06 finite replay rejected: terminal conservation "
                   "failed\n";
      return 5;
    }
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "B06 CPU finite replay ERROR: " << error.what() << '\n';
    return 1;
  }
}

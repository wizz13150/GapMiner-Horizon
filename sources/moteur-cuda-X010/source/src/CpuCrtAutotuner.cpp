#include "CpuCrtAutotuner.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "Prp/CpuFeatures.h"

#ifdef _WIN32
#include <direct.h>
#else
#include <sys/stat.h>
#include <sys/types.h>
#endif

namespace {

/*
 * Version 16 fingerprints the PRP filter because Euler-Jacobi changes the
 * backend cost and therefore the optimal sieve depth and worker split.
 * Older profiles are deliberately invalidated because a narrow local search
 * could not reach the measured optima at shifts 129 and 1024.
 */
const unsigned kProfileVersion = 16;

struct CandidateResult {
  unsigned fermat_threads;
  uint64_t sieve_primes;
  CpuCrtBenchmarkResult result;
};

std::string dirname(const std::string &path) {
  const size_t slash = path.find_last_of("/\\");
  if (slash == std::string::npos)
    return std::string(".");
  if (slash == 0)
    return path.substr(0, 1);
  return path.substr(0, slash);
}

std::string join_path(const std::string &left, const std::string &right) {
  if (left.empty() || left == ".")
    return right;
  const char last = left[left.size() - 1];
  if (last == '/' || last == '\\')
    return left + right;
#ifdef _WIN32
  return left + "\\" + right;
#else
  return left + "/" + right;
#endif
}

void fnv_update(uint64_t *hash, const void *data, size_t size) {
  const unsigned char *bytes =
      static_cast<const unsigned char *>(data);
  for (size_t i = 0; i < size; ++i) {
    *hash ^= bytes[i];
    *hash *= UINT64_C(1099511628211);
  }
}

void fnv_update(uint64_t *hash, const std::string &value) {
  fnv_update(hash, value.data(), value.size());
}

uint64_t file_hash(const std::string &path) {
  std::ifstream file(path.c_str(), std::ios::in | std::ios::binary);
  if (!file)
    throw std::runtime_error("cannot fingerprint CRT file: " + path);
  uint64_t hash = UINT64_C(1469598103934665603);
  char buffer[4096];
  while (file) {
    file.read(buffer, sizeof(buffer));
    const std::streamsize count = file.gcount();
    if (count > 0)
      fnv_update(&hash, buffer, static_cast<size_t>(count));
  }
  return hash;
}

std::string cpu_signature() {
  return gapcoin::prp::cpu_fingerprint();
}

std::string hex_u64(uint64_t value) {
  std::ostringstream out;
  out << std::hex << std::setfill('0') << std::setw(16) << value;
  return out.str();
}

std::string profile_path(const MiningConfig &config,
                         const std::string &program_path,
                         double target_merit) {
  uint64_t hash = UINT64_C(1469598103934665603);
  fnv_update(&hash, "gapminer-cpu-crt-autotune-v16");
  fnv_update(&hash, cpu_signature());
  fnv_update(&hash,
             gapcoin::prp::avx512_ifma_runtime_supported()
                 ? "avx512-ifma=1"
                 : "avx512-ifma=0");
  fnv_update(&hash, std::to_string(config.shift));
  fnv_update(&hash, std::to_string(config.threads));
  fnv_update(&hash, hex_u64(file_hash(config.crt_file)));

  const double merit_bucket = std::round(target_merit * 4.0) / 4.0;
  std::ostringstream merit;
  merit << std::fixed << std::setprecision(2) << merit_bucket;
  fnv_update(&hash, merit.str());

  fnv_update(&hash, config.fermat_threads_override
                        ? "f=" + std::to_string(config.fermat_threads)
                        : "f=auto");
  fnv_update(&hash, config.sieve_primes_override
                        ? "p=" + std::to_string(config.sieve_primes)
                        : "p=auto");
  fnv_update(&hash, config.crt_queue_override
                        ? "q=" + std::to_string(config.crt_queue)
                        : "q=auto");
  fnv_update(&hash, config.crt_batch_rows_override
                        ? "b=" + std::to_string(config.crt_batch_rows)
                        : "b=auto");
  fnv_update(&hash, config.crt_event_threshold_override
                        ? "e=" +
                              std::to_string(config.crt_event_threshold)
                        : "e=auto");
  fnv_update(&hash, config.crt_topk ? "policy=topk"
                                    : "policy=blocking");
  fnv_update(&hash, config.crt_stateful_events
                        ? "events=stateful"
                        : "events=stateless");
  fnv_update(&hash, config.fermat_backend_override
                        ? "fermat=" + config.fermat_backend
                        : "fermat=auto");
  fnv_update(&hash, config.prp_filter_override
                        ? "prp=" + config.prp_filter
                        : "prp=auto-fermat");

  const std::string directory =
      join_path(dirname(program_path), "profiles");
  return join_path(directory, "cpu-crt-" + hex_u64(hash) + ".conf");
}

bool ensure_directory(const std::string &path) {
#ifdef _WIN32
  const int result = _mkdir(path.c_str());
#else
  const int result = mkdir(path.c_str(), 0755);
#endif
  return result == 0 || errno == EEXIST;
}

std::map<std::string, std::string> read_profile(
    const std::string &path) {
  std::map<std::string, std::string> values;
  std::ifstream file(path.c_str());
  std::string line;
  while (std::getline(file, line)) {
    const size_t equals = line.find('=');
    if (equals != std::string::npos)
      values[line.substr(0, equals)] = line.substr(equals + 1);
  }
  return values;
}

bool parse_u64(const std::map<std::string, std::string> &values,
               const char *key, uint64_t *out) {
  const std::map<std::string, std::string>::const_iterator it =
      values.find(key);
  if (it == values.end() || it->second.empty())
    return false;
  char *end = NULL;
  const unsigned long long value =
      std::strtoull(it->second.c_str(), &end, 10);
  if (end == it->second.c_str() || *end != '\0')
    return false;
  *out = static_cast<uint64_t>(value);
  return true;
}

bool parse_double(const std::map<std::string, std::string> &values,
                  const char *key, double *out) {
  const std::map<std::string, std::string>::const_iterator it =
      values.find(key);
  if (it == values.end() || it->second.empty())
    return false;
  char *end = NULL;
  const double value = std::strtod(it->second.c_str(), &end);
  if (end == it->second.c_str() || *end != '\0' ||
      !std::isfinite(value))
    return false;
  *out = value;
  return true;
}

bool load_profile(const std::string &path,
                  MiningConfig *config,
                  CpuCrtAutotuneReport *report) {
  std::ifstream probe(path.c_str());
  if (!probe)
    return false;
  probe.close();

  const std::map<std::string, std::string> values =
      read_profile(path);
  uint64_t version = 0;
  uint64_t shift = 0;
  uint64_t threads = 0;
  uint64_t fermat = 0;
  uint64_t primes = 0;
  uint64_t queue = 0;
  uint64_t batch_rows = 0;
  uint64_t event_threshold = 0;
  std::string profile_backend;
  std::string profile_prp_filter;
  double mining_pps = 0.0;
  double fermat_tests_per_second = 0.0;
  double intervals_per_second = 0.0;
  double hazard_per_second = 0.0;
  double calibrated_hazard_per_second = 0.0;
  const std::map<std::string, std::string>::const_iterator backend =
      values.find("fermat_backend");
  if (backend == values.end() ||
      (backend->second != "gmp" &&
       backend->second != "openssl" &&
       backend->second != "openssl-word" &&
       backend->second != "avx512-ifma"))
    return false;
  profile_backend = backend->second;
  const std::map<std::string, std::string>::const_iterator prp_filter =
      values.find("prp_filter");
  if (prp_filter == values.end() ||
      (prp_filter->second != "fermat" &&
       prp_filter->second != "euler"))
    return false;
  profile_prp_filter = prp_filter->second;

  if (!parse_u64(values, "version", &version) ||
      !parse_u64(values, "shift", &shift) ||
      !parse_u64(values, "threads", &threads) ||
      !parse_u64(values, "fermat_threads", &fermat) ||
      !parse_u64(values, "sieve_primes", &primes) ||
      !parse_u64(values, "crt_queue", &queue) ||
      !parse_u64(values, "crt_batch_rows", &batch_rows) ||
      !parse_u64(values, "crt_event_threshold",
                 &event_threshold) ||
      !parse_double(values, "mining_pps", &mining_pps) ||
      !parse_double(values, "fermat_tests_per_second",
                    &fermat_tests_per_second) ||
      !parse_double(values, "intervals_per_second",
                    &intervals_per_second) ||
      !parse_double(values, "block_hazard_per_second",
                    &hazard_per_second) ||
      !parse_double(values, "calibrated_hazard_per_second",
                    &calibrated_hazard_per_second))
    return false;
  if (version != kProfileVersion || shift != config->shift ||
      threads != config->threads || fermat == 0 ||
      fermat >= config->threads || primes == 0 ||
      queue < 64 || queue > 1000000 ||
      batch_rows < 8 || batch_rows > 1024 ||
      event_threshold < 1 || event_threshold > 1024)
    return false;

  if (!config->fermat_threads_override)
    config->fermat_threads = static_cast<unsigned>(fermat);
  if (!config->sieve_primes_override)
    config->sieve_primes = primes;
  if (!config->crt_queue_override)
    config->crt_queue = queue;
  if (!config->crt_batch_rows_override)
    config->crt_batch_rows =
        static_cast<uint32_t>(batch_rows);
  if (!config->crt_event_threshold_override)
    config->crt_event_threshold =
        static_cast<uint32_t>(event_threshold);
  if (!config->fermat_backend_override)
    config->fermat_backend = profile_backend;
  if (!config->prp_filter_override)
    config->prp_filter = profile_prp_filter;

  report->selected.mining_pps = mining_pps;
  report->selected.primality_tests_per_second =
      fermat_tests_per_second;
  report->selected.intervals_per_second = intervals_per_second;
  report->selected.block_hazard_per_second = hazard_per_second;
  report->selected.calibrated_hazard_per_second =
      calibrated_hazard_per_second;
  report->used_profile = true;
  return true;
}

void save_profile(const std::string &path,
                  const MiningConfig &config,
                  const CpuCrtBenchmarkResult &result) {
  const std::string directory = dirname(path);
  if (!ensure_directory(directory))
    return;
  std::ofstream file(path.c_str(), std::ios::out | std::ios::trunc);
  if (!file)
    return;
  file << "version=" << kProfileVersion << '\n'
       << "shift=" << config.shift << '\n'
       << "threads=" << config.threads << '\n'
       << "fermat_threads=" << config.fermat_threads << '\n'
       << "sieve_primes=" << config.sieve_primes << '\n'
       << "crt_queue=" << config.crt_queue << '\n'
       << "crt_batch_rows=" << config.crt_batch_rows << '\n'
       << "crt_event_threshold="
       << config.crt_event_threshold << '\n'
       << "fermat_backend=" << config.fermat_backend << '\n'
       << "prp_filter=" << config.prp_filter << '\n'
       << std::setprecision(17)
       << "mining_pps=" << result.mining_pps << '\n'
       << "fermat_tests_per_second="
       << result.primality_tests_per_second << '\n'
       << "intervals_per_second="
       << result.intervals_per_second << '\n'
       << "block_hazard_per_second="
       << result.block_hazard_per_second << '\n'
       << "calibrated_hazard_per_second="
       << result.calibrated_hazard_per_second << '\n';
}

double score(const CpuCrtBenchmarkResult &result) {
  /*
   * The observed calibration term is dominated by rare-event noise during
   * a short startup sample. Expected hazard is deterministic for every
   * tested interval and therefore ranks candidates far more reliably.
   * Long A/B/B/A publication runs still report both values.
   */
  if (std::isfinite(result.block_hazard_per_second) &&
      result.block_hazard_per_second > 0.0)
    return result.block_hazard_per_second;
  return result.mining_pps;
}

CpuCrtBenchmarkResult mean_result(
    const CpuCrtBenchmarkResult &left,
    const CpuCrtBenchmarkResult &right) {
  CpuCrtBenchmarkResult result = left;
  result.elapsed_seconds =
      (left.elapsed_seconds + right.elapsed_seconds) / 2.0;
  result.mining_pps = (left.mining_pps + right.mining_pps) / 2.0;
  result.current_mining_pps =
      (left.current_mining_pps + right.current_mining_pps) / 2.0;
  result.intervals = (left.intervals + right.intervals) / 2;
  result.intervals_per_second =
      (left.intervals_per_second + right.intervals_per_second) / 2.0;
  result.primality_tests =
      (left.primality_tests + right.primality_tests) / 2;
  result.primality_tests_per_second =
      (left.primality_tests_per_second +
       right.primality_tests_per_second) / 2.0;
  result.prime_free_intervals =
      (left.prime_free_intervals + right.prime_free_intervals) / 2;
  result.valid_gap_intervals =
      (left.valid_gap_intervals + right.valid_gap_intervals) / 2;
  result.observed_prime_free_per_second =
      (left.observed_prime_free_per_second +
       right.observed_prime_free_per_second) / 2.0;
  result.observed_valid_gaps_per_second =
      (left.observed_valid_gaps_per_second +
       right.observed_valid_gaps_per_second) / 2.0;
  result.expected_prime_free_intervals =
      (left.expected_prime_free_intervals +
       right.expected_prime_free_intervals) / 2.0;
  result.observed_to_expected =
      (left.observed_to_expected + right.observed_to_expected) / 2.0;
  result.observed_to_expected_std_error =
      (left.observed_to_expected_std_error +
       right.observed_to_expected_std_error) / 2.0;
  result.calibration_factor =
      (left.calibration_factor + right.calibration_factor) / 2.0;
  result.queue_size = (left.queue_size + right.queue_size) / 2;
  result.queue_stats.generated =
      (left.queue_stats.generated + right.queue_stats.generated) / 2;
  result.queue_stats.admitted =
      (left.queue_stats.admitted + right.queue_stats.admitted) / 2;
  result.queue_stats.replaced =
      (left.queue_stats.replaced + right.queue_stats.replaced) / 2;
  result.queue_stats.rejected =
      (left.queue_stats.rejected + right.queue_stats.rejected) / 2;
  result.queue_stats.popped =
      (left.queue_stats.popped + right.queue_stats.popped) / 2;
  result.queue_stats.peak_size =
      (left.queue_stats.peak_size + right.queue_stats.peak_size) / 2;
  result.queue_stats.prefilter_rows =
      (left.queue_stats.prefilter_rows +
       right.queue_stats.prefilter_rows) / 2;
  result.queue_stats.deep_sieve_rows =
      (left.queue_stats.deep_sieve_rows +
       right.queue_stats.deep_sieve_rows) / 2;
  result.expected_work_percent =
      (left.expected_work_percent + right.expected_work_percent) / 2.0;
  result.expected_work_percent_per_second =
      (left.expected_work_percent_per_second +
       right.expected_work_percent_per_second) / 2.0;
  result.block_hazard_per_second =
      (left.block_hazard_per_second +
       right.block_hazard_per_second) / 2.0;
  result.calibrated_hazard_per_second =
      (left.calibrated_hazard_per_second +
       right.calibrated_hazard_per_second) / 2.0;
  result.block_probability_percent =
      (left.block_probability_percent +
       right.block_probability_percent) / 2.0;
  return result;
}

CpuCrtBenchmarkResult measure(const MiningConfig &config,
                              double target_merit,
                              std::ostream &log,
                              const char *phase,
                              unsigned seconds = 0) {
  CpuCrtBenchmarkConfig benchmark;
  benchmark.shift = config.shift;
  benchmark.crt_file = config.crt_file;
  benchmark.sieve_primes = config.sieve_primes;
  benchmark.fermat_threads = config.fermat_threads;
  benchmark.producer_threads = config.producer_threads();
  benchmark.queue_limit = config.crt_queue;
  benchmark.batch_rows = config.crt_batch_rows;
  benchmark.event_threshold = config.crt_event_threshold;
  benchmark.seconds =
      seconds == 0 ? config.autotune_seconds : seconds;
  benchmark.target_merit = target_merit;
  benchmark.combined_sieve = true;
  benchmark.topk_queue = config.crt_topk;
  benchmark.stateful_events = config.crt_stateful_events;
  benchmark.fermat_backend = config.fermat_backend;
  benchmark.prp_filter = config.prp_filter;

  const CpuCrtBenchmarkResult result =
      CpuCrtBenchmark::run(benchmark);
  log << "  autotune " << phase
      << ": fermat=" << config.fermat_threads
      << " sieve=" << config.producer_threads()
      << " backend=" << config.fermat_backend
      << " prp_filter=" << config.prp_filter
      << " primes=" << config.sieve_primes
      << " queue=" << config.crt_queue
      << " batch_rows=" << config.crt_batch_rows
      << " event_threshold=" << config.crt_event_threshold
      << " seconds=" << benchmark.seconds
      << " model_hazard/s=" << std::scientific << std::setprecision(6)
      << result.block_hazard_per_second
      << " calibrated_hazard/s="
      << result.calibrated_hazard_per_second
      << " observed_valid/s="
      << result.observed_valid_gaps_per_second
      << " model_equivalent_PPS=" << std::fixed << std::setprecision(0)
      << result.mining_pps
      << " fermat_tests/s=" << result.primality_tests_per_second
      << " intervals_tested/s=" << result.intervals_per_second
      << " explored=" << result.queue_stats.generated
      << " topK_replaced=" << result.queue_stats.replaced
      << " topK_rejected=" << result.queue_stats.rejected
      << '\n';
  return result;
}

uint64_t rounded_primes(long double value) {
  value = std::max<long double>(1024.0L, value);
  /*
   * Keep the search universal: large CPUs and low shifts can profit from
   * depths well above the old one-million-prime ceiling. The runtime
   * benchmark, not this guard rail, decides whether the extra work pays.
   */
  value = std::min<long double>(8000000.0L, value);
  return static_cast<uint64_t>((value + 512.0L) / 1024.0L) * 1024u;
}

uint64_t rounded_queue(long double value) {
  value = std::max<long double>(64.0L, value);
  value = std::min<long double>(1000000.0L, value);
  return std::max<uint64_t>(
      64, static_cast<uint64_t>((value + 128.0L) / 256.0L) *
              256u);
}

std::vector<unsigned> producer_candidates(unsigned threads,
                                          unsigned current) {
  std::set<unsigned> values;
  const unsigned maximum = threads - 1;
  values.insert(current);
  /*
   * A full 1..N sweep made first-run calibration take roughly 150 seconds.
   * These logarithmic anchors cover Fermat-heavy, balanced, and sieve-heavy
   * machines while local neighbours protect a non-power-of-two optimum.
   */
  const unsigned anchors[] = {
      1u,
      std::max(1u, threads / 4u),
      std::max(1u, threads / 3u),
      std::max(1u, threads / 2u)};
  for (size_t i = 0;
       i < sizeof(anchors) / sizeof(anchors[0]); ++i)
    values.insert(std::min(maximum, anchors[i]));
  if (current > 1)
    values.insert(current - 1u);
  if (current < maximum)
    values.insert(current + 1u);
  return std::vector<unsigned>(values.begin(), values.end());
}

}  // namespace

double CpuCrtAutotuneReport::hazard_gain_percent() const {
  if (baseline.calibrated_hazard_per_second <= 0.0)
    return 0.0;
  return (selected.calibrated_hazard_per_second /
              baseline.calibrated_hazard_per_second -
          1.0) * 100.0;
}

double CpuCrtAutotuneReport::pps_gain_percent() const {
  if (baseline.mining_pps <= 0.0)
    return 0.0;
  return (selected.mining_pps / baseline.mining_pps - 1.0) * 100.0;
}

double CpuCrtAutotuneReport::fermat_tests_gain_percent() const {
  if (baseline.primality_tests_per_second <= 0.0)
    return 0.0;
  return (selected.primality_tests_per_second /
              baseline.primality_tests_per_second -
          1.0) * 100.0;
}

double CpuCrtAutotuneReport::intervals_gain_percent() const {
  if (baseline.intervals_per_second <= 0.0)
    return 0.0;
  return (selected.intervals_per_second /
              baseline.intervals_per_second -
          1.0) * 100.0;
}

CpuCrtAutotuneReport CpuCrtAutotuner::tune(
    MiningConfig *config,
    const std::string &program_path,
    double target_merit,
    std::ostream &log) {
  if (config == NULL || !config->uses_crt())
    throw std::runtime_error("CPU-CRT autotuner requires a CRT config");
  if (!std::isfinite(target_merit) || target_merit <= 0.0)
    throw std::runtime_error("CPU-CRT autotuner target merit is invalid");

  CpuCrtAutotuneReport report = {};
  const MiningConfig initial_config = *config;
  report.profile_path =
      profile_path(*config, program_path, target_merit);
  if (load_profile(report.profile_path, config, &report)) {
    log << "CPU-CRT autotune: loaded profile "
        << report.profile_path << '\n';
    return report;
  }

  log << "CPU-CRT autotune: calibrating unlocked parameters at shift "
      << config->shift << ", merit " << std::fixed
      << std::setprecision(3) << target_merit << '\n';
  /*
   * Discard one full-duration warmup so cold turbo and page population do
   * not make the initial candidate impossible to beat. Confirmation below
   * remains the authoritative A/B/B/A measurement.
   */
  (void) measure(*config, target_merit, log, "warmup");
  report.samples++;
  report.baseline = measure(*config, target_merit, log, "baseline");
  report.samples++;
  CpuCrtBenchmarkResult current_result = report.baseline;

  if (!config->fermat_backend_override) {
    std::vector<std::string> backends;
    if (gapcoin::prp::avx512_ifma_runtime_supported()) {
      /*
       * The exact IFMA backend has already won the three supported Gapcoin
       * geometries by a wide margin. Re-running three scalar backends on
       * every new profile wastes calibration time and cannot improve the
       * selected portable fallback on machines that do not have IFMA.
       */
      backends.push_back("avx512-ifma");
    } else {
      backends.push_back("gmp");
      backends.push_back("openssl");
      backends.push_back("openssl-word");
    }
    std::string best_backend = config->fermat_backend;
    CpuCrtBenchmarkResult best_result = current_result;
    for (size_t i = 0; i < backends.size(); ++i) {
      if (config->fermat_backend == backends[i])
        continue;
      MiningConfig candidate = *config;
      candidate.fermat_backend = backends[i];
      const CpuCrtBenchmarkResult measured =
          measure(candidate, target_merit, log, "fermat-backend");
      report.samples++;
      if (score(measured) > score(best_result)) {
        best_backend = candidate.fermat_backend;
        best_result = measured;
      }
    }
    config->fermat_backend = best_backend;
    current_result = best_result;
  }

  if (!config->prp_filter_override) {
    MiningConfig candidate = *config;
    candidate.prp_filter =
        config->prp_filter == "euler" ? "fermat" : "euler";
    const CpuCrtBenchmarkResult measured =
        measure(candidate, target_merit, log, "prp-filter");
    report.samples++;
    if (score(measured) > score(current_result)) {
      config->prp_filter = candidate.prp_filter;
      current_result = measured;
    }
  }

  if (!config->fermat_threads_override) {
    CandidateResult best = {
        config->fermat_threads, config->sieve_primes, current_result};
    const unsigned current_producers = config->producer_threads();
    const std::vector<unsigned> producers_to_try =
        producer_candidates(config->threads, current_producers);
    for (size_t i = 0; i < producers_to_try.size(); ++i) {
      const unsigned producers = producers_to_try[i];
      if (producers == current_producers)
        continue;
      const unsigned fermat = config->threads - producers;
      MiningConfig candidate = *config;
      candidate.fermat_threads = fermat;
      CandidateResult measured = {
          fermat, candidate.sieve_primes,
          measure(candidate, target_merit, log, "thread-split")};
      report.samples++;
      if (score(measured.result) > score(best.result))
        best = measured;
    }
    config->fermat_threads = best.fermat_threads;
    current_result = best.result;
  }

  if (!config->sieve_primes_override) {
    CandidateResult best = {
        config->fermat_threads, config->sieve_primes, current_result};
    const uint64_t seed_primes = config->sieve_primes;
    std::set<uint64_t> seen;
    seen.insert(seed_primes);

    const long double initial_factors[] = {0.5L, 2.0L};
    CandidateResult lower = best;
    CandidateResult upper = best;
    for (size_t i = 0;
         i < sizeof(initial_factors) / sizeof(initial_factors[0]); ++i) {
      const uint64_t candidate_primes = rounded_primes(
          static_cast<long double>(seed_primes) *
          initial_factors[i]);
      if (!seen.insert(candidate_primes).second)
        continue;
      MiningConfig candidate = *config;
      candidate.sieve_primes = candidate_primes;
      CandidateResult measured = {
          candidate.fermat_threads, candidate_primes,
          measure(candidate, target_merit, log, "sieve-depth")};
      report.samples++;
      if (initial_factors[i] < 1.0L)
        lower = measured;
      else
        upper = measured;
      if (score(measured.result) > score(best.result))
        best = measured;
    }

    /*
     * Follow the better side exponentially. This reaches a distant optimum
     * in O(log range) samples instead of assuming that it lies within
     * 0.75x..2x of a portable seed.
     */
    const int direction =
        score(upper.result) > score(lower.result) ? 1 : -1;
    uint64_t frontier =
        direction > 0 ? upper.sieve_primes : lower.sieve_primes;
    for (unsigned step = 0; step < 3u; ++step) {
      const uint64_t candidate_primes = rounded_primes(
          static_cast<long double>(frontier) *
          (direction > 0 ? 2.0L : 0.5L));
      if (!seen.insert(candidate_primes).second)
        break;
      MiningConfig candidate = *config;
      candidate.sieve_primes = candidate_primes;
      CandidateResult measured = {
          candidate.fermat_threads, candidate_primes,
          measure(candidate, target_merit, log, "sieve-depth-expand")};
      report.samples++;
      if (score(measured.result) > score(best.result)) {
        best = measured;
        frontier = candidate_primes;
      } else {
        break;
      }
    }

    /*
     * Refine the best power-of-two bracket by sqrt(2) on both sides. The
     * final A/B/B/A confirmation still rejects a noisy or immaterial choice.
     */
    const long double refinement_factors[] = {
        0.70710678118654752440L,
        1.41421356237309504880L};
    const uint64_t refinement_center = best.sieve_primes;
    for (size_t i = 0;
         i < sizeof(refinement_factors) /
                 sizeof(refinement_factors[0]);
         ++i) {
      const uint64_t candidate_primes = rounded_primes(
          static_cast<long double>(refinement_center) *
          refinement_factors[i]);
      if (!seen.insert(candidate_primes).second)
        continue;
      MiningConfig candidate = *config;
      candidate.sieve_primes = candidate_primes;
      CandidateResult measured = {
          candidate.fermat_threads, candidate_primes,
          measure(candidate, target_merit, log, "sieve-depth-refine")};
      report.samples++;
      if (score(measured.result) > score(best.result))
        best = measured;
    }
    config->sieve_primes = best.sieve_primes;
    current_result = best.result;
  }

  if (!config->crt_batch_rows_override) {
    uint32_t best_batch_rows = config->crt_batch_rows;
    CpuCrtBenchmarkResult best_result = current_result;
    std::set<uint32_t> seen;
    seen.insert(config->crt_batch_rows);
    const uint32_t candidates[] = {
        std::max<uint32_t>(8u, config->crt_batch_rows / 2u),
        std::min<uint32_t>(1024u, config->crt_batch_rows * 2u),
        128u};
    for (size_t i = 0;
         i < sizeof(candidates) / sizeof(candidates[0]); ++i) {
      if (!seen.insert(candidates[i]).second)
        continue;
      MiningConfig candidate = *config;
      candidate.crt_batch_rows = candidates[i];
      const CpuCrtBenchmarkResult measured =
          measure(candidate, target_merit, log, "batch-geometry");
      report.samples++;
      if (score(measured) > score(best_result)) {
        best_result = measured;
        best_batch_rows = candidates[i];
      }
    }
    config->crt_batch_rows = best_batch_rows;
    current_result = best_result;
  }

  if (!config->crt_event_threshold_override &&
      config->crt_stateful_events) {
    uint32_t best_threshold = config->crt_event_threshold;
    CpuCrtBenchmarkResult best_result = current_result;
    std::set<uint32_t> seen;
    seen.insert(config->crt_event_threshold);
    const uint32_t candidates[] = {
        std::max<uint32_t>(
            1u, config->crt_event_threshold / 2u),
        std::min<uint32_t>(
            1024u, config->crt_event_threshold * 2u),
        16u};
    for (size_t i = 0;
         i < sizeof(candidates) / sizeof(candidates[0]); ++i) {
      if (!seen.insert(candidates[i]).second)
        continue;
      MiningConfig candidate = *config;
      candidate.crt_event_threshold = candidates[i];
      const CpuCrtBenchmarkResult measured =
          measure(candidate, target_merit, log, "event-threshold");
      report.samples++;
      if (score(measured) > score(best_result)) {
        best_result = measured;
        best_threshold = candidates[i];
      }
    }
    config->crt_event_threshold = best_threshold;
    current_result = best_result;
  }

  if (!config->crt_queue_override && config->crt_topk) {
    uint64_t best_queue = config->crt_queue;
    CpuCrtBenchmarkResult best_result = current_result;
    const long double factors[] = {0.5L, 2.0L};
    std::set<uint64_t> seen;
    seen.insert(config->crt_queue);
    for (size_t i = 0;
         i < sizeof(factors) / sizeof(factors[0]); ++i) {
      const uint64_t queue =
          rounded_queue(
              static_cast<long double>(config->crt_queue) *
              factors[i]);
      if (!seen.insert(queue).second)
        continue;
      MiningConfig candidate = *config;
      candidate.crt_queue = queue;
      const CpuCrtBenchmarkResult measured =
          measure(candidate, target_merit, log, "queue-capacity");
      report.samples++;
      if (score(measured) > score(best_result)) {
        best_result = measured;
        best_queue = queue;
      }
    }
    config->crt_queue = best_queue;
    current_result = best_result;
  }

  report.selected = current_result;

  const bool changed =
      config->fermat_backend != initial_config.fermat_backend ||
      config->prp_filter != initial_config.prp_filter ||
      config->fermat_threads != initial_config.fermat_threads ||
      config->sieve_primes != initial_config.sieve_primes ||
      config->crt_queue != initial_config.crt_queue ||
      config->crt_batch_rows != initial_config.crt_batch_rows ||
      config->crt_event_threshold !=
          initial_config.crt_event_threshold;
  if (changed) {
    const unsigned confirmation_seconds =
        std::max<unsigned>(4, config->autotune_seconds + 1u);
    const CpuCrtBenchmarkResult baseline_confirmation_a =
        measure(initial_config, target_merit, log,
                "baseline-confirm-A", confirmation_seconds);
    report.samples++;
    const CpuCrtBenchmarkResult selected_confirmation_a =
        measure(*config, target_merit, log,
                "selected-confirm-A", confirmation_seconds);
    report.samples++;
    const CpuCrtBenchmarkResult selected_confirmation_b =
        measure(*config, target_merit, log,
                "selected-confirm-B", confirmation_seconds);
    report.samples++;
    const CpuCrtBenchmarkResult baseline_confirmation_b =
        measure(initial_config, target_merit, log,
                "baseline-confirm-B", confirmation_seconds);
    report.samples++;

    report.baseline =
        mean_result(baseline_confirmation_a,
                    baseline_confirmation_b);
    report.selected =
        mean_result(selected_confirmation_a,
                    selected_confirmation_b);

    /*
     * Do not persist a configuration selected from transient noise. A small
     * positive guard band also avoids trading stability for an immaterial win.
     */
    if (score(report.selected) < score(report.baseline) * 1.01) {
      log << "CPU-CRT autotune: selected candidate failed confirmation; "
          << "keeping the initial configuration\n";
      *config = initial_config;
      report.selected = report.baseline;
    }
  } else {
    report.selected = mean_result(report.baseline, report.selected);
    report.baseline = report.selected;
  }
  save_profile(report.profile_path, *config, report.selected);

  log << "CPU-CRT autotune selected: fermat="
      << config->fermat_threads
      << " sieve=" << config->producer_threads()
      << " backend=" << config->fermat_backend
      << " prp_filter=" << config->prp_filter
      << " primes=" << config->sieve_primes
      << " queue=" << config->crt_queue
      << " batch_rows=" << config->crt_batch_rows
      << " event_threshold=" << config->crt_event_threshold
      << " calibrated hazard gain=" << std::fixed << std::setprecision(2)
      << report.hazard_gain_percent() << "%"
      << " model-equivalent PPS gain=" << report.pps_gain_percent() << "%"
      << " physical Fermat tests gain="
      << report.fermat_tests_gain_percent() << "%"
      << " intervals tested gain="
      << report.intervals_gain_percent() << "%"
      << " profile=" << report.profile_path << '\n';
  return report;
}

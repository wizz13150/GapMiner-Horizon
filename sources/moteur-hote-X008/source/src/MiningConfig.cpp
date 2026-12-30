#include "MiningConfig.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <dirent.h>
#include <fstream>
#include <iomanip>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <vector>

#include "Opts.h"
#include "Prp/CpuFeatures.h"
#include "ScientificSearchTarget.h"
#include "gpu/plugin/v2/gapminer_gpu_executor_abi_v2.h"
#include "utils.h"

namespace {

struct CrtCandidate {
  std::string path;
  unsigned target_shift;
  uint64_t n_primes;
  uint64_t size;
  uint64_t candidates;
  double model_priority;
};

std::string lower_copy(std::string value) {
  for (size_t i = 0; i < value.size(); ++i)
    value[i] = static_cast<char>(
        std::tolower(static_cast<unsigned char>(value[i])));
  return value;
}

uint64_t parse_u64(const std::string &text, const char *name) {
  if (text.empty() || text[0] == '-')
    throw std::runtime_error(std::string("invalid value for ") + name);
  char *end = NULL;
  const unsigned long long value = std::strtoull(text.c_str(), &end, 10);
  if (end == text.c_str() || *end != '\0')
    throw std::runtime_error(std::string("invalid value for ") + name);
  return static_cast<uint64_t>(value);
}

std::string trim(const std::string &value) {
  const std::string whitespace = " \t\r\n";
  const size_t first = value.find_first_not_of(whitespace);
  if (first == std::string::npos)
    return std::string();
  const size_t last = value.find_last_not_of(whitespace);
  return value.substr(first, last - first + 1);
}

bool file_exists(const std::string &path) {
  std::ifstream file(path.c_str(), std::ios::in | std::ios::binary);
  return file.good();
}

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

unsigned shift_from_crt_filename(const std::string &name) {
  const std::string lower = lower_copy(name);
  if (lower.size() < 5 || lower.substr(lower.size() - 4) != ".txt")
    return 0;

  for (size_t s = lower.size() - 4; s > 0; --s) {
    if (lower[s - 1] != 's')
      continue;
    size_t begin = s - 1;
    while (begin > 0 &&
           std::isdigit(static_cast<unsigned char>(lower[begin - 1])))
      --begin;
    if (begin == s - 1)
      continue;
    const std::string digits = lower.substr(begin, s - 1 - begin);
    const uint64_t parsed = parse_u64(digits, "CRT filename shift");
    if (parsed >= 14 && parsed <= 1024)
      return static_cast<unsigned>(parsed);
  }
  return 0;
}

std::string read_crt_field(std::ifstream &file, const char *expected) {
  std::string line;
  if (!std::getline(file, line))
    throw std::runtime_error(std::string("missing CRT field: ") + expected);
  const size_t colon = line.find(':');
  if (colon == std::string::npos ||
      trim(line.substr(0, colon)) != expected)
    throw std::runtime_error(std::string("invalid CRT field: ") + expected);
  return trim(line.substr(colon + 1));
}

CrtCandidate inspect_crt(const std::string &path, unsigned target_shift) {
  std::ifstream file(path.c_str(), std::ios::in | std::ios::binary);
  if (!file)
    throw std::runtime_error("cannot open CRT file: " + path);
  std::string header;
  if (!std::getline(file, header) ||
      trim(header) != "|== ChineseSet ==|")
    throw std::runtime_error("invalid CRT header: " + path);

  CrtCandidate result;
  result.path = path;
  result.target_shift = target_shift;
  result.n_primes =
      parse_u64(read_crt_field(file, "n_primes"), "CRT n_primes");
  result.size = parse_u64(read_crt_field(file, "size"), "CRT size");
  result.candidates =
      parse_u64(read_crt_field(file, "n_candidates"), "CRT n_candidates");
  result.model_priority = 0.0;
  const std::string offset = read_crt_field(file, "offset");

  if (result.n_primes == 0 || result.n_primes > 1000 ||
      result.size == 0 || result.candidates > result.size ||
      offset.empty() || offset[0] == '-')
    throw std::runtime_error("CRT values out of range: " + path);
  return result;
}

double crt_model_priority(const CrtCandidate &candidate,
                          unsigned requested_shift,
                          double target_merit) {
  long double primorial_log = 0.0L;
  long double survival_probability = 1.0L;
  for (uint64_t i = 0; i < candidate.n_primes; ++i) {
    const long double prime =
        static_cast<long double>(first_primes[i]);
    primorial_log += std::log(prime);
    survival_probability *= 1.0L - 1.0L / prime;
  }
  if (primorial_log / std::log(2.0L) >= requested_shift)
    return 0.0;
  const long double log_number =
      static_cast<long double>(256u + requested_shift) *
      std::log(2.0L);
  const long double interval_merit =
      static_cast<long double>(candidate.size) / log_number;
  const long double average_candidates =
      static_cast<long double>(candidate.size) *
      survival_probability;
  const long double q =
      -std::expm1(-interval_merit / average_candidates);
  const long double log_empty =
      static_cast<long double>(candidate.candidates) *
      std::log1p(-q);
  const long double valid_probability =
      std::exp(log_empty -
               std::max(0.0L,
                        static_cast<long double>(target_merit) -
                            interval_merit));
  const long double expected_tests =
      q > 0.0L ? -std::expm1(log_empty) / q
               : static_cast<long double>(candidate.candidates);
  if (!(expected_tests > 0.0L) ||
      !std::isfinite(valid_probability) ||
      !std::isfinite(expected_tests))
    return 0.0;
  return static_cast<double>(valid_probability / expected_tests);
}

void scan_crt_directory(const std::string &directory,
                        unsigned requested_shift,
                        std::vector<CrtCandidate> *out) {
  DIR *dir = opendir(directory.c_str());
  if (dir == NULL)
    return;

  for (dirent *entry = readdir(dir); entry != NULL; entry = readdir(dir)) {
    const std::string name(entry->d_name);
    /*
     * Automatic lowering is a product decision, not an invitation to run
     * every research geometry left beside the executable.  Only artifacts
     * whose filename explicitly carries the verified marker are eligible.
     * Experimental/custom geometries remain available through --crt FILE,
     * where the user's diagnostic override is visible in the receipt.
     */
    if (lower_copy(name).find("-verified") == std::string::npos)
      continue;
    const unsigned target_shift = shift_from_crt_filename(name);
    if (target_shift == 0 || target_shift > requested_shift)
      continue;
    const std::string path = join_path(directory, name);
    try {
      CrtCandidate candidate = inspect_crt(path, target_shift);
      candidate.model_priority =
          crt_model_priority(candidate, requested_shift, 22.0);
      if (candidate.model_priority > 0.0)
        out->push_back(candidate);
    } catch (const std::exception &) {
      /* Ignore unrelated/broken text files during discovery. An explicit
       * --crt path is validated strictly and reports its error. */
    }
  }
  closedir(dir);
}

bool better_crt(const CrtCandidate &left, const CrtCandidate &right) {
  if (left.model_priority != right.model_priority)
    return left.model_priority > right.model_priority;

  const long double left_density =
      static_cast<long double>(left.candidates) /
      static_cast<long double>(left.size);
  const long double right_density =
      static_cast<long double>(right.candidates) /
      static_cast<long double>(right.size);
  if (left_density != right_density)
    return left_density < right_density;
  if (left.candidates != right.candidates)
    return left.candidates < right.candidates;
  if (left.target_shift != right.target_shift)
    return left.target_shift > right.target_shift;
  return left.path < right.path;
}

CrtCandidate discover_crt(Opts *opts,
                          unsigned shift,
                          const std::string &program_path) {
  if (opts->has_cset()) {
    const std::string explicit_path = opts->get_cset();
    if (!file_exists(explicit_path))
      throw std::runtime_error("CRT file not found: " + explicit_path);
    unsigned named_shift = shift_from_crt_filename(explicit_path);
    if (named_shift == 0)
      named_shift = shift;
    if (named_shift > shift)
      throw std::runtime_error(
          "CRT file target shift exceeds requested mining shift: " +
          explicit_path);
    return inspect_crt(explicit_path, named_shift);
  }

  std::vector<std::string> directories;
  if (opts->has_crt_dir())
    directories.push_back(opts->get_crt_dir());
  directories.push_back("crt");

  const std::string executable_dir = dirname(program_path);
  directories.push_back(join_path(executable_dir, "crt"));
  directories.push_back(join_path(dirname(executable_dir), "crt"));

  std::set<std::string> seen;
  std::vector<CrtCandidate> candidates;
  for (size_t i = 0; i < directories.size(); ++i) {
    if (seen.insert(directories[i]).second)
      scan_crt_directory(directories[i], shift, &candidates);
  }

  if (candidates.empty())
    return CrtCandidate();
  return *std::min_element(candidates.begin(), candidates.end(),
                           [](const CrtCandidate &a, const CrtCandidate &b) {
                             return better_crt(a, b);
                           });
}

MiningMode parse_mode(const std::string &value) {
  const std::string mode = lower_copy(value);
  if (mode == "cpu")
    return MiningMode::CPU;
  if (mode == "gpu")
    return MiningMode::GPU;
  throw std::runtime_error(
      "invalid --mode (expected cpu or gpu)");
}

uint64_t initial_crt_sieve_primes(
    unsigned shift, const std::string &fermat_backend) {
  /*
   * Portable startup seeds for the packed/stateful engine. They only shorten
   * first-run calibration: the fingerprinted runtime tuner is authoritative
   * and searches geometrically on every new CPU/backend/shift/CRT profile.
   */
  long double estimate = 0.0L;
  const bool ifma = fermat_backend == "avx512-ifma";
  const bool openssl = fermat_backend != "gmp";
  const long double shift_129_anchor =
      ifma ? 2048.0L : 65536.0L;
  const long double shift_512_anchor =
      ifma ? 98304.0L : (openssl ? 98304.0L : 512000.0L);
  const long double shift_1024_anchor =
      ifma ? 1536000.0L : (openssl ? 750000.0L : 1500000.0L);
  if (shift <= 64u) {
    estimate =
        static_cast<long double>(shift) *
        static_cast<long double>(shift) * 2.0L;
  } else if (shift <= 129u) {
    const long double t =
        static_cast<long double>(shift - 64u) / (129u - 64u);
    estimate =
        8192.0L + t * (shift_129_anchor - 8192.0L);
  } else if (shift <= 512u) {
    const long double t =
        static_cast<long double>(shift - 129u) / (512u - 129u);
    estimate =
        shift_129_anchor +
        t * (shift_512_anchor - shift_129_anchor);
  } else {
    const long double t =
        static_cast<long double>(shift - 512u) / (1024u - 512u);
    estimate = shift_512_anchor +
        t * (shift_1024_anchor - shift_512_anchor);
  }
  estimate = std::max<long double>(1024.0L, estimate);
  estimate = std::min<long double>(8000000.0L, estimate);
  const uint64_t rounded =
      static_cast<uint64_t>((estimate + 512.0L) / 1024.0L) * 1024u;
  return std::max<uint64_t>(1024u, rounded);
}

const char *source(bool overridden) {
  return overridden ? "override" : "auto";
}

}  // namespace

const char *mining_mode_name(MiningMode mode) {
  switch (mode) {
    case MiningMode::CPU: return "cpu";
    case MiningMode::GPU: return "gpu";
  }
  return "unknown";
}

MiningConfig MiningConfig::resolve(Opts *opts,
                                   const std::string &program_path) {
  if (opts == NULL)
    throw std::runtime_error("options are not initialized");

  MiningConfig config;
  config.mode_override = opts->has_mode();
  config.requested_mode =
      parse_mode(opts->has_mode() ? opts->get_mode() : "cpu");
  config.mode = config.requested_mode;

  config.lowering_override = opts->has_lowering();
  config.lowering = config.lowering_override
      ? lower_copy(opts->get_lowering()) : "auto";
  if (config.lowering != "auto" && config.lowering != "direct" &&
      config.lowering != "crt")
    throw std::runtime_error(
        "--lowering must be auto, direct, or crt");

  const uint64_t parsed_shift =
      opts->has_shift() ? parse_u64(opts->get_shift(), "--shift") : 25u;
  if (parsed_shift < 14 || parsed_shift > 1024)
    throw std::runtime_error("--shift must be between 14 and 1024");
  config.shift = static_cast<uint16_t>(parsed_shift);

  config.scientific_search_target_override = opts->has_search_merit();
  config.scientific_search_target_q48 =
      config.scientific_search_target_override
          ? gapminer::search_target::parse_q48(opts->get_search_merit())
          : 0u;

  config.threads_override = opts->has_threads();
  uint64_t detected_threads = std::thread::hardware_concurrency();
  if (detected_threads == 0)
    detected_threads = 1;
  const uint64_t parsed_threads =
      config.threads_override
          ? parse_u64(opts->get_threads(), "--threads")
          : detected_threads;
  if (parsed_threads == 0 || parsed_threads > 1024)
    throw std::runtime_error("--threads must be between 1 and 1024");
  config.threads = static_cast<unsigned>(parsed_threads);

  config.sieve_size_override = opts->has_sievesize();
  config.sieve_size =
      config.sieve_size_override
          ? parse_u64(opts->get_sievesize(), "--sieve-size")
          : 33554432u;
  if (config.sieve_size < 1024)
    throw std::runtime_error("--sieve-size must be at least 1024");

  CrtCandidate crt;
  /*
   * CRT is an internal search geometry, not a second user-facing GPU mode.
   * Both CPU and GPU resolve the same automatic or explicit geometry here;
   * their execution lowerings decide how to consume it later.
   */
  if (config.lowering == "direct" && opts->has_cset())
    throw std::runtime_error(
        "--lowering direct conflicts with an explicit --crt file");
  const bool may_use_crt = config.lowering == "crt" ||
      opts->has_cset() ||
      (config.lowering == "auto" && config.shift >= 129u);
  if (may_use_crt)
    crt = discover_crt(opts, config.shift, program_path);

#if defined(CPU_ONLY) && !defined(GAPMINER_GPU_HOST)
  if (config.mode == MiningMode::GPU)
    throw std::runtime_error(
        "this CPU build does not contain a validated GPU backend yet");
#endif

  config.crt_file_override = opts->has_cset();
  config.crt_file = crt.path;
  if (config.lowering == "crt" && config.crt_file.empty())
    throw std::runtime_error(
        "--lowering crt requires a compatible CRT file");
  config.lowering = config.crt_file.empty() ? "direct" : "crt";
  if (config.uses_crt() && config.crt_file.empty())
    throw std::runtime_error(
        "no compatible CRT file found; use --crt FILE or --crt-dir DIR");
#ifdef GAPMINER_GPU_HOST
  if (config.mode == MiningMode::GPU && config.crt_file.empty())
    throw std::runtime_error(
        "GPU mode requires an automatic or explicit CRT geometry; "
        "no compatible CRT file was found");
#endif

  config.fermat_backend_override = opts->has_fermat_backend();
  const std::string fermat_backend = lower_copy(
      config.fermat_backend_override
          ? opts->get_fermat_backend()
          : "auto");
  if (fermat_backend == "auto") {
    if (config.uses_crt() &&
        gapcoin::prp::avx512_ifma_runtime_supported())
      config.fermat_backend = "avx512-ifma";
    else if (!config.uses_crt() || config.shift < 256u)
      config.fermat_backend = "gmp";
    else if (config.shift < 768u)
      config.fermat_backend = "openssl";
    else
      config.fermat_backend = "openssl-word";
  } else if (fermat_backend == "openssl" ||
             fermat_backend == "openssl-word" ||
             fermat_backend == "gmp" ||
             fermat_backend == "avx512-ifma") {
    if (fermat_backend == "avx512-ifma" &&
        !gapcoin::prp::avx512_ifma_runtime_supported())
      throw std::runtime_error(
          "--fermat-backend avx512-ifma requires AVX-512F, "
          "AVX-512DQ, AVX-512IFMA, and OS ZMM state support");
    config.fermat_backend = fermat_backend;
  }
  else
    throw std::runtime_error(
        "--fermat-backend must be auto, gmp, openssl, openssl-word, "
        "or avx512-ifma");
  if (!config.uses_crt() && config.fermat_backend_override)
    throw std::runtime_error(
        "--fermat-backend is currently valid only with a CRT mode");

  config.prp_filter_override = opts->has_prp_filter();
  const std::string prp_filter = lower_copy(
      config.prp_filter_override
          ? opts->get_prp_filter()
          : "auto");
  if (prp_filter == "auto" || prp_filter == "fermat") {
    config.prp_filter = "fermat";
  } else if (prp_filter == "euler" ||
             prp_filter == "euler-jacobi") {
    config.prp_filter = "euler";
  } else {
    throw std::runtime_error(
        "--prp-filter must be auto, euler, or fermat");
  }
  if (!config.uses_crt() && config.prp_filter_override)
    throw std::runtime_error(
        "--prp-filter is currently valid only with a CRT mode");

  config.sieve_primes_override = opts->has_primes();
  config.sieve_primes =
      config.sieve_primes_override
          ? parse_u64(opts->get_primes(), "--sieve-primes")
          : (config.uses_crt()
                 ? initial_crt_sieve_primes(
                       config.shift, config.fermat_backend)
                 : 900000u);
  if (config.sieve_primes == 0 ||
      config.sieve_primes > std::numeric_limits<uint32_t>::max())
    throw std::runtime_error("--sieve-primes is out of range");
  if (config.uses_crt() && config.sieve_primes < crt.n_primes)
    throw std::runtime_error(
        "--sieve-primes must be at least the CRT file's n_primes");

  config.fermat_threads_override = opts->has_fermat_threads();
  if (config.uses_crt()) {
    if (!config.threads_override && config.threads < 2)
      config.threads = 2;

    if (config.fermat_threads_override) {
      config.fermat_threads = static_cast<unsigned>(
          parse_u64(opts->get_fermat_threads(), "--fermat-threads"));
    } else {
      /*
       * Top-K admission makes continuous exploration productive even while
       * the Fermat queue is full. Start with one producer per four logical
       * CPUs; the runtime tuner may still select any split.
       */
      unsigned producers = 0;
      if (config.shift <= 192u)
        producers = std::max<unsigned>(1, config.threads / 2);
      else if (config.shift <= 768u)
        producers =
            std::max<unsigned>(1, (config.threads + 2u) / 3u);
      else
        producers = std::max<unsigned>(1, config.threads / 4);
      producers = std::min<unsigned>(producers, config.threads - 1);
      config.fermat_threads = config.threads - producers;
    }

    if (config.threads < 2 || config.fermat_threads == 0 ||
        config.fermat_threads >= config.threads)
      throw std::runtime_error(
          "CPU-CRT needs at least one sieve producer and one Fermat worker");
  } else {
    if (config.fermat_threads_override)
      throw std::runtime_error(
          "--fermat-threads is only valid with a CRT mining mode");
    config.fermat_threads = 0;
  }

  config.crt_queue_override = opts->has_crt_queue();
  config.crt_queue =
      config.crt_queue_override
          ? parse_u64(opts->get_crt_queue(), "--crt-queue")
          : 10000u;
  if (config.crt_queue < 64 || config.crt_queue > 1000000)
    throw std::runtime_error("--crt-queue must be between 64 and 1000000");
  if (!config.uses_crt() && config.crt_queue_override)
    throw std::runtime_error("--crt-queue is only valid with a CRT mode");

  config.crt_queue_policy_override = opts->has_crt_queue_policy();
  const std::string queue_policy = lower_copy(
      config.crt_queue_policy_override
          ? opts->get_crt_queue_policy()
          : "auto");
  if (queue_policy == "auto" || queue_policy == "blocking")
    config.crt_topk = false;
  else if (queue_policy == "topk")
    throw std::runtime_error(
        "--crt-queue-policy topk is quarantined for mining because the "
        "current bounded implementation can discard exact gap candidates; "
        "use lossless blocking policy until prioritized spill/drain is proven");
  else
    throw std::runtime_error(
        "--crt-queue-policy must be auto, topk, or blocking");
  if (!config.uses_crt() && config.crt_queue_policy_override)
    throw std::runtime_error(
        "--crt-queue-policy is only valid with a CRT mode");

  config.crt_events_override = opts->has_crt_events();
  const std::string event_policy = lower_copy(
      config.crt_events_override ? opts->get_crt_events() : "auto");
  if (event_policy == "auto" || event_policy == "stateful")
    config.crt_stateful_events = true;
  else if (event_policy == "stateless")
    config.crt_stateful_events = false;
  else
    throw std::runtime_error(
        "--crt-events must be auto, stateful, or stateless");
  if (!config.uses_crt() && config.crt_events_override)
    throw std::runtime_error(
        "--crt-events is only valid with a CRT mode");

  config.crt_batch_rows_override = opts->has_crt_batch_rows();
  const uint64_t parsed_batch_rows =
      config.crt_batch_rows_override
          ? parse_u64(opts->get_crt_batch_rows(), "--crt-batch-rows")
          : (config.fermat_backend == "avx512-ifma"
                 ? (config.shift <= 192u
                        ? 256u
                        : (config.shift <= 768u ? 256u : 64u))
                 : 64u);
  const uint64_t maximum_batch_rows =
      config.mode == MiningMode::GPU
          ? static_cast<uint64_t>(GM_GPU_V2_MAX_CRT_ROWS_PER_BATCH)
          : UINT64_C(1024);
  if (parsed_batch_rows < 8 || parsed_batch_rows > maximum_batch_rows)
    throw std::runtime_error(
        "--crt-batch-rows must be between 8 and " +
        std::to_string(maximum_batch_rows));
  config.crt_batch_rows =
      static_cast<uint32_t>(parsed_batch_rows);
  if (!config.uses_crt() && config.crt_batch_rows_override)
    throw std::runtime_error(
        "--crt-batch-rows is only valid with a CRT mode");

  config.crt_event_threshold_override =
      opts->has_crt_event_threshold();
  const uint64_t parsed_event_threshold =
      config.crt_event_threshold_override
          ? parse_u64(opts->get_crt_event_threshold(),
                      "--crt-event-threshold")
          : (config.fermat_backend == "avx512-ifma"
                 ? (config.shift <= 192u
                        ? 32u
                        : (config.shift <= 768u ? 16u : 32u))
                 : 32u);
  if (parsed_event_threshold < 1 || parsed_event_threshold > 1024)
    throw std::runtime_error(
        "--crt-event-threshold must be between 1 and 1024");
  config.crt_event_threshold =
      static_cast<uint32_t>(parsed_event_threshold);
  if (!config.uses_crt() && config.crt_event_threshold_override)
    throw std::runtime_error(
        "--crt-event-threshold is only valid with a CRT mode");

  config.autotune = config.uses_crt() && !opts->has_no_autotune();
  config.autotune_seconds =
      opts->has_autotune_seconds()
          ? static_cast<unsigned>(
                parse_u64(opts->get_autotune_seconds(),
                          "--autotune-seconds"))
          : 3u;
  if (config.autotune_seconds < 3 || config.autotune_seconds > 300)
    throw std::runtime_error(
        "--autotune-seconds must be between 3 and 300");

  return config;
}

bool MiningConfig::uses_crt() const {
  return !crt_file.empty();
}

bool MiningConfig::uses_gpu() const {
  return mode == MiningMode::GPU;
}

unsigned MiningConfig::producer_threads() const {
  return uses_crt() ? threads - fermat_threads : threads;
}

std::string MiningConfig::summary() const {
  std::ostringstream out;
  out << "mode=" << mining_mode_name(mode)
      << " [" << source(mode_override) << "]"
      << " lowering=" << lowering
      << " [" << source(lowering_override) << "]"
      << " shift=" << shift
      << " search_target_q48=";
  if (scientific_search_target_override)
    out << scientific_search_target_q48 << " [override]";
  else
    out << "inherit-network [auto]";
  out
      << " threads=" << threads
      << " [" << source(threads_override) << "]"
      << " sieve_primes=" << sieve_primes
      << " [" << source(sieve_primes_override) << "]";
  if (uses_crt()) {
    out << " fermat_threads=" << fermat_threads
        << " [" << source(fermat_threads_override) << "]"
        << " producer_threads=" << producer_threads()
        << " fermat_backend=" << fermat_backend
        << " [" << source(fermat_backend_override) << "]"
        << " prp_filter=" << prp_filter
        << " [" << source(prp_filter_override) << "]"
        << " crt_queue=" << crt_queue
        << " [" << source(crt_queue_override) << "]"
        << " crt_queue_policy=" << (crt_topk ? "topk" : "blocking")
        << " [" << source(crt_queue_policy_override) << "]"
        << " crt_events="
        << (crt_stateful_events ? "stateful" : "stateless")
        << " [" << source(crt_events_override) << "]"
        << " crt_batch_rows=" << crt_batch_rows
        << " [" << source(crt_batch_rows_override) << "]"
        << " crt_event_threshold=" << crt_event_threshold
        << " [" << source(crt_event_threshold_override) << "]"
        << " crt=\"" << crt_file << "\""
        << " [" << source(crt_file_override) << "]"
        << " autotune=" << (autotune ? "on" : "off");
  }
  return out.str();
}

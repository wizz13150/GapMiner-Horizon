#include "ResultJournal.h"

#include "BlockHeader.h"
#include "PoWCore/src/PoW.h"
#include "PoWCore/src/PoWUtils.h"

#include <gmp.h>
#include <openssl/sha.h>

#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <vector>

#ifdef _WIN32
#include <io.h>
#include <process.h>
#else
#include <unistd.h>
#endif

namespace {

struct PowSnapshot {
  std::string result_id;
  std::string hash_hex;
  std::string adder_hex;
  std::string gap_start_hex;
  std::string gap_end_hex;
  std::uint16_t shift = 0u;
  std::uint32_t nonce = 0u;
  std::uint64_t target_fixed = 0u;
  std::uint64_t difficulty_fixed = 0u;
  std::uint64_t merit_fixed = 0u;
  std::uint64_t gap_length = 0u;
};

std::string mpz_hex(mpz_srcptr value) {
  const std::size_t digits = mpz_sizeinbase(value, 16);
  std::vector<char> buffer(digits + 3u, '\0');
  if (mpz_get_str(buffer.data(), 16, value) == nullptr)
    throw std::runtime_error("mpz_get_str failed");
  return std::string(buffer.data());
}

std::string sha256_hex(const std::string &input) {
  unsigned char digest[SHA256_DIGEST_LENGTH];
  SHA256(reinterpret_cast<const unsigned char *>(input.data()),
         input.size(), digest);
  std::ostringstream out;
  out << std::hex << std::setfill('0');
  for (std::size_t index = 0u; index < sizeof(digest); ++index)
    out << std::setw(2) << static_cast<unsigned>(digest[index]);
  return out.str();
}

std::string json_escape(const std::string &input) {
  std::ostringstream out;
  for (unsigned char value : input) {
    switch (value) {
      case '\\': out << "\\\\"; break;
      case '"': out << "\\\""; break;
      case '\b': out << "\\b"; break;
      case '\f': out << "\\f"; break;
      case '\n': out << "\\n"; break;
      case '\r': out << "\\r"; break;
      case '\t': out << "\\t"; break;
      default:
        if (value < 0x20u) {
          out << "\\u" << std::hex << std::setw(4)
              << std::setfill('0') << static_cast<unsigned>(value)
              << std::dec;
        } else {
          out << static_cast<char>(value);
        }
    }
  }
  return out.str();
}

std::string utc_timestamp() {
  const auto now = std::chrono::system_clock::now();
  const auto milliseconds =
      std::chrono::duration_cast<std::chrono::milliseconds>(
          now.time_since_epoch()) % 1000;
  const std::time_t seconds = std::chrono::system_clock::to_time_t(now);
  std::tm utc;
#ifdef _WIN32
  gmtime_s(&utc, &seconds);
#else
  gmtime_r(&seconds, &utc);
#endif
  char base[32];
  std::strftime(base, sizeof(base), "%Y-%m-%dT%H:%M:%S", &utc);
  std::ostringstream out;
  out << base << '.' << std::setw(3) << std::setfill('0')
      << milliseconds.count() << 'Z';
  return out.str();
}

unsigned long process_id() {
#ifdef _WIN32
  return static_cast<unsigned long>(_getpid());
#else
  return static_cast<unsigned long>(getpid());
#endif
}

PowSnapshot snapshot(PoW &pow) {
  PowSnapshot result;
  result.shift = pow.get_shift();
  result.nonce = pow.get_nonce();
  result.target_fixed = pow.get_target();

  mpz_t hash;
  mpz_t adder;
  mpz_t start;
  mpz_t end;
  mpz_t length;
  mpz_inits(hash, adder, start, end, length, nullptr);
  pow.get_hash(hash);
  pow.get_adder(adder);

  mpz_set(start, hash);
  mpz_mul_2exp(start, start, result.shift);
  mpz_add(start, start, adder);
  mpz_nextprime(end, start);
  mpz_sub(length, end, start);

  result.hash_hex = mpz_hex(hash);
  result.adder_hex = mpz_hex(adder);
  result.gap_start_hex = mpz_hex(start);
  result.gap_end_hex = mpz_hex(end);
  if (mpz_fits_uint64_p(length))
    result.gap_length = mpz_get_ui64(length);

  PoWUtils utils;
  result.difficulty_fixed = utils.difficulty(start, end);
  result.merit_fixed = utils.merit(start, end);

  std::ostringstream identity;
  identity << result.hash_hex << ':' << result.shift << ':'
           << result.nonce << ':' << result.adder_hex;
  result.result_id = sha256_hex(identity.str());

  mpz_clears(length, end, start, adder, hash, nullptr);
  return result;
}

double fixed_readable(std::uint64_t value) {
  return static_cast<double>(value) /
         static_cast<double>(UINT64_C(1) << 48);
}

bool is_hex_sha256(const std::string &value) {
  if (value.size() != 64u)
    return false;
  for (std::size_t index = 0u; index < value.size(); ++index) {
    if (!std::isxdigit(static_cast<unsigned char>(value[index])))
      return false;
  }
  return true;
}

}  // namespace

ResultJournal &ResultJournal::instance() {
  static ResultJournal journal;
  return journal;
}

ResultJournal::ResultJournal()
    : sequence_(0u), enabled_(true), run_identity_bound_(false) {
  const char *disabled = std::getenv("GAPMINER_DISABLE_RESULT_JOURNAL");
  if (disabled != nullptr && std::string(disabled) == "1")
    enabled_ = false;
  const char *configured = std::getenv("GAPMINER_RESULT_JOURNAL");
  path_ = configured != nullptr && configured[0] != '\0'
              ? configured
              : "gapminer-results.jsonl";
  std::ostringstream session;
  session << utc_timestamp() << '-' << process_id();
  session_id_ = session.str();
}

std::string ResultJournal::bound_identity_json() const {
  std::ostringstream out;
  out << "\"run_mode\":\"" << json_escape(run_identity_.mode) << "\","
      << "\"run_shift\":" << run_identity_.shift << ','
      << "\"crt_geometry\":";
  if (!run_identity_.crt_geometry.valid()) {
    out << "null";
    return out.str();
  }
  const CrtGeometryIdentity &crt = run_identity_.crt_geometry;
  out << '{'
      << "\"sha256\":\"" << crt.content_sha256 << "\","
      << "\"n_primes\":" << crt.n_primes << ','
      << "\"size\":" << crt.size << ','
      << "\"n_candidates\":" << crt.n_candidates << ','
      << "\"offset_sha256\":\"" << crt.offset_sha256 << "\","
      << "\"offset_decimal_digits\":" << crt.offset_decimal_digits
      << '}';
  return out.str();
}

bool ResultJournal::bind_run_identity(const MiningRunIdentity &identity) {
  if (identity.mode.empty() || identity.shift < 14u || identity.shift > 1024u)
    return false;
  if ((identity.mode == "CPU_CRT" || identity.mode == "GPU_CRT") &&
      (!identity.crt_geometry.valid() ||
       !is_hex_sha256(identity.crt_geometry.content_sha256) ||
       !is_hex_sha256(identity.crt_geometry.offset_sha256)))
    return false;
  if (identity.mode != "CPU_CRT" && identity.mode != "GPU_CRT" &&
      identity.crt_geometry.valid())
    return false;

  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (run_identity_bound_ || sequence_.load() != 0u)
      return false;
    run_identity_ = identity;
    run_identity_bound_ = true;
  }
  if (!enabled_)
    return true;

  std::ostringstream line;
  line << '{'
       << "\"version\":2,"
       << "\"timestamp_utc\":\"" << utc_timestamp() << "\","
       << "\"session_id\":\"" << json_escape(session_id_) << "\","
       << "\"sequence\":0,"
       << "\"event\":\"run_start\","
       << "\"source\":\"runtime\","
       << bound_identity_json();
  if (identity.crt_geometry.valid())
    line << ",\"crt_path\":\""
         << json_escape(identity.crt_geometry.path) << "\"";
  line << '}';
  return append_durable(line.str());
}

bool ResultJournal::record_pow(const std::string &event,
                               PoW &pow,
                               const std::string &source,
                               int device_index,
                               const std::string &detail) {
  if (!enabled_)
    return true;
  try {
    const PowSnapshot data = snapshot(pow);
    std::ostringstream line;
    line << std::setprecision(12) << std::fixed;
    line << '{'
         << "\"version\":2,"
         << "\"timestamp_utc\":\"" << utc_timestamp() << "\","
         << "\"session_id\":\"" << json_escape(session_id_) << "\","
         << "\"sequence\":0,"
         << "\"event\":\"" << json_escape(event) << "\","
         << "\"source\":\"" << json_escape(source) << "\","
         << bound_identity_json() << ','
         << "\"device_index\":" << device_index << ','
         << "\"result_id\":\"" << data.result_id << "\","
         << "\"hash_hex\":\"" << data.hash_hex << "\","
         << "\"shift\":" << data.shift << ','
         << "\"nonce\":" << data.nonce << ','
         << "\"adder_hex\":\"" << data.adder_hex << "\","
         << "\"gap_start_hex\":\"" << data.gap_start_hex << "\","
         << "\"gap_end_hex\":\"" << data.gap_end_hex << "\","
         << "\"gap_length\":" << data.gap_length << ','
         << "\"target_fixed\":\"" << data.target_fixed << "\","
         << "\"difficulty_fixed\":\"" << data.difficulty_fixed << "\","
         << "\"merit_fixed\":\"" << data.merit_fixed << "\","
         << "\"difficulty\":" << fixed_readable(data.difficulty_fixed) << ','
         << "\"merit\":" << fixed_readable(data.merit_fixed) << ','
         << "\"detail\":\"" << json_escape(detail) << "\""
         << '}';
    if (!append_durable(line.str())) {
      std::cerr << "RESULT-JOURNAL ERROR: could not durably append "
                << event << " to " << path_ << '\n';
      return false;
    }
    return true;
  } catch (const std::exception &exception) {
    std::cerr << "RESULT-JOURNAL ERROR: " << exception.what() << '\n';
    return false;
  }
}

bool ResultJournal::record_block(const std::string &event,
                                 BlockHeader *header,
                                 const std::string &source,
                                 int device_index,
                                 const std::string &detail) {
  if (header == nullptr)
    return false;
  mpz_t hash;
  mpz_t adder;
  mpz_inits(hash, adder, nullptr);
  header->get_hash(hash);
  if (header->adder.empty())
    mpz_set_ui(adder, 0u);
  else
    ary_to_mpz(adder, header->adder.data(), header->adder.size());
  PoW pow(hash, header->shift, adder, header->difficulty, header->nonce);
  mpz_clears(adder, hash, nullptr);
  return record_pow(event, pow, source, device_index, detail);
}

bool ResultJournal::record_telemetry(
    const MiningTelemetrySnapshot &telemetry) {
  if (!enabled_)
    return true;
  if (!std::isfinite(telemetry.physical_prp_per_second) ||
      !std::isfinite(telemetry.intervals_per_second) ||
      !std::isfinite(telemetry.legacy_pps) ||
      !std::isfinite(telemetry.elapsed_seconds) ||
      telemetry.physical_prp_per_second < 0.0 ||
      telemetry.intervals_per_second < 0.0 ||
      telemetry.legacy_pps < 0.0 || telemetry.elapsed_seconds < 0.0)
    return false;
  try {
    std::ostringstream line;
    line << std::setprecision(12) << std::fixed;
    line << '{'
         << "\"version\":2,"
         << "\"timestamp_utc\":\"" << utc_timestamp() << "\","
         << "\"session_id\":\"" << json_escape(session_id_) << "\","
         << "\"sequence\":0,"
         << "\"event\":\"mining_telemetry\","
         << "\"source\":\"" << json_escape(telemetry.source) << "\","
         << bound_identity_json() << ','
         << "\"device_index\":" << telemetry.device_index << ','
         << "\"physical_prp_per_second\":"
         << telemetry.physical_prp_per_second << ','
         << "\"intervals_per_second\":" << telemetry.intervals_per_second << ','
         << "\"legacy_pps\":" << telemetry.legacy_pps << ','
         << "\"elapsed_seconds\":" << telemetry.elapsed_seconds << ','
         << "\"physical_prp_total\":" << telemetry.physical_prp_total << ','
         << "\"intervals_total\":" << telemetry.intervals_total << ','
         << "\"submitted\":" << telemetry.submitted << ','
         << "\"accepted\":" << telemetry.accepted << ','
         << "\"rejected\":" << telemetry.rejected << ','
         << "\"stale\":" << telemetry.stale << ','
         << "\"errors\":" << telemetry.errors
         << '}';
    if (!append_durable(line.str())) {
      std::cerr << "RESULT-JOURNAL ERROR: could not durably append mining_telemetry to "
                << path_ << '\n';
      return false;
    }
    return true;
  } catch (const std::exception &exception) {
    std::cerr << "RESULT-JOURNAL ERROR: " << exception.what() << '\n';
    return false;
  }
}

bool ResultJournal::append_durable(const std::string &line) {
  std::lock_guard<std::mutex> lock(mutex_);
  std::string sequenced = line;
  const std::string marker = "\"sequence\":0,";
  const std::size_t marker_position = sequenced.find(marker);
  if (marker_position == std::string::npos)
    return false;
  std::ostringstream sequence_field;
  sequence_field << "\"sequence\":" << (++sequence_) << ',';
  sequenced.replace(marker_position, marker.size(), sequence_field.str());
  FILE *file = std::fopen(path_.c_str(), "ab");
  if (file == nullptr)
    return false;
  const std::string record = sequenced + "\n";
  bool success =
      std::fwrite(record.data(), 1u, record.size(), file) == record.size();
  if (success)
    success = std::fflush(file) == 0;
  if (success) {
#ifdef _WIN32
    success = _commit(_fileno(file)) == 0;
#else
    success = fsync(fileno(file)) == 0;
#endif
  }
  if (std::fclose(file) != 0)
    success = false;
  return success;
}

const std::string &ResultJournal::path() const {
  return path_;
}

bool ResultJournal::enabled() const {
  return enabled_;
}

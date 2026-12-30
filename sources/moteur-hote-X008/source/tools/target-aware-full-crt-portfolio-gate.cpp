// SPDX-License-Identifier: GPL-3.0-or-later
//
// Default-off, standalone CPU/GMP gate for target-aware comparison of two
// complete CRT geometries. This is a finite component experiment, never a
// Horizon, miner, energy, or end-to-end performance claim.

#include "../src/CrtGeometryIdentity.h"
#include "../src/PoWCore/src/PoWUtils.h"

#include <gmp.h>
#include <openssl/sha.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

constexpr std::uint32_t kShift = 512u;
constexpr int kPrpRepetitions = 25;
constexpr std::uint64_t kM22Q48 = UINT64_C(22) << 48u;
constexpr std::uint64_t kM30Q48 = UINT64_C(30) << 48u;
constexpr const char* kCrt22Name = "crt-22m-512s-761-verified.txt";
constexpr const char* kCrt30Name =
    "crt-30m-512s-anchor-first-1230-20260824.txt";
constexpr const char* kCrt22Sha =
    "6d04340bad9d805770a2e87511062b45283e8ba97c1eefe04134d5c84288a565";
constexpr const char* kCrt30Sha =
    "7c20d5c9b8b24af914c0543c463526a032954f54b357687c47837842c7c22e6a";

void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

std::string trim(const std::string& input) {
  const std::size_t first = input.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) return {};
  const std::size_t last = input.find_last_not_of(" \t\r\n");
  return input.substr(first, last - first + 1u);
}

std::string lower(std::string value) {
  std::transform(value.begin(), value.end(), value.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return value;
}

std::string sha256_hex(const std::string& bytes) {
  unsigned char digest[SHA256_DIGEST_LENGTH];
  SHA256(reinterpret_cast<const unsigned char*>(bytes.data()), bytes.size(),
         digest);
  std::ostringstream output;
  output << std::hex << std::setfill('0');
  for (unsigned char byte : digest)
    output << std::setw(2) << static_cast<unsigned>(byte);
  return output.str();
}

std::string mpz_hex(mpz_srcptr value) {
  char* raw = mpz_get_str(nullptr, 16, value);
  require(raw != nullptr, "mpz_get_str failed");
  const std::string result(raw);
  void (*free_function)(void*, std::size_t) = nullptr;
  mp_get_memory_functions(nullptr, nullptr, &free_function);
  free_function(raw, result.size() + 1u);
  return result;
}

std::uint64_t strict_u64(const std::string& text, const char* field) {
  require(!text.empty() && text[0] != '-',
          std::string("invalid unsigned field: ") + field);
  std::uint64_t value = 0u;
  for (unsigned char c : text) {
    require(std::isdigit(c) != 0,
            std::string("invalid unsigned field: ") + field);
    const std::uint64_t digit = static_cast<std::uint64_t>(c - '0');
    require(value <= ((std::numeric_limits<std::uint64_t>::max)() - digit) /
                         10u,
            std::string("overflowing unsigned field: ") + field);
    value = value * 10u + digit;
  }
  return value;
}

std::string canonical_decimal(const std::string& text) {
  require(!text.empty() && text[0] != '-', "invalid CRT offset");
  for (unsigned char c : text)
    require(std::isdigit(c) != 0, "invalid CRT offset");
  const std::size_t first = text.find_first_not_of('0');
  return first == std::string::npos ? "0" : text.substr(first);
}

struct StrictFields {
  std::uint64_t n_primes = 0u;
  std::uint64_t size = 0u;
  std::uint64_t n_candidates = 0u;
  std::string offset_decimal;
};

StrictFields parse_strict_bytes(const std::string& bytes) {
  std::istringstream input(bytes);
  std::string line;
  require(std::getline(input, line) && trim(line) == "|== ChineseSet ==|",
          "invalid CRT header");
  auto field = [&](const char* expected) {
    require(static_cast<bool>(std::getline(input, line)),
            std::string("missing CRT field: ") + expected);
    const std::size_t separator = line.find(':');
    require(separator != std::string::npos &&
                trim(line.substr(0u, separator)) == expected,
            std::string("invalid CRT field order: ") + expected);
    return trim(line.substr(separator + 1u));
  };
  StrictFields result;
  result.n_primes = strict_u64(field("n_primes"), "n_primes");
  result.size = strict_u64(field("size"), "size");
  result.n_candidates =
      strict_u64(field("n_candidates"), "n_candidates");
  result.offset_decimal = canonical_decimal(field("offset"));
  while (std::getline(input, line))
    require(trim(line).empty(), "unexpected trailing CRT content");
  require(result.n_primes > 0u && result.n_primes <= 1000u,
          "CRT prime count outside production range");
  require(result.size > 0u &&
              result.size <= (std::numeric_limits<std::uint32_t>::max)(),
          "CRT size outside gate range");
  require(result.n_candidates <= result.size,
          "CRT candidate count exceeds size");
  return result;
}

std::string read_all(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  require(input.good(), "cannot open CRT file: " + path.string());
  const std::string bytes((std::istreambuf_iterator<char>(input)),
                          std::istreambuf_iterator<char>());
  require(!input.bad(), "could not read complete CRT file: " + path.string());
  return bytes;
}

std::vector<std::uint32_t> first_primes(std::uint32_t count) {
  require(count != 0u, "zero prime request");
  std::uint64_t bound = 16u;
  if (count >= 6u) {
    const double n = static_cast<double>(count);
    bound = static_cast<std::uint64_t>(
        n * (std::log(n) + std::log(std::log(n))) + 64.0);
  }
  for (;;) {
    std::vector<bool> composite(static_cast<std::size_t>(bound + 1u), false);
    for (std::uint64_t p = 2u; p * p <= bound; ++p) {
      if (composite[p]) continue;
      for (std::uint64_t multiple = p * p; multiple <= bound; multiple += p)
        composite[multiple] = true;
    }
    std::vector<std::uint32_t> result;
    result.reserve(count);
    for (std::uint64_t value = 2u;
         value <= bound && result.size() < count; ++value) {
      if (!composite[value])
        result.push_back(static_cast<std::uint32_t>(value));
    }
    if (result.size() == count) return result;
    bound *= 2u;
  }
}

std::string offset_digest(const std::vector<std::uint32_t>& offsets) {
  std::string bytes;
  bytes.reserve(offsets.size() * 4u);
  for (std::uint32_t value : offsets) {
    bytes.push_back(static_cast<char>((value >> 24u) & 0xffu));
    bytes.push_back(static_cast<char>((value >> 16u) & 0xffu));
    bytes.push_back(static_cast<char>((value >> 8u) & 0xffu));
    bytes.push_back(static_cast<char>(value & 0xffu));
  }
  return sha256_hex(bytes);
}

struct Geometry {
  std::string label;
  std::filesystem::path path;
  CrtGeometryIdentity identity;
  StrictFields fields;
  mpz_t offset;
  mpz_t primorial;
  std::vector<std::uint32_t> primes;
  std::vector<std::uint32_t> support;
  std::string support_sha256;

  Geometry() {
    mpz_init(offset);
    mpz_init_set_ui(primorial, 1u);
  }
  ~Geometry() {
    mpz_clear(offset);
    mpz_clear(primorial);
  }
  Geometry(const Geometry&) = delete;
  Geometry& operator=(const Geometry&) = delete;
  Geometry(Geometry&& other) noexcept
      : label(std::move(other.label)),
        path(std::move(other.path)),
        identity(std::move(other.identity)),
        fields(std::move(other.fields)),
        primes(std::move(other.primes)),
        support(std::move(other.support)),
        support_sha256(std::move(other.support_sha256)) {
    mpz_init(offset);
    mpz_init(primorial);
    mpz_swap(offset, other.offset);
    mpz_swap(primorial, other.primorial);
  }
};

std::string canonical_serialization(const StrictFields& fields) {
  std::ostringstream output;
  output << "|== ChineseSet ==|\n"
         << "n_primes:     " << fields.n_primes << "\n"
         << "size:         " << fields.size << "\n"
         << "n_candidates: " << fields.n_candidates << "\n"
         << "offset:       " << fields.offset_decimal;
  return output.str();
}

void validate_roundtrip(const Geometry& geometry) {
  const std::string serialized = canonical_serialization(geometry.fields);
  const StrictFields replay = parse_strict_bytes(serialized);
  require(replay.n_primes == geometry.fields.n_primes &&
              replay.size == geometry.fields.size &&
              replay.n_candidates == geometry.fields.n_candidates &&
              replay.offset_decimal == geometry.fields.offset_decimal,
          "strict parser semantic roundtrip mismatch");

  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  const std::filesystem::path roundtrip =
      std::filesystem::temp_directory_path() /
      ("gapminer-crt-roundtrip-" + geometry.label + "-" +
       std::to_string(stamp) + ".txt");
  {
    std::ofstream output(roundtrip, std::ios::binary | std::ios::trunc);
    require(output.good(), "cannot create CRT roundtrip fixture");
    output.write(serialized.data(), static_cast<std::streamsize>(serialized.size()));
    require(output.good(), "cannot write CRT roundtrip fixture");
  }
  try {
    const CrtGeometryIdentity identity =
        load_crt_geometry_identity(roundtrip.string());
    require(identity.n_primes == geometry.identity.n_primes &&
                identity.size == geometry.identity.size &&
                identity.n_candidates == geometry.identity.n_candidates &&
                identity.offset_sha256 == geometry.identity.offset_sha256 &&
                identity.offset_decimal_digits ==
                    geometry.identity.offset_decimal_digits,
            "production identity semantic roundtrip mismatch");
  } catch (...) {
    std::error_code ignored;
    std::filesystem::remove(roundtrip, ignored);
    throw;
  }
  std::error_code ignored;
  std::filesystem::remove(roundtrip, ignored);
}

Geometry load_geometry(const std::string& label,
                       const std::filesystem::path& path,
                       const std::string& expected_sha) {
  Geometry geometry;
  geometry.label = label;
  geometry.path = path;
  const std::string bytes = read_all(path);
  geometry.fields = parse_strict_bytes(bytes);
  geometry.identity = load_crt_geometry_identity(path.string());
  require(geometry.identity.valid(), "production CRT identity is invalid");
  require(lower(geometry.identity.content_sha256) == lower(sha256_hex(bytes)),
          "independent and production content identities differ");
  require(expected_sha.empty() ||
              lower(geometry.identity.content_sha256) == lower(expected_sha),
          "canonical CRT content digest mismatch: " + path.string());
  require(geometry.fields.n_primes == geometry.identity.n_primes &&
              geometry.fields.size == geometry.identity.size &&
              geometry.fields.n_candidates == geometry.identity.n_candidates &&
              sha256_hex(geometry.fields.offset_decimal) ==
                  geometry.identity.offset_sha256,
          "strict parser and production identity differ");
  require(mpz_set_str(geometry.offset,
                      geometry.fields.offset_decimal.c_str(), 10) == 0,
          "GMP rejected CRT offset");
  require(mpz_even_p(geometry.offset) != 0,
          "CRT offset must be even for the production row contract");
  geometry.primes =
      first_primes(static_cast<std::uint32_t>(geometry.fields.n_primes));
  for (std::uint32_t prime : geometry.primes)
    mpz_mul_ui(geometry.primorial, geometry.primorial, prime);
  require(mpz_cmp(geometry.offset, geometry.primorial) < 0,
          "CRT offset is outside its authenticated primorial");

  std::vector<bool> supported(static_cast<std::size_t>(geometry.fields.size),
                              true);
  for (std::uint32_t prime : geometry.primes) {
    const std::uint32_t residue =
        static_cast<std::uint32_t>(mpz_fdiv_ui(geometry.offset, prime));
    for (std::uint64_t position =
             residue == 0u ? 0u : static_cast<std::uint64_t>(prime - residue);
         position < geometry.fields.size; position += prime) {
      supported[static_cast<std::size_t>(position)] = false;
    }
  }
  for (std::uint32_t position = 0u; position < geometry.fields.size;
       ++position) {
    bool oracle_supported = true;
    for (std::uint32_t prime : geometry.primes) {
      if ((mpz_fdiv_ui(geometry.offset, prime) + position % prime) % prime ==
          0u) {
        oracle_supported = false;
        break;
      }
    }
    require(oracle_supported == supported[position],
            "CRT congruence oracle mismatch");
    if (supported[position]) geometry.support.push_back(position);
  }
  require(geometry.support.size() == geometry.fields.n_candidates,
          "declared CRT candidate count does not match complete support");
  geometry.support_sha256 = offset_digest(geometry.support);
  validate_roundtrip(geometry);
  return geometry;
}

void make_work_hash(mpz_t output, std::uint32_t work_index) {
  const std::string preimage =
      "gapminer-target-aware-full-crt-portfolio-v1/work/" +
      std::to_string(work_index);
  unsigned char digest[SHA256_DIGEST_LENGTH];
  SHA256(reinterpret_cast<const unsigned char*>(preimage.data()),
         preimage.size(), digest);
  digest[0] |= 0x80u;
  mpz_import(output, sizeof(digest), 1, 1u, 1, 0, digest);
  require(mpz_sizeinbase(output, 2u) == 256u,
          "deterministic fresh work hash is not 256-bit");
}

void row_base(mpz_t output, mpz_srcptr hash, const Geometry& geometry) {
  mpz_mul_2exp(output, hash, kShift);
  mpz_fdiv_q(output, output, geometry.primorial);
  mpz_add_ui(output, output, 1u);
  mpz_mul(output, output, geometry.primorial);
  mpz_add(output, output, geometry.offset);
  if (mpz_odd_p(output) != 0) mpz_sub_ui(output, output, 1u);
  require(mpz_even_p(output) != 0, "CRT row base is not even");
}

std::uint64_t mpz_to_u64(mpz_srcptr input) {
  require(mpz_sgn(input) >= 0 && mpz_sizeinbase(input, 2u) <= 64u,
          "integer does not fit uint64");
  std::uint64_t output = 0u;
  std::size_t count = 0u;
  mpz_export(&output, &count, -1, sizeof(output), 0, 0, input);
  return output;
}

void independent_log2_q64(mpz_t output, mpz_srcptr input) {
  require(mpz_sgn(input) > 0, "log input is non-positive");
  mpz_t temporary;
  mpz_t normalized;
  mpz_init(temporary);
  mpz_init_set(normalized, input);
  const std::uint64_t integer_log = mpz_sizeinbase(normalized, 2u) - 1u;
  mpz_set_ui(output, static_cast<unsigned long>(integer_log));
  std::uint32_t bits = 0u;
  const mp_bitcnt_t shift = static_cast<mp_bitcnt_t>(64u + integer_log);
  mpz_mul_2exp(output, output, 64u);
  mpz_mul_2exp(normalized, normalized, 64u);
  for (;;) {
    mpz_fdiv_q_2exp(temporary, normalized, shift);
    while (mpz_to_u64(temporary) < 2u && bits <= 64u) {
      mpz_mul(normalized, normalized, normalized);
      mpz_fdiv_q_2exp(normalized, normalized, shift);
      mpz_fdiv_q_2exp(temporary, normalized, shift);
      ++bits;
    }
    if (bits > 64u) break;
    mpz_set_ui(temporary, 1u);
    mpz_mul_2exp(temporary, temporary, 64u - bits);
    mpz_add(output, output, temporary);
    mpz_fdiv_q_2exp(normalized, normalized, 1u);
  }
  mpz_clear(normalized);
  mpz_clear(temporary);
}

std::uint64_t independent_merit_q48(mpz_srcptr start, mpz_srcptr end) {
  static const char* kLog2e112 = "171547652b82fe1777d0ffda0d23a";
  mpz_t numerator;
  mpz_t denominator;
  mpz_t constant;
  mpz_inits(numerator, denominator, constant, nullptr);
  require(mpz_set_str(constant, kLog2e112, 16) == 0,
          "invalid independent merit constant");
  mpz_sub(numerator, end, start);
  require(mpz_sgn(numerator) > 0, "non-positive gap");
  mpz_mul(numerator, numerator, constant);
  independent_log2_q64(denominator, start);
  mpz_fdiv_q(numerator, numerator, denominator);
  const std::uint64_t result = mpz_to_u64(numerator);
  mpz_clears(constant, denominator, numerator, nullptr);
  return result;
}

void digest_u64(std::string* bytes, std::uint64_t value) {
  for (int shift = 56; shift >= 0; shift -= 8)
    bytes->push_back(static_cast<char>((value >> shift) & 0xffu));
}

struct Stats {
  std::uint64_t works = 0u;
  std::uint64_t support_candidates = 0u;
  std::uint64_t support_prp_calls = 0u;
  std::uint64_t support_probable_primes = 0u;
  std::uint64_t support_definite_primes = 0u;
  std::uint64_t nextprime_calls = 0u;
  std::uint64_t oracle_prp_calls = 0u;
  std::uint64_t probable_consecutive_gaps = 0u;
  std::uint64_t definite_endpoint_gaps = 0u;
  std::uint64_t merit_mismatches = 0u;
  std::uint64_t endpoint_mismatches = 0u;
  std::uint64_t m22_opportunities = 0u;
  std::uint64_t m30_opportunities = 0u;
  std::uint64_t maximum_merit_q48 = 0u;
  std::string gap_sha256;
  std::string coverage_identity;
  double full_wall_seconds = 0.0;
};

Stats run_geometry(const Geometry& geometry, std::uint32_t works) {
  Stats result;
  result.works = works;
  result.support_candidates =
      static_cast<std::uint64_t>(geometry.support.size()) * works;
  std::string gap_digest_bytes;
  std::string coverage_bytes =
      "gapminer-full-crt-coverage-v1\n" + geometry.identity.content_sha256 +
      "\nshift=512\nsupport=" + geometry.support_sha256 + "\n";
  PoWUtils production_merit;
  mpz_t hash;
  mpz_t base;
  mpz_t candidate;
  mpz_t production_end;
  mpz_t oracle_end;
  mpz_t gap;
  mpz_inits(hash, base, candidate, production_end, oracle_end, gap, nullptr);

  const auto begin = std::chrono::steady_clock::now();
  for (std::uint32_t work = 0u; work < works; ++work) {
    make_work_hash(hash, work);
    row_base(base, hash, geometry);
    coverage_bytes += "work=" + mpz_hex(hash) + "\nbase=" + mpz_hex(base) +
                      "\n";
    for (std::uint32_t position : geometry.support) {
      mpz_set(candidate, base);
      mpz_add_ui(candidate, candidate, position);
      ++result.support_prp_calls;
      const int start_class =
          mpz_probab_prime_p(candidate, kPrpRepetitions);
      if (start_class == 0) continue;
      ++result.support_probable_primes;
      if (start_class == 2) ++result.support_definite_primes;

      ++result.nextprime_calls;
      mpz_nextprime(production_end, candidate);
      mpz_add_ui(oracle_end, candidate, 2u);
      int end_class = 0;
      do {
        ++result.oracle_prp_calls;
        end_class = mpz_probab_prime_p(oracle_end, kPrpRepetitions);
        if (end_class == 0) mpz_add_ui(oracle_end, oracle_end, 2u);
      } while (end_class == 0);
      if (mpz_cmp(production_end, oracle_end) != 0)
        ++result.endpoint_mismatches;

      ++result.probable_consecutive_gaps;
      if (start_class == 2 && end_class == 2)
        ++result.definite_endpoint_gaps;
      mpz_sub(gap, oracle_end, candidate);
      const std::uint64_t gap_length = mpz_to_u64(gap);
      const std::uint64_t canonical_merit =
          production_merit.merit(candidate, oracle_end);
      const std::uint64_t oracle_merit =
          independent_merit_q48(candidate, oracle_end);
      if (canonical_merit != oracle_merit) ++result.merit_mismatches;
      if (canonical_merit >= kM22Q48) ++result.m22_opportunities;
      if (canonical_merit >= kM30Q48) ++result.m30_opportunities;
      result.maximum_merit_q48 =
          std::max(result.maximum_merit_q48, canonical_merit);
      digest_u64(&gap_digest_bytes, work);
      digest_u64(&gap_digest_bytes, position);
      digest_u64(&gap_digest_bytes, gap_length);
      digest_u64(&gap_digest_bytes, canonical_merit);
      digest_u64(&gap_digest_bytes, static_cast<std::uint64_t>(start_class));
      digest_u64(&gap_digest_bytes, static_cast<std::uint64_t>(end_class));
    }
  }
  const auto end = std::chrono::steady_clock::now();
  result.full_wall_seconds =
      std::chrono::duration<double>(end - begin).count();
  result.gap_sha256 = sha256_hex(gap_digest_bytes);
  result.coverage_identity = sha256_hex(coverage_bytes);
  mpz_clears(gap, oracle_end, production_end, candidate, base, hash, nullptr);
  require(result.support_prp_calls == result.support_candidates,
          "complete support was not physically tested");
  require(result.support_probable_primes ==
              result.probable_consecutive_gaps,
          "probable start/gap conservation mismatch");
  require(result.endpoint_mismatches == 0u && result.merit_mismatches == 0u,
          "independent GMP oracle mismatch");
  return result;
}

bool same_exact_stats(const Stats& left, const Stats& right) {
  return left.works == right.works &&
         left.support_candidates == right.support_candidates &&
         left.support_prp_calls == right.support_prp_calls &&
         left.support_probable_primes == right.support_probable_primes &&
         left.support_definite_primes == right.support_definite_primes &&
         left.nextprime_calls == right.nextprime_calls &&
         left.oracle_prp_calls == right.oracle_prp_calls &&
         left.probable_consecutive_gaps == right.probable_consecutive_gaps &&
         left.definite_endpoint_gaps == right.definite_endpoint_gaps &&
         left.merit_mismatches == right.merit_mismatches &&
         left.endpoint_mismatches == right.endpoint_mismatches &&
         left.m22_opportunities == right.m22_opportunities &&
         left.m30_opportunities == right.m30_opportunities &&
         left.maximum_merit_q48 == right.maximum_merit_q48 &&
         left.gap_sha256 == right.gap_sha256 &&
         left.coverage_identity == right.coverage_identity;
}

std::uint64_t explicit_prp_calls(const Stats& stats) {
  return stats.support_prp_calls + stats.oracle_prp_calls;
}

void mpz_set_u64_portable(mpz_t output, std::uint64_t value) {
  mpz_import(output, 1u, -1, sizeof(value), 0, 0, &value);
}

struct RateDelta {
  int sign = 0;
  std::string decimal;
};

RateDelta rate_delta(std::uint64_t left_opportunities,
                     const Stats& left,
                     std::uint64_t right_opportunities,
                     const Stats& right) {
  mpz_t left_opportunity;
  mpz_t left_calls;
  mpz_t right_opportunity;
  mpz_t right_calls;
  mpz_t delta;
  mpz_inits(left_opportunity, left_calls, right_opportunity, right_calls,
            delta, nullptr);
  mpz_set_u64_portable(left_opportunity, left_opportunities);
  mpz_set_u64_portable(left_calls, explicit_prp_calls(left));
  mpz_set_u64_portable(right_opportunity, right_opportunities);
  mpz_set_u64_portable(right_calls, explicit_prp_calls(right));
  mpz_mul(left_opportunity, left_opportunity, right_calls);
  mpz_mul(right_opportunity, right_opportunity, left_calls);
  mpz_sub(delta, left_opportunity, right_opportunity);
  RateDelta result;
  result.sign = mpz_sgn(delta);
  char* raw = mpz_get_str(nullptr, 10, delta);
  require(raw != nullptr, "could not format exact rate delta");
  result.decimal = raw;
  void (*free_function)(void*, std::size_t) = nullptr;
  mp_get_memory_functions(nullptr, nullptr, &free_function);
  free_function(raw, result.decimal.size() + 1u);
  mpz_clears(delta, right_calls, right_opportunity, left_calls,
             left_opportunity, nullptr);
  return result;
}

std::uint64_t coverage_intersection(const Geometry& left,
                                    const Geometry& right,
                                    std::uint32_t works) {
  std::uint64_t intersection = 0u;
  mpz_t hash;
  mpz_t left_base;
  mpz_t right_base;
  mpz_t candidate;
  mpz_inits(hash, left_base, right_base, candidate, nullptr);
  for (std::uint32_t work = 0u; work < works; ++work) {
    make_work_hash(hash, work);
    row_base(left_base, hash, left);
    row_base(right_base, hash, right);
    std::unordered_set<std::string> coordinates;
    coordinates.reserve(left.support.size() * 2u);
    for (std::uint32_t position : left.support) {
      mpz_set(candidate, left_base);
      mpz_add_ui(candidate, candidate, position);
      coordinates.insert(mpz_hex(candidate));
    }
    for (std::uint32_t position : right.support) {
      mpz_set(candidate, right_base);
      mpz_add_ui(candidate, candidate, position);
      if (coordinates.count(mpz_hex(candidate)) != 0u) ++intersection;
    }
  }
  mpz_clears(candidate, right_base, left_base, hash, nullptr);
  return intersection;
}

void print_geometry(const Geometry& geometry) {
  std::cout << "GEOMETRY label=" << geometry.label
            << " content_sha256=" << geometry.identity.content_sha256
            << " offset_sha256=" << geometry.identity.offset_sha256
            << " n_primes=" << geometry.fields.n_primes
            << " size=" << geometry.fields.size
            << " declared_candidates=" << geometry.fields.n_candidates
            << " complete_support=" << geometry.support.size()
            << " support_sha256=" << geometry.support_sha256
            << " parser_roundtrip=PASS congruence_validity=PASS\n";
}

void print_stats(const Geometry& geometry, const Stats& stats,
                 const Stats& replay) {
  std::cout << std::fixed << std::setprecision(9)
            << "ACCOUNT label=" << geometry.label
            << " works=" << stats.works
            << " support_candidates=" << stats.support_candidates
            << " support_prp_calls=" << stats.support_prp_calls
            << " support_probable_primes=" << stats.support_probable_primes
            << " support_definite_primes=" << stats.support_definite_primes
            << " gmp_oracle_nextprime_calls=" << stats.nextprime_calls
            << " endpoint_scan_prp_calls=" << stats.oracle_prp_calls
            << " total_explicit_physical_prp_calls="
            << explicit_prp_calls(stats)
            << " probable_consecutive_gaps="
            << stats.probable_consecutive_gaps
            << " definite_endpoint_gaps=" << stats.definite_endpoint_gaps
            << " exact_gap_lengths_over_probable_chain="
            << stats.probable_consecutive_gaps
            << " m22_opportunities=" << stats.m22_opportunities
            << " m30_opportunities=" << stats.m30_opportunities
            << " maximum_merit_q48=" << stats.maximum_merit_q48
            << " gap_sha256=" << stats.gap_sha256
            << " coverage_identity=" << stats.coverage_identity
            << " full_evaluation_wall_seconds=" << stats.full_wall_seconds
            << " replay_wall_seconds=" << replay.full_wall_seconds
            << " deterministic_replay="
            << (same_exact_stats(stats, replay) ? "PASS" : "FAIL")
            << " gmp_oracle_internal_prp_count=OPAQUE_VALIDATION_ONLY\n";
  std::cout << "TARGET label=" << geometry.label
            << " target=M22 q48=" << kM22Q48
            << " qualified_opportunities=" << stats.m22_opportunities
            << " denominator_explicit_prp_calls=" << explicit_prp_calls(stats)
            << "\n";
  std::cout << "TARGET label=" << geometry.label
            << " target=M30 q48=" << kM30Q48
            << " qualified_opportunities=" << stats.m30_opportunities
            << " denominator_explicit_prp_calls=" << explicit_prp_calls(stats)
            << "\n";
}

void malformed_self_test() {
  const std::vector<std::string> malformed = {
      "bad\n",
      "|== ChineseSet ==|\nn_primes: 74\nsize: 10\n"
      "n_candidates: 1\noffset: -1",
      "|== ChineseSet ==|\nn_primes: x\nsize: 10\n"
      "n_candidates: 1\noffset: 2",
      "|== ChineseSet ==|\nn_primes: 74\nsize: 10\n"
      "n_candidates: 1\noffset: 2\ntrailing: rejected",
  };
  for (const std::string& fixture : malformed) {
    bool rejected = false;
    try {
      (void)parse_strict_bytes(fixture);
    } catch (const std::exception&) {
      rejected = true;
    }
    require(rejected, "malformed CRT fixture did not fail closed");
  }
}

std::uint32_t parse_works(const std::string& text) {
  const std::uint64_t value = strict_u64(text, "works");
  require(value > 0u && value <= 4096u, "works must be in [1,4096]");
  return static_cast<std::uint32_t>(value);
}

int run(int argc, char** argv) {
  const auto full_gate_begin = std::chrono::steady_clock::now();
  std::filesystem::path crt_root = "crt";
  std::uint32_t works = 4u;
  for (int index = 1; index < argc; ++index) {
    const std::string argument = argv[index];
    if (argument == "--help" || argument == "-h") {
      std::cout
          << "Usage: target-aware-full-crt-portfolio-gate.exe "
             "[--crt-root PATH] [--works COUNT]\n"
             "Standalone/default-off CPU/GMP finite gate. It never mutates "
             "the miner or publishes a production selection.\n";
      return 0;
    }
    if (argument == "--crt-root") {
      require(index + 1 < argc, "missing --crt-root value");
      crt_root = argv[++index];
    } else if (argument == "--works") {
      require(index + 1 < argc, "missing --works value");
      works = parse_works(argv[++index]);
    } else {
      throw std::runtime_error("unknown argument: " + argument);
    }
  }

  malformed_self_test();
  Geometry crt22 =
      load_geometry("CRT22", crt_root / kCrt22Name, kCrt22Sha);
  Geometry crt30 =
      load_geometry("CRT30", crt_root / kCrt30Name, kCrt30Sha);
  require(mpz_cmp(crt22.primorial, crt30.primorial) == 0,
          "geometries do not share the same authenticated primorial");

  std::cout << "GATE_BEGIN status=DEFAULT_OFF_STANDALONE_CPU_GMP"
            << " shift=" << kShift << " works=" << works
            << " prp_repetitions=" << kPrpRepetitions
            << " claim_layer=FINITE_LOCAL_COMPONENT e2e_claim=0\n";
  for (std::uint32_t work = 0u; work < works; ++work) {
    mpz_t hash;
    mpz_init(hash);
    make_work_hash(hash, work);
    std::cout << "WORK index=" << work << " hash256=" << mpz_hex(hash)
              << "\n";
    mpz_clear(hash);
  }
  print_geometry(crt22);
  print_geometry(crt30);

  // Primary A/B followed by replay B/A reduces fixed order bias. Exact replay
  // excludes walls, which are measurements rather than deterministic facts.
  const Stats stats22 = run_geometry(crt22, works);
  const Stats stats30 = run_geometry(crt30, works);
  const Stats replay30 = run_geometry(crt30, works);
  const Stats replay22 = run_geometry(crt22, works);
  require(same_exact_stats(stats22, replay22) &&
              same_exact_stats(stats30, replay30),
          "deterministic replay mismatch");
  print_stats(crt22, stats22, replay22);
  print_stats(crt30, stats30, replay30);

  const std::uint64_t intersection =
      coverage_intersection(crt22, crt30, works);
  const bool same_support =
      stats22.coverage_identity == stats30.coverage_identity;
  require(!same_support, "distinct required geometries unexpectedly share coverage");
  std::cout << "COVERAGE comparison_identity="
            << sha256_hex("gapminer-portfolio-comparison-v1\n" +
                          stats22.coverage_identity + "\n" +
                          stats30.coverage_identity + "\n")
            << " definition=sha256(schema,crt_content,shift,work_hashes,row_bases,"
               "complete_support_digest)"
            << " same_support=0 lossless_claim=0 intersection_candidates="
            << intersection << " left_candidates="
            << stats22.support_candidates << " right_candidates="
            << stats30.support_candidates << "\n";

  const RateDelta m22_delta = rate_delta(
      stats22.m22_opportunities, stats22, stats30.m22_opportunities, stats30);
  const RateDelta m30_delta = rate_delta(
      stats22.m30_opportunities, stats22, stats30.m30_opportunities, stats30);
  auto winner = [](const RateDelta& delta) {
    return delta.sign > 0 ? "CRT22" : delta.sign < 0 ? "CRT30" : "TIE";
  };
  std::cout << "COMPARISON target=M22 exact_opportunities_per_explicit_prp_"
               "cross_delta="
            << m22_delta.decimal << " winner=" << winner(m22_delta)
            << " support_equal=0 lossless_claim=0\n";
  std::cout << "COMPARISON target=M30 exact_opportunities_per_explicit_prp_"
               "cross_delta="
            << m30_delta.decimal << " winner=" << winner(m30_delta)
            << " support_equal=0 lossless_claim=0\n";
  const bool positive_exact_bound =
      m22_delta.sign != 0 || m30_delta.sign != 0;
  const double full_gate_wall_seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - full_gate_begin).count();
  std::cout << "GATE_END status=PASS_EXACT_FINITE_GATE"
            << " parser_roundtrip=PASS congruence_validity=PASS"
            << " malformed_fail_closed=PASS deterministic_replay=PASS"
            << " oracle_endpoint_mismatches=0 oracle_merit_mismatches=0"
            << " positive_exact_finite_rate_bound="
            << (positive_exact_bound ? 1 : 0)
            << " full_gate_wall_seconds=" << std::fixed
            << std::setprecision(9) << full_gate_wall_seconds
            << " production_insertion_authorized=0 e2e_claim=0\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception& error) {
    std::cerr << "GATE_ERROR fail_closed=1 selection_published=0 message="
              << error.what() << '\n';
    return 3;
  }
}

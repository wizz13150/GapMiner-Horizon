// SPDX-License-Identifier: GPL-3.0-or-later
// Real sealed-C4 fixture gate for the default-off ABI-v2 frontier lane.
// Component/contract evidence only; this executable makes no miner E2E claim.

#include "../src/gpu/plugin/v2/GpuCrtFrontierResultLane.h"

#include <gmp.h>

#include <algorithm>
#include <array>
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#include <bcrypt.h>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#pragma comment(lib, "bcrypt.lib")

namespace {

namespace lane = gapminer::gpu::plugin::v2::frontier_lane;

constexpr char kDefaultFixture[] =
    "C:\\Gapcoin\\bench\\e03c3-frontier-20260823\\"
    "e03d-rns-full-corpus-fixture.bin";
constexpr char kFixtureSha256[] =
    "3AE80B3F690234F9E3BB056243A09E6CB54C2BB652F9D3CF4E535E19A8557F5C";
constexpr std::size_t kFixtureBytes = 2355242u;
constexpr std::size_t kCommonBytes = 18122u;
constexpr std::size_t kRecordBytes = 1082u;
constexpr std::size_t kModulusOffset = 16u;
constexpr std::size_t kPassOffset = kRecordBytes - 4u;
constexpr std::size_t kModulusBytes = 96u;
constexpr std::uint32_t kRecords = 2160u;
constexpr std::uint32_t kRows = 8u;
constexpr std::uint32_t kWindow = 3072u;
constexpr std::uint64_t kGeneration = UINT64_C(0xe03c300000000001);
constexpr std::uint64_t kRound = UINT64_C(0x202608230000c403);
constexpr std::uint64_t kFnvOffset = UINT64_C(1469598103934665603);
constexpr std::uint64_t kFnvPrime = UINT64_C(1099511628211);

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

std::uint32_t read_u32(const unsigned char* bytes) {
  return static_cast<std::uint32_t>(bytes[0]) |
      static_cast<std::uint32_t>(bytes[1]) << 8u |
      static_cast<std::uint32_t>(bytes[2]) << 16u |
      static_cast<std::uint32_t>(bytes[3]) << 24u;
}

std::uint64_t mix64(std::uint64_t digest, std::uint64_t value) {
  for (unsigned int byte = 0u; byte < 8u; ++byte) {
    digest ^= (value >> (byte * 8u)) & UINT64_C(0xff);
    digest *= kFnvPrime;
  }
  return digest;
}

std::vector<unsigned char> read_fixture(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  require(input.good(), "sealed C4 fixture open failed");
  require(input.tellg() == static_cast<std::streamoff>(kFixtureBytes),
          "sealed C4 fixture byte length mismatch");
  input.seekg(0);
  std::vector<unsigned char> bytes(kFixtureBytes);
  input.read(reinterpret_cast<char*>(bytes.data()),
             static_cast<std::streamsize>(bytes.size()));
  require(input.good(), "sealed C4 fixture read failed");
  return bytes;
}

std::string sha256(const std::vector<unsigned char>& bytes) {
  BCRYPT_ALG_HANDLE algorithm = nullptr;
  BCRYPT_HASH_HANDLE hash = nullptr;
  std::vector<unsigned char> object;
  std::array<unsigned char, 32u> digest{};
  const auto close = [&]() {
    if (hash != nullptr) BCryptDestroyHash(hash);
    if (algorithm != nullptr) BCryptCloseAlgorithmProvider(algorithm, 0u);
  };
  try {
    require(BCRYPT_SUCCESS(BCryptOpenAlgorithmProvider(
                &algorithm, BCRYPT_SHA256_ALGORITHM, nullptr, 0u)),
            "BCrypt SHA-256 provider failed");
    DWORD object_bytes = 0u;
    DWORD digest_bytes = 0u;
    DWORD copied = 0u;
    require(BCRYPT_SUCCESS(BCryptGetProperty(
                algorithm, BCRYPT_OBJECT_LENGTH,
                reinterpret_cast<PUCHAR>(&object_bytes),
                sizeof(object_bytes), &copied, 0u)) &&
                copied == sizeof(object_bytes),
            "BCrypt SHA-256 object length failed");
    require(BCRYPT_SUCCESS(BCryptGetProperty(
                algorithm, BCRYPT_HASH_LENGTH,
                reinterpret_cast<PUCHAR>(&digest_bytes),
                sizeof(digest_bytes), &copied, 0u)) &&
                copied == sizeof(digest_bytes) &&
                digest_bytes == digest.size(),
            "BCrypt SHA-256 digest length failed");
    object.resize(object_bytes);
    require(BCRYPT_SUCCESS(BCryptCreateHash(
                algorithm, &hash, object.data(), object_bytes,
                nullptr, 0u, 0u)),
            "BCrypt SHA-256 create failed");
    require(bytes.size() <= (std::numeric_limits<ULONG>::max)() &&
                BCRYPT_SUCCESS(BCryptHashData(
                    hash, const_cast<PUCHAR>(bytes.data()),
                    static_cast<ULONG>(bytes.size()), 0u)),
            "BCrypt SHA-256 update failed");
    require(BCRYPT_SUCCESS(BCryptFinishHash(
                hash, digest.data(), static_cast<ULONG>(digest.size()), 0u)),
            "BCrypt SHA-256 finish failed");
    close();
    std::ostringstream encoded;
    encoded << std::uppercase << std::hex << std::setfill('0');
    for (const unsigned char value : digest)
      encoded << std::setw(2) << static_cast<unsigned int>(value);
    return encoded.str();
  } catch (...) {
    close();
    throw;
  }
}

void mpz_set_u64(mpz_t output, std::uint64_t value) {
  mpz_import(output, 1u, -1, sizeof(value), 0, 0, &value);
}

std::uint64_t mpz_get_u64(mpz_srcptr value) {
  std::uint64_t output = 0u;
  std::size_t count = 0u;
  mpz_export(&output, &count, -1, sizeof(output), 0, 0, value);
  require(count <= 1u, "C4 integer does not fit uint64");
  return output;
}

void canonical_log2_q(mpz_t output, mpz_srcptr source,
                      unsigned int accuracy) {
  mpz_t temporary;
  mpz_t normalized;
  mpz_inits(temporary, normalized, nullptr);
  mpz_set(normalized, source);
  const std::uint64_t integer_log = mpz_sizeinbase(normalized, 2u) - 1u;
  mpz_set_u64(output, integer_log);
  unsigned int bits = 0u;
  const mp_bitcnt_t shift =
      static_cast<mp_bitcnt_t>(accuracy + integer_log);
  mpz_mul_2exp(output, output, accuracy);
  mpz_mul_2exp(normalized, normalized, accuracy);
  for (;;) {
    mpz_fdiv_q_2exp(temporary, normalized, shift);
    while (mpz_get_u64(temporary) < 2u && bits <= accuracy) {
      mpz_mul(normalized, normalized, normalized);
      mpz_fdiv_q_2exp(normalized, normalized, shift);
      mpz_fdiv_q_2exp(temporary, normalized, shift);
      ++bits;
    }
    if (bits > accuracy) break;
    mpz_set_ui(temporary, 1u);
    mpz_mul_2exp(temporary, temporary, accuracy - bits);
    mpz_add(output, output, temporary);
    mpz_fdiv_q_2exp(normalized, normalized, 1u);
  }
  mpz_clears(normalized, temporary, nullptr);
}

std::uint64_t safe_span(mpz_srcptr left, std::uint64_t merit_q48) {
  mpz_t logarithm;
  mpz_t difficulty;
  mpz_t divisor;
  mpz_inits(logarithm, difficulty, divisor, nullptr);
  canonical_log2_q(logarithm, left, 64u);
  mpz_set_u64(difficulty, merit_q48);
  require(mpz_set_str(divisor, "171547652b82fe1777d0ffda0d23a",
                      16) == 0,
          "canonical log2(e) constant rejected");
  mpz_mul(logarithm, logarithm, difficulty);
  mpz_fdiv_q(logarithm, logarithm, divisor);
  const std::uint64_t target = mpz_get_u64(logarithm);
  mpz_clears(divisor, difficulty, logarithm, nullptr);
  return (target > 2u ? target - 2u : 0u) & ~UINT64_C(1);
}

bool euler_jacobi_base2(mpz_srcptr modulus) {
  mpz_t exponent;
  mpz_t residue;
  mpz_t wanted;
  mpz_inits(exponent, residue, wanted, nullptr);
  mpz_sub_ui(exponent, modulus, 1u);
  mpz_fdiv_q_2exp(exponent, exponent, 1u);
  mpz_set_ui(residue, 2u);
  mpz_powm(residue, residue, exponent, modulus);
  const unsigned long modulo_eight = mpz_fdiv_ui(modulus, 8u);
  if (modulo_eight == 1u || modulo_eight == 7u)
    mpz_set_ui(wanted, 1u);
  else
    mpz_sub_ui(wanted, modulus, 1u);
  const bool pass = mpz_cmp(residue, wanted) == 0;
  mpz_clears(wanted, residue, exponent, nullptr);
  return pass;
}

struct BigInteger {
  mpz_t value;
  BigInteger() { mpz_init(value); }
  ~BigInteger() { mpz_clear(value); }
  BigInteger(const BigInteger&) = delete;
  BigInteger& operator=(const BigInteger&) = delete;
};

struct Record {
  std::uint32_t row = 0u;
  std::uint32_t hazard = 0u;
  std::uint32_t offset = 0u;
  bool fixture_pass = false;
  bool exact_prime = false;
  std::unique_ptr<BigInteger> modulus;
};

struct Row {
  std::uint32_t hazard = 0u;
  std::vector<std::uint32_t> globals;
  std::unique_ptr<BigInteger> base;
};

struct Corpus {
  std::uint32_t first_hazard = 0u;
  std::uint32_t scan_begin = 0u;
  std::uint32_t scan_end = 0u;
  std::vector<Record> records;
  std::vector<Row> rows;
};

Corpus parse_corpus(const std::vector<unsigned char>& bytes) {
  require(std::equal(bytes.begin(), bytes.begin() + 8u,
                     std::array<unsigned char, 8u>{
                         'E','0','3','D','R','N','C','4'}.begin()),
          "sealed C4 fixture magic mismatch");
  require(read_u32(bytes.data() + 8u) == 1u &&
              read_u32(bytes.data() + 12u) == UINT32_C(0x01020304) &&
              read_u32(bytes.data() + 16u) == kRecords &&
              read_u32(bytes.data() + 36u) == kModulusBytes &&
              read_u32(bytes.data() + 40u) == 767u,
          "sealed C4 fixture header mismatch");
  Corpus corpus;
  corpus.first_hazard = read_u32(bytes.data() + 48u);
  corpus.scan_begin = read_u32(bytes.data() + 52u);
  corpus.scan_end = read_u32(bytes.data() + 56u);
  require(corpus.scan_begin < corpus.scan_end,
          "sealed C4 scan geometry mismatch");
  corpus.records.reserve(kRecords);
  corpus.rows.reserve(kRows);
  std::uint32_t previous_row = UINT32_MAX;
  std::uint64_t fixture_passes = 0u;
  mpz_t observed_base;
  mpz_init(observed_base);
  for (std::uint32_t global = 0u; global < kRecords; ++global) {
    const std::size_t start = kCommonBytes + global * kRecordBytes;
    Record record;
    record.row = read_u32(bytes.data() + start);
    record.hazard = read_u32(bytes.data() + start + 4u);
    record.offset = read_u32(bytes.data() + start + 8u);
    const std::uint32_t pass = read_u32(bytes.data() + start + kPassOffset);
    require(record.row < kRows &&
                record.hazard == corpus.first_hazard + record.row &&
                record.offset >= corpus.scan_begin &&
                record.offset < corpus.scan_end && pass <= 1u,
            "sealed C4 record identity mismatch");
    record.modulus.reset(new BigInteger());
    mpz_import(record.modulus->value, kModulusBytes, -1, 1u, 0, 0,
               bytes.data() + start + kModulusOffset);
    require(mpz_sizeinbase(record.modulus->value, 2u) == 768u &&
                mpz_odd_p(record.modulus->value),
            "sealed C4 modulus identity mismatch");
    record.fixture_pass = pass != 0u;
    record.exact_prime =
        mpz_probab_prime_p(record.modulus->value, 25) > 0;
    require(euler_jacobi_base2(record.modulus->value) ==
                record.fixture_pass &&
                record.exact_prime == record.fixture_pass,
            "sealed C4 Euler/GMP differential mismatch");
    fixture_passes += record.fixture_pass;
    mpz_sub_ui(observed_base, record.modulus->value, record.offset);
    if (corpus.rows.empty() || record.row != previous_row) {
      require(corpus.rows.empty() || record.row == previous_row + 1u,
              "sealed C4 rows are not contiguous");
      Row row;
      row.hazard = record.hazard;
      row.base.reset(new BigInteger());
      mpz_set(row.base->value, observed_base);
      corpus.rows.push_back(std::move(row));
      previous_row = record.row;
    }
    Row& row = corpus.rows.back();
    require(row.hazard == record.hazard &&
                mpz_cmp(row.base->value, observed_base) == 0 &&
                (row.globals.empty() ||
                 record.offset > corpus.records[row.globals.back()].offset),
            "sealed C4 row coordinate drift");
    row.globals.push_back(global);
    corpus.records.push_back(std::move(record));
  }
  mpz_clear(observed_base);
  require(corpus.rows.size() == kRows && fixture_passes == 104u,
          "sealed C4 physical identity drift");
  return corpus;
}

std::vector<std::uint32_t> center_out_window(
    const Corpus& corpus, const Row& row,
    std::uint64_t begin, std::uint64_t end) {
  std::vector<std::uint32_t> members;
  for (std::uint32_t local = 0u; local < row.globals.size(); ++local) {
    const std::uint32_t offset = corpus.records[row.globals[local]].offset;
    if (offset >= begin && offset < end) members.push_back(local);
  }
  std::vector<std::uint32_t> order;
  if (members.empty()) return order;
  const std::size_t middle = members.size() / 2u;
  order.push_back(members[middle]);
  for (std::size_t distance = 1u; distance < members.size(); ++distance) {
    if (middle >= distance) order.push_back(members[middle - distance]);
    if (middle + distance < members.size())
      order.push_back(members[middle + distance]);
  }
  return order;
}

struct OpenSelection {
  std::vector<std::uint8_t> queried;
  std::vector<std::uint8_t> anchor;
  std::vector<std::vector<std::uint32_t>> row_anchors;
  std::uint32_t queried_count = 0u;
  std::uint32_t certified_count = 0u;
  std::uint32_t anchor_count = 0u;
  std::uint32_t covered_rows = 0u;
  std::uint32_t fallback_rows = 0u;
  std::uint32_t missing_windows = 0u;
};

OpenSelection open_boundary_w3072(const Corpus& corpus,
                                  std::uint64_t target_q48) {
  OpenSelection output;
  output.queried.assign(corpus.records.size(), 0u);
  output.anchor.assign(corpus.records.size(), 0u);
  output.row_anchors.resize(corpus.rows.size());
  for (std::uint32_t row_index = 0u;
       row_index < corpus.rows.size(); ++row_index) {
    const Row& row = corpus.rows[row_index];
    std::uint64_t conservative_span = UINT64_MAX;
    for (const std::uint32_t global : row.globals) {
      const Record& record = corpus.records[global];
      if (!record.exact_prime) continue;
      conservative_span = std::min(
          conservative_span, safe_span(record.modulus->value, target_q48));
    }
    const std::uint64_t scan_width =
        static_cast<std::uint64_t>(corpus.scan_end) - corpus.scan_begin;
    if (conservative_span == UINT64_MAX) {
      for (const std::uint32_t global : row.globals)
        output.queried[global] = 1u;
      ++output.fallback_rows;
      ++output.missing_windows;
      continue;
    }
    require(2u * kWindow <= conservative_span && scan_width > kWindow,
            "real W3072 geometry unsupported");
    const std::uint64_t stride = std::min<std::uint64_t>(
        conservative_span - kWindow, scan_width - kWindow);
    require(stride != 0u, "real W3072 zero stride");
    std::vector<std::uint8_t> row_queried(row.globals.size(), 0u);
    std::vector<std::uint32_t> anchors;
    bool missing = false;
    for (std::uint64_t begin = corpus.scan_begin;
         begin + kWindow <= corpus.scan_end; begin += stride) {
      const std::vector<std::uint32_t> order = center_out_window(
          corpus, row, begin, begin + kWindow);
      std::uint32_t anchor = UINT32_MAX;
      for (const std::uint32_t local : order) {
        row_queried[local] = 1u;
        if (corpus.records[row.globals[local]].exact_prime) {
          anchor = local;
          break;
        }
      }
      if (anchor == UINT32_MAX) {
        missing = true;
        ++output.missing_windows;
        break;
      }
      anchors.push_back(anchor);
      if (begin > corpus.scan_end - kWindow - stride) break;
    }
    if (missing || anchors.size() < 2u) {
      std::fill(row_queried.begin(), row_queried.end(), 1u);
      ++output.fallback_rows;
    } else {
      std::sort(anchors.begin(), anchors.end(), [&](std::uint32_t left,
                                                    std::uint32_t right) {
        return corpus.records[row.globals[left]].offset <
            corpus.records[row.globals[right]].offset;
      });
      anchors.erase(std::unique(anchors.begin(), anchors.end()), anchors.end());
      require(anchors.size() >= 2u, "real W3072 anchor collapse");
      ++output.covered_rows;
      const std::uint32_t first =
          corpus.records[row.globals[anchors.front()]].offset;
      const std::uint32_t last =
          corpus.records[row.globals[anchors.back()]].offset;
      for (std::uint32_t local = 0u; local < row_queried.size(); ++local) {
        const std::uint32_t offset = corpus.records[row.globals[local]].offset;
        if (offset < first || offset > last) row_queried[local] = 1u;
      }
      for (std::size_t i = 1u; i < anchors.size(); ++i) {
        const std::uint32_t left =
            corpus.records[row.globals[anchors[i - 1u]]].offset;
        const std::uint32_t right =
            corpus.records[row.globals[anchors[i]]].offset;
        require(right - left <= conservative_span,
                "real W3072 internal bracket is unsafe");
      }
      output.row_anchors[row_index] = anchors;
      for (const std::uint32_t local : anchors) {
        const std::uint32_t global = row.globals[local];
        output.anchor[global] = 1u;
        ++output.anchor_count;
      }
    }
    for (std::uint32_t local = 0u; local < row.globals.size(); ++local)
      if (row_queried[local] != 0u)
        output.queried[row.globals[local]] = 1u;
  }
  for (std::uint32_t global = 0u; global < corpus.records.size(); ++global) {
    if (output.queried[global] != 0u)
      ++output.queried_count;
    else
      ++output.certified_count;
  }
  require(output.queried_count == 920u &&
              output.certified_count == 1240u &&
              output.anchor_count == 14u &&
              output.covered_rows == 7u &&
              output.fallback_rows == 1u &&
              output.missing_windows == 1u,
          "real W3072 physical identity drift");
  return output;
}

enum class Terminal : std::uint8_t {
  kNegative = 1u,
  kAnchor = 2u,
  kCertified = 3u,
  kFallback = 4u
};

struct ProducerState {
  std::vector<std::vector<Terminal>> terminals;
  std::uint32_t negative_count = 0u;
  std::uint32_t certified_count = 0u;
  std::uint32_t fallback_positive_count = 0u;
};

ProducerState build_state(const Corpus& corpus,
                          const OpenSelection& selection) {
  ProducerState state;
  state.terminals.resize(corpus.rows.size());
  for (std::uint32_t row = 0u; row < corpus.rows.size(); ++row) {
    const Row& source = corpus.rows[row];
    state.terminals[row].reserve(source.globals.size());
    for (const std::uint32_t global : source.globals) {
      Terminal terminal;
      if (selection.anchor[global] != 0u) {
        require(corpus.records[global].exact_prime,
                "W3072 selected a composite anchor");
        terminal = Terminal::kAnchor;
      } else if (selection.queried[global] == 0u) {
        terminal = Terminal::kCertified;
        ++state.certified_count;
      } else if (!corpus.records[global].exact_prime) {
        terminal = Terminal::kNegative;
        ++state.negative_count;
      } else {
        terminal = Terminal::kFallback;
        ++state.fallback_positive_count;
      }
      state.terminals[row].push_back(terminal);
    }
  }
  require(state.negative_count + selection.anchor_count +
              state.certified_count + state.fallback_positive_count ==
              kRecords &&
              state.certified_count == selection.certified_count,
          "W3072 terminal conservation mismatch");
  return state;
}

void set_words(gm_gpu_words_v2* destination, mpz_srcptr value) {
  *destination = gm_gpu_words_v2{};
  destination->struct_size = sizeof(*destination);
  destination->abi_version = GM_GPU_ABI_V2;
  std::size_t count = 0u;
  mpz_export(destination->words_le, &count, -1, sizeof(std::uint32_t),
             0, 0, value);
  require(count <= GM_GPU_V2_MAX_CANDIDATE_WORDS,
          "real C4 ABI integer width overflow");
  destination->word_count = static_cast<std::uint32_t>(count);
}

gm_gpu_job_v2 make_job(const Corpus& corpus,
                       const std::vector<unsigned char>& fixture) {
  gm_gpu_job_v2 job{};
  job.struct_size = sizeof(job);
  job.abi_version = GM_GPU_ABI_V2;
  job.work.struct_size = sizeof(job.work);
  job.work.abi_version = GM_GPU_ABI_V2;
  job.work.generation = kGeneration;
  job.work.device_index = 0u;
  job.work.mode = GM_GPU_MODE_CRT;
  job.work.shift = 512u;
  job.work.nonce = UINT32_C(0xc4035120);
  job.work.exact_target = UINT64_C(22) << 48u;
  const std::string seal = sha256(fixture);
  for (std::uint32_t i = 0u; i < GM_GPU_V2_HEADER_HASH_WORDS; ++i) {
    const std::size_t at = i * 8u;
    job.work.header_hash_words_le[i] =
        static_cast<std::uint32_t>(std::stoul(seal.substr(at, 8u),
                                              nullptr, 16));
  }
  job.client_round_id = kRound;
  job.dispatch_flags = GM_GPU_JOB_REQUIRE_COMPLETE_BLOCKER_STREAM |
      GM_GPU_JOB_ACCEPT_CRT_EMPTY_ROW_DECISIONS | lane::kJobAcceptFlag;
  job.requested_candidate_budget = kRecords;
  job.search_target_q48 = UINT64_C(22) << 48u;

  mpz_t step;
  mpz_t job_base;
  mpz_t offset;
  mpz_inits(step, job_base, offset, nullptr);
  mpz_sub(step, corpus.rows[1].base->value, corpus.rows[0].base->value);
  require(mpz_sgn(step) > 0, "real C4 row step is not positive");
  mpz_mul_ui(offset, step, corpus.first_hazard);
  mpz_sub(job_base, corpus.rows[0].base->value, offset);
  require(mpz_sgn(job_base) >= 0, "real C4 job base underflow");
  set_words(&job.base, job_base);
  set_words(&job.step, step);
  set_words(&job.canonical_adder, job_base);

  gm_gpu_crt_geometry_v2& geometry = job.crt_geometry;
  geometry.struct_size = sizeof(geometry);
  geometry.abi_version = GM_GPU_ABI_V2;
  geometry.generation = job.work.generation;
  geometry.device_index = job.work.device_index;
  geometry.nonce = job.work.nonce;
  geometry.geometry_flags = GM_GPU_CRT_GEOMETRY_ROW_BATCH |
      GM_GPU_CRT_GEOMETRY_ENCODE_ROW_COUNT(kRows);
  geometry.hazard_index = corpus.first_hazard;
  geometry.client_round_id = job.client_round_id;
  geometry.scan_begin = corpus.scan_begin;
  geometry.scan_end = corpus.scan_end;
  geometry.resume_cursor = corpus.scan_begin;
  geometry.candidate_budget = kRecords;
  set_words(&geometry.start, corpus.rows[0].base->value);
  set_words(&geometry.step, step);
  set_words(&geometry.crt_modulus, step);
  mpz_mod(offset, corpus.rows[0].base->value, step);
  set_words(&geometry.crt_offset, offset);
  mpz_clears(offset, job_base, step, nullptr);
  return job;
}

lane::AuthoritativeFrontierDomain make_domain(const Corpus& corpus) {
  lane::AuthoritativeFrontierDomain domain;
  for (const Row& row : corpus.rows) {
    lane::AuthoritativeFrontierRow output;
    output.hazard_index = row.hazard;
    for (const std::uint32_t global : row.globals)
      output.candidate_offsets.push_back(corpus.records[global].offset);
    domain.rows.push_back(std::move(output));
  }
  return domain;
}

std::uint64_t negative_certificate(
    std::uint64_t domain_identity,
    const std::vector<std::uint8_t>& bitmap,
    std::uint32_t count) {
  std::uint64_t digest = mix64(kFnvOffset, domain_identity);
  digest = mix64(digest, count);
  for (const std::uint8_t byte : bitmap) {
    digest ^= byte;
    digest *= kFnvPrime;
  }
  return digest ^ UINT64_C(0xe03c300000000000);
}

std::uint64_t span_certificate(std::uint64_t domain_identity,
                               Terminal kind,
                               std::uint32_t row,
                               std::uint32_t first,
                               std::uint32_t count) {
  std::uint64_t digest = mix64(kFnvOffset, domain_identity);
  digest = mix64(digest, static_cast<std::uint64_t>(kind));
  digest = mix64(digest, row);
  digest = mix64(digest, first);
  digest = mix64(digest, count);
  return digest ^ (kind == Terminal::kCertified
      ? UINT64_C(0xc03c300000000000)
      : UINT64_C(0xf03c300000000000));
}

std::uint64_t bracket_certificate(
    std::uint64_t domain_identity,
    const lane::FrontierBracket& bracket) {
  std::uint64_t digest = mix64(kFnvOffset, domain_identity);
  digest = mix64(digest, bracket.row_ordinal);
  digest = mix64(digest, bracket.bracket_ordinal);
  digest = mix64(digest, bracket.left_offset);
  digest = mix64(digest, bracket.right_offset);
  digest = mix64(digest, bracket.left_anchor_proposal);
  digest = mix64(digest, bracket.right_anchor_proposal);
  digest = mix64(digest,
                 static_cast<std::uint32_t>(bracket.claimed_decision));
  return digest ^ UINT64_C(0xb03c300000000000);
}

bool bit(const std::vector<std::uint8_t>& bitmap,
         std::uint32_t flat) {
  return (bitmap[flat >> 3u] &
          static_cast<std::uint8_t>(1u << (flat & 7u))) != 0u;
}

void set_bit(std::vector<std::uint8_t>* bitmap,
             std::uint32_t flat, bool value) {
  const std::uint8_t mask =
      static_cast<std::uint8_t>(1u << (flat & 7u));
  if (value)
    (*bitmap)[flat >> 3u] |= mask;
  else
    (*bitmap)[flat >> 3u] &= static_cast<std::uint8_t>(~mask);
}

lane::ExactBracketDecision exact_bracket_decision(
    const Corpus& corpus,
    const Row& row,
    const lane::FrontierBracket& bracket,
    std::uint64_t target_q48) {
  if (bracket.left_anchor_proposal == lane::kBoundaryAnchorProposal ||
      bracket.right_anchor_proposal == lane::kBoundaryAnchorProposal)
    return lane::ExactBracketDecision::kExhaustiveFallback;
  std::uint32_t previous_offset = 0u;
  mpz_srcptr previous_prime = nullptr;
  bool have_previous = false;
  for (const std::uint32_t global : row.globals) {
    const Record& record = corpus.records[global];
    if (!record.exact_prime || record.offset < bracket.left_offset ||
        record.offset > bracket.right_offset) continue;
    if (have_previous && record.offset - previous_offset >
        safe_span(previous_prime, target_q48))
      return lane::ExactBracketDecision::kQualifyingGap;
    previous_offset = record.offset;
    previous_prime = record.modulus->value;
    have_previous = true;
  }
  require(have_previous && previous_offset == bracket.right_offset,
          "exact internal bracket lost its right prime");
  return lane::ExactBracketDecision::kBelowTarget;
}

lane::FrontierProducerPayload make_payload(
    const gm_gpu_job_v2& job,
    const lane::AuthoritativeFrontierDomain& domain,
    const Corpus& corpus,
    const ProducerState& state,
    std::uint64_t target_q48) {
  lane::FrontierProducerPayload payload;
  payload.generation = job.work.generation;
  payload.client_round_id = job.client_round_id;
  payload.domain_identity = lane::frontier_domain_identity(job, domain);
  require(payload.domain_identity != 0u, "real C4 domain identity failed");
  payload.first_hazard_index = job.crt_geometry.hazard_index;
  payload.device_index = job.work.device_index;
  payload.nonce = job.work.nonce;
  payload.row_count = kRows;
  payload.scan_begin = job.crt_geometry.scan_begin;
  payload.scan_end = job.crt_geometry.scan_end;
  payload.total_candidate_count = kRecords;
  payload.tested_negative_count = state.negative_count;
  payload.tested_negative_bitmap.assign((kRecords + 7u) / 8u, 0u);

  std::vector<std::vector<std::uint32_t>> row_proposals(kRows);
  std::uint32_t flat = 0u;
  std::uint32_t span_accounted = 0u;
  for (std::uint32_t row = 0u; row < kRows; ++row) {
    const Row& source = corpus.rows[row];
    const std::vector<Terminal>& terminals = state.terminals[row];
    for (std::uint32_t local = 0u; local < terminals.size();
         ++local, ++flat) {
      if (terminals[local] == Terminal::kNegative) {
        set_bit(&payload.tested_negative_bitmap, flat, true);
      } else if (terminals[local] == Terminal::kAnchor) {
        const std::uint32_t ordinal =
            static_cast<std::uint32_t>(payload.proposals.size());
        row_proposals[row].push_back(ordinal);
        payload.proposals.push_back(
            {row, local, corpus.records[source.globals[local]].offset,
             lane::ExactCandidateDecision::kPrime});
      }
    }
    for (std::uint32_t local = 0u; local < terminals.size();) {
      const Terminal kind = terminals[local];
      if (kind != Terminal::kCertified && kind != Terminal::kFallback) {
        ++local;
        continue;
      }
      const std::uint32_t first = local;
      while (local < terminals.size() && terminals[local] == kind) ++local;
      const std::uint32_t count = local - first;
      payload.certified_spans.push_back(
          {row, first, count,
           span_certificate(payload.domain_identity, kind, row, first, count)});
      span_accounted += count;
    }
  }
  require(flat == kRecords && payload.proposals.size() == 14u &&
              payload.tested_negative_bitmap.size() == 270u,
          "real C4 compact producer shape drift");
  payload.certified_candidate_count = span_accounted;
  payload.negative_certificate_identity = negative_certificate(
      payload.domain_identity, payload.tested_negative_bitmap,
      payload.tested_negative_count);

  for (std::uint32_t row = 0u; row < kRows; ++row) {
    const std::vector<std::uint32_t>& anchors = row_proposals[row];
    for (std::uint32_t ordinal = 0u; ordinal <= anchors.size(); ++ordinal) {
      lane::FrontierBracket bracket;
      bracket.row_ordinal = row;
      bracket.bracket_ordinal = ordinal;
      bracket.left_anchor_proposal = ordinal == 0u
          ? lane::kBoundaryAnchorProposal : anchors[ordinal - 1u];
      bracket.right_anchor_proposal = ordinal == anchors.size()
          ? lane::kBoundaryAnchorProposal : anchors[ordinal];
      bracket.left_offset = bracket.left_anchor_proposal ==
              lane::kBoundaryAnchorProposal
          ? corpus.scan_begin
          : payload.proposals[bracket.left_anchor_proposal].candidate_offset;
      bracket.right_offset = bracket.right_anchor_proposal ==
              lane::kBoundaryAnchorProposal
          ? corpus.scan_end
          : payload.proposals[bracket.right_anchor_proposal].candidate_offset;
      bracket.claimed_decision = exact_bracket_decision(
          corpus, corpus.rows[row], bracket, target_q48);
      if (bracket.claimed_decision ==
          lane::ExactBracketDecision::kQualifyingGap)
        ++payload.qualifying_bracket_count;
      bracket.certificate_identity =
          bracket_certificate(payload.domain_identity, bracket);
      payload.brackets.push_back(bracket);
    }
  }
  require(payload.brackets.size() == payload.proposals.size() + kRows,
          "real C4 bracket conservation drift");
  return payload;
}

class FixtureVerifier final : public lane::ExactFrontierVerifier {
 public:
  FixtureVerifier(const Corpus& corpus,
                  const ProducerState& state,
                  std::uint64_t domain_identity,
                  std::uint64_t target_q48)
      : corpus_(corpus), state_(state), domain_identity_(domain_identity),
        target_q48_(target_q48) {}

  lane::ExactCandidateDecision verify_candidate(
      const gm_gpu_job_v2&,
      const lane::AuthoritativeFrontierDomain&,
      const lane::FrontierProposal& proposal) const override {
    ++anchor_verifier_calls;
    if (proposal.row_ordinal >= corpus_.rows.size() ||
        proposal.candidate_ordinal >=
            corpus_.rows[proposal.row_ordinal].globals.size())
      return lane::ExactCandidateDecision::kUnknown;
    const std::uint32_t global = corpus_.rows[proposal.row_ordinal].globals[
        proposal.candidate_ordinal];
    const Record& record = corpus_.records[global];
    return mpz_probab_prime_p(record.modulus->value, 25) > 0
        ? lane::ExactCandidateDecision::kPrime
        : lane::ExactCandidateDecision::kComposite;
  }

  bool verify_tested_negative_bitmap(
      const gm_gpu_job_v2&,
      const lane::AuthoritativeFrontierDomain&,
      const std::vector<std::uint8_t>& bitmap,
      std::uint32_t count,
      std::uint64_t certificate_identity) const override {
    ++negative_replay_calls;
    if (bitmap.size() != (kRecords + 7u) / 8u ||
        certificate_identity != negative_certificate(
            domain_identity_, bitmap, count)) return false;
    std::uint32_t flat = 0u;
    std::uint32_t observed = 0u;
    for (const Row& row : corpus_.rows) {
      for (const std::uint32_t global : row.globals) {
        if (bit(bitmap, flat)) {
          const Record& record = corpus_.records[global];
          if (euler_jacobi_base2(record.modulus->value) ||
              mpz_probab_prime_p(record.modulus->value, 25) > 0)
            return false;
          ++observed;
        }
        ++flat;
      }
    }
    negative_moduli_audited = observed;
    return flat == kRecords && observed == count;
  }

  bool verify_certified_span(
      const gm_gpu_job_v2&,
      const lane::AuthoritativeFrontierDomain&,
      const lane::FrontierCertifiedSpan& span) const override {
    if (span.row_ordinal >= state_.terminals.size() ||
        span.candidate_count == 0u ||
        static_cast<std::uint64_t>(span.first_candidate_ordinal) +
                span.candidate_count >
            state_.terminals[span.row_ordinal].size()) return false;
    const Terminal kind =
        state_.terminals[span.row_ordinal][span.first_candidate_ordinal];
    if (kind != Terminal::kCertified && kind != Terminal::kFallback)
      return false;
    for (std::uint32_t i = 0u; i < span.candidate_count; ++i)
      if (state_.terminals[span.row_ordinal][
              span.first_candidate_ordinal + i] != kind) return false;
    return span.certificate_identity == span_certificate(
        domain_identity_, kind, span.row_ordinal,
        span.first_candidate_ordinal, span.candidate_count);
  }

  lane::ExactBracketDecision verify_bracket(
      const gm_gpu_job_v2&,
      const lane::AuthoritativeFrontierDomain&,
      const lane::FrontierBracket& bracket) const override {
    if (bracket.row_ordinal >= corpus_.rows.size() ||
        bracket.certificate_identity !=
            bracket_certificate(domain_identity_, bracket))
      return lane::ExactBracketDecision::kUnknown;
    return exact_bracket_decision(corpus_, corpus_.rows[bracket.row_ordinal],
                                  bracket, target_q48_);
  }

  mutable std::uint32_t anchor_verifier_calls = 0u;
  mutable std::uint32_t negative_replay_calls = 0u;
  mutable std::uint32_t negative_moduli_audited = 0u;

 private:
  const Corpus& corpus_;
  const ProducerState& state_;
  std::uint64_t domain_identity_;
  std::uint64_t target_q48_;
};

gm_gpu_result_v2 legacy_result(const gm_gpu_job_v2& job) {
  gm_gpu_result_v2 result{};
  result.struct_size = sizeof(result);
  result.abi_version = GM_GPU_ABI_V2;
  result.work = job.work;
  result.client_round_id = job.client_round_id;
  result.hazard_index = job.crt_geometry.hazard_index;
  result.scan_begin = job.crt_geometry.scan_begin;
  result.tested_end = job.crt_geometry.scan_end;
  result.resume_cursor = job.crt_geometry.scan_end;
  result.result_kind = GM_GPU_RESULT_ROUND_COMPLETE;
  result.result_flags = GM_GPU_RESULT_FLAG_TERMINAL |
      GM_GPU_RESULT_FLAG_CRT_EMPTY_ROW_DECISIONS;
  result.blocker_count = 1u;
  return result;
}

std::uint64_t terminal_digest(
    const Corpus& corpus,
    const std::vector<std::vector<Terminal>>& terminals) {
  std::uint64_t digest = kFnvOffset;
  for (std::uint32_t row = 0u; row < terminals.size(); ++row)
    for (std::uint32_t local = 0u; local < terminals[row].size(); ++local) {
      digest = mix64(digest, corpus.rows[row].hazard);
      digest = mix64(digest, local);
      digest = mix64(digest, corpus.records[
          corpus.rows[row].globals[local]].offset);
      digest = mix64(digest, static_cast<std::uint8_t>(terminals[row][local]));
    }
  return digest;
}

std::vector<std::vector<Terminal>> decode_terminals(
    const lane::ValidatedFrontierLane& validated,
    const Corpus& corpus,
    std::uint64_t domain_identity) {
  std::vector<std::vector<Terminal>> terminals(kRows);
  for (std::uint32_t row = 0u; row < kRows; ++row)
    terminals[row].assign(corpus.rows[row].globals.size(),
                          static_cast<Terminal>(0u));
  std::uint32_t flat = 0u;
  for (std::uint32_t row = 0u; row < kRows; ++row)
    for (std::uint32_t local = 0u; local < terminals[row].size();
         ++local, ++flat)
      if (bit(validated.tested_negative_bitmap, flat))
        terminals[row][local] = Terminal::kNegative;
  for (const lane::FrontierProposal& proposal : validated.proposals) {
    require(terminals[proposal.row_ordinal][proposal.candidate_ordinal] ==
                static_cast<Terminal>(0u),
            "decoded anchor duplicated terminal state");
    terminals[proposal.row_ordinal][proposal.candidate_ordinal] =
        Terminal::kAnchor;
  }
  for (const lane::FrontierCertifiedSpan& span : validated.certified_spans) {
    const Terminal candidates[2] = {
        Terminal::kCertified, Terminal::kFallback};
    Terminal kind = static_cast<Terminal>(0u);
    for (const Terminal candidate : candidates)
      if (span.certificate_identity == span_certificate(
              domain_identity, candidate, span.row_ordinal,
              span.first_candidate_ordinal, span.candidate_count))
        kind = candidate;
    require(kind != static_cast<Terminal>(0u),
            "decoded span certificate kind mismatch");
    for (std::uint32_t i = 0u; i < span.candidate_count; ++i) {
      Terminal& terminal = terminals[span.row_ordinal][
          span.first_candidate_ordinal + i];
      require(terminal == static_cast<Terminal>(0u),
              "decoded span duplicated terminal state");
      terminal = kind;
    }
  }
  for (const auto& row : terminals)
    require(std::find(row.begin(), row.end(), static_cast<Terminal>(0u)) ==
                row.end(),
            "decoded terminal ledger is incomplete");
  return terminals;
}

void require_fallback(const lane::FrontierHostOutcome& outcome,
                      lane::FailOpenReason reason,
                      const gm_gpu_result_v2& legacy,
                      const gm_gpu_result_v2& before) {
  require(!outcome.accepted && outcome.reason == reason &&
              outcome.legacy_empty_row_result == &legacy &&
              outcome.validated.proposals.empty() &&
              outcome.validated.brackets.empty() &&
              outcome.validated.certified_spans.empty() &&
              std::memcmp(&legacy, &before, sizeof(legacy)) == 0,
          "real C4 whole-job fallback contract failed");
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::filesystem::path fixture;
    if (argc == 1 && std::filesystem::exists(kDefaultFixture)) {
      fixture = kDefaultFixture;
    } else if (argc == 3 && std::string(argv[1]) == "--fixture") {
      fixture = argv[2];
    } else {
      std::cerr << "usage: gpu-crt-frontier-real-c4-fixture-contract-test "
                   "[--fixture FILE]\n";
      return 2;
    }
    const std::vector<unsigned char> bytes = read_fixture(fixture);
    require(sha256(bytes) == kFixtureSha256,
            "sealed C4 fixture SHA-256 mismatch");
    const Corpus corpus = parse_corpus(bytes);
    const std::uint64_t target_q48 = UINT64_C(22) << 48u;
    const OpenSelection selection = open_boundary_w3072(corpus, target_q48);
    const ProducerState producer_state = build_state(corpus, selection);
    const gm_gpu_job_v2 job = make_job(corpus, bytes);
    const lane::AuthoritativeFrontierDomain domain = make_domain(corpus);
    lane::FrontierProducerPayload payload = make_payload(
        job, domain, corpus, producer_state, target_q48);

    lane::FrontierLaneOptions options;
    options.enabled = true;
    gm_gpu_result_v2 encoded{};
    require(lane::encode_frontier_result(
                options, job, payload, &encoded),
            "real C4 producer payload did not fit ABI-v2");
    require(encoded.blocker_count * 4u <=
                GM_GPU_V2_COMPACT_CRT_PAYLOAD_BYTES,
            "real C4 producer payload overflowed ABI-v2");
    const gm_gpu_result_v2 legacy = legacy_result(job);
    const gm_gpu_result_v2 legacy_before = legacy;
    FixtureVerifier verifier(corpus, producer_state,
                             payload.domain_identity, target_q48);
    const lane::FrontierHostOutcome accepted =
        lane::validate_frontier_result_or_fallback(
            options, job, domain, encoded, verifier, legacy);
    require(accepted.accepted &&
                accepted.reason == lane::FailOpenReason::kNone &&
                accepted.legacy_empty_row_result == nullptr,
            "real C4 frontier lane was rejected");
    require(verifier.anchor_verifier_calls == 14u &&
                verifier.negative_replay_calls == 1u &&
                verifier.negative_moduli_audited ==
                    producer_state.negative_count,
            "real C4 host verifier physical count drift");

    const std::vector<std::vector<Terminal>> decoded = decode_terminals(
        accepted.validated, corpus, payload.domain_identity);
    const std::uint64_t gold_terminal_digest =
        terminal_digest(corpus, producer_state.terminals);
    const std::uint64_t decoded_terminal_digest =
        terminal_digest(corpus, decoded);
    require(decoded == producer_state.terminals &&
                decoded_terminal_digest == gold_terminal_digest,
            "real C4 ordered terminal ledger differs from exhaustive gold");

    std::uint32_t decoded_qualifying = 0u;
    std::uint32_t boundary_fallbacks = 0u;
    for (const lane::FrontierBracket& bracket :
         accepted.validated.brackets) {
      const lane::ExactBracketDecision exact = exact_bracket_decision(
          corpus, corpus.rows[bracket.row_ordinal], bracket, target_q48);
      require(exact == bracket.claimed_decision,
              "real C4 decoded gap ledger differs from exhaustive GMP gold");
      if (exact == lane::ExactBracketDecision::kQualifyingGap)
        ++decoded_qualifying;
      if (exact == lane::ExactBracketDecision::kExhaustiveFallback)
        ++boundary_fallbacks;
    }
    require(decoded_qualifying == payload.qualifying_bracket_count &&
                boundary_fallbacks == 15u,
            "real C4 gap/fallback conservation drift");

    gm_gpu_result_v2 stale = encoded;
    --stale.work.generation;
    require_fallback(lane::validate_frontier_result_or_fallback(
                         options, job, domain, stale, verifier, legacy),
                     lane::FailOpenReason::kStaleWork,
                     legacy, legacy_before);

    lane::FrontierProducerPayload false_anchor = payload;
    std::uint32_t false_row = UINT32_MAX;
    std::uint32_t false_local = UINT32_MAX;
    std::uint32_t false_flat = UINT32_MAX;
    std::uint32_t cursor = 0u;
    for (std::uint32_t row = 0u; row < kRows && false_row == UINT32_MAX;
         ++row) {
      for (std::uint32_t local = 0u;
           local < producer_state.terminals[row].size(); ++local, ++cursor) {
        if (producer_state.terminals[row][local] == Terminal::kNegative) {
          false_row = row;
          false_local = local;
          false_flat = cursor;
          break;
        }
      }
    }
    require(false_row != UINT32_MAX &&
                bit(false_anchor.tested_negative_bitmap, false_flat),
            "real C4 false-anchor injection source missing");
    set_bit(&false_anchor.tested_negative_bitmap, false_flat, false);
    --false_anchor.tested_negative_count;
    const std::uint32_t false_offset = corpus.records[
        corpus.rows[false_row].globals[false_local]].offset;
    lane::FrontierProposal injected{
        false_row, false_local, false_offset,
        lane::ExactCandidateDecision::kPrime};
    const auto insertion = std::lower_bound(
        false_anchor.proposals.begin(), false_anchor.proposals.end(),
        injected, [](const lane::FrontierProposal& left,
                     const lane::FrontierProposal& right) {
          return std::make_pair(left.row_ordinal, left.candidate_ordinal) <
              std::make_pair(right.row_ordinal, right.candidate_ordinal);
        });
    false_anchor.proposals.insert(insertion, injected);
    false_anchor.negative_certificate_identity = negative_certificate(
        false_anchor.domain_identity,
        false_anchor.tested_negative_bitmap,
        false_anchor.tested_negative_count);
    gm_gpu_result_v2 false_encoded{};
    require(lane::encode_frontier_result(
                options, job, false_anchor, &false_encoded),
            "real C4 false-anchor payload encoding failed");
    FixtureVerifier false_verifier(corpus, producer_state,
                                   payload.domain_identity, target_q48);
    require_fallback(lane::validate_frontier_result_or_fallback(
                         options, job, domain, false_encoded,
                         false_verifier, legacy),
                     lane::FailOpenReason::kExactDecisionMismatch,
                     legacy, legacy_before);

    require(std::memcmp(&legacy, &legacy_before, sizeof(legacy)) == 0,
            "real C4 gate mutated legacy result");
    std::cout << "status=EXACT_PASS"
              << " fixture_sha256=" << kFixtureSha256
              << " rows=" << corpus.rows.size()
              << " candidates=" << corpus.records.size()
              << " queried=" << selection.queried_count
              << " certified=" << selection.certified_count
              << " used_anchors=" << selection.anchor_count
              << " negative_audited="
              << verifier.negative_moduli_audited
              << " fallback_positive="
              << producer_state.fallback_positive_count
              << " spans=" << payload.certified_spans.size()
              << " brackets=" << payload.brackets.size()
              << " boundary_fallbacks=" << boundary_fallbacks
              << " qualifying_internal=" << decoded_qualifying
              << " payload_bytes=" << encoded.blocker_count * 4u
              << " terminal_fnv64=" << gold_terminal_digest
              << " stale_fallback=PASS"
              << " false_anchor_fallback=PASS"
              << " partial_publish=0"
              << " legacy_untouched=1"
              << " default_off=1"
              << " miner_e2e_claim=0\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "status=FAIL error=" << error.what() << '\n';
    return 1;
  }
}

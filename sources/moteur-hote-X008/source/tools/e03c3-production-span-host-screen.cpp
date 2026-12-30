// SPDX-License-Identifier: GPL-3.0-or-later
// Host screen for the E03c3 anchored-span frontier on the sealed production
// S512 CRT survivor corpus.  This is a causal screen, not an E2E claim.
#include "../src/MinimumMeritBatchedFrontier.h"

#include <gmp.h>

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace mm = gapminer::minimum_merit;

namespace {

constexpr std::size_t kFixtureBytes = 2355242u;
constexpr std::size_t kCommonBytes = 18122u;
constexpr std::size_t kRecordBytes = 1082u;
constexpr std::size_t kModulusOffset = 16u;
constexpr std::size_t kPassOffset = kRecordBytes - 4u;
constexpr std::size_t kModulusBytes = 96u;
constexpr std::uint32_t kExpectedRecords = 2160u;

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

std::uint32_t read_u32(const unsigned char* bytes) {
  return static_cast<std::uint32_t>(bytes[0]) |
      static_cast<std::uint32_t>(bytes[1]) << 8u |
      static_cast<std::uint32_t>(bytes[2]) << 16u |
      static_cast<std::uint32_t>(bytes[3]) << 24u;
}

std::vector<unsigned char> read_fixture(const char* path) {
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  require(stream.good(), "fixture open failed");
  require(stream.tellg() == static_cast<std::streamoff>(kFixtureBytes),
          "fixture byte length mismatch");
  stream.seekg(0);
  std::vector<unsigned char> bytes(kFixtureBytes);
  stream.read(reinterpret_cast<char*>(bytes.data()), bytes.size());
  require(stream.good(), "fixture read failed");
  return bytes;
}

void mpz_set_u64(mpz_t output, std::uint64_t value) {
  mpz_import(output, 1u, -1, sizeof(value), 0, 0, &value);
}

std::uint64_t mpz_get_u64(mpz_srcptr value) {
  std::uint64_t output = 0u;
  std::size_t count = 0u;
  mpz_export(&output, &count, -1, sizeof(output), 0, 0, value);
  require(count <= 1u, "mpz value does not fit uint64");
  return output;
}

std::uint64_t q48(std::uint64_t integer) {
  require(integer <= (std::numeric_limits<std::uint64_t>::max() >> 48u),
          "Q48 integer overflow");
  return integer << 48u;
}

void canonical_log2_q(mpz_t output, mpz_srcptr source, unsigned accuracy) {
  mpz_t temporary;
  mpz_t normalized;
  mpz_inits(temporary, normalized, nullptr);
  mpz_set(normalized, source);
  const std::uint64_t integer_log = mpz_sizeinbase(normalized, 2u) - 1u;
  mpz_set_u64(output, integer_log);
  unsigned bits = 0u;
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

std::uint64_t canonical_target_size(mpz_srcptr start,
                                    std::uint64_t merit_q48) {
  mpz_t logarithm;
  mpz_t difficulty;
  mpz_t divisor;
  mpz_inits(logarithm, difficulty, divisor, nullptr);
  canonical_log2_q(logarithm, start, 64u);
  mpz_set_u64(difficulty, merit_q48);
  require(mpz_set_str(divisor, "171547652b82fe1777d0ffda0d23a", 16) == 0,
          "canonical log2(e) constant rejected");
  mpz_mul(logarithm, logarithm, difficulty);
  mpz_fdiv_q(logarithm, logarithm, divisor);
  const std::uint64_t output = mpz_get_u64(logarithm);
  mpz_clears(divisor, difficulty, logarithm, nullptr);
  return output;
}

std::uint64_t safe_span(mpz_srcptr left, std::uint64_t merit_q48) {
  const std::uint64_t target = canonical_target_size(left, merit_q48);
  return (target > 2u ? target - 2u : 0u) & ~UINT64_C(1);
}

struct RangeData {
  mm::BatchedFrontierRange input;
  mpz_t left;
  mpz_t base;
  std::vector<std::uint8_t> truth;
  std::vector<std::vector<unsigned char>> moduli;

  RangeData() { mpz_inits(left, base, nullptr); }
  ~RangeData() { mpz_clears(base, left, nullptr); }
  RangeData(const RangeData&) = delete;
  RangeData& operator=(const RangeData&) = delete;
};

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 2) {
      std::cerr << "usage: e03c3-production-span-host-screen FIXTURE\n";
      return 2;
    }
    const std::vector<unsigned char> bytes = read_fixture(argv[1]);
    require(std::equal(bytes.begin(), bytes.begin() + 8u,
                       std::vector<unsigned char>{
                           'E','0','3','D','R','N','C','4'}.begin()),
            "fixture magic mismatch");
    require(read_u32(bytes.data() + 8u) == 1u &&
                read_u32(bytes.data() + 16u) == kExpectedRecords &&
                read_u32(bytes.data() + 36u) == kModulusBytes &&
                read_u32(bytes.data() + 40u) == 767u,
            "fixture header mismatch");
    const std::uint32_t first_hazard = read_u32(bytes.data() + 48u);
    const std::uint32_t scan_begin = read_u32(bytes.data() + 52u);
    const std::uint32_t scan_end = read_u32(bytes.data() + 56u);
    require(scan_begin < scan_end, "fixture scan geometry mismatch");

    std::vector<std::unique_ptr<RangeData>> ranges;
    mpz_t modulus;
    mpz_t coordinate;
    mpz_t delta;
    mpz_t edge;
    mpz_inits(modulus, coordinate, delta, edge, nullptr);
    std::uint32_t previous_row = (std::numeric_limits<std::uint32_t>::max)();
    for (std::uint32_t i = 0u; i < kExpectedRecords; ++i) {
      const std::size_t record = kCommonBytes + i * kRecordBytes;
      const std::uint32_t row = read_u32(bytes.data() + record);
      const std::uint32_t hazard = read_u32(bytes.data() + record + 4u);
      const std::uint32_t offset = read_u32(bytes.data() + record + 8u);
      const std::uint32_t pass = read_u32(bytes.data() + record + kPassOffset);
      require(hazard == first_hazard + row && pass <= 1u,
              "fixture record identity mismatch");
      mpz_import(modulus, kModulusBytes, -1, 1u, 0, 0,
                 bytes.data() + record + kModulusOffset);
      require(mpz_sizeinbase(modulus, 2u) == 768u && mpz_odd_p(modulus),
              "fixture modulus mismatch");
      if (ranges.empty() || row != previous_row) {
        require(ranges.empty() || row == previous_row + 1u,
                "fixture rows are not contiguous");
        ranges.emplace_back(new RangeData());
        RangeData& out = *ranges.back();
        out.input.identity = hazard;
        out.input.left_proof = mm::EndpointProof::exact_prime;
        out.input.right_proof = mm::EndpointProof::exact_prime;
        mpz_sub_ui(out.base, modulus, offset);
        mpz_add_ui(edge, out.base, scan_begin);
#if __GNU_MP_VERSION > 6 || \
    (__GNU_MP_VERSION == 6 && __GNU_MP_VERSION_MINOR >= 3)
        require(mpz_prevprime(out.left, edge) != 0,
                "left anchor construction failed");
#else
#error "E03c3 production span screen requires GMP 6.3 or newer"
#endif
        out.input.left_anchor = 0u;
        previous_row = row;
      }
      RangeData& out = *ranges.back();
      mpz_sub_ui(coordinate, modulus, offset);
      require(mpz_cmp(coordinate, out.base) == 0,
              "fixture row base drifted");
      mpz_sub(delta, modulus, out.left);
      require(mpz_fits_ulong_p(delta), "candidate coordinate overflow");
      const std::uint64_t position = mpz_get_u64(delta);
      require(out.input.candidates.empty() ||
                  position > out.input.candidates.back().position,
              "candidate coordinates are not strictly ordered");
      out.input.candidates.push_back({position, 0u});
      out.truth.push_back(static_cast<std::uint8_t>(pass));
      out.moduli.emplace_back(bytes.begin() + record + kModulusOffset,
                              bytes.begin() + record + kModulusOffset +
                                  kModulusBytes);
    }

    const std::uint64_t target_q48 = q48(22u);
    std::vector<mm::BatchedFrontierRange> inputs;
    std::uint64_t canonical_primes = 0u;
    for (std::size_t r = 0u; r < ranges.size(); ++r) {
      RangeData& data = *ranges[r];
      mpz_add_ui(edge, data.base, static_cast<unsigned long>(scan_end - 1u));
      mpz_nextprime(coordinate, edge);
      require(mpz_probab_prime_p(data.left, 25) > 0 &&
                  mpz_probab_prime_p(coordinate, 25) > 0,
              "anchor predicate rejected");
      mpz_sub(delta, coordinate, data.left);
      data.input.right_anchor = mpz_get_u64(delta);
      for (std::size_t i = 0u; i < data.moduli.size(); ++i) {
        mpz_import(modulus, kModulusBytes, -1, 1u, 0, 0,
                   data.moduli[i].data());
        const bool canonical = mpz_probab_prime_p(modulus, 25) > 0;
        require(canonical == (data.truth[i] != 0u),
                "Euler fixture differs from canonical prime predicate");
        canonical_primes += canonical;
      }
      inputs.push_back(data.input);
    }
    require(ranges.size() == 8u && canonical_primes == 104u,
            "production corpus identity mismatch");

    mpz_t left_coordinate;
    mpz_init(left_coordinate);
    const auto span_provider = [&](std::size_t range_index,
                                   std::uint64_t left) {
      require(range_index < ranges.size(), "safe-span range overflow");
      mpz_add_ui(left_coordinate, ranges[range_index]->left,
                 static_cast<unsigned long>(left));
      return mm::CertifiedCoordinateSpan{
          true, safe_span(left_coordinate, target_q48)};
    };
    const auto factor_validator = [](std::size_t, std::size_t,
                                     std::uint64_t, std::uint64_t) {
      return false;
    };
    const auto oracle = [&](const std::vector<mm::BatchedFrontierQuery>& q) {
      std::vector<std::uint8_t> answers;
      answers.reserve(q.size());
      for (const auto& query : q) {
        require(query.range_index < ranges.size() &&
                    query.candidate_index <
                        ranges[query.range_index]->truth.size(),
                "oracle query overflow");
        answers.push_back(
            ranges[query.range_index]->truth[query.candidate_index]);
      }
      return answers;
    };
    const mm::BatchedFrontierResult result =
        mm::certificate_first_batched_frontier(
            inputs, 4096u, 8u, span_provider, factor_validator, oracle);

    std::uint64_t expected_gaps = 0u;
    for (std::size_t r = 0u; r < ranges.size(); ++r) {
      std::vector<std::uint64_t> primes{0u};
      for (std::size_t i = 0u; i < ranges[r]->truth.size(); ++i) {
        if (ranges[r]->truth[i] != 0u)
          primes.push_back(inputs[r].candidates[i].position);
      }
      primes.push_back(inputs[r].right_anchor);
      std::vector<mm::CandidateGapBracket> expected;
      for (std::size_t i = 1u; i < primes.size(); ++i) {
        mpz_add_ui(left_coordinate, ranges[r]->left,
                   static_cast<unsigned long>(primes[i - 1u]));
        if (primes[i] - primes[i - 1u] >
            safe_span(left_coordinate, target_q48)) {
          expected.push_back({primes[i - 1u], primes[i]});
        }
      }
      require(expected == result.ranges[r].gaps_to_examine,
              "frontier gap ledger differs from exhaustive control");
      expected_gaps += expected.size();
    }
    require(result.stats.generated_candidates == kExpectedRecords &&
                result.stats.completed_candidates == kExpectedRecords &&
                result.stats.oracle_tested ==
                    result.stats.oracle_primes +
                        result.stats.oracle_composites &&
                result.stats.emitted_brackets == expected_gaps,
            "frontier conservation mismatch");
    const double reduction = static_cast<double>(kExpectedRecords) /
        static_cast<double>(result.stats.oracle_tested);
    std::cout << "E03C3_PRODUCTION_SPAN_HOST status=EXACT_PASS"
              << " rows=" << ranges.size()
              << " sieve_survivors=" << kExpectedRecords
              << " canonical_primes=" << canonical_primes
              << " frontier_prp=" << result.stats.oracle_tested
              << " avoided_prp="
              << kExpectedRecords - result.stats.oracle_tested
              << " prp_reduction_x=" << reduction
              << " batches=" << result.stats.batch_launches
              << " max_batch=" << result.stats.maximum_batch
              << " certified_brackets="
              << result.stats.certified_brackets
              << " emitted_gaps=" << result.stats.emitted_brackets
              << " mismatches=0 drops=0 duplicates=0"
              << " e2e_claim=0\n";
    mpz_clear(left_coordinate);
    mpz_clears(edge, delta, coordinate, modulus, nullptr);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "E03C3_PRODUCTION_SPAN_HOST FAIL " << error.what() << '\n';
    return 1;
  }
}

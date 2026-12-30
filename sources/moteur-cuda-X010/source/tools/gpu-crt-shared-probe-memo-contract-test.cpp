// SPDX-License-Identifier: GPL-3.0-or-later
// Standalone R-023 falsifier. This is component evidence, never E2E.
#include "../src/gpu/integration/GpuCrtSharedProbeMemo.h"

#include <gmp.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

namespace memo = gapminer::gpu::shared_probe_memo;

namespace {

constexpr std::size_t kFixtureBytes = 2355242u;
constexpr std::size_t kCommonBytes = 18122u;
constexpr std::size_t kRecordBytes = 1082u;
constexpr std::size_t kModulusOffset = 16u;
constexpr std::size_t kPassOffset = kRecordBytes - 4u;
constexpr std::size_t kModulusBytes = 96u;
constexpr std::uint32_t kExpectedRecords = 2160u;
constexpr std::uint32_t kWindow = 3072u;
constexpr std::uint64_t kGeneration = UINT64_C(0xE03C300000000001);
constexpr std::uint32_t kPredicateBase2 = 2u;
constexpr std::uint32_t kBackendAuthenticatedCgbn = 1u;
constexpr std::uint32_t kSemanticVersion = 1u;

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

std::uint32_t read_u32(const std::uint8_t* bytes) noexcept {
  return static_cast<std::uint32_t>(bytes[0]) |
      (static_cast<std::uint32_t>(bytes[1]) << 8u) |
      (static_cast<std::uint32_t>(bytes[2]) << 16u) |
      (static_cast<std::uint32_t>(bytes[3]) << 24u);
}

std::vector<std::uint8_t> read_fixture(const char* path) {
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  require(stream.good(), "fixture open failed");
  require(stream.tellg() == static_cast<std::streamoff>(kFixtureBytes),
          "fixture byte length mismatch");
  stream.seekg(0);
  std::vector<std::uint8_t> bytes(kFixtureBytes);
  stream.read(reinterpret_cast<char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
  require(stream.good(), "fixture read failed");
  return bytes;
}

std::uint64_t fnv64(const void* data, std::size_t size) noexcept {
  const auto* bytes = static_cast<const std::uint8_t*>(data);
  std::uint64_t hash = UINT64_C(1469598103934665603);
  for (std::size_t i = 0u; i < size; ++i) {
    hash ^= bytes[i];
    hash *= UINT64_C(1099511628211);
  }
  return hash;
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

struct Candidate {
  std::uint32_t offset = 0u;
  bool canonical_prime = false;
  std::array<std::uint8_t, kModulusBytes> modulus{};
};

struct Row {
  std::uint32_t row_index = 0u;
  std::uint32_t hazard = 0u;
  mpz_t base;
  std::vector<Candidate> candidates;
  Row() { mpz_init(base); }
  ~Row() { mpz_clear(base); }
  Row(const Row&) = delete;
  Row& operator=(const Row&) = delete;
};

struct LogicalProbe {
  std::size_t row = 0u;
  std::size_t candidate = 0u;
};

std::vector<std::size_t> center_out(const Row& row, std::uint64_t begin,
                                    std::uint64_t end) {
  std::vector<std::size_t> in_window;
  for (std::size_t i = 0u; i < row.candidates.size(); ++i) {
    const std::uint64_t position = row.candidates[i].offset;
    if (position >= begin && position < end) in_window.push_back(i);
  }
  std::vector<std::size_t> order;
  if (in_window.empty()) return order;
  const std::size_t middle = in_window.size() / 2u;
  order.push_back(in_window[middle]);
  for (std::size_t distance = 1u; distance < in_window.size(); ++distance) {
    if (middle >= distance) order.push_back(in_window[middle - distance]);
    if (middle + distance < in_window.size())
      order.push_back(in_window[middle + distance]);
  }
  return order;
}

std::vector<LogicalProbe> build_w3072_queries(
    const std::vector<std::unique_ptr<Row>>& rows,
    std::uint32_t scan_begin, std::uint32_t scan_end) {
  const std::uint64_t target_q48 = q48(22u);
  std::vector<LogicalProbe> output;
  mpz_t coordinate;
  mpz_init(coordinate);
  for (std::size_t r = 0u; r < rows.size(); ++r) {
    const Row& row = *rows[r];
    std::uint64_t conservative_span =
        (std::numeric_limits<std::uint64_t>::max)();
    for (const Candidate& candidate : row.candidates) {
      if (!candidate.canonical_prime) continue;
      mpz_add_ui(coordinate, row.base, candidate.offset);
      conservative_span =
          std::min(conservative_span, safe_span(coordinate, target_q48));
    }
    std::vector<bool> queried(row.candidates.size(), false);
    const auto mark = [&](std::size_t index) {
      if (!queried[index]) {
        queried[index] = true;
        output.push_back({r, index});
      }
    };
    const auto exhaustive = [&]() {
      for (std::size_t i = 0u; i < row.candidates.size(); ++i) mark(i);
    };
    if (conservative_span ==
            (std::numeric_limits<std::uint64_t>::max)() ||
        2u * kWindow > conservative_span) {
      exhaustive();
      continue;
    }
    const std::uint64_t scan_width =
        static_cast<std::uint64_t>(scan_end) - scan_begin;
    const std::uint64_t stride = std::min<std::uint64_t>(
        conservative_span - kWindow, scan_width - kWindow);
    require(stride != 0u, "zero anchor stride");
    std::vector<std::size_t> selected;
    bool missing = false;
    for (std::uint64_t begin = scan_begin;
         begin + kWindow <= scan_end; begin += stride) {
      const std::vector<std::size_t> order =
          center_out(row, begin, begin + kWindow);
      std::size_t anchor = row.candidates.size();
      for (const std::size_t index : order) {
        mark(index);
        if (row.candidates[index].canonical_prime) {
          anchor = index;
          break;
        }
      }
      if (anchor == row.candidates.size()) {
        missing = true;
        break;
      }
      selected.push_back(anchor);
      if (begin > scan_end - kWindow - stride) break;
    }
    if (missing || selected.size() < 2u) {
      exhaustive();
      continue;
    }
    std::sort(selected.begin(), selected.end(), [&](std::size_t left,
                                                     std::size_t right) {
      return row.candidates[left].offset < row.candidates[right].offset;
    });
    selected.erase(std::unique(selected.begin(), selected.end()),
                   selected.end());
    if (selected.size() < 2u) {
      exhaustive();
      continue;
    }
    const std::uint32_t first = row.candidates[selected.front()].offset;
    const std::uint32_t last = row.candidates[selected.back()].offset;
    for (std::size_t i = 0u; i < row.candidates.size(); ++i) {
      const std::uint32_t offset = row.candidates[i].offset;
      if (offset < first || offset > last) mark(i);
    }
  }
  mpz_clear(coordinate);
  return output;
}

memo::ProbeKey make_key(const Row& row, const Candidate& candidate,
                        std::uint64_t work_identity,
                        std::uint32_t scan_begin,
                        std::uint32_t scan_end) {
  memo::ProbeKey key;
  key.generation = kGeneration;
  key.work_identity = work_identity;
  key.crt_identity = (static_cast<std::uint64_t>(row.hazard) << 32u) |
      (static_cast<std::uint64_t>(row.row_index) + 1u);
  key.domain_identity = key.crt_identity ^
      (static_cast<std::uint64_t>(scan_begin) << 16u) ^ scan_end;
  key.predicate_id = kPredicateBase2;
  key.backend_id = kBackendAuthenticatedCgbn;
  key.semantic_version = kSemanticVersion;
  key.value_size = static_cast<std::uint32_t>(candidate.modulus.size());
  std::copy(candidate.modulus.begin(), candidate.modulus.end(),
            key.value.begin());
  return key;
}

memo::ProbeAnswer answer_for(const memo::ProbeKey& key, bool positive) {
  return {key, positive ? memo::ProbeVerdict::provisional_positive
                        : memo::ProbeVerdict::authenticated_composite,
          true};
}

void require_fallback_without_publish(const memo::GpuCrtSharedProbeMemo& memoizer,
                                      memo::FallbackReason reason) {
  const memo::MemoSummary summary = memoizer.summary();
  require(summary.status == memo::MemoStatus::fallback,
          "hostile transaction did not fall back");
  require(summary.fallback_reason == reason,
          "hostile transaction fallback reason mismatch");
  require(memoizer.terminals().empty(),
          "hostile transaction partially published terminals");
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 2) {
      std::cerr << "usage: gpu-crt-shared-probe-memo-contract-test FIXTURE\n";
      return 2;
    }
    const std::vector<std::uint8_t> bytes = read_fixture(argv[1]);
    const std::array<std::uint8_t, 8u> magic = {
        {'E', '0', '3', 'D', 'R', 'N', 'C', '4'}};
    require(std::equal(magic.begin(), magic.end(), bytes.begin()),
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
    const std::uint64_t work_identity = fnv64(bytes.data(), kCommonBytes);
    require(work_identity != 0u, "zero work identity");

    std::vector<std::unique_ptr<Row>> rows;
    mpz_t modulus;
    mpz_init(modulus);
    std::uint32_t previous_row =
        (std::numeric_limits<std::uint32_t>::max)();
    std::uint64_t canonical_primes = 0u;
    for (std::uint32_t i = 0u; i < kExpectedRecords; ++i) {
      const std::size_t record = kCommonBytes +
          static_cast<std::size_t>(i) * kRecordBytes;
      const std::uint32_t row_index = read_u32(bytes.data() + record);
      const std::uint32_t hazard = read_u32(bytes.data() + record + 4u);
      const std::uint32_t offset = read_u32(bytes.data() + record + 8u);
      const std::uint32_t pass = read_u32(bytes.data() + record + kPassOffset);
      require(hazard == first_hazard + row_index && pass <= 1u,
              "fixture record identity mismatch");
      mpz_import(modulus, kModulusBytes, -1, 1u, 0, 0,
                 bytes.data() + record + kModulusOffset);
      const bool canonical = mpz_probab_prime_p(modulus, 25) > 0;
      require(canonical == (pass != 0u),
              "fixture predicate mismatch against GMP");
      if (rows.empty() || row_index != previous_row) {
        require(rows.empty() || row_index == previous_row + 1u,
                "fixture rows are not contiguous");
        rows.emplace_back(new Row());
        rows.back()->row_index = row_index;
        rows.back()->hazard = hazard;
        mpz_sub_ui(rows.back()->base, modulus, offset);
        previous_row = row_index;
      }
      Candidate candidate;
      candidate.offset = offset;
      candidate.canonical_prime = canonical;
      std::copy_n(bytes.data() + record + kModulusOffset, kModulusBytes,
                  candidate.modulus.begin());
      rows.back()->candidates.push_back(candidate);
      canonical_primes += canonical ? 1u : 0u;
    }
    mpz_clear(modulus);
    require(rows.size() == 8u && canonical_primes == 104u,
            "production corpus identity mismatch");

    const std::vector<LogicalProbe> queries =
        build_w3072_queries(rows, scan_begin, scan_end);
    require(queries.size() == 920u, "W3072 physical query identity mismatch");
    memo::GpuCrtSharedProbeMemo memoizer({4096u, 4096u, 64u});
    std::atomic<bool> add_ok{true};
    std::vector<std::thread> workers;
    constexpr std::size_t kWorkers = 4u;
    for (std::size_t worker = 0u; worker < kWorkers; ++worker) {
      workers.emplace_back([&, worker]() {
        for (std::size_t i = worker; i < queries.size(); i += kWorkers) {
          const LogicalProbe logical = queries[i];
          const Row& row = *rows[logical.row];
          const Candidate& candidate = row.candidates[logical.candidate];
          memo::ProbeRequest request;
          request.key = make_key(row, candidate, work_identity,
                                 scan_begin, scan_end);
          request.request_ordinal = i;
          request.range_identity = request.key.crt_identity;
          request.candidate_index =
              static_cast<std::uint32_t>(logical.candidate);
          if (!memoizer.add_request(request)) add_ok.store(false);
        }
      });
    }
    for (std::thread& worker : workers) worker.join();
    require(add_ok.load(), "concurrent request ingestion failed");
    require(memoizer.seal(), "C4 memo seal failed");
    memo::MemoSummary summary = memoizer.summary();
    require(summary.total_requests == 920u && summary.unique_probes == 920u &&
                summary.aliases_saved == 0u,
            "C4 alias census mismatch");

    std::map<memo::ProbeKey, bool> gold_verdicts;
    std::vector<memo::ProbeTerminal> gold_terminals;
    gold_terminals.reserve(queries.size());
    for (std::size_t i = 0u; i < queries.size(); ++i) {
      const LogicalProbe logical = queries[i];
      const Row& row = *rows[logical.row];
      const Candidate& candidate = row.candidates[logical.candidate];
      const memo::ProbeKey key = make_key(row, candidate, work_identity,
                                          scan_begin, scan_end);
      gold_verdicts.emplace(key, candidate.canonical_prime);
      gold_terminals.push_back(
          {key, i, key.crt_identity,
           static_cast<std::uint32_t>(logical.candidate),
           candidate.canonical_prime
               ? memo::ProbeVerdict::provisional_positive
               : memo::ProbeVerdict::authenticated_composite});
    }
    require(gold_verdicts.size() == queries.size(),
            "C4 exact key collision");
    std::vector<memo::ProbeAnswer> answers;
    const std::vector<memo::ProbeKey> unique = memoizer.unique_probes();
    answers.reserve(unique.size());
    for (auto iterator = unique.rbegin(); iterator != unique.rend(); ++iterator) {
      const auto found = gold_verdicts.find(*iterator);
      require(found != gold_verdicts.end(), "C4 unique key escaped gold");
      answers.push_back(answer_for(*iterator, found->second));
    }
    require(memoizer.commit(kGeneration, work_identity, answers),
            "C4 answer commit failed");
    const std::vector<memo::ProbeTerminal> terminals = memoizer.terminals();
    require(terminals == gold_terminals, "C4 ordered terminal ledger mismatch");
    summary = memoizer.summary();
    require(summary.terminal_digest == memo::digest_terminals(gold_terminals),
            "C4 terminal digest mismatch");

    // The memo mechanism itself must conserve multiple logical aliases even
    // though the real W3072 payload below contains none.
    memo::GpuCrtSharedProbeMemo alias_contract({8u, 8u, 4u});
    const memo::ProbeKey alias_key = gold_terminals.front().key;
    for (std::uint32_t i = 0u; i < 3u; ++i) {
      memo::ProbeRequest request;
      request.key = alias_key;
      request.request_ordinal = i;
      request.range_identity = UINT64_C(0xA1100000) + i;
      request.candidate_index = i;
      require(alias_contract.add_request(request),
              "alias contract request rejected");
    }
    require(alias_contract.seal(), "alias contract seal failed");
    const memo::MemoSummary alias_summary = alias_contract.summary();
    require(alias_summary.total_requests == 3u &&
                alias_summary.unique_probes == 1u &&
                alias_summary.aliases_saved == 2u,
            "alias contract did not coalesce exact keys");
    require(alias_contract.commit(
                kGeneration, work_identity,
                {answer_for(alias_key, gold_verdicts.at(alias_key))}) &&
                alias_contract.terminals().size() == 3u,
            "alias contract conservation failed");

    // Hostile stale transaction: no partial terminal may survive.
    memo::GpuCrtSharedProbeMemo stale({2u, 2u, 2u});
    memo::ProbeRequest one;
    one.key = alias_key;
    one.request_ordinal = 0u;
    one.range_identity = 1u;
    require(stale.add_request(one) && stale.seal(),
            "stale setup failed");
    require(!stale.commit(kGeneration + 1u, work_identity,
                          {answer_for(alias_key, false)}),
            "stale transaction committed");
    require_fallback_without_publish(stale,
                                     memo::FallbackReason::stale_transaction);

    // Hostile key mismatch: an answer from another backend must invalidate the
    // whole transaction rather than leak a partial scatter.
    memo::GpuCrtSharedProbeMemo mismatch({2u, 2u, 2u});
    require(mismatch.add_request(one) && mismatch.seal(),
            "mismatch setup failed");
    memo::ProbeKey wrong_key = alias_key;
    ++wrong_key.backend_id;
    require(!mismatch.commit(kGeneration, work_identity,
                             {answer_for(wrong_key, false)}),
            "mismatched answer committed");
    require_fallback_without_publish(
        mismatch, memo::FallbackReason::answer_key_mismatch);

    // Hostile capacity overflow must poison the transaction before sealing.
    memo::GpuCrtSharedProbeMemo overflow({1u, 1u, 1u});
    require(overflow.add_request(one), "overflow first request failed");
    memo::ProbeRequest two = one;
    two.request_ordinal = 1u;
    two.range_identity = 2u;
    require(!overflow.add_request(two), "overflow was accepted");
    require_fallback_without_publish(
        overflow, memo::FallbackReason::capacity_overflow);

    const double alias_density = summary.total_requests == 0u
        ? 0.0
        : static_cast<double>(summary.aliases_saved) /
              static_cast<double>(summary.total_requests);
    const double call_reduction = summary.unique_probes == 0u
        ? 0.0
        : static_cast<double>(summary.total_requests) /
              static_cast<double>(summary.unique_probes);
    std::cout << std::fixed << std::setprecision(6)
              << "R023_SHARED_PROBE_MEMO status=EXACT_PASS"
              << " fixture_records=" << kExpectedRecords
              << " rows=" << rows.size()
              << " window=" << kWindow
              << " total_requests=" << summary.total_requests
              << " unique_probes=" << summary.unique_probes
              << " aliases_saved=" << summary.aliases_saved
              << " alias_density=" << alias_density
              << " prp_calls_saved=" << summary.aliases_saved
              << " call_reduction_x=" << call_reduction
              << " terminal_digest=" << summary.terminal_digest
              << " alias_contract_saved=" << alias_summary.aliases_saved
              << " stale_fallback=1 mismatch_fallback=1 overflow_fallback=1"
              << " partial_publish=0"
              << " decision=REJECT_C4_NO_PRODUCTION_HOOK"
              << " e2e_claim=0\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "R023_SHARED_PROBE_MEMO FAIL " << error.what() << '\n';
    return 1;
  }
}


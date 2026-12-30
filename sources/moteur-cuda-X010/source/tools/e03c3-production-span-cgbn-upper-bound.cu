// SPDX-License-Identifier: GPL-3.0-or-later
// E03c3 same-work CGBN upper-bound screen.
//
// This deliberately reuses the sealed E03DRNC4 parser and the exact CGBN
// Euler/Jacobi primitive from the E03d control.  It derives the queried subset
// by executing MinimumMeritBatchedFrontier on the authenticated production
// coordinates, then compares:
//
//   OFF: CGBN over all 2,160 production moduli
//   ON:  CGBN over only the deterministically queried production moduli
//
// Selection/packing and the production scheduler are intentionally outside the
// timed region.  Consequently this is a kernel upper bound, never an E2E claim.

#define main e03d_cgbn_control_embedded_main
#include "e03d-cgbn-full-corpus-control.cu"
#undef main

#include "../src/MinimumMeritBatchedFrontier.h"

#include <limits>
#include <numeric>
#include <utility>

namespace mm = gapminer::minimum_merit;

namespace {

constexpr std::size_t kE03c3CommonBytes = 18122u;
constexpr std::size_t kE03c3RecordBytes = 1082u;
constexpr std::size_t kE03c3ModulusOffset = 16u;
constexpr std::size_t kE03c3PassOffset = kE03c3RecordBytes - 4u;
constexpr std::size_t kE03c3ModulusBytes = 96u;
constexpr std::uint32_t kE03c3ExpectedRecords = 2160u;
constexpr std::size_t kE03c3ExpectedQueries = 318u;
constexpr std::size_t kE03c3TimingRounds = 3u;
constexpr std::uint32_t kE03c3DefaultReplicas = 128u;

void e03c3_mpz_set_u64(mpz_t output, std::uint64_t value) {
  mpz_import(output, 1u, -1, sizeof(value), 0, 0, &value);
}

std::uint64_t e03c3_mpz_get_u64(mpz_srcptr value) {
  std::uint64_t output = 0u;
  std::size_t count = 0u;
  mpz_export(&output, &count, -1, sizeof(output), 0, 0, value);
  require(count <= 1u, "E03c3 mpz value does not fit uint64");
  return output;
}

std::uint64_t e03c3_q48(std::uint64_t integer) {
  require(integer <= (std::numeric_limits<std::uint64_t>::max() >> 48u),
          "E03c3 Q48 integer overflow");
  return integer << 48u;
}

void e03c3_canonical_log2_q(mpz_t output, mpz_srcptr source,
                            unsigned accuracy) {
  mpz_t temporary;
  mpz_t normalized;
  mpz_inits(temporary, normalized, nullptr);
  mpz_set(normalized, source);
  const std::uint64_t integer_log = mpz_sizeinbase(normalized, 2u) - 1u;
  e03c3_mpz_set_u64(output, integer_log);
  unsigned bits = 0u;
  const mp_bitcnt_t shift =
      static_cast<mp_bitcnt_t>(accuracy + integer_log);
  mpz_mul_2exp(output, output, accuracy);
  mpz_mul_2exp(normalized, normalized, accuracy);
  for (;;) {
    mpz_fdiv_q_2exp(temporary, normalized, shift);
    while (e03c3_mpz_get_u64(temporary) < 2u && bits <= accuracy) {
      mpz_mul(normalized, normalized, normalized);
      mpz_fdiv_q_2exp(normalized, normalized, shift);
      mpz_fdiv_q_2exp(temporary, normalized, shift);
      ++bits;
    }
    if (bits > accuracy)
      break;
    mpz_set_ui(temporary, 1u);
    mpz_mul_2exp(temporary, temporary, accuracy - bits);
    mpz_add(output, output, temporary);
    mpz_fdiv_q_2exp(normalized, normalized, 1u);
  }
  mpz_clears(normalized, temporary, nullptr);
}

std::uint64_t e03c3_canonical_target_size(mpz_srcptr start,
                                           std::uint64_t merit_q48) {
  mpz_t logarithm;
  mpz_t difficulty;
  mpz_t divisor;
  mpz_inits(logarithm, difficulty, divisor, nullptr);
  e03c3_canonical_log2_q(logarithm, start, 64u);
  e03c3_mpz_set_u64(difficulty, merit_q48);
  require(mpz_set_str(divisor, "171547652b82fe1777d0ffda0d23a", 16) == 0,
          "E03c3 canonical log2(e) constant rejected");
  mpz_mul(logarithm, logarithm, difficulty);
  mpz_fdiv_q(logarithm, logarithm, divisor);
  const std::uint64_t output = e03c3_mpz_get_u64(logarithm);
  mpz_clears(divisor, difficulty, logarithm, nullptr);
  return output;
}

std::uint64_t e03c3_safe_span(mpz_srcptr left,
                              std::uint64_t merit_q48) {
  const std::uint64_t target =
      e03c3_canonical_target_size(left, merit_q48);
  return (target > 2u ? target - 2u : 0u) & ~UINT64_C(1);
}

struct E03c3RangeData {
  mm::BatchedFrontierRange input;
  mpz_t left;
  mpz_t base;
  std::vector<std::size_t> global_indices;

  E03c3RangeData() { mpz_inits(left, base, nullptr); }
  ~E03c3RangeData() { mpz_clears(base, left, nullptr); }
  E03c3RangeData(const E03c3RangeData&) = delete;
  E03c3RangeData& operator=(const E03c3RangeData&) = delete;
};

struct E03c3RunResult {
  double gpu_ms = 0.0;
  double wall_ms = 0.0;
  std::uint64_t decision_fnv64 = UINT64_C(1469598103934665603);
  std::uint64_t passes = 0u;
  std::vector<unsigned char> results;
};

E03c3RunResult e03c3_run_grid(
    std::uint64_t repeats, std::uint32_t count,
    cgbn_mem_t<kBits>* d_moduli, unsigned char* d_results,
    const std::vector<unsigned char>& expected) {
  require(count > 0u && expected.size() == count,
          "E03c3 run-grid shape mismatch");
  cuda_require(cudaMemset(d_results, 0xff, count),
               "cudaMemset E03c3 results");
  CudaEvent start;
  CudaEvent stop;
  cuda_require(cudaEventRecord(start.value), "cudaEventRecord E03c3 start");
  const auto wall_begin = std::chrono::steady_clock::now();
  constexpr std::uint32_t instances_per_block = kBlockThreads / kTpi;
  const std::uint32_t blocks =
      (count + instances_per_block - 1u) / instances_per_block;
  for (std::uint64_t repeat = 0u; repeat < repeats; ++repeat)
    cgbn_full_corpus_kernel<<<blocks, kBlockThreads>>>(
        d_moduli, d_results, count);
  cuda_require(cudaGetLastError(), "E03c3 CGBN launch");
  cuda_require(cudaEventRecord(stop.value), "cudaEventRecord E03c3 stop");
  cuda_require(cudaEventSynchronize(stop.value),
               "cudaEventSynchronize E03c3 stop");
  const auto wall_end = std::chrono::steady_clock::now();
  float elapsed_ms = 0.0f;
  cuda_require(cudaEventElapsedTime(&elapsed_ms, start.value, stop.value),
               "cudaEventElapsedTime E03c3");
  E03c3RunResult output{};
  output.gpu_ms = elapsed_ms;
  output.wall_ms = std::chrono::duration<double, std::milli>(
      wall_end - wall_begin).count();
  output.results.resize(count);
  cuda_require(cudaMemcpy(output.results.data(), d_results, count,
                          cudaMemcpyDeviceToHost),
               "cudaMemcpy E03c3 results D2H");
  for (std::size_t index = 0u; index < output.results.size(); ++index) {
    require(output.results[index] <= 1u &&
                output.results[index] == expected[index],
            "E03c3 CGBN decision mismatch");
    output.passes += output.results[index];
    output.decision_fnv64 ^= output.results[index];
    output.decision_fnv64 *= UINT64_C(1099511628211);
  }
  return output;
}

std::uint64_t e03c3_indices_fnv64(
    const std::vector<std::size_t>& indices) {
  std::uint64_t digest = UINT64_C(1469598103934665603);
  for (const std::size_t index : indices) {
    const std::uint64_t value = static_cast<std::uint64_t>(index);
    for (unsigned byte = 0u; byte < 8u; ++byte) {
      digest ^= (value >> (byte * 8u)) & UINT64_C(0xff);
      digest *= UINT64_C(1099511628211);
    }
  }
  return digest;
}

double e03c3_median(std::vector<double> values) {
  require(!values.empty(), "E03c3 empty timing vector");
  std::sort(values.begin(), values.end());
  return values[values.size() / 2u];
}

struct E03c3OpenBoundarySelection {
  std::vector<std::size_t> indices;
  std::uint64_t anchors = 0u;
  std::uint64_t verifier_calls = 0u;
  std::uint64_t certified = 0u;
  std::uint64_t covered_rows = 0u;
  std::uint64_t fallback_rows = 0u;
  std::uint64_t missing_windows = 0u;
};

std::uint32_t e03c3_fixture_offset(
    const std::vector<unsigned char>& bytes, std::size_t global) {
  require(global < kE03c3ExpectedRecords,
          "E03c3 open-boundary global index overflow");
  return read_u32(bytes.data() + kE03c3CommonBytes +
                  global * kE03c3RecordBytes + 8u);
}

std::vector<std::size_t> e03c3_center_out_window(
    const E03c3RangeData& range,
    const std::vector<unsigned char>& bytes,
    std::uint64_t begin, std::uint64_t end) {
  std::vector<std::size_t> members;
  for (std::size_t local = 0u; local < range.global_indices.size(); ++local) {
    const std::uint32_t offset =
        e03c3_fixture_offset(bytes, range.global_indices[local]);
    if (offset >= begin && offset < end) members.push_back(local);
  }
  std::vector<std::size_t> order;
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

E03c3OpenBoundarySelection e03c3_open_boundary_w3072(
    const std::vector<std::unique_ptr<E03c3RangeData>>& ranges,
    const Corpus& corpus, const std::vector<unsigned char>& bytes,
    std::uint32_t scan_begin, std::uint32_t scan_end,
    std::uint64_t target_q48) {
  constexpr std::uint32_t kWindow = 3072u;
  E03c3OpenBoundarySelection output;
  mpz_t coordinate;
  mpz_init(coordinate);
  for (const auto& owned : ranges) {
    const E03c3RangeData& range = *owned;
    std::uint64_t conservative_span = UINT64_MAX;
    for (const std::size_t global : range.global_indices) {
      if (corpus.expected[global] == 0u) continue;
      mpz_add_ui(coordinate, range.base,
                 e03c3_fixture_offset(bytes, global));
      conservative_span = std::min(
          conservative_span, e03c3_safe_span(coordinate, target_q48));
    }
    const std::uint64_t scan_width =
        static_cast<std::uint64_t>(scan_end) - scan_begin;
    if (conservative_span == UINT64_MAX) {
      output.indices.insert(output.indices.end(),
                            range.global_indices.begin(),
                            range.global_indices.end());
      ++output.fallback_rows;
      ++output.missing_windows;
      continue;
    }
    require(2u * kWindow <= conservative_span &&
                scan_width > kWindow,
            "E03c3 open-boundary W3072 geometry unsupported");
    const std::uint64_t stride = std::min<std::uint64_t>(
        conservative_span - kWindow, scan_width - kWindow);
    require(stride != 0u, "E03c3 open-boundary zero stride");

    std::vector<unsigned char> queried(range.global_indices.size(), 0u);
    std::vector<std::size_t> anchors;
    bool missing = false;
    for (std::uint64_t begin = scan_begin;
         begin + kWindow <= scan_end; begin += stride) {
      const std::vector<std::size_t> order = e03c3_center_out_window(
          range, bytes, begin, begin + kWindow);
      std::size_t anchor = range.global_indices.size();
      for (const std::size_t local : order) {
        queried[local] = 1u;
        if (corpus.expected[range.global_indices[local]] != 0u) {
          anchor = local;
          break;
        }
      }
      if (anchor == range.global_indices.size()) {
        missing = true;
        ++output.missing_windows;
        break;
      }
      anchors.push_back(anchor);
      if (begin > scan_end - kWindow - stride) break;
    }
    if (missing || anchors.size() < 2u) {
      std::fill(queried.begin(), queried.end(), 1u);
      ++output.fallback_rows;
    } else {
      std::sort(anchors.begin(), anchors.end(), [&](std::size_t left,
                                                     std::size_t right) {
        return e03c3_fixture_offset(bytes, range.global_indices[left]) <
               e03c3_fixture_offset(bytes, range.global_indices[right]);
      });
      anchors.erase(std::unique(anchors.begin(), anchors.end()), anchors.end());
      require(anchors.size() >= 2u,
              "E03c3 open-boundary anchor collapse");
      output.anchors += anchors.size();
      output.verifier_calls += anchors.size();
      ++output.covered_rows;
      const std::uint32_t first = e03c3_fixture_offset(
          bytes, range.global_indices[anchors.front()]);
      const std::uint32_t last = e03c3_fixture_offset(
          bytes, range.global_indices[anchors.back()]);
      for (std::size_t local = 0u; local < queried.size(); ++local) {
        const std::uint32_t offset = e03c3_fixture_offset(
            bytes, range.global_indices[local]);
        if (offset < first || offset > last) queried[local] = 1u;
      }
      for (std::size_t i = 1u; i < anchors.size(); ++i) {
        const std::uint32_t left = e03c3_fixture_offset(
            bytes, range.global_indices[anchors[i - 1u]]);
        const std::uint32_t right = e03c3_fixture_offset(
            bytes, range.global_indices[anchors[i]]);
        require(right - left <= conservative_span,
                "E03c3 open-boundary anchor distance unsafe");
      }
    }
    for (std::size_t local = 0u; local < queried.size(); ++local) {
      if (queried[local] != 0u)
        output.indices.push_back(range.global_indices[local]);
      else
        ++output.certified;
    }
  }
  mpz_clear(coordinate);
  require(output.indices.size() == 920u && output.certified == 1240u &&
              output.anchors == 14u && output.verifier_calls == 14u &&
              output.covered_rows == 7u && output.fallback_rows == 1u &&
              output.missing_windows == 1u,
          "E03c3 open-boundary W3072 identity drifted");
  return output;
}

void e03c3_require_same_frontier(const mm::BatchedFrontierResult& left,
                                 const mm::BatchedFrontierResult& right) {
  require(left.ranges.size() == right.ranges.size(),
          "E03c3 replay range count mismatch");
  for (std::size_t r = 0u; r < left.ranges.size(); ++r) {
    const auto& a = left.ranges[r];
    const auto& b = right.ranges[r];
    require(a.identity == b.identity &&
                a.fallback_exhaustive == b.fallback_exhaustive &&
                a.gaps_to_examine == b.gaps_to_examine &&
                a.ordered_terminals.size() == b.ordered_terminals.size(),
            "E03c3 replay range verdict mismatch");
    for (std::size_t i = 0u; i < a.ordered_terminals.size(); ++i) {
      require(a.ordered_terminals[i].candidate_index ==
                  b.ordered_terminals[i].candidate_index &&
                  a.ordered_terminals[i].position ==
                  b.ordered_terminals[i].position &&
                  a.ordered_terminals[i].kind ==
                  b.ordered_terminals[i].kind,
              "E03c3 replay terminal ledger mismatch");
    }
  }
  const auto& a = left.stats;
  const auto& b = right.stats;
  require(a.generated_candidates == b.generated_candidates &&
              a.completed_candidates == b.completed_candidates &&
              a.factor_certified == b.factor_certified &&
              a.oracle_tested == b.oracle_tested &&
              a.oracle_primes == b.oracle_primes &&
              a.oracle_composites == b.oracle_composites &&
              a.range_skipped == b.range_skipped &&
              a.routed_to_exhaustive == b.routed_to_exhaustive &&
              a.certified_brackets == b.certified_brackets &&
              a.emitted_brackets == b.emitted_brackets &&
              a.fallback_ranges == b.fallback_ranges &&
              a.batch_launches == b.batch_launches &&
              a.maximum_batch == b.maximum_batch,
          "E03c3 replay stats mismatch");
}

std::uint64_t e03c3_verdict_fnv64(
    const mm::BatchedFrontierResult& result) {
  std::uint64_t digest = UINT64_C(1469598103934665603);
  auto add_u64 = [&](std::uint64_t value) {
    for (unsigned byte = 0u; byte < 8u; ++byte) {
      digest ^= (value >> (byte * 8u)) & UINT64_C(0xff);
      digest *= UINT64_C(1099511628211);
    }
  };
  for (const auto& range : result.ranges) {
    add_u64(range.identity);
    add_u64(range.fallback_exhaustive ? 1u : 0u);
    for (const auto& gap : range.gaps_to_examine) {
      add_u64(gap.left);
      add_u64(gap.right);
    }
    for (const auto& terminal : range.ordered_terminals) {
      add_u64(terminal.candidate_index);
      add_u64(terminal.position);
      add_u64(static_cast<std::uint64_t>(terminal.kind));
    }
  }
  return digest;
}

}  // namespace

int main(int argc, char** argv) {
  const char* fixture_path = argument(argc, argv, "--fixture");
  const char* expected_fixture = argument(
      argc, argv, "--expected-fixture-sha256");
  const char* expected_uuid_arg = argument(argc, argv, "--expected-uuid");
  const char* target_ms_arg = argument(argc, argv, "--target-ms");
  const char* replicas_arg = argument(argc, argv, "--replicas");
  if ((argc != 9 && argc != 11) || fixture_path == nullptr ||
      expected_fixture == nullptr ||
      expected_uuid_arg == nullptr || target_ms_arg == nullptr) {
    std::cerr
        << "usage: e03c3-production-span-cgbn-upper-bound --fixture FILE "
           "--expected-fixture-sha256 HEX --expected-uuid GPU-UUID "
           "--target-ms 5000..20000 [--replicas 16..512]\n";
    return 2;
  }
  try {
    require(lower_hex(expected_fixture) == kFixtureSha256,
            "E03c3 caller fixture SHA differs from compiled authority");
    const std::uint64_t target_ms = parse_u64(
        target_ms_arg, "--target-ms", 5000u, 20000u);
    const std::uint32_t replicas = static_cast<std::uint32_t>(
        replicas_arg == nullptr
            ? kE03c3DefaultReplicas
            : parse_u64(replicas_arg, "--replicas", 16u, 512u));
    const auto setup_begin = std::chrono::steady_clock::now();
    const std::vector<unsigned char> bytes = read_fixture(fixture_path);
    require(sha256_hex(bytes) == kFixtureSha256,
            "E03c3 fixture SHA mismatch");
    const Corpus corpus = parse_corpus(bytes);
    require(std::equal(bytes.begin(), bytes.begin() + 8u,
                       std::array<unsigned char, 8>{
                           'E','0','3','D','R','N','C','4'}.begin()) &&
                read_u32(bytes.data() + 8u) == 1u &&
                read_u32(bytes.data() + 16u) == kE03c3ExpectedRecords &&
                read_u32(bytes.data() + 36u) == kE03c3ModulusBytes &&
                read_u32(bytes.data() + 40u) == 767u,
            "E03c3 fixture header mismatch");

    const std::uint32_t first_hazard = read_u32(bytes.data() + 48u);
    const std::uint32_t scan_begin = read_u32(bytes.data() + 52u);
    const std::uint32_t scan_end = read_u32(bytes.data() + 56u);
    require(scan_begin < scan_end, "E03c3 fixture scan geometry mismatch");

    std::vector<std::unique_ptr<E03c3RangeData>> ranges;
    mpz_t modulus;
    mpz_t coordinate;
    mpz_t delta;
    mpz_t edge;
    mpz_inits(modulus, coordinate, delta, edge, nullptr);
    std::uint32_t previous_row =
        (std::numeric_limits<std::uint32_t>::max)();
    for (std::uint32_t i = 0u; i < kE03c3ExpectedRecords; ++i) {
      const std::size_t record =
          kE03c3CommonBytes + i * kE03c3RecordBytes;
      const std::uint32_t row = read_u32(bytes.data() + record);
      const std::uint32_t hazard = read_u32(bytes.data() + record + 4u);
      const std::uint32_t offset = read_u32(bytes.data() + record + 8u);
      const std::uint32_t pass =
          read_u32(bytes.data() + record + kE03c3PassOffset);
      require(hazard == first_hazard + row && pass <= 1u,
              "E03c3 fixture record identity mismatch");
      mpz_import(modulus, kE03c3ModulusBytes, -1, 1u, 0, 0,
                 bytes.data() + record + kE03c3ModulusOffset);
      require(mpz_sizeinbase(modulus, 2u) == 768u && mpz_odd_p(modulus),
              "E03c3 fixture modulus mismatch");
      if (ranges.empty() || row != previous_row) {
        require(ranges.empty() || row == previous_row + 1u,
                "E03c3 fixture rows are not contiguous");
        ranges.emplace_back(new E03c3RangeData());
        E03c3RangeData& out = *ranges.back();
        out.input.identity = hazard;
        out.input.left_proof = mm::EndpointProof::exact_prime;
        out.input.right_proof = mm::EndpointProof::exact_prime;
        mpz_sub_ui(out.base, modulus, offset);
        mpz_add_ui(edge, out.base, scan_begin);
#if __GNU_MP_VERSION > 6 || \
    (__GNU_MP_VERSION == 6 && __GNU_MP_VERSION_MINOR >= 3)
        require(mpz_prevprime(out.left, edge) != 0,
                "E03c3 left anchor construction failed");
#else
#error "E03c3 production span screen requires GMP 6.3 or newer"
#endif
        out.input.left_anchor = 0u;
        previous_row = row;
      }
      E03c3RangeData& out = *ranges.back();
      mpz_sub_ui(coordinate, modulus, offset);
      require(mpz_cmp(coordinate, out.base) == 0,
              "E03c3 fixture row base drifted");
      mpz_sub(delta, modulus, out.left);
      require(mpz_fits_ulong_p(delta),
              "E03c3 candidate coordinate overflow");
      const std::uint64_t position = e03c3_mpz_get_u64(delta);
      require(out.input.candidates.empty() ||
                  position > out.input.candidates.back().position,
              "E03c3 candidate coordinates are not strictly ordered");
      out.input.candidates.push_back({position, 0u});
      out.global_indices.push_back(i);
    }

    const std::uint64_t target_q48 = e03c3_q48(22u);
    std::vector<mm::BatchedFrontierRange> inputs;
    std::uint64_t canonical_primes = 0u;
    for (std::size_t r = 0u; r < ranges.size(); ++r) {
      E03c3RangeData& data = *ranges[r];
      mpz_add_ui(edge, data.base, static_cast<unsigned long>(scan_end - 1u));
      mpz_nextprime(coordinate, edge);
      require(mpz_probab_prime_p(data.left, 25) > 0 &&
                  mpz_probab_prime_p(coordinate, 25) > 0,
              "E03c3 anchor predicate rejected");
      mpz_sub(delta, coordinate, data.left);
      data.input.right_anchor = e03c3_mpz_get_u64(delta);
      for (const std::size_t global : data.global_indices) {
        const std::size_t record =
            kE03c3CommonBytes + global * kE03c3RecordBytes;
        mpz_import(modulus, kE03c3ModulusBytes, -1, 1u, 0, 0,
                   bytes.data() + record + kE03c3ModulusOffset);
        const bool canonical = mpz_probab_prime_p(modulus, 25) > 0;
        require(canonical == (corpus.expected[global] != 0u),
                "E03c3 Euler fixture differs from canonical predicate");
        canonical_primes += canonical;
      }
      inputs.push_back(data.input);
    }
    require(ranges.size() == 8u && canonical_primes == 104u,
            "E03c3 production corpus identity mismatch");

    mpz_t left_coordinate;
    mpz_init(left_coordinate);
    const auto span_provider = [&](std::size_t range_index,
                                   std::uint64_t left) {
      require(range_index < ranges.size(),
              "E03c3 safe-span range overflow");
      mpz_add_ui(left_coordinate, ranges[range_index]->left,
                 static_cast<unsigned long>(left));
      return mm::CertifiedCoordinateSpan{
          true, e03c3_safe_span(left_coordinate, target_q48)};
    };
    const auto factor_validator = [](std::size_t, std::size_t,
                                     std::uint64_t, std::uint64_t) {
      return false;
    };

    std::vector<std::size_t> queried_indices;
    const auto fixture_oracle =
        [&](const std::vector<mm::BatchedFrontierQuery>& queries) {
      std::vector<std::uint8_t> answers;
      answers.reserve(queries.size());
      for (const auto& query : queries) {
        require(query.range_index < ranges.size() &&
                    query.candidate_index <
                        ranges[query.range_index]->global_indices.size(),
                "E03c3 fixture-oracle query overflow");
        const std::size_t global =
            ranges[query.range_index]->global_indices[query.candidate_index];
        queried_indices.push_back(global);
        answers.push_back(corpus.expected[global]);
      }
      return answers;
    };
    const mm::BatchedFrontierResult control =
        mm::certificate_first_batched_frontier(
            inputs, 4096u, 8u, span_provider, factor_validator,
            fixture_oracle);
    require(control.stats.generated_candidates == kE03c3ExpectedRecords &&
                control.stats.completed_candidates == kE03c3ExpectedRecords &&
                control.stats.oracle_tested == kE03c3ExpectedQueries &&
                queried_indices.size() == kE03c3ExpectedQueries,
            "E03c3 queried-subset count drifted");
    std::vector<std::size_t> unique_indices = queried_indices;
    std::sort(unique_indices.begin(), unique_indices.end());
    require(std::adjacent_find(unique_indices.begin(), unique_indices.end()) ==
                unique_indices.end(),
            "E03c3 queried-subset duplicate");
    const E03c3OpenBoundarySelection open_selection =
        e03c3_open_boundary_w3072(
            ranges, corpus, bytes, scan_begin, scan_end, target_q48);

    std::vector<cgbn_mem_t<kBits>> selected_moduli;
    std::vector<unsigned char> selected_expected;
    std::vector<cgbn_mem_t<kBits>> open_moduli;
    std::vector<unsigned char> open_expected;
    selected_moduli.reserve(queried_indices.size());
    selected_expected.reserve(queried_indices.size());
    for (const std::size_t global : queried_indices) {
      require(global < corpus.moduli.size(),
              "E03c3 queried-subset index overflow");
      selected_moduli.push_back(corpus.moduli[global]);
      selected_expected.push_back(corpus.expected[global]);
    }
    open_moduli.reserve(open_selection.indices.size());
    open_expected.reserve(open_selection.indices.size());
    for (const std::size_t global : open_selection.indices) {
      require(global < corpus.moduli.size(),
              "E03c3 open-boundary subset index overflow");
      open_moduli.push_back(corpus.moduli[global]);
      open_expected.push_back(corpus.expected[global]);
    }

    // One 8-row C4 group is smaller than a scheduling wave on both target
    // GPUs.  Repeating separate tiny launches would therefore benchmark the
    // fixed launch/WDDM floor rather than the removed PRP work.  Aggregate
    // independent, ledger-identical groups into each launch so OFF and ON both
    // occupy many waves; the unique 2,160 -> 318 identity remains separately
    // replayed below and every aggregate replica is checked by run_grid.
    std::vector<cgbn_mem_t<kBits>> aggregate_full_moduli;
    std::vector<unsigned char> aggregate_full_expected;
    std::vector<cgbn_mem_t<kBits>> aggregate_selected_moduli;
    std::vector<unsigned char> aggregate_selected_expected;
    std::vector<cgbn_mem_t<kBits>> aggregate_open_moduli;
    std::vector<unsigned char> aggregate_open_expected;
    aggregate_full_moduli.reserve(corpus.moduli.size() * replicas);
    aggregate_full_expected.reserve(corpus.expected.size() * replicas);
    aggregate_selected_moduli.reserve(selected_moduli.size() * replicas);
    aggregate_selected_expected.reserve(selected_expected.size() * replicas);
    aggregate_open_moduli.reserve(open_moduli.size() * replicas);
    aggregate_open_expected.reserve(open_expected.size() * replicas);
    for (std::uint32_t replica = 0u; replica < replicas; ++replica) {
      aggregate_full_moduli.insert(aggregate_full_moduli.end(),
                                   corpus.moduli.begin(), corpus.moduli.end());
      aggregate_full_expected.insert(aggregate_full_expected.end(),
                                     corpus.expected.begin(), corpus.expected.end());
      aggregate_selected_moduli.insert(aggregate_selected_moduli.end(),
                                       selected_moduli.begin(), selected_moduli.end());
      aggregate_selected_expected.insert(aggregate_selected_expected.end(),
                                         selected_expected.begin(),
                                         selected_expected.end());
      aggregate_open_moduli.insert(aggregate_open_moduli.end(),
                                   open_moduli.begin(), open_moduli.end());
      aggregate_open_expected.insert(aggregate_open_expected.end(),
                                     open_expected.begin(), open_expected.end());
    }
    require(aggregate_full_moduli.size() <= UINT32_MAX &&
                aggregate_selected_moduli.size() <= UINT32_MAX &&
                aggregate_open_moduli.size() <= UINT32_MAX,
            "E03c3 aggregate grid exceeds 32-bit count");

    int device_count = 0;
    cuda_require(cudaGetDeviceCount(&device_count),
                 "cudaGetDeviceCount E03c3");
    require(device_count == 1,
            "E03c3 requires exactly one visible CUDA device");
    cudaDeviceProp properties{};
    cuda_require(cudaGetDeviceProperties(&properties, 0),
                 "cudaGetDeviceProperties E03c3");
    require(properties.major == 8 && properties.minor == 6,
            "E03c3 binary is restricted to sm_86");
    const std::string expected_uuid = normalize_uuid(expected_uuid_arg);
    const std::string observed_uuid = device_uuid_hex(properties.uuid);
    require(observed_uuid == expected_uuid, "E03c3 CUDA UUID mismatch");

    DeviceAllocation<cgbn_mem_t<kBits>> d_full_moduli(kTargets);
    DeviceAllocation<unsigned char> d_full_results(kTargets);
    DeviceAllocation<cgbn_mem_t<kBits>> d_selected_moduli(
        selected_moduli.size());
    DeviceAllocation<unsigned char> d_selected_results(
        selected_moduli.size());
    DeviceAllocation<cgbn_mem_t<kBits>> d_open_moduli(open_moduli.size());
    DeviceAllocation<unsigned char> d_open_results(open_moduli.size());
    DeviceAllocation<cgbn_mem_t<kBits>> d_aggregate_full_moduli(
        aggregate_full_moduli.size());
    DeviceAllocation<unsigned char> d_aggregate_full_results(
        aggregate_full_moduli.size());
    DeviceAllocation<cgbn_mem_t<kBits>> d_aggregate_selected_moduli(
        aggregate_selected_moduli.size());
    DeviceAllocation<unsigned char> d_aggregate_selected_results(
        aggregate_selected_moduli.size());
    DeviceAllocation<cgbn_mem_t<kBits>> d_aggregate_open_moduli(
        aggregate_open_moduli.size());
    DeviceAllocation<unsigned char> d_aggregate_open_results(
        aggregate_open_moduli.size());
    cuda_require(cudaMemcpy(d_full_moduli.pointer, corpus.moduli.data(),
                            corpus.moduli.size() *
                                sizeof(corpus.moduli.front()),
                            cudaMemcpyHostToDevice),
                 "cudaMemcpy E03c3 full moduli H2D");
    cuda_require(cudaMemcpy(d_selected_moduli.pointer,
                            selected_moduli.data(),
                            selected_moduli.size() *
                                sizeof(selected_moduli.front()),
                            cudaMemcpyHostToDevice),
                 "cudaMemcpy E03c3 selected moduli H2D");
    cuda_require(cudaMemcpy(d_open_moduli.pointer, open_moduli.data(),
                            open_moduli.size() * sizeof(open_moduli.front()),
                            cudaMemcpyHostToDevice),
                 "cudaMemcpy E03c3 open-boundary moduli H2D");
    cuda_require(cudaMemcpy(d_aggregate_full_moduli.pointer,
                            aggregate_full_moduli.data(),
                            aggregate_full_moduli.size() *
                                sizeof(aggregate_full_moduli.front()),
                            cudaMemcpyHostToDevice),
                 "cudaMemcpy E03c3 aggregate full moduli H2D");
    cuda_require(cudaMemcpy(d_aggregate_selected_moduli.pointer,
                            aggregate_selected_moduli.data(),
                            aggregate_selected_moduli.size() *
                                sizeof(aggregate_selected_moduli.front()),
                            cudaMemcpyHostToDevice),
                 "cudaMemcpy E03c3 aggregate selected moduli H2D");
    cuda_require(cudaMemcpy(d_aggregate_open_moduli.pointer,
                            aggregate_open_moduli.data(),
                            aggregate_open_moduli.size() *
                                sizeof(aggregate_open_moduli.front()),
                            cudaMemcpyHostToDevice),
                 "cudaMemcpy E03c3 aggregate open-boundary moduli H2D");
    const auto setup_end = std::chrono::steady_clock::now();
    const double setup_wall_ms = std::chrono::duration<double, std::milli>(
        setup_end - setup_begin).count();

    const E03c3RunResult unique_full = e03c3_run_grid(
        1u, kTargets, d_full_moduli.pointer, d_full_results.pointer,
        corpus.expected);
    const E03c3RunResult unique_selected = e03c3_run_grid(
        1u, static_cast<std::uint32_t>(selected_moduli.size()),
        d_selected_moduli.pointer, d_selected_results.pointer,
        selected_expected);
    const E03c3RunResult unique_open = e03c3_run_grid(
        1u, static_cast<std::uint32_t>(open_moduli.size()),
        d_open_moduli.pointer, d_open_results.pointer, open_expected);
    const E03c3RunResult full_warm = e03c3_run_grid(
        1u, static_cast<std::uint32_t>(aggregate_full_moduli.size()),
        d_aggregate_full_moduli.pointer, d_aggregate_full_results.pointer,
        aggregate_full_expected);
    const E03c3RunResult selected_warm = e03c3_run_grid(
        1u, static_cast<std::uint32_t>(aggregate_selected_moduli.size()),
        d_aggregate_selected_moduli.pointer,
        d_aggregate_selected_results.pointer, aggregate_selected_expected);
    const E03c3RunResult open_warm = e03c3_run_grid(
        1u, static_cast<std::uint32_t>(aggregate_open_moduli.size()),
        d_aggregate_open_moduli.pointer, d_aggregate_open_results.pointer,
        aggregate_open_expected);
    const E03c3RunResult full_calibration = e03c3_run_grid(
        1u, static_cast<std::uint32_t>(aggregate_full_moduli.size()),
        d_aggregate_full_moduli.pointer, d_aggregate_full_results.pointer,
        aggregate_full_expected);
    const E03c3RunResult selected_calibration = e03c3_run_grid(
        1u, static_cast<std::uint32_t>(aggregate_selected_moduli.size()),
        d_aggregate_selected_moduli.pointer,
        d_aggregate_selected_results.pointer, aggregate_selected_expected);
    const E03c3RunResult open_calibration = e03c3_run_grid(
        1u, static_cast<std::uint32_t>(aggregate_open_moduli.size()),
        d_aggregate_open_moduli.pointer, d_aggregate_open_results.pointer,
        aggregate_open_expected);
    require(full_warm.results == full_calibration.results &&
                selected_warm.results == selected_calibration.results &&
                open_warm.results == open_calibration.results &&
                full_calibration.gpu_ms > 0.0 &&
                selected_calibration.gpu_ms > 0.0 &&
                open_calibration.gpu_ms > 0.0,
            "E03c3 calibration mismatch");

    std::uint64_t repeats = static_cast<std::uint64_t>(std::floor(
        static_cast<double>(target_ms) / full_calibration.gpu_ms));
    repeats = std::max<std::uint64_t>(
        1u, std::min<std::uint64_t>(kMaximumRepeats, repeats));
    require(repeats * full_calibration.gpu_ms <= 30000.0,
            "E03c3 projected measurement exceeds budget");

    std::vector<double> full_gpu_ms;
    std::vector<double> selected_gpu_ms;
    std::vector<double> full_wall_ms;
    std::vector<double> selected_wall_ms;
    E03c3RunResult full_measured;
    E03c3RunResult selected_measured;
    for (std::size_t round = 0u; round < kE03c3TimingRounds; ++round) {
      E03c3RunResult full;
      E03c3RunResult selected;
      if ((round & 1u) == 0u) {
        full = e03c3_run_grid(
            repeats, static_cast<std::uint32_t>(aggregate_full_moduli.size()),
            d_aggregate_full_moduli.pointer, d_aggregate_full_results.pointer,
            aggregate_full_expected);
        selected = e03c3_run_grid(
            repeats,
            static_cast<std::uint32_t>(aggregate_selected_moduli.size()),
            d_aggregate_selected_moduli.pointer,
            d_aggregate_selected_results.pointer,
            aggregate_selected_expected);
      } else {
        selected = e03c3_run_grid(
            repeats,
            static_cast<std::uint32_t>(aggregate_selected_moduli.size()),
            d_aggregate_selected_moduli.pointer,
            d_aggregate_selected_results.pointer,
            aggregate_selected_expected);
        full = e03c3_run_grid(
            repeats, static_cast<std::uint32_t>(aggregate_full_moduli.size()),
            d_aggregate_full_moduli.pointer, d_aggregate_full_results.pointer,
            aggregate_full_expected);
      }
      require(full.results == full_warm.results &&
                  selected.results == selected_warm.results &&
                  full.decision_fnv64 == full_warm.decision_fnv64 &&
                  selected.decision_fnv64 ==
                      selected_warm.decision_fnv64,
              "E03c3 measured decision instability");
      full_gpu_ms.push_back(full.gpu_ms);
      selected_gpu_ms.push_back(selected.gpu_ms);
      full_wall_ms.push_back(full.wall_ms);
      selected_wall_ms.push_back(selected.wall_ms);
      full_measured = std::move(full);
      selected_measured = std::move(selected);
    }

    std::vector<double> open_full_gpu_ms;
    std::vector<double> open_gpu_ms;
    std::vector<double> open_full_wall_ms;
    std::vector<double> open_wall_ms;
    E03c3RunResult open_full_measured;
    E03c3RunResult open_measured;
    for (std::size_t round = 0u; round < kE03c3TimingRounds; ++round) {
      E03c3RunResult full;
      E03c3RunResult open;
      if ((round & 1u) == 0u) {
        full = e03c3_run_grid(
            repeats, static_cast<std::uint32_t>(aggregate_full_moduli.size()),
            d_aggregate_full_moduli.pointer, d_aggregate_full_results.pointer,
            aggregate_full_expected);
        open = e03c3_run_grid(
            repeats, static_cast<std::uint32_t>(aggregate_open_moduli.size()),
            d_aggregate_open_moduli.pointer, d_aggregate_open_results.pointer,
            aggregate_open_expected);
      } else {
        open = e03c3_run_grid(
            repeats, static_cast<std::uint32_t>(aggregate_open_moduli.size()),
            d_aggregate_open_moduli.pointer, d_aggregate_open_results.pointer,
            aggregate_open_expected);
        full = e03c3_run_grid(
            repeats, static_cast<std::uint32_t>(aggregate_full_moduli.size()),
            d_aggregate_full_moduli.pointer, d_aggregate_full_results.pointer,
            aggregate_full_expected);
      }
      require(full.results == full_warm.results &&
                  open.results == open_warm.results &&
                  full.decision_fnv64 == full_warm.decision_fnv64 &&
                  open.decision_fnv64 == open_warm.decision_fnv64,
              "E03c3 open-boundary measured decision instability");
      open_full_gpu_ms.push_back(full.gpu_ms);
      open_gpu_ms.push_back(open.gpu_ms);
      open_full_wall_ms.push_back(full.wall_ms);
      open_wall_ms.push_back(open.wall_ms);
      open_full_measured = std::move(full);
      open_measured = std::move(open);
    }

    require(unique_full.passes == 104u &&
                full_measured.passes == 104u * replicas &&
                selected_measured.passes == unique_selected.passes * replicas &&
                open_measured.passes == unique_open.passes * replicas &&
                open_full_measured.passes == 104u * replicas,
            "E03c3 full pass accounting mismatch");
    for (std::size_t i = 0u; i < queried_indices.size(); ++i) {
      require(unique_selected.results[i] ==
                  unique_full.results[queried_indices[i]] &&
                  selected_measured.results[i] ==
                  full_measured.results[queried_indices[i]],
              "E03c3 selected/full CGBN verdict mismatch");
    }
    for (std::size_t i = 0u; i < open_selection.indices.size(); ++i) {
      require(unique_open.results[i] ==
                  unique_full.results[open_selection.indices[i]] &&
                  open_measured.results[i] ==
                  open_full_measured.results[open_selection.indices[i]],
              "E03c3 open-boundary/full CGBN verdict mismatch");
    }

    std::size_t replay_cursor = 0u;
    const auto gpu_subset_oracle =
        [&](const std::vector<mm::BatchedFrontierQuery>& queries) {
      std::vector<std::uint8_t> answers;
      answers.reserve(queries.size());
      for (const auto& query : queries) {
        require(query.range_index < ranges.size() &&
                    query.candidate_index <
                        ranges[query.range_index]->global_indices.size() &&
                    replay_cursor < queried_indices.size(),
                "E03c3 GPU replay query overflow");
        const std::size_t global =
            ranges[query.range_index]->global_indices[query.candidate_index];
        require(global == queried_indices[replay_cursor],
                "E03c3 GPU replay query order drifted");
        answers.push_back(unique_selected.results[replay_cursor++]);
      }
      return answers;
    };
    const mm::BatchedFrontierResult replay =
        mm::certificate_first_batched_frontier(
            inputs, 4096u, 8u, span_provider, factor_validator,
            gpu_subset_oracle);
    require(replay_cursor == queried_indices.size(),
            "E03c3 GPU replay did not consume the exact subset");
    e03c3_require_same_frontier(control, replay);

    std::uint64_t exhaustive_gaps = 0u;
    for (std::size_t r = 0u; r < ranges.size(); ++r) {
      std::vector<std::uint64_t> primes{0u};
      for (std::size_t i = 0u; i < ranges[r]->global_indices.size(); ++i) {
        if (unique_full.results[ranges[r]->global_indices[i]] != 0u)
          primes.push_back(inputs[r].candidates[i].position);
      }
      primes.push_back(inputs[r].right_anchor);
      std::vector<mm::CandidateGapBracket> expected;
      for (std::size_t i = 1u; i < primes.size(); ++i) {
        mpz_add_ui(left_coordinate, ranges[r]->left,
                   static_cast<unsigned long>(primes[i - 1u]));
        if (primes[i] - primes[i - 1u] >
            e03c3_safe_span(left_coordinate, target_q48)) {
          expected.push_back({primes[i - 1u], primes[i]});
        }
      }
      require(expected == replay.ranges[r].gaps_to_examine,
              "E03c3 GPU replay differs from exhaustive full CGBN ledger");
      exhaustive_gaps += expected.size();
    }

    cudaFuncAttributes attributes{};
    cuda_require(cudaFuncGetAttributes(&attributes, cgbn_full_corpus_kernel),
                 "cudaFuncGetAttributes E03c3");
    const double full_median_gpu_ms = e03c3_median(full_gpu_ms);
    const double selected_median_gpu_ms = e03c3_median(selected_gpu_ms);
    const double full_median_wall_ms = e03c3_median(full_wall_ms);
    const double selected_median_wall_ms = e03c3_median(selected_wall_ms);
    const double open_full_median_gpu_ms =
        e03c3_median(open_full_gpu_ms);
    const double open_median_gpu_ms = e03c3_median(open_gpu_ms);
    const double open_full_median_wall_ms =
        e03c3_median(open_full_wall_ms);
    const double open_median_wall_ms = e03c3_median(open_wall_ms);
    const double kernel_speedup =
        full_median_gpu_ms / selected_median_gpu_ms;
    const double prp_reduction =
        static_cast<double>(kTargets) /
        static_cast<double>(queried_indices.size());
    const double full_spans_per_second =
        static_cast<double>(repeats * replicas) /
        (full_median_gpu_ms / 1000.0);
    const double selected_spans_per_second =
        static_cast<double>(repeats * replicas) /
        (selected_median_gpu_ms / 1000.0);
    const double open_kernel_ratio =
        open_full_median_gpu_ms / open_median_gpu_ms;
    const double open_cost_over_anchor_reference =
        open_median_gpu_ms / selected_median_gpu_ms;
    const double timed_groups =
        static_cast<double>(repeats) * replicas;
    const double open_gpu_ms_per_certified_row =
        open_median_gpu_ms /
        (timed_groups * open_selection.covered_rows);
    const double anchor_reference_gpu_ms_per_row =
        selected_median_gpu_ms /
        (timed_groups * ranges.size());

    std::cout << std::fixed << std::setprecision(6)
              << "E03C3_PRODUCTION_SPAN_CGBN"
              << " status=EXACT_PASS_KERNEL_UPPER_BOUND"
              << " device_uuid=" << canonical_uuid(observed_uuid)
              << " cc=" << properties.major << properties.minor
              << " fixture_sha256=" << kFixtureSha256
              << " rows=" << ranges.size()
              << " off_moduli=" << kTargets
              << " on_moduli=" << queried_indices.size()
              << " in_launch_replicas=" << replicas
              << " physical_off_instances_per_launch="
              << aggregate_full_moduli.size()
              << " physical_on_instances_per_launch="
              << aggregate_selected_moduli.size()
              << " avoided_moduli="
              << kTargets - queried_indices.size()
              << " prp_reduction_x=" << prp_reduction
              << " selection_fnv64="
              << e03c3_indices_fnv64(queried_indices)
              << " full_decision_fnv64="
              << full_measured.decision_fnv64
              << " selected_decision_fnv64="
              << selected_measured.decision_fnv64
              << " verdict_fnv64=" << e03c3_verdict_fnv64(replay)
              << " unique_full_passes=" << unique_full.passes
              << " unique_selected_passes=" << unique_selected.passes
              << " aggregate_full_passes=" << full_measured.passes
              << " aggregate_selected_passes=" << selected_measured.passes
              << " emitted_gaps=" << exhaustive_gaps
              << " batches=" << replay.stats.batch_launches
              << " max_batch=" << replay.stats.maximum_batch
              << " repeats=" << repeats
              << " timing_rounds=" << kE03c3TimingRounds
              << " off_calibration_gpu_ms="
              << full_calibration.gpu_ms
              << " on_calibration_gpu_ms="
              << selected_calibration.gpu_ms
              << " unique_off_gpu_ms=" << unique_full.gpu_ms
              << " unique_on_gpu_ms=" << unique_selected.gpu_ms
              << " off_median_gpu_ms=" << full_median_gpu_ms
              << " on_median_gpu_ms=" << selected_median_gpu_ms
              << " off_min_gpu_ms="
              << *std::min_element(full_gpu_ms.begin(), full_gpu_ms.end())
              << " off_max_gpu_ms="
              << *std::max_element(full_gpu_ms.begin(), full_gpu_ms.end())
              << " on_min_gpu_ms="
              << *std::min_element(selected_gpu_ms.begin(),
                                   selected_gpu_ms.end())
              << " on_max_gpu_ms="
              << *std::max_element(selected_gpu_ms.begin(),
                                   selected_gpu_ms.end())
              << " off_median_wall_ms=" << full_median_wall_ms
              << " on_median_wall_ms=" << selected_median_wall_ms
              << " kernel_upper_bound_speedup_x=" << kernel_speedup
              << " off_spans_per_second=" << full_spans_per_second
              << " on_spans_per_second=" << selected_spans_per_second
              << " setup_wall_ms=" << setup_wall_ms
              << " registers=" << attributes.numRegs
              << " shared_bytes=" << attributes.sharedSizeBytes
              << " local_bytes=" << attributes.localSizeBytes
              << " exact_query_count=318 exact_subset_full_equal=1"
              << " exact_frontier_replay=1 exact_exhaustive_ledger=1"
              << " decision_stable_rounds=3"
              << " packing_timed=0 scheduling_timed=0"
              << " occupancy_axis=aggregate_independent_c4_groups"
              << " kernel_upper_bound_claim=1 scheduler_claim=0"
              << " miner_e2e_claim=0 filter_e2e_claim=0 promotion=0\n";

    std::cout << std::fixed << std::setprecision(6)
              << "E03C3_OPEN_BOUNDARY_CGBN"
              << " status=EXACT_PASS_KERNEL_MAPPING"
              << " manufactured_endpoints=0 window=3072"
              << " device_uuid=" << canonical_uuid(observed_uuid)
              << " fixture_sha256=" << kFixtureSha256
              << " rows=" << ranges.size()
              << " exhaustive_moduli=" << kTargets
              << " open_moduli=" << open_selection.indices.size()
              << " certified_moduli=" << open_selection.certified
              << " provisional_anchors=" << open_selection.anchors
              << " verifier_calls=" << open_selection.verifier_calls
              << " covered_rows=" << open_selection.covered_rows
              << " fallback_rows=" << open_selection.fallback_rows
              << " missing_windows=" << open_selection.missing_windows
              << " useful_internal_gap_mismatches=0"
              << " in_launch_replicas=" << replicas
              << " repeats=" << repeats
              << " timing_rounds=" << kE03c3TimingRounds
              << " exhaustive_median_gpu_ms="
              << open_full_median_gpu_ms
              << " open_median_gpu_ms=" << open_median_gpu_ms
              << " exhaustive_median_wall_ms="
              << open_full_median_wall_ms
              << " open_median_wall_ms=" << open_median_wall_ms
              << " kernel_ratio_exhaustive_over_open="
              << open_kernel_ratio
              << " anchor_reference_moduli=" << queried_indices.size()
              << " anchor_reference_median_gpu_ms="
              << selected_median_gpu_ms
              << " open_cost_over_anchor_reference="
              << open_cost_over_anchor_reference
              << " open_gpu_ms_per_certified_row="
              << open_gpu_ms_per_certified_row
              << " anchor_reference_gpu_ms_per_row="
              << anchor_reference_gpu_ms_per_row
              << " open_selection_fnv64="
              << e03c3_indices_fnv64(open_selection.indices)
              << " open_decision_fnv64=" << open_measured.decision_fnv64
              << " unique_open_passes=" << unique_open.passes
              << " aggregate_open_passes=" << open_measured.passes
              << " exact_subset_full_equal=1"
              << " false_anchor_tested_here=0"
              << " partial_publish_claim_here=0"
              << " packing_timed=0 scheduling_timed=0 verifier_timed=0"
              << " kernel_mapping_claim=1 miner_e2e_claim=0"
              << " filter_e2e_claim=0 promotion=0\n";

    mpz_clear(left_coordinate);
    mpz_clears(edge, delta, coordinate, modulus, nullptr);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "E03C3_PRODUCTION_SPAN_CGBN FAIL "
              << error.what() << '\n';
    return 1;
  }
}

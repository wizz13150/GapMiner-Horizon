// SPDX-License-Identifier: GPL-3.0-or-later
// E03c3 real-C4 pre-PRP open-boundary gate.
//
// This is an isolated falsifier.  It reuses the already-qualified CGBN
// materialize-and-Euler kernel from e03c3-device-frontier-cgbn-falsifier.cu,
// but never manufactures prevprime/nextprime endpoints.  OFF and ON both pay
// the same adaptive internal-anchor acquisition contract.  ON then tests only
// the two open boundary fragments; an unavailable anchor replays the complete
// untouched row.  No production runtime or Horizon path is linked here.

#define main e03c3_device_frontier_embedded_main
#include "e03c3-device-frontier-cgbn-falsifier.cu"
#undef main

#include <map>
#include <numeric>
#include <set>

namespace {

constexpr std::uint8_t kUnknown = 0xffu;

struct OpenRow {
  std::uint32_t hazard = 0u;
  std::uint32_t scan_begin = 0u;
  std::uint32_t scan_end = 0u;
  std::uint32_t global_begin = 0u;
  std::uint32_t global_end = 0u;
  std::uint64_t safe_gap = 0u;
  mpz_t base;
  std::vector<std::uint32_t> offsets;
  std::vector<std::uint8_t> truth;

  OpenRow() { mpz_init(base); }
  ~OpenRow() { mpz_clear(base); }
  OpenRow(const OpenRow&) = delete;
  OpenRow& operator=(const OpenRow&) = delete;
};

struct OpenCorpus {
  std::vector<std::unique_ptr<OpenRow>> rows;
  std::vector<cgbn_mem_t<kBits>> bases;
  std::vector<std::uint64_t> offsets;
  std::vector<std::uint32_t> candidate_rows;
  std::vector<std::uint8_t> truth;
  std::vector<std::uint32_t> composite_bitmaps;
  std::uint32_t scan_begin = 0u;
  std::uint32_t scan_end = 0u;
  std::uint32_t bitmap_words = 0u;
};

struct OpenGap {
  std::uint32_t hazard = 0u;
  std::uint32_t left = 0u;
  std::uint32_t right = 0u;

  bool operator==(const OpenGap& other) const {
    return hazard == other.hazard && left == other.left &&
           right == other.right;
  }
};

struct OpenWindow {
  std::size_t row = 0u;
  std::vector<std::uint32_t> order;
  std::uint32_t anchor = UINT32_MAX;
  bool missing = false;
};

struct RowCertificate {
  bool fallback = false;
  std::vector<std::uint32_t> anchors;
  std::uint32_t first_anchor = UINT32_MAX;
  std::uint32_t last_anchor = UINT32_MAX;
};

struct OpenDevice {
  DeviceAllocation<cgbn_mem_t<kBits>> bases;
  DeviceAllocation<std::uint64_t> offsets;
  DeviceAllocation<std::uint32_t> candidate_rows;
  DeviceAllocation<std::uint32_t> composite_bitmaps;
  DeviceAllocation<std::uint32_t> queries;
  DeviceAllocation<std::uint8_t> euler;
  DeviceAllocation<std::uint8_t> truth;
  DeviceAllocation<std::uint32_t> query_error;
  DeviceAllocation<std::uint32_t> injected_candidate;

  explicit OpenDevice(const OpenCorpus& corpus)
      : bases(corpus.bases.size()), offsets(corpus.offsets.size()),
        candidate_rows(corpus.candidate_rows.size()),
        composite_bitmaps(corpus.composite_bitmaps.size()),
        queries(corpus.offsets.size()), euler(corpus.offsets.size()),
        truth(corpus.truth.size()), query_error(1u), injected_candidate(1u) {}
};

struct PhysicalBatch {
  double gpu_ms = 0.0;
  double wall_ms = 0.0;
  std::uint64_t euler_passes = 0u;
  std::uint64_t gmp_calls = 0u;
  std::uint32_t injected_candidate = UINT32_MAX;
  std::vector<std::uint8_t> exact;
};

struct AnchorAcquisition {
  double gpu_ms = 0.0;
  double wall_ms = 0.0;
  std::uint64_t tests = 0u;
  std::uint64_t gmp_calls = 0u;
  std::uint64_t rounds = 0u;
  std::uint64_t query_fnv64 = kFnvOffset;
  std::uint32_t injected_candidate = UINT32_MAX;
  std::vector<std::uint8_t> forced_fallback_rows;
  std::vector<std::uint8_t> states;
  std::vector<OpenWindow> windows;
};

struct VariantResult {
  double full_wall_ms = 0.0;
  double gpu_ms = 0.0;
  double anchor_wall_ms = 0.0;
  double completion_wall_ms = 0.0;
  std::uint64_t anchor_tests = 0u;
  std::uint64_t completion_tests = 0u;
  std::uint64_t completed_fermat_tests = 0u;
  std::uint64_t anchor_gmp_calls = 0u;
  std::uint64_t completion_gmp_calls = 0u;
  std::uint64_t anchor_rounds = 0u;
  std::uint64_t query_fnv64 = kFnvOffset;
  std::uint64_t certified_candidates = 0u;
  std::uint64_t fallback_rows = 0u;
  std::uint64_t fallback_replay_tests = 0u;
  std::uint64_t covered_rows = 0u;
  std::uint64_t anchors = 0u;
  std::uint32_t injected_candidate = UINT32_MAX;
  std::uint64_t hostile_fallback_rows = 0u;
  std::uint64_t hostile_full_replay_tests = 0u;
  std::vector<std::uint8_t> states;
  std::vector<OpenGap> gaps;
};

__global__ void validate_bitmap_queries(
    const std::uint64_t* offsets, const std::uint32_t* candidate_rows,
    const std::uint32_t* query_indices, std::uint32_t count,
    const std::uint32_t* composite_bitmaps, std::uint32_t bitmap_words,
    std::uint32_t scan_begin, std::uint32_t scan_end,
    std::uint32_t* error) {
  const std::uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= count) return;
  const std::uint32_t candidate = query_indices[index];
  const std::uint64_t offset64 = offsets[candidate];
  if (offset64 > UINT32_MAX) {
    atomicExch(error, 1u);
    return;
  }
  const std::uint32_t offset = static_cast<std::uint32_t>(offset64);
  const std::uint32_t row = candidate_rows[candidate];
  if (offset < scan_begin || offset >= scan_end ||
      (composite_bitmaps[static_cast<std::size_t>(row) * bitmap_words +
                         (offset >> 5u)] &
       (1u << (offset & 31u))) != 0u) {
    atomicExch(error, 1u);
  }
}

__global__ void inject_one_cgbn_false_positive(
    std::uint8_t* euler_results, const std::uint32_t* query_indices,
    const std::uint8_t* exact_truth, std::uint32_t count,
    std::uint32_t* injected_candidate) {
  const std::uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= count || euler_results[index] != 0u) return;
  const std::uint32_t candidate = query_indices[index];
  if (exact_truth[candidate] != 0u) return;
  if (atomicCAS(injected_candidate, UINT32_MAX, candidate) == UINT32_MAX)
    euler_results[index] = 1u;
}

std::uint64_t open_gap_digest(const std::vector<OpenGap>& gaps) {
  std::uint64_t digest = kFnvOffset;
  for (const OpenGap& gap : gaps) {
    digest = mix(digest, gap.hazard);
    digest = mix(digest, gap.left);
    digest = mix(digest, gap.right);
  }
  return digest;
}

OpenCorpus load_open_c4(const char* fixture_path,
                        std::uint64_t target_q48) {
  const std::vector<unsigned char> bytes = read_c4_fixture(fixture_path);
  require(sha256_hex(bytes) == kC4FixtureSha256,
          "open C4 fixture SHA-256 mismatch");
  require(std::equal(bytes.begin(), bytes.begin() + 8u,
                     std::array<unsigned char, 8>{
                         'E', '0', '3', 'D', 'R', 'N', 'C', '4'}.begin()) &&
              read_u32(bytes.data() + 8u) == 1u &&
              read_u32(bytes.data() + 16u) == kC4Records &&
              read_u32(bytes.data() + 36u) == kC4ModulusBytes &&
              read_u32(bytes.data() + 40u) == 767u,
          "open C4 fixture header mismatch");

  OpenCorpus corpus;
  const std::uint32_t first_hazard = read_u32(bytes.data() + 48u);
  corpus.scan_begin = read_u32(bytes.data() + 52u);
  corpus.scan_end = read_u32(bytes.data() + 56u);
  require(corpus.scan_begin < corpus.scan_end,
          "open C4 scan geometry mismatch");
  corpus.bitmap_words = (corpus.scan_end + 31u) / 32u;

  mpz_t modulus;
  mpz_t observed_base;
  mpz_t coordinate;
  mpz_inits(modulus, observed_base, coordinate, nullptr);
  std::uint32_t previous_row = UINT32_MAX;
  std::uint64_t canonical_primes = 0u;
  for (std::uint32_t i = 0u; i < kC4Records; ++i) {
    const std::size_t record = kC4CommonBytes + i * kC4RecordBytes;
    const std::uint32_t row = read_u32(bytes.data() + record);
    const std::uint32_t hazard = read_u32(bytes.data() + record + 4u);
    const std::uint32_t offset = read_u32(bytes.data() + record + 8u);
    const std::uint32_t pass = read_u32(bytes.data() + record + kC4PassOffset);
    require(hazard == first_hazard + row && pass <= 1u &&
                offset >= corpus.scan_begin && offset < corpus.scan_end,
            "open C4 record identity mismatch");
    mpz_import(modulus, kC4ModulusBytes, -1, 1u, 0, 0,
               bytes.data() + record + kC4ModulusOffset);
    require(mpz_sizeinbase(modulus, 2u) == kBits && mpz_odd_p(modulus) != 0,
            "open C4 modulus geometry mismatch");
    mpz_sub_ui(observed_base, modulus, offset);
    if (corpus.rows.empty() || row != previous_row) {
      require(corpus.rows.empty() || row == previous_row + 1u,
              "open C4 rows are not contiguous");
      corpus.rows.emplace_back(new OpenRow());
      OpenRow& out = *corpus.rows.back();
      out.hazard = hazard;
      out.scan_begin = corpus.scan_begin;
      out.scan_end = corpus.scan_end;
      out.global_begin = i;
      mpz_set(out.base, observed_base);
      mpz_set(coordinate, out.base);
      mpz_add_ui(coordinate, coordinate, corpus.scan_begin);
      out.safe_gap = safe_span(coordinate, target_q48);
      previous_row = row;
    }
    OpenRow& out = *corpus.rows.back();
    require(mpz_cmp(out.base, observed_base) == 0 &&
                (out.offsets.empty() || offset > out.offsets.back()),
            "open C4 row base/order drifted");
    const bool canonical = mpz_probab_prime_p(modulus, 25) > 0;
    require(canonical == (pass != 0u),
            "open C4 signed Euler differs from GMP");
    out.offsets.push_back(offset);
    out.truth.push_back(canonical ? 1u : 0u);
    canonical_primes += canonical ? 1u : 0u;
  }
  mpz_clears(coordinate, observed_base, modulus, nullptr);
  require(corpus.rows.size() == 8u && canonical_primes == 104u,
          "open C4 corpus identity mismatch");

  corpus.composite_bitmaps.assign(
      corpus.rows.size() * corpus.bitmap_words, UINT32_MAX);
  for (std::size_t row = 0u; row < corpus.rows.size(); ++row) {
    OpenRow& source = *corpus.rows[row];
    source.global_begin = static_cast<std::uint32_t>(corpus.offsets.size());
    corpus.bases.push_back(export_anchor(source.base));
    for (std::size_t local = 0u; local < source.offsets.size(); ++local) {
      const std::uint32_t offset = source.offsets[local];
      corpus.offsets.push_back(offset);
      corpus.candidate_rows.push_back(static_cast<std::uint32_t>(row));
      corpus.truth.push_back(source.truth[local]);
      corpus.composite_bitmaps[row * corpus.bitmap_words + (offset >> 5u)] &=
          ~(1u << (offset & 31u));
    }
    source.global_end = static_cast<std::uint32_t>(corpus.offsets.size());
  }
  require(corpus.offsets.size() == kC4Records,
          "open C4 flattened count mismatch");
  return corpus;
}

std::vector<OpenWindow> build_open_windows(const OpenCorpus& corpus) {
  std::vector<OpenWindow> windows;
  for (std::size_t row = 0u; row < corpus.rows.size(); ++row) {
    const OpenRow& source = *corpus.rows[row];
    require(source.safe_gap >= 2u &&
                source.global_end - source.global_begin >= 2u,
            "open C4 edge-inward geometry unsupported");
    OpenWindow left;
    left.row = row;
    OpenWindow right;
    right.row = row;
    for (std::uint32_t global = source.global_begin;
         global < source.global_end; ++global)
      left.order.push_back(global);
    for (std::uint32_t global = source.global_end;
         global != source.global_begin; --global)
      right.order.push_back(global - 1u);
    windows.push_back(std::move(left));
    windows.push_back(std::move(right));
  }
  require(windows.size() == corpus.rows.size() * 2u,
          "open C4 edge-inward window count mismatch");
  return windows;
}

void upload_open_device(OpenDevice& device, const OpenCorpus& corpus) {
  upload(device.bases.pointer, corpus.bases, "open bases H2D");
  upload(device.offsets.pointer, corpus.offsets, "open offsets H2D");
  upload(device.candidate_rows.pointer, corpus.candidate_rows,
         "open candidate rows H2D");
  upload(device.composite_bitmaps.pointer, corpus.composite_bitmaps,
         "open production bitmap H2D");
  upload(device.truth.pointer, corpus.truth, "open exact truth H2D");
}

PhysicalBatch run_physical_batch(const OpenCorpus& corpus,
                                 OpenDevice& device,
                                 const std::vector<std::uint32_t>& queries,
                                 bool inject_false_positive = false) {
  require(!queries.empty() && queries.size() <= corpus.offsets.size(),
          "open physical batch shape mismatch");
  const auto wall_begin = std::chrono::steady_clock::now();
  upload(device.queries.pointer, queries, "open queries H2D");
  cuda_require(cudaMemset(device.query_error.pointer, 0, sizeof(std::uint32_t)),
               "open query error reset");
  PhysicalBatch result;
  result.gpu_ms += timed_kernel([&]() {
    validate_bitmap_queries<<<
        (static_cast<std::uint32_t>(queries.size()) + 255u) / 256u, 256u>>>(
            device.offsets.pointer, device.candidate_rows.pointer,
            device.queries.pointer,
            static_cast<std::uint32_t>(queries.size()),
            device.composite_bitmaps.pointer, corpus.bitmap_words,
            corpus.scan_begin, corpus.scan_end, device.query_error.pointer);
  }, "validate_bitmap_queries launch");
  require(download(device.query_error.pointer, 1u,
                   "open query error D2H")[0] == 0u,
          "open scheduler queried a composite bitmap position");

  constexpr std::uint32_t instances_per_block = kBlockThreads / kTpi;
  const std::uint32_t blocks =
      (static_cast<std::uint32_t>(queries.size()) +
       instances_per_block - 1u) /
      instances_per_block;
  result.gpu_ms += timed_kernel([&]() {
    materialize_and_euler<<<blocks, kBlockThreads>>>(
        device.bases.pointer, device.candidate_rows.pointer,
        device.offsets.pointer, device.queries.pointer, device.euler.pointer,
        static_cast<std::uint32_t>(queries.size()));
  }, "open materialize_and_euler launch");
  if (inject_false_positive) {
    cuda_require(cudaMemset(device.injected_candidate.pointer, 0xff,
                            sizeof(std::uint32_t)),
                 "open injection sentinel reset");
    result.gpu_ms += timed_kernel([&]() {
      inject_one_cgbn_false_positive<<<
          (static_cast<std::uint32_t>(queries.size()) + 255u) / 256u, 256u>>>(
              device.euler.pointer, device.queries.pointer,
              device.truth.pointer,
              static_cast<std::uint32_t>(queries.size()),
              device.injected_candidate.pointer);
    }, "inject_one_cgbn_false_positive launch");
    result.injected_candidate = download(
        device.injected_candidate.pointer, 1u,
        "open injected candidate D2H")[0];
  }
  const std::vector<std::uint8_t> euler = download(
      device.euler.pointer, queries.size(), "open Euler D2H");

  result.exact.resize(queries.size(), 0u);
  mpz_t candidate;
  mpz_init(candidate);
  for (std::size_t i = 0u; i < queries.size(); ++i) {
    const std::uint32_t global = queries[i];
    require(global < corpus.offsets.size() && euler[i] <= 1u,
            "open Euler result shape mismatch");
    if (euler[i] != 0u) {
      ++result.euler_passes;
      ++result.gmp_calls;
      const std::uint32_t row = corpus.candidate_rows[global];
      mpz_set(candidate, corpus.rows[row]->base);
      mpz_add_ui(candidate, candidate,
                 static_cast<unsigned long>(corpus.offsets[global]));
      result.exact[i] =
          mpz_probab_prime_p(candidate, 25) > 0 ? 1u : 0u;
    }
    require(result.exact[i] == corpus.truth[global],
            "open CGBN/GMP decision differs from sealed C4 truth");
  }
  mpz_clear(candidate);
  result.wall_ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - wall_begin).count();
  return result;
}

AnchorAcquisition acquire_open_anchors(const OpenCorpus& corpus,
                                       OpenDevice& device,
                                       bool inject_false_positive) {
  const auto wall_begin = std::chrono::steady_clock::now();
  AnchorAcquisition out;
  out.states.assign(corpus.offsets.size(), kUnknown);
  out.forced_fallback_rows.assign(corpus.rows.size(), 0u);
  out.windows = build_open_windows(corpus);
  std::vector<std::uint8_t> pending(corpus.offsets.size(), 0u);
  bool injection_pending = inject_false_positive;

  for (;;) {
    bool all_terminal = true;
    std::vector<std::uint32_t> queries;
    std::fill(pending.begin(), pending.end(), std::uint8_t{0u});
    for (OpenWindow& window : out.windows) {
      if (out.forced_fallback_rows[window.row] != 0u) {
        window.anchor = UINT32_MAX;
        window.missing = true;
        continue;
      }
      if (window.anchor != UINT32_MAX || window.missing) continue;
      all_terminal = false;
      bool waiting = false;
      for (const std::uint32_t global : window.order) {
        if (out.states[global] == 1u) {
          window.anchor = global;
          break;
        }
        if (out.states[global] == 0u) continue;
        if (pending[global] == 0u) {
          pending[global] = 1u;
          queries.push_back(global);
        }
        waiting = true;
        break;
      }
      if (window.anchor == UINT32_MAX && !waiting)
        window.missing = true;
    }
    if (all_terminal) break;
    bool now_terminal = true;
    for (const OpenWindow& window : out.windows)
      now_terminal = now_terminal &&
                     (window.anchor != UINT32_MAX || window.missing);
    if (now_terminal) break;
    require(!queries.empty(), "open anchor scheduler made no progress");

    const PhysicalBatch batch = run_physical_batch(
        corpus, device, queries, injection_pending);
    ++out.rounds;
    out.tests += queries.size();
    out.gmp_calls += batch.gmp_calls;
    out.gpu_ms += batch.gpu_ms;
    for (std::size_t i = 0u; i < queries.size(); ++i) {
      out.states[queries[i]] = batch.exact[i];
      out.query_fnv64 = mix(out.query_fnv64, queries[i]);
    }
    if (batch.injected_candidate != UINT32_MAX) {
      injection_pending = false;
      out.injected_candidate = batch.injected_candidate;
      const std::size_t row =
          corpus.candidate_rows[batch.injected_candidate];
      out.forced_fallback_rows[row] = 1u;
      const OpenRow& source = *corpus.rows[row];
      for (std::uint32_t global = source.global_begin;
           global < source.global_end; ++global)
        out.states[global] = kUnknown;
      for (OpenWindow& window : out.windows) {
        if (window.row == row) {
          window.anchor = UINT32_MAX;
          window.missing = true;
        }
      }
    }
  }
  out.wall_ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - wall_begin).count();
  return out;
}

std::vector<RowCertificate> certify_open_rows(
    const OpenCorpus& corpus, const AnchorAcquisition& acquisition) {
  std::vector<RowCertificate> certificates(corpus.rows.size());
  for (const OpenWindow& window : acquisition.windows) {
    RowCertificate& certificate = certificates[window.row];
    if (window.missing || window.anchor == UINT32_MAX) {
      certificate.fallback = true;
      continue;
    }
    require(acquisition.states[window.anchor] == 1u,
            "open provisional anchor was not exact-prime verified");
    certificate.anchors.push_back(window.anchor);
  }
  for (std::size_t row = 0u; row < certificates.size(); ++row) {
    RowCertificate& certificate = certificates[row];
    if (acquisition.forced_fallback_rows[row] != 0u)
      certificate.fallback = true;
    std::sort(certificate.anchors.begin(), certificate.anchors.end(),
              [&](std::uint32_t left, std::uint32_t right) {
                return corpus.offsets[left] < corpus.offsets[right];
              });
    certificate.anchors.erase(
        std::unique(certificate.anchors.begin(), certificate.anchors.end()),
        certificate.anchors.end());
    if (certificate.anchors.size() < 2u) certificate.fallback = true;
    if (!certificate.fallback) {
      for (std::size_t i = 1u; i < certificate.anchors.size(); ++i) {
        if (corpus.offsets[certificate.anchors[i]] -
                corpus.offsets[certificate.anchors[i - 1u]] >
            corpus.rows[row]->safe_gap) {
          certificate.fallback = true;
          break;
        }
      }
    }
    if (!certificate.fallback) {
      certificate.first_anchor = certificate.anchors.front();
      certificate.last_anchor = certificate.anchors.back();
    }
  }
  return certificates;
}

std::vector<OpenGap> build_open_gaps(
    const OpenCorpus& corpus, const std::vector<std::uint8_t>& states) {
  require(states.size() == corpus.offsets.size(),
          "open gap state shape mismatch");
  std::vector<OpenGap> gaps;
  mpz_t coordinate;
  mpz_init(coordinate);
  for (const auto& owned : corpus.rows) {
    const OpenRow& row = *owned;
    bool have_left = false;
    std::uint32_t left = 0u;
    for (std::uint32_t global = row.global_begin;
         global < row.global_end; ++global) {
      if (states[global] != 1u) continue;
      const std::uint32_t right =
          static_cast<std::uint32_t>(corpus.offsets[global]);
      if (have_left) {
        mpz_set(coordinate, row.base);
        mpz_add_ui(coordinate, coordinate, left);
        if (right - left > safe_span(coordinate, q48(22u)))
          gaps.push_back({row.hazard, left, right});
      }
      left = right;
      have_left = true;
    }
  }
  mpz_clear(coordinate);
  return gaps;
}

VariantResult run_open_variant(const OpenCorpus& corpus, OpenDevice& device,
                               bool filter_enabled,
                               bool inject_false_positive = false) {
  const auto full_begin = std::chrono::steady_clock::now();
  VariantResult result;
  if (!filter_enabled) {
    std::vector<std::uint32_t> exhaustive(corpus.offsets.size());
    std::iota(exhaustive.begin(), exhaustive.end(), 0u);
    const PhysicalBatch batch = run_physical_batch(
        corpus, device, exhaustive, false);
    result.states = batch.exact;
    result.gpu_ms = batch.gpu_ms;
    result.completion_wall_ms = batch.wall_ms;
    result.completion_tests = exhaustive.size();
    result.completion_gmp_calls = batch.gmp_calls;
    result.completed_fermat_tests = exhaustive.size();
    for (const std::uint32_t global : exhaustive)
      result.query_fnv64 = mix(result.query_fnv64, global);
    result.gaps = build_open_gaps(corpus, result.states);
    result.full_wall_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - full_begin).count();
    return result;
  }
  AnchorAcquisition acquisition = acquire_open_anchors(
      corpus, device, inject_false_positive);
  result.anchor_wall_ms = acquisition.wall_ms;
  result.anchor_tests = acquisition.tests;
  result.anchor_gmp_calls = acquisition.gmp_calls;
  result.anchor_rounds = acquisition.rounds;
  result.query_fnv64 = acquisition.query_fnv64;
  result.injected_candidate = acquisition.injected_candidate;
  result.gpu_ms = acquisition.gpu_ms;
  result.states = acquisition.states;

  const std::vector<RowCertificate> certificates =
      certify_open_rows(corpus, acquisition);
  std::vector<std::uint32_t> completion;
  for (std::size_t row = 0u; row < corpus.rows.size(); ++row) {
    const OpenRow& source = *corpus.rows[row];
    const RowCertificate& certificate = certificates[row];
    const bool hostile_fallback =
        acquisition.forced_fallback_rows[row] != 0u;
    if (hostile_fallback) ++result.hostile_fallback_rows;
    if (certificate.fallback) {
      ++result.fallback_rows;
    } else {
      ++result.covered_rows;
      result.anchors += certificate.anchors.size();
    }
    for (std::uint32_t global = source.global_begin;
         global < source.global_end; ++global) {
      bool query = false;
      if (hostile_fallback) {
        // Hostile evidence invalidates the complete speculative transaction.
        // Replay every member, including provisional work, before publishing.
        query = true;
        ++result.hostile_full_replay_tests;
      } else if (certificate.fallback) {
        // Transactional fail-open: the complete original row remains owned by
        // the exact path.  Exact provisional decisions are reusable; every
        // still-unknown member is now resolved, and nothing was published.
        query = result.states[global] == kUnknown;
      } else {
        const std::uint64_t offset = corpus.offsets[global];
        const std::uint64_t first =
            corpus.offsets[certificate.first_anchor];
        const std::uint64_t last =
            corpus.offsets[certificate.last_anchor];
        query = result.states[global] == kUnknown &&
                (offset < first || offset > last);
      }
      if (query) completion.push_back(global);
    }
    if (filter_enabled && certificate.fallback)
      result.fallback_replay_tests +=
          source.global_end - source.global_begin;
  }

  if (!completion.empty()) {
    const PhysicalBatch batch = run_physical_batch(corpus, device, completion);
    result.completion_wall_ms = batch.wall_ms;
    result.completion_gmp_calls = batch.gmp_calls;
    result.gpu_ms += batch.gpu_ms;
    for (std::size_t i = 0u; i < completion.size(); ++i) {
      result.states[completion[i]] = batch.exact[i];
      result.query_fnv64 = mix(result.query_fnv64, completion[i]);
    }
  }
  result.completion_tests = completion.size();
  result.completed_fermat_tests =
      result.anchor_tests + result.completion_tests;

  for (std::size_t row = 0u; row < corpus.rows.size(); ++row) {
    const OpenRow& source = *corpus.rows[row];
    const RowCertificate& certificate = certificates[row];
    for (std::uint32_t global = source.global_begin;
         global < source.global_end; ++global) {
      if (result.states[global] != kUnknown) continue;
      require(filter_enabled && !certificate.fallback &&
                  corpus.offsets[global] >
                      corpus.offsets[certificate.first_anchor] &&
                  corpus.offsets[global] <
                      corpus.offsets[certificate.last_anchor],
              "open scheduler left an uncertified candidate unresolved");
      ++result.certified_candidates;
    }
  }
  result.gaps = build_open_gaps(corpus, result.states);
  result.full_wall_ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - full_begin).count();
  return result;
}

int run_open_gate_main(int argc, char** argv) {
  try {
    const char* fixture_path = argument(argc, argv, "--fixture");
    const std::uint32_t device_ordinal = static_cast<std::uint32_t>(parse_u64(
        argument(argc, argv, "--device") ? argument(argc, argv, "--device")
                                          : "0",
        "--device", 0u, 31u));
    const char* hostile_value = argument(
        argc, argv, "--inject-false-positive");
    const bool hostile = hostile_value != nullptr &&
                         parse_u64(hostile_value,
                                   "--inject-false-positive", 0u, 1u) != 0u;
    require(fixture_path != nullptr && (argc == 5 || argc == 7),
            "usage: e03c3-real-c4-open-boundary-cuda-gate --fixture FILE --device N [--inject-false-positive 0|1]");

    int device_count = 0;
    cuda_require(cudaGetDeviceCount(&device_count), "open cudaGetDeviceCount");
    require(device_ordinal < static_cast<std::uint32_t>(device_count),
            "open device ordinal unavailable");
    cuda_require(cudaSetDevice(static_cast<int>(device_ordinal)),
                 "open cudaSetDevice");
    cudaDeviceProp properties{};
    cuda_require(cudaGetDeviceProperties(
                     &properties, static_cast<int>(device_ordinal)),
                 "open cudaGetDeviceProperties");
    require(properties.major == 8 && properties.minor == 6,
            "open C4 gate requires sm_86");
    cuda_require(cudaFree(nullptr), "open CUDA context warmup");

    const OpenCorpus corpus = load_open_c4(fixture_path, q48(22u));
    const std::vector<OpenGap> gold = build_open_gaps(corpus, corpus.truth);
    const std::uint64_t gold_digest = open_gap_digest(gold);
    OpenDevice device(corpus);
    upload_open_device(device, corpus);

    // Warm the exact arithmetic without entering either timed contract.
    const std::vector<std::uint32_t> warm{0u};
    (void)run_physical_batch(corpus, device, warm);

    const VariantResult off = run_open_variant(corpus, device, false, false);
    const VariantResult on = run_open_variant(
        corpus, device, true, hostile);
    require(off.gaps == gold && on.gaps == gold,
            "open OFF/ON gap ledger differs from exhaustive GMP gold");
    require(off.query_fnv64 != kFnvOffset && on.query_fnv64 != kFnvOffset &&
                off.anchor_tests == 0u && off.anchor_rounds == 0u,
            "open exhaustive OFF or adaptive ON did not execute");
    require(on.completed_fermat_tests < off.completed_fermat_tests &&
                on.certified_candidates != 0u &&
                on.fallback_rows != 0u &&
                on.fallback_replay_tests != 0u,
            "open C4 gate did not physically suppress PRP with fallback");
    if (!hostile) {
      require(off.completed_fermat_tests == 2160u &&
                  on.completed_fermat_tests == 466u &&
                  on.certified_candidates == 1694u &&
                  on.covered_rows == 7u && on.fallback_rows == 1u &&
                  on.anchors == 14u,
              "open C4 edge-inward sealed identity drifted");
    } else {
      require(on.injected_candidate != UINT32_MAX &&
                  on.hostile_fallback_rows == 1u &&
                  on.hostile_full_replay_tests != 0u,
              "hostile false-positive did not force whole-row replay");
    }

    const double wall_ratio = off.full_wall_ms / on.full_wall_ms;
    const double gpu_ratio = off.gpu_ms / on.gpu_ms;
    std::cout << std::fixed << std::setprecision(6)
              << "E03C3_REAL_C4_OPEN_BOUNDARY status=EXACT_PASS_PRE_PRP"
              << " default_off=1 production_linked=0 miner_e2e_claim=0"
              << " device=\"" << properties.name << "\""
              << " device_uuid=" << device_uuid(properties.uuid)
              << " cc=" << properties.major << properties.minor
              << " fixture_sha256=" << kC4FixtureSha256
              << " rows=" << corpus.rows.size()
              << " strategy=edge_inward"
              << " exhaustive_candidates=" << corpus.offsets.size()
              << " off_completed_fermat_tests="
              << off.completed_fermat_tests
              << " on_completed_fermat_tests="
              << on.completed_fermat_tests
              << " physically_avoided_fermat_tests="
              << off.completed_fermat_tests - on.completed_fermat_tests
              << " off_anchor_tests=" << off.anchor_tests
              << " on_anchor_tests=" << on.anchor_tests
              << " anchor_rounds=" << on.anchor_rounds
              << " off_anchor_wall_ms=" << off.anchor_wall_ms
              << " on_anchor_wall_ms=" << on.anchor_wall_ms
              << " off_anchor_gmp_calls=" << off.anchor_gmp_calls
              << " on_anchor_gmp_calls=" << on.anchor_gmp_calls
              << " off_completion_tests=" << off.completion_tests
              << " on_completion_tests=" << on.completion_tests
              << " on_fallback_replay_tests="
              << on.fallback_replay_tests
              << " injected_false_positive=" << (hostile ? 1 : 0)
              << " injected_candidate=" << on.injected_candidate
              << " hostile_fallback_rows=" << on.hostile_fallback_rows
              << " hostile_full_replay_tests="
              << on.hostile_full_replay_tests
              << " covered_rows=" << on.covered_rows
              << " fallback_rows=" << on.fallback_rows
              << " verified_anchors=" << on.anchors
              << " certified_candidates=" << on.certified_candidates
              << " off_gpu_ms=" << off.gpu_ms
              << " on_gpu_ms=" << on.gpu_ms
              << " off_full_wall_ms=" << off.full_wall_ms
              << " on_full_wall_ms=" << on.full_wall_ms
              << " gpu_ratio_off_over_on=" << gpu_ratio
              << " wall_ratio_off_over_on=" << wall_ratio
              << " gold_gap_hits=" << gold.size()
              << " off_gap_hits=" << off.gaps.size()
              << " on_gap_hits=" << on.gaps.size()
              << " gold_gap_fnv64=" << gold_digest
              << " off_gap_fnv64=" << open_gap_digest(off.gaps)
              << " on_gap_fnv64=" << open_gap_digest(on.gaps)
              << " bitmap_input=1 moduli_materialized_only_for_queries=1"
              << " manufactured_prevprime_calls=0"
              << " manufactured_nextprime_calls=0"
              << " whole_row_fallback=PASS"
              << " hostile_rollback=" << (hostile ? "PASS" : "NOT_RUN")
              << " partial_publish=0"
              << " exact_gap_digest=PASS conservation=PASS"
              << " evidence_boundary=standalone_pre_prp_component\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "E03C3_REAL_C4_OPEN_BOUNDARY status=FAIL reason="
              << error.what() << '\n';
    return 1;
  }
}

}  // namespace

#ifndef E03C3_OPEN_BOUNDARY_NO_MAIN
int main(int argc, char** argv) { return run_open_gate_main(argc, argv); }
#endif

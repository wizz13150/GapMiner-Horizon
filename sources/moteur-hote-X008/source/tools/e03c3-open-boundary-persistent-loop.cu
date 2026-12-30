// SPDX-License-Identifier: GPL-3.0-or-later
// E03c3 fused edge-inward production-bitmap falsifier.

#define E03C3_OPEN_BOUNDARY_NO_MAIN 1
#include "e03c3-real-c4-open-boundary-cuda-gate.cu"

namespace {

constexpr std::uint32_t kPersistentWavePerSide = 16u;
constexpr std::uint32_t kPersistentGroups = kBlockThreads / kTpi;
static_assert(kPersistentGroups == 32u, "persistent wave requires 32 groups");

struct PersistentRowResult {
  std::uint32_t left_anchor;
  std::uint32_t right_anchor;
  std::uint32_t completed_fermat_tests;
  std::uint32_t base2_positives;
  std::uint32_t covered;
  std::uint32_t fallback;
};

struct PersistentDevice {
  DeviceAllocation<cgbn_mem_t<kBits>> bases;
  DeviceAllocation<std::uint32_t> composites;
  DeviceAllocation<std::uint64_t> safe_gaps;
  DeviceAllocation<std::uint8_t> output;
  DeviceAllocation<std::uint64_t> flat_offsets;
  DeviceAllocation<std::uint32_t> flat_rows;
  DeviceAllocation<std::uint32_t> queries;
  DeviceAllocation<std::uint8_t> euler;

  PersistentDevice(std::size_t rows, std::size_t bitmap_words,
                   std::size_t candidates, std::size_t output_bytes)
      : bases(rows), composites(rows * bitmap_words), safe_gaps(rows),
        output(output_bytes), flat_offsets(candidates), flat_rows(candidates),
        queries(candidates), euler(candidates) {}
};

struct PersistentRun {
  double gpu_ms = 0.0;
  double wall_ms = 0.0;
  double kernel_d2h_wall_ms = 0.0;
  double hot_verifier_wall_ms = 0.0;
  double oracle_wall_ms = 0.0;
  std::uint64_t gmp_calls = 0u;
  std::uint64_t completed = 0u;
  std::uint64_t positives = 0u;
  std::uint64_t covered_rows = 0u;
  std::uint64_t fallback_rows = 0u;
  std::uint64_t certified = 0u;
  std::uint64_t hostile_rows = 0u;
  std::uint64_t hostile_replay_tests = 0u;
  std::vector<std::uint8_t> states;
};

struct PersistentComparison {
  double off_gpu_ms = 0.0;
  double off_wall_ms = 0.0;
  double off_kernel_d2h_wall_ms = 0.0;
  double off_hot_verifier_wall_ms = 0.0;
  double off_oracle_wall_ms = 0.0;
  std::uint64_t off_gmp_calls = 0u;
  std::uint64_t off_completed = 0u;
  PersistentRun on;
};

template <class Env, class Bn, class BnLocal>
__device__ __forceinline__ bool persistent_euler_offset(
    Env& env, cgbn_mem_t<kBits>* bases, std::uint32_t row,
    std::uint32_t offset, BnLocal* local_window) {
  Bn modulus;
  Bn exponent;
  Bn power;
  Bn multiplier;
  cgbn_load(env, modulus, bases + row);
  cgbn_add_ui32(env, modulus, modulus, offset);
  cgbn_sub_ui32(env, exponent, modulus, 1u);
  cgbn_shift_right(env, exponent, exponent, 1u);
  const std::uint32_t inverse = prepare_base_two(env, power, modulus);
  cgbn_negate(env, multiplier, modulus);
  cgbn_store(env, local_window, multiplier);
  cgbn_store(env, local_window + 1u, power);
#pragma unroll 1
  for (std::uint32_t index = 2u; index < (1u << kWindowBits); ++index) {
    double_modulo(env, power, modulus);
    cgbn_store(env, local_window + index, power);
  }
  std::int32_t position =
      static_cast<std::int32_t>(kBits - cgbn_clz(env, exponent));
  const std::int32_t leading = position % kWindowBits;
  position -= leading == 0 ? static_cast<std::int32_t>(kWindowBits) : leading;
  std::uint32_t index = cgbn_extract_bits_ui32(
      env, exponent, static_cast<std::uint32_t>(position), kWindowBits);
  cgbn_load(env, power, local_window + index);
  while (position > 0) {
#pragma unroll 1
    for (std::uint32_t square = 0u; square < kWindowBits; ++square)
      cgbn_mont_sqr(env, power, power, modulus, inverse);
    position -= static_cast<std::int32_t>(kWindowBits);
    index = cgbn_extract_bits_ui32(
        env, exponent, static_cast<std::uint32_t>(position), kWindowBits);
    cgbn_load(env, multiplier, local_window + index);
    cgbn_mont_mul(env, power, power, multiplier, modulus, inverse);
  }
  cgbn_mont2bn(env, power, power, modulus, inverse);
  return passes_euler_jacobi(env, power, modulus);
}

__device__ __forceinline__ bool persistent_survivor(
    const std::uint32_t* composite, std::uint32_t offset) {
  return (composite[offset >> 5u] & (1u << (offset & 31u))) == 0u;
}

__device__ __forceinline__ bool persistent_tested(
    const std::uint32_t* tested, std::uint32_t offset) {
  return (tested[offset >> 5u] & (1u << (offset & 31u))) != 0u;
}

__global__ void persistent_edge_inward_rows(
    cgbn_mem_t<kBits>* bases, const std::uint32_t* composite_bitmaps,
    std::uint32_t* tested_bitmaps, std::uint32_t* positive_bitmaps,
    const std::uint64_t* safe_gaps, std::uint32_t row_count,
    std::uint32_t scan_begin, std::uint32_t scan_end,
    std::uint32_t bitmap_words, bool filter_enabled,
    bool inject_false_positive, std::uint32_t inject_row,
    std::uint32_t inject_offset,
    PersistentRowResult* row_results) {
  using context = cgbn_context_t<kTpi, CgbnParameters>;
  using env_type = cgbn_env_t<context, kBits>;
  using bn = typename env_type::cgbn_t;
  using bn_local = typename env_type::cgbn_local_t;
  const std::uint32_t row = blockIdx.x;
  if (row >= row_count) return;
  const std::uint32_t group = threadIdx.x / kTpi;
  const std::uint32_t group_lane = threadIdx.x % kTpi;
  context cgbn_context(cgbn_no_checks, nullptr, group);
  env_type env(cgbn_context);
  bn_local local_window[1u << kWindowBits];
  const std::uint32_t* composite =
      composite_bitmaps + static_cast<std::size_t>(row) * bitmap_words;
  std::uint32_t* tested =
      tested_bitmaps + static_cast<std::size_t>(row) * bitmap_words;
  std::uint32_t* positive =
      positive_bitmaps + static_cast<std::size_t>(row) * bitmap_words;

  __shared__ std::uint32_t offsets[kPersistentGroups];
  __shared__ std::uint8_t results[kPersistentGroups];
  __shared__ std::uint32_t left_cursor;
  __shared__ std::uint32_t right_cursor;
  __shared__ std::uint32_t left_anchor;
  __shared__ std::uint32_t right_anchor;
  __shared__ std::uint32_t left_count;
  __shared__ std::uint32_t wave_count;
  __shared__ std::uint32_t completed;
  __shared__ std::uint32_t positives;
  __shared__ std::uint32_t fallback;
  __shared__ std::uint32_t finished;

  if (threadIdx.x == 0u) {
    left_cursor = scan_begin;
    right_cursor = scan_end;
    left_anchor = UINT32_MAX;
    right_anchor = UINT32_MAX;
    completed = 0u;
    positives = 0u;
    fallback = filter_enabled ? 0u : 1u;
    finished = 0u;
  }
  __syncthreads();

  while (finished == 0u) {
    if (threadIdx.x == 0u) {
      wave_count = 0u;
      left_count = 0u;
      if (fallback == 0u) {
        if (left_anchor == UINT32_MAX) {
          while (left_cursor < right_cursor &&
                 left_count < kPersistentWavePerSide) {
            const std::uint32_t offset = left_cursor++;
            if (persistent_survivor(composite, offset) &&
                !persistent_tested(tested, offset))
              offsets[wave_count++] = offset, ++left_count;
          }
        }
        if (right_anchor == UINT32_MAX) {
          std::uint32_t right_added = 0u;
          while (right_cursor > left_cursor &&
                 right_added < kPersistentWavePerSide) {
            const std::uint32_t offset = --right_cursor;
            if (persistent_survivor(composite, offset) &&
                !persistent_tested(tested, offset))
              offsets[wave_count++] = offset, ++right_added;
          }
        }
        if (wave_count == 0u) {
          fallback = 1u;
          left_cursor = scan_begin;
        }
      }
      if (fallback != 0u && wave_count == 0u) {
        while (left_cursor < scan_end && wave_count < kPersistentGroups) {
          const std::uint32_t offset = left_cursor++;
          if (persistent_survivor(composite, offset) &&
              !persistent_tested(tested, offset))
            offsets[wave_count++] = offset;
        }
        if (wave_count == 0u) finished = 1u;
      }
    }
    if (threadIdx.x < kPersistentGroups) results[threadIdx.x] = 0u;
    __syncthreads();
    if (finished != 0u) break;

    bool pass = false;
    if (group < wave_count)
      pass = persistent_euler_offset<env_type, bn, bn_local>(
          env, bases, row, offsets[group], local_window);
    if (group < wave_count && inject_false_positive && row == inject_row &&
        offsets[group] == inject_offset)
      pass = true;
    if (group < wave_count && group_lane == 0u)
      results[group] = pass ? 1u : 0u;
    __syncthreads();

    if (threadIdx.x == 0u) {
      completed += wave_count;
      for (std::uint32_t index = 0u; index < wave_count; ++index) {
        const std::uint32_t offset = offsets[index];
        atomicOr(tested + (offset >> 5u), 1u << (offset & 31u));
        if (results[index] != 0u) {
          ++positives;
          atomicOr(positive + (offset >> 5u), 1u << (offset & 31u));
        }
      }
      if (fallback == 0u) {
        if (left_anchor == UINT32_MAX) {
          for (std::uint32_t index = 0u; index < left_count; ++index) {
            if (results[index] != 0u) {
              left_anchor = offsets[index];
              break;
            }
          }
        }
        if (right_anchor == UINT32_MAX) {
          for (std::uint32_t index = left_count; index < wave_count; ++index) {
            if (results[index] != 0u) {
              right_anchor = offsets[index];
              break;
            }
          }
        }
        if (left_anchor != UINT32_MAX && right_anchor != UINT32_MAX) {
          if (left_anchor < right_anchor &&
              static_cast<std::uint64_t>(right_anchor - left_anchor) <=
                  safe_gaps[row]) {
            finished = 1u;
          } else {
            fallback = 1u;
            left_cursor = scan_begin;
          }
        } else if (left_cursor >= right_cursor) {
          fallback = 1u;
          left_cursor = scan_begin;
        }
      }
    }
    __syncthreads();
  }

  if (threadIdx.x == 0u) {
    PersistentRowResult out{};
    out.left_anchor = left_anchor;
    out.right_anchor = right_anchor;
    out.completed_fermat_tests = completed;
    out.base2_positives = positives;
    out.covered = filter_enabled && fallback == 0u ? 1u : 0u;
    out.fallback = fallback;
    row_results[row] = out;
  }
}

std::uint8_t exact_prime_at(const OpenCorpus& corpus, std::size_t row,
                            std::uint32_t offset) {
  mpz_t candidate;
  mpz_init_set(candidate, corpus.rows[row]->base);
  mpz_add_ui(candidate, candidate, static_cast<unsigned long>(offset));
  const std::uint8_t exact =
      mpz_probab_prime_p(candidate, 25) > 0 ? 1u : 0u;
  mpz_clear(candidate);
  return exact;
}

std::pair<std::uint32_t, std::uint32_t> hostile_edge(
    const OpenCorpus& corpus) {
  for (std::size_t row = 0u; row < corpus.rows.size(); ++row) {
    const OpenRow& source = *corpus.rows[row];
    if (source.truth.front() == 0u)
      return {static_cast<std::uint32_t>(row), source.offsets.front()};
    if (source.truth.back() == 0u)
      return {static_cast<std::uint32_t>(row), source.offsets.back()};
  }
  throw std::runtime_error("persistent hostile edge has no exact composite");
}

PersistentRun run_persistent_unique(const OpenCorpus& corpus,
                                    OpenDevice& replay_device,
                                    bool inject_false_positive) {
  const std::size_t rows = corpus.rows.size();
  const std::size_t bitmap_values = rows * corpus.bitmap_words;
  const std::size_t result_bytes = rows * sizeof(PersistentRowResult);
  const std::size_t bitmap_bytes = bitmap_values * sizeof(std::uint32_t);
  const std::size_t output_bytes = result_bytes + 2u * bitmap_bytes;
  PersistentDevice device(rows, corpus.bitmap_words, corpus.offsets.size(),
                          output_bytes);
  upload(device.bases.pointer, corpus.bases, "persistent bases H2D");
  upload(device.composites.pointer, corpus.composite_bitmaps,
         "persistent bitmap H2D");
  std::vector<std::uint64_t> safe_gaps;
  safe_gaps.reserve(rows);
  for (const auto& row : corpus.rows) safe_gaps.push_back(row->safe_gap);
  upload(device.safe_gaps.pointer, safe_gaps, "persistent safe gaps H2D");
  cuda_require(cudaMemset(device.output.pointer, 0, output_bytes),
               "persistent output reset");

  auto* row_results = reinterpret_cast<PersistentRowResult*>(
      device.output.pointer);
  auto* tested = reinterpret_cast<std::uint32_t*>(
      device.output.pointer + result_bytes);
  auto* positive = reinterpret_cast<std::uint32_t*>(
      device.output.pointer + result_bytes + bitmap_bytes);
  const auto injected = hostile_edge(corpus);
  PersistentRun out;
  const auto wall_begin = std::chrono::steady_clock::now();
  out.gpu_ms = timed_kernel([&]() {
    persistent_edge_inward_rows<<<static_cast<std::uint32_t>(rows),
                                  kBlockThreads>>>(
        device.bases.pointer, device.composites.pointer, tested, positive,
        device.safe_gaps.pointer, static_cast<std::uint32_t>(rows),
        corpus.scan_begin, corpus.scan_end, corpus.bitmap_words, true,
        inject_false_positive, injected.first, injected.second, row_results);
  }, "persistent_edge_inward_rows launch");
  const std::vector<std::uint8_t> output = download(
      device.output.pointer, output_bytes, "persistent single output D2H");
  out.states.assign(corpus.offsets.size(), kUnknown);
  const auto* host_results = reinterpret_cast<const PersistentRowResult*>(
      output.data());
  const auto* host_tested = reinterpret_cast<const std::uint32_t*>(
      output.data() + result_bytes);
  const auto* host_positive = reinterpret_cast<const std::uint32_t*>(
      output.data() + result_bytes + bitmap_bytes);
  std::vector<std::uint32_t> hostile_rows;

  for (std::size_t row = 0u; row < rows; ++row) {
    const OpenRow& source = *corpus.rows[row];
    const PersistentRowResult& result = host_results[row];
    require(result.covered + result.fallback == 1u,
            "persistent row did not terminate exactly once");
    out.completed += result.completed_fermat_tests;
    out.positives += result.base2_positives;
    bool false_anchor = false;
    for (std::uint32_t global = source.global_begin;
         global < source.global_end; ++global) {
      const std::uint32_t offset =
          static_cast<std::uint32_t>(corpus.offsets[global]);
      const std::size_t word = row * corpus.bitmap_words + (offset >> 5u);
      const std::uint32_t mask = 1u << (offset & 31u);
      const bool was_tested = (host_tested[word] & mask) != 0u;
      const bool base2_pass = (host_positive[word] & mask) != 0u;
      require(!base2_pass || was_tested,
              "persistent positive was not physically tested");
      if (!was_tested) continue;
      std::uint8_t exact = 0u;
      if (base2_pass) exact = exact_prime_at(corpus, row, offset);
      if (base2_pass && exact == 0u) false_anchor = true;
      require(exact == corpus.truth[global],
              "persistent CGBN/GMP decision differs from sealed truth");
      out.states[global] = exact;
    }
    if (result.covered != 0u) {
      require(result.left_anchor != UINT32_MAX &&
                  result.right_anchor != UINT32_MAX &&
                  result.left_anchor < result.right_anchor,
              "persistent covered row has invalid anchors");
      const std::uint8_t left_exact =
          exact_prime_at(corpus, row, result.left_anchor);
      const std::uint8_t right_exact =
          exact_prime_at(corpus, row, result.right_anchor);
      false_anchor = false_anchor || left_exact == 0u || right_exact == 0u;
      if (!false_anchor) {
        require(static_cast<std::uint64_t>(result.right_anchor -
                                          result.left_anchor) <=
                    source.safe_gap,
                "persistent exact anchor interval exceeds safe gap");
        ++out.covered_rows;
        for (std::uint32_t global = source.global_begin;
             global < source.global_end; ++global) {
          const std::uint32_t offset =
              static_cast<std::uint32_t>(corpus.offsets[global]);
          if (out.states[global] == kUnknown &&
              offset > result.left_anchor && offset < result.right_anchor) {
            out.states[global] = 0u;
            ++out.certified;
          }
        }
      }
    }
    if (result.fallback != 0u || false_anchor) {
      ++out.fallback_rows;
      if (false_anchor) {
        ++out.hostile_rows;
        hostile_rows.push_back(static_cast<std::uint32_t>(row));
      } else {
        for (std::uint32_t global = source.global_begin;
             global < source.global_end; ++global)
          require(out.states[global] != kUnknown,
                  "persistent fallback did not exhaust its row");
      }
    }
  }

  for (const std::uint32_t row : hostile_rows) {
    const OpenRow& source = *corpus.rows[row];
    std::vector<std::uint32_t> replay;
    for (std::uint32_t global = source.global_begin;
         global < source.global_end; ++global)
      replay.push_back(global);
    const PhysicalBatch batch = run_physical_batch(
        corpus, replay_device, replay, false);
    out.gpu_ms += batch.gpu_ms;
    out.completed += replay.size();
    out.hostile_replay_tests += replay.size();
    for (std::size_t i = 0u; i < replay.size(); ++i)
      out.states[replay[i]] = batch.exact[i];
  }
  for (const std::uint8_t state : out.states)
    require(state != kUnknown,
            "persistent transaction left an unresolved state");
  out.wall_ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - wall_begin).count();
  return out;
}

PersistentComparison run_persistent_replicated(
    const OpenCorpus& corpus, std::uint32_t replicas) {
  require(replicas != 0u, "persistent replica count is zero");
  const std::size_t unique_rows = corpus.rows.size();
  const std::size_t rows = unique_rows * replicas;
  const std::size_t candidates = corpus.offsets.size() * replicas;
  const std::size_t bitmap_values = rows * corpus.bitmap_words;
  const std::size_t result_bytes = rows * sizeof(PersistentRowResult);
  const std::size_t bitmap_bytes = bitmap_values * sizeof(std::uint32_t);
  const std::size_t output_bytes = result_bytes + 2u * bitmap_bytes;
  std::vector<cgbn_mem_t<kBits>> bases;
  std::vector<std::uint32_t> composites;
  std::vector<std::uint64_t> safe_gaps;
  std::vector<std::uint64_t> offsets;
  std::vector<std::uint32_t> candidate_rows;
  std::vector<std::uint8_t> exact_truth;
  std::vector<std::size_t> row_begins;
  bases.reserve(rows);
  composites.reserve(bitmap_values);
  safe_gaps.reserve(rows);
  offsets.reserve(candidates);
  candidate_rows.reserve(candidates);
  exact_truth.reserve(candidates);
  row_begins.reserve(rows + 1u);
  row_begins.push_back(0u);
  for (std::uint32_t replica = 0u; replica < replicas; ++replica) {
    for (std::size_t unique_row = 0u; unique_row < unique_rows;
         ++unique_row) {
      const std::uint32_t row = static_cast<std::uint32_t>(
          static_cast<std::size_t>(replica) * unique_rows + unique_row);
      const OpenRow& source = *corpus.rows[unique_row];
      bases.push_back(corpus.bases[unique_row]);
      safe_gaps.push_back(source.safe_gap);
      const auto bitmap_begin =
          corpus.composite_bitmaps.begin() + unique_row * corpus.bitmap_words;
      composites.insert(composites.end(), bitmap_begin,
                        bitmap_begin + corpus.bitmap_words);
      for (std::uint32_t global = source.global_begin;
           global < source.global_end; ++global) {
        offsets.push_back(corpus.offsets[global]);
        candidate_rows.push_back(row);
        exact_truth.push_back(corpus.truth[global]);
      }
      row_begins.push_back(offsets.size());
    }
  }
  require(bases.size() == rows && offsets.size() == candidates &&
              row_begins.size() == rows + 1u,
          "persistent replicated geometry drifted");

  PersistentDevice device(rows, corpus.bitmap_words, candidates,
                          output_bytes);
  upload(device.bases.pointer, bases, "persistent replicated bases H2D");
  upload(device.composites.pointer, composites,
         "persistent replicated bitmap H2D");
  upload(device.safe_gaps.pointer, safe_gaps,
         "persistent replicated safe gaps H2D");
  upload(device.flat_offsets.pointer, offsets,
         "persistent replicated offsets H2D");
  upload(device.flat_rows.pointer, candidate_rows,
         "persistent replicated rows H2D");
  std::vector<std::uint32_t> queries(candidates);
  std::iota(queries.begin(), queries.end(), 0u);
  upload(device.queries.pointer, queries,
         "persistent replicated OFF queries H2D");

  PersistentComparison comparison;
  comparison.off_completed = candidates;
  const auto off_begin = std::chrono::steady_clock::now();
  constexpr std::uint32_t instances_per_block = kBlockThreads / kTpi;
  const std::uint32_t off_blocks = static_cast<std::uint32_t>(
      (candidates + instances_per_block - 1u) / instances_per_block);
  comparison.off_gpu_ms = timed_kernel([&]() {
    materialize_and_euler<<<off_blocks, kBlockThreads>>>(
        device.bases.pointer, device.flat_rows.pointer,
        device.flat_offsets.pointer, device.queries.pointer,
        device.euler.pointer, static_cast<std::uint32_t>(candidates));
  }, "persistent replicated flat OFF launch");
  const std::vector<std::uint8_t> off_euler = download(
      device.euler.pointer, candidates,
      "persistent replicated flat OFF D2H");
  const auto off_d2h_end = std::chrono::steady_clock::now();
  for (std::size_t index = 0u; index < candidates; ++index) {
    if (off_euler[index] == 0u) continue;
    const std::size_t unique_row = candidate_rows[index] % unique_rows;
    require(exact_prime_at(corpus, unique_row,
                           static_cast<std::uint32_t>(offsets[index])) == 1u,
            "persistent replicated OFF GMP rejected base2 positive");
    ++comparison.off_gmp_calls;
  }
  const auto off_hot_end = std::chrono::steady_clock::now();
  for (std::size_t index = 0u; index < candidates; ++index)
    require(off_euler[index] == exact_truth[index],
            "persistent replicated OFF differs from GMP-sealed truth");
  const auto off_oracle_end = std::chrono::steady_clock::now();
  comparison.off_kernel_d2h_wall_ms =
      std::chrono::duration<double, std::milli>(off_d2h_end - off_begin)
          .count();
  comparison.off_hot_verifier_wall_ms =
      std::chrono::duration<double, std::milli>(off_hot_end - off_d2h_end)
          .count();
  comparison.off_oracle_wall_ms =
      std::chrono::duration<double, std::milli>(off_oracle_end - off_hot_end)
          .count();
  comparison.off_wall_ms = std::chrono::duration<double, std::milli>(
      off_oracle_end - off_begin).count();

  cuda_require(cudaMemset(device.output.pointer, 0, output_bytes),
               "persistent replicated output reset");
  auto* row_results = reinterpret_cast<PersistentRowResult*>(
      device.output.pointer);
  auto* tested = reinterpret_cast<std::uint32_t*>(
      device.output.pointer + result_bytes);
  auto* positive = reinterpret_cast<std::uint32_t*>(
      device.output.pointer + result_bytes + bitmap_bytes);
  const auto on_begin = std::chrono::steady_clock::now();
  comparison.on.gpu_ms = timed_kernel([&]() {
    persistent_edge_inward_rows<<<static_cast<std::uint32_t>(rows),
                                  kBlockThreads>>>(
        device.bases.pointer, device.composites.pointer, tested, positive,
        device.safe_gaps.pointer, static_cast<std::uint32_t>(rows),
        corpus.scan_begin, corpus.scan_end, corpus.bitmap_words, true, false,
        0u, 0u, row_results);
  }, "persistent replicated ON launch");
  const std::vector<std::uint8_t> output = download(
      device.output.pointer, output_bytes,
      "persistent replicated single output D2H");
  const auto on_d2h_end = std::chrono::steady_clock::now();
  const auto* host_results = reinterpret_cast<const PersistentRowResult*>(
      output.data());
  const auto* host_tested = reinterpret_cast<const std::uint32_t*>(
      output.data() + result_bytes);
  const auto* host_positive = reinterpret_cast<const std::uint32_t*>(
      output.data() + result_bytes + bitmap_bytes);
  for (std::size_t row = 0u; row < rows; ++row) {
    const std::size_t unique_row = row % unique_rows;
    const OpenRow& source = *corpus.rows[unique_row];
    const PersistentRowResult& result = host_results[row];
    require(result.covered + result.fallback == 1u,
            "persistent replicated hot row did not terminate");
    for (std::size_t global = row_begins[row];
         global < row_begins[row + 1u]; ++global) {
      const std::uint32_t offset = static_cast<std::uint32_t>(offsets[global]);
      const std::size_t word = row * corpus.bitmap_words + (offset >> 5u);
      const std::uint32_t mask = 1u << (offset & 31u);
      if ((host_positive[word] & mask) == 0u) continue;
      require(exact_prime_at(corpus, unique_row, offset) == 1u,
              "persistent replicated ON GMP rejected base2 positive");
      ++comparison.on.gmp_calls;
    }
    if (result.covered != 0u)
      require(result.left_anchor < result.right_anchor &&
                  static_cast<std::uint64_t>(result.right_anchor -
                                            result.left_anchor) <=
                      source.safe_gap,
              "persistent replicated hot anchor certificate invalid");
  }
  const auto on_hot_end = std::chrono::steady_clock::now();
  comparison.on.kernel_d2h_wall_ms =
      std::chrono::duration<double, std::milli>(on_d2h_end - on_begin)
          .count();
  comparison.on.hot_verifier_wall_ms =
      std::chrono::duration<double, std::milli>(on_hot_end - on_d2h_end)
          .count();
  comparison.on.states.assign(candidates, kUnknown);
  for (std::size_t row = 0u; row < rows; ++row) {
    const std::size_t unique_row = row % unique_rows;
    const OpenRow& source = *corpus.rows[unique_row];
    const PersistentRowResult& result = host_results[row];
    require(result.covered + result.fallback == 1u,
            "persistent replicated row did not terminate");
    comparison.on.completed += result.completed_fermat_tests;
    comparison.on.positives += result.base2_positives;
    for (std::size_t global = row_begins[row];
         global < row_begins[row + 1u]; ++global) {
      const std::uint32_t offset = static_cast<std::uint32_t>(offsets[global]);
      const std::size_t word = row * corpus.bitmap_words + (offset >> 5u);
      const std::uint32_t mask = 1u << (offset & 31u);
      const bool was_tested = (host_tested[word] & mask) != 0u;
      const bool base2_pass = (host_positive[word] & mask) != 0u;
      require(!base2_pass || was_tested,
              "persistent replicated positive was not tested");
      if (was_tested) {
        require(static_cast<std::uint8_t>(base2_pass ? 1u : 0u) ==
                    exact_truth[global],
                "persistent replicated CGBN differs from GMP-sealed truth");
        comparison.on.states[global] = exact_truth[global];
      }
    }
    if (result.covered != 0u) {
      require(result.left_anchor < result.right_anchor &&
                  static_cast<std::uint64_t>(result.right_anchor -
                                            result.left_anchor) <=
                      source.safe_gap,
              "persistent replicated anchor certificate invalid");
      const auto left = std::lower_bound(source.offsets.begin(),
                                         source.offsets.end(),
                                         result.left_anchor);
      const auto right = std::lower_bound(source.offsets.begin(),
                                          source.offsets.end(),
                                          result.right_anchor);
      require(left != source.offsets.end() && *left == result.left_anchor &&
                  right != source.offsets.end() && *right == result.right_anchor &&
                  source.truth[static_cast<std::size_t>(left -
                                                       source.offsets.begin())] == 1u &&
                  source.truth[static_cast<std::size_t>(right -
                                                        source.offsets.begin())] == 1u,
              "persistent replicated anchors are not exact primes");
      ++comparison.on.covered_rows;
      for (std::size_t global = row_begins[row];
           global < row_begins[row + 1u]; ++global) {
        const std::uint32_t offset =
            static_cast<std::uint32_t>(offsets[global]);
        if (comparison.on.states[global] == kUnknown &&
            offset > result.left_anchor && offset < result.right_anchor) {
          comparison.on.states[global] = 0u;
          ++comparison.on.certified;
        }
      }
    } else {
      ++comparison.on.fallback_rows;
    }
    for (std::size_t global = row_begins[row];
         global < row_begins[row + 1u]; ++global)
      require(comparison.on.states[global] != kUnknown,
              "persistent replicated row left unresolved state");
  }
  const std::vector<OpenGap> gold = build_open_gaps(corpus, corpus.truth);
  for (std::uint32_t replica = 0u; replica < replicas; ++replica) {
    const auto begin = comparison.on.states.begin() +
                       static_cast<std::size_t>(replica) *
                           corpus.offsets.size();
    const std::vector<std::uint8_t> states(
        begin, begin + corpus.offsets.size());
    require(build_open_gaps(corpus, states) == gold,
            "persistent replicated ON ledger differs from GMP gold");
  }
  const auto on_oracle_end = std::chrono::steady_clock::now();
  comparison.on.oracle_wall_ms =
      std::chrono::duration<double, std::milli>(on_oracle_end - on_hot_end)
          .count();
  comparison.on.wall_ms = std::chrono::duration<double, std::milli>(
      on_oracle_end - on_begin).count();
  require(comparison.on.completed == 590u * replicas &&
              comparison.on.certified == 1570u * replicas &&
              comparison.on.covered_rows == 7u * replicas &&
              comparison.on.fallback_rows == 1u * replicas,
          "persistent replicated W16 identity drifted");
  return comparison;
}

}  // namespace

int main(int argc, char** argv) {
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
    const std::uint32_t replicas = static_cast<std::uint32_t>(parse_u64(
        argument(argc, argv, "--replicas")
            ? argument(argc, argv, "--replicas")
            : "64",
        "--replicas", 1u, 4096u));
    require(fixture_path != nullptr,
            "usage: e03c3-open-boundary-persistent-loop --fixture FILE --device N [--inject-false-positive 0|1]");
    int device_count = 0;
    cuda_require(cudaGetDeviceCount(&device_count),
                 "persistent cudaGetDeviceCount");
    require(device_ordinal < static_cast<std::uint32_t>(device_count),
            "persistent device ordinal unavailable");
    cuda_require(cudaSetDevice(static_cast<int>(device_ordinal)),
                 "persistent cudaSetDevice");
    cudaDeviceProp properties{};
    cuda_require(cudaGetDeviceProperties(
                     &properties, static_cast<int>(device_ordinal)),
                 "persistent cudaGetDeviceProperties");
    require(properties.major == 8 && properties.minor == 6,
            "persistent C4 gate requires sm_86");
    cuda_require(cudaFree(nullptr), "persistent CUDA context warmup");

    const OpenCorpus corpus = load_open_c4(fixture_path, q48(22u));
    const std::vector<OpenGap> gold = build_open_gaps(corpus, corpus.truth);
    if (!hostile && replicas != 1u) {
      const PersistentComparison comparison =
          run_persistent_replicated(corpus, replicas);
      std::cout << std::fixed << std::setprecision(6)
                << "E03C3_OPEN_BOUNDARY_PERSISTENT status=EXACT_PASS_PRE_PRP"
                << " default_off=1 production_linked=0 miner_e2e_claim=0"
                << " device=\"" << properties.name << "\""
                << " device_uuid=" << device_uuid(properties.uuid)
                << " fixture_sha256=" << kC4FixtureSha256
                << " replicas=" << replicas
                << " rows=" << corpus.rows.size() * replicas
                << " wave_per_side=" << kPersistentWavePerSide
                << " off_completed_fermat_tests=" << comparison.off_completed
                << " on_completed_fermat_tests=" << comparison.on.completed
                << " physically_avoided_fermat_tests="
                << comparison.off_completed - comparison.on.completed
                << " on_base2_positives=" << comparison.on.positives
                << " covered_rows=" << comparison.on.covered_rows
                << " fallback_rows=" << comparison.on.fallback_rows
                << " certified_candidates=" << comparison.on.certified
                << " off_gpu_ms=" << comparison.off_gpu_ms
                << " on_gpu_ms=" << comparison.on.gpu_ms
                << " off_kernel_d2h_wall_ms="
                << comparison.off_kernel_d2h_wall_ms
                << " on_kernel_d2h_wall_ms="
                << comparison.on.kernel_d2h_wall_ms
                << " off_gmp_calls=" << comparison.off_gmp_calls
                << " on_gmp_calls=" << comparison.on.gmp_calls
                << " off_hot_verifier_wall_ms="
                << comparison.off_hot_verifier_wall_ms
                << " on_hot_verifier_wall_ms="
                << comparison.on.hot_verifier_wall_ms
                << " off_hot_path_wall_ms="
                << comparison.off_kernel_d2h_wall_ms +
                       comparison.off_hot_verifier_wall_ms
                << " on_hot_path_wall_ms="
                << comparison.on.kernel_d2h_wall_ms +
                       comparison.on.hot_verifier_wall_ms
                << " off_oracle_wall_ms="
                << comparison.off_oracle_wall_ms
                << " on_oracle_wall_ms="
                << comparison.on.oracle_wall_ms
                << " off_full_wall_ms=" << comparison.off_wall_ms
                << " on_full_wall_ms=" << comparison.on.wall_ms
                << " gpu_ratio_off_over_on="
                << comparison.off_gpu_ms / comparison.on.gpu_ms
                << " wall_ratio_off_over_on="
                << comparison.off_wall_ms / comparison.on.wall_ms
                << " hot_path_ratio_off_over_on="
                << (comparison.off_kernel_d2h_wall_ms +
                    comparison.off_hot_verifier_wall_ms) /
                       (comparison.on.kernel_d2h_wall_ms +
                        comparison.on.hot_verifier_wall_ms)
                << " gold_gap_hits=" << gold.size()
                << " gold_gap_fnv64=" << open_gap_digest(gold)
                << " whole_row_fallback=PASS partial_publish=0"
                << " exact_gap_digest=PASS conservation=PASS"
                << " flat_off_single_batch=1"
                << " single_persistent_kernel=1 single_output_d2h=1"
                << " timing_concurrent_golden=1"
                << " evidence_boundary=standalone_pre_prp_component\n";
      return 0;
    }
    OpenDevice replay_device(corpus);
    upload_open_device(replay_device, corpus);
    const std::vector<std::uint32_t> warm{0u};
    (void)run_physical_batch(corpus, replay_device, warm);
    std::vector<std::uint32_t> exhaustive(corpus.offsets.size());
    std::iota(exhaustive.begin(), exhaustive.end(), 0u);
    const PhysicalBatch off = run_physical_batch(
        corpus, replay_device, exhaustive, false);
    const PersistentRun on = run_persistent_unique(
        corpus, replay_device, hostile);
    const std::vector<OpenGap> off_gaps = build_open_gaps(corpus, off.exact);
    const std::vector<OpenGap> on_gaps = build_open_gaps(corpus, on.states);
    require(off_gaps == gold && on_gaps == gold,
            "persistent OFF/ON ledger differs from exhaustive GMP gold");
    if (!hostile) {
      require(on.completed == 590u && on.certified == 1570u &&
                  on.covered_rows == 7u && on.fallback_rows == 1u &&
                  on.hostile_rows == 0u,
              "persistent W16 sealed identity drifted");
    } else {
      require(on.hostile_rows == 1u &&
                  on.hostile_replay_tests != 0u,
              "persistent hostile anchor did not replay a whole row");
    }
    std::cout << std::fixed << std::setprecision(6)
              << "E03C3_OPEN_BOUNDARY_PERSISTENT status=EXACT_PASS_PRE_PRP"
              << " default_off=1 production_linked=0 miner_e2e_claim=0"
              << " device=\"" << properties.name << "\""
              << " device_uuid=" << device_uuid(properties.uuid)
              << " fixture_sha256=" << kC4FixtureSha256
              << " rows=" << corpus.rows.size()
              << " wave_per_side=" << kPersistentWavePerSide
              << " off_completed_fermat_tests=" << exhaustive.size()
              << " on_completed_fermat_tests=" << on.completed
              << " physically_avoided_fermat_tests="
              << exhaustive.size() - on.completed
              << " on_base2_positives=" << on.positives
              << " covered_rows=" << on.covered_rows
              << " fallback_rows=" << on.fallback_rows
              << " certified_candidates=" << on.certified
              << " hostile_fallback_rows=" << on.hostile_rows
              << " hostile_full_replay_tests=" << on.hostile_replay_tests
              << " off_gpu_ms=" << off.gpu_ms
              << " on_gpu_ms=" << on.gpu_ms
              << " off_full_wall_ms=" << off.wall_ms
              << " on_full_wall_ms=" << on.wall_ms
              << " gpu_ratio_off_over_on=" << off.gpu_ms / on.gpu_ms
              << " wall_ratio_off_over_on=" << off.wall_ms / on.wall_ms
              << " gold_gap_hits=" << gold.size()
              << " off_gap_fnv64=" << open_gap_digest(off_gaps)
              << " on_gap_fnv64=" << open_gap_digest(on_gaps)
              << " injected_false_positive=" << (hostile ? 1 : 0)
              << " whole_row_fallback=PASS"
              << " hostile_rollback=" << (hostile ? "PASS" : "NOT_RUN")
              << " partial_publish=0 exact_gap_digest=PASS conservation=PASS"
              << " single_persistent_kernel=1 single_output_d2h=1"
              << " timing_concurrent_golden=1"
              << " evidence_boundary=standalone_pre_prp_component\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "E03C3_OPEN_BOUNDARY_PERSISTENT status=FAIL reason="
              << error.what() << '\n';
    return 1;
  }
}

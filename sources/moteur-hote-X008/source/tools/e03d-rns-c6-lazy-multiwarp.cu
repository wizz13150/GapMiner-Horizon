// SPDX-License-Identifier: GPL-3.0-or-later
// Isolated C6 experiment.  Keep the corrected M-base state as
// (raw residues, one exact CRT correction bit) between exponentiation steps.
// The correction is consumed algebraically by the next square/multiply and is
// materialized only at the terminal boundary.  Four warps own the four output
// tiles, so basis-extension reconstruction is no longer serialized by one
// warp.  This file deliberately does not enter the production miner.

#define main e03d_c5_embedded_main
#include "e03d-rns-c5-recip-window16-stream.cu"
#undef main

#include <cstdlib>
#include <sstream>

namespace c6 {

constexpr unsigned kWarps = 4u;
constexpr unsigned kThreads = 32u * kWarps;
constexpr std::uint32_t kLeadingBits = 2u;

struct LazyHostValue {
  std::array<std::uint16_t, kPaddedWords> raw_m{};
  std::array<std::uint16_t, kPaddedWords> n{};
  std::uint16_t redundant = 0u;
  bool correction = false;
};

struct RawHostConversion {
  std::array<std::uint16_t, kPaddedWords> words{};
  std::uint16_t raw_redundant = 0u;
  bool correction = false;
};

RawHostConversion convert_streamed_raw(
    const HostCommon& common, std::size_t direction,
    const std::array<std::uint16_t, kPaddedWords>& input,
    std::uint16_t known_redundant, bool exact) {
  RawHostConversion result;
  const std::uint64_t quotient64 = quotient_u128(
      input.data(), common.weights.data() + direction * kPaddedWords);
  require(quotient64 <= std::numeric_limits<std::uint32_t>::max(),
          "C6 streamed quotient exceeds u32");
  const std::uint32_t quotient = static_cast<std::uint32_t>(quotient64);
  for (std::size_t output = 0u; output < kOutputs; ++output) {
    const std::uint32_t modulus =
        common.moduli[direction * kPaddedWords + output];
    const std::uint32_t reciprocal =
        common.reciprocals[direction * kPaddedWords + output];
    std::uint32_t dot_modulus = 0u;
    for (std::size_t plane = 0u; plane < kPlanes; ++plane) {
      const std::size_t input_byte = plane >> 1u;
      const std::size_t matrix_byte = plane & 1u;
      std::uint32_t plane_sum = 0u;
      for (std::size_t input_word = 0u; input_word < kBaseWords;
           ++input_word) {
        const std::uint32_t left =
            (input[input_word] >> (8u * input_byte)) & 0xffu;
        const std::uint32_t right =
            (common.matrix[direction][output][input_word] >>
             (8u * matrix_byte)) & 0xffu;
        plane_sum += left * right;
      }
      const std::uint32_t reduced =
          reduce_reciprocal(plane_sum, modulus, reciprocal);
      const std::uint32_t coefficient =
          plane == 0u ? 1u
                      : (plane == 3u ? 65536u - modulus : 256u);
      dot_modulus = add_mod(
          dot_modulus,
          multiply_reciprocal(reduced, coefficient, modulus, reciprocal),
          modulus);
    }
    const std::uint32_t q =
        reduce_reciprocal(quotient, modulus, reciprocal);
    const std::uint32_t remove = multiply_reciprocal(
        q, common.products[direction * kPaddedWords + output], modulus,
        reciprocal);
    const std::uint16_t raw = static_cast<std::uint16_t>(
        subtract_mod(dot_modulus, remove, modulus));
    if (output < kBaseWords)
      result.words[output] = raw;
    else
      result.raw_redundant = raw;
  }
  if (exact && result.raw_redundant != known_redundant) {
    const std::uint16_t logical = static_cast<std::uint16_t>(subtract_mod(
        result.raw_redundant,
        common.products[direction * kPaddedWords + kBaseWords],
        common.redundant_modulus));
    require(logical == known_redundant,
            "C6 raw correction invariant mismatch");
    result.correction = true;
  }
  return result;
}

std::uint16_t logical_m_host(const HostCommon& common,
                             const LazyHostValue& value,
                             std::size_t word) {
  if (!value.correction)
    return value.raw_m[word];
  return static_cast<std::uint16_t>(subtract_mod(
      value.raw_m[word], common.products[kPaddedWords + word],
      common.moduli[kPaddedWords + word]));
}

RnsValue materialize_host(const HostCommon& common,
                          const LazyHostValue& value) {
  RnsValue result;
  result.n = value.n;
  result.redundant = value.redundant;
  for (std::size_t word = 0u; word < kBaseWords; ++word)
    result.m[word] = logical_m_host(common, value, word);
  return result;
}

LazyHostValue make_lazy(const RnsValue& value) {
  LazyHostValue result;
  result.raw_m = value.m;
  result.n = value.n;
  result.redundant = value.redundant;
  return result;
}

LazyHostValue multiply_lazy_host(
    const HostCommon& common, const HostTarget& target,
    const LazyHostValue& left, const RnsValue* multiplier,
    std::uint64_t* corrections) {
  const bool square = multiplier == nullptr;
  std::array<std::uint16_t, kPaddedWords> q_m{};
  for (std::size_t word = 0u; word < kBaseWords; ++word) {
    const std::uint32_t modulus = common.moduli[kPaddedWords + word];
    const std::uint32_t reciprocal =
        common.reciprocals[kPaddedWords + word];
    const std::uint32_t logical_left = logical_m_host(common, left, word);
    const std::uint32_t right =
        square ? logical_left : multiplier->m[word];
    const std::uint32_t product = multiply_reciprocal(
        logical_left, right, modulus, reciprocal);
    q_m[word] = static_cast<std::uint16_t>(multiply_reciprocal(
        product, target.neg_inverse_m[word], modulus, reciprocal));
  }
  const RawHostConversion q =
      convert_streamed_raw(common, 0u, q_m, 0u, false);

  LazyHostValue result;
  for (std::size_t word = 0u; word < kBaseWords; ++word) {
    const std::uint32_t modulus = common.moduli[word];
    const std::uint32_t reciprocal = common.reciprocals[word];
    const std::uint32_t right = square ? left.n[word] : multiplier->n[word];
    const std::uint32_t ab = multiply_reciprocal(
        left.n[word], right, modulus, reciprocal);
    const std::uint32_t qp = multiply_reciprocal(
        q.words[word], target.modulus_n[word], modulus, reciprocal);
    result.n[word] = static_cast<std::uint16_t>(multiply_reciprocal(
        add_mod(ab, qp, modulus), common.inverse_m_n[word], modulus,
        reciprocal));
  }
  {
    const std::uint32_t modulus = common.redundant_modulus;
    const std::uint32_t reciprocal = reciprocal32(modulus);
    const std::uint32_t right =
        square ? left.redundant : multiplier->redundant;
    const std::uint32_t ab = multiply_reciprocal(
        left.redundant, right, modulus, reciprocal);
    const std::uint32_t qp = multiply_reciprocal(
        q.raw_redundant, target.modulus_redundant, modulus, reciprocal);
    result.redundant = static_cast<std::uint16_t>(multiply_reciprocal(
        add_mod(ab, qp, modulus), common.inverse_m_redundant, modulus,
        reciprocal));
  }
  const RawHostConversion final = convert_streamed_raw(
      common, 1u, result.n, result.redundant, true);
  result.raw_m = final.words;
  result.correction = final.correction;
  const std::uint16_t logical_redundant = final.correction
      ? static_cast<std::uint16_t>(subtract_mod(
            final.raw_redundant,
            common.products[kPaddedWords + kBaseWords],
            common.redundant_modulus))
      : final.raw_redundant;
  require(logical_redundant == result.redundant,
          "C6 redundant conservation mismatch");
  *corrections += final.correction ? 1u : 0u;
  return result;
}

struct HostGate {
  std::array<RnsValue, kTargets> final{};
  double canonical_seconds = 0.0;
  double lazy_seconds = 0.0;
  std::uint64_t differential_values = 0u;
  std::uint64_t corrections = 0u;
  std::uint64_t digest = UINT64_C(1469598103934665603);
  std::uint64_t passes = 0u;
};

HostGate run_host_gate(HostCommon* common) {
  build_windows(common);
  std::array<RnsValue, kTargets> canonical{};
  std::array<LazyHostValue, kTargets> lazy{};
  constexpr std::uint32_t leading_position = 765u;
  static_assert(leading_position + kLeadingBits == kExponentBits,
                "C6 leading-window geometry drift");
  for (std::size_t target = 0u; target < kTargets; ++target) {
    const std::uint32_t index = extract_bits_le(
        common->target[target].exponent.data(), leading_position,
        kLeadingBits);
    canonical[target] = common->target[target].window[index];
    lazy[target] = make_lazy(canonical[target]);
  }

  HostGate gate;
  std::uint32_t position = leading_position;
  auto execute = [&](bool square) {
    std::array<RnsValue, kTargets> canonical_next{};
    std::array<LazyHostValue, kTargets> lazy_next{};
    const auto canonical_begin = std::chrono::steady_clock::now();
    for (std::size_t target = 0u; target < kTargets; ++target) {
      const std::uint32_t index = square
          ? 0u
          : extract_bits_le(common->target[target].exponent.data(),
                            position, kWindowBits);
      const RnsValue& right =
          square ? canonical[target] : common->target[target].window[index];
      std::uint64_t corrections = 0u;
      canonical_next[target] = multiply_host(
          *common, common->target[target], canonical[target], right,
          Mapping::Streamed, &corrections);
    }
    gate.canonical_seconds += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - canonical_begin).count();

    const auto lazy_begin = std::chrono::steady_clock::now();
    for (std::size_t target = 0u; target < kTargets; ++target) {
      const std::uint32_t index = square
          ? 0u
          : extract_bits_le(common->target[target].exponent.data(),
                            position, kWindowBits);
      const RnsValue* multiplier = square
          ? nullptr
          : &common->target[target].window[index];
      std::uint64_t corrections = 0u;
      lazy_next[target] = multiply_lazy_host(
          *common, common->target[target], lazy[target], multiplier,
          &corrections);
      gate.corrections += corrections;
    }
    gate.lazy_seconds += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - lazy_begin).count();

    for (std::size_t target = 0u; target < kTargets; ++target) {
      const RnsValue logical = materialize_host(*common, lazy_next[target]);
      require(same_value(canonical_next[target], logical),
              "C6 lazy/canonical differential mismatch");
      for (std::size_t word = 0u; word < kBaseWords; ++word) {
        mix_digest(&gate.digest, logical.m[word]);
        mix_digest(&gate.digest, logical.n[word]);
      }
      mix_digest(&gate.digest, logical.redundant);
      gate.differential_values += 2u * kBaseWords + 1u;
    }
    canonical = canonical_next;
    lazy = lazy_next;
  };

  for (std::size_t round = 0u; round < kWindowRounds; ++round) {
    for (std::size_t square = 0u; square < kWindowBits; ++square)
      execute(true);
    position -= kWindowBits;
    execute(false);
  }
  require(position == 0u, "C6 terminal window position mismatch");
  for (std::size_t target = 0u; target < kTargets; ++target) {
    gate.final[target] = materialize_host(*common, lazy[target]);
    require(same_value(gate.final[target], canonical[target]),
            "C6 terminal lazy state mismatch");
    const bool pass = montgomery_decision(
        common->target[target], gate.final[target]);
    require(pass == common->target[target].expected_pass,
            "C6 GMP Euler decision mismatch");
    gate.passes += pass ? 1u : 0u;

    RnsValue raw_one;
    for (std::size_t word = 0u; word < kBaseWords; ++word) {
      raw_one.m[word] = 1u;
      raw_one.n[word] = 1u;
    }
    raw_one.redundant = 1u;
    std::uint64_t corrections = 0u;
    const RnsValue decoded = multiply_host(
        *common, common->target[target], gate.final[target], raw_one,
        Mapping::Streamed, &corrections);
    (void)terminal_representative(
        *common, common->target[target], decoded);
  }
  return gate;
}

struct __align__(32) SharedC6 {
  unsigned char a_tiles[kTiles * kTileElements];
  int sums[kTargets * kPaddedWords];
  std::uint16_t dot_modulus[kTargets][kPaddedWords];
  std::uint16_t state_m_raw[kTargets][kPaddedWords];
  std::uint16_t state_n[kTargets][kPaddedWords];
  std::uint16_t q_m[kTargets][kPaddedWords];
  std::uint16_t q_n[kTargets][kPaddedWords];
  std::uint16_t state_r[kTargets];
  std::uint16_t q_r[kTargets];
  std::uint16_t raw_r[kTargets];
  std::uint64_t quotients[kTargets];
  std::uint32_t state_correction[kTargets];
  std::uint32_t scratch_correction[kTargets];
  std::uint32_t window_index[kTargets];
};

static_assert(sizeof(SharedC6) == 15776u,
              "C6 shared-memory ABI drift");

__device__ __forceinline__ std::uint16_t logical_m_device(
    const SharedC6& shared, std::size_t target, std::size_t word,
    const std::uint16_t* output_moduli,
    const std::uint16_t* products) {
  const std::uint16_t raw = shared.state_m_raw[target][word];
  if (shared.state_correction[target] == 0u)
    return raw;
  return static_cast<std::uint16_t>(subtract_device(
      raw, products[kPaddedWords + word],
      output_moduli[kPaddedWords + word]));
}

__device__ void convert_multiwarp_raw(
    unsigned direction, const std::uint16_t* input,
    const std::uint16_t* known_redundant, bool exact,
    const unsigned char* b_tiles, const std::uint64_t* weights,
    const std::uint16_t* output_moduli,
    const std::uint16_t* products, const std::uint32_t* reciprocals,
    std::uint16_t redundant_modulus, SharedC6& shared,
    std::uint16_t* output_raw, std::uint16_t* output_raw_redundant,
    std::uint32_t* correction_out, DeviceOutput* output) {
  const unsigned thread = threadIdx.x;
  const unsigned warp = thread >> 5u;
  if (thread < kTargets) {
    shared.quotients[thread] = quotient_u128(
        input + thread * kPaddedWords,
        weights + direction * kPaddedWords);
    if (shared.quotients[thread] > UINT32_MAX)
      set_error(output, 1u);
    correction_out[thread] = 0u;
  }
  constexpr std::size_t active_cells = kTargets * kOutputs;
  for (std::size_t cell = thread; cell < active_cells;
       cell += kThreads)
    shared.dot_modulus[cell / kOutputs][cell % kOutputs] = 0u;
  __syncthreads();

  using namespace nvcuda;
  for (unsigned plane = 0u; plane < kPlanes; ++plane) {
    const unsigned input_byte = plane >> 1u;
    const unsigned matrix_byte = plane & 1u;
    if ((plane & 1u) == 0u) {
      for (std::size_t index = thread;
           index < kTiles * kTileElements; index += kThreads) {
        const std::size_t input_tile = index / kTileElements;
        const std::size_t local = index % kTileElements;
        const std::size_t row = local / kTile;
        const std::size_t inner = local % kTile;
        const std::size_t word = input_tile * kTile + inner;
        const std::uint16_t value = word < kBaseWords
            ? input[row * kPaddedWords + word]
            : 0u;
        shared.a_tiles[index] = static_cast<unsigned char>(
            (value >> (8u * input_byte)) & 0xffu);
      }
    }
    __syncthreads();
    if (warp < kTiles) {
      wmma::fragment<wmma::accumulator, 16, 16, 16, int> accumulator;
      wmma::fill_fragment(accumulator, 0);
      for (unsigned input_tile = 0u; input_tile < kTiles;
           ++input_tile) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16,
                       unsigned char, wmma::row_major> a;
        wmma::fragment<wmma::matrix_b, 16, 16, 16,
                       unsigned char, wmma::col_major> b;
        wmma::load_matrix_sync(
            a, shared.a_tiles + input_tile * kTileElements, 16);
        const std::size_t b_index =
            ((((direction * 2u + matrix_byte) * kTiles + warp) *
               kTiles + input_tile) * kTileElements);
        wmma::load_matrix_sync(b, b_tiles + b_index, 16);
        wmma::mma_sync(accumulator, a, b, accumulator);
      }
      wmma::store_matrix_sync(
          shared.sums + warp * kTile, accumulator, kPaddedWords,
          wmma::mem_row_major);
    }
    __syncthreads();
    for (std::size_t cell = thread; cell < active_cells;
         cell += kThreads) {
      const std::size_t row = cell / kOutputs;
      const std::size_t column = cell % kOutputs;
      const int sum = shared.sums[row * kPaddedWords + column];
      if (sum < 0 || sum > 4161600)
        set_error(output, 2u);
      const std::uint32_t modulus =
          output_moduli[direction * kPaddedWords + column];
      const std::uint32_t reciprocal =
          reciprocals[direction * kPaddedWords + column];
      const std::uint32_t reduced = reduce_device(
          static_cast<std::uint32_t>(sum), modulus, reciprocal);
      const std::uint32_t coefficient =
          plane == 0u ? 1u
                      : (plane == 3u ? 65536u - modulus : 256u);
      const std::uint32_t term = multiply_device(
          reduced, coefficient, modulus, reciprocal);
      shared.dot_modulus[row][column] = static_cast<std::uint16_t>(
          add_device(shared.dot_modulus[row][column], term, modulus));
    }
    __syncthreads();
  }

  for (std::size_t cell = thread; cell < active_cells;
       cell += kThreads) {
    const std::size_t row = cell / kOutputs;
    const std::size_t column = cell % kOutputs;
    const std::uint32_t modulus =
        output_moduli[direction * kPaddedWords + column];
    const std::uint32_t reciprocal =
        reciprocals[direction * kPaddedWords + column];
    const std::uint32_t q = reduce_device(
        static_cast<std::uint32_t>(shared.quotients[row]), modulus,
        reciprocal);
    const std::uint32_t remove = multiply_device(
        q, products[direction * kPaddedWords + column], modulus,
        reciprocal);
    const std::uint16_t value = static_cast<std::uint16_t>(
        subtract_device(shared.dot_modulus[row][column], remove, modulus));
    if (column < kBaseWords)
      output_raw[row * kPaddedWords + column] = value;
    else
      output_raw_redundant[row] = value;
  }
  __syncthreads();
  if (thread < kTargets && exact &&
      output_raw_redundant[thread] != known_redundant[thread]) {
    const std::uint16_t logical = static_cast<std::uint16_t>(
        subtract_device(
            output_raw_redundant[thread],
            products[direction * kPaddedWords + kBaseWords],
            redundant_modulus));
    if (logical != known_redundant[thread])
      set_error(output, 4u);
    else
      correction_out[thread] = 1u;
  }
  __syncthreads();
}

__device__ void montgomery_step_lazy(
    bool square, const unsigned char* b_tiles,
    const std::uint64_t* weights,
    const std::uint16_t* output_moduli,
    const std::uint16_t* products,
    const std::uint32_t* reciprocals,
    std::uint16_t redundant_modulus, const DeviceGroup& group,
    SharedC6& shared, DeviceOutput* output) {
  const unsigned thread = threadIdx.x;
  constexpr std::size_t main_cells = kTargets * kBaseWords;
  for (std::size_t cell = thread; cell < main_cells;
       cell += kThreads) {
    const std::size_t target = cell / kBaseWords;
    const std::size_t word = cell % kBaseWords;
    const std::uint32_t modulus = output_moduli[kPaddedWords + word];
    const std::uint32_t reciprocal = reciprocals[kPaddedWords + word];
    const std::uint32_t left = logical_m_device(
        shared, target, word, output_moduli, products);
    const std::uint32_t right = square
        ? left
        : group.target[target]
              .window_m[shared.window_index[target]][word];
    const std::uint32_t product = multiply_device(
        left, right, modulus, reciprocal);
    shared.q_m[target][word] = static_cast<std::uint16_t>(
        multiply_device(product,
                        group.target[target].neg_inverse_m[word],
                        modulus, reciprocal));
  }
  __syncthreads();
  convert_multiwarp_raw(
      0u, &shared.q_m[0][0], nullptr, false, b_tiles, weights,
      output_moduli, products, reciprocals, redundant_modulus, shared,
      &shared.q_n[0][0], shared.q_r, shared.scratch_correction, output);

  for (std::size_t cell = thread; cell < main_cells;
       cell += kThreads) {
    const std::size_t target = cell / kBaseWords;
    const std::size_t word = cell % kBaseWords;
    const std::uint32_t modulus = output_moduli[word];
    const std::uint32_t reciprocal = reciprocals[word];
    const std::uint32_t left = shared.state_n[target][word];
    const std::uint32_t right = square
        ? left
        : group.target[target]
              .window_n[shared.window_index[target]][word];
    const std::uint32_t ab = multiply_device(
        left, right, modulus, reciprocal);
    const std::uint32_t qp = multiply_device(
        shared.q_n[target][word],
        group.target[target].modulus_n[word], modulus, reciprocal);
    shared.state_n[target][word] = static_cast<std::uint16_t>(
        multiply_device(add_device(ab, qp, modulus),
                        group.inverse_m_n[word], modulus, reciprocal));
  }
  if (thread < kTargets) {
    const std::uint32_t modulus = redundant_modulus;
    const std::uint32_t reciprocal = reciprocals[kBaseWords];
    const std::uint32_t left = shared.state_r[thread];
    const std::uint32_t right = square
        ? left
        : group.target[thread]
              .window_redundant[shared.window_index[thread]];
    const std::uint32_t ab = multiply_device(
        left, right, modulus, reciprocal);
    const std::uint32_t qp = multiply_device(
        shared.q_r[thread], group.target[thread].modulus_redundant,
        modulus, reciprocal);
    shared.state_r[thread] = static_cast<std::uint16_t>(
        multiply_device(add_device(ab, qp, modulus),
                        group.inverse_m_redundant, modulus, reciprocal));
  }
  __syncthreads();
  convert_multiwarp_raw(
      1u, &shared.state_n[0][0], shared.state_r, true, b_tiles, weights,
      output_moduli, products, reciprocals, redundant_modulus, shared,
      &shared.state_m_raw[0][0], shared.raw_r,
      shared.state_correction, output);
  if (thread == 0u) {
    for (std::size_t target = 0u; target < kTargets; ++target)
      output->corrections += shared.state_correction[target];
    output->operations += kTargets;
  }
  __syncthreads();
}

__global__ void rns_c6_lazy_multiwarp_kernel(
    const unsigned char* b_tiles, const std::uint64_t* weights,
    const std::uint16_t* output_moduli,
    const std::uint16_t* products,
    const std::uint32_t* reciprocals,
    std::uint16_t redundant_modulus,
    const DeviceGroup* group, std::size_t work_groups,
    DeviceOutput* outputs) {
  if (threadIdx.x >= kThreads || blockIdx.x >= work_groups)
    return;
  const unsigned thread = threadIdx.x;
  DeviceOutput* output = outputs + blockIdx.x;
  __shared__ SharedC6 shared;
  if (thread == 0u) {
    output->error_mask = 0u;
    output->corrections = 0u;
    output->operations = 0u;
  }
  if (thread < kTargets) {
    shared.state_correction[thread] = 0u;
    shared.window_index[thread] = extract_bits_le(
        group->target[thread].exponent, 765u, kLeadingBits);
    shared.state_r[thread] = group->target[thread]
        .window_redundant[shared.window_index[thread]];
  }
  __syncthreads();
  constexpr std::size_t main_cells = kTargets * kBaseWords;
  for (std::size_t cell = thread; cell < main_cells;
       cell += kThreads) {
    const std::size_t target = cell / kBaseWords;
    const std::size_t word = cell % kBaseWords;
    const std::uint32_t index = shared.window_index[target];
    shared.state_m_raw[target][word] =
        group->target[target].window_m[index][word];
    shared.state_n[target][word] =
        group->target[target].window_n[index][word];
  }
  __syncthreads();

  std::uint32_t position = 765u;
  for (std::size_t round = 0u; round < kWindowRounds; ++round) {
    for (std::size_t square = 0u; square < kWindowBits; ++square)
      montgomery_step_lazy(
          true, b_tiles, weights, output_moduli, products,
          reciprocals, redundant_modulus, *group, shared, output);
    position -= kWindowBits;
    if (thread < kTargets)
      shared.window_index[thread] = extract_bits_le(
          group->target[thread].exponent, position, kWindowBits);
    __syncthreads();
    montgomery_step_lazy(
        false, b_tiles, weights, output_moduli, products, reciprocals,
        redundant_modulus, *group, shared, output);
  }

  for (std::size_t cell = thread; cell < main_cells;
       cell += kThreads) {
    const std::size_t target = cell / kBaseWords;
    const std::size_t word = cell % kBaseWords;
    const std::uint16_t logical = logical_m_device(
        shared, target, word, output_moduli, products);
    output->final_m[target][word] = logical;
    output->final_n[target][word] = shared.state_n[target][word];
  }
  __syncthreads();
  if (thread < kTargets) {
    output->final_redundant[thread] = shared.state_r[thread];
    bool match = true;
    for (std::size_t word = 0u; word < kBaseWords; ++word) {
      const std::uint16_t logical = logical_m_device(
          shared, thread, word, output_moduli, products);
      match = match && logical ==
          group->target[thread].expected_montgomery_m[word];
    }
    output->decisions[thread] = match ? 1u : 0u;
    if (output->decisions[thread] !=
        group->target[thread].expected_pass)
      set_error(output, 8u);
  }
}

DeviceGroup pack_group(const HostCommon& common) {
  DeviceGroup result{};
  std::copy(common.inverse_m_n.begin(), common.inverse_m_n.end(),
            result.inverse_m_n);
  result.inverse_m_redundant = common.inverse_m_redundant;
  for (std::size_t target = 0u; target < kTargets; ++target) {
    const HostTarget& source = common.target[target];
    DeviceTarget& destination = result.target[target];
    std::copy(source.neg_inverse_m.begin(), source.neg_inverse_m.end(),
              destination.neg_inverse_m);
    std::copy(source.modulus_n.begin(), source.modulus_n.end(),
              destination.modulus_n);
    destination.modulus_redundant = source.modulus_redundant;
    std::copy(source.exponent.begin(), source.exponent.end(),
              destination.exponent);
    for (std::size_t entry = 0u; entry < kWindowEntries; ++entry) {
      std::copy(source.window[entry].m.begin(),
                source.window[entry].m.end(),
                destination.window_m[entry]);
      std::copy(source.window[entry].n.begin(),
                source.window[entry].n.end(),
                destination.window_n[entry]);
      destination.window_redundant[entry] =
          source.window[entry].redundant;
    }
    std::copy(source.expected_montgomery_m.begin(),
              source.expected_montgomery_m.end(),
              destination.expected_montgomery_m);
    destination.expected_pass = source.expected_pass ? 1u : 0u;
  }
  return result;
}

void require_cuda(cudaError_t status, const char* operation) {
  if (status == cudaSuccess)
    return;
  std::ostringstream stream;
  stream << operation << ": " << cudaGetErrorString(status);
  throw std::runtime_error(stream.str());
}

void verify_device_output(const HostCommon& common,
                          const HostGate& host,
                          const DeviceOutput& output) {
  require(output.error_mask == 0u, "C6 CUDA error mask nonzero");
  require(output.operations == kTargets * kWindowOperations,
          "C6 CUDA operation conservation mismatch");
  for (std::size_t target = 0u; target < kTargets; ++target) {
    for (std::size_t word = 0u; word < kBaseWords; ++word) {
      require(output.final_m[target][word] == host.final[target].m[word],
              "C6 CUDA M-base differential mismatch");
      require(output.final_n[target][word] == host.final[target].n[word],
              "C6 CUDA N-base differential mismatch");
    }
    require(output.final_redundant[target] ==
                host.final[target].redundant,
            "C6 CUDA redundant differential mismatch");
    require(output.decisions[target] ==
                (common.target[target].expected_pass ? 1u : 0u),
            "C6 CUDA decision mismatch");
  }
}

}  // namespace c6

int main(int argc, char** argv) {
  if (argc < 3 || std::string(argv[1]) != "--fixture") {
    std::cerr << "usage: e03d-rns-c6-lazy-multiwarp --fixture FILE "
                 "[--blocks N] [--repeats N] [--cgbn-reference RATE]\n";
    return 2;
  }
  std::size_t blocks = 270u;
  std::size_t repeats = 3u;
  double cgbn_reference = 663500.0;
  for (int index = 3; index + 1 < argc; index += 2) {
    const std::string option = argv[index];
    if (option == "--blocks")
      blocks = static_cast<std::size_t>(std::stoull(argv[index + 1]));
    else if (option == "--repeats")
      repeats = static_cast<std::size_t>(std::stoull(argv[index + 1]));
    else if (option == "--cgbn-reference")
      cgbn_reference = std::stod(argv[index + 1]);
    else {
      std::cerr << "unknown option " << option << '\n';
      return 2;
    }
  }
  if (blocks == 0u || repeats == 0u || cgbn_reference <= 0.0) {
    std::cerr << "invalid benchmark geometry\n";
    return 2;
  }

  try {
    const std::vector<unsigned char> bytes = read_file(argv[2]);
    HostCommon common = parse_fixture(bytes);
    const c6::HostGate host = c6::run_host_gate(&common);
    std::cout << std::fixed << std::setprecision(9)
              << "E03D_RNS_C6_HOST status=EXACT_PASS"
              << " targets=" << kTargets
              << " operations_per_target=" << kWindowOperations
              << " differential_values=" << host.differential_values
              << " corrections=" << host.corrections
              << " passes=" << host.passes
              << " digest_fnv64=" << host.digest
              << " canonical_seconds=" << host.canonical_seconds
              << " lazy_seconds=" << host.lazy_seconds
              << " lazy_host_ratio="
              << host.canonical_seconds / host.lazy_seconds
              << " shared_bytes=" << sizeof(c6::SharedC6)
              << " exact_claim=1 cuda_claim=0 e2e_claim=0\n";
    std::cout.flush();

    int device_count = 0;
    const cudaError_t count_status = cudaGetDeviceCount(&device_count);
    if (count_status != cudaSuccess || device_count == 0) {
      std::cout << "E03D_RNS_C6_CUDA status=UNAVAILABLE"
                << " cuda_error=" << static_cast<int>(count_status)
                << " device_count=" << device_count
                << " exact_claim=0 cuda_claim=0 e2e_claim=0\n";
      return 77;
    }
    cudaDeviceProp property{};
    c6::require_cuda(cudaGetDeviceProperties(&property, 0),
                     "cudaGetDeviceProperties");
    require(property.major == 8 && property.minor == 6,
            "C6 benchmark requires an sm_86 device");
    c6::require_cuda(cudaSetDevice(0), "cudaSetDevice");

    const DeviceGroup group = c6::pack_group(common);
    unsigned char* d_b_tiles = nullptr;
    std::uint64_t* d_weights = nullptr;
    std::uint16_t* d_moduli = nullptr;
    std::uint16_t* d_products = nullptr;
    std::uint32_t* d_reciprocals = nullptr;
    DeviceGroup* d_group = nullptr;
    DeviceOutput* d_outputs = nullptr;
    c6::require_cuda(cudaMalloc(&d_b_tiles, sizeof(common.b_tiles)),
                     "cudaMalloc b_tiles");
    c6::require_cuda(cudaMalloc(&d_weights, sizeof(common.weights)),
                     "cudaMalloc weights");
    c6::require_cuda(cudaMalloc(&d_moduli, sizeof(common.moduli)),
                     "cudaMalloc moduli");
    c6::require_cuda(cudaMalloc(&d_products, sizeof(common.products)),
                     "cudaMalloc products");
    c6::require_cuda(cudaMalloc(&d_reciprocals,
                                sizeof(common.reciprocals)),
                     "cudaMalloc reciprocals");
    c6::require_cuda(cudaMalloc(&d_group, sizeof(group)),
                     "cudaMalloc group");
    c6::require_cuda(cudaMalloc(&d_outputs,
                                blocks * sizeof(DeviceOutput)),
                     "cudaMalloc outputs");
    c6::require_cuda(cudaMemcpy(d_b_tiles, common.b_tiles.data(),
                                sizeof(common.b_tiles),
                                cudaMemcpyHostToDevice),
                     "cudaMemcpy b_tiles");
    c6::require_cuda(cudaMemcpy(d_weights, common.weights.data(),
                                sizeof(common.weights),
                                cudaMemcpyHostToDevice),
                     "cudaMemcpy weights");
    c6::require_cuda(cudaMemcpy(d_moduli, common.moduli.data(),
                                sizeof(common.moduli),
                                cudaMemcpyHostToDevice),
                     "cudaMemcpy moduli");
    c6::require_cuda(cudaMemcpy(d_products, common.products.data(),
                                sizeof(common.products),
                                cudaMemcpyHostToDevice),
                     "cudaMemcpy products");
    c6::require_cuda(cudaMemcpy(d_reciprocals,
                                common.reciprocals.data(),
                                sizeof(common.reciprocals),
                                cudaMemcpyHostToDevice),
                     "cudaMemcpy reciprocals");
    c6::require_cuda(cudaMemcpy(d_group, &group, sizeof(group),
                                cudaMemcpyHostToDevice),
                     "cudaMemcpy group");

    int active_blocks = 0;
    c6::require_cuda(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                         &active_blocks,
                         c6::rns_c6_lazy_multiwarp_kernel,
                         c6::kThreads, 0u),
                     "cudaOccupancyMaxActiveBlocksPerMultiprocessor");
    c6::rns_c6_lazy_multiwarp_kernel<<<
        static_cast<unsigned>(blocks), c6::kThreads>>>(
        d_b_tiles, d_weights, d_moduli, d_products, d_reciprocals,
        common.redundant_modulus, d_group, blocks, d_outputs);
    c6::require_cuda(cudaGetLastError(), "C6 warmup launch");
    c6::require_cuda(cudaDeviceSynchronize(), "C6 warmup sync");
    DeviceOutput observed{};
    c6::require_cuda(cudaMemcpy(&observed, d_outputs, sizeof(observed),
                                cudaMemcpyDeviceToHost),
                     "cudaMemcpy observed");
    c6::verify_device_output(common, host, observed);

    cudaEvent_t begin = nullptr;
    cudaEvent_t end = nullptr;
    c6::require_cuda(cudaEventCreate(&begin), "cudaEventCreate begin");
    c6::require_cuda(cudaEventCreate(&end), "cudaEventCreate end");
    c6::require_cuda(cudaEventRecord(begin), "cudaEventRecord begin");
    for (std::size_t iteration = 0u; iteration < repeats; ++iteration) {
      c6::rns_c6_lazy_multiwarp_kernel<<<
          static_cast<unsigned>(blocks), c6::kThreads>>>(
          d_b_tiles, d_weights, d_moduli, d_products, d_reciprocals,
          common.redundant_modulus, d_group, blocks, d_outputs);
    }
    c6::require_cuda(cudaGetLastError(), "C6 timed launch");
    c6::require_cuda(cudaEventRecord(end), "cudaEventRecord end");
    c6::require_cuda(cudaEventSynchronize(end), "cudaEventSynchronize");
    float elapsed_ms = 0.0f;
    c6::require_cuda(cudaEventElapsedTime(&elapsed_ms, begin, end),
                     "cudaEventElapsedTime");
    const double full_tests = static_cast<double>(blocks) *
                              static_cast<double>(kTargets) *
                              static_cast<double>(repeats);
    const double tests_per_second = full_tests * 1000.0 / elapsed_ms;
    const double ratio = tests_per_second / cgbn_reference;
    std::cout << std::fixed << std::setprecision(9)
              << "E03D_RNS_C6_CUDA status=EXACT_PASS"
              << " device=\"" << property.name << "\""
              << " sm=" << property.major << property.minor
              << " blocks=" << blocks
              << " repeats=" << repeats
              << " elapsed_ms=" << elapsed_ms
              << " full_euler_per_second=" << tests_per_second
              << " cgbn_reference=" << cgbn_reference
              << " cgbn_ratio=" << ratio
              << " active_blocks_per_sm=" << active_blocks
              << " active_warps_per_sm=" << active_blocks * c6::kWarps
              << " corrections_per_group=" << observed.corrections
              << " exact_claim=1 cuda_claim=1 e2e_claim=0"
              << " crossover=" << (ratio > 1.0 ? 1 : 0) << '\n';

    cudaEventDestroy(begin);
    cudaEventDestroy(end);
    cudaFree(d_outputs);
    cudaFree(d_group);
    cudaFree(d_reciprocals);
    cudaFree(d_products);
    cudaFree(d_moduli);
    cudaFree(d_weights);
    cudaFree(d_b_tiles);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "E03D_RNS_C6 FAIL " << error.what() << '\n';
    return 1;
  }
}

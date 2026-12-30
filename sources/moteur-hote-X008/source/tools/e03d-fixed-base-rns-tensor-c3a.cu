// SPDX-License-Identifier: GPL-3.0-or-later
// Exact sm_86 CUDA C3a falsifier: trace-free, warp-parallel C2 arithmetic.
#include <cuda_runtime.h>
#include <mma.h>

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <bcrypt.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// C2 remains the immutable off-timing oracle and owns all parser, fixture and
// base-extension definitions.  It stays namespaced so its entry point and
// kernels cannot collide with C3a.
namespace c3_c2_support {
#include "e03d-fixed-base-rns-tensor-c2.cu"
}

namespace {

namespace c2s = ::c3_c2_support;
namespace c1s = ::c3_c2_support::c2_c1_cuda_support;

constexpr std::size_t kTargets = c2s::kC2Targets;
constexpr std::size_t kPreludeOperations = c2s::kC2PreludeOperations;
constexpr std::size_t kFullOperations = c2s::kC2FullOperations;
constexpr std::size_t kBaseWords = c2s::kBaseWords;
constexpr std::size_t kOutputs = c1s::kOutputs;
constexpr std::size_t kPaddedWords = c2s::kPaddedWords;
constexpr std::size_t kDirections = c2s::kDirections;
constexpr std::size_t kPlanes = c2s::kPlanes;
constexpr std::size_t kTile = c2s::kTile;
constexpr std::size_t kTiles = c2s::kTiles;
constexpr std::size_t kTileElements = c2s::kTileElements;
constexpr std::uint64_t kOperations = c2s::kC2MontgomeryOperations;

struct C3aOutput {
  std::uint16_t final_m[kTargets][kBaseWords];
  std::uint16_t final_n[kTargets][kBaseWords];
  std::uint16_t final_redundant[kTargets];
  std::uint64_t generated_operations;
  std::uint64_t terminal_operations;
  std::uint64_t prelude_corrections;
  std::uint64_t full_corrections;
  std::uint32_t error_mask;
  std::uint32_t first_error_claimed;
  std::uint32_t first_error_bit;
  std::uint32_t first_error_operation;
  std::uint32_t first_error_direction;
  std::uint32_t first_error_index;
  std::uint32_t first_error_observed;
  std::uint32_t first_error_expected;
  std::uint32_t first_error_aux0;
  std::uint32_t first_error_aux1;
  std::uint64_t first_error_aux64;
};

__device__ __forceinline__ bool c3a_error(C3aOutput* output,
                                          std::uint32_t bit,
                                          std::uint32_t operation,
                                          std::uint32_t direction,
                                          std::uint32_t index,
                                          std::uint32_t observed,
                                          std::uint32_t expected) {
  atomicOr(&output->error_mask, bit);
  if (atomicCAS(&output->first_error_claimed, 0u, 1u) == 0u) {
    output->first_error_bit = bit;
    output->first_error_operation = operation;
    output->first_error_direction = direction;
    output->first_error_index = index;
    output->first_error_observed = observed;
    output->first_error_expected = expected;
    return true;
  }
  return false;
}

__device__ void c3a_tensor_convert(
    unsigned direction, const std::uint16_t* input,
    const std::uint16_t* known_redundant, bool exactify,
    const unsigned char* b_tiles, const std::uint64_t* weights,
    const std::uint16_t* output_moduli, const std::uint16_t* product_out,
    std::uint16_t redundant_modulus, unsigned char* a_tiles, int* sums,
    std::uint16_t* raw, std::uint16_t* raw_redundant,
    std::uint16_t* final, std::uint16_t* final_redundant,
    std::uint64_t* quotients, std::uint32_t* corrected,
    C3aOutput* output, std::uint32_t operation_tag) {
  const unsigned lane = threadIdx.x & 31u;
  constexpr std::size_t a_tile_bytes = 2u * kTiles * kTileElements;
  for (std::size_t index = lane; index < a_tile_bytes; index += 32u) {
    const std::size_t half = index / (kTiles * kTileElements);
    const std::size_t remainder = index % (kTiles * kTileElements);
    const std::size_t k_tile = remainder / kTileElements;
    const std::size_t cell = remainder % kTileElements;
    const std::size_t row = cell / kTile;
    const std::size_t inner = cell % kTile;
    const std::size_t word = k_tile * kTile + inner;
    const std::uint16_t value = row < kTargets && word < kBaseWords
        ? input[row * kPaddedWords + word]
        : 0u;
    a_tiles[index] = static_cast<unsigned char>(
        (value >> (half * 8u)) & 0xffu);
  }
  __syncwarp();

  using namespace nvcuda;
  for (unsigned plane = 0; plane < kPlanes; ++plane) {
    const unsigned a_plane = plane >> 1u;
    const unsigned b_plane = plane & 1u;
    for (unsigned out_tile = 0; out_tile < kTiles; ++out_tile) {
      wmma::fragment<wmma::accumulator, 16, 16, 16, int> accumulator;
      wmma::fill_fragment(accumulator, 0);
      for (unsigned k_tile = 0; k_tile < kTiles; ++k_tile) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16,
                       unsigned char, wmma::row_major> a;
        wmma::fragment<wmma::matrix_b, 16, 16, 16,
                       unsigned char, wmma::col_major> b;
        const std::size_t a_index =
            (a_plane * kTiles + k_tile) * kTileElements;
        const std::size_t b_index =
            ((((direction * 2u + b_plane) * kTiles + out_tile) *
               kTiles + k_tile) * kTileElements);
        wmma::load_matrix_sync(a, a_tiles + a_index, 16);
        wmma::load_matrix_sync(b, b_tiles + b_index, 16);
        wmma::mma_sync(accumulator, a, b, accumulator);
      }
      wmma::store_matrix_sync(
          sums + (plane * kTile * kPaddedWords) + out_tile * kTile,
          accumulator, kPaddedWords, wmma::mem_row_major);
    }
  }
  __syncwarp();

  // Eight independent exact 128-bit quotient accumulations run in parallel.
  if (lane < kTargets) {
    quotients[lane] = c1s::quotient_u128(
        input + lane * kPaddedWords,
        weights + direction * kPaddedWords);
  }
  __syncwarp();

  // Recombine the 8x51 active cells across the full warp.  Padding was
  // explicitly zeroed by the packer and is audited by the C2 oracle outside
  // this hot path rather than rescanned after every conversion.
  constexpr std::size_t active_cells = kTargets * kOutputs;
  for (std::size_t index = lane; index < active_cells; index += 32u) {
    const std::size_t row = index / kOutputs;
    const std::size_t column = index % kOutputs;
    std::uint64_t plane_value[kPlanes]{};
    for (std::size_t plane = 0; plane < kPlanes; ++plane) {
      const int value =
          sums[(plane * kTile + row) * kPaddedWords + column];
      if (value < 0 || value > 4161600)
        c3a_error(output, 1u, operation_tag, direction,
                   static_cast<std::uint32_t>(index),
                   static_cast<std::uint32_t>(value), 4161600u);
      plane_value[plane] = static_cast<std::uint32_t>(value);
    }
    const std::uint64_t dot = plane_value[0] +
        ((plane_value[1] + plane_value[2]) << 8u) +
        (plane_value[3] << 16u);
    const std::uint32_t modulus =
        output_moduli[direction * kPaddedWords + column];
    const std::uint32_t product =
        product_out[direction * kPaddedWords + column];
    if (modulus == 0u) {
      c3a_error(output, 2u, operation_tag, direction,
                 static_cast<std::uint32_t>(index), modulus, 1u);
      continue;
    }
    const std::uint32_t remove = static_cast<std::uint32_t>(
        (quotients[row] % modulus) * product % modulus);
    const std::uint16_t value = static_cast<std::uint16_t>(
        (dot % modulus + modulus - remove) % modulus);
    if (column < kBaseWords)
      raw[row * kPaddedWords + column] = value;
    else
      raw_redundant[row] = value;
  }
  __syncwarp();

  if (lane < kTargets) {
    corrected[lane] = 0u;
    std::uint16_t stripped = raw_redundant[lane];
    if (exactify && raw_redundant[lane] != known_redundant[lane]) {
      stripped = static_cast<std::uint16_t>(
          (static_cast<std::uint32_t>(raw_redundant[lane]) +
           redundant_modulus -
           product_out[direction * kPaddedWords + kBaseWords]) %
          redundant_modulus);
      if (stripped != known_redundant[lane]) {
        if (c3a_error(output, 4u, operation_tag, direction, lane,
                       stripped, known_redundant[lane])) {
          output->first_error_aux0 = raw_redundant[lane];
          output->first_error_aux1 =
              product_out[direction * kPaddedWords + kBaseWords];
          output->first_error_aux64 = quotients[lane];
        }
        corrected[lane] = 2u;
      } else {
        corrected[lane] = 1u;
      }
    }
    if (!exactify && corrected[lane] != 0u)
      c3a_error(output, 8u, operation_tag, direction, lane,
                 corrected[lane], 0u);
    final_redundant[lane] = corrected[lane] == 1u
        ? stripped : raw_redundant[lane];
  }
  __syncwarp();

  constexpr std::size_t main_cells = kTargets * kBaseWords;
  for (std::size_t index = lane; index < main_cells; index += 32u) {
    const std::size_t row = index / kBaseWords;
    const std::size_t column = index % kBaseWords;
    std::uint16_t value = raw[row * kPaddedWords + column];
    if (corrected[row] == 1u) {
      const std::uint32_t modulus =
          output_moduli[direction * kPaddedWords + column];
      const std::uint32_t product =
          product_out[direction * kPaddedWords + column];
      value = static_cast<std::uint16_t>(
          (static_cast<std::uint32_t>(value) + modulus - product) %
          modulus);
    }
    final[row * kPaddedWords + column] = value;
  }
  __syncwarp();
}

__device__ void c3a_montgomery_step(
    bool full, std::size_t operation, const unsigned char* b_tiles,
    const std::uint64_t* weights, const std::uint16_t* output_moduli,
    const std::uint16_t* product_out, std::uint16_t redundant_modulus,
    const c2s::C2DeviceInput* input, c2s::C2Shared& shared,
    C3aOutput* output) {
  const unsigned lane = threadIdx.x & 31u;
  const std::uint32_t operation_tag = static_cast<std::uint32_t>(operation) |
      (full ? UINT32_C(0x80000000) : 0u);
  if (lane == 0u)
    output->generated_operations += kTargets;

  constexpr std::size_t main_cells = kTargets * kBaseWords;
  for (std::size_t index = lane; index < main_cells; index += 32u) {
    const std::size_t target = index / kBaseWords;
    const std::size_t word = index % kBaseWords;
    const unsigned kind = c2s::c2_operation_kind_device(
        full, operation, target, input);
    const c2s::C2DeviceTarget& parameters = input->target[target];
    const std::uint32_t m = output_moduli[kPaddedWords + word];
    const std::uint32_t n = output_moduli[word];
    const std::uint16_t right_m = kind == 0u ?
        shared.state_m[target][word] :
        (kind == 1u ? parameters.mont_two_m[word] :
         (kind == 2u ? 1u : shared.base_m[target][word]));
    const std::uint16_t right_n = kind == 0u ?
        shared.state_n[target][word] :
        (kind == 1u ? parameters.mont_two_n[word] :
         (kind == 2u ? 1u : shared.base_n[target][word]));
    const std::uint32_t cell = static_cast<std::uint32_t>(index);
    if (shared.state_m[target][word] >= m)
      c3a_error(output, 16u, operation_tag, 2u, cell,
                 shared.state_m[target][word], m);
    if (right_m >= m)
      c3a_error(output, 32u, operation_tag, 2u, cell, right_m, m);
    if (shared.state_n[target][word] >= n)
      c3a_error(output, 64u, operation_tag, 2u, cell,
                 shared.state_n[target][word], n);
    if (right_n >= n)
      c3a_error(output, 128u, operation_tag, 2u, cell, right_n, n);
    if (parameters.neg_p_inverse_m[word] >= m)
      c3a_error(output, 256u, operation_tag, 2u, cell,
                 parameters.neg_p_inverse_m[word], m);
    if (parameters.modulus_n[word] >= n)
      c3a_error(output, 512u, operation_tag, 2u, cell,
                 parameters.modulus_n[word], n);
    shared.q_m[target][word] = static_cast<std::uint16_t>(
        (static_cast<std::uint64_t>(shared.state_m[target][word]) *
             right_m % m) *
        parameters.neg_p_inverse_m[word] % m);
  }
  __syncwarp();
  c3a_tensor_convert(
      0u, &shared.q_m[0][0], nullptr, false, b_tiles, weights,
      output_moduli, product_out, redundant_modulus, shared.a_tiles,
      shared.sums, &shared.q_n[0][0], shared.q_r, &shared.q_n[0][0],
      shared.q_r, shared.quotients, shared.corrected, output, operation_tag);

  for (std::size_t index = lane; index < main_cells; index += 32u) {
    const std::size_t target = index / kBaseWords;
    const std::size_t word = index % kBaseWords;
    const unsigned kind = c2s::c2_operation_kind_device(
        full, operation, target, input);
    const c2s::C2DeviceTarget& parameters = input->target[target];
    const std::uint32_t n = output_moduli[word];
    const std::uint16_t right_n = kind == 0u ?
        shared.state_n[target][word] :
        (kind == 1u ? parameters.mont_two_n[word] :
         (kind == 2u ? 1u : shared.base_n[target][word]));
    const std::uint64_t ab =
        static_cast<std::uint64_t>(shared.state_n[target][word]) *
        right_n % n;
    const std::uint64_t qp =
        static_cast<std::uint64_t>(shared.q_n[target][word]) *
        parameters.modulus_n[word] % n;
    shared.c_n[target][word] = static_cast<std::uint16_t>(
        ((ab + qp) % n) * input->inverse_m_n[word] % n);
  }
  if (lane < kTargets) {
    const unsigned kind = c2s::c2_operation_kind_device(
        full, operation, lane, input);
    const c2s::C2DeviceTarget& parameters = input->target[lane];
    const std::uint16_t right_r = kind == 0u ? shared.state_r[lane] :
        (kind == 1u ? parameters.mont_two_redundant :
         (kind == 2u ? 1u : shared.base_r[lane]));
    const std::uint64_t ab_r =
        static_cast<std::uint64_t>(shared.state_r[lane]) * right_r %
        redundant_modulus;
    const std::uint64_t qp_r =
        static_cast<std::uint64_t>(shared.q_r[lane]) *
        parameters.modulus_redundant % redundant_modulus;
    shared.c_r[lane] = static_cast<std::uint16_t>(
        ((ab_r + qp_r) % redundant_modulus) *
        input->inverse_m_redundant % redundant_modulus);
  }
  __syncwarp();
  c3a_tensor_convert(
      1u, &shared.c_n[0][0], shared.c_r, true, b_tiles, weights,
      output_moduli, product_out, redundant_modulus, shared.a_tiles,
      shared.sums, &shared.c_m_raw[0][0], shared.c_m_raw_r,
      &shared.c_m_final[0][0], shared.c_m_final_r, shared.quotients,
      shared.corrected, output, operation_tag);

  if (lane == 0u) {
    std::uint64_t corrections = 0u;
    for (std::size_t target = 0; target < kTargets; ++target)
      corrections += shared.corrected[target];
    if (full)
      output->full_corrections += corrections;
    else
      output->prelude_corrections += corrections;
    output->terminal_operations += kTargets;
  }
  for (std::size_t index = lane; index < main_cells; index += 32u) {
    const std::size_t target = index / kBaseWords;
    const std::size_t word = index % kBaseWords;
    shared.state_m[target][word] = shared.c_m_final[target][word];
    shared.state_n[target][word] = shared.c_n[target][word];
  }
  if (lane < kTargets)
    shared.state_r[lane] = shared.c_r[lane];
  __syncwarp();
}

__global__ void rns_tensor_c3a_kernel(
    const unsigned char* b_tiles, const std::uint64_t* weights,
    const std::uint16_t* output_moduli, const std::uint16_t* product_out,
    std::uint16_t redundant_modulus, const c2s::C2DeviceInput* input,
    C3aOutput* output) {
  if (blockIdx.x != 0u || threadIdx.x >= 32u)
    return;
  const unsigned lane = threadIdx.x & 31u;
  __shared__ c2s::C2Shared shared;

  constexpr std::size_t main_cells = kTargets * kBaseWords;
  for (std::size_t index = lane; index < main_cells; index += 32u) {
    const std::size_t target = index / kBaseWords;
    const std::size_t word = index % kBaseWords;
    shared.state_m[target][word] = input->target[target].mont_two_m[word];
    shared.state_n[target][word] = input->target[target].mont_two_n[word];
  }
  if (lane < kTargets)
    shared.state_r[lane] = input->target[lane].mont_two_redundant;
  __syncwarp();

  for (std::size_t operation = 0; operation < kPreludeOperations;
       ++operation)
    c3a_montgomery_step(false, operation, b_tiles, weights, output_moduli,
                        product_out, redundant_modulus, input, shared,
                        output);

  for (std::size_t index = lane; index < main_cells; index += 32u) {
    const std::size_t target = index / kBaseWords;
    const std::size_t word = index % kBaseWords;
    shared.state_m[target][word] = input->target[target].mont_one_m[word];
    shared.state_n[target][word] = input->target[target].mont_one_n[word];
    shared.base_m[target][word] = input->target[target].mont_one_m[word];
    shared.base_n[target][word] = input->target[target].mont_one_n[word];
  }
  if (lane < kTargets) {
    shared.state_r[lane] = input->target[lane].mont_one_redundant;
    shared.base_r[lane] = input->target[lane].mont_one_redundant;
  }
  __syncwarp();

  for (std::size_t operation = 0; operation < kFullOperations; ++operation)
    c3a_montgomery_step(true, operation, b_tiles, weights, output_moduli,
                        product_out, redundant_modulus, input, shared,
                        output);

  for (std::size_t index = lane; index < main_cells; index += 32u) {
    const std::size_t target = index / kBaseWords;
    const std::size_t word = index % kBaseWords;
    output->final_m[target][word] = shared.state_m[target][word];
    output->final_n[target][word] = shared.state_n[target][word];
  }
  if (lane < kTargets)
    output->final_redundant[lane] = shared.state_r[lane];
}

template <typename T, std::size_t N>
void copy_padded(T (&destination)[kPaddedWords],
                 const std::array<T, N>& source) {
  static_assert(N == kBaseWords, "C3a padded source arity");
  std::fill(std::begin(destination), std::end(destination), T{});
  std::copy(source.begin(), source.end(), destination);
}

int run_main(int argc, char** argv) {
  const char* c0_path = c2s::argument(argc, argv, "--c0-fixture");
  const char* c1_path = c2s::argument(argc, argv, "--c1-fixture");
  const char* c2_path = c2s::argument(argc, argv, "--c2-fixture");
  const char* expected_c0 = c2s::argument(
      argc, argv, "--expected-c0-sha256");
  const char* expected_c1 = c2s::argument(
      argc, argv, "--expected-c1-sha256");
  const char* expected_c2 = c2s::argument(
      argc, argv, "--expected-c2-sha256");
  const char* expected_uuid_arg = c2s::argument(
      argc, argv, "--expected-uuid");
  if (c0_path == nullptr || c1_path == nullptr || c2_path == nullptr ||
      expected_c0 == nullptr || expected_c1 == nullptr ||
      expected_c2 == nullptr || expected_uuid_arg == nullptr) {
    std::cerr << "usage: e03d-fixed-base-rns-tensor-c3a "
                 "--c0-fixture FILE --expected-c0-sha256 HEX "
                 "--c1-fixture FILE --expected-c1-sha256 HEX "
                 "--c2-fixture FILE --expected-c2-sha256 HEX "
                 "--expected-uuid GPU-UUID\n";
    return 2;
  }

  try {
    c2s::require(std::string(expected_c0) == c2s::kFixtureSha256 &&
                 std::string(expected_c1) == c2s::kC1FixtureSha256 &&
                 std::string(expected_c2) == c2s::kC2FixtureSha256,
                 "caller fixture SHA differs from compiled authority");
    const std::vector<unsigned char> c0_bytes = c2s::read_file(c0_path);
    c2s::require(c2s::sha256_hex(c0_bytes) == c2s::kFixtureSha256 &&
                 c2s::fnv_bytes(c0_bytes) == c2s::kFixtureFnv,
                 "C0 fixture content mismatch");
    const c2s::Fixture c0 = c2s::parse_fixture(c0_bytes);
    const std::vector<unsigned char> c1_bytes = c2s::c1_read_file(c1_path);
    c2s::require(c2s::sha256_hex(c1_bytes) == c2s::kC1FixtureSha256 &&
                 c2s::fnv_bytes(c1_bytes) == c2s::kC1FixtureFnv,
                 "C1 fixture content mismatch");
    const std::vector<unsigned char> c2_bytes = c2s::c2_read_file(c2_path);
    c2s::require(c2s::sha256_hex(c2_bytes) == c2s::kC2FixtureSha256 &&
                 c2s::fnv_bytes(c2_bytes) == c2s::kC2FixtureFnv,
                 "C2 fixture content mismatch");
    auto c2_storage = std::make_unique<c2s::C2Fixture>();
    c2s::c2_parse_fixture(c2_bytes, c0, *c2_storage);
    const c2s::C2Fixture& c2 = *c2_storage;

    int device_count = 0;
    c2s::cuda_require(cudaGetDeviceCount(&device_count),
                      "cudaGetDeviceCount");
    c2s::require(device_count == 1,
                 "C3a requires exactly one visible CUDA device");
    cudaDeviceProp properties{};
    c2s::cuda_require(cudaGetDeviceProperties(&properties, 0),
                      "cudaGetDeviceProperties");
    c2s::require(properties.major == 8 && properties.minor == 6,
                 "C3a binary is restricted to sm_86");
    const std::string expected_uuid = c2s::normalize_uuid(
        expected_uuid_arg);
    const std::string observed_uuid = c2s::device_uuid_hex(properties.uuid);
    c2s::require(observed_uuid == expected_uuid,
                 "C3a CUDA device UUID mismatch");

    std::vector<unsigned char> b_tiles(
        kDirections * 2u * kTiles * kTiles * kTileElements, 0u);
    std::array<std::uint64_t, kDirections * kPaddedWords> weights{};
    std::array<std::uint16_t, kDirections * kPaddedWords> output_moduli{};
    std::array<std::uint16_t, kDirections * kPaddedWords> products{};
    for (std::size_t direction = 0; direction < kDirections; ++direction) {
      const c2s::ConversionFixture& conversion = c0.conversion[direction];
      const c2s::ConversionFixture& reverse =
          c0.conversion[1u - direction];
      for (std::size_t i = 0; i < kBaseWords; ++i) {
        weights[direction * kPaddedWords + i] =
            conversion.quotient_weight[i];
        output_moduli[direction * kPaddedWords + i] =
            reverse.input_moduli[i];
        products[direction * kPaddedWords + i] =
            conversion.product_out[i];
      }
      output_moduli[direction * kPaddedWords + kBaseWords] =
          static_cast<std::uint16_t>(c0.redundant);
      products[direction * kPaddedWords + kBaseWords] =
          conversion.product_redundant;
      for (std::size_t plane = 0; plane < 2u; ++plane) {
        for (std::size_t out_tile = 0; out_tile < kTiles; ++out_tile) {
          for (std::size_t k_tile = 0; k_tile < kTiles; ++k_tile) {
            const std::size_t tile_base =
                (((((direction * 2u + plane) * kTiles + out_tile) *
                    kTiles + k_tile) * kTileElements));
            for (std::size_t column = 0; column < kTile; ++column) {
              const std::size_t output_index = out_tile * kTile + column;
              for (std::size_t inner = 0; inner < kTile; ++inner) {
                const std::size_t word = k_tile * kTile + inner;
                std::uint16_t value = 0u;
                if (word < kBaseWords && output_index < kBaseWords)
                  value = conversion.matrix[
                      output_index * kBaseWords + word];
                else if (word < kBaseWords &&
                         output_index == kBaseWords)
                  value = conversion.matrix_redundant[word];
                b_tiles[tile_base + column * kTile + inner] =
                    static_cast<unsigned char>(
                        (value >> (plane * 8u)) & 0xffu);
              }
            }
          }
        }
      }
    }

    c2s::C2DeviceInput host_input{};
    copy_padded(host_input.inverse_m_n, c2.inverse_m_n);
    host_input.inverse_m_redundant = c2.inverse_m_redundant;
    for (std::size_t target = 0; target < kTargets; ++target) {
      const c2s::C2TargetFixture& source = c2.target[target];
      c2s::C2DeviceTarget& destination = host_input.target[target];
      copy_padded(destination.neg_p_inverse_m, source.neg_p_inverse_m);
      copy_padded(destination.modulus_n, source.modulus_n);
      destination.modulus_redundant = source.modulus_redundant;
      copy_padded(destination.mont_one_m, source.mont_one_m);
      copy_padded(destination.mont_one_n, source.mont_one_n);
      destination.mont_one_redundant = source.mont_one_redundant;
      copy_padded(destination.mont_two_m, source.mont_two_m);
      copy_padded(destination.mont_two_n, source.mont_two_n);
      destination.mont_two_redundant = source.mont_two_redundant;
      std::copy(source.exponent_le.begin(), source.exponent_le.end(),
                destination.exponent_le);
    }

    c2s::DeviceAllocation<unsigned char> d_b(b_tiles.size());
    c2s::DeviceAllocation<std::uint64_t> d_weights(weights.size());
    c2s::DeviceAllocation<std::uint16_t> d_moduli(output_moduli.size());
    c2s::DeviceAllocation<std::uint16_t> d_products(products.size());
    c2s::DeviceAllocation<c2s::C2DeviceInput> d_input(1u);
    c2s::DeviceAllocation<C3aOutput> d_output(1u);
    d_b.upload(b_tiles.data());
    d_weights.upload(weights.data());
    d_moduli.upload(output_moduli.data());
    d_products.upload(products.data());
    d_input.upload(&host_input);
    c2s::cuda_require(cudaMemset(d_output.pointer, 0, sizeof(C3aOutput)),
                      "cudaMemset C3a output");
    rns_tensor_c3a_kernel<<<1, 32>>>(
        d_b.pointer, d_weights.pointer, d_moduli.pointer,
        d_products.pointer, static_cast<std::uint16_t>(c0.redundant),
        d_input.pointer, d_output.pointer);
    c2s::cuda_require(cudaGetLastError(), "C3a kernel launch");
    c2s::cuda_require(cudaDeviceSynchronize(), "C3a kernel synchronize");

    C3aOutput result{};
    c2s::cuda_require(cudaMemcpy(&result, d_output.pointer, sizeof(result),
                                 cudaMemcpyDeviceToHost),
                      "cudaMemcpy C3a D2H");
    if (result.error_mask != 0u) {
      std::ostringstream message;
      message << "C3a device fail-closed error mask=" << result.error_mask
              << " first_bit=" << result.first_error_bit
              << " operation_tag=" << result.first_error_operation
              << " direction=" << result.first_error_direction
              << " index=" << result.first_error_index
              << " observed=" << result.first_error_observed
              << " expected=" << result.first_error_expected
              << " aux0=" << result.first_error_aux0
              << " aux1=" << result.first_error_aux1
              << " aux64=" << result.first_error_aux64;
      throw std::runtime_error(message.str());
    }
    c2s::require(result.generated_operations == kOperations &&
                 result.terminal_operations == kOperations,
                 "C3a operation conservation mismatch");
    c2s::require(result.prelude_corrections ==
                     c2s::kC2PreludeCorrections &&
                 result.full_corrections == c2s::kC2FullCorrections,
                 "C3a correction conservation mismatch");

    std::uint64_t terminal_checks = 0u;
    for (std::size_t target = 0; target < kTargets; ++target) {
      for (std::size_t word = 0; word < kBaseWords; ++word) {
        c2s::require(result.final_m[target][word] ==
                         c2.target[target].final_m[word] &&
                     result.final_n[target][word] ==
                         c2.target[target].final_n[word],
                     "C3a terminal RNS word mismatch");
        terminal_checks += 2u;
      }
      c2s::require(result.final_redundant[target] ==
                       c2.target[target].final_redundant,
                   "C3a terminal redundant mismatch");
      ++terminal_checks;
    }
    c2s::require(terminal_checks == 808u,
                 "C3a terminal check accounting mismatch");

    cudaFuncAttributes attributes{};
    c2s::cuda_require(cudaFuncGetAttributes(&attributes,
                                            rns_tensor_c3a_kernel),
                      "cudaFuncGetAttributes C3a");
    std::cout << "E03D_RNS_CUDA_C3A status=EXACT_PASS_TRACE_FREE_PARALLEL"
              << " device_uuid=" << c2s::canonical_uuid(observed_uuid)
              << " cc=" << properties.major << properties.minor
              << " c0_fixture_sha256=" << c2s::kFixtureSha256
              << " c1_fixture_sha256=" << c2s::kC1FixtureSha256
              << " c2_fixture_sha256=" << c2s::kC2FixtureSha256
              << " targets=" << kTargets
              << " montgomery_operations=" << kOperations
              << " generated=" << result.generated_operations
              << " terminal=" << result.terminal_operations
              << " terminal_checks=" << terminal_checks
              << " prelude_corrections=" << result.prelude_corrections
              << " full_corrections=" << result.full_corrections
              << " device_error_mask=" << result.error_mask
              << " hot_padding_scan=0 trace_writes=0 fingerprint_writes=0"
              << " registers_per_thread=" << attributes.numRegs
              << " static_shared_bytes=" << attributes.sharedSizeBytes
              << " local_bytes_per_thread=" << attributes.localSizeBytes
              << " max_threads_per_block=" << attributes.maxThreadsPerBlock
              << " binary_version=" << attributes.binaryVersion
              << " ptx_version=" << attributes.ptxVersion
              << " performance_claim=0 e2e_claim=0 promotion=0\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "E03D_RNS_CUDA_C3A FAIL " << error.what() << '\n';
    return 1;
  }
}

}  // namespace

int main(int argc, char** argv) { return run_main(argc, argv); }

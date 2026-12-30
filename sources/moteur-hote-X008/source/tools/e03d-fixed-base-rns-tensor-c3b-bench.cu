// SPDX-License-Identifier: GPL-3.0-or-later
// Exact sm_86 C3b shootout: trace-free serial C2 arithmetic versus C3a.
#include <cuda_runtime.h>
#include <mma.h>

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <bcrypt.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// C3a remains immutable evidence.  It is included under a named namespace;
// no main macro is used because nested C1 deliberately undefines that macro.
// C3a's own aliases deliberately name ::c3_c2_support, so expose the nested
// namespace through one global alias before reopening it via the include.
namespace c3b_c3a_support { namespace c3_c2_support {} }
namespace c3_c2_support = ::c3b_c3a_support::c3_c2_support;
namespace c3b_c3a_support {
#include "e03d-fixed-base-rns-tensor-c3a.cu"
}

namespace {

namespace c3a = ::c3b_c3a_support;
namespace c2s = ::c3b_c3a_support::c3_c2_support;
namespace c1s = ::c3b_c3a_support::c3_c2_support::c2_c1_cuda_support;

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
constexpr std::uint64_t kExtensionsPerChain =
    2u * (kPreludeOperations + kFullOperations);
constexpr std::uint64_t kLogicalMmaPerExtension =
    kPlanes * kTiles * kTiles;
constexpr std::uint64_t kLogicalMmaPerChain =
    kExtensionsPerChain * kLogicalMmaPerExtension;
constexpr std::uint64_t kMaximumRepeats = 4096u;

static_assert(kOperations == 12424u, "C3b operation count drift");
static_assert(kExtensionsPerChain == 3106u, "C3b extension count drift");
static_assert(kLogicalMmaPerChain == 198784u, "C3b WMMA count drift");

struct CudaEvent {
  cudaEvent_t value{};
  CudaEvent() { c2s::cuda_require(cudaEventCreate(&value), "cudaEventCreate"); }
  ~CudaEvent() { if (value != nullptr) cudaEventDestroy(value); }
  CudaEvent(const CudaEvent&) = delete;
  CudaEvent& operator=(const CudaEvent&) = delete;
};

struct LegResult {
  double gpu_ms = 0.0;
  double enqueue_ms = 0.0;
  double wall_ms = 0.0;
  double d2h_validate_ms = 0.0;
  std::uint64_t terminal_fnv = 0u;
};

__device__ void c3b_serial_tensor_convert(
    unsigned direction, const std::uint16_t* input,
    const std::uint16_t* known_redundant, bool exactify,
    const unsigned char* b_tiles, const std::uint64_t* weights,
    const std::uint16_t* output_moduli, const std::uint16_t* product_out,
    std::uint16_t redundant_modulus, unsigned char* a_tiles, int* sums,
    std::uint16_t* raw, std::uint16_t* raw_redundant,
    std::uint16_t* final, std::uint16_t* final_redundant,
    std::uint64_t* quotients, std::uint32_t* corrected,
    c3a::C3aOutput* output, std::uint32_t operation_tag) {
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
        ? input[row * kPaddedWords + word] : 0u;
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

  // This is the isomorphic C2 control: lane zero performs quotient,
  // recombination and exactification, but trace writes and the repeated
  // padding scan are absent from both arms.
  if (lane == 0u) {
    for (std::size_t row = 0; row < kTargets; ++row) {
      quotients[row] = c1s::quotient_u128(
          input + row * kPaddedWords,
          weights + direction * kPaddedWords);
      for (std::size_t column = 0; column < kOutputs; ++column) {
        std::uint64_t plane_value[kPlanes]{};
        for (std::size_t plane = 0; plane < kPlanes; ++plane) {
          const int value =
              sums[(plane * kTile + row) * kPaddedWords + column];
          if (value < 0 || value > 4161600)
            c3a::c3a_error(output, 1u, operation_tag, direction,
                            static_cast<std::uint32_t>(
                                row * kOutputs + column),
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
          c3a::c3a_error(output, 2u, operation_tag, direction,
                          static_cast<std::uint32_t>(
                              row * kOutputs + column), modulus, 1u);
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

      corrected[row] = 0u;
      std::uint16_t stripped = raw_redundant[row];
      if (exactify && raw_redundant[row] != known_redundant[row]) {
        stripped = static_cast<std::uint16_t>(
            (static_cast<std::uint32_t>(raw_redundant[row]) +
             redundant_modulus -
             product_out[direction * kPaddedWords + kBaseWords]) %
            redundant_modulus);
        if (stripped != known_redundant[row]) {
          if (c3a::c3a_error(output, 4u, operation_tag, direction,
                              static_cast<std::uint32_t>(row), stripped,
                              known_redundant[row])) {
            output->first_error_aux0 = raw_redundant[row];
            output->first_error_aux1 =
                product_out[direction * kPaddedWords + kBaseWords];
            output->first_error_aux64 = quotients[row];
          }
          corrected[row] = 2u;
        } else {
          corrected[row] = 1u;
        }
      }
      if (!exactify && corrected[row] != 0u)
        c3a::c3a_error(output, 8u, operation_tag, direction,
                        static_cast<std::uint32_t>(row), corrected[row], 0u);
      final_redundant[row] = corrected[row] == 1u
          ? stripped : raw_redundant[row];
      for (std::size_t column = 0; column < kBaseWords; ++column) {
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
    }
  }
  __syncwarp();
}

__device__ void c3b_serial_montgomery_step(
    bool full, std::size_t operation, const unsigned char* b_tiles,
    const std::uint64_t* weights, const std::uint16_t* output_moduli,
    const std::uint16_t* product_out, std::uint16_t redundant_modulus,
    const c2s::C2DeviceInput* input, c2s::C2Shared& shared,
    c3a::C3aOutput* output) {
  const unsigned lane = threadIdx.x & 31u;
  const std::uint32_t operation_tag = static_cast<std::uint32_t>(operation) |
      (full ? UINT32_C(0x80000000) : 0u);
  if (lane == 0u) {
    output->generated_operations += kTargets;
    for (std::size_t target = 0; target < kTargets; ++target) {
      const unsigned kind = c2s::c2_operation_kind_device(
          full, operation, target, input);
      const c2s::C2DeviceTarget& parameters = input->target[target];
      for (std::size_t word = 0; word < kBaseWords; ++word) {
        const std::uint32_t m = output_moduli[kPaddedWords + word];
        const std::uint32_t n = output_moduli[word];
        const std::uint16_t right_m = kind == 0u
            ? shared.state_m[target][word]
            : (kind == 1u ? parameters.mont_two_m[word]
                          : (kind == 2u ? 1u : shared.base_m[target][word]));
        const std::uint16_t right_n = kind == 0u
            ? shared.state_n[target][word]
            : (kind == 1u ? parameters.mont_two_n[word]
                          : (kind == 2u ? 1u : shared.base_n[target][word]));
        const std::uint32_t cell = static_cast<std::uint32_t>(
            target * kBaseWords + word);
        if (shared.state_m[target][word] >= m)
          c3a::c3a_error(output, 16u, operation_tag, 2u, cell,
                          shared.state_m[target][word], m);
        if (right_m >= m)
          c3a::c3a_error(output, 32u, operation_tag, 2u, cell, right_m, m);
        if (shared.state_n[target][word] >= n)
          c3a::c3a_error(output, 64u, operation_tag, 2u, cell,
                          shared.state_n[target][word], n);
        if (right_n >= n)
          c3a::c3a_error(output, 128u, operation_tag, 2u, cell, right_n, n);
        if (parameters.neg_p_inverse_m[word] >= m)
          c3a::c3a_error(output, 256u, operation_tag, 2u, cell,
                          parameters.neg_p_inverse_m[word], m);
        if (parameters.modulus_n[word] >= n)
          c3a::c3a_error(output, 512u, operation_tag, 2u, cell,
                          parameters.modulus_n[word], n);
        shared.q_m[target][word] = static_cast<std::uint16_t>(
            (static_cast<std::uint64_t>(shared.state_m[target][word]) *
                 right_m % m) *
            parameters.neg_p_inverse_m[word] % m);
      }
    }
  }
  __syncwarp();

  c3b_serial_tensor_convert(
      0u, &shared.q_m[0][0], nullptr, false, b_tiles, weights,
      output_moduli, product_out, redundant_modulus, shared.a_tiles,
      shared.sums, &shared.q_n[0][0], shared.q_r, &shared.q_n[0][0],
      shared.q_r, shared.quotients, shared.corrected, output, operation_tag);

  if (lane == 0u) {
    for (std::size_t target = 0; target < kTargets; ++target) {
      const unsigned kind = c2s::c2_operation_kind_device(
          full, operation, target, input);
      const c2s::C2DeviceTarget& parameters = input->target[target];
      const std::uint16_t right_r = kind == 0u ? shared.state_r[target]
          : (kind == 1u ? parameters.mont_two_redundant
                        : (kind == 2u ? 1u : shared.base_r[target]));
      for (std::size_t word = 0; word < kBaseWords; ++word) {
        const std::uint32_t n = output_moduli[word];
        const std::uint16_t right_n = kind == 0u
            ? shared.state_n[target][word]
            : (kind == 1u ? parameters.mont_two_n[word]
                          : (kind == 2u ? 1u : shared.base_n[target][word]));
        const std::uint64_t ab =
            static_cast<std::uint64_t>(shared.state_n[target][word]) *
            right_n % n;
        const std::uint64_t qp =
            static_cast<std::uint64_t>(shared.q_n[target][word]) *
            parameters.modulus_n[word] % n;
        shared.c_n[target][word] = static_cast<std::uint16_t>(
            ((ab + qp) % n) * input->inverse_m_n[word] % n);
      }
      const std::uint64_t ab_r =
          static_cast<std::uint64_t>(shared.state_r[target]) * right_r %
          redundant_modulus;
      const std::uint64_t qp_r =
          static_cast<std::uint64_t>(shared.q_r[target]) *
          parameters.modulus_redundant % redundant_modulus;
      shared.c_r[target] = static_cast<std::uint16_t>(
          ((ab_r + qp_r) % redundant_modulus) *
          input->inverse_m_redundant % redundant_modulus);
    }
  }
  __syncwarp();

  c3b_serial_tensor_convert(
      1u, &shared.c_n[0][0], shared.c_r, true, b_tiles, weights,
      output_moduli, product_out, redundant_modulus, shared.a_tiles,
      shared.sums, &shared.c_m_raw[0][0], shared.c_m_raw_r,
      &shared.c_m_final[0][0], shared.c_m_final_r, shared.quotients,
      shared.corrected, output, operation_tag);

  if (lane == 0u) {
    std::uint64_t corrections = 0u;
    for (std::size_t target = 0; target < kTargets; ++target) {
      corrections += shared.corrected[target];
      for (std::size_t word = 0; word < kBaseWords; ++word) {
        shared.state_m[target][word] = shared.c_m_final[target][word];
        shared.state_n[target][word] = shared.c_n[target][word];
      }
      shared.state_r[target] = shared.c_r[target];
    }
    if (full)
      output->full_corrections += corrections;
    else
      output->prelude_corrections += corrections;
    output->terminal_operations += kTargets;
  }
  __syncwarp();
}

template <bool Parallel>
__global__ void rns_tensor_c3b_kernel(
    const unsigned char* b_tiles, const std::uint64_t* weights,
    const std::uint16_t* output_moduli, const std::uint16_t* product_out,
    std::uint16_t redundant_modulus, const c2s::C2DeviceInput* input,
    c3a::C3aOutput* output) {
  if (blockIdx.x != 0u || threadIdx.x >= 32u)
    return;
  const unsigned lane = threadIdx.x & 31u;
  __shared__ c2s::C2Shared shared;

  if constexpr (Parallel) {
    constexpr std::size_t main_cells = kTargets * kBaseWords;
    for (std::size_t index = lane; index < main_cells; index += 32u) {
      const std::size_t target = index / kBaseWords;
      const std::size_t word = index % kBaseWords;
      shared.state_m[target][word] = input->target[target].mont_two_m[word];
      shared.state_n[target][word] = input->target[target].mont_two_n[word];
    }
    if (lane < kTargets)
      shared.state_r[lane] = input->target[lane].mont_two_redundant;
  } else if (lane == 0u) {
    for (std::size_t target = 0; target < kTargets; ++target) {
      shared.state_r[target] = input->target[target].mont_two_redundant;
      for (std::size_t word = 0; word < kBaseWords; ++word) {
        shared.state_m[target][word] = input->target[target].mont_two_m[word];
        shared.state_n[target][word] = input->target[target].mont_two_n[word];
      }
    }
  }
  __syncwarp();

  for (std::size_t operation = 0; operation < kPreludeOperations;
       ++operation) {
    if constexpr (Parallel)
      c3a::c3a_montgomery_step(
          false, operation, b_tiles, weights, output_moduli, product_out,
          redundant_modulus, input, shared, output);
    else
      c3b_serial_montgomery_step(
          false, operation, b_tiles, weights, output_moduli, product_out,
          redundant_modulus, input, shared, output);
  }

  if constexpr (Parallel) {
    constexpr std::size_t main_cells = kTargets * kBaseWords;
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
  } else if (lane == 0u) {
    for (std::size_t target = 0; target < kTargets; ++target) {
      shared.state_r[target] = input->target[target].mont_one_redundant;
      shared.base_r[target] = input->target[target].mont_one_redundant;
      for (std::size_t word = 0; word < kBaseWords; ++word) {
        shared.state_m[target][word] = input->target[target].mont_one_m[word];
        shared.state_n[target][word] = input->target[target].mont_one_n[word];
        shared.base_m[target][word] = input->target[target].mont_one_m[word];
        shared.base_n[target][word] = input->target[target].mont_one_n[word];
      }
    }
  }
  __syncwarp();

  for (std::size_t operation = 0; operation < kFullOperations; ++operation) {
    if constexpr (Parallel)
      c3a::c3a_montgomery_step(
          true, operation, b_tiles, weights, output_moduli, product_out,
          redundant_modulus, input, shared, output);
    else
      c3b_serial_montgomery_step(
          true, operation, b_tiles, weights, output_moduli, product_out,
          redundant_modulus, input, shared, output);
  }

  if constexpr (Parallel) {
    constexpr std::size_t main_cells = kTargets * kBaseWords;
    for (std::size_t index = lane; index < main_cells; index += 32u) {
      const std::size_t target = index / kBaseWords;
      const std::size_t word = index % kBaseWords;
      output->final_m[target][word] = shared.state_m[target][word];
      output->final_n[target][word] = shared.state_n[target][word];
    }
    if (lane < kTargets)
      output->final_redundant[lane] = shared.state_r[lane];
  } else if (lane == 0u) {
    for (std::size_t target = 0; target < kTargets; ++target) {
      output->final_redundant[target] = shared.state_r[target];
      for (std::size_t word = 0; word < kBaseWords; ++word) {
        output->final_m[target][word] = shared.state_m[target][word];
        output->final_n[target][word] = shared.state_n[target][word];
      }
    }
  }
}

template <typename T, std::size_t N>
void copy_padded(T (&destination)[kPaddedWords],
                 const std::array<T, N>& source) {
  static_assert(N == kBaseWords, "C3b padded source arity");
  std::fill(std::begin(destination), std::end(destination), T{});
  std::copy(source.begin(), source.end(), destination);
}

std::uint64_t parse_u64(const char* text, const char* name,
                        std::uint64_t minimum, std::uint64_t maximum) {
  c2s::require(text != nullptr && *text != '\0',
               std::string("missing ") + name);
  char* end = nullptr;
  errno = 0;
  const unsigned long long value = std::strtoull(text, &end, 10);
  c2s::require(errno == 0 && end != text && *end == '\0' &&
               value >= minimum && value <= maximum,
               std::string("invalid ") + name);
  return static_cast<std::uint64_t>(value);
}

void fnv_u16(std::uint64_t& value, std::uint16_t word) {
  for (unsigned shift = 0; shift < 16u; shift += 8u) {
    value ^= static_cast<unsigned char>((word >> shift) & 0xffu);
    value *= UINT64_C(1099511628211);
  }
}

std::uint64_t validate_result(const c3a::C3aOutput& result,
                              const c2s::C2Fixture& c2,
                              std::uint64_t repeats) {
  c2s::require(result.error_mask == 0u, "C3b device error mask");
  c2s::require(result.generated_operations == repeats * kOperations &&
               result.terminal_operations == repeats * kOperations,
               "C3b operation conservation mismatch");
  c2s::require(result.prelude_corrections ==
                   repeats * c2s::kC2PreludeCorrections &&
               result.full_corrections ==
                   repeats * c2s::kC2FullCorrections,
               "C3b correction conservation mismatch");
  std::uint64_t terminal_checks = 0u;
  std::uint64_t digest = UINT64_C(1469598103934665603);
  for (std::size_t target = 0; target < kTargets; ++target) {
    for (std::size_t word = 0; word < kBaseWords; ++word) {
      c2s::require(result.final_m[target][word] ==
                       c2.target[target].final_m[word] &&
                   result.final_n[target][word] ==
                       c2.target[target].final_n[word],
                   "C3b terminal RNS word mismatch");
      fnv_u16(digest, result.final_m[target][word]);
      fnv_u16(digest, result.final_n[target][word]);
      terminal_checks += 2u;
    }
    c2s::require(result.final_redundant[target] ==
                     c2.target[target].final_redundant,
                 "C3b terminal redundant mismatch");
    fnv_u16(digest, result.final_redundant[target]);
    ++terminal_checks;
  }
  c2s::require(terminal_checks == 808u,
               "C3b terminal check accounting mismatch");
  return digest;
}

template <bool Parallel>
LegResult run_leg(
    std::uint64_t repeats, const unsigned char* d_b,
    const std::uint64_t* d_weights, const std::uint16_t* d_moduli,
    const std::uint16_t* d_products, std::uint16_t redundant_modulus,
    const c2s::C2DeviceInput* d_input, c3a::C3aOutput* d_output,
    const c2s::C2Fixture& c2) {
  c2s::cuda_require(cudaMemset(d_output, 0, sizeof(c3a::C3aOutput)),
                    "cudaMemset C3b output");
  CudaEvent start;
  CudaEvent stop;
  c2s::cuda_require(cudaEventRecord(start.value), "cudaEventRecord start");
  const auto wall_begin = std::chrono::steady_clock::now();
  for (std::uint64_t repeat = 0; repeat < repeats; ++repeat) {
    rns_tensor_c3b_kernel<Parallel><<<1, 32>>>(
        d_b, d_weights, d_moduli, d_products, redundant_modulus,
        d_input, d_output);
  }
  const auto enqueue_end = std::chrono::steady_clock::now();
  c2s::cuda_require(cudaGetLastError(), "C3b kernel launch");
  c2s::cuda_require(cudaEventRecord(stop.value), "cudaEventRecord stop");
  c2s::cuda_require(cudaEventSynchronize(stop.value),
                    "cudaEventSynchronize stop");
  const auto wall_end = std::chrono::steady_clock::now();
  float elapsed_ms = 0.0f;
  c2s::cuda_require(cudaEventElapsedTime(&elapsed_ms, start.value, stop.value),
                    "cudaEventElapsedTime C3b");

  const auto d2h_begin = std::chrono::steady_clock::now();
  c3a::C3aOutput result{};
  c2s::cuda_require(cudaMemcpy(&result, d_output, sizeof(result),
                               cudaMemcpyDeviceToHost),
                    "cudaMemcpy C3b D2H");
  const std::uint64_t terminal_fnv = validate_result(result, c2, repeats);
  const auto d2h_end = std::chrono::steady_clock::now();

  LegResult leg{};
  leg.gpu_ms = elapsed_ms;
  leg.enqueue_ms = std::chrono::duration<double, std::milli>(
      enqueue_end - wall_begin).count();
  leg.wall_ms = std::chrono::duration<double, std::milli>(
      wall_end - wall_begin).count();
  leg.d2h_validate_ms = std::chrono::duration<double, std::milli>(
      d2h_end - d2h_begin).count();
  leg.terminal_fnv = terminal_fnv;
  return leg;
}

double two_sample_cv(double first, double second) {
  const double mean = (first + second) / 2.0;
  return mean == 0.0 ? 0.0 :
      std::abs(first - second) / (std::sqrt(2.0) * mean);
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
  const char* order_arg = c2s::argument(argc, argv, "--order");
  const char* target_ms_arg = c2s::argument(argc, argv, "--target-ms");
  if (c0_path == nullptr || c1_path == nullptr || c2_path == nullptr ||
      expected_c0 == nullptr || expected_c1 == nullptr ||
      expected_c2 == nullptr || expected_uuid_arg == nullptr ||
      order_arg == nullptr || target_ms_arg == nullptr) {
    std::cerr << "usage: e03d-fixed-base-rns-tensor-c3b-bench "
                 "--c0-fixture FILE --expected-c0-sha256 HEX "
                 "--c1-fixture FILE --expected-c1-sha256 HEX "
                 "--c2-fixture FILE --expected-c2-sha256 HEX "
                 "--expected-uuid GPU-UUID --order ABBA|BAAB "
                 "--target-ms 20000..30000\n";
    return 2;
  }

  try {
    const std::string order(order_arg);
    c2s::require(order == "ABBA" || order == "BAAB",
                 "C3b order must be ABBA or BAAB");
    const std::uint64_t target_ms = parse_u64(
        target_ms_arg, "--target-ms", 20000u, 30000u);
    c2s::require(std::string(expected_c0) == c2s::kFixtureSha256 &&
                 std::string(expected_c1) == c2s::kC1FixtureSha256 &&
                 std::string(expected_c2) == c2s::kC2FixtureSha256,
                 "caller fixture SHA differs from compiled authority");

    const auto setup_wall_begin = std::chrono::steady_clock::now();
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
                 "C3b requires exactly one visible CUDA device");
    cudaDeviceProp properties{};
    c2s::cuda_require(cudaGetDeviceProperties(&properties, 0),
                      "cudaGetDeviceProperties");
    c2s::require(properties.major == 8 && properties.minor == 6,
                 "C3b binary is restricted to sm_86");
    const std::string expected_uuid = c2s::normalize_uuid(expected_uuid_arg);
    const std::string observed_uuid = c2s::device_uuid_hex(properties.uuid);
    c2s::require(observed_uuid == expected_uuid,
                 "C3b CUDA device UUID mismatch");

    std::vector<unsigned char> b_tiles(
        kDirections * 2u * kTiles * kTiles * kTileElements, 0u);
    std::array<std::uint64_t, kDirections * kPaddedWords> weights{};
    std::array<std::uint16_t, kDirections * kPaddedWords> output_moduli{};
    std::array<std::uint16_t, kDirections * kPaddedWords> products{};
    for (std::size_t direction = 0; direction < kDirections; ++direction) {
      const c2s::ConversionFixture& conversion = c0.conversion[direction];
      const c2s::ConversionFixture& reverse = c0.conversion[1u - direction];
      for (std::size_t i = 0; i < kBaseWords; ++i) {
        weights[direction * kPaddedWords + i] =
            conversion.quotient_weight[i];
        output_moduli[direction * kPaddedWords + i] =
            reverse.input_moduli[i];
        products[direction * kPaddedWords + i] = conversion.product_out[i];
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
                else if (word < kBaseWords && output_index == kBaseWords)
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

    std::uint64_t host_padding_nonzero = 0u;
    for (std::size_t direction = 0; direction < kDirections; ++direction) {
      for (std::size_t word = kBaseWords; word < kPaddedWords; ++word) {
        host_padding_nonzero +=
            weights[direction * kPaddedWords + word] != 0u;
      }
      for (std::size_t word = kOutputs; word < kPaddedWords; ++word) {
        host_padding_nonzero +=
            output_moduli[direction * kPaddedWords + word] != 0u;
        host_padding_nonzero +=
            products[direction * kPaddedWords + word] != 0u;
      }
    }
    for (std::size_t word = kBaseWords; word < kPaddedWords; ++word)
      host_padding_nonzero += host_input.inverse_m_n[word] != 0u;
    for (std::size_t target = 0; target < kTargets; ++target) {
      const c2s::C2DeviceTarget& value = host_input.target[target];
      for (std::size_t word = kBaseWords; word < kPaddedWords; ++word) {
        host_padding_nonzero += value.neg_p_inverse_m[word] != 0u;
        host_padding_nonzero += value.modulus_n[word] != 0u;
        host_padding_nonzero += value.mont_one_m[word] != 0u;
        host_padding_nonzero += value.mont_one_n[word] != 0u;
        host_padding_nonzero += value.mont_two_m[word] != 0u;
        host_padding_nonzero += value.mont_two_n[word] != 0u;
      }
    }
    for (std::size_t direction = 0; direction < kDirections; ++direction) {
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
                if (word >= kBaseWords || output_index >= kOutputs)
                  host_padding_nonzero +=
                      b_tiles[tile_base + column * kTile + inner] != 0u;
              }
            }
          }
        }
      }
    }
    c2s::require(host_padding_nonzero == 0u,
                 "C3b nonzero host padding");

    c2s::DeviceAllocation<unsigned char> d_b(b_tiles.size());
    c2s::DeviceAllocation<std::uint64_t> d_weights(weights.size());
    c2s::DeviceAllocation<std::uint16_t> d_moduli(output_moduli.size());
    c2s::DeviceAllocation<std::uint16_t> d_products(products.size());
    c2s::DeviceAllocation<c2s::C2DeviceInput> d_input(1u);
    c2s::DeviceAllocation<c3a::C3aOutput> d_output(1u);

    CudaEvent setup_start;
    CudaEvent setup_stop;
    c2s::cuda_require(cudaEventRecord(setup_start.value),
                      "cudaEventRecord setup start");
    c2s::cuda_require(cudaMemcpyAsync(
        d_b.pointer, b_tiles.data(), b_tiles.size(), cudaMemcpyHostToDevice),
        "cudaMemcpyAsync C3b B");
    c2s::cuda_require(cudaMemcpyAsync(
        d_weights.pointer, weights.data(), sizeof(weights),
        cudaMemcpyHostToDevice), "cudaMemcpyAsync C3b weights");
    c2s::cuda_require(cudaMemcpyAsync(
        d_moduli.pointer, output_moduli.data(), sizeof(output_moduli),
        cudaMemcpyHostToDevice), "cudaMemcpyAsync C3b moduli");
    c2s::cuda_require(cudaMemcpyAsync(
        d_products.pointer, products.data(), sizeof(products),
        cudaMemcpyHostToDevice), "cudaMemcpyAsync C3b products");
    c2s::cuda_require(cudaMemcpyAsync(
        d_input.pointer, &host_input, sizeof(host_input),
        cudaMemcpyHostToDevice), "cudaMemcpyAsync C3b input");
    c2s::cuda_require(cudaEventRecord(setup_stop.value),
                      "cudaEventRecord setup stop");
    c2s::cuda_require(cudaEventSynchronize(setup_stop.value),
                      "cudaEventSynchronize setup");
    float setup_gpu_ms = 0.0f;
    c2s::cuda_require(cudaEventElapsedTime(
        &setup_gpu_ms, setup_start.value, setup_stop.value),
        "cudaEventElapsedTime setup");
    const auto setup_wall_end = std::chrono::steady_clock::now();
    const double setup_wall_ms = std::chrono::duration<double, std::milli>(
        setup_wall_end - setup_wall_begin).count();

    // Warm both implementations, then calibrate each with a separately exact
    // one-chain leg.  No calibration time is admitted into the final ratio.
    const LegResult warm_serial = run_leg<false>(
        1u, d_b.pointer, d_weights.pointer, d_moduli.pointer,
        d_products.pointer, static_cast<std::uint16_t>(c0.redundant),
        d_input.pointer, d_output.pointer, c2);
    const LegResult warm_parallel = run_leg<true>(
        1u, d_b.pointer, d_weights.pointer, d_moduli.pointer,
        d_products.pointer, static_cast<std::uint16_t>(c0.redundant),
        d_input.pointer, d_output.pointer, c2);
    c2s::require(warm_serial.terminal_fnv == warm_parallel.terminal_fnv,
                 "C3b warmup terminal identity mismatch");
    const LegResult calibration_serial = run_leg<false>(
        1u, d_b.pointer, d_weights.pointer, d_moduli.pointer,
        d_products.pointer, static_cast<std::uint16_t>(c0.redundant),
        d_input.pointer, d_output.pointer, c2);
    const LegResult calibration_parallel = run_leg<true>(
        1u, d_b.pointer, d_weights.pointer, d_moduli.pointer,
        d_products.pointer, static_cast<std::uint16_t>(c0.redundant),
        d_input.pointer, d_output.pointer, c2);
    c2s::require(calibration_serial.terminal_fnv ==
                     calibration_parallel.terminal_fnv,
                 "C3b calibration terminal identity mismatch");
    const double calibration_pair_ms =
        calibration_serial.gpu_ms + calibration_parallel.gpu_ms;
    c2s::require(calibration_serial.gpu_ms > 0.0 &&
                 calibration_parallel.gpu_ms > 0.0 &&
                 calibration_pair_ms < 5000.0,
                 "C3b calibration outside bounded contract");
    std::uint64_t repeats = static_cast<std::uint64_t>(
        std::floor(static_cast<double>(target_ms) /
                   (2.0 * calibration_pair_ms)));
    repeats = std::max<std::uint64_t>(1u,
        std::min<std::uint64_t>(kMaximumRepeats, repeats));
    c2s::require(2.0 * repeats * calibration_pair_ms <= 35000.0,
                 "C3b projected measurement exceeds internal budget");

    std::array<LegResult, 4> legs{};
    std::array<bool, 4> parallel_arm{};
    if (order == "ABBA")
      parallel_arm = {false, true, true, false};
    else
      parallel_arm = {true, false, false, true};
    for (std::size_t index = 0; index < legs.size(); ++index) {
      if (parallel_arm[index]) {
        legs[index] = run_leg<true>(
            repeats, d_b.pointer, d_weights.pointer, d_moduli.pointer,
            d_products.pointer, static_cast<std::uint16_t>(c0.redundant),
            d_input.pointer, d_output.pointer, c2);
      } else {
        legs[index] = run_leg<false>(
            repeats, d_b.pointer, d_weights.pointer, d_moduli.pointer,
            d_products.pointer, static_cast<std::uint16_t>(c0.redundant),
            d_input.pointer, d_output.pointer, c2);
      }
      c2s::require(legs[index].terminal_fnv ==
                       calibration_serial.terminal_fnv,
                   "C3b measured terminal identity mismatch");
    }

    std::array<double, 2> serial_times{};
    std::array<double, 2> parallel_times{};
    std::size_t serial_index = 0u;
    std::size_t parallel_index = 0u;
    for (std::size_t index = 0; index < legs.size(); ++index) {
      if (parallel_arm[index])
        parallel_times[parallel_index++] = legs[index].gpu_ms;
      else
        serial_times[serial_index++] = legs[index].gpu_ms;
    }
    const double serial_total_ms = serial_times[0] + serial_times[1];
    const double parallel_total_ms = parallel_times[0] + parallel_times[1];
    const double speedup_ratio = serial_total_ms / parallel_total_ms;
    const double serial_ns_per_operation =
        serial_total_ms * 1.0e6 /
        (2.0 * static_cast<double>(repeats) * kOperations);
    const double parallel_ns_per_operation =
        parallel_total_ms * 1.0e6 /
        (2.0 * static_cast<double>(repeats) * kOperations);

    cudaFuncAttributes serial_attributes{};
    cudaFuncAttributes parallel_attributes{};
    c2s::cuda_require(cudaFuncGetAttributes(
        &serial_attributes, rns_tensor_c3b_kernel<false>),
        "cudaFuncGetAttributes C3b serial");
    c2s::cuda_require(cudaFuncGetAttributes(
        &parallel_attributes, rns_tensor_c3b_kernel<true>),
        "cudaFuncGetAttributes C3b parallel");
    int driver_version = 0;
    int runtime_version = 0;
    c2s::cuda_require(cudaDriverGetVersion(&driver_version),
                      "cudaDriverGetVersion");
    c2s::cuda_require(cudaRuntimeGetVersion(&runtime_version),
                      "cudaRuntimeGetVersion");

    std::cout << std::fixed << std::setprecision(6)
              << "E03D_RNS_CUDA_C3B status=EXACT_PASS_HOT8_SHOOTOUT"
              << " device_uuid=" << c2s::canonical_uuid(observed_uuid)
              << " cc=" << properties.major << properties.minor
              << " driver_version=" << driver_version
              << " runtime_version=" << runtime_version
              << " order=" << order
              << " target_total_ms=" << target_ms
              << " repeats_per_leg=" << repeats
              << " unique_moduli=8 hot8_replay=1"
              << " c0_fixture_sha256=" << c2s::kFixtureSha256
              << " c1_fixture_sha256=" << c2s::kC1FixtureSha256
              << " c2_fixture_sha256=" << c2s::kC2FixtureSha256
              << " host_padding_nonzero=" << host_padding_nonzero
              << " setup_gpu_ms=" << setup_gpu_ms
              << " setup_wall_ms=" << setup_wall_ms
              << " warm_serial_gpu_ms=" << warm_serial.gpu_ms
              << " warm_parallel_gpu_ms=" << warm_parallel.gpu_ms
              << " calibration_serial_gpu_ms=" << calibration_serial.gpu_ms
              << " calibration_parallel_gpu_ms=" << calibration_parallel.gpu_ms;
    for (std::size_t index = 0; index < legs.size(); ++index) {
      std::cout << " leg" << index << "_arm="
                << (parallel_arm[index] ? "parallel" : "serial")
                << " leg" << index << "_gpu_ms=" << legs[index].gpu_ms
                << " leg" << index << "_enqueue_ms=" << legs[index].enqueue_ms
                << " leg" << index << "_wall_ms=" << legs[index].wall_ms
                << " leg" << index << "_d2h_validate_ms="
                << legs[index].d2h_validate_ms;
    }
    std::cout << " serial_total_gpu_ms=" << serial_total_ms
              << " parallel_total_gpu_ms=" << parallel_total_ms
              << " serial_over_parallel_ratio=" << speedup_ratio
              << " speedup_percent=" << (speedup_ratio - 1.0) * 100.0
              << " serial_ns_per_target_mont=" << serial_ns_per_operation
              << " parallel_ns_per_target_mont=" << parallel_ns_per_operation
              << " serial_cv=" << two_sample_cv(
                     serial_times[0], serial_times[1])
              << " parallel_cv=" << two_sample_cv(
                     parallel_times[0], parallel_times[1])
              << " terminal_fnv64=" << calibration_serial.terminal_fnv
              << " generated_per_leg=" << repeats * kOperations
              << " terminal_per_leg=" << repeats * kOperations
              << " prelude_corrections_per_leg="
              << repeats * c2s::kC2PreludeCorrections
              << " full_corrections_per_leg="
              << repeats * c2s::kC2FullCorrections
              << " extensions_per_leg=" << repeats * kExtensionsPerChain
              << " logical_wmma_calls_per_leg="
              << repeats * kLogicalMmaPerChain
              << " terminal_checks_per_leg=808"
              << " same_work=1 hot_padding_scan=0 trace_writes=0"
              << " fingerprint_writes=0"
              << " serial_registers=" << serial_attributes.numRegs
              << " serial_shared_bytes=" << serial_attributes.sharedSizeBytes
              << " serial_local_bytes=" << serial_attributes.localSizeBytes
              << " parallel_registers=" << parallel_attributes.numRegs
              << " parallel_shared_bytes="
              << parallel_attributes.sharedSizeBytes
              << " parallel_local_bytes=" << parallel_attributes.localSizeBytes
              << " exact_claim=1 micro_arithmetic_claim=1"
              << " prp_claim=0 miner_e2e_claim=0 promotion=0\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "E03D_RNS_CUDA_C3B FAIL " << error.what() << '\n';
    return 1;
  }
}

}  // namespace

int main(int argc, char** argv) { return run_main(argc, argv); }

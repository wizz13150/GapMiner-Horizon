#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gapminer::cuda::void_field {

/*
 * A composite-certificate field is a row-major bitmap.  Bit (row, rank) is
 * set only when one of the supplied primes divides that exact CRT position.
 * The field contains no probable-prime judgement: every set bit is an exact
 * factor certificate and every clear bit remains unresolved/fail-closed.
 *
 * One warp owns one post-CRT prime.  Its lanes project independent admissible
 * CRT ranks through the inverse row step.  This replaces a per-row prime
 * traversal with a single factor-to-all-rows projection and does not
 * instantiate the 768-bit candidate integer.
 */
__global__ void mark_inverse_projected_factors(
    const std::uint32_t *primes,
    const std::uint32_t *base_residues,
    const std::uint32_t *inverse_step_residues,
    std::uint32_t first_prime,
    std::uint32_t prime_count,
    const std::uint32_t *candidate_offsets,
    std::uint32_t candidate_count,
    std::uint32_t row_count,
    std::uint32_t bitmap_words,
    std::uint32_t *composite_field) {
  constexpr std::uint32_t kWarpSize = 32u;
  const std::uint32_t lane = threadIdx.x & (kWarpSize - 1u);
  const std::uint32_t warp_in_block = threadIdx.x / kWarpSize;
  const std::uint64_t warp =
      static_cast<std::uint64_t>(blockIdx.x) *
          (blockDim.x / kWarpSize) +
      warp_in_block;
  const std::uint64_t local_prime_count =
      static_cast<std::uint64_t>(prime_count - first_prime);
  if (warp >= local_prime_count)
    return;

  const std::uint32_t prime_index =
      first_prime + static_cast<std::uint32_t>(warp);
  std::uint32_t prime = 0u;
  std::uint32_t base = 0u;
  std::uint32_t inverse_step = 0u;
  if (lane == 0u) {
    prime = primes[prime_index];
    base = base_residues[prime_index];
    inverse_step = inverse_step_residues[prime_index];
  }
  prime = __shfl_sync(0xffffffffu, prime, 0);
  base = __shfl_sync(0xffffffffu, base, 0);
  inverse_step =
      __shfl_sync(0xffffffffu, inverse_step, 0);

  for (std::uint32_t rank = lane;
       rank < candidate_count;
       rank += kWarpSize) {
    const std::uint32_t offset = candidate_offsets[rank];
    const std::uint32_t residue = static_cast<std::uint32_t>(
        (static_cast<std::uint64_t>(base) + offset) % prime);
    const std::uint32_t target = residue == 0u ? 0u : prime - residue;
    std::uint64_t row =
        (static_cast<std::uint64_t>(target) * inverse_step) % prime;
    const std::uint32_t word = rank >> 5u;
    const std::uint32_t bit = 1u << (rank & 31u);
    for (; row < row_count; row += prime) {
      atomicOr(composite_field +
                   static_cast<std::size_t>(row) * bitmap_words + word,
               bit);
    }
  }
}

/* Count unresolved cells without copying the field back to the host. */
__global__ void count_unresolved_cells(
    const std::uint32_t *composite_field,
    std::uint32_t row_count,
    std::uint32_t candidate_count,
    std::uint32_t bitmap_words,
    unsigned long long *unresolved_total) {
  const std::uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned long long local = 0u;
  if (row < row_count) {
    const std::uint32_t *const words =
        composite_field + static_cast<std::size_t>(row) * bitmap_words;
    for (std::uint32_t word = 0u; word < bitmap_words; ++word) {
      std::uint32_t valid = 0xffffffffu;
      if (word + 1u == bitmap_words && (candidate_count & 31u) != 0u)
        valid = (1u << (candidate_count & 31u)) - 1u;
      local += static_cast<unsigned long long>(
          __popc((~words[word]) & valid));
    }
  }

  __shared__ unsigned long long reduction[256];
  reduction[threadIdx.x] = local;
  __syncthreads();
  for (std::uint32_t stride = blockDim.x >> 1u;
       stride != 0u;
       stride >>= 1u) {
    if (threadIdx.x < stride)
      reduction[threadIdx.x] += reduction[threadIdx.x + stride];
    __syncthreads();
  }
  if (threadIdx.x == 0u && reduction[0] != 0u)
    atomicAdd(unresolved_total, reduction[0]);
}

}  // namespace gapminer::cuda::void_field

// SPDX-License-Identifier: Apache-2.0
//
// Isolated source-transfer atom derived from pscamillo/mr_blackwell:
// https://github.com/pscamillo/mr_blackwell/tree/1c5425e6555ef7669b3fa4c856132a9e0b7d1c64
// Original copyright 2026 Paulo S. Camillo (pscamillo).
//
// This header intentionally contains only the PTX carry primitives and fused
// Montgomery CIOS operation.  It contains no GapMiner scheduling, ownership,
// PRP predicate, fallback, or production policy.

#pragma once

#include <cstdint>

namespace gapminer_mr_blackwell_atom {

__device__ __forceinline__ std::uint32_t add_cc(
    std::uint32_t left, std::uint32_t right) {
  std::uint32_t result;
  asm volatile("add.cc.u32 %0, %1, %2;"
               : "=r"(result) : "r"(left), "r"(right));
  return result;
}

__device__ __forceinline__ std::uint32_t addc(
    std::uint32_t left, std::uint32_t right) {
  std::uint32_t result;
  asm volatile("addc.u32 %0, %1, %2;"
               : "=r"(result) : "r"(left), "r"(right));
  return result;
}

__device__ __forceinline__ std::uint32_t madlo_cc(
    std::uint32_t left, std::uint32_t right, std::uint32_t addend) {
  std::uint32_t result;
  asm volatile("mad.lo.cc.u32 %0, %1, %2, %3;"
               : "=r"(result)
               : "r"(left), "r"(right), "r"(addend));
  return result;
}

__device__ __forceinline__ std::uint32_t madhic(
    std::uint32_t left, std::uint32_t right, std::uint32_t addend) {
  std::uint32_t result;
  asm volatile("madc.hi.u32 %0, %1, %2, %3;"
               : "=r"(result)
               : "r"(left), "r"(right), "r"(addend));
  return result;
}

template <std::uint32_t Limbs>
__device__ __forceinline__ void mont_mul(
    std::uint32_t *output,
    const std::uint32_t *left,
    const std::uint32_t *right,
    const std::uint32_t *modulus,
    std::uint32_t inverse) {
  std::uint32_t temporary[Limbs + 1u];
#pragma unroll
  for (std::uint32_t limb = 0u; limb <= Limbs; ++limb)
    temporary[limb] = 0u;

#pragma unroll
  for (std::uint32_t outer = 0u; outer < Limbs; ++outer) {
    const std::uint32_t multiplier = left[outer];
    temporary[0] = madlo_cc(multiplier, right[0], temporary[0]);
    std::uint32_t carry = madhic(multiplier, right[0], 0u);
#pragma unroll
    for (std::uint32_t limb = 1u; limb < Limbs; ++limb) {
      const std::uint32_t low =
          madlo_cc(multiplier, right[limb], temporary[limb]);
      const std::uint32_t high = madhic(multiplier, right[limb], 0u);
      temporary[limb] = add_cc(low, carry);
      carry = addc(high, 0u);
    }
    temporary[Limbs] += carry;

    const std::uint32_t reduction = temporary[0] * inverse;
    (void)madlo_cc(reduction, modulus[0], temporary[0]);
    carry = madhic(reduction, modulus[0], 0u);
#pragma unroll
    for (std::uint32_t limb = 1u; limb < Limbs; ++limb) {
      const std::uint32_t low =
          madlo_cc(reduction, modulus[limb], temporary[limb]);
      const std::uint32_t high = madhic(reduction, modulus[limb], 0u);
      temporary[limb - 1u] = add_cc(low, carry);
      carry = addc(high, 0u);
    }
    temporary[Limbs - 1u] = add_cc(temporary[Limbs], carry);
    temporary[Limbs] = addc(0u, 0u);
  }

  std::uint32_t reduced[Limbs];
  std::int64_t borrow = 0;
#pragma unroll
  for (std::uint32_t limb = 0u; limb < Limbs; ++limb) {
    const std::int64_t difference =
        static_cast<std::int64_t>(temporary[limb]) - modulus[limb] - borrow;
    reduced[limb] = static_cast<std::uint32_t>(difference);
    borrow = difference < 0 ? 1 : 0;
  }
  const bool use_reduced = temporary[Limbs] != 0u || borrow == 0;
#pragma unroll
  for (std::uint32_t limb = 0u; limb < Limbs; ++limb)
    output[limb] = use_reduced ? reduced[limb] : temporary[limb];
}

template <std::uint32_t Limbs>
__host__ __device__ __forceinline__ std::uint32_t inverse(
    std::uint32_t low_limb) {
  std::uint32_t value = 1u;
#pragma unroll
  for (std::uint32_t round = 0u; round < 5u; ++round)
    value *= 2u - low_limb * value;
  return 0u - value;
}

}  // namespace gapminer_mr_blackwell_atom

#pragma once

// S1.2: exact 768-bit/TPI4 Montgomery square.  The square and REDC share one
// radix-2^32 column recurrence, so no 1,536-bit intermediate is materialized.
struct S1Accumulator96 {
  uint32_t low;
  uint32_t middle;
  uint32_t high;
};

__device__ __forceinline__ void s1_add_product(
    S1Accumulator96 &accumulator, const uint64_t product) {
  uint64_t sum = static_cast<uint64_t>(accumulator.low) +
      static_cast<uint32_t>(product);
  accumulator.low = static_cast<uint32_t>(sum);
  sum = static_cast<uint64_t>(accumulator.middle) +
      static_cast<uint32_t>(product >> 32u) + (sum >> 32u);
  accumulator.middle = static_cast<uint32_t>(sum);
  accumulator.high += static_cast<uint32_t>(sum >> 32u);
}

__device__ __forceinline__ void s1_add_accumulator(
    S1Accumulator96 &accumulator, const S1Accumulator96 &other) {
  uint64_t sum = static_cast<uint64_t>(accumulator.low) + other.low;
  accumulator.low = static_cast<uint32_t>(sum);
  sum = static_cast<uint64_t>(accumulator.middle) +
      other.middle + (sum >> 32u);
  accumulator.middle = static_cast<uint32_t>(sum);
  accumulator.high += other.high + static_cast<uint32_t>(sum >> 32u);
}

struct S1RegisterWords6 {
  uint32_t w0 = 0u;
  uint32_t w1 = 0u;
  uint32_t w2 = 0u;
  uint32_t w3 = 0u;
  uint32_t w4 = 0u;
  uint32_t w5 = 0u;

  __device__ __forceinline__ uint32_t get(const uint32_t index) const {
    switch (index) {
      case 0u: return w0;
      case 1u: return w1;
      case 2u: return w2;
      case 3u: return w3;
      case 4u: return w4;
      default: return w5;
    }
  }

  __device__ __forceinline__ void set(
      const uint32_t index, const uint32_t value) {
    switch (index) {
      case 0u: w0 = value; break;
      case 1u: w1 = value; break;
      case 2u: w2 = value; break;
      case 3u: w3 = value; break;
      case 4u: w4 = value; break;
      default: w5 = value; break;
    }
  }
};

template <class Bn>
__device__ __forceinline__ uint32_t s1_register_limb(
    const Bn &value, const uint32_t index) {
  switch (index) {
    case 0u: return value._limbs[0];
    case 1u: return value._limbs[1];
    case 2u: return value._limbs[2];
    case 3u: return value._limbs[3];
    case 4u: return value._limbs[4];
    default: return value._limbs[5];
  }
}

template <class Env, class Bn>
__device__ __forceinline__ void
montgomery_square_s1_fused_register_tpi4(
    Env &env, Bn &value, const Bn &modulus, const uint32_t inverse) {
  constexpr uint32_t limbs = 24u;
  constexpr uint32_t tpi = 4u;
  constexpr uint32_t words_per_lane = 6u;
  static_assert(
      Env::BITS == 768u && Env::TPI == tpi &&
          Env::LIMBS == words_per_lane,
      "S1 fused square requires 768-bit CGBN TPI4");

  const uint32_t warp_lane = threadIdx.x & 31u;
  const uint32_t group_lane = warp_lane & (tpi - 1u);
  const uint32_t first_group_lane = warp_lane - group_lane;
  const uint32_t group_mask = 0x0fu << first_group_lane;
  const uint32_t n0 = __shfl_sync(
      group_mask, modulus._limbs[0], first_group_lane);
  const S1RegisterWords6 input{
      value._limbs[0], value._limbs[1], value._limbs[2],
      value._limbs[3], value._limbs[4], value._limbs[5]};
  S1RegisterWords6 quotients{};
  S1RegisterWords6 result{};
  uint32_t carry_low = 0u;
  uint32_t carry_high = 0u;

#pragma unroll 1
  for (uint32_t column = 0u; column < 2u * limbs; ++column) {
    S1Accumulator96 total{0u, 0u, 0u};

#pragma unroll
    for (uint32_t slot = 0u; slot < words_per_lane; ++slot) {
      const uint32_t i = group_lane * words_per_lane + slot;
      const bool active = column >= i;
      const uint32_t j = active ? column - i : 0u;
      const bool triangular = active && j < limbs && i <= j;
      const uint32_t j_slot =
          (column + words_per_lane - slot) % words_per_lane;
      const uint32_t j_lane = first_group_lane +
          (triangular ? j / words_per_lane : 0u);
      const uint32_t selected = input.get(j_slot);
      const uint32_t right = __shfl_sync(group_mask, selected, j_lane);
      if (triangular) {
        const uint64_t product =
            static_cast<uint64_t>(input.get(slot)) * right;
        s1_add_product(total, product);
        if (i != j)
          s1_add_product(total, product);
      }
    }

#pragma unroll
    for (uint32_t slot = 0u; slot < words_per_lane; ++slot) {
      const uint32_t qi = group_lane * words_per_lane + slot;
      const bool active = qi < column;
      const uint32_t nj = active ? column - qi : 0u;
      const bool valid = active && nj > 0u && nj < limbs;
      const uint32_t n_slot =
          (column + words_per_lane - slot) % words_per_lane;
      const uint32_t n_lane = first_group_lane +
          (valid ? nj / words_per_lane : 0u);
      const uint32_t selected = s1_register_limb(modulus, n_slot);
      const uint32_t n_word =
          __shfl_sync(group_mask, selected, n_lane);
      if (valid) {
        s1_add_product(
            total,
            static_cast<uint64_t>(quotients.get(slot)) * n_word);
      }
    }

#pragma unroll
    for (uint32_t distance = 1u; distance < tpi; distance <<= 1u) {
      const S1Accumulator96 other{
          __shfl_xor_sync(group_mask, total.low, distance, tpi),
          __shfl_xor_sync(group_mask, total.middle, distance, tpi),
          __shfl_xor_sync(group_mask, total.high, distance, tpi)};
      s1_add_accumulator(total, other);
    }
    s1_add_product(
        total,
        static_cast<uint64_t>(carry_low) |
            (static_cast<uint64_t>(carry_high) << 32u));

    if (column < limbs) {
      const uint32_t quotient = total.low * inverse;
      s1_add_product(total, static_cast<uint64_t>(quotient) * n0);
      if (group_lane == column / words_per_lane)
        quotients.set(column % words_per_lane, quotient);
    } else {
      const uint32_t output = column - limbs;
      if (group_lane == output / words_per_lane)
        result.set(output % words_per_lane, total.low);
    }
    carry_low = total.middle;
    carry_high = total.high;
  }

  value._limbs[0] = result.w0;
  value._limbs[1] = result.w1;
  value._limbs[2] = result.w2;
  value._limbs[3] = result.w3;
  value._limbs[4] = result.w4;
  value._limbs[5] = result.w5;

  if (carry_low != 0u || carry_high != 0u ||
      cgbn_compare(env, value, modulus) >= 0)
    cgbn_sub(env, value, value, modulus);
}

// Lower-register sibling of the register-streaming form. Persistent words are
// held per CGBN instance in shared memory; only lane zero owns the inter-column
// carry. All synchronization is four-lane warp-local (never block-global).
template <class Env, class Bn>
__device__ __forceinline__ void
montgomery_square_s1_fused_shared_tpi4(
    Env &env, Bn &value, const Bn &modulus, const uint32_t inverse) {
  constexpr uint32_t limbs = 24u;
  constexpr uint32_t tpi = 4u;
  constexpr uint32_t limbs_per_lane = 6u;
  constexpr uint32_t instances_per_block = 128u / tpi;
  static_assert(
      Env::BITS == 768u && Env::TPI == tpi &&
          Env::LIMBS == limbs_per_lane,
      "S1 shared fused square requires 768-bit CGBN TPI4");

  __shared__ uint32_t cached_values[instances_per_block * limbs];
  __shared__ uint32_t cached_moduli[instances_per_block * limbs];
  __shared__ uint32_t quotient_words[instances_per_block * limbs];

  const uint32_t warp_lane = threadIdx.x & 31u;
  const uint32_t group_lane = warp_lane & (tpi - 1u);
  const uint32_t first_group_lane = warp_lane - group_lane;
  const uint32_t group_mask = 0x0fu << first_group_lane;
  const uint32_t instance_in_block = threadIdx.x / tpi;
  uint32_t *const input = cached_values + instance_in_block * limbs;
  uint32_t *const n = cached_moduli + instance_in_block * limbs;
  uint32_t *const q = quotient_words + instance_in_block * limbs;

#pragma unroll
  for (uint32_t local = 0u; local < limbs_per_lane; ++local) {
    const uint32_t index = group_lane * limbs_per_lane + local;
    input[index] = value._limbs[local];
    n[index] = modulus._limbs[local];
  }
  __syncwarp(group_mask);

  uint32_t carry_low = 0u;
  uint32_t carry_high = 0u;
#pragma unroll
  for (uint32_t column = 0u; column < 2u * limbs; ++column) {
    S1Accumulator96 local{0u, 0u, 0u};

#pragma unroll
    for (uint32_t i = group_lane; i < limbs; i += tpi) {
      const uint32_t j = column >= i ? column - i : limbs;
      if (j < limbs && i <= j) {
        const uint64_t product =
            static_cast<uint64_t>(input[i]) * input[j];
        s1_add_product(local, product);
        if (i != j)
          s1_add_product(local, product);
      }
    }

#pragma unroll
    for (uint32_t qi = group_lane; qi < limbs; qi += tpi) {
      const uint32_t nj = column >= qi ? column - qi : limbs;
      if (qi < column && nj > 0u && nj < limbs) {
        s1_add_product(
            local, static_cast<uint64_t>(q[qi]) * n[nj]);
      }
    }

#pragma unroll
    for (uint32_t distance = 2u; distance != 0u; distance >>= 1u) {
      const S1Accumulator96 other{
          __shfl_down_sync(group_mask, local.low, distance, tpi),
          __shfl_down_sync(group_mask, local.middle, distance, tpi),
          __shfl_down_sync(group_mask, local.high, distance, tpi)};
      if (group_lane < distance)
        s1_add_accumulator(local, other);
    }

    uint32_t quotient = 0u;
    uint32_t digit = 0u;
    if (group_lane == 0u) {
      S1Accumulator96 total = local;
      s1_add_product(
          total,
          static_cast<uint64_t>(carry_low) |
              (static_cast<uint64_t>(carry_high) << 32u));
      if (column < limbs) {
        quotient = total.low * inverse;
        s1_add_product(total, static_cast<uint64_t>(quotient) * n[0]);
      } else {
        digit = total.low;
      }
      carry_low = total.middle;
      carry_high = total.high;
    }

    quotient = __shfl_sync(group_mask, quotient, first_group_lane);
    digit = __shfl_sync(group_mask, digit, first_group_lane);
    carry_low = __shfl_sync(group_mask, carry_low, first_group_lane);
    carry_high = __shfl_sync(group_mask, carry_high, first_group_lane);
    if (column < limbs) {
      if (group_lane == 0u)
        q[column] = quotient;
      __syncwarp(group_mask);
    } else {
      const uint32_t output = column - limbs;
      if (group_lane == output / limbs_per_lane)
        value._limbs[output % limbs_per_lane] = digit;
    }
  }

  uint32_t overflow = carry_low | carry_high;
  overflow = __shfl_sync(group_mask, overflow, first_group_lane);
  if (overflow != 0u || cgbn_compare(env, value, modulus) >= 0)
    cgbn_sub(env, value, value, modulus);
}

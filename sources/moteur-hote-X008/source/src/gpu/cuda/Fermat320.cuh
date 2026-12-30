#pragma once

// Fixed-width CUDA Fermat core for Gapcoin shifts 32 and 64.
// Candidates are reconstructed directly from the GPU-resident batch base and
// compacted sieve descriptors.  The CPU never materializes candidate limbs.
namespace gapminer_fermat320 {

constexpr int kLimbs = 10;
constexpr int kMontgomeryShiftBits = 2 * kLimbs * 32;

struct BigInt {
  uint32_t limb[kLimbs];
};

__device__ __forceinline__ void set_zero(BigInt &value) {
#pragma unroll
  for (int index = 0; index < kLimbs; ++index)
    value.limb[index] = 0u;
}

__device__ __forceinline__ void copy(BigInt &destination,
                                     const BigInt &source) {
#pragma unroll
  for (int index = 0; index < kLimbs; ++index)
    destination.limb[index] = source.limb[index];
}

__device__ __forceinline__ bool is_one(const BigInt &value) {
  if (value.limb[0] != 1u)
    return false;
  uint32_t accumulator = 0u;
#pragma unroll
  for (int index = 1; index < kLimbs; ++index)
    accumulator |= value.limb[index];
  return accumulator == 0u;
}

__device__ __forceinline__ int bit_length(const BigInt &value) {
  for (int index = kLimbs - 1; index >= 0; --index) {
    const uint32_t word = value.limb[index];
    if (word != 0u)
      return index * 32 + 32 - __clz(word);
  }
  return 0;
}

__device__ __forceinline__ uint32_t get_bit(const BigInt &value,
                                            int bit_index) {
  return (value.limb[bit_index >> 5] >> (bit_index & 31)) & 1u;
}

__device__ __forceinline__ int compare(const BigInt &left,
                                       const BigInt &right) {
  for (int index = kLimbs - 1; index >= 0; --index) {
    if (left.limb[index] > right.limb[index])
      return 1;
    if (left.limb[index] < right.limb[index])
      return -1;
  }
  return 0;
}

__device__ __forceinline__ void subtract(BigInt &left,
                                         const BigInt &right) {
  uint64_t borrow = 0u;
#pragma unroll
  for (int index = 0; index < kLimbs; ++index) {
    const uint64_t difference =
        static_cast<uint64_t>(left.limb[index]) -
        right.limb[index] - borrow;
    left.limb[index] = static_cast<uint32_t>(difference);
    borrow = difference >> 63u;
  }
}

__device__ __forceinline__ bool decrement(BigInt &value) {
#pragma unroll
  for (int index = 0; index < kLimbs; ++index) {
    if (value.limb[index] != 0u) {
      --value.limb[index];
      return true;
    }
    value.limb[index] = 0xffffffffu;
  }
  return false;
}

__device__ __forceinline__ void shift_right_one(BigInt &value) {
  uint32_t carry = 0u;
  for (int index = kLimbs - 1; index >= 0; --index) {
    const uint32_t next = value.limb[index] & 1u;
    value.limb[index] =
        (value.limb[index] >> 1u) | (carry << 31u);
    carry = next;
  }
}

__host__ __device__ __forceinline__ uint32_t inverse32(uint32_t low_word) {
  uint32_t inverse = 1u;
#pragma unroll
  for (int iteration = 0; iteration < 5; ++iteration)
    inverse *= 2u - low_word * inverse;
  return ~inverse + 1u;
}

__device__ __forceinline__ void montgomery_multiply(
    const BigInt &left,
    const BigInt &right,
    const BigInt &modulus,
    uint32_t inverse,
    BigInt &output) {
  uint64_t temporary[2 * kLimbs];
#pragma unroll
  for (int index = 0; index < 2 * kLimbs; ++index)
    temporary[index] = 0u;

#pragma unroll
  for (int outer = 0; outer < kLimbs; ++outer) {
    uint64_t carry = 0u;
#pragma unroll
    for (int inner = 0; inner < kLimbs; ++inner) {
      const int index = outer + inner;
      const uint64_t sum =
          temporary[index] +
          static_cast<uint64_t>(left.limb[inner]) *
              right.limb[outer] +
          carry;
      temporary[index] = static_cast<uint32_t>(sum);
      carry = sum >> 32u;
    }
    temporary[outer + kLimbs] += carry;

    const uint32_t multiplier =
        static_cast<uint32_t>(temporary[outer]) * inverse;
    carry = 0u;
#pragma unroll
    for (int inner = 0; inner < kLimbs; ++inner) {
      const int index = outer + inner;
      const uint64_t sum =
          temporary[index] +
          static_cast<uint64_t>(multiplier) *
              modulus.limb[inner] +
          carry;
      temporary[index] = static_cast<uint32_t>(sum);
      carry = sum >> 32u;
    }
    temporary[outer + kLimbs] += carry;
  }

  BigInt reduced;
#pragma unroll
  for (int index = 0; index < kLimbs; ++index)
    reduced.limb[index] =
        static_cast<uint32_t>(temporary[index + kLimbs]);
  if (compare(reduced, modulus) >= 0)
    subtract(reduced, modulus);
  copy(output, reduced);
}

__device__ __forceinline__ int compare_extended(
    const uint32_t *value,
    const BigInt &modulus) {
  if (value[kLimbs] != 0u)
    return 1;
  for (int index = kLimbs - 1; index >= 0; --index) {
    if (value[index] > modulus.limb[index])
      return 1;
    if (value[index] < modulus.limb[index])
      return -1;
  }
  return 0;
}

__device__ __forceinline__ void subtract_extended(
    uint32_t *value,
    const BigInt &modulus) {
  uint64_t borrow = 0u;
#pragma unroll
  for (int index = 0; index < kLimbs; ++index) {
    const uint64_t difference =
        static_cast<uint64_t>(value[index]) -
        modulus.limb[index] - borrow;
    value[index] = static_cast<uint32_t>(difference);
    borrow = difference >> 63u;
  }
  value[kLimbs] =
      static_cast<uint32_t>(
          static_cast<uint64_t>(value[kLimbs]) - borrow);
}

__device__ __forceinline__ void compute_r2(const BigInt &modulus,
                                           BigInt &r2) {
  uint32_t value[kLimbs + 1] = {0u};
  value[0] = 1u;
  for (int bit = 0; bit < kMontgomeryShiftBits; ++bit) {
    uint64_t carry = 0u;
#pragma unroll
    for (int index = 0; index < kLimbs + 1; ++index) {
      const uint64_t doubled =
          (static_cast<uint64_t>(value[index]) << 1u) + carry;
      value[index] = static_cast<uint32_t>(doubled);
      carry = doubled >> 32u;
    }
    if (value[kLimbs] != 0u ||
        compare_extended(value, modulus) >= 0)
      subtract_extended(value, modulus);
  }
#pragma unroll
  for (int index = 0; index < kLimbs; ++index)
    r2.limb[index] = value[index];
}

__device__ __forceinline__ bool probable_prime(const BigInt &modulus) {
  if ((modulus.limb[0] & 1u) == 0u)
    return false;

  BigInt exponent;
  copy(exponent, modulus);
  if (!decrement(exponent))
    return false;
  shift_right_one(exponent);

  const uint32_t inverse = inverse32(modulus.limb[0]);
  BigInt r2;
  compute_r2(modulus, r2);

  BigInt one;
  set_zero(one);
  one.limb[0] = 1u;
  BigInt one_montgomery;
  montgomery_multiply(one, r2, modulus, inverse, one_montgomery);

  BigInt two;
  set_zero(two);
  two.limb[0] = 2u;
  BigInt two_montgomery;
  montgomery_multiply(two, r2, modulus, inverse, two_montgomery);
  BigInt two_squared;
  montgomery_multiply(
      two_montgomery,
      two_montgomery,
      modulus,
      inverse,
      two_squared);

  BigInt odd_powers[4];
  copy(odd_powers[0], two_montgomery);
  montgomery_multiply(
      two_squared,
      two_montgomery,
      modulus,
      inverse,
      odd_powers[1]);
  montgomery_multiply(
      odd_powers[1],
      two_squared,
      modulus,
      inverse,
      odd_powers[2]);
  montgomery_multiply(
      odd_powers[2],
      two_squared,
      modulus,
      inverse,
      odd_powers[3]);

  BigInt result;
  copy(result, one_montgomery);
  int bit = bit_length(exponent) - 1;
  while (bit >= 0) {
    if (get_bit(exponent, bit) == 0u) {
      BigInt squared;
      montgomery_multiply(
          result, result, modulus, inverse, squared);
      copy(result, squared);
      --bit;
      continue;
    }

    const int window = bit >= 2 ? 3 : bit + 1;
    int first = bit - window + 1;
    while (first < bit && get_bit(exponent, first) == 0u)
      ++first;

    uint32_t value = 0u;
    for (int index = first; index <= bit; ++index)
      value = (value << 1u) | get_bit(exponent, index);
    for (int index = 0; index < bit - first + 1; ++index) {
      BigInt squared;
      montgomery_multiply(
          result, result, modulus, inverse, squared);
      copy(result, squared);
    }

    BigInt multiplied;
    montgomery_multiply(
        result,
        odd_powers[(value - 1u) >> 1u],
        modulus,
        inverse,
        multiplied);
    copy(result, multiplied);
    bit = first - 1;
  }

  BigInt normal;
  montgomery_multiply(result, one, modulus, inverse, normal);
  const uint32_t modulo_eight = modulus.limb[0] & 7u;
  if (modulo_eight == 1u || modulo_eight == 7u)
    return is_one(normal);
  BigInt minus_one;
  copy(minus_one, modulus);
  if (!decrement(minus_one))
    return false;
  return compare(normal, minus_one) == 0;
}

__device__ __forceinline__ bool build_candidate(
    const uint32_t *batch_base,
    uint32_t local_hazard,
    uint64_t base_step,
    uint32_t offset,
    BigInt &candidate) {
  const uint64_t product_low =
      static_cast<uint64_t>(local_hazard) * base_step;
  const uint64_t product_high =
      __umul64hi(static_cast<uint64_t>(local_hazard), base_step);
  const uint32_t addend[4] = {
      static_cast<uint32_t>(product_low),
      static_cast<uint32_t>(product_low >> 32u),
      static_cast<uint32_t>(product_high),
      static_cast<uint32_t>(product_high >> 32u)};
  uint64_t carry = offset;
#pragma unroll
  for (int index = 0; index < kLimbs; ++index) {
    const uint64_t sum =
        static_cast<uint64_t>(batch_base[index]) +
        (index < 4 ? addend[index] : 0u) +
        carry;
    candidate.limb[index] = static_cast<uint32_t>(sum);
    carry = sum >> 32u;
  }
  return carry == 0u;
}

__global__ __launch_bounds__(256, 2)
void fermat_candidates(const uint32_t *__restrict__ batch_base,
                       uint64_t base_step,
                       const CandidateDescriptor *__restrict__ descriptors,
                       uint8_t *__restrict__ results,
                       uint32_t count,
                       uint32_t *__restrict__ positive_count) {
  const uint32_t stride = blockDim.x * gridDim.x;
  for (uint32_t index =
           blockIdx.x * blockDim.x + threadIdx.x;
       index < count;
       index += stride) {
    const CandidateDescriptor descriptor = descriptors[index];
    BigInt candidate;
    const bool in_range =
        build_candidate(
            batch_base,
            descriptor.reserved,
            base_step,
            descriptor.offset,
            candidate);
    const bool probable =
        in_range && probable_prime(candidate);
    results[index] = probable ? 1u : 0u;
    if (probable)
      atomicAdd(positive_count, 1u);
  }
}

}  // namespace gapminer_fermat320

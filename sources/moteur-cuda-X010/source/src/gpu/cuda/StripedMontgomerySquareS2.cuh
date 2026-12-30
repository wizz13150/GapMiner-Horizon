#pragma once

// Exact 768-bit/TPI4 Montgomery square using a striped radix-2^32 CIOS
// accumulator.  The upper-triangular square terms are injected before their
// ordinary CIOS row would be visited; because they remain above the active
// REDC digit until that row, this is algebraically identical to adding the two
// symmetric products separately.  The representation keeps only the input,
// modulus and one 24-word accumulator live.  It never materializes a wide
// product, quotient vector or output vector.

#if defined(__CUDA_ARCH__)

struct S2StripedWords6 {
  uint32_t w0 = 0u;
  uint32_t w1 = 0u;
  uint32_t w2 = 0u;
  uint32_t w3 = 0u;
  uint32_t w4 = 0u;
  uint32_t w5 = 0u;

  template <uint32_t Index>
  __device__ __forceinline__ uint32_t get() const {
    static_assert(Index < 6u, "striped word index out of range");
    if constexpr (Index == 0u)
      return w0;
    else if constexpr (Index == 1u)
      return w1;
    else if constexpr (Index == 2u)
      return w2;
    else if constexpr (Index == 3u)
      return w3;
    else if constexpr (Index == 4u)
      return w4;
    else
      return w5;
  }

  template <uint32_t Index>
  __device__ __forceinline__ void set(const uint32_t value) {
    static_assert(Index < 6u, "striped word index out of range");
    if constexpr (Index == 0u)
      w0 = value;
    else if constexpr (Index == 1u)
      w1 = value;
    else if constexpr (Index == 2u)
      w2 = value;
    else if constexpr (Index == 3u)
      w3 = value;
    else if constexpr (Index == 4u)
      w4 = value;
    else
      w5 = value;
  }

  __device__ __forceinline__ uint32_t get_dynamic(
      const uint32_t index) const {
    switch (index) {
      case 0u: return w0;
      case 1u: return w1;
      case 2u: return w2;
      case 3u: return w3;
      case 4u: return w4;
      default: return w5;
    }
  }
};

template <uint32_t GlobalIndex, class Bn>
__device__ __forceinline__ uint32_t s2_fetch_contiguous_word(
    const Bn &value, const uint32_t sync) {
  static_assert(GlobalIndex < 24u, "contiguous word out of range");
  return __shfl_sync(
      sync,
      value._limbs[GlobalIndex % 6u],
      GlobalIndex / 6u,
      4u);
}

template <uint32_t Round, class Bn>
__device__ __forceinline__ uint32_t s2_transpose_round(
    const Bn &value,
    const uint32_t sync,
    const uint32_t group_lane) {
  static_assert(Round < 6u, "transpose round out of range");
  const uint32_t lane0 =
      s2_fetch_contiguous_word<4u * Round + 0u>(value, sync);
  const uint32_t lane1 =
      s2_fetch_contiguous_word<4u * Round + 1u>(value, sync);
  const uint32_t lane2 =
      s2_fetch_contiguous_word<4u * Round + 2u>(value, sync);
  const uint32_t lane3 =
      s2_fetch_contiguous_word<4u * Round + 3u>(value, sync);
  return group_lane == 0u ? lane0
      : (group_lane == 1u ? lane1
      : (group_lane == 2u ? lane2 : lane3));
}

template <class Bn>
__device__ __forceinline__ S2StripedWords6 s2_transpose_to_striped(
    const Bn &value,
    const uint32_t sync,
    const uint32_t group_lane) {
  return S2StripedWords6{
      s2_transpose_round<0u>(value, sync, group_lane),
      s2_transpose_round<1u>(value, sync, group_lane),
      s2_transpose_round<2u>(value, sync, group_lane),
      s2_transpose_round<3u>(value, sync, group_lane),
      s2_transpose_round<4u>(value, sync, group_lane),
      s2_transpose_round<5u>(value, sync, group_lane)};
}

__device__ __forceinline__ void s2_add_digit(
    uint32_t &low, uint32_t &high, const uint32_t addend) {
  const uint32_t before = low;
  low += addend;
  high += low < before;
}

// Normalize four consecutive radix digits.  Each lane owns one raw digit;
// the carry is serialized only across the four lanes and broadcast for the
// next striped round.  Keeping lo/hi separate prevents nvcc from extending
// every temporary to a live 64-bit pair.
__device__ __forceinline__ uint32_t s2_normalize_four(
    const uint32_t raw_low,
    const uint32_t raw_high,
    uint32_t &carry,
    const uint32_t sync,
    const uint32_t group_lane) {
  uint32_t digit = raw_low;
  uint32_t next = raw_high;

  if (group_lane == 0u) {
    s2_add_digit(digit, next, carry);
  }
  const uint32_t carry0 = __shfl_sync(sync, next, 0u, 4u);
  if (group_lane == 1u) {
    s2_add_digit(digit, next, carry0);
  }
  const uint32_t carry1 = __shfl_sync(sync, next, 1u, 4u);
  if (group_lane == 2u) {
    s2_add_digit(digit, next, carry1);
  }
  const uint32_t carry2 = __shfl_sync(sync, next, 2u, 4u);
  if (group_lane == 3u) {
    s2_add_digit(digit, next, carry2);
  }
  carry = __shfl_sync(sync, next, 3u, 4u);
  return digit;
}

template <uint32_t Round>
__device__ __forceinline__ void s2_add_square_round(
    S2StripedWords6 &accumulator,
    const S2StripedWords6 &input,
    const uint32_t multiplier,
    const uint32_t row,
    uint32_t &carry,
    uint32_t &previous_middle_lane3,
    uint32_t &previous_top_lane2,
    uint32_t &previous_top_lane3,
    const uint32_t sync,
  const uint32_t group_lane) {
  const uint32_t column = 4u * Round + group_lane;
  const uint32_t other = input.template get<Round>();
  const bool active = column >= row;
  const uint64_t product = active
      ? static_cast<uint64_t>(multiplier) * other
      : 0u;
  uint32_t low = static_cast<uint32_t>(product);
  uint32_t middle = static_cast<uint32_t>(product >> 32u);
  uint32_t top = 0u;
  if (active && column != row) {
    top = middle >> 31u;
    middle = (middle << 1u) | (low >> 31u);
    low <<= 1u;
  }

  uint32_t prior_middle =
      __shfl_up_sync(sync, middle, 1u, 4u);
  if (group_lane == 0u)
    prior_middle = previous_middle_lane3;

  uint32_t prior_top = __shfl_up_sync(sync, top, 2u, 4u);
  if (group_lane == 0u)
    prior_top = previous_top_lane2;
  else if (group_lane == 1u)
    prior_top = previous_top_lane3;

  uint32_t raw_low = accumulator.template get<Round>();
  uint32_t raw_high = 0u;
  s2_add_digit(raw_low, raw_high, low);
  s2_add_digit(raw_low, raw_high, prior_middle);
  s2_add_digit(raw_low, raw_high, prior_top);
  accumulator.template set<Round>(
      s2_normalize_four(
          raw_low, raw_high, carry, sync, group_lane));

  previous_middle_lane3 =
      __shfl_sync(sync, middle, 3u, 4u);
  previous_top_lane2 = __shfl_sync(sync, top, 2u, 4u);
  previous_top_lane3 = __shfl_sync(sync, top, 3u, 4u);
}

__device__ __forceinline__ void s2_add_square_row(
    S2StripedWords6 &accumulator,
    const S2StripedWords6 &input,
    const uint32_t multiplier,
    const uint32_t row,
    uint32_t &top0,
    uint32_t &top1,
    const uint32_t sync,
    const uint32_t group_lane) {
  uint32_t carry = 0u;
  uint32_t previous_middle_lane3 = 0u;
  uint32_t previous_top_lane2 = 0u;
  uint32_t previous_top_lane3 = 0u;

  // These branches are uniform for every four-lane instance.  Skipping the
  // complete rounds below row is what changes 144 product rounds into 84.
  if (row < 4u)
    s2_add_square_round<0u>(accumulator, input, multiplier, row, carry,
        previous_middle_lane3, previous_top_lane2,
        previous_top_lane3, sync, group_lane);
  if (row < 8u)
    s2_add_square_round<1u>(accumulator, input, multiplier, row, carry,
        previous_middle_lane3, previous_top_lane2,
        previous_top_lane3, sync, group_lane);
  if (row < 12u)
    s2_add_square_round<2u>(accumulator, input, multiplier, row, carry,
        previous_middle_lane3, previous_top_lane2,
        previous_top_lane3, sync, group_lane);
  if (row < 16u)
    s2_add_square_round<3u>(accumulator, input, multiplier, row, carry,
        previous_middle_lane3, previous_top_lane2,
        previous_top_lane3, sync, group_lane);
  if (row < 20u)
    s2_add_square_round<4u>(accumulator, input, multiplier, row, carry,
        previous_middle_lane3, previous_top_lane2,
        previous_top_lane3, sync, group_lane);
  s2_add_square_round<5u>(accumulator, input, multiplier, row, carry,
      previous_middle_lane3, previous_top_lane2,
      previous_top_lane3, sync, group_lane);

  uint32_t carry24 = 0u;
  s2_add_digit(top0, carry24, previous_middle_lane3);
  s2_add_digit(top0, carry24, previous_top_lane2);
  s2_add_digit(top0, carry24, carry);
  uint32_t carry25 = 0u;
  s2_add_digit(top1, carry25, previous_top_lane3);
  s2_add_digit(top1, carry25, carry24);
}

template <uint32_t Round>
__device__ __forceinline__ void s2_add_reduction_round(
    S2StripedWords6 &accumulator,
    const S2StripedWords6 &modulus,
    const uint32_t quotient,
    uint32_t &carry,
    uint32_t &previous_high_lane3,
  const uint32_t sync,
  const uint32_t group_lane) {
  const uint32_t modulus_word = modulus.template get<Round>();
  const uint64_t product =
      static_cast<uint64_t>(quotient) * modulus_word;
  const uint32_t low = static_cast<uint32_t>(product);
  const uint32_t high = static_cast<uint32_t>(product >> 32u);
  uint32_t prior_high = __shfl_up_sync(sync, high, 1u, 4u);
  if (group_lane == 0u)
    prior_high = previous_high_lane3;
  uint32_t raw_low = accumulator.template get<Round>();
  uint32_t raw_high = 0u;
  s2_add_digit(raw_low, raw_high, low);
  s2_add_digit(raw_low, raw_high, prior_high);
  accumulator.template set<Round>(
      s2_normalize_four(
          raw_low, raw_high, carry, sync, group_lane));
  previous_high_lane3 = __shfl_sync(sync, high, 3u, 4u);
}

template <uint32_t Round>
__device__ __forceinline__ void s2_shift_round(
    S2StripedWords6 &accumulator,
    const uint32_t top0,
    const uint32_t sync,
    const uint32_t group_lane) {
  const uint32_t current = accumulator.template get<Round>();
  const uint32_t from_next_lane =
      __shfl_down_sync(sync, current, 1u, 4u);
  uint32_t from_next_round = top0;
  if constexpr (Round < 5u) {
    from_next_round = __shfl_sync(
        sync, accumulator.template get<Round + 1u>(), 0u, 4u);
  }
  accumulator.template set<Round>(
      group_lane == 3u ? from_next_round : from_next_lane);
}

__device__ __forceinline__ void s2_reduce_and_shift(
    S2StripedWords6 &accumulator,
    const S2StripedWords6 &modulus,
    const uint32_t inverse,
    uint32_t &top0,
    uint32_t &top1,
    const uint32_t sync,
    const uint32_t group_lane) {
  const uint32_t quotient =
      __shfl_sync(sync, accumulator.w0, 0u, 4u) * inverse;
  uint32_t carry = 0u;
  uint32_t previous_high_lane3 = 0u;
  s2_add_reduction_round<0u>(accumulator, modulus, quotient, carry,
      previous_high_lane3, sync, group_lane);
  s2_add_reduction_round<1u>(accumulator, modulus, quotient, carry,
      previous_high_lane3, sync, group_lane);
  s2_add_reduction_round<2u>(accumulator, modulus, quotient, carry,
      previous_high_lane3, sync, group_lane);
  s2_add_reduction_round<3u>(accumulator, modulus, quotient, carry,
      previous_high_lane3, sync, group_lane);
  s2_add_reduction_round<4u>(accumulator, modulus, quotient, carry,
      previous_high_lane3, sync, group_lane);
  s2_add_reduction_round<5u>(accumulator, modulus, quotient, carry,
      previous_high_lane3, sync, group_lane);

  uint32_t carry24 = 0u;
  s2_add_digit(top0, carry24, previous_high_lane3);
  s2_add_digit(top0, carry24, carry);
  uint32_t carry25 = 0u;
  s2_add_digit(top1, carry25, carry24);

  s2_shift_round<0u>(accumulator, top0, sync, group_lane);
  s2_shift_round<1u>(accumulator, top0, sync, group_lane);
  s2_shift_round<2u>(accumulator, top0, sync, group_lane);
  s2_shift_round<3u>(accumulator, top0, sync, group_lane);
  s2_shift_round<4u>(accumulator, top0, sync, group_lane);
  s2_shift_round<5u>(accumulator, top0, sync, group_lane);
  top0 = top1;
  top1 = 0u;
}

template <uint32_t Word>
__device__ __forceinline__ uint32_t s2_contiguous_output_word(
    const S2StripedWords6 &accumulator,
    const uint32_t sync,
    const uint32_t group_lane) {
  static_assert(Word < 6u, "output word out of range");
  constexpr uint32_t index0 = 0u * 6u + Word;
  constexpr uint32_t index1 = 1u * 6u + Word;
  constexpr uint32_t index2 = 2u * 6u + Word;
  constexpr uint32_t index3 = 3u * 6u + Word;
  const uint32_t lane0 = __shfl_sync(
      sync, accumulator.template get<index0 / 4u>(), index0 & 3u, 4u);
  const uint32_t lane1 = __shfl_sync(
      sync, accumulator.template get<index1 / 4u>(), index1 & 3u, 4u);
  const uint32_t lane2 = __shfl_sync(
      sync, accumulator.template get<index2 / 4u>(), index2 & 3u, 4u);
  const uint32_t lane3 = __shfl_sync(
      sync, accumulator.template get<index3 / 4u>(), index3 & 3u, 4u);
  return group_lane == 0u ? lane0
      : (group_lane == 1u ? lane1
      : (group_lane == 2u ? lane2 : lane3));
}

template <uint32_t Round>
__device__ __forceinline__ bool s2_round_greater(
    const S2StripedWords6 &left,
    const S2StripedWords6 &right,
    bool &different,
    const uint32_t sync,
    const uint32_t group_lane) {
  const uint32_t left_word = left.template get<Round>();
  const uint32_t right_word = right.template get<Round>();
  const uint32_t unequal =
      __ballot_sync(sync, left_word != right_word) & sync;
  different = unequal != 0u;
  if (!different)
    return false;
  const uint32_t absolute_lane = 31u - __clz(unequal);
  const uint32_t source_lane = absolute_lane & 3u;
  const uint32_t selected_left =
      __shfl_sync(sync, left_word, source_lane, 4u);
  const uint32_t selected_right =
      __shfl_sync(sync, right_word, source_lane, 4u);
  (void)group_lane;
  return selected_left > selected_right;
}

__device__ __forceinline__ bool s2_greater_or_equal(
    const S2StripedWords6 &left,
    const S2StripedWords6 &right,
    const uint32_t sync,
    const uint32_t group_lane) {
  bool different = false;
  bool greater = s2_round_greater<5u>(
      left, right, different, sync, group_lane);
  if (different) return greater;
  greater = s2_round_greater<4u>(
      left, right, different, sync, group_lane);
  if (different) return greater;
  greater = s2_round_greater<3u>(
      left, right, different, sync, group_lane);
  if (different) return greater;
  greater = s2_round_greater<2u>(
      left, right, different, sync, group_lane);
  if (different) return greater;
  greater = s2_round_greater<1u>(
      left, right, different, sync, group_lane);
  if (different) return greater;
  greater = s2_round_greater<0u>(
      left, right, different, sync, group_lane);
  return different ? greater : true;
}

template <uint32_t Round>
__device__ __forceinline__ void s2_subtract_round(
    S2StripedWords6 &left,
    const S2StripedWords6 &right,
    uint32_t &borrow,
    const uint32_t sync,
    const uint32_t group_lane) {
  const uint32_t minuend = left.template get<Round>();
  const uint32_t subtrahend = right.template get<Round>();
  uint32_t digit = minuend;
  uint32_t next = 0u;
  if (group_lane == 0u) {
    const uint32_t remove = subtrahend + borrow;
    next = (remove < subtrahend) | (minuend < remove);
    digit = minuend - remove;
  }
  const uint32_t borrow0 = __shfl_sync(sync, next, 0u, 4u);
  if (group_lane == 1u) {
    const uint32_t remove = subtrahend + borrow0;
    next = (remove < subtrahend) | (minuend < remove);
    digit = minuend - remove;
  }
  const uint32_t borrow1 = __shfl_sync(sync, next, 1u, 4u);
  if (group_lane == 2u) {
    const uint32_t remove = subtrahend + borrow1;
    next = (remove < subtrahend) | (minuend < remove);
    digit = minuend - remove;
  }
  const uint32_t borrow2 = __shfl_sync(sync, next, 2u, 4u);
  if (group_lane == 3u) {
    const uint32_t remove = subtrahend + borrow2;
    next = (remove < subtrahend) | (minuend < remove);
    digit = minuend - remove;
  }
  borrow = __shfl_sync(sync, next, 3u, 4u);
  left.template set<Round>(digit);
}

__device__ __forceinline__ void s2_subtract_modulus(
    S2StripedWords6 &value,
    const S2StripedWords6 &modulus,
    const uint32_t sync,
    const uint32_t group_lane) {
  uint32_t borrow = 0u;
  s2_subtract_round<0u>(value, modulus, borrow, sync, group_lane);
  s2_subtract_round<1u>(value, modulus, borrow, sync, group_lane);
  s2_subtract_round<2u>(value, modulus, borrow, sync, group_lane);
  s2_subtract_round<3u>(value, modulus, borrow, sync, group_lane);
  s2_subtract_round<4u>(value, modulus, borrow, sync, group_lane);
  s2_subtract_round<5u>(value, modulus, borrow, sync, group_lane);
}

template <class Env, class Bn>
__device__ __forceinline__ void
square_reduce_striped_cios_768_tpi4(
    Env &env,
    Bn &value,
    const Bn &modulus,
    const uint32_t inverse) {
  static_assert(
      Env::BITS == 768u && Env::TPI == 4u && Env::LIMBS == 6u,
      "striped CIOS square requires 768-bit CGBN TPI4");
  using core = cgbn::core_t<Env>;
  const uint32_t sync = core::sync_mask();
  const uint32_t group_lane = threadIdx.x & 3u;
  const S2StripedWords6 input =
      s2_transpose_to_striped(value, sync, group_lane);
  const S2StripedWords6 striped_modulus =
      s2_transpose_to_striped(modulus, sync, group_lane);
  S2StripedWords6 accumulator{};
  uint32_t top0 = 0u;
  uint32_t top1 = 0u;

  // Same ascending 24-row order as canonical CIOS.  The outer source-lane
  // loop remains rolled, while the six words are compile-time indices.
#pragma nounroll
  for (uint32_t row_round = 0u; row_round < 6u; ++row_round) {
    const uint32_t selected = input.get_dynamic(row_round);
#pragma unroll
    for (uint32_t source_lane = 0u; source_lane < 4u; ++source_lane) {
      const uint32_t row = row_round * 4u + source_lane;
      const uint32_t multiplier =
          __shfl_sync(sync, selected, source_lane, 4u);
      s2_add_square_row(
          accumulator, input, multiplier, row, top0, top1,
          sync, group_lane);
      s2_reduce_and_shift(
          accumulator, striped_modulus, inverse, top0, top1,
          sync, group_lane);
    }
  }

  if (top0 != 0u || top1 != 0u ||
      s2_greater_or_equal(
          accumulator, striped_modulus, sync, group_lane)) {
    s2_subtract_modulus(
        accumulator, striped_modulus, sync, group_lane);
  }

  value._limbs[0] =
      s2_contiguous_output_word<0u>(accumulator, sync, group_lane);
  value._limbs[1] =
      s2_contiguous_output_word<1u>(accumulator, sync, group_lane);
  value._limbs[2] =
      s2_contiguous_output_word<2u>(accumulator, sync, group_lane);
  value._limbs[3] =
      s2_contiguous_output_word<3u>(accumulator, sync, group_lane);
  value._limbs[4] =
      s2_contiguous_output_word<4u>(accumulator, sync, group_lane);
  value._limbs[5] =
      s2_contiguous_output_word<5u>(accumulator, sync, group_lane);

  (void)env;
}

#endif  // defined(__CUDA_ARCH__)

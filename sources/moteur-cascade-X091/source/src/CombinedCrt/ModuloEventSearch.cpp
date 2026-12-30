// Copyright 2020 Seth Troisi
// SPDX-License-Identifier: Apache-2.0
//
// Euclidean modulo search adapted from:
// https://github.com/sethtroisi/prime-gap/blob/master/modulo_search.cpp
#include "ModuloEventSearch.h"

#include <cassert>
#include <cstdint>

namespace gapcoin {
namespace combined_crt {

std::uint32_t first_multiplier_in_modulo_interval(
    std::uint32_t modulus, std::uint32_t step,
    std::uint32_t low, std::uint32_t high) {
  assert(modulus > 1);
  assert(step > 0 && step < modulus);
  assert(low > 0 && low <= high && high < modulus);

  const std::uint32_t width = high - low;
  if (step > (modulus >> 1)) {
    low = modulus - high;
    step = modulus - step;
  }

  const std::uint32_t quotient = (low - 1) / step;
  const std::uint32_t reduced_low = low - quotient * step;
  const std::uint32_t reduced_high = reduced_low + width;
  if (reduced_high >= step)
    return quotient + 1;

  const std::uint32_t next_step = step - (modulus % step);
  const std::uint32_t k = first_multiplier_in_modulo_interval(
      step, next_step, reduced_low, reduced_high);
  const std::uint64_t numerator =
      static_cast<std::uint64_t>(k) * modulus + low;
  return static_cast<std::uint32_t>((numerator - 1) / step + 1);
}

}  // namespace combined_crt
}  // namespace gapcoin

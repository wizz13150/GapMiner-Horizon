// Copyright 2020 Seth Troisi
// SPDX-License-Identifier: Apache-2.0
//
// Adapted for GapMiner's bounded 32-bit sieve primes.
#pragma once

#include <cstdint>

namespace gapcoin {
namespace combined_crt {

// Returns the smallest positive m for which
//   low <= (m * step mod modulus) <= high.
// Preconditions: 0 < step < modulus and 0 < low <= high < modulus.
std::uint32_t first_multiplier_in_modulo_interval(
    std::uint32_t modulus, std::uint32_t step,
    std::uint32_t low, std::uint32_t high);

}  // namespace combined_crt
}  // namespace gapcoin

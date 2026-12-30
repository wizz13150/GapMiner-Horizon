#pragma once

#include <cstdint>

namespace gapminer {
namespace cuda {

// Gapcoin candidates use at most 256 header bits plus the consensus shift.
// CGBN supports 32-bit increments, so low shifts do not need to pay for a
// 384-bit instance. Larger tiers stay deliberately coarse until D16 measures
// a further split on the physical GPUs.
constexpr std::uint32_t cgbn_precision_bits_for_candidate_bits(
    std::uint32_t candidate_bits) noexcept {
  return candidate_bits < 270u ? 0u
         : candidate_bits <= 288u ? 288u
         : candidate_bits <= 320u ? 320u
         : candidate_bits <= 384u ? 384u
         : candidate_bits <= 512u ? 512u
         : candidate_bits <= 768u ? 768u
         : candidate_bits <= 1024u ? 1024u
         : candidate_bits <= 1280u ? 1280u
                                    : 0u;
}

constexpr std::uint32_t cgbn_precision_bits_for_shift(
    std::uint32_t shift) noexcept {
  return shift >= 14u && shift <= 1024u
             ? cgbn_precision_bits_for_candidate_bits(256u + shift)
             : 0u;
}

static_assert(cgbn_precision_bits_for_shift(14u) == 288u);
static_assert(cgbn_precision_bits_for_shift(32u) == 288u);
static_assert(cgbn_precision_bits_for_shift(33u) == 320u);
static_assert(cgbn_precision_bits_for_shift(64u) == 320u);
static_assert(cgbn_precision_bits_for_shift(65u) == 384u);
static_assert(cgbn_precision_bits_for_shift(128u) == 384u);
static_assert(cgbn_precision_bits_for_shift(129u) == 512u);
static_assert(cgbn_precision_bits_for_shift(256u) == 512u);
static_assert(cgbn_precision_bits_for_shift(257u) == 768u);
static_assert(cgbn_precision_bits_for_shift(512u) == 768u);
static_assert(cgbn_precision_bits_for_shift(513u) == 1024u);
static_assert(cgbn_precision_bits_for_shift(768u) == 1024u);
static_assert(cgbn_precision_bits_for_shift(769u) == 1280u);
static_assert(cgbn_precision_bits_for_shift(1024u) == 1280u);
static_assert(cgbn_precision_bits_for_shift(13u) == 0u);
static_assert(cgbn_precision_bits_for_shift(1025u) == 0u);
static_assert(cgbn_precision_bits_for_candidate_bits(0u) == 0u);
static_assert(cgbn_precision_bits_for_candidate_bits(269u) == 0u);
static_assert(cgbn_precision_bits_for_candidate_bits(270u) == 288u);

}  // namespace cuda
}  // namespace gapminer

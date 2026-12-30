// SPDX-License-Identifier: GPL-3.0-or-later
#ifndef GAPMINER_PACKED_CANDIDATE_SCAN_H
#define GAPMINER_PACKED_CANDIDATE_SCAN_H

#include <cstddef>
#include <cstdint>
#include <vector>

namespace gapcoin {
namespace combined_crt {

inline std::uint64_t odd_survivors_in_word(
    const std::uint64_t* composite, std::size_t word,
    std::size_t words, std::uint32_t sieve_size) {
  const std::uint64_t odd_positions = UINT64_C(0xAAAAAAAAAAAAAAAA);
  std::uint64_t survivors = ~composite[word] & odd_positions;
  if (word + 1u == words) {
    const unsigned valid_bits = sieve_size & 63u;
    if (valid_bits != 0u)
      survivors &= (UINT64_C(1) << valid_bits) - 1u;
  }
  return survivors;
}

inline unsigned portable_popcount64(std::uint64_t value) {
  value -= (value >> 1) & UINT64_C(0x5555555555555555);
  value = (value & UINT64_C(0x3333333333333333)) +
          ((value >> 2) & UINT64_C(0x3333333333333333));
  value = (value + (value >> 4)) &
          UINT64_C(0x0F0F0F0F0F0F0F0F);
  return static_cast<unsigned>(
      (value * UINT64_C(0x0101010101010101)) >> 56);
}

inline std::uint32_t count_odd_candidates_portable(
    const std::uint64_t* composite, std::uint32_t sieve_size) {
  const std::size_t words =
      (static_cast<std::size_t>(sieve_size) + 63u) / 64u;
  std::uint32_t count = 0;
  for (std::size_t word = 0; word < words; ++word)
    count += static_cast<std::uint32_t>(
        portable_popcount64(odd_survivors_in_word(
            composite, word, words, sieve_size)));
  return count;
}

#if defined(__GNUC__) && \
    (defined(__x86_64__) || defined(__i386__))
__attribute__((target("popcnt"), noinline))
inline std::uint32_t count_odd_candidates_popcnt(
    const std::uint64_t* composite, std::uint32_t sieve_size) {
  const std::size_t words =
      (static_cast<std::size_t>(sieve_size) + 63u) / 64u;
  std::uint32_t count = 0;
  for (std::size_t word = 0; word < words; ++word)
    count += static_cast<std::uint32_t>(
        __builtin_popcountll(odd_survivors_in_word(
            composite, word, words, sieve_size)));
  return count;
}
#endif

// Count odd survivors without allocating or materializing their offsets.
// The executable remains x86-64 portable and selects POPCNT at runtime.
inline std::uint32_t count_odd_candidates(
    const std::uint64_t* composite, std::uint32_t sieve_size) {
#if defined(__GNUC__) && \
    (defined(__x86_64__) || defined(__i386__))
  static const bool use_popcnt = []() {
    __builtin_cpu_init();
    return __builtin_cpu_supports("popcnt") != 0;
  }();
  if (use_popcnt)
    return count_odd_candidates_popcnt(composite, sieve_size);
#endif
  return count_odd_candidates_portable(composite, sieve_size);
}

// Count survivors in a CRT-wheel-compressed bitmap. Bit 0 is the first
// candidate offset; a set bit means that a later sieve prime removed it.
inline std::uint32_t count_compact_candidates(
    const std::uint64_t* composite,
    std::uint32_t candidate_count) {
  const std::size_t words =
      (static_cast<std::size_t>(candidate_count) + 63u) / 64u;
  std::uint32_t removed = 0u;
  for (std::size_t word = 0; word < words; ++word) {
    std::uint64_t bits = composite[word];
    if (word + 1u == words && (candidate_count & 63u) != 0u)
      bits &= (UINT64_C(1) << (candidate_count & 63u)) - 1u;
    removed += portable_popcount64(bits);
  }
  return candidate_count - removed;
}

// Append every odd, non-composite offset in ascending order. The packed input
// uses one bit per integer offset, where a set bit means composite.
inline void extract_odd_candidates(
    const std::uint64_t* composite, std::uint32_t sieve_size,
    std::vector<std::uint32_t>* candidates) {
  candidates->clear();
  const std::size_t words =
      (static_cast<std::size_t>(sieve_size) + 63u) / 64u;

  for (std::size_t word = 0; word < words; ++word) {
    std::uint64_t survivors =
        odd_survivors_in_word(composite, word, words, sieve_size);

    while (survivors != 0u) {
      const unsigned bit =
          static_cast<unsigned>(__builtin_ctzll(survivors));
      candidates->push_back(
          static_cast<std::uint32_t>(word * 64u + bit));
      survivors &= survivors - 1u;
    }
  }
}

}  // namespace combined_crt
}  // namespace gapcoin

#endif

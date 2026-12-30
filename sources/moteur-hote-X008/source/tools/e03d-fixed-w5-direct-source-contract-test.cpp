#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>

namespace {

constexpr std::uint32_t kWords = 24;
constexpr std::uint32_t kBits = kWords * 32;
constexpr std::uint32_t kWindowBits = 5;

std::uint32_t extract_bits(
    const std::array<std::uint32_t, kWords>& words,
    std::uint32_t bit,
    std::uint32_t width) {
  std::uint64_t value = 0;
  if (bit < kBits) {
    value = static_cast<std::uint64_t>(words[bit >> 5]) >> (bit & 31u);
    if ((bit & 31u) != 0u && (bit >> 5) + 1u < kWords) {
      value |= static_cast<std::uint64_t>(words[(bit >> 5) + 1u])
               << (32u - (bit & 31u));
    }
  }
  return static_cast<std::uint32_t>(value) & ((1u << width) - 1u);
}

bool verify_one(const std::array<std::uint32_t, kWords>& modulus) {
  // For odd n, e=(n-1)/2 is exactly n>>1, so e[j] == n[j+1].
  std::uint32_t current_word = modulus[23];
  std::uint32_t higher_word = 0u;
  std::uint32_t cached_word = 23u;
  std::uint32_t cooperative_extracts = 1u;

  std::int32_t position = 765;
  const std::uint32_t top = (current_word >> 30u) & 3u;
  if (top != extract_bits(modulus, 766u, kWindowBits))
    return false;

  while (position > 0) {
    position -= static_cast<std::int32_t>(kWindowBits);
    const std::uint32_t source = static_cast<std::uint32_t>(position) + 1u;
    const std::uint32_t word_index = source >> 5u;
    if (word_index != cached_word) {
      if (word_index + 1u != cached_word)
        return false;
      higher_word = current_word;
      current_word = modulus[word_index];
      cached_word = word_index;
      ++cooperative_extracts;
    }
    const std::uint32_t offset = source & 31u;
    const std::uint32_t direct =
        offset == 0u
            ? current_word
            : (current_word >> offset) |
                  (higher_word << (32u - offset));
    if ((direct & 31u) != extract_bits(modulus, source, kWindowBits))
      return false;
  }
  return cooperative_extracts == kWords && cached_word == 0u;
}

}  // namespace

int main() {
  constexpr std::uint32_t kTrials = 1000000u;
  std::mt19937_64 rng(0x9e3779b97f4a7c15ULL);
  std::array<std::uint32_t, kWords> modulus{};
  for (std::uint32_t trial = 0; trial < kTrials; ++trial) {
    for (auto& word : modulus)
      word = static_cast<std::uint32_t>(rng());
    modulus.front() |= 1u;
    modulus.back() |= 0x80000000u;
    if (!verify_one(modulus)) {
      std::cerr << "FIXED_W5_DIRECT_SOURCE_MISMATCH trial=" << trial << '\n';
      return EXIT_FAILURE;
    }
  }
  std::cout << "FIXED_W5_DIRECT_SOURCE_PASS trials=" << kTrials
            << " digits_per_trial=154 cooperative_extracts_per_trial=24\n";
  return EXIT_SUCCESS;
}

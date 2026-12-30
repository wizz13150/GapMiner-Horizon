#include "../src/gpu/cuda/BitmapFrontierActiveTail.cuh"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

namespace {

bool oracle_has_remaining(bool active,
                          bool selected,
                          uint32_t scan_word,
                          uint32_t pending_bits,
                          const std::vector<uint32_t> &composite,
                          uint32_t window_size) {
  if (!active || !selected)
    return false;
  if (pending_bits != 0u)
    return true;
  for (uint32_t bit = scan_word * 32u; bit < window_size; ++bit) {
    if ((composite[bit >> 5u] & (1u << (bit & 31u))) == 0u)
      return true;
  }
  return false;
}

void require(bool condition, const char *message) {
  if (!condition) {
    std::cerr << "FAIL " << message << '\n';
    std::exit(1);
  }
}

}  // namespace

int main() {
  using gapminer_cuda_detail::bitmap_frontier_row_has_remaining;

  std::array<uint32_t, 4> all_composite{
      0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu};
  require(!bitmap_frontier_row_has_remaining(
              true, true, 1u, 0u, all_composite.data(), 128u, 4u),
          "full wave followed by composite-only tail must terminate");
  all_composite[3] &= ~(1u << 17u);
  require(bitmap_frontier_row_has_remaining(
              true, true, 1u, 0u, all_composite.data(), 128u, 4u),
          "distant tail survivor must remain active");
  require(!bitmap_frontier_row_has_remaining(
              true, false, 0u, 1u, all_composite.data(), 128u, 4u),
          "unselected row must never count");
  require(!bitmap_frontier_row_has_remaining(
              false, true, 0u, 1u, all_composite.data(), 128u, 4u),
          "terminal row must never count");
  require(bitmap_frontier_row_has_remaining(
              true, true, 4u, 1u, all_composite.data(), 128u, 4u),
          "pending survivor must dominate an end cursor");

  std::mt19937_64 random(0x484f52495a4f4eull);
  uint64_t checked = 0u;
  for (uint32_t round = 0u; round < 200000u; ++round) {
    const uint32_t window_size = 1u + static_cast<uint32_t>(random() % 4096u);
    const uint32_t bitmap_words = (window_size + 31u) / 32u;
    std::vector<uint32_t> composite(bitmap_words);
    for (uint32_t &word : composite)
      word = static_cast<uint32_t>(random());
    const uint32_t scan_word =
        static_cast<uint32_t>(random() % (bitmap_words + 1u));
    const uint32_t pending_bits =
        (random() & 7u) == 0u ? static_cast<uint32_t>(random()) : 0u;
    const bool active = (random() & 1u) != 0u;
    const bool selected = (random() & 1u) != 0u;
    const bool expected = oracle_has_remaining(
        active,
        selected,
        scan_word,
        pending_bits,
        composite,
        window_size);
    const bool actual = bitmap_frontier_row_has_remaining(
        active,
        selected,
        scan_word,
        pending_bits,
        composite.data(),
        window_size,
        bitmap_words);
    require(actual == expected, "randomized tail decision mismatch");
    ++checked;
  }

  std::cout << "PASS bitmap-active-tail checks=" << checked + 5u << '\n';
  return 0;
}

#pragma once

#include <cstddef>
#include <cstdint>

namespace gapminer {
namespace gpu {
namespace cuda {

struct ExactFrontierRowClassification {
  std::uint64_t raw_positive_count = 0u;
  bool exact_nonempty = false;
};

/*
 * Enumerate the complete bounded base-2 bitmap for accounting, but invoke the
 * exact predicate only until one real positive is found.  In particular, a
 * row containing only base-2 pseudoprimes remains exact-empty.
 */
template <typename ExactPositivePredicate>
ExactFrontierRowClassification classify_exact_frontier_row(
    const std::uint32_t *bitmap,
    std::uint32_t bitmap_words,
    std::uint32_t window_size,
    ExactPositivePredicate exact_positive) {
  ExactFrontierRowClassification result;
  if (bitmap == nullptr)
    return result;
  for (std::uint32_t word_index = 0u;
       word_index < bitmap_words;
       ++word_index) {
    std::uint32_t word = bitmap[word_index];
    while (word != 0u) {
      std::uint32_t bit = 0u;
      std::uint32_t shifted = word;
      while ((shifted & 1u) == 0u) {
        shifted >>= 1u;
        ++bit;
      }
      const std::uint32_t offset = word_index * 32u + bit;
      if (offset >= window_size)
        break;
      ++result.raw_positive_count;
      if (!result.exact_nonempty)
        result.exact_nonempty = exact_positive(offset);
      word &= word - 1u;
    }
  }
  return result;
}

}  // namespace cuda
}  // namespace gpu
}  // namespace gapminer


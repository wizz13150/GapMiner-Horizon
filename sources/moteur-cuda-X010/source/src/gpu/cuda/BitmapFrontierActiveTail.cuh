#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define GAPMINER_BITMAP_HD __host__ __device__
#else
#define GAPMINER_BITMAP_HD
#endif

namespace gapminer_cuda_detail {

GAPMINER_BITMAP_HD inline bool bitmap_frontier_row_has_remaining(
    bool active,
    bool selected,
    uint32_t scan_word,
    uint32_t pending_bits,
    const uint32_t *composite_row,
    uint32_t window_size,
    uint32_t bitmap_words) {
  if (!active || !selected)
    return false;
  if (pending_bits != 0u)
    return true;
  for (uint32_t word = scan_word; word < bitmap_words; ++word) {
    uint32_t valid_mask = 0xffffffffu;
    if (word + 1u == bitmap_words && (window_size & 31u) != 0u)
      valid_mask = (1u << (window_size & 31u)) - 1u;
    if (((~composite_row[word]) & valid_mask) != 0u)
      return true;
  }
  return false;
}

#if defined(__CUDACC__)
__global__ void count_active_bitmap_frontier_rows(
    const uint8_t *active_rows,
    const uint8_t *selected_rows,
    const uint32_t *row_scan_words,
    const uint32_t *row_pending_bits,
    const uint32_t *composite_bitmaps,
    uint32_t row_count,
    uint32_t window_size,
    uint32_t bitmap_words,
    uint32_t *active_count) {
  const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= row_count)
    return;
  if (bitmap_frontier_row_has_remaining(
          active_rows[row] != 0u,
          selected_rows == nullptr || selected_rows[row] != 0u,
          row_scan_words[row],
          row_pending_bits[row],
          composite_bitmaps + static_cast<size_t>(row) * bitmap_words,
          window_size,
          bitmap_words))
    atomicAdd(active_count, 1u);
}
#endif

}  // namespace gapminer_cuda_detail

#undef GAPMINER_BITMAP_HD

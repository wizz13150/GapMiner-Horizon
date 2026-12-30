#ifndef GAPMINER_GPU_CERTIFIED_ENDPOINT_PAIR_CONTRACT_H
#define GAPMINER_GPU_CERTIFIED_ENDPOINT_PAIR_CONTRACT_H

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace gapminer {
namespace gpu {
namespace miner {

/*
 * A ChineseSet is an exact small-factor certificate: its reconstructed
 * candidate_offsets are precisely the positions not divided by any CRT
 * prime.  When that complete set contains two positions, every position
 * strictly between them has a proper small factor.  The two survivors can
 * therefore be screened in dependency order without scanning the interior.
 *
 * The historical ChineseSet normalizes its CRT offset to even.  Consequently
 * the useful odd endpoints are normally {1, gap + 1}, not {0, gap}; do not
 * bake either coordinate into the contract.
 */
struct CertifiedEndpointPairGeometry {
  std::uint32_t left_offset = 0u;
  std::uint32_t right_offset = 0u;
  std::uint32_t gap = 0u;
};

inline bool certified_endpoint_pair_geometry(
    const std::vector<std::uint32_t> &candidate_offsets,
    std::uint32_t interval_size,
    CertifiedEndpointPairGeometry *out) {
  if (out == nullptr)
    throw std::invalid_argument(
        "certified endpoint-pair geometry output is null");
  *out = CertifiedEndpointPairGeometry{};
  if (candidate_offsets.size() != 2u || interval_size == 0u)
    return false;
  const std::uint32_t left = candidate_offsets[0];
  const std::uint32_t right = candidate_offsets[1];
  if (left >= right || right >= interval_size)
    return false;
  const std::uint32_t gap = right - left;
  /* Every prime gap above two is even; this lane targets that domain only. */
  if (gap <= 2u || (gap & 1u) != 0u)
    return false;
  out->left_offset = left;
  out->right_offset = right;
  out->gap = gap;
  return true;
}

/*
 * Exact anchor-first schedule with an interior fallback.  Unlike the static
 * two-survivor certificate above, this geometry may retain interior CRT
 * survivors.  The executor must test the left endpoint first, reject the row
 * immediately when it is composite, and only after a positive left endpoint
 * exhaust every interior survivor before it may test/publish the right
 * endpoint.  Thus the geometry changes evaluation order, never the terminal
 * gap predicate.
 */
inline bool anchored_endpoint_fallback_geometry(
    const std::vector<std::uint32_t> &candidate_offsets,
    std::uint32_t interval_size,
    CertifiedEndpointPairGeometry *out) {
  if (out == nullptr)
    throw std::invalid_argument(
        "anchored endpoint-fallback geometry output is null");
  *out = CertifiedEndpointPairGeometry{};
  if (candidate_offsets.size() < 2u || interval_size == 0u)
    return false;
  const std::uint32_t left = candidate_offsets.front();
  const std::uint32_t right = candidate_offsets.back();
  if (left >= right || right >= interval_size)
    return false;
  const std::uint32_t gap = right - left;
  if (gap <= 2u || (gap & 1u) != 0u)
    return false;
  out->left_offset = left;
  out->right_offset = right;
  out->gap = gap;
  return true;
}

inline std::uint64_t certified_endpoint_pair_physical_tests(
    std::uint64_t rows,
    std::uint64_t left_positive_rows) {
  if (left_positive_rows > rows)
    throw std::invalid_argument(
        "left-positive endpoint rows exceed completed rows");
  if (left_positive_rows >
      (std::numeric_limits<std::uint64_t>::max)() - rows) {
    throw std::overflow_error(
        "certified endpoint-pair physical-test counter overflow");
  }
  return rows + left_positive_rows;
}

inline bool certified_endpoint_pair_target_eligible(
    std::uint32_t certified_gap,
    std::uint64_t target_size) {
  /* Match the historical/consensus even-gap boundary. */
  const std::uint64_t minimum_gap = target_size & ~UINT64_C(1);
  return minimum_gap > 1u &&
         minimum_gap <= static_cast<std::uint64_t>(certified_gap);
}

}  // namespace miner
}  // namespace gpu
}  // namespace gapminer

#endif

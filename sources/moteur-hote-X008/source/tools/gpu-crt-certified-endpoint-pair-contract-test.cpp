#include "../src/gpu/miner/CertifiedEndpointPairContract.h"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

std::vector<std::uint32_t> survivors(
    std::uint32_t interval_size,
    std::uint32_t crt_offset,
    const std::vector<std::uint32_t> &primes) {
  std::vector<std::uint32_t> result;
  for (std::uint32_t offset = 0u; offset < interval_size; ++offset) {
    bool composite = false;
    for (const std::uint32_t prime : primes) {
      if ((crt_offset + offset) % prime == 0u) {
        composite = true;
        break;
      }
    }
    if (!composite)
      result.push_back(offset);
  }
  return result;
}

}  // namespace

int main() {
  using gapminer::gpu::miner::CertifiedEndpointPairGeometry;
  using gapminer::gpu::miner::anchored_endpoint_fallback_geometry;
  using gapminer::gpu::miner::certified_endpoint_pair_geometry;
  using gapminer::gpu::miner::certified_endpoint_pair_physical_tests;
  using gapminer::gpu::miner::certified_endpoint_pair_target_eligible;

  /* P=2*3*5, even CRT origin 0: only 1 and 7 survive in [0,8). */
  const std::vector<std::uint32_t> exact =
      survivors(8u, 0u, std::vector<std::uint32_t>{2u, 3u, 5u});
  require(exact == (std::vector<std::uint32_t>{1u, 7u}),
          "small-factor certificate fixture changed");

  CertifiedEndpointPairGeometry geometry;
  require(certified_endpoint_pair_geometry(exact, 8u, &geometry),
          "exact two-survivor geometry was not recognized");
  require(geometry.left_offset == 1u && geometry.right_offset == 7u &&
              geometry.gap == 6u,
          "recognized endpoint geometry is wrong");

  require(!certified_endpoint_pair_geometry(
              std::vector<std::uint32_t>{1u, 5u, 7u}, 8u, &geometry),
          "an interior survivor was accepted as certified");
  require(anchored_endpoint_fallback_geometry(
              std::vector<std::uint32_t>{1u, 5u, 7u}, 8u, &geometry),
          "an exact anchor-first geometry with interior fallback was rejected");
  require(geometry.left_offset == 1u && geometry.right_offset == 7u &&
              geometry.gap == 6u,
          "recognized anchor-first endpoint geometry is wrong");
  require(!anchored_endpoint_fallback_geometry(
              std::vector<std::uint32_t>{1u, 6u}, 8u, &geometry),
          "an odd anchor-first endpoint distance was accepted");
  require(!anchored_endpoint_fallback_geometry(
              std::vector<std::uint32_t>{1u, 8u}, 8u, &geometry),
          "an out-of-range anchor-first endpoint was accepted");
  require(!certified_endpoint_pair_geometry(
              std::vector<std::uint32_t>{1u, 6u}, 8u, &geometry),
          "an odd endpoint distance was accepted");
  require(!certified_endpoint_pair_geometry(
              std::vector<std::uint32_t>{1u, 8u}, 8u, &geometry),
          "an out-of-range endpoint was accepted");

  require(certified_endpoint_pair_physical_tests(4096u, 0u) == 4096u,
          "all-left-negative schedule moved or duplicated work");
  require(certified_endpoint_pair_physical_tests(4096u, 137u) == 4233u,
          "conditional right-test accounting is wrong");
  require(certified_endpoint_pair_physical_tests(4096u, 4096u) == 8192u,
          "two-test worst-case bound is wrong");
  bool rejected = false;
  try {
    (void)certified_endpoint_pair_physical_tests(7u, 8u);
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  require(rejected, "impossible left-positive count was accepted");

  require(certified_endpoint_pair_target_eligible(6u, 6u),
          "equal even target should be eligible");
  require(certified_endpoint_pair_target_eligible(6u, 7u),
          "odd target must use the historical even boundary");
  require(!certified_endpoint_pair_target_eligible(6u, 8u),
          "undersized certificate was accepted for target");

  std::cout << "gpu-crt-certified-endpoint-pair-contract: PASS\n";
  return 0;
}

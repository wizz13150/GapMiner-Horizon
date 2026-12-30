#include "../src/gpu/cuda/BitmapFrontierActiveTail.cuh"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void check_cuda(cudaError_t result, const char *operation) {
  if (result != cudaSuccess)
    throw std::runtime_error(
        std::string(operation) + ": " + cudaGetErrorString(result));
}

template <typename T, std::size_t N>
T *copy_to_device(const std::array<T, N> &host) {
  T *device = nullptr;
  check_cuda(cudaMalloc(reinterpret_cast<void **>(&device), sizeof(host)),
             "cudaMalloc");
  check_cuda(cudaMemcpy(
                 device, host.data(), sizeof(host), cudaMemcpyHostToDevice),
             "cudaMemcpy H2D");
  return device;
}

}  // namespace

int main() {
  try {
    constexpr uint32_t kRows = 5u;
    constexpr uint32_t kWords = 4u;
    constexpr uint32_t kWindow = 127u;
    const std::array<uint8_t, kRows> active{1u, 1u, 1u, 0u, 1u};
    const std::array<uint8_t, kRows> selected{1u, 1u, 1u, 1u, 0u};
    const std::array<uint32_t, kRows> scan{1u, 1u, 4u, 0u, 0u};
    const std::array<uint32_t, kRows> pending{0u, 0u, 1u, 1u, 1u};
    std::array<uint32_t, kRows * kWords> composite{};
    composite.fill(0xffffffffu);
    composite[1u * kWords + 3u] &= ~(1u << 17u);

    uint8_t *device_active = copy_to_device(active);
    uint8_t *device_selected = copy_to_device(selected);
    uint32_t *device_scan = copy_to_device(scan);
    uint32_t *device_pending = copy_to_device(pending);
    uint32_t *device_composite = copy_to_device(composite);
    uint32_t *device_count = nullptr;
    check_cuda(cudaMalloc(
                   reinterpret_cast<void **>(&device_count), sizeof(uint32_t)),
               "cudaMalloc count");
    check_cuda(cudaMemset(device_count, 0, sizeof(uint32_t)),
               "cudaMemset count");

    gapminer_cuda_detail::count_active_bitmap_frontier_rows<<<1u, 32u>>>(
        device_active,
        device_selected,
        device_scan,
        device_pending,
        device_composite,
        kRows,
        kWindow,
        kWords,
        device_count);
    check_cuda(cudaGetLastError(), "count kernel launch");
    uint32_t count = 0u;
    check_cuda(cudaMemcpy(
                   &count,
                   device_count,
                   sizeof(uint32_t),
                   cudaMemcpyDeviceToHost),
               "cudaMemcpy D2H");

    cudaFree(device_count);
    cudaFree(device_composite);
    cudaFree(device_pending);
    cudaFree(device_scan);
    cudaFree(device_selected);
    cudaFree(device_active);

    if (count != 2u) {
      std::cerr << "FAIL active_count=" << count << " expected=2\n";
      return EXIT_FAILURE;
    }
    std::cout << "PASS cuda-bitmap-active-tail active_count=" << count
              << " expected=2\n";
    return EXIT_SUCCESS;
  } catch (const std::exception &error) {
    std::cerr << "FAIL " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}

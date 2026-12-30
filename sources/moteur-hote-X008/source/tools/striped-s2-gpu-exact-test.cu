#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include <gmp.h>
#include <cgbn/cgbn.h>

#include "StripedMontgomerySquareS2.cuh"

namespace {

constexpr uint32_t kBits = 768u;
constexpr uint32_t kTpi = 4u;
constexpr uint32_t kWords = kBits / 32u;
constexpr uint32_t kThreads = 128u;
using context = cgbn_context_t<kTpi>;
using env = cgbn_env_t<context, kBits>;
using bn = typename env::cgbn_t;
using mem = cgbn_mem_t<kBits>;

void check_cuda(cudaError_t status, const char *what) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(status));
    std::exit(2);
  }
}

__global__ void compare_squares(
    const mem *values,
    const mem *moduli,
    mem *striped,
    mem *canonical,
    uint32_t count) {
  const uint32_t global_thread = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t instance = global_thread / kTpi;
  if (instance >= count) return;
  context cgbn_context(cgbn_no_checks, nullptr, instance);
  env cgbn_env(cgbn_context);
  bn value;
  bn modulus;
  bn actual;
  bn expected;
  cgbn_load(cgbn_env, value, const_cast<mem *>(values + instance));
  cgbn_load(cgbn_env, modulus, const_cast<mem *>(moduli + instance));
  cgbn_set(cgbn_env, actual, value);
  cgbn_set(cgbn_env, expected, value);
  const uint32_t inverse = -cgbn_binary_inverse_ui32(
      cgbn_env, cgbn_get_ui32(cgbn_env, modulus));
#if defined(__CUDA_ARCH__)
  square_reduce_striped_cios_768_tpi4(
      cgbn_env, actual, modulus, inverse);
#endif
  cgbn_mont_sqr(
      cgbn_env, expected, expected, modulus, inverse);
  cgbn_store(cgbn_env, striped + instance, actual);
  cgbn_store(cgbn_env, canonical + instance, expected);
}

bool greater_or_equal(const mem &left, const mem &right) {
  for (int32_t word = static_cast<int32_t>(kWords) - 1; word >= 0; --word) {
    if (left._limbs[word] != right._limbs[word])
      return left._limbs[word] > right._limbs[word];
  }
  return true;
}

void subtract(mem &left, const mem &right) {
  uint64_t borrow = 0u;
  for (uint32_t word = 0; word < kWords; ++word) {
    const uint64_t remove = static_cast<uint64_t>(right._limbs[word]) + borrow;
    const uint64_t digit = left._limbs[word];
    left._limbs[word] = static_cast<uint32_t>(digit - remove);
    borrow = digit < remove;
  }
}

void print_number(const char *name, const mem &value) {
  std::printf("%s=0x", name);
  for (int32_t word = static_cast<int32_t>(kWords) - 1; word >= 0; --word)
    std::printf("%08x", value._limbs[word]);
  std::printf("\n");
}

}  // namespace

int main(int argc, char **argv) {
  const uint32_t count = argc > 1
      ? static_cast<uint32_t>(std::strtoul(argv[1], nullptr, 10))
      : 4096u;
  std::vector<mem> values(count);
  std::vector<mem> moduli(count);
  std::vector<mem> striped(count);
  std::vector<mem> canonical(count);
  std::mt19937_64 rng(0x5354524950454432ull);
  for (uint32_t instance = 0; instance < count; ++instance) {
    for (uint32_t word = 0; word < kWords; ++word) {
      moduli[instance]._limbs[word] = static_cast<uint32_t>(rng());
      values[instance]._limbs[word] = static_cast<uint32_t>(rng());
    }
    moduli[instance]._limbs[0] |= 1u;
    moduli[instance]._limbs[kWords - 1u] |= 0x80000000u;
    if (greater_or_equal(values[instance], moduli[instance]))
      subtract(values[instance], moduli[instance]);
  }

  mem *device_values = nullptr;
  mem *device_moduli = nullptr;
  mem *device_striped = nullptr;
  mem *device_canonical = nullptr;
  const size_t bytes = static_cast<size_t>(count) * sizeof(mem);
  check_cuda(cudaMalloc(&device_values, bytes), "cudaMalloc values");
  check_cuda(cudaMalloc(&device_moduli, bytes), "cudaMalloc moduli");
  check_cuda(cudaMalloc(&device_striped, bytes), "cudaMalloc striped");
  check_cuda(cudaMalloc(&device_canonical, bytes), "cudaMalloc canonical");
  check_cuda(cudaMemcpy(device_values, values.data(), bytes,
                        cudaMemcpyHostToDevice), "copy values");
  check_cuda(cudaMemcpy(device_moduli, moduli.data(), bytes,
                        cudaMemcpyHostToDevice), "copy moduli");
  const uint32_t instances_per_block = kThreads / kTpi;
  compare_squares<<<(count + instances_per_block - 1u) / instances_per_block,
                    kThreads>>>(device_values, device_moduli, device_striped,
                                device_canonical, count);
  check_cuda(cudaGetLastError(), "launch");
  check_cuda(cudaDeviceSynchronize(), "synchronize");
  check_cuda(cudaMemcpy(striped.data(), device_striped, bytes,
                        cudaMemcpyDeviceToHost), "copy striped");
  check_cuda(cudaMemcpy(canonical.data(), device_canonical, bytes,
                        cudaMemcpyDeviceToHost), "copy canonical");

  uint32_t mismatches = 0u;
  for (uint32_t instance = 0; instance < count; ++instance) {
    if (greater_or_equal(canonical[instance], moduli[instance]))
      subtract(canonical[instance], moduli[instance]);
    bool equal = true;
    for (uint32_t word = 0; word < kWords; ++word)
      equal = equal && striped[instance]._limbs[word] ==
                           canonical[instance]._limbs[word];
    if (!equal) {
      if (mismatches == 0u) {
        std::printf("FIRST_MISMATCH instance=%u\n", instance);
        print_number("value", values[instance]);
        print_number("modulus", moduli[instance]);
        print_number("striped", striped[instance]);
        print_number("canonical", canonical[instance]);
      }
      ++mismatches;
    }
  }
  std::printf("RESULT cases=%u mismatches=%u\n", count, mismatches);
  cudaFree(device_canonical);
  cudaFree(device_striped);
  cudaFree(device_moduli);
  cudaFree(device_values);
  return mismatches == 0u ? 0 : 1;
}

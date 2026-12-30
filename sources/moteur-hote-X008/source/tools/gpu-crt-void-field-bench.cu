#include "../src/gpu/cuda/CudaVoidField.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr std::uint32_t kCrtPrimeCount = 74u;
constexpr std::uint32_t kWindowSize = 11319u;
constexpr std::uint32_t kExpectedCandidateCount = 761u;
constexpr const char *kCrtOffset =
    "1875887105388069727102807378323960833605233627723301608833057066344822268455813619811410296880504231616067621752626649177623607359432552257732935422260";

#define CUDA_CHECK(call)                                                     \
  do {                                                                       \
    const cudaError_t cuda_status_ = (call);                                  \
    if (cuda_status_ != cudaSuccess) {                                        \
      throw std::runtime_error(std::string(#call) + ": " +                  \
                               cudaGetErrorString(cuda_status_));             \
    }                                                                        \
  } while (false)

std::vector<std::uint32_t> first_primes(std::uint32_t count) {
  if (count < 2u)
    throw std::invalid_argument("prime count is too small");
  double n = static_cast<double>(count);
  std::uint32_t limit = count < 6u
                            ? 16u
                            : static_cast<std::uint32_t>(
                                  n * (std::log(n) + std::log(std::log(n))) +
                                  64.0);
  while (true) {
    std::vector<std::uint8_t> composite(
        static_cast<std::size_t>(limit) + 1u, 0u);
    for (std::uint32_t p = 2u;
         static_cast<std::uint64_t>(p) * p <= limit;
         ++p) {
      if (composite[p] != 0u)
        continue;
      for (std::uint64_t multiple =
               static_cast<std::uint64_t>(p) * p;
           multiple <= limit;
           multiple += p) {
        composite[static_cast<std::size_t>(multiple)] = 1u;
      }
    }
    std::vector<std::uint32_t> result;
    result.reserve(count);
    for (std::uint32_t value = 2u;
         value <= limit && result.size() < count;
         ++value) {
      if (composite[value] == 0u)
        result.push_back(value);
    }
    if (result.size() == count)
      return result;
    if (limit > std::numeric_limits<std::uint32_t>::max() / 2u)
      throw std::runtime_error("prime table limit overflow");
    limit *= 2u;
  }
}

std::uint32_t decimal_mod(const char *decimal, std::uint32_t modulus) {
  std::uint64_t value = 0u;
  for (const char *cursor = decimal; *cursor != '\0'; ++cursor) {
    if (*cursor < '0' || *cursor > '9')
      throw std::runtime_error("non-decimal CRT offset");
    value = (value * 10u + static_cast<unsigned>(*cursor - '0')) % modulus;
  }
  return static_cast<std::uint32_t>(value);
}

std::uint32_t inverse_mod_prime(std::uint32_t value,
                                std::uint32_t prime) {
  std::int64_t t = 0;
  std::int64_t next_t = 1;
  std::int64_t r = prime;
  std::int64_t next_r = value;
  while (next_r != 0) {
    const std::int64_t quotient = r / next_r;
    const std::int64_t old_t = t;
    t = next_t;
    next_t = old_t - quotient * next_t;
    const std::int64_t old_r = r;
    r = next_r;
    next_r = old_r - quotient * next_r;
  }
  if (r != 1)
    throw std::runtime_error("CRT step has no modular inverse");
  t %= static_cast<std::int64_t>(prime);
  if (t < 0)
    t += static_cast<std::int64_t>(prime);
  return static_cast<std::uint32_t>(t);
}

std::uint64_t splitmix64(std::uint64_t value) {
  value += UINT64_C(0x9e3779b97f4a7c15);
  value = (value ^ (value >> 30u)) * UINT64_C(0xbf58476d1ce4e5b9);
  value = (value ^ (value >> 27u)) * UINT64_C(0x94d049bb133111eb);
  return value ^ (value >> 31u);
}

struct Domain {
  std::vector<std::uint32_t> primes;
  std::vector<std::uint32_t> base_residues;
  std::vector<std::uint32_t> inverse_steps;
  std::vector<std::uint32_t> offsets;
};

Domain build_domain(std::uint32_t prime_count) {
  Domain domain;
  domain.primes = first_primes(prime_count);
  std::vector<std::uint32_t> crt_residues(kCrtPrimeCount);
  for (std::uint32_t index = 0u; index < kCrtPrimeCount; ++index) {
    crt_residues[index] = decimal_mod(kCrtOffset, domain.primes[index]);
  }
  for (std::uint32_t offset = 0u; offset < kWindowSize; ++offset) {
    bool admissible = true;
    for (std::uint32_t index = 0u; index < kCrtPrimeCount; ++index) {
      const std::uint32_t prime = domain.primes[index];
      if ((crt_residues[index] + offset % prime) % prime == 0u) {
        admissible = false;
        break;
      }
    }
    if (admissible)
      domain.offsets.push_back(offset);
  }
  if (domain.offsets.size() != kExpectedCandidateCount) {
    throw std::runtime_error(
        "M22 sparse-domain candidate count mismatch: expected " +
        std::to_string(kExpectedCandidateCount) + ", got " +
        std::to_string(domain.offsets.size()));
  }

  domain.base_residues.resize(prime_count, 0u);
  domain.inverse_steps.resize(prime_count, 0u);
  for (std::uint32_t index = kCrtPrimeCount;
       index < prime_count;
       ++index) {
    const std::uint32_t prime = domain.primes[index];
    std::uint64_t step = 1u;
    for (std::uint32_t crt = 0u; crt < kCrtPrimeCount; ++crt) {
      step = (step * domain.primes[crt]) % prime;
    }
    const std::uint32_t step_residue = static_cast<std::uint32_t>(step);
    domain.inverse_steps[index] =
        inverse_mod_prime(step_residue, prime);
    domain.base_residues[index] = static_cast<std::uint32_t>(
        splitmix64(UINT64_C(0x4750435254564f49) + index) % prime);
  }
  return domain;
}

void cpu_mark_reference(const Domain &domain,
                        std::uint32_t prime_count,
                        std::uint32_t row_count,
                        std::vector<std::uint32_t> *field) {
  const std::uint32_t words =
      (static_cast<std::uint32_t>(domain.offsets.size()) + 31u) / 32u;
  field->assign(static_cast<std::size_t>(row_count) * words, 0u);
  for (std::uint32_t index = kCrtPrimeCount;
       index < prime_count;
       ++index) {
    const std::uint32_t prime = domain.primes[index];
    const std::uint32_t base = domain.base_residues[index];
    const std::uint32_t inverse = domain.inverse_steps[index];
    for (std::uint32_t rank = 0u;
         rank < domain.offsets.size();
         ++rank) {
      const std::uint32_t residue = static_cast<std::uint32_t>(
          (static_cast<std::uint64_t>(base) + domain.offsets[rank]) %
          prime);
      const std::uint32_t target = residue == 0u ? 0u : prime - residue;
      std::uint64_t row =
          (static_cast<std::uint64_t>(target) * inverse) % prime;
      for (; row < row_count; row += prime) {
        (*field)[static_cast<std::size_t>(row) * words + (rank >> 5u)] |=
            1u << (rank & 31u);
      }
    }
  }
}

struct DeviceDomain {
  std::uint32_t *primes = nullptr;
  std::uint32_t *base_residues = nullptr;
  std::uint32_t *inverse_steps = nullptr;
  std::uint32_t *offsets = nullptr;

  DeviceDomain() = default;
  DeviceDomain(const DeviceDomain &) = delete;
  DeviceDomain &operator=(const DeviceDomain &) = delete;

  DeviceDomain(DeviceDomain &&other) noexcept
      : primes(other.primes),
        base_residues(other.base_residues),
        inverse_steps(other.inverse_steps),
        offsets(other.offsets) {
    other.primes = nullptr;
    other.base_residues = nullptr;
    other.inverse_steps = nullptr;
    other.offsets = nullptr;
  }

  DeviceDomain &operator=(DeviceDomain &&other) noexcept {
    if (this == &other)
      return *this;
    cudaFree(offsets);
    cudaFree(inverse_steps);
    cudaFree(base_residues);
    cudaFree(primes);
    primes = other.primes;
    base_residues = other.base_residues;
    inverse_steps = other.inverse_steps;
    offsets = other.offsets;
    other.primes = nullptr;
    other.base_residues = nullptr;
    other.inverse_steps = nullptr;
    other.offsets = nullptr;
    return *this;
  }

  ~DeviceDomain() {
    cudaFree(offsets);
    cudaFree(inverse_steps);
    cudaFree(base_residues);
    cudaFree(primes);
  }
};

DeviceDomain upload_domain(const Domain &domain) {
  DeviceDomain device;
  const std::size_t prime_bytes =
      domain.primes.size() * sizeof(std::uint32_t);
  const std::size_t offset_bytes =
      domain.offsets.size() * sizeof(std::uint32_t);
  CUDA_CHECK(cudaMalloc(&device.primes, prime_bytes));
  CUDA_CHECK(cudaMalloc(&device.base_residues, prime_bytes));
  CUDA_CHECK(cudaMalloc(&device.inverse_steps, prime_bytes));
  CUDA_CHECK(cudaMalloc(&device.offsets, offset_bytes));
  CUDA_CHECK(cudaMemcpy(device.primes, domain.primes.data(), prime_bytes,
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(device.base_residues, domain.base_residues.data(),
                        prime_bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(device.inverse_steps, domain.inverse_steps.data(),
                        prime_bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(device.offsets, domain.offsets.data(), offset_bytes,
                        cudaMemcpyHostToDevice));
  return device;
}

struct RunResult {
  float clear_ms = 0.0f;
  float mark_ms = 0.0f;
  float count_ms = 0.0f;
  unsigned long long unresolved = 0u;
  std::vector<std::uint32_t> field;
};

RunResult run_gpu(const Domain &domain,
                  const DeviceDomain &device,
                  std::uint32_t prime_count,
                  std::uint32_t row_count,
                  bool copy_field) {
  using gapminer::cuda::void_field::count_unresolved_cells;
  using gapminer::cuda::void_field::mark_inverse_projected_factors;
  const std::uint32_t candidate_count =
      static_cast<std::uint32_t>(domain.offsets.size());
  const std::uint32_t words = (candidate_count + 31u) / 32u;
  const std::size_t field_words =
      static_cast<std::size_t>(row_count) * words;
  const std::size_t field_bytes = field_words * sizeof(std::uint32_t);
  std::uint32_t *field = nullptr;
  unsigned long long *unresolved = nullptr;
  cudaEvent_t start = nullptr;
  cudaEvent_t after_clear = nullptr;
  cudaEvent_t after_mark = nullptr;
  cudaEvent_t after_count = nullptr;
  CUDA_CHECK(cudaMalloc(&field, field_bytes));
  CUDA_CHECK(cudaMalloc(&unresolved, sizeof(*unresolved)));
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&after_clear));
  CUDA_CHECK(cudaEventCreate(&after_mark));
  CUDA_CHECK(cudaEventCreate(&after_count));

  RunResult result;
  try {
    CUDA_CHECK(cudaEventRecord(start));
    CUDA_CHECK(cudaMemset(field, 0, field_bytes));
    CUDA_CHECK(cudaMemset(unresolved, 0, sizeof(*unresolved)));
    CUDA_CHECK(cudaEventRecord(after_clear));
    constexpr std::uint32_t threads = 256u;
    constexpr std::uint32_t warps_per_block = threads / 32u;
    const std::uint32_t post_crt_primes = prime_count - kCrtPrimeCount;
    const std::uint32_t blocks =
        (post_crt_primes + warps_per_block - 1u) / warps_per_block;
    mark_inverse_projected_factors<<<blocks, threads>>>(
        device.primes,
        device.base_residues,
        device.inverse_steps,
        kCrtPrimeCount,
        prime_count,
        device.offsets,
        candidate_count,
        row_count,
        words,
        field);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(after_mark));
    count_unresolved_cells<<<(row_count + 255u) / 256u, 256u>>>(
        field, row_count, candidate_count, words, unresolved);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(after_count));
    CUDA_CHECK(cudaEventSynchronize(after_count));
    CUDA_CHECK(cudaEventElapsedTime(&result.clear_ms, start, after_clear));
    CUDA_CHECK(cudaEventElapsedTime(&result.mark_ms, after_clear, after_mark));
    CUDA_CHECK(cudaEventElapsedTime(&result.count_ms, after_mark, after_count));
    CUDA_CHECK(cudaMemcpy(&result.unresolved, unresolved, sizeof(*unresolved),
                          cudaMemcpyDeviceToHost));
    if (copy_field) {
      result.field.resize(field_words);
      CUDA_CHECK(cudaMemcpy(result.field.data(), field, field_bytes,
                            cudaMemcpyDeviceToHost));
    }
  } catch (...) {
    cudaEventDestroy(after_count);
    cudaEventDestroy(after_mark);
    cudaEventDestroy(after_clear);
    cudaEventDestroy(start);
    cudaFree(unresolved);
    cudaFree(field);
    throw;
  }
  cudaEventDestroy(after_count);
  cudaEventDestroy(after_mark);
  cudaEventDestroy(after_clear);
  cudaEventDestroy(start);
  cudaFree(unresolved);
  cudaFree(field);
  return result;
}

std::uint32_t parse_u32(const char *text, const char *name) {
  const unsigned long long value = std::stoull(text);
  if (value == 0u || value > std::numeric_limits<std::uint32_t>::max())
    throw std::invalid_argument(std::string(name) + " is out of range");
  return static_cast<std::uint32_t>(value);
}

std::uint32_t host_popcount(std::uint32_t value) {
  value = value - ((value >> 1u) & UINT32_C(0x55555555));
  value = (value & UINT32_C(0x33333333)) +
          ((value >> 2u) & UINT32_C(0x33333333));
  value = (value + (value >> 4u)) & UINT32_C(0x0f0f0f0f);
  value += value >> 8u;
  value += value >> 16u;
  return value & 0x3fu;
}

std::vector<std::uint32_t> unresolved_by_row(
    const RunResult &run,
    std::uint32_t row_count,
    std::uint32_t candidate_count) {
  const std::uint32_t words = (candidate_count + 31u) / 32u;
  if (run.field.size() != static_cast<std::size_t>(row_count) * words)
    throw std::runtime_error("scarcity field size mismatch");
  std::vector<std::uint32_t> counts(row_count, 0u);
  unsigned long long conserved = 0u;
  for (std::uint32_t row = 0u; row < row_count; ++row) {
    std::uint32_t covered = 0u;
    for (std::uint32_t word = 0u; word < words; ++word) {
      std::uint32_t bits = run.field[
          static_cast<std::size_t>(row) * words + word];
      if (word + 1u == words && (candidate_count & 31u) != 0u)
        bits &= (UINT32_C(1) << (candidate_count & 31u)) - 1u;
      covered += host_popcount(bits);
    }
    if (covered > candidate_count)
      throw std::runtime_error("scarcity covered-count overflow");
    counts[row] = candidate_count - covered;
    conserved += counts[row];
  }
  if (conserved != run.unresolved)
    throw std::runtime_error("scarcity survivor conservation mismatch");
  return counts;
}

}  // namespace

int main(int argc, char **argv) {
  try {
    const std::uint32_t row_count =
        argc > 1 ? parse_u32(argv[1], "row count") : (1u << 20u);
    const std::uint32_t prime_count =
        argc > 2 ? parse_u32(argv[2], "prime count") : 1000000u;
    const bool scarcity_only = argc > 3 &&
        std::string(argv[3]) == "scarcity";
    if (argc > 3 && !scarcity_only)
      throw std::invalid_argument("third argument must be scarcity");
    if (prime_count <= kCrtPrimeCount)
      throw std::invalid_argument("prime count must exceed CRT prime count");

    cudaDeviceProp properties{};
    int device_index = 0;
    CUDA_CHECK(cudaGetDevice(&device_index));
    CUDA_CHECK(cudaGetDeviceProperties(&properties, device_index));

    const auto build_started = std::chrono::steady_clock::now();
    Domain domain = build_domain(prime_count);
    const double build_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - build_started).count();
    DeviceDomain device = upload_domain(domain);

    const std::uint32_t exact_rows = std::min<std::uint32_t>(4096u, row_count);
    const std::uint32_t exact_primes =
        std::min<std::uint32_t>(20000u, prime_count);
    if (!scarcity_only) {
      std::vector<std::uint32_t> expected;
      cpu_mark_reference(domain, exact_primes, exact_rows, &expected);
      const RunResult exact =
          run_gpu(domain, device, exact_primes, exact_rows, true);
      if (exact.field != expected) {
        std::size_t mismatch = 0u;
        while (mismatch < expected.size() &&
               exact.field[mismatch] == expected[mismatch]) {
          ++mismatch;
        }
        throw std::runtime_error(
            "exact field mismatch at word " + std::to_string(mismatch));
      }
    }

    /* Warm once so JIT/context creation is excluded from the measured run. */
    (void)run_gpu(domain, device, prime_count,
                  std::min<std::uint32_t>(row_count, 8192u), false);
    const RunResult measured =
        run_gpu(domain, device, prime_count, row_count, scarcity_only);

    const std::uint32_t words =
        (static_cast<std::uint32_t>(domain.offsets.size()) + 31u) / 32u;
    const double field_mib =
        static_cast<double>(row_count) * words * sizeof(std::uint32_t) /
        (1024.0 * 1024.0);
    const double mark_seconds = measured.mark_ms / 1000.0;
    const double rows_per_second = row_count / mark_seconds;
    const double unresolved_per_row =
        static_cast<double>(measured.unresolved) / row_count;
    const unsigned long long total_cells =
        static_cast<unsigned long long>(row_count) * domain.offsets.size();
    const double certified_percent =
        100.0 * static_cast<double>(total_cells - measured.unresolved) /
        static_cast<double>(total_cells);

    std::cout << std::fixed << std::setprecision(3);
    if (!scarcity_only) {
      std::cout << "VOID_FIELD_EXACT_PASS"
                << " device=\"" << properties.name << "\""
                << " rows=" << exact_rows
                << " primes=" << exact_primes
                << " candidates=" << domain.offsets.size() << '\n';
    }
    std::cout << "VOID_FIELD_PERF"
              << " rows=" << row_count
              << " primes=" << prime_count
              << " candidates=" << domain.offsets.size()
              << " field_mib=" << field_mib
              << " host_domain_build_s=" << build_seconds
              << " clear_ms=" << measured.clear_ms
              << " mark_ms=" << measured.mark_ms
              << " count_ms=" << measured.count_ms
              << " rows_s=" << rows_per_second
              << " unresolved_total=" << measured.unresolved
              << " unresolved_per_row=" << unresolved_per_row
              << " factor_certified_percent=" << certified_percent
              << '\n';
    if (scarcity_only) {
      std::vector<std::uint32_t> counts = unresolved_by_row(
          measured, row_count,
          static_cast<std::uint32_t>(domain.offsets.size()));
      std::sort(counts.begin(), counts.end());
      std::cout << "VOID_FIELD_SCARCITY_PASS"
                << " conservation=1";
      for (const std::uint32_t factor :
           {1u, 2u, 4u, 8u, 16u, 32u, 64u}) {
        const std::size_t selected = std::max<std::size_t>(
            1u, counts.size() / factor);
        unsigned long long sum = 0u;
        for (std::size_t index = 0u; index < selected; ++index)
          sum += counts[index];
        const double mean = static_cast<double>(sum) / selected;
        std::cout << " f" << factor << "_rows=" << selected
                  << " f" << factor << "_mean=" << mean
                  << " f" << factor << "_max=" << counts[selected - 1u];
      }
      std::cout << '\n';
    }
    return EXIT_SUCCESS;
  } catch (const std::exception &exception) {
    std::cerr << "VOID_FIELD_FAIL: " << exception.what() << '\n';
    return EXIT_FAILURE;
  }
}

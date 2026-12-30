// SPDX-License-Identifier: GPL-3.0-or-later
// Exact CUDA falsifier for the D23l prime-major CRT scale lattice.
// Component evidence only: no miner, gap-yield, or Horizon claim.

#include <cuda_runtime.h>
#include <gmp.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

#define CUDA_CHECK(call)                                                     \
  do {                                                                       \
    const cudaError_t cuda_status = (call);                                   \
    if (cuda_status != cudaSuccess)                                           \
      throw std::runtime_error(std::string(#call) + ": " +                  \
                               cudaGetErrorString(cuda_status));              \
  } while (false)

constexpr std::uint32_t kHashWords = 8u;
constexpr std::uint32_t kMaximumBaseWords = 40u;

struct Pattern {
  std::string path;
  std::uint32_t n_primes = 0u;
  mpz_t offset;
  Pattern() { mpz_init(offset); }
  ~Pattern() { mpz_clear(offset); }
  Pattern(const Pattern&) = delete;
  Pattern& operator=(const Pattern&) = delete;
  Pattern(Pattern&& other) noexcept
      : path(std::move(other.path)), n_primes(other.n_primes) {
    mpz_init(offset);
    mpz_swap(offset, other.offset);
  }
};

struct Lane {
  std::size_t pattern;
  std::uint32_t shift;
  std::uint32_t word_count;
};

void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

std::string trim(std::string value) {
  const auto first = value.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) return {};
  const auto last = value.find_last_not_of(" \t\r\n");
  return value.substr(first, last - first + 1u);
}

Pattern read_pattern(const std::string& path) {
  std::ifstream stream(path);
  require(stream.good(), "cannot open CRT pattern: " + path);
  Pattern pattern;
  pattern.path = path;
  bool have_primes = false;
  bool have_offset = false;
  std::string line;
  while (std::getline(stream, line)) {
    const auto separator = line.find(':');
    if (separator == std::string::npos) continue;
    const std::string key = trim(line.substr(0u, separator));
    const std::string value = trim(line.substr(separator + 1u));
    if (key == "n_primes") {
      pattern.n_primes = static_cast<std::uint32_t>(std::stoul(value));
      have_primes = true;
    } else if (key == "offset") {
      require(mpz_set_str(pattern.offset, value.c_str(), 10) == 0,
              "invalid CRT offset: " + path);
      have_offset = true;
    }
  }
  require(have_primes && have_offset, "incomplete CRT pattern: " + path);
  return pattern;
}

std::vector<std::uint32_t> first_primes(std::uint32_t count) {
  std::uint64_t bound = 16u;
  if (count >= 6u) {
    const double n = static_cast<double>(count);
    bound = static_cast<std::uint64_t>(
        n * (std::log(n) + std::log(std::log(n))) + 64.0);
  }
  for (;;) {
    std::vector<bool> composite(static_cast<std::size_t>(bound + 1u), false);
    for (std::uint64_t p = 2u; p * p <= bound; ++p) {
      if (composite[p]) continue;
      for (std::uint64_t multiple = p * p; multiple <= bound;
           multiple += p) composite[multiple] = true;
    }
    std::vector<std::uint32_t> primes;
    primes.reserve(count);
    for (std::uint64_t value = 2u; value <= bound && primes.size() < count;
         ++value) {
      if (!composite[value]) primes.push_back(static_cast<std::uint32_t>(value));
    }
    if (primes.size() == count) return primes;
    bound *= 2u;
  }
}

std::uint32_t pow_mod(std::uint32_t base,
                      std::uint32_t exponent,
                      std::uint32_t modulus) {
  std::uint64_t result = 1u;
  std::uint64_t factor = base % modulus;
  while (exponent != 0u) {
    if ((exponent & 1u) != 0u) result = result * factor % modulus;
    factor = factor * factor % modulus;
    exponent >>= 1u;
  }
  return static_cast<std::uint32_t>(result);
}

void make_work_hash(mpz_t output, std::uint32_t work_index) {
  std::array<std::uint64_t, 4> words{};
  std::uint64_t state = UINT64_C(0x6a09e667f3bcc909) + work_index;
  for (std::uint64_t& word : words) {
    state += UINT64_C(0x9e3779b97f4a7c15);
    std::uint64_t z = state;
    z = (z ^ (z >> 30u)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27u)) * UINT64_C(0x94d049bb133111eb);
    word = z ^ (z >> 31u);
  }
  words.back() |= UINT64_C(1) << 63u;
  mpz_import(output, words.size(), -1, sizeof(words[0]), 0, 0, words.data());
  require(mpz_sizeinbase(output, 2u) == 256u, "work hash width mismatch");
}

std::vector<std::uint32_t> export_words(mpz_srcptr value,
                                        std::uint32_t words) {
  std::vector<std::uint32_t> output(words, 0u);
  std::size_t written = 0u;
  mpz_export(output.data(), &written, -1, sizeof(output[0]), 0, 0, value);
  require(written <= words, "integer exceeds CUDA word bucket");
  return output;
}

__device__ __forceinline__ std::uint32_t reciprocal_reduce(
    std::uint64_t value,
    std::uint32_t modulus,
    std::uint64_t reciprocal) {
  const std::uint64_t quotient = __umul64hi(value, reciprocal);
  std::uint64_t remainder = value - quotient * modulus;
  if (remainder >= modulus) remainder -= modulus;
  return static_cast<std::uint32_t>(remainder);
}

__global__ void independent_residues(
    const std::uint32_t* primes,
    std::uint32_t prime_count,
    const std::uint32_t* bases,
    const std::uint32_t* word_counts,
    std::uint32_t lane_count,
    std::uint32_t* output) {
  const std::uint64_t linear =
      static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::uint64_t total =
      static_cast<std::uint64_t>(lane_count) * prime_count;
  if (linear >= total) return;
  const std::uint32_t lane = static_cast<std::uint32_t>(linear / prime_count);
  const std::uint32_t prime_index = static_cast<std::uint32_t>(linear % prime_count);
  const std::uint32_t prime = primes[prime_index];
  const std::uint64_t reciprocal = UINT64_MAX / static_cast<std::uint64_t>(prime);
  const std::uint32_t* words = bases + lane * kMaximumBaseWords;
  std::uint32_t remainder = 0u;
  for (std::uint32_t word = word_counts[lane]; word != 0u; --word) {
    const std::uint64_t accumulator =
        (static_cast<std::uint64_t>(remainder) << 32u) | words[word - 1u];
    remainder = reciprocal_reduce(accumulator, prime, reciprocal);
  }
  output[linear] = remainder;
}

__global__ void scale_lattice_residues(
    const std::uint32_t* primes,
    std::uint32_t prime_count,
    const std::uint32_t* hash_words,
    const std::uint32_t* powers,
    const std::uint32_t* offsets,
    std::uint32_t lane_count,
    std::uint32_t* output) {
  const std::uint32_t prime_index = blockIdx.x * blockDim.x + threadIdx.x;
  if (prime_index >= prime_count) return;
  const std::uint32_t prime = primes[prime_index];
  const std::uint64_t reciprocal = UINT64_MAX / static_cast<std::uint64_t>(prime);
  std::uint32_t hash_residue = 0u;
  for (std::uint32_t word = kHashWords; word != 0u; --word) {
    const std::uint64_t accumulator =
        (static_cast<std::uint64_t>(hash_residue) << 32u) |
        hash_words[word - 1u];
    hash_residue = reciprocal_reduce(accumulator, prime, reciprocal);
  }
  for (std::uint32_t lane = 0u; lane < lane_count; ++lane) {
    const std::uint64_t slot =
        static_cast<std::uint64_t>(lane) * prime_count + prime_index;
    std::uint32_t residue = static_cast<std::uint32_t>(
        static_cast<std::uint64_t>(hash_residue) * powers[slot] % prime);
    residue += offsets[slot];
    if (residue >= prime) residue -= prime;
    output[slot] = residue;
  }
}

double launch_timed(bool lattice,
                    const std::uint32_t* device_primes,
                    std::uint32_t prime_count,
                    const std::uint32_t* device_bases,
                    const std::uint32_t* device_word_counts,
                    const std::uint32_t* device_hash,
                    const std::uint32_t* device_powers,
                    const std::uint32_t* device_offsets,
                    std::uint32_t lane_count,
                    std::uint32_t* output,
                    cudaEvent_t start,
                    cudaEvent_t stop) {
  constexpr std::uint32_t threads = 256u;
  CUDA_CHECK(cudaEventRecord(start));
  if (lattice) {
    scale_lattice_residues<<<(prime_count + threads - 1u) / threads, threads>>>(
        device_primes, prime_count, device_hash, device_powers, device_offsets,
        lane_count, output);
  } else {
    const std::uint64_t total = static_cast<std::uint64_t>(lane_count) * prime_count;
    independent_residues<<<
        static_cast<std::uint32_t>((total + threads - 1u) / threads), threads>>>(
            device_primes, prime_count, device_bases, device_word_counts,
            lane_count, output);
  }
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));
  float milliseconds = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));
  return static_cast<double>(milliseconds) / 1000.0;
}

double median4(std::array<double, 4> values) {
  std::sort(values.begin(), values.end());
  return (values[1] + values[2]) * 0.5;
}

std::uint64_t digest(const std::vector<std::uint32_t>& values) {
  std::uint64_t value = UINT64_C(1469598103934665603);
  for (const std::uint32_t item : values) {
    value ^= item;
    value *= UINT64_C(1099511628211);
  }
  return value;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::uint32_t device_index = 0u;
    std::uint32_t total_prime_count = 1000000u;
    std::vector<std::uint32_t> shifts{512u, 768u, 1024u};
    std::vector<std::string> paths;
    for (int i = 1; i < argc; ++i) {
      const std::string argument = argv[i];
      if (argument == "--device" && i + 1 < argc) {
        device_index = static_cast<std::uint32_t>(std::stoul(argv[++i]));
      } else if (argument == "--primes" && i + 1 < argc) {
        total_prime_count = static_cast<std::uint32_t>(std::stoul(argv[++i]));
      } else if (argument == "--shifts" && i + 1 < argc) {
        shifts.clear();
        std::string value = argv[++i];
        std::size_t begin = 0u;
        while (begin <= value.size()) {
          const auto end = value.find(',', begin);
          shifts.push_back(static_cast<std::uint32_t>(
              std::stoul(value.substr(begin, end - begin))));
          if (end == std::string::npos) break;
          begin = end + 1u;
        }
      } else if (argument == "--crt" && i + 1 < argc) {
        paths.push_back(argv[++i]);
      } else {
        throw std::invalid_argument("unknown or incomplete argument: " + argument);
      }
    }
    require(!paths.empty() && !shifts.empty(), "CRT paths and shifts are required");
    require(std::is_sorted(shifts.begin(), shifts.end()), "shifts must be sorted");

    std::vector<Pattern> patterns;
    patterns.reserve(paths.size());
    std::uint32_t prefix = 0u;
    for (const std::string& path : paths) {
      patterns.push_back(read_pattern(path));
      prefix = std::max(prefix, patterns.back().n_primes);
    }
    require(total_prime_count > prefix, "prime universe does not exceed CRT prefix");
    const std::vector<std::uint32_t> all_primes = first_primes(total_prime_count);
    std::vector<std::uint32_t> primes(all_primes.begin() + prefix, all_primes.end());
    const std::uint32_t prime_count = static_cast<std::uint32_t>(primes.size());

    std::vector<Lane> lanes;
    for (std::size_t pattern = 0u; pattern < patterns.size(); ++pattern) {
      for (const std::uint32_t shift : shifts) {
        require(shift >= 512u && shift <= 1024u && shift % 32u == 0u,
                "CUDA falsifier supports shifts 512..1024 on 32-bit boundaries");
        lanes.push_back({pattern, shift, (256u + shift) / 32u});
      }
    }
    const std::uint32_t lane_count = static_cast<std::uint32_t>(lanes.size());
    require(lane_count <= 32u, "CUDA falsifier lane bound exceeded");

    mpz_t hash;
    mpz_t base;
    mpz_inits(hash, base, nullptr);
    make_work_hash(hash, 0u);
    const std::vector<std::uint32_t> hash_words = export_words(hash, kHashWords);
    std::vector<std::uint32_t> bases(
        static_cast<std::size_t>(lane_count) * kMaximumBaseWords, 0u);
    std::vector<std::uint32_t> word_counts(lane_count);
    std::vector<std::uint32_t> powers(
        static_cast<std::size_t>(lane_count) * prime_count);
    std::vector<std::uint32_t> offsets(powers.size());
    for (std::uint32_t lane_index = 0u; lane_index < lane_count; ++lane_index) {
      const Lane& lane = lanes[lane_index];
      mpz_mul_2exp(base, hash, lane.shift);
      mpz_add(base, base, patterns[lane.pattern].offset);
      const std::vector<std::uint32_t> words =
          export_words(base, kMaximumBaseWords);
      std::copy(words.begin(), words.end(),
                bases.begin() + static_cast<std::size_t>(lane_index) *
                                    kMaximumBaseWords);
      word_counts[lane_index] = lane.word_count;
      for (std::uint32_t prime_index = 0u; prime_index < prime_count;
           ++prime_index) {
        const std::size_t slot =
            static_cast<std::size_t>(lane_index) * prime_count + prime_index;
        powers[slot] = pow_mod(2u, lane.shift, primes[prime_index]);
        offsets[slot] = static_cast<std::uint32_t>(
            mpz_fdiv_ui(patterns[lane.pattern].offset, primes[prime_index]));
      }
    }

    CUDA_CHECK(cudaSetDevice(static_cast<int>(device_index)));
    cudaDeviceProp properties{};
    CUDA_CHECK(cudaGetDeviceProperties(&properties, static_cast<int>(device_index)));
    std::uint32_t* device_primes = nullptr;
    std::uint32_t* device_bases = nullptr;
    std::uint32_t* device_word_counts = nullptr;
    std::uint32_t* device_hash = nullptr;
    std::uint32_t* device_powers = nullptr;
    std::uint32_t* device_offsets = nullptr;
    std::uint32_t* device_control = nullptr;
    std::uint32_t* device_lattice = nullptr;
    const std::size_t output_bytes =
        static_cast<std::size_t>(lane_count) * prime_count * sizeof(std::uint32_t);
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&device_primes),
                          primes.size() * sizeof(std::uint32_t)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&device_bases),
                          bases.size() * sizeof(std::uint32_t)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&device_word_counts),
                          word_counts.size() * sizeof(std::uint32_t)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&device_hash),
                          hash_words.size() * sizeof(std::uint32_t)));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&device_powers), output_bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&device_offsets), output_bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&device_control), output_bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&device_lattice), output_bytes));
    CUDA_CHECK(cudaMemcpy(device_primes, primes.data(),
                          primes.size() * sizeof(std::uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(device_bases, bases.data(),
                          bases.size() * sizeof(std::uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(device_word_counts, word_counts.data(),
                          word_counts.size() * sizeof(std::uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(device_hash, hash_words.data(),
                          hash_words.size() * sizeof(std::uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(device_powers, powers.data(), output_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(device_offsets, offsets.data(), output_bytes, cudaMemcpyHostToDevice));

    cudaEvent_t start{};
    cudaEvent_t stop{};
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    (void)launch_timed(false, device_primes, prime_count, device_bases,
                       device_word_counts, device_hash, device_powers,
                       device_offsets, lane_count, device_control, start, stop);
    (void)launch_timed(true, device_primes, prime_count, device_bases,
                       device_word_counts, device_hash, device_powers,
                       device_offsets, lane_count, device_lattice, start, stop);

    std::array<double, 4> control_seconds{};
    std::array<double, 4> lattice_seconds{};
    for (std::uint32_t round = 0u; round < 4u; ++round) {
      const bool lattice_first = round == 1u || round == 2u;
      const double first = launch_timed(
          lattice_first, device_primes, prime_count, device_bases,
          device_word_counts, device_hash, device_powers, device_offsets,
          lane_count, lattice_first ? device_lattice : device_control,
          start, stop);
      const double second = launch_timed(
          !lattice_first, device_primes, prime_count, device_bases,
          device_word_counts, device_hash, device_powers, device_offsets,
          lane_count, lattice_first ? device_control : device_lattice,
          start, stop);
      if (lattice_first) {
        lattice_seconds[round] = first;
        control_seconds[round] = second;
      } else {
        control_seconds[round] = first;
        lattice_seconds[round] = second;
      }
    }

    std::vector<std::uint32_t> control(
        static_cast<std::size_t>(lane_count) * prime_count);
    std::vector<std::uint32_t> lattice(control.size());
    CUDA_CHECK(cudaMemcpy(control.data(), device_control, output_bytes,
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(lattice.data(), device_lattice, output_bytes,
                          cudaMemcpyDeviceToHost));
    std::uint64_t mismatches = 0u;
    for (std::size_t index = 0u; index < control.size(); ++index)
      mismatches += control[index] != lattice[index];
    require(mismatches == 0u, "CUDA residue outputs differ");
    for (std::uint32_t sample = 0u; sample < 128u; ++sample) {
      const std::uint32_t lane_index = sample % lane_count;
      const std::uint32_t prime_index = static_cast<std::uint32_t>(
          (static_cast<std::uint64_t>(sample) * 104729u) % prime_count);
      const Lane& lane = lanes[lane_index];
      mpz_mul_2exp(base, hash, lane.shift);
      mpz_add(base, base, patterns[lane.pattern].offset);
      const std::uint32_t expected = static_cast<std::uint32_t>(
          mpz_fdiv_ui(base, primes[prime_index]));
      require(control[static_cast<std::size_t>(lane_index) * prime_count +
                      prime_index] == expected,
              "GMP sample residue mismatch");
    }

    const double control_median = median4(control_seconds);
    const double lattice_median = median4(lattice_seconds);
    std::cout << std::fixed << std::setprecision(9)
              << "D23L_SCALE_LATTICE_CUDA status=EXACT_PASS"
              << " device=" << device_index
              << " gpu=\"" << properties.name << "\""
              << " patterns=" << patterns.size()
              << " shifts=" << shifts.size()
              << " lanes=" << lane_count
              << " sieve_primes=" << prime_count
              << " control_big_reductions="
              << static_cast<std::uint64_t>(lane_count) * prime_count
              << " lattice_big_reductions=" << prime_count
              << " control_median_seconds=" << control_median
              << " lattice_median_seconds=" << lattice_median
              << " wall_ratio=" << control_median / lattice_median
              << " residue_fnv64=" << digest(lattice)
              << " residue_mismatches=0 gmp_samples=128"
              << " true_multiscale_shared_work=1 e2e_claim=0\n";

    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaFree(device_lattice));
    CUDA_CHECK(cudaFree(device_control));
    CUDA_CHECK(cudaFree(device_offsets));
    CUDA_CHECK(cudaFree(device_powers));
    CUDA_CHECK(cudaFree(device_hash));
    CUDA_CHECK(cudaFree(device_word_counts));
    CUDA_CHECK(cudaFree(device_bases));
    CUDA_CHECK(cudaFree(device_primes));
    mpz_clears(base, hash, nullptr);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "D23L_SCALE_LATTICE_CUDA status=FAIL reason=\""
              << error.what() << "\"\n";
    return 1;
  }
}

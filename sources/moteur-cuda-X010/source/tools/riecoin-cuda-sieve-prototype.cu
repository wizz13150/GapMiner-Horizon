#include <cuda_runtime.h>
#include <gmp.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr std::array<std::array<uint32_t, 7>, 2> kMainnetPatterns{{
    {{0, 2, 4, 2, 4, 6, 2}},
    {{0, 2, 6, 4, 2, 4, 2}},
}};

struct Options {
  uint32_t candidates = 1u << 20;
  uint32_t prime_limit = 32768;
  uint32_t pattern = 0;
  uint32_t primorial_number = 8;
  uint32_t initial_target_bits = 0;
  uint32_t target_bits = 1152;
  uint32_t difficulty_offset = 0;
  uint32_t oracle_threads = 1;
  uint64_t factor_max = 16ull * (1ull << 25u);
  uint64_t primorial_offset = 114023297140211ull;
  int device = 0;
  bool codec_self_test = false;
  std::string expected_uuid;
  std::string target_hex;
};

void cuda_check(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(status));
  }
}

uint32_t parse_u32(const char* text, const char* name) {
  char* end = nullptr;
  const auto value = std::strtoull(text, &end, 0);
  if (end == text || *end != '\0' || value > std::numeric_limits<uint32_t>::max())
    throw std::runtime_error(std::string("invalid ") + name);
  return static_cast<uint32_t>(value);
}

uint64_t parse_u64(const char* text, const char* name) {
  char* end = nullptr;
  const auto value = std::strtoull(text, &end, 0);
  if (end == text || *end != '\0')
    throw std::runtime_error(std::string("invalid ") + name);
  return static_cast<uint64_t>(value);
}

std::string mpz_hex(const mpz_t value) {
  const size_t digits = mpz_sizeinbase(value, 16);
  std::vector<char> buffer(digits + 2u, '\0');
  if (mpz_get_str(buffer.data(), 16, value) == nullptr)
    throw std::runtime_error("mpz hex conversion failed");
  return std::string(buffer.data());
}

void mpz_add_u64(mpz_t result, const mpz_t source, uint64_t value) {
  mpz_t wide;
  mpz_init(wide);
  mpz_import(wide, 1, -1, sizeof(value), 0, 0, &value);
  mpz_add(result, source, wide);
  mpz_clear(wide);
}

void initialize_target(mpz_t target, const Options& options) {
  if (!options.target_hex.empty()) {
    if (mpz_set_str(target, options.target_hex.c_str(), 16) != 0)
      throw std::runtime_error("invalid target hex");
    return;
  }
  mpz_set_ui(target, 1u);
  mpz_mul_2exp(target, target, options.target_bits - 1u);
}

Options parse_options(int argc, char** argv) {
  Options result;
  for (int i = 1; i < argc; ++i) {
    const std::string arg(argv[i]);
    auto need = [&](const char* name) -> const char* {
      if (++i >= argc) throw std::runtime_error(std::string("missing value for ") + name);
      return argv[i];
    };
    if (arg == "--candidates") result.candidates = parse_u32(need("--candidates"), "candidate count");
    else if (arg == "--prime-limit") result.prime_limit = parse_u32(need("--prime-limit"), "prime limit");
    else if (arg == "--pattern") result.pattern = parse_u32(need("--pattern"), "pattern");
    else if (arg == "--primorial-number") result.primorial_number = parse_u32(need("--primorial-number"), "primorial number");
    else if (arg == "--initial-target-bits") result.initial_target_bits = parse_u32(need("--initial-target-bits"), "initial target bits");
    else if (arg == "--target-bits") result.target_bits = parse_u32(need("--target-bits"), "target bits");
    else if (arg == "--factor-max") result.factor_max = parse_u64(need("--factor-max"), "factor max");
    else if (arg == "--primorial-offset") result.primorial_offset = parse_u64(need("--primorial-offset"), "primorial offset");
    else if (arg == "--difficulty-offset") result.difficulty_offset = parse_u32(need("--difficulty-offset"), "difficulty offset");
    else if (arg == "--oracle-threads") result.oracle_threads = parse_u32(need("--oracle-threads"), "oracle threads");
    else if (arg == "--codec-self-test") result.codec_self_test = true;
    else if (arg == "--device") result.device = static_cast<int>(parse_u32(need("--device"), "device"));
    else if (arg == "--expect-uuid") result.expected_uuid = need("--expect-uuid");
    else if (arg == "--target-hex") result.target_hex = need("--target-hex");
    else if (arg == "--help") {
      std::cout << "riecoin-cuda-sieve-prototype [--candidates N] [--prime-limit P] "
                   "[--pattern 0|1] [--primorial-number N] [--primorial-offset O] "
                   "[--initial-target-bits B --factor-max F] "
                   "[--difficulty-offset D] [--device D] [--expect-uuid GPU-...] "
                   "[--oracle-threads N] "
                   "[--target-bits B | --target-hex HEX] [--codec-self-test]\n";
      std::exit(0);
    } else {
      throw std::runtime_error("unknown option: " + arg);
    }
  }
  if (result.candidates == 0 || result.prime_limit < 23 || result.pattern > 1 ||
      result.primorial_number == 0 || result.primorial_number > 65535 ||
      result.difficulty_offset > 2047 || result.factor_max == 0 ||
      result.target_bits == 0 || result.oracle_threads == 0 ||
      result.oracle_threads > 128)
    throw std::runtime_error("invalid bounded fixture geometry");
  return result;
}

std::vector<uint32_t> primes_to(uint32_t limit) {
  std::vector<bool> composite(static_cast<size_t>(limit) + 1, false);
  std::vector<uint32_t> primes;
  for (uint32_t p = 2; p <= limit; ++p) {
    if (composite[p]) continue;
    primes.push_back(p);
    if (static_cast<uint64_t>(p) * p <= limit)
      for (uint32_t n = p * p; n <= limit; n += p) composite[n] = true;
  }
  return primes;
}

uint32_t derive_primorial_number(const std::vector<uint32_t>& prime_table,
                                 uint32_t initial_target_bits,
                                 uint64_t factor_max) {
  mpz_t limit, factor, primorial, next;
  mpz_inits(limit, factor, primorial, next, nullptr);
  mpz_set_ui(limit, 1u);
  mpz_mul_2exp(limit, limit, initial_target_bits);
  mpz_sub_ui(limit, limit, 1u);
  mpz_import(factor, 1, -1, sizeof(factor_max), 0, 0, &factor_max);
  mpz_fdiv_q(limit, limit, factor);
  mpz_set_ui(primorial, 1u);
  uint32_t number = 0;
  for (size_t i = 0; i < prime_table.size(); ++i) {
    mpz_mul_ui(next, primorial, prime_table[i]);
    if (mpz_cmp(next, limit) >= 0) {
      number = static_cast<uint32_t>(i);
      break;
    }
    mpz_set(primorial, next);
    number = static_cast<uint32_t>(i + 1u);
  }
  mpz_clears(limit, factor, primorial, next, nullptr);
  if (number == 0 || number >= prime_table.size())
    throw std::runtime_error("unable to derive bounded primorial number");
  return number;
}

uint32_t inverse_mod(uint32_t value, uint32_t modulus) {
  int64_t t = 0, new_t = 1;
  int64_t r = modulus, new_r = value;
  while (new_r != 0) {
    const int64_t q = r / new_r;
    const int64_t next_t = t - q * new_t;
    const int64_t next_r = r - q * new_r;
    t = new_t;
    new_t = next_t;
    r = new_r;
    new_r = next_r;
  }
  if (r != 1) throw std::runtime_error("non-invertible primorial residue");
  if (t < 0) t += modulus;
  return static_cast<uint32_t>(t);
}

std::array<uint32_t, 7> cumulative_pattern(uint32_t index) {
  std::array<uint32_t, 7> result{};
  uint32_t sum = 0;
  for (size_t i = 0; i < result.size(); ++i) {
    sum += kMainnetPatterns[index][i];
    result[i] = sum;
  }
  return result;
}

__global__ void mark_composites(uint32_t* words,
                                uint32_t candidate_count,
                                const uint32_t* primes,
                                const uint32_t* first_factors,
                                uint32_t pair_count) {
  const uint32_t pair = blockIdx.x * blockDim.x + threadIdx.x;
  if (pair >= pair_count) return;
  const uint32_t p = primes[pair / 7u];
  uint32_t f = first_factors[pair];
  while (f < candidate_count) {
    atomicAnd(words + (f >> 5u), ~(1u << (f & 31u)));
    f += p;
  }
}

void cpu_mark(std::vector<uint32_t>& words,
              uint32_t count,
              const std::vector<uint32_t>& primes,
              const std::vector<uint32_t>& first_factors) {
  for (size_t pi = 0; pi < primes.size(); ++pi) {
    const uint32_t p = primes[pi];
    for (size_t member = 0; member < 7; ++member) {
      for (uint32_t f = first_factors[pi * 7 + member]; f < count; f += p)
        words[f >> 5u] &= ~(1u << (f & 31u));
    }
  }
}

bool oracle_constellation(const mpz_t first, const std::array<uint32_t, 7>& offsets,
                          uint32_t iterations) {
  mpz_t n;
  mpz_init(n);
  for (uint32_t offset : offsets) {
    mpz_add_ui(n, first, offset);
    if (mpz_probab_prime_p(n, static_cast<int>(iterations)) == 0) {
      mpz_clear(n);
      return false;
    }
  }
  mpz_clear(n);
  return true;
}

struct RiecoinNonceV1 {
  std::array<uint8_t, 32> bytes{};
};

uint8_t hex_nibble(char value) {
  if (value >= '0' && value <= '9') return static_cast<uint8_t>(value - '0');
  if (value >= 'a' && value <= 'f') return static_cast<uint8_t>(value - 'a' + 10);
  if (value >= 'A' && value <= 'F') return static_cast<uint8_t>(value - 'A' + 10);
  throw std::runtime_error("invalid nonce hex digit");
}

RiecoinNonceV1 nonce_from_uint256_hex(const std::string& hex) {
  if (hex.size() != 64) throw std::runtime_error("nonce hex must contain 32 bytes");
  RiecoinNonceV1 nonce;
  for (size_t raw_index = 0; raw_index < nonce.bytes.size(); ++raw_index) {
    const size_t text_index = (nonce.bytes.size() - 1u - raw_index) * 2u;
    nonce.bytes[raw_index] = static_cast<uint8_t>(
        (hex_nibble(hex[text_index]) << 4u) | hex_nibble(hex[text_index + 1u]));
  }
  return nonce;
}

RiecoinNonceV1 encode_nonce_v1(uint16_t primorial_number,
                               uint64_t primorial_factor,
                               uint64_t primorial_offset,
                               uint16_t difficulty_offset) {
  RiecoinNonceV1 nonce;
  const uint16_t version = static_cast<uint16_t>(2u + (difficulty_offset << 5u));
  nonce.bytes[0] = static_cast<uint8_t>(version);
  nonce.bytes[1] = static_cast<uint8_t>(version >> 8u);
  for (uint32_t i = 0; i < 8; ++i) {
    nonce.bytes[2 + i] = static_cast<uint8_t>(primorial_offset >> (8u * i));
    nonce.bytes[14 + i] = static_cast<uint8_t>(primorial_factor >> (8u * i));
  }
  nonce.bytes[30] = static_cast<uint8_t>(primorial_number);
  nonce.bytes[31] = static_cast<uint8_t>(primorial_number >> 8u);
  return nonce;
}

void decode_nonce_v1(const RiecoinNonceV1& nonce,
                     uint16_t& primorial_number,
                     mpz_t primorial_factor,
                     mpz_t primorial_offset,
                     uint16_t& difficulty_offset) {
  const uint16_t version = static_cast<uint16_t>(nonce.bytes[0]) |
                           static_cast<uint16_t>(nonce.bytes[1]) << 8u;
  if ((version & 31u) != 2u) throw std::runtime_error("nonce is not Riecoin PoW v1");
  difficulty_offset = static_cast<uint16_t>((version & 65504u) >> 5u);
  primorial_number = static_cast<uint16_t>(nonce.bytes[30]) |
                     static_cast<uint16_t>(nonce.bytes[31]) << 8u;
  mpz_import(primorial_factor, 16, -1, sizeof(uint8_t), 0, 0,
             nonce.bytes.data() + 14);
  mpz_import(primorial_offset, 12, -1, sizeof(uint8_t), 0, 0,
             nonce.bytes.data() + 2);
}

void reconstruct_candidate_from_nonce(mpz_t result,
                                      const mpz_t target,
                                      const std::vector<uint32_t>& prime_table,
                                      const RiecoinNonceV1& nonce) {
  uint16_t primorial_number = 0, difficulty_offset = 0;
  mpz_t primorial, factor, offset, target_mod;
  mpz_inits(primorial, factor, offset, target_mod, nullptr);
  decode_nonce_v1(nonce, primorial_number, factor, offset, difficulty_offset);
  if (primorial_number > prime_table.size()) {
    mpz_clears(primorial, factor, offset, target_mod, nullptr);
    throw std::runtime_error("nonce primorial number exceeds prime table");
  }
  mpz_set_ui(primorial, 1u);
  for (uint16_t i = 0; i < primorial_number; ++i)
    mpz_mul_ui(primorial, primorial, prime_table[i]);
  mpz_mod(target_mod, target, primorial);
  mpz_sub(result, primorial, target_mod);
  mpz_add(result, result, target);
  mpz_addmul(result, factor, primorial);
  mpz_add(result, result, offset);
  mpz_clears(primorial, factor, offset, target_mod, nullptr);
}

int run_codec_self_test(const Options& options) {
  const auto prime_table = primes_to(options.prime_limit);
  const uint32_t primorial_number = options.initial_target_bits == 0
      ? options.primorial_number
      : derive_primorial_number(prime_table, options.initial_target_bits,
                                options.factor_max);
  if (primorial_number > prime_table.size())
    throw std::runtime_error("codec prime table is too short");

  mpz_t target, primorial, target_mod, base, direct, decoded, factor;
  mpz_inits(target, primorial, target_mod, base, direct, decoded, factor, nullptr);
  initialize_target(target, options);
  mpz_set_ui(primorial, 1u);
  for (uint32_t i = 0; i < primorial_number; ++i)
    mpz_mul_ui(primorial, primorial, prime_table[i]);
  mpz_mod(target_mod, target, primorial);
  mpz_sub(base, primorial, target_mod);
  mpz_add(base, base, target);
  mpz_add_u64(base, base, options.primorial_offset);

  const std::array<uint64_t, 5> samples{{0, 1, 17, 65535, 0x123456789abcdef0ull}};
  uint64_t mismatches = 0;
  std::string first_codec_delta = "0";
  for (uint64_t sample : samples) {
    mpz_import(factor, 1, -1, sizeof(sample), 0, 0, &sample);
    mpz_mul(direct, factor, primorial);
    mpz_add(direct, direct, base);
    const auto nonce = encode_nonce_v1(
        static_cast<uint16_t>(primorial_number), sample,
        options.primorial_offset, static_cast<uint16_t>(options.difficulty_offset));
    reconstruct_candidate_from_nonce(decoded, target, prime_table, nonce);
    if (mpz_cmp(direct, decoded) != 0) {
      if (first_codec_delta == "0") {
        mpz_sub(decoded, decoded, direct);
        first_codec_delta = mpz_hex(decoded);
      }
      ++mismatches;
    }
    mismatches += nonce.bytes[0] != static_cast<uint8_t>(2u + (options.difficulty_offset << 5u));
    mismatches += nonce.bytes[30] != static_cast<uint8_t>(primorial_number);
  }
  const auto genesis_nonce = nonce_from_uint256_hex(
      "00000000000000000000000000000000000000000000002990adb3a701960002");
  uint16_t genesis_primorial_number = 0, genesis_difficulty_offset = 0;
  mpz_t genesis_factor, genesis_offset, expected_genesis_offset;
  mpz_inits(genesis_factor, genesis_offset, expected_genesis_offset, nullptr);
  decode_nonce_v1(genesis_nonce, genesis_primorial_number, genesis_factor,
                  genesis_offset, genesis_difficulty_offset);
  mismatches += genesis_primorial_number != 0;
  mismatches += genesis_difficulty_offset != 0;
  mismatches += mpz_cmp_ui(genesis_factor, 0u) != 0;
  const uint64_t expected_offset_u64 = 11699549762945430ull;
  mpz_import(expected_genesis_offset, 1, -1, sizeof(expected_offset_u64), 0, 0,
             &expected_offset_u64);
  mismatches += mpz_cmp(genesis_offset, expected_genesis_offset) != 0;
  mpz_clears(genesis_factor, genesis_offset, expected_genesis_offset, nullptr);
  std::cout << "RIECOIN_NONCE_CODEC_V1\n"
            << "codec_samples=" << samples.size()
            << " codec_mismatches=" << mismatches
            << " primorial_number=" << primorial_number
            << " primorial_bits=" << mpz_sizeinbase(primorial, 2)
            << " target_bits=" << mpz_sizeinbase(target, 2) << '\n'
            << "first_codec_delta_hex=" << first_codec_delta << '\n'
            << "core_testnet_genesis_codec=" << (mismatches == 0 ? "PASS" : "FAIL") << '\n'
            << "cuda_initialized=0 rpc=0 submission=0\n"
            << "verdict=" << (mismatches == 0 ? "PASS" : "FAIL") << '\n';
  mpz_clears(target, primorial, target_mod, base, direct, decoded, factor, nullptr);
  return mismatches == 0 ? 0 : 2;
}

}  // namespace

int main(int argc, char** argv) try {
  Options options = parse_options(argc, argv);
  if (options.codec_self_test) return run_codec_self_test(options);
  const auto wall_begin = std::chrono::steady_clock::now();
  const int requested_device = options.device;
  auto uuid_for = [](const cudaUUID_t& raw_uuid) {
    std::ostringstream text;
    text << "GPU-" << std::hex << std::setfill('0');
    for (int i = 0; i < 16; ++i) {
      text << std::setw(2)
           << static_cast<unsigned int>(static_cast<unsigned char>(raw_uuid.bytes[i]));
      if (i == 3 || i == 5 || i == 7 || i == 9) text << '-';
    }
    std::string result = text.str();
    std::transform(result.begin(), result.end(), result.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return result;
  };
  std::string expected_uuid = options.expected_uuid;
  std::transform(expected_uuid.begin(), expected_uuid.end(), expected_uuid.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (!expected_uuid.empty()) {
    int device_count = 0;
    cuda_check(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
    bool found = false;
    for (int ordinal = 0; ordinal < device_count; ++ordinal) {
      cudaDeviceProp probe{};
      cuda_check(cudaGetDeviceProperties(&probe, ordinal), "cudaGetDeviceProperties probe");
      if (uuid_for(probe.uuid) == expected_uuid) {
        options.device = ordinal;
        found = true;
        break;
      }
    }
    if (!found) throw std::runtime_error("authorized GPU UUID not visible to CUDA runtime");
  }
  cuda_check(cudaSetDevice(options.device), "cudaSetDevice");
  cudaDeviceProp prop{};
  cuda_check(cudaGetDeviceProperties(&prop, options.device), "cudaGetDeviceProperties");
  const cudaUUID_t raw_uuid = prop.uuid;
  const std::string actual_uuid = uuid_for(raw_uuid);
  if (!expected_uuid.empty() && actual_uuid != expected_uuid)
    throw std::runtime_error("authorized GPU UUID mismatch: requested_device=" +
                             std::to_string(options.device) + " actual=" + actual_uuid);

  const auto offsets = cumulative_pattern(options.pattern);
  const auto precompute_begin = std::chrono::steady_clock::now();

  auto all_primes = primes_to(options.prime_limit);
  if (options.initial_target_bits != 0)
    options.primorial_number = derive_primorial_number(
        all_primes, options.initial_target_bits, options.factor_max);
  if (options.primorial_number >= all_primes.size())
    throw std::runtime_error("prime limit does not cover requested primorial number");

  mpz_t target, primorial, target_mod, base;
  mpz_inits(target, primorial, target_mod, base, nullptr);
  initialize_target(target, options);
  mpz_set_ui(primorial, 1u);
  for (uint32_t i = 0; i < options.primorial_number; ++i)
    mpz_mul_ui(primorial, primorial, all_primes[i]);
  mpz_mod(target_mod, target, primorial);
  mpz_sub(base, primorial, target_mod);
  mpz_add(base, base, target);
  mpz_add_u64(base, base, options.primorial_offset);

  std::vector<uint32_t> primes;
  std::vector<uint32_t> first_factors;
  for (size_t prime_index = options.primorial_number;
       prime_index < all_primes.size(); ++prime_index) {
    const uint32_t p = all_primes[prime_index];
    const uint32_t base_mod = static_cast<uint32_t>(mpz_fdiv_ui(base, p));
    const uint32_t inv = inverse_mod(static_cast<uint32_t>(mpz_fdiv_ui(primorial, p)), p);
    primes.push_back(p);
    for (uint32_t offset : offsets) {
      const uint32_t residue = (base_mod + offset % p) % p;
      const uint32_t neg = residue == 0 ? 0 : p - residue;
      first_factors.push_back(static_cast<uint32_t>((static_cast<uint64_t>(neg) * inv) % p));
    }
  }
  const auto precompute_end = std::chrono::steady_clock::now();
  std::cout << "phase=precompute_complete ms="
            << std::chrono::duration<double, std::milli>(precompute_end - precompute_begin).count()
            << " primes=" << primes.size() << std::endl;

  const size_t word_count = (static_cast<size_t>(options.candidates) + 31u) / 32u;
  std::vector<uint32_t> initial(word_count, 0xffffffffu);
  if ((options.candidates & 31u) != 0)
    initial.back() = (1u << (options.candidates & 31u)) - 1u;
  std::vector<uint32_t> gpu_words(initial), cpu_words(initial);

  const auto gpu_setup_begin = std::chrono::steady_clock::now();
  uint32_t *d_words = nullptr, *d_primes = nullptr, *d_first = nullptr;
  cuda_check(cudaMalloc(&d_words, word_count * sizeof(uint32_t)), "cudaMalloc words");
  cuda_check(cudaMalloc(&d_primes, primes.size() * sizeof(uint32_t)), "cudaMalloc primes");
  cuda_check(cudaMalloc(&d_first, first_factors.size() * sizeof(uint32_t)), "cudaMalloc factors");
  cuda_check(cudaMemcpy(d_words, initial.data(), word_count * sizeof(uint32_t), cudaMemcpyHostToDevice), "copy words");
  cuda_check(cudaMemcpy(d_primes, primes.data(), primes.size() * sizeof(uint32_t), cudaMemcpyHostToDevice), "copy primes");
  cuda_check(cudaMemcpy(d_first, first_factors.data(), first_factors.size() * sizeof(uint32_t), cudaMemcpyHostToDevice), "copy factors");
  const auto gpu_setup_end = std::chrono::steady_clock::now();
  std::cout << "phase=gpu_setup_complete ms="
            << std::chrono::duration<double, std::milli>(gpu_setup_end - gpu_setup_begin).count()
            << std::endl;

  cudaEvent_t begin{}, end{};
  cuda_check(cudaEventCreate(&begin), "event begin");
  cuda_check(cudaEventCreate(&end), "event end");
  cuda_check(cudaEventRecord(begin), "record begin");
  const uint32_t pair_count = static_cast<uint32_t>(first_factors.size());
  mark_composites<<<(pair_count + 255u) / 256u, 256u>>>(
      d_words, options.candidates, d_primes, d_first, pair_count);
  cuda_check(cudaGetLastError(), "mark_composites launch");
  cuda_check(cudaEventRecord(end), "record end");
  cuda_check(cudaEventSynchronize(end), "synchronize kernel");
  float gpu_ms = 0.0f;
  cuda_check(cudaEventElapsedTime(&gpu_ms, begin, end), "elapsed time");
  std::cout << "phase=kernel_complete ms=" << gpu_ms << std::endl;
  const auto d2h_begin = std::chrono::steady_clock::now();
  cuda_check(cudaMemcpy(gpu_words.data(), d_words, word_count * sizeof(uint32_t), cudaMemcpyDeviceToHost), "copy survivors");
  const auto d2h_end = std::chrono::steady_clock::now();
  std::cout << "phase=d2h_complete ms="
            << std::chrono::duration<double, std::milli>(d2h_end - d2h_begin).count()
            << std::endl;

  const auto cpu_begin = std::chrono::steady_clock::now();
  cpu_mark(cpu_words, options.candidates, primes, first_factors);
  const auto cpu_end = std::chrono::steady_clock::now();
  const double cpu_ms = std::chrono::duration<double, std::milli>(cpu_end - cpu_begin).count();
  std::cout << "phase=cpu_reference_complete ms=" << cpu_ms << std::endl;

  size_t mismatch_words = 0;
  for (size_t i = 0; i < word_count; ++i)
    mismatch_words += gpu_words[i] != cpu_words[i];

  const auto compaction_begin = std::chrono::steady_clock::now();
  std::vector<uint32_t> survivors;
  survivors.reserve(options.candidates / 32u);
  for (uint32_t f = 0; f < options.candidates; ++f)
    if ((gpu_words[f >> 5u] >> (f & 31u)) & 1u) survivors.push_back(f);
  const auto compaction_end = std::chrono::steady_clock::now();
  std::cout << "phase=compaction_complete ms="
            << std::chrono::duration<double, std::milli>(compaction_end - compaction_begin).count()
            << " survivors=" << survivors.size() << std::endl;

  std::atomic<uint64_t> next_survivor{0}, accepted_count{0},
      nonce_mismatch_count{0}, checked_count{0};
  std::mutex checkpoint_mutex;
  const auto oracle_begin = std::chrono::steady_clock::now();
  std::cout << "phase=oracle_begin checked=0 survivors=" << survivors.size()
            << " threads=" << options.oracle_threads << std::endl;
  const uint64_t checkpoint_stride = options.oracle_threads == 1 ? 32u : 256u;
  auto oracle_worker = [&]() {
    mpz_t candidate, factor, nonce_candidate;
    mpz_inits(candidate, factor, nonce_candidate, nullptr);
    while (true) {
      const uint64_t survivor_index = next_survivor.fetch_add(1u);
      if (survivor_index >= survivors.size()) break;
      const uint32_t f = survivors[static_cast<size_t>(survivor_index)];
      mpz_set_ui(factor, f);
      mpz_mul(factor, factor, primorial);
      mpz_add(candidate, base, factor);
      const auto nonce = encode_nonce_v1(
          static_cast<uint16_t>(options.primorial_number), f,
          options.primorial_offset, static_cast<uint16_t>(options.difficulty_offset));
      reconstruct_candidate_from_nonce(nonce_candidate, target, all_primes, nonce);
      if (mpz_cmp(candidate, nonce_candidate) != 0)
        nonce_mismatch_count.fetch_add(1u);
      if (oracle_constellation(candidate, offsets, 1) &&
          oracle_constellation(candidate, offsets, 31))
        accepted_count.fetch_add(1u);
      const uint64_t checked = checked_count.fetch_add(1u) + 1u;
      if (checked % checkpoint_stride == 0u) {
        const std::lock_guard<std::mutex> lock(checkpoint_mutex);
        const auto checkpoint = std::chrono::steady_clock::now();
        std::cout << "phase=oracle_progress checked=" << checked_count.load()
                  << " accepted=" << accepted_count.load()
                  << " ms=" << std::chrono::duration<double, std::milli>(checkpoint - oracle_begin).count()
                  << std::endl;
      }
    }
    mpz_clears(candidate, factor, nonce_candidate, nullptr);
  };
  std::vector<std::thread> oracle_workers;
  oracle_workers.reserve(options.oracle_threads);
  for (uint32_t i = 0; i < options.oracle_threads; ++i)
    oracle_workers.emplace_back(oracle_worker);
  for (auto& worker : oracle_workers) worker.join();
  const uint64_t accepted = accepted_count.load();
  const uint64_t nonce_roundtrip_mismatches = nonce_mismatch_count.load();
  const auto oracle_end = std::chrono::steady_clock::now();
  const double oracle_ms = std::chrono::duration<double, std::milli>(oracle_end - oracle_begin).count();
  const auto wall_end = std::chrono::steady_clock::now();
  const double precompute_ms = std::chrono::duration<double, std::milli>(precompute_end - precompute_begin).count();
  const double gpu_setup_ms = std::chrono::duration<double, std::milli>(gpu_setup_end - gpu_setup_begin).count();
  const double d2h_ms = std::chrono::duration<double, std::milli>(d2h_end - d2h_begin).count();
  const double compaction_ms = std::chrono::duration<double, std::milli>(compaction_end - compaction_begin).count();
  const double wall_ms = std::chrono::duration<double, std::milli>(wall_end - wall_begin).count();

  mpz_t positive_candidate;
  mpz_init_set_ui(positive_candidate, 11u);
  const bool positive_oracle = oracle_constellation(positive_candidate, cumulative_pattern(0), 31);

  std::cout << "RIECOIN_CUDA_VERTICAL_V1\n"
            << "coin=riecoin work_mode=offline_constellation_v1"
            << " target_hex=" << mpz_hex(target) << '\n'
            << "requested_device=" << requested_device
            << " resolved_cuda_ordinal=" << options.device << " device=" << prop.name
            << " uuid=" << actual_uuid << " cc=" << prop.major << '.' << prop.minor << '\n'
            << "consensus_profile=riecoin-mainnet-v1 pattern=" << options.pattern
            << " cumulative=0,2," << (options.pattern == 0 ? "6,8,12,18,20" : "8,12,14,18,20") << '\n'
            << "fixture_candidates=" << options.candidates
            << " prime_limit=" << options.prime_limit
            << " primes=" << primes.size()
            << " primorial_number=" << options.primorial_number
            << " primorial_bits=" << mpz_sizeinbase(primorial, 2)
            << " primorial_offset=" << options.primorial_offset
            << " primorial_source=" << (options.initial_target_bits == 0 ? "fixed" : "derived")
            << " initial_target_bits=" << options.initial_target_bits
            << " factor_max=" << options.factor_max
            << " target_bits=" << mpz_sizeinbase(target, 2) << '\n'
            << std::fixed << std::setprecision(3)
            << "gpu_ms=" << gpu_ms
            << " gpu_domain_per_s=" << (1000.0 * options.candidates / gpu_ms)
            << " cpu_sieve_ms=" << cpu_ms << '\n'
            << "precompute_ms=" << precompute_ms
            << " gpu_setup_ms=" << gpu_setup_ms
            << " d2h_ms=" << d2h_ms
            << " compaction_ms=" << compaction_ms
            << " wall_ms=" << wall_ms << '\n'
            << "survivors=" << survivors.size()
            << " oracle_checked=" << survivors.size()
            << " oracle_accepted=" << accepted
            << " oracle_threads=" << options.oracle_threads
            << " oracle_ms=" << oracle_ms << '\n'
            << "mismatch_words=" << mismatch_words
            << " nonce_roundtrip_checked=" << survivors.size()
            << " nonce_roundtrip_mismatches=" << nonce_roundtrip_mismatches
            << " positive_oracle_11=" << (positive_oracle ? "PASS" : "FAIL")
            << " terminal_fragment=1 errors=0\n"
            << "verdict=" << ((mismatch_words == 0 && nonce_roundtrip_mismatches == 0 && positive_oracle) ? "PASS" : "FAIL") << '\n';

  cudaEventDestroy(begin);
  cudaEventDestroy(end);
  cudaFree(d_words);
  cudaFree(d_primes);
  cudaFree(d_first);
  mpz_clear(positive_candidate);
  mpz_clear(base);
  mpz_clear(target_mod);
  mpz_clear(primorial);
  mpz_clear(target);
  return mismatch_words == 0 && nonce_roundtrip_mismatches == 0 && positive_oracle ? 0 : 2;
} catch (const std::exception& e) {
  std::cerr << "RIECOIN_CUDA_VERTICAL_V1 error=" << e.what() << '\n';
  return 1;
}

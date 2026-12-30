// SPDX-License-Identifier: GPL-3.0-or-later
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr std::uint32_t kPrimeCount = 16000000u;
constexpr std::uint32_t kTailFirst = 1000000u;
constexpr std::uint32_t kExpectedDrops = 2743305u;
constexpr std::uint64_t kExpectedPayloadFnv =
    UINT64_C(1534339881555713707);

const char* argument(int argc, char** argv, const char* name) {
  for (int i = 1; i + 1 < argc; ++i)
    if (std::strcmp(argv[i], name) == 0)
      return argv[i + 1];
  return nullptr;
}

std::uint32_t read_u32(std::istream& input) {
  unsigned char b[4]{};
  input.read(reinterpret_cast<char*>(b), sizeof(b));
  if (!input)
    throw std::runtime_error("truncated u32");
  return static_cast<std::uint32_t>(b[0]) |
      (static_cast<std::uint32_t>(b[1]) << 8u) |
      (static_cast<std::uint32_t>(b[2]) << 16u) |
      (static_cast<std::uint32_t>(b[3]) << 24u);
}

std::uint64_t read_u64(std::istream& input) {
  const std::uint64_t lo = read_u32(input);
  return lo | (static_cast<std::uint64_t>(read_u32(input)) << 32u);
}

void write_u32(std::ostream& output, std::uint32_t value) {
  const unsigned char b[4] = {
      static_cast<unsigned char>(value),
      static_cast<unsigned char>(value >> 8u),
      static_cast<unsigned char>(value >> 16u),
      static_cast<unsigned char>(value >> 24u)};
  output.write(reinterpret_cast<const char*>(b), sizeof(b));
}

void write_u64(std::ostream& output, std::uint64_t value) {
  write_u32(output, static_cast<std::uint32_t>(value));
  write_u32(output, static_cast<std::uint32_t>(value >> 32u));
}

void fnv_u32(std::uint64_t* hash, std::uint32_t value) {
  for (std::uint32_t shift = 0u; shift < 32u; shift += 8u) {
    *hash ^= static_cast<unsigned char>(value >> shift);
    *hash *= UINT64_C(1099511628211);
  }
}

std::uint64_t prime_checksum(const std::vector<std::uint32_t>& primes) {
  std::uint64_t checksum = UINT64_C(1469598103934665603);
  for (const std::uint32_t prime : primes)
    fnv_u32(&checksum, prime);
  return checksum;
}

bool exists(const std::string& path) {
  std::ifstream input(path.c_str(), std::ios::binary);
  return static_cast<bool>(input);
}
}  // namespace

int main(int argc, char** argv) {
  const char* input_path = argument(argc, argv, "--input-primes");
  const char* artifact_path = argument(argc, argv, "--artifact");
  const char* output_path = argument(argc, argv, "--output");
  if (input_path == nullptr || artifact_path == nullptr ||
      output_path == nullptr) {
    std::cerr << "usage: e03d-occ-zero-prime-cache-pack --input-primes "
                 "GAPPRM1 --artifact E03DOZ02 --output GAPPRM1\n";
    return 2;
  }
  try {
    std::ifstream primes_input(input_path, std::ios::binary);
    char prime_magic[8]{};
    primes_input.read(prime_magic, sizeof(prime_magic));
    const std::uint32_t prime_version = read_u32(primes_input);
    const std::uint32_t source_count = read_u32(primes_input);
    const std::uint64_t source_checksum = read_u64(primes_input);
    const char expected_prime_magic[8] = {'G','A','P','P','R','M','1','\0'};
    if (std::memcmp(prime_magic, expected_prime_magic, 8) != 0 ||
        prime_version != 1u || source_count < kPrimeCount)
      throw std::runtime_error("invalid source prime cache header");
    std::vector<std::uint32_t> source(source_count);
    primes_input.read(reinterpret_cast<char*>(source.data()),
                      static_cast<std::streamsize>(source.size() * 4u));
    if (!primes_input || source[0] != 2u || source[1] != 3u ||
        !std::is_sorted(source.begin(), source.end()) ||
        prime_checksum(source) != source_checksum)
      throw std::runtime_error("invalid source prime cache payload");

    std::ifstream artifact(artifact_path, std::ios::binary);
    char artifact_magic[8]{};
    artifact.read(artifact_magic, sizeof(artifact_magic));
    const char expected_artifact_magic[8] =
        {'E','0','3','D','O','Z','0','2'};
    const std::uint32_t version = read_u32(artifact);
    const std::uint32_t prime_count = read_u32(artifact);
    const std::uint32_t tail_first = read_u32(artifact);
    const std::uint32_t crt_count = read_u32(artifact);
    const std::uint32_t rank_count = read_u32(artifact);
    const std::uint32_t scan_end = read_u32(artifact);
    const std::uint32_t drop_count = read_u32(artifact);
    const std::uint32_t marking_kept = read_u32(artifact);
    const std::uint32_t last_prime = read_u32(artifact);
    if (std::memcmp(artifact_magic, expected_artifact_magic, 8) != 0 ||
        version != 2u || prime_count != kPrimeCount ||
        tail_first != kTailFirst || crt_count != 74u ||
        rank_count != 749u || scan_end != 11128u ||
        drop_count != kExpectedDrops ||
        marking_kept != kPrimeCount - 74u - drop_count ||
        last_prime != source[kPrimeCount - 1u])
      throw std::runtime_error("invalid OCC-zero artifact header");
    std::vector<std::uint8_t> dropped(kPrimeCount, 0u);
    std::uint64_t payload_fnv = UINT64_C(14695981039346656037);
    std::uint32_t previous = kTailFirst - 1u;
    for (std::uint32_t record = 0u; record < drop_count; ++record) {
      const std::uint32_t index = read_u32(artifact);
      const std::uint32_t divisor = read_u32(artifact);
      if (index <= previous || index < kTailFirst ||
          index >= kPrimeCount || divisor <= 1u ||
          (divisor & 1u) == 0u)
        throw std::runtime_error("invalid OCC-zero record");
      dropped[index] = 1u;
      previous = index;
      fnv_u32(&payload_fnv, index);
      fnv_u32(&payload_fnv, divisor);
    }
    if (artifact.peek() != std::char_traits<char>::eof() ||
        payload_fnv != kExpectedPayloadFnv)
      throw std::runtime_error("invalid OCC-zero artifact trailer");

    std::vector<std::uint32_t> packed;
    packed.reserve(kPrimeCount - drop_count);
    for (std::uint32_t index = 0u; index < kPrimeCount; ++index)
      if (dropped[index] == 0u)
        packed.push_back(source[index]);
    if (packed.size() != kPrimeCount - drop_count)
      throw std::runtime_error("packed count mismatch");
    const std::string output(output_path);
    const std::string temporary = output + ".tmp";
    if (exists(output) || exists(temporary))
      throw std::runtime_error("output already exists");
    std::ofstream packed_output(temporary.c_str(), std::ios::binary);
    packed_output.write(expected_prime_magic, sizeof(expected_prime_magic));
    write_u32(packed_output, 1u);
    write_u32(packed_output, static_cast<std::uint32_t>(packed.size()));
    const std::uint64_t packed_checksum = prime_checksum(packed);
    write_u64(packed_output, packed_checksum);
    packed_output.write(reinterpret_cast<const char*>(packed.data()),
                        static_cast<std::streamsize>(packed.size() * 4u));
    packed_output.flush();
    if (!packed_output)
      throw std::runtime_error("cannot write packed cache");
    packed_output.close();
    if (std::rename(temporary.c_str(), output.c_str()) != 0) {
      std::remove(temporary.c_str());
      throw std::runtime_error("cannot publish packed cache");
    }
    std::cout << "status=OCC_ZERO_PRIME_CACHE_PASS"
              << " source_count=" << source_count
              << " packed_count=" << packed.size()
              << " dropped=" << drop_count
              << " checksum=" << packed_checksum << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "OCC-zero cache pack failed: " << error.what() << '\n';
    return 1;
  }
}

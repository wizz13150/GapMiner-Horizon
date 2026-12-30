// SPDX-License-Identifier: GPL-3.0-or-later
// Exact host screen for the division-free 16-bit RNS reduction primitive.
//
// For 2 <= m < 2^16 and 0 <= x < 2^32, let mu=floor(2^32/m).
// q=floor(x*mu/2^32) is either floor(x/m) or one less, because
//   0 <= x/m - x*mu/2^32 < x/2^32 < 1.
// Therefore x-q*m is in [0,2m), and one conditional subtraction is exact.
// CUDA maps the high-half product to __umulhi(x, mu); this host screen uses
// the identical integer relation and audits every quotient boundary for every
// modulus frozen in the canonical C0 fixture.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr std::size_t kFixtureBytes = 12784u;
constexpr std::uint64_t kFixtureFnv = UINT64_C(3489417048724089121);
constexpr std::uint64_t kCorpusFnv = UINT64_C(14499467398653917612);
constexpr std::size_t kBaseWords = 50u;
constexpr std::size_t kDirections = 2u;
constexpr std::size_t kConversionBytes = 5702u;
constexpr std::size_t kFirstConversionOffset = 60u;
constexpr std::uint32_t kExpectedRedundant = 64333u;
constexpr std::uint64_t kRandomCasesPerModulus = UINT64_C(100000);
constexpr std::uint32_t kPlaneMaximum = 4161600u;

void require(bool condition, const char* message) {
  if (!condition)
    throw std::runtime_error(message);
}

std::uint16_t load_u16(const std::vector<unsigned char>& bytes,
                       std::size_t offset) {
  require(offset + 2u <= bytes.size(), "fixture u16 out of range");
  return static_cast<std::uint16_t>(bytes[offset]) |
         static_cast<std::uint16_t>(bytes[offset + 1u]) << 8u;
}

std::uint32_t load_u32(const std::vector<unsigned char>& bytes,
                       std::size_t offset) {
  require(offset + 4u <= bytes.size(), "fixture u32 out of range");
  std::uint32_t value = 0u;
  for (unsigned i = 0u; i < 4u; ++i)
    value |= static_cast<std::uint32_t>(bytes[offset + i]) << (8u * i);
  return value;
}

std::uint64_t load_u64(const std::vector<unsigned char>& bytes,
                       std::size_t offset) {
  require(offset + 8u <= bytes.size(), "fixture u64 out of range");
  std::uint64_t value = 0u;
  for (unsigned i = 0u; i < 8u; ++i)
    value |= static_cast<std::uint64_t>(bytes[offset + i]) << (8u * i);
  return value;
}

std::uint64_t fnv_bytes(const std::vector<unsigned char>& bytes) {
  std::uint64_t value = UINT64_C(1469598103934665603);
  for (unsigned char byte : bytes) {
    value ^= byte;
    value *= UINT64_C(1099511628211);
  }
  return value;
}

std::vector<unsigned char> read_file(const char* path) {
  std::ifstream stream(path, std::ios::binary);
  require(static_cast<bool>(stream), "cannot open fixture");
  stream.seekg(0, std::ios::end);
  const std::streamoff length = stream.tellg();
  require(length == static_cast<std::streamoff>(kFixtureBytes),
          "fixture size mismatch");
  stream.seekg(0, std::ios::beg);
  std::vector<unsigned char> bytes(static_cast<std::size_t>(length));
  stream.read(reinterpret_cast<char*>(bytes.data()), length);
  require(stream.gcount() == length, "fixture short read");
  return bytes;
}

std::vector<std::uint32_t> fixture_moduli(
    const std::vector<unsigned char>& bytes) {
  require(std::memcmp(bytes.data(), "E03DRNS1", 8u) == 0,
          "fixture magic mismatch");
  require(load_u32(bytes, 8u) == 1u &&
              load_u32(bytes, 12u) == kBaseWords &&
              load_u32(bytes, 16u) == 64u &&
              load_u32(bytes, 20u) == 4u &&
              load_u64(bytes, 24u) == kCorpusFnv,
          "fixture header mismatch");
  const std::uint32_t redundant = load_u32(bytes, 32u);
  require(redundant == kExpectedRedundant,
          "fixture redundant modulus mismatch");

  std::vector<std::uint32_t> moduli;
  moduli.reserve(kDirections * kBaseWords + 1u);
  for (std::size_t direction = 0u; direction < kDirections; ++direction) {
    const std::size_t base =
        kFirstConversionOffset + direction * kConversionBytes;
    for (std::size_t word = 0u; word < kBaseWords; ++word)
      moduli.push_back(load_u16(bytes, base + 2u * word));
  }
  moduli.push_back(redundant);
  std::sort(moduli.begin(), moduli.end());
  moduli.erase(std::unique(moduli.begin(), moduli.end()), moduli.end());
  require(moduli.size() == 101u, "unexpected distinct modulus count");
  for (std::uint32_t modulus : moduli)
    require(modulus >= 2u && modulus < 65536u,
            "modulus outside reciprocal contract");
  return moduli;
}

std::uint32_t reciprocal32(std::uint32_t modulus) {
  return static_cast<std::uint32_t>(
      (UINT64_C(1) << 32u) / modulus);
}

std::uint32_t reduce_reciprocal(std::uint32_t value,
                                std::uint32_t modulus,
                                std::uint32_t reciprocal) {
  const std::uint32_t quotient = static_cast<std::uint32_t>(
      (static_cast<std::uint64_t>(value) * reciprocal) >> 32u);
  std::uint32_t remainder = value - quotient * modulus;
  if (remainder >= modulus)
    remainder -= modulus;
  return remainder;
}

std::uint32_t mul_reciprocal(std::uint32_t left, std::uint32_t right,
                             std::uint32_t modulus,
                             std::uint32_t reciprocal) {
  return reduce_reciprocal(left * right, modulus, reciprocal);
}

std::uint32_t reduce_tensor_dot(
    const std::array<std::uint32_t, 4>& plane,
    std::uint32_t modulus, std::uint32_t reciprocal) {
  // The original reconstruction is
  // p0 + (p1+p2)*2^8 + p3*2^16.  Reducing each plane first keeps every
  // intermediate below 2^32 for the canonical 16-bit bases and removes the
  // original 64-bit remainder from the exact base-extension hot path.
  const std::uint32_t p0 =
      reduce_reciprocal(plane[0], modulus, reciprocal);
  const std::uint32_t p1 =
      reduce_reciprocal(plane[1], modulus, reciprocal);
  const std::uint32_t p2 =
      reduce_reciprocal(plane[2], modulus, reciprocal);
  const std::uint32_t p3 =
      reduce_reciprocal(plane[3], modulus, reciprocal);
  const std::uint32_t radix16 = 65536u % modulus;
  const std::uint32_t reconstructed =
      p0 + (p1 + p2) * 256u + p3 * radix16;
  return reduce_reciprocal(reconstructed, modulus, reciprocal);
}

std::uint64_t next_random(std::uint64_t& state) {
  state ^= state >> 12u;
  state ^= state << 25u;
  state ^= state >> 27u;
  return state * UINT64_C(2685821657736338717);
}

void digest_u32(std::uint64_t& digest, std::uint32_t value) {
  for (unsigned shift = 0u; shift < 32u; shift += 8u) {
    digest ^= static_cast<unsigned char>((value >> shift) & 0xffu);
    digest *= UINT64_C(1099511628211);
  }
}

int run_main(int argc, char** argv) {
  if (argc != 3 || std::strcmp(argv[1], "--fixture") != 0) {
    std::cerr << "usage: e03d-rns-reciprocal-reduction-screen "
                 "--fixture e03d-rns-c0-fixture.bin\n";
    return 2;
  }
  try {
    const std::vector<unsigned char> bytes = read_file(argv[2]);
    require(fnv_bytes(bytes) == kFixtureFnv, "fixture FNV mismatch");
    const std::vector<std::uint32_t> moduli = fixture_moduli(bytes);

    std::uint64_t boundary_checks = 0u;
    std::uint64_t adversarial_mul_checks = 0u;
    std::uint64_t random_checks = 0u;
    std::uint64_t tensor_dot_checks = 0u;
    std::uint64_t digest = UINT64_C(1469598103934665603);
    std::uint64_t random_state = UINT64_C(0x72534e5253435231);
    for (std::uint32_t modulus : moduli) {
      const std::uint32_t reciprocal = reciprocal32(modulus);
      require(reciprocal != 0u, "zero reciprocal");

      // Audit both sides of every exact quotient transition in [0,2^32).
      const std::uint64_t last_quotient =
          std::numeric_limits<std::uint32_t>::max() / modulus;
      for (std::uint64_t quotient = 0u; quotient <= last_quotient;
           ++quotient) {
        const std::uint64_t transition = quotient * modulus;
        const std::uint32_t at = static_cast<std::uint32_t>(transition);
        require(reduce_reciprocal(at, modulus, reciprocal) ==
                    at % modulus,
                "transition reduction mismatch");
        ++boundary_checks;
        if (transition != 0u) {
          const std::uint32_t before =
              static_cast<std::uint32_t>(transition - 1u);
          require(reduce_reciprocal(before, modulus, reciprocal) ==
                      before % modulus,
                  "pre-transition reduction mismatch");
          ++boundary_checks;
        }
      }
      const std::uint32_t maximum =
          std::numeric_limits<std::uint32_t>::max();
      require(reduce_reciprocal(maximum, modulus, reciprocal) ==
                  maximum % modulus,
              "maximum reduction mismatch");
      ++boundary_checks;

      const std::array<std::uint32_t, 8> adversarial{{
          0u, 1u, 2u, modulus / 2u,
          modulus / 2u + 1u, modulus - 2u, modulus - 1u,
          static_cast<std::uint32_t>((modulus * 3u) / 4u)}};
      for (std::uint32_t left : adversarial) {
        for (std::uint32_t right : adversarial) {
          if (left >= modulus || right >= modulus)
            continue;
          const std::uint32_t observed =
              mul_reciprocal(left, right, modulus, reciprocal);
          const std::uint32_t expected = static_cast<std::uint32_t>(
              static_cast<std::uint64_t>(left) * right % modulus);
          require(observed == expected, "adversarial mul mismatch");
          digest_u32(digest, observed);
          ++adversarial_mul_checks;
        }
      }

      for (std::uint64_t test = 0u; test < kRandomCasesPerModulus;
           ++test) {
        const std::uint32_t value =
            static_cast<std::uint32_t>(next_random(random_state));
        const std::uint32_t observed =
            reduce_reciprocal(value, modulus, reciprocal);
        require(observed == value % modulus, "random reduction mismatch");
        const std::uint32_t left = static_cast<std::uint32_t>(
            next_random(random_state) % modulus);
        const std::uint32_t right = static_cast<std::uint32_t>(
            next_random(random_state) % modulus);
        const std::uint32_t product =
            mul_reciprocal(left, right, modulus, reciprocal);
        require(product == static_cast<std::uint32_t>(
                    static_cast<std::uint64_t>(left) * right % modulus),
                "random mul mismatch");
        digest_u32(digest, observed);
        digest_u32(digest, product);
        random_checks += 2u;

        std::array<std::uint32_t, 4> plane{};
        for (std::uint32_t& value : plane)
          value = static_cast<std::uint32_t>(
              next_random(random_state) % (kPlaneMaximum + 1u));
        const std::uint64_t dot =
            static_cast<std::uint64_t>(plane[0]) +
            (static_cast<std::uint64_t>(plane[1]) + plane[2]) * 256u +
            static_cast<std::uint64_t>(plane[3]) * 65536u;
        const std::uint32_t dot_observed =
            reduce_tensor_dot(plane, modulus, reciprocal);
        require(dot_observed == dot % modulus,
                "tensor dot reduction mismatch");
        digest_u32(digest, dot_observed);
        ++tensor_dot_checks;
      }
    }

    std::cout << "E03D_RNS_RECIPROCAL_SCREEN status=EXACT_PASS"
              << " fixture_fnv64=" << kFixtureFnv
              << " distinct_moduli=" << moduli.size()
              << " min_modulus=" << moduli.front()
              << " max_modulus=" << moduli.back()
              << " boundary_checks=" << boundary_checks
              << " adversarial_mul_checks=" << adversarial_mul_checks
              << " random_checks=" << random_checks
              << " tensor_dot_checks=" << tensor_dot_checks
              << " digest_fnv64=" << digest
              << " reducer_contract=x_u32_m_u16_tensor_dot_u38"
              << " gpu_mapping=umulhi_plus_one_subtract"
              << " exact_claim=1 performance_claim=0"
              << " miner_e2e_claim=0 promotion=0\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "E03D_RNS_RECIPROCAL_SCREEN FAIL " << error.what() << '\n';
    return 1;
  }
}

}  // namespace

int main(int argc, char** argv) { return run_main(argc, argv); }

// SPDX-License-Identifier: GPL-3.0-or-later
// Exact sm_86 CUDA C2 falsifier: hostile correction plus full Fermat exponents.
#include <cuda_runtime.h>
#include <mma.h>

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <bcrypt.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// C1 is immutable evidence.  Keeping it in a private namespace prevents its
// entry point from colliding with C2 while preserving every C0/C1 device byte.
namespace c2_c1_cuda_support {
#include "e03d-fixed-base-rns-tensor-c1.cu"
}

// Import individual immutable C0/C1 declarations, never the nested anonymous
// namespace itself: NVCC's generated MSVC registration stub otherwise sees
// the C1 and C2 anonymous namespaces as the same ambiguous cudafe symbol.
using c2_c1_cuda_support::C1DeviceOutput;
using c2_c1_cuda_support::C1DeviceTrace;
using c2_c1_cuda_support::C1Fixture;
using c2_c1_cuda_support::C1TraceFixture;
using c2_c1_cuda_support::ConversionFixture;
using c2_c1_cuda_support::DeviceAllocation;
using c2_c1_cuda_support::Fixture;
using c2_c1_cuda_support::Reader;
using c2_c1_cuda_support::argument;
using c2_c1_cuda_support::c1_bit_length;
using c2_c1_cuda_support::c1_mod_word;
using c2_c1_cuda_support::c1_parse_fixture;
using c2_c1_cuda_support::c1_read_bytes;
using c2_c1_cuda_support::c1_read_file;
using c2_c1_cuda_support::c1_read_words;
using c2_c1_cuda_support::c1_sha_bytes;
using c2_c1_cuda_support::c1_tensor_convert;
using c2_c1_cuda_support::canonical_uuid;
using c2_c1_cuda_support::cuda_require;
using c2_c1_cuda_support::device_uuid_hex;
using c2_c1_cuda_support::fnv_bytes;
using c2_c1_cuda_support::kBaseWords;
using c2_c1_cuda_support::kC1EndianTag;
using c2_c1_cuda_support::kC1FixtureFnv;
using c2_c1_cuda_support::kC1FixtureSha256;
using c2_c1_cuda_support::kCorpusFnv;
using c2_c1_cuda_support::kDirections;
using c2_c1_cuda_support::kFixtureFnv;
using c2_c1_cuda_support::kFixtureSha256;
using c2_c1_cuda_support::kHostV3Sha256;
using c2_c1_cuda_support::kPaddedWords;
using c2_c1_cuda_support::kPlanes;
using c2_c1_cuda_support::kTile;
using c2_c1_cuda_support::kTileElements;
using c2_c1_cuda_support::kTiles;
using c2_c1_cuda_support::normalize_uuid;
using c2_c1_cuda_support::parse_fixture;
using c2_c1_cuda_support::read_file;
using c2_c1_cuda_support::require;
using c2_c1_cuda_support::sha256_hex;

namespace {

constexpr std::size_t kC2Targets = 8u;
constexpr std::size_t kC2PreludeOperations = 18u;
constexpr std::size_t kC2ExponentBits = 767u;
constexpr std::size_t kC2FullOperations = 1535u;
constexpr std::size_t kC2TargetBytes = 96u;
constexpr std::size_t kC2FixtureBytes = 382570u;
constexpr std::uint64_t kC2FixtureFnv = UINT64_C(4968568846430377004);
constexpr std::uint64_t kC2SelectedFnv = UINT64_C(3042280662765683538);
constexpr std::uint64_t kC2ResultFnv = UINT64_C(6238130924527573881);
constexpr std::uint64_t kC2MontgomeryOperations = UINT64_C(12424);
constexpr std::uint64_t kC2PreludeCorrections = 1u;
constexpr std::uint64_t kC2FullCorrections = 2u;
constexpr std::uint64_t kC2QLifts = 0u;
constexpr std::uint32_t kC2FirstHazard = 2440u;
constexpr std::uint32_t kC2HostileCorpusIndex = 660u;
constexpr std::uint32_t kC2HostileOperation = 10u;
constexpr char kC2FixtureSha256[] =
    "e0232cd9ae88bc08b385e3bbab61b3d6d4f91056545003a48acb2c72f11f7a12";
constexpr char kC1CudaSourceSha256[] =
    "b0fcc709c7980cd6f127dbfee679e99e76889564c5783d3496d200d8c2b22a46";
constexpr std::array<std::uint32_t, kC2Targets> kC2CorpusIndices = {
    0u, 254u, 660u, 815u, 1090u, 1350u, 1598u, 1894u};

struct C2DigestFixture {
  std::uint64_t first = 0;
  std::uint64_t second = 0;
  std::uint32_t corrected = 0;
  std::uint32_t kind = 0;
};

struct C2TargetFixture {
  std::uint32_t corpus_index = 0;
  std::uint32_t row = 0;
  std::uint32_t hazard = 0;
  std::uint32_t offset = 0;
  std::uint32_t bit_length = 0;
  std::array<unsigned char, kC2TargetBytes> modulus_le{};
  std::array<unsigned char, kC2TargetBytes> exponent_le{};
  std::array<std::uint16_t, kBaseWords> neg_p_inverse_m{};
  std::array<std::uint16_t, kBaseWords> modulus_n{};
  std::uint16_t modulus_redundant = 0;
  std::array<std::uint16_t, kBaseWords> mont_one_m{};
  std::array<std::uint16_t, kBaseWords> mont_one_n{};
  std::uint16_t mont_one_redundant = 0;
  std::array<std::uint16_t, kBaseWords> mont_two_m{};
  std::array<std::uint16_t, kBaseWords> mont_two_n{};
  std::uint16_t mont_two_redundant = 0;
  std::array<std::uint16_t, kBaseWords> final_m{};
  std::array<std::uint16_t, kBaseWords> final_n{};
  std::uint16_t final_redundant = 0;
  std::array<unsigned char, kC2TargetBytes> final_gmp_le{};
  std::array<unsigned char, kC2TargetBytes> final_representative_le{};
  std::array<C1TraceFixture, kC2PreludeOperations> prelude{};
  std::array<C2DigestFixture, kC2FullOperations> full{};
  bool euler_pass = false;
};

struct C2Fixture {
  std::uint64_t selected_fnv = 0;
  std::uint64_t result_fnv = 0;
  std::uint64_t montgomery_operations = 0;
  std::uint64_t prelude_corrections = 0;
  std::uint64_t full_corrections = 0;
  std::uint64_t prelude_q_lifts = 0;
  std::uint64_t full_q_lifts = 0;
  std::uint32_t redundant = 0;
  std::array<std::uint16_t, kBaseWords> inverse_m_n{};
  std::uint16_t inverse_m_redundant = 0;
  std::array<C2TargetFixture, kC2Targets> target{};
  std::uint64_t euler_passes = 0;
};

std::vector<unsigned char> c2_read_file(const char* path) {
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  require(stream.good(), "C2 fixture open failed");
  const std::streamoff length = stream.tellg();
  require(length >= 0 && static_cast<std::uint64_t>(length) == kC2FixtureBytes,
          "C2 fixture length mismatch");
  stream.seekg(0);
  std::vector<unsigned char> bytes(static_cast<std::size_t>(length));
  stream.read(reinterpret_cast<char*>(bytes.data()), length);
  require(stream.good(), "C2 fixture read failed");
  return bytes;
}

int c2_compare_le(const std::array<unsigned char, kC2TargetBytes>& left,
                  const std::array<unsigned char, kC2TargetBytes>& right) {
  for (std::size_t i = kC2TargetBytes; i > 0u; --i) {
    if (left[i - 1u] < right[i - 1u])
      return -1;
    if (left[i - 1u] > right[i - 1u])
      return 1;
  }
  return 0;
}

bool c2_add_le(std::array<unsigned char, kC2TargetBytes>& value,
               const std::array<unsigned char, kC2TargetBytes>& addend) {
  unsigned carry = 0u;
  for (std::size_t i = 0; i < kC2TargetBytes; ++i) {
    const unsigned sum = static_cast<unsigned>(value[i]) + addend[i] + carry;
    value[i] = static_cast<unsigned char>(sum & 0xffu);
    carry = sum >> 8u;
  }
  return carry != 0u;
}

std::array<unsigned char, kC2TargetBytes> c2_exponent_from_modulus(
    const std::array<unsigned char, kC2TargetBytes>& modulus) {
  std::array<unsigned char, kC2TargetBytes> out = modulus;
  unsigned borrow = 1u;
  for (std::size_t i = 0; i < out.size() && borrow != 0u; ++i) {
    const unsigned value = out[i];
    out[i] = static_cast<unsigned char>((value - borrow) & 0xffu);
    borrow = value < borrow ? 1u : 0u;
  }
  require(borrow == 0u, "C2 exponent subtraction underflow");
  unsigned carry = 0u;
  for (std::size_t i = out.size(); i > 0u; --i) {
    const unsigned value = out[i - 1u];
    out[i - 1u] = static_cast<unsigned char>((value >> 1u) | (carry << 7u));
    carry = value & 1u;
  }
  require(carry == 0u, "C2 exponent parity mismatch");
  return out;
}

bool c2_bit(const std::array<unsigned char, kC2TargetBytes>& value,
            std::size_t bit) {
  return ((value[bit >> 3u] >> (bit & 7u)) & 1u) != 0u;
}

std::uint64_t c2_fnv_mpz_le(
    std::uint64_t hash,
    const std::array<unsigned char, kC2TargetBytes>& value) {
  std::size_t count = value.size();
  while (count != 0u && value[count - 1u] == 0u)
    --count;
  for (unsigned shift = 0; shift < 8u; ++shift) {
    hash ^= static_cast<std::uint64_t>((count >> (shift * 8u)) & 0xffu);
    hash *= UINT64_C(1099511628211);
  }
  for (std::size_t i = count; i > 0u; --i) {
    hash ^= value[i - 1u];
    hash *= UINT64_C(1099511628211);
  }
  return hash;
}

std::array<unsigned char, kC2TargetBytes> c2_modulus_minus_one(
    const std::array<unsigned char, kC2TargetBytes>& modulus) {
  std::array<unsigned char, kC2TargetBytes> out = modulus;
  unsigned borrow = 1u;
  for (std::size_t i = 0; i < out.size() && borrow != 0u; ++i) {
    const unsigned value = out[i];
    out[i] = static_cast<unsigned char>((value - borrow) & 0xffu);
    borrow = value < borrow ? 1u : 0u;
  }
  require(borrow == 0u, "C2 modulus-minus-one underflow");
  return out;
}

bool c2_validate_terminal(C2TargetFixture& target, const Fixture& c0,
                          std::uint32_t redundant) {
  require(c2_compare_le(target.final_gmp_le, target.modulus_le) < 0,
          "C2 GMP terminal outside modulus");
  std::array<unsigned char, kC2TargetBytes> lifted = target.final_gmp_le;
  bool representative_match = false;
  for (unsigned multiple = 0u; multiple < 3u; ++multiple) {
    if (lifted == target.final_representative_le) {
      representative_match = true;
      break;
    }
    if (multiple != 2u)
      require(!c2_add_le(lifted, target.modulus_le),
              "C2 terminal representative exceeds fixture width");
  }
  require(representative_match,
          "C2 representative is not GMP, GMP+p or GMP+2p");
  for (std::size_t i = 0; i < kBaseWords; ++i) {
    require(target.final_m[i] == c1_mod_word(
                target.final_representative_le,
                c0.conversion[0].input_moduli[i]) &&
            target.final_n[i] == c1_mod_word(
                target.final_representative_le,
                c0.conversion[1].input_moduli[i]),
            "C2 terminal RNS residue mismatch");
  }
  require(target.final_redundant ==
              c1_mod_word(target.final_representative_le, redundant),
          "C2 terminal redundant residue mismatch");

  std::array<unsigned char, kC2TargetBytes> expected{};
  const unsigned modulus_mod8 = target.modulus_le[0] & 7u;
  if (modulus_mod8 == 1u || modulus_mod8 == 7u)
    expected[0] = 1u;
  else
    expected = c2_modulus_minus_one(target.modulus_le);
  return target.final_gmp_le == expected;
}

std::uint32_t c2_expected_kind(const C2TargetFixture& target,
                               std::size_t operation) {
  if (operation + 1u == kC2FullOperations)
    return 2u;
  if ((operation & 1u) == 0u)
    return 0u;
  const std::size_t pair = operation >> 1u;
  const std::size_t bit = kC2ExponentBits - 1u - pair;
  return c2_bit(target.exponent_le, bit) ? 1u : 3u;
}

void c2_parse_fixture(const std::vector<unsigned char>& bytes,
                      const Fixture& c0, C2Fixture& fixture) {
  Reader reader{bytes};
  reader.need(8u);
  require(std::memcmp(bytes.data(), "E03DRNC2", 8u) == 0,
          "C2 fixture magic mismatch");
  reader.offset += 8u;
  require(reader.u32() == 1u, "C2 fixture version mismatch");
  require(reader.u32() == kC1EndianTag, "C2 endian tag mismatch");
  require(reader.u32() == kBaseWords && reader.u32() == kPaddedWords,
          "C2 RNS word geometry mismatch");
  require(reader.u32() == kC2Targets &&
          reader.u32() == kC2PreludeOperations &&
          reader.u32() == kC2ExponentBits &&
          reader.u32() == kC2FullOperations,
          "C2 target/operation geometry mismatch");
  require(reader.u32() == kC2FirstHazard &&
          reader.u32() == kC2TargetBytes &&
          reader.u32() == kC2HostileCorpusIndex &&
          reader.u32() == kC2HostileOperation,
          "C2 corpus/hostile header mismatch");
  require(reader.u64() == kCorpusFnv, "C2 corpus identity mismatch");
  fixture.selected_fnv = reader.u64();
  fixture.result_fnv = reader.u64();
  fixture.montgomery_operations = reader.u64();
  fixture.prelude_corrections = reader.u64();
  fixture.full_corrections = reader.u64();
  fixture.prelude_q_lifts = reader.u64();
  fixture.full_q_lifts = reader.u64();
  require(fixture.selected_fnv == kC2SelectedFnv &&
          fixture.result_fnv == kC2ResultFnv &&
          fixture.montgomery_operations == kC2MontgomeryOperations &&
          fixture.prelude_corrections == kC2PreludeCorrections &&
          fixture.full_corrections == kC2FullCorrections &&
          fixture.prelude_q_lifts == kC2QLifts &&
          fixture.full_q_lifts == kC2QLifts,
          "C2 identity/count header mismatch");
  require(reader.u64() == kFixtureFnv, "C2 C0 FNV link mismatch");
  std::array<unsigned char, 32> observed_sha{};
  c1_read_bytes(reader, observed_sha);
  require(observed_sha == c1_sha_bytes(kFixtureSha256),
          "C2 C0 SHA link mismatch");
  c1_read_bytes(reader, observed_sha);
  require(observed_sha == c1_sha_bytes(kC1FixtureSha256),
          "C2 C1 fixture SHA link mismatch");
  c1_read_bytes(reader, observed_sha);
  require(observed_sha == c1_sha_bytes(kHostV3Sha256),
          "C2 host-v3 SHA link mismatch");
  c1_read_bytes(reader, observed_sha);
  require(observed_sha == c1_sha_bytes(kC1CudaSourceSha256),
          "C2 C1 CUDA SHA link mismatch");
  fixture.redundant = reader.u32();
  require(fixture.redundant == c0.redundant,
          "C2 redundant modulus mismatch");
  c1_read_words(reader, fixture.inverse_m_n);
  fixture.inverse_m_redundant = reader.u16();
  for (std::size_t i = 0; i < kBaseWords; ++i) {
    const std::uint32_t n = c0.conversion[1].input_moduli[i];
    require(fixture.inverse_m_n[i] < n &&
            static_cast<std::uint64_t>(fixture.inverse_m_n[i]) *
                c0.conversion[0].product_out[i] % n == 1u,
            "C2 M inverse in N mismatch");
  }
  require(static_cast<std::uint64_t>(fixture.inverse_m_redundant) *
              c0.conversion[0].product_redundant % fixture.redundant == 1u,
          "C2 M inverse in redundant mismatch");

  std::uint64_t selected_fnv = UINT64_C(1469598103934665603);
  std::uint64_t result_fnv = UINT64_C(1469598103934665603);
  std::uint64_t parsed_prelude_corrections = 0u;
  std::uint64_t parsed_full_corrections = 0u;
  std::uint64_t parsed_prelude_lifts = 0u;
  for (std::size_t target_index = 0; target_index < kC2Targets;
       ++target_index) {
    C2TargetFixture& target = fixture.target[target_index];
    target.corpus_index = reader.u32();
    target.row = reader.u32();
    target.hazard = reader.u32();
    target.offset = reader.u32();
    target.bit_length = reader.u32();
    require(reader.u32() == 0u, "C2 target reserved word mismatch");
    c1_read_bytes(reader, target.modulus_le);
    c1_read_bytes(reader, target.exponent_le);
    c1_read_words(reader, target.neg_p_inverse_m);
    c1_read_words(reader, target.modulus_n);
    target.modulus_redundant = reader.u16();
    c1_read_words(reader, target.mont_one_m);
    c1_read_words(reader, target.mont_one_n);
    target.mont_one_redundant = reader.u16();
    c1_read_words(reader, target.mont_two_m);
    c1_read_words(reader, target.mont_two_n);
    target.mont_two_redundant = reader.u16();
    c1_read_words(reader, target.final_m);
    c1_read_words(reader, target.final_n);
    target.final_redundant = reader.u16();
    c1_read_bytes(reader, target.final_gmp_le);
    c1_read_bytes(reader, target.final_representative_le);
    require(target.corpus_index == kC2CorpusIndices[target_index] &&
            target.row == target_index &&
            target.hazard == kC2FirstHazard + target_index &&
            target.offset >= 1u && target.offset < 11128u &&
            target.bit_length == 768u &&
            c1_bit_length(target.modulus_le) == 768u &&
            c1_bit_length(target.exponent_le) == kC2ExponentBits &&
            (target.modulus_le[0] & 1u) != 0u &&
            target.exponent_le == c2_exponent_from_modulus(target.modulus_le),
            "C2 target identity/exponent mismatch");
    selected_fnv = c2_fnv_mpz_le(selected_fnv, target.modulus_le);
    result_fnv = c2_fnv_mpz_le(result_fnv, target.final_gmp_le);

    for (std::size_t i = 0; i < kBaseWords; ++i) {
      const std::uint32_t m = c0.conversion[0].input_moduli[i];
      const std::uint32_t n = c0.conversion[1].input_moduli[i];
      const std::uint32_t p_m = c1_mod_word(target.modulus_le, m);
      require(p_m != 0u && target.neg_p_inverse_m[i] < m &&
              static_cast<std::uint64_t>(p_m) *
                  target.neg_p_inverse_m[i] % m == m - 1u &&
              target.modulus_n[i] == c1_mod_word(target.modulus_le, n) &&
              target.mont_one_m[i] < m && target.mont_one_n[i] < n &&
              target.mont_two_m[i] < m && target.mont_two_n[i] < n &&
              target.final_m[i] < m && target.final_n[i] < n,
              "C2 target residue/inverse mismatch");
    }
    require(target.modulus_redundant ==
                c1_mod_word(target.modulus_le, fixture.redundant) &&
            target.modulus_redundant != 0u &&
            target.mont_one_redundant < fixture.redundant &&
            target.mont_two_redundant < fixture.redundant &&
            target.final_redundant < fixture.redundant,
            "C2 target redundant residue mismatch");

    for (std::size_t operation = 0; operation < kC2PreludeOperations;
         ++operation) {
      C1TraceFixture& trace = target.prelude[operation];
      trace.operation = reader.u32();
      trace.kind = reader.u32();
      trace.q_quotient = reader.u64();
      trace.c_quotient = reader.u64();
      trace.q_lifted = reader.u32();
      trace.c_corrected = reader.u32();
      c1_read_words(reader, trace.q_m);
      c1_read_words(reader, trace.q_n);
      trace.q_redundant = reader.u16();
      c1_read_words(reader, trace.c_n);
      trace.c_redundant = reader.u16();
      c1_read_words(reader, trace.c_m_uncorrected);
      trace.c_uncorrected_redundant = reader.u16();
      c1_read_words(reader, trace.c_m_final);
      trace.c_final_redundant = reader.u16();
      const std::uint32_t expected_kind = operation < 16u ? 0u :
          (operation == 16u ? 1u : 2u);
      require(trace.operation == operation && trace.kind == expected_kind &&
              trace.q_lifted <= 1u && trace.c_corrected <= 1u,
              "C2 prelude operation/branch mismatch");
      parsed_prelude_lifts += trace.q_lifted;
      parsed_prelude_corrections += trace.c_corrected;
      for (std::size_t i = 0; i < kBaseWords; ++i) {
        const std::uint32_t m = c0.conversion[0].input_moduli[i];
        const std::uint32_t n = c0.conversion[1].input_moduli[i];
        require(trace.q_m[i] < m && trace.q_n[i] < n &&
                trace.c_n[i] < n && trace.c_m_uncorrected[i] < m &&
                trace.c_m_final[i] < m,
                "C2 prelude residue out of range");
      }
      require(trace.q_redundant < fixture.redundant &&
              trace.c_redundant < fixture.redundant &&
              trace.c_uncorrected_redundant < fixture.redundant &&
              trace.c_final_redundant == trace.c_redundant,
              "C2 prelude redundant mismatch");
    }
    require((target_index == 2u ?
                target.prelude[kC2HostileOperation].c_corrected : 0u) ==
                (target_index == 2u ? 1u : 0u),
            "C2 hostile correction mismatch");

    for (std::size_t operation = 0; operation < kC2FullOperations;
         ++operation) {
      C2DigestFixture& digest = target.full[operation];
      digest.first = reader.u64();
      digest.second = reader.u64();
      digest.corrected = reader.u32();
      digest.kind = reader.u32();
      require(digest.first != 0u && digest.second != 0u &&
              digest.corrected <= 1u &&
              digest.kind == c2_expected_kind(target, operation),
              "C2 full digest/kind mismatch");
      parsed_full_corrections += digest.corrected;
      const bool expected_correction =
          target_index == 7u && (operation == 782u || operation == 783u);
      require((digest.corrected != 0u) == expected_correction,
              "C2 natural correction location mismatch");
    }
    target.euler_pass = c2_validate_terminal(target, c0, fixture.redundant);
    fixture.euler_passes += target.euler_pass ? 1u : 0u;
  }
  require(selected_fnv == fixture.selected_fnv &&
          result_fnv == fixture.result_fnv &&
          parsed_prelude_corrections == fixture.prelude_corrections &&
          parsed_full_corrections == fixture.full_corrections &&
          parsed_prelude_lifts == fixture.prelude_q_lifts,
          "C2 parsed identity/branch conservation mismatch");
  require(reader.offset == bytes.size(), "C2 fixture trailing bytes");
}

struct C2DeviceTarget {
  std::uint16_t neg_p_inverse_m[kPaddedWords];
  std::uint16_t modulus_n[kPaddedWords];
  std::uint16_t modulus_redundant;
  std::uint16_t mont_one_m[kPaddedWords];
  std::uint16_t mont_one_n[kPaddedWords];
  std::uint16_t mont_one_redundant;
  std::uint16_t mont_two_m[kPaddedWords];
  std::uint16_t mont_two_n[kPaddedWords];
  std::uint16_t mont_two_redundant;
  unsigned char exponent_le[kC2TargetBytes];
};

struct C2DeviceInput {
  std::uint16_t inverse_m_n[kPaddedWords];
  std::uint16_t inverse_m_redundant;
  C2DeviceTarget target[kC2Targets];
};

struct C2DeviceDigest {
  std::uint64_t first;
  std::uint64_t second;
  std::uint32_t corrected;
  std::uint32_t kind;
};
static_assert(sizeof(C2DeviceDigest) == 24u, "C2 digest ABI mismatch");

struct C2DeviceOutput {
  C1DeviceOutput prelude;
  C2DeviceDigest full[kC2Targets][kC2FullOperations];
  std::uint16_t final_m[kC2Targets][kBaseWords];
  std::uint16_t final_n[kC2Targets][kBaseWords];
  std::uint16_t final_redundant[kC2Targets];
  std::uint64_t generated_operations;
  std::uint64_t terminal_operations;
  std::uint64_t prelude_corrections;
  std::uint64_t full_corrections;
};

struct __align__(32) C2Shared {
  unsigned char a_tiles[2u * kTiles * kTileElements];
  int sums[kPlanes * kTile * kPaddedWords];
  std::uint16_t state_m[kC2Targets][kPaddedWords];
  std::uint16_t state_n[kC2Targets][kPaddedWords];
  std::uint16_t base_m[kC2Targets][kPaddedWords];
  std::uint16_t base_n[kC2Targets][kPaddedWords];
  std::uint16_t q_m[kC2Targets][kPaddedWords];
  std::uint16_t q_n[kC2Targets][kPaddedWords];
  std::uint16_t c_n[kC2Targets][kPaddedWords];
  std::uint16_t c_m_raw[kC2Targets][kPaddedWords];
  std::uint16_t c_m_final[kC2Targets][kPaddedWords];
  std::uint16_t state_r[kC2Targets];
  std::uint16_t base_r[kC2Targets];
  std::uint16_t q_r[kC2Targets];
  std::uint16_t c_r[kC2Targets];
  std::uint16_t c_m_raw_r[kC2Targets];
  std::uint16_t c_m_final_r[kC2Targets];
  std::uint64_t q_quotients[kC2Targets];
  std::uint64_t quotients[kC2Targets];
  std::uint32_t corrected[kC2Targets];
};
static_assert(sizeof(C2Shared) == 27904u, "C2 shared ABI mismatch");

__device__ __forceinline__ std::uint64_t c2_rotate_left_device(
    std::uint64_t value, unsigned count) {
  return (value << count) | (value >> (64u - count));
}

__device__ __forceinline__ void c2_mix_device(
    std::uint64_t& first, std::uint64_t& second, std::uint64_t value) {
  first ^= value + UINT64_C(0x9e3779b97f4a7c15) +
           (first << 6u) + (first >> 2u);
  first *= UINT64_C(1099511628211);
  second ^= value * UINT64_C(0xd6e8feb86659fd93);
  second = c2_rotate_left_device(second, 27u) *
               UINT64_C(0x94d049bb133111eb) +
           UINT64_C(0x2545f4914f6cdd1d);
}

__device__ __forceinline__ unsigned c2_operation_kind_device(
    bool full, std::size_t operation, std::size_t target,
    const C2DeviceInput* input) {
  if (!full)
    return operation < 16u ? 0u : (operation == 16u ? 1u : 2u);
  if (operation + 1u == kC2FullOperations)
    return 2u;
  if ((operation & 1u) == 0u)
    return 0u;
  const std::size_t pair = operation >> 1u;
  const std::size_t bit = kC2ExponentBits - 1u - pair;
  return ((input->target[target].exponent_le[bit >> 3u] >> (bit & 7u)) &
          1u) != 0u ? 1u : 3u;
}

__device__ __forceinline__ void c2_store_full_digest(
    std::size_t target, std::size_t operation, unsigned kind,
    std::uint64_t q_quotient, const C2Shared& shared,
    C2DeviceDigest& digest) {
  digest.first = UINT64_C(1469598103934665603);
  digest.second = UINT64_C(0x6a09e667f3bcc909);
  digest.corrected = shared.corrected[target];
  digest.kind = kind;
  c2_mix_device(digest.first, digest.second, target);
  c2_mix_device(digest.first, digest.second, operation);
  c2_mix_device(digest.first, digest.second, kind);
  c2_mix_device(digest.first, digest.second, q_quotient);
  c2_mix_device(digest.first, digest.second, shared.quotients[target]);
  c2_mix_device(digest.first, digest.second, shared.corrected[target]);
  for (std::size_t i = 0; i < kBaseWords; ++i)
    c2_mix_device(digest.first, digest.second, shared.q_m[target][i]);
  for (std::size_t i = 0; i < kBaseWords; ++i)
    c2_mix_device(digest.first, digest.second, shared.q_n[target][i]);
  c2_mix_device(digest.first, digest.second, shared.q_r[target]);
  for (std::size_t i = 0; i < kBaseWords; ++i)
    c2_mix_device(digest.first, digest.second, shared.c_n[target][i]);
  c2_mix_device(digest.first, digest.second, shared.c_r[target]);
  for (std::size_t i = 0; i < kBaseWords; ++i)
    c2_mix_device(digest.first, digest.second, shared.c_m_raw[target][i]);
  c2_mix_device(digest.first, digest.second, shared.c_m_raw_r[target]);
  for (std::size_t i = 0; i < kBaseWords; ++i)
    c2_mix_device(digest.first, digest.second, shared.c_m_final[target][i]);
  c2_mix_device(digest.first, digest.second, shared.c_m_final_r[target]);
}

__device__ void c2_montgomery_step(
    bool full, std::size_t operation, const unsigned char* b_tiles,
    const std::uint64_t* weights, const std::uint16_t* output_moduli,
    const std::uint16_t* product_out, std::uint16_t redundant_modulus,
  const C2DeviceInput* input, C2Shared& shared, C2DeviceOutput* output) {
  const unsigned lane = threadIdx.x & 31u;
  if (lane == 0u) {
    output->generated_operations += kC2Targets;
    for (std::size_t target = 0; target < kC2Targets; ++target) {
      const unsigned kind = c2_operation_kind_device(
          full, operation, target, input);
      const C2DeviceTarget& parameters = input->target[target];
      for (std::size_t i = 0; i < kBaseWords; ++i) {
        const std::uint32_t m = output_moduli[kPaddedWords + i];
        const std::uint32_t n = output_moduli[i];
        const std::uint16_t right_m = kind == 0u ?
            shared.state_m[target][i] :
            (kind == 1u ? parameters.mont_two_m[i] :
             (kind == 2u ? 1u : shared.base_m[target][i]));
        const std::uint16_t right_n = kind == 0u ?
            shared.state_n[target][i] :
            (kind == 1u ? parameters.mont_two_n[i] :
             (kind == 2u ? 1u : shared.base_n[target][i]));
        if (shared.state_m[target][i] >= m || right_m >= m ||
            shared.state_n[target][i] >= n || right_n >= n ||
            parameters.neg_p_inverse_m[i] >= m ||
            parameters.modulus_n[i] >= n)
          output->prelude.error_mask |= 16u;
        shared.q_m[target][i] = static_cast<std::uint16_t>(
            (static_cast<std::uint64_t>(shared.state_m[target][i]) *
                 right_m % m) *
            parameters.neg_p_inverse_m[i] % m);
      }
    }
  }
  __syncwarp();

  c1_tensor_convert(
      0u, &shared.q_m[0][0], nullptr, false, b_tiles, weights,
      output_moduli, product_out, redundant_modulus, shared.a_tiles,
      shared.sums, &shared.q_n[0][0], shared.q_r, &shared.q_n[0][0],
      shared.q_r, shared.quotients, shared.corrected, &output->prelude);
  if (lane == 0u) {
    for (std::size_t target = 0; target < kC2Targets; ++target) {
      shared.q_quotients[target] = shared.quotients[target];
      const unsigned kind = c2_operation_kind_device(
          full, operation, target, input);
      const C2DeviceTarget& parameters = input->target[target];
      const std::uint16_t right_r = kind == 0u ? shared.state_r[target] :
          (kind == 1u ? parameters.mont_two_redundant :
           (kind == 2u ? 1u : shared.base_r[target]));
      for (std::size_t i = 0; i < kBaseWords; ++i) {
        const std::uint32_t n = output_moduli[i];
        const std::uint16_t right_n = kind == 0u ?
            shared.state_n[target][i] :
            (kind == 1u ? parameters.mont_two_n[i] :
             (kind == 2u ? 1u : shared.base_n[target][i]));
        const std::uint64_t ab =
            static_cast<std::uint64_t>(shared.state_n[target][i]) *
            right_n % n;
        const std::uint64_t qp =
            static_cast<std::uint64_t>(shared.q_n[target][i]) *
            parameters.modulus_n[i] % n;
        shared.c_n[target][i] = static_cast<std::uint16_t>(
            ((ab + qp) % n) * input->inverse_m_n[i] % n);
      }
      const std::uint64_t ab_r =
          static_cast<std::uint64_t>(shared.state_r[target]) * right_r %
          redundant_modulus;
      const std::uint64_t qp_r =
          static_cast<std::uint64_t>(shared.q_r[target]) *
          parameters.modulus_redundant % redundant_modulus;
      shared.c_r[target] = static_cast<std::uint16_t>(
          ((ab_r + qp_r) % redundant_modulus) *
          input->inverse_m_redundant % redundant_modulus);
    }
  }
  __syncwarp();

  c1_tensor_convert(
      1u, &shared.c_n[0][0], shared.c_r, true, b_tiles, weights,
      output_moduli, product_out, redundant_modulus, shared.a_tiles,
      shared.sums, &shared.c_m_raw[0][0], shared.c_m_raw_r,
      &shared.c_m_final[0][0], shared.c_m_final_r, shared.quotients,
      shared.corrected, &output->prelude);
  if (lane == 0u) {
    for (std::size_t target = 0; target < kC2Targets; ++target) {
      const unsigned kind = c2_operation_kind_device(
          full, operation, target, input);
      if (!full) {
        C1DeviceTrace& trace = output->prelude.trace[target][operation];
        trace.q_quotient = shared.q_quotients[target];
        trace.c_quotient = shared.quotients[target];
        trace.q_redundant = shared.q_r[target];
        trace.c_redundant = shared.c_r[target];
        trace.c_uncorrected_redundant = shared.c_m_raw_r[target];
        trace.c_corrected = shared.corrected[target];
        trace.c_final_redundant = shared.c_m_final_r[target];
        for (std::size_t i = 0; i < kBaseWords; ++i) {
          trace.q_m[i] = shared.q_m[target][i];
          trace.q_n[i] = shared.q_n[target][i];
          trace.c_n[i] = shared.c_n[target][i];
          trace.c_m_uncorrected[i] = shared.c_m_raw[target][i];
          trace.c_m_final[i] = shared.c_m_final[target][i];
        }
        output->prelude_corrections += shared.corrected[target];
      } else {
        c2_store_full_digest(target, operation, kind,
                             shared.q_quotients[target],
                             shared, output->full[target][operation]);
        output->full_corrections += shared.corrected[target];
      }
      for (std::size_t i = 0; i < kBaseWords; ++i) {
        shared.state_m[target][i] = shared.c_m_final[target][i];
        shared.state_n[target][i] = shared.c_n[target][i];
      }
      shared.state_r[target] = shared.c_r[target];
    }
    output->terminal_operations += kC2Targets;
  }
  __syncwarp();
}

__global__ void rns_tensor_c2_kernel(
    const unsigned char* b_tiles, const std::uint64_t* weights,
    const std::uint16_t* output_moduli, const std::uint16_t* product_out,
    std::uint16_t redundant_modulus, const C2DeviceInput* input,
    C2DeviceOutput* output) {
  if (blockIdx.x != 0u || threadIdx.x >= 32u)
    return;
  const unsigned lane = threadIdx.x & 31u;
  __shared__ C2Shared shared;

  if (lane == 0u) {
    for (std::size_t target = 0; target < kC2Targets; ++target) {
      shared.state_r[target] = input->target[target].mont_two_redundant;
      for (std::size_t i = 0; i < kPaddedWords; ++i) {
        shared.state_m[target][i] = input->target[target].mont_two_m[i];
        shared.state_n[target][i] = input->target[target].mont_two_n[i];
      }
    }
  }
  __syncwarp();
  for (std::size_t operation = 0; operation < kC2PreludeOperations;
       ++operation)
    c2_montgomery_step(false, operation, b_tiles, weights, output_moduli,
                       product_out, redundant_modulus, input, shared, output);

  if (lane == 0u) {
    for (std::size_t target = 0; target < kC2Targets; ++target) {
      shared.state_r[target] = input->target[target].mont_one_redundant;
      shared.base_r[target] = input->target[target].mont_one_redundant;
      for (std::size_t i = 0; i < kPaddedWords; ++i) {
        shared.state_m[target][i] = input->target[target].mont_one_m[i];
        shared.state_n[target][i] = input->target[target].mont_one_n[i];
        shared.base_m[target][i] = input->target[target].mont_one_m[i];
        shared.base_n[target][i] = input->target[target].mont_one_n[i];
      }
    }
  }
  __syncwarp();
  for (std::size_t operation = 0; operation < kC2FullOperations;
       ++operation)
    c2_montgomery_step(true, operation, b_tiles, weights, output_moduli,
                       product_out, redundant_modulus, input, shared, output);

  if (lane == 0u) {
    for (std::size_t target = 0; target < kC2Targets; ++target) {
      output->final_redundant[target] = shared.state_r[target];
      for (std::size_t i = 0; i < kBaseWords; ++i) {
        output->final_m[target][i] = shared.state_m[target][i];
        output->final_n[target][i] = shared.state_n[target][i];
      }
    }
  }
}

template <typename T, std::size_t N>
void c2_copy_padded(T (&destination)[kPaddedWords],
                    const std::array<T, N>& source) {
  static_assert(N == kBaseWords, "C2 padded source arity");
  std::fill(std::begin(destination), std::end(destination), T{});
  std::copy(source.begin(), source.end(), destination);
}

}  // namespace

int main(int argc, char** argv) {
  const char* c0_path = argument(argc, argv, "--c0-fixture");
  const char* c1_path = argument(argc, argv, "--c1-fixture");
  const char* c2_path = argument(argc, argv, "--c2-fixture");
  const char* expected_c0 = argument(argc, argv, "--expected-c0-sha256");
  const char* expected_c1 = argument(argc, argv, "--expected-c1-sha256");
  const char* expected_c2 = argument(argc, argv, "--expected-c2-sha256");
  const char* expected_uuid_arg = argument(argc, argv, "--expected-uuid");
  if (c0_path == nullptr || c1_path == nullptr || c2_path == nullptr ||
      expected_c0 == nullptr || expected_c1 == nullptr ||
      expected_c2 == nullptr || expected_uuid_arg == nullptr) {
    std::cerr << "usage: e03d-fixed-base-rns-tensor-c2 "
                 "--c0-fixture FILE --expected-c0-sha256 HEX "
                 "--c1-fixture FILE --expected-c1-sha256 HEX "
                 "--c2-fixture FILE --expected-c2-sha256 HEX "
                 "--expected-uuid GPU-UUID\n";
    return 2;
  }
  try {
    require(std::string(expected_c0) == kFixtureSha256 &&
            std::string(expected_c1) == kC1FixtureSha256 &&
            std::string(expected_c2) == kC2FixtureSha256,
            "caller fixture SHA differs from compiled authority");
    const std::vector<unsigned char> c0_bytes = read_file(c0_path);
    require(sha256_hex(c0_bytes) == kFixtureSha256 &&
            fnv_bytes(c0_bytes) == kFixtureFnv,
            "C0 fixture content mismatch");
    const Fixture c0 = parse_fixture(c0_bytes);
    const std::vector<unsigned char> c1_bytes = c1_read_file(c1_path);
    require(sha256_hex(c1_bytes) == kC1FixtureSha256 &&
            fnv_bytes(c1_bytes) == kC1FixtureFnv,
            "C1 fixture content mismatch");
    const C1Fixture c1 = c1_parse_fixture(c1_bytes, c0);
    (void)c1;
    const std::vector<unsigned char> c2_bytes = c2_read_file(c2_path);
    require(sha256_hex(c2_bytes) == kC2FixtureSha256 &&
            fnv_bytes(c2_bytes) == kC2FixtureFnv,
            "C2 fixture content mismatch");
    auto c2_storage = std::make_unique<C2Fixture>();
    c2_parse_fixture(c2_bytes, c0, *c2_storage);
    const C2Fixture& c2 = *c2_storage;

    int device_count = 0;
    cuda_require(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
    require(device_count == 1,
            "C2 requires exactly one CUDA_VISIBLE_DEVICES device");
    cudaDeviceProp properties{};
    cuda_require(cudaGetDeviceProperties(&properties, 0),
                 "cudaGetDeviceProperties");
    require(properties.major == 8 && properties.minor == 6,
            "C2 binary is restricted to sm_86");
    const std::string expected_uuid = normalize_uuid(expected_uuid_arg);
    const std::string observed_uuid = device_uuid_hex(properties.uuid);
    require(observed_uuid == expected_uuid, "C2 CUDA device UUID mismatch");

    std::vector<unsigned char> b_tiles(
        kDirections * 2u * kTiles * kTiles * kTileElements, 0u);
    std::array<std::uint64_t, kDirections * kPaddedWords> weights{};
    std::array<std::uint16_t, kDirections * kPaddedWords> output_moduli{};
    std::array<std::uint16_t, kDirections * kPaddedWords> products{};
    for (std::size_t direction = 0; direction < kDirections; ++direction) {
      const ConversionFixture& conversion = c0.conversion[direction];
      const ConversionFixture& reverse = c0.conversion[1u - direction];
      for (std::size_t i = 0; i < kBaseWords; ++i) {
        weights[direction * kPaddedWords + i] =
            conversion.quotient_weight[i];
        output_moduli[direction * kPaddedWords + i] =
            reverse.input_moduli[i];
        products[direction * kPaddedWords + i] = conversion.product_out[i];
      }
      output_moduli[direction * kPaddedWords + kBaseWords] =
          static_cast<std::uint16_t>(c0.redundant);
      products[direction * kPaddedWords + kBaseWords] =
          conversion.product_redundant;
      for (std::size_t plane = 0; plane < 2u; ++plane) {
        for (std::size_t out_tile = 0; out_tile < kTiles; ++out_tile) {
          for (std::size_t k_tile = 0; k_tile < kTiles; ++k_tile) {
            const std::size_t tile_base =
                (((((direction * 2u + plane) * kTiles + out_tile) *
                    kTiles + k_tile) * kTileElements));
            for (std::size_t column = 0; column < kTile; ++column) {
              const std::size_t output = out_tile * kTile + column;
              for (std::size_t inner = 0; inner < kTile; ++inner) {
                const std::size_t word = k_tile * kTile + inner;
                std::uint16_t value = 0u;
                if (word < kBaseWords && output < kBaseWords)
                  value = conversion.matrix[output * kBaseWords + word];
                else if (word < kBaseWords && output == kBaseWords)
                  value = conversion.matrix_redundant[word];
                b_tiles[tile_base + column * kTile + inner] =
                    static_cast<unsigned char>((value >> (plane * 8u)) &
                                               0xffu);
              }
            }
          }
        }
      }
    }

    C2DeviceInput host_input{};
    c2_copy_padded(host_input.inverse_m_n, c2.inverse_m_n);
    host_input.inverse_m_redundant = c2.inverse_m_redundant;
    for (std::size_t target = 0; target < kC2Targets; ++target) {
      const C2TargetFixture& source = c2.target[target];
      C2DeviceTarget& destination = host_input.target[target];
      c2_copy_padded(destination.neg_p_inverse_m, source.neg_p_inverse_m);
      c2_copy_padded(destination.modulus_n, source.modulus_n);
      destination.modulus_redundant = source.modulus_redundant;
      c2_copy_padded(destination.mont_one_m, source.mont_one_m);
      c2_copy_padded(destination.mont_one_n, source.mont_one_n);
      destination.mont_one_redundant = source.mont_one_redundant;
      c2_copy_padded(destination.mont_two_m, source.mont_two_m);
      c2_copy_padded(destination.mont_two_n, source.mont_two_n);
      destination.mont_two_redundant = source.mont_two_redundant;
      std::copy(source.exponent_le.begin(), source.exponent_le.end(),
                destination.exponent_le);
    }

    DeviceAllocation<unsigned char> d_b(b_tiles.size());
    DeviceAllocation<std::uint64_t> d_weights(weights.size());
    DeviceAllocation<std::uint16_t> d_moduli(output_moduli.size());
    DeviceAllocation<std::uint16_t> d_products(products.size());
    DeviceAllocation<C2DeviceInput> d_input(1u);
    DeviceAllocation<C2DeviceOutput> d_output(1u);
    d_b.upload(b_tiles.data());
    d_weights.upload(weights.data());
    d_moduli.upload(output_moduli.data());
    d_products.upload(products.data());
    d_input.upload(&host_input);
    cuda_require(cudaMemset(d_output.pointer, 0, sizeof(C2DeviceOutput)),
                 "cudaMemset C2 output");
    rns_tensor_c2_kernel<<<1, 32>>>(
        d_b.pointer, d_weights.pointer, d_moduli.pointer,
        d_products.pointer, static_cast<std::uint16_t>(c0.redundant),
        d_input.pointer, d_output.pointer);
    cuda_require(cudaGetLastError(), "C2 kernel launch");
    cuda_require(cudaDeviceSynchronize(), "C2 kernel synchronize");
    std::unique_ptr<C2DeviceOutput> result(new C2DeviceOutput{});
    cuda_require(cudaMemcpy(result.get(), d_output.pointer, sizeof(*result),
                            cudaMemcpyDeviceToHost), "cudaMemcpy C2 D2H");
    require(result->prelude.error_mask == 0u,
            "C2 device fail-closed error mask");
    require(result->prelude.padding_nonzero == 0u,
            "C2 nonzero tensor padding");
    require(result->generated_operations == kC2MontgomeryOperations &&
            result->terminal_operations == kC2MontgomeryOperations,
            "C2 operation conservation mismatch");
    require(result->prelude_corrections == kC2PreludeCorrections &&
            result->full_corrections == kC2FullCorrections,
            "C2 correction conservation mismatch");

    std::uint64_t semantic_checks = 0u;
    for (std::size_t target = 0; target < kC2Targets; ++target) {
      for (std::size_t operation = 0; operation < kC2PreludeOperations;
           ++operation) {
        const C1TraceFixture& expected = c2.target[target].prelude[operation];
        const C1DeviceTrace& actual =
            result->prelude.trace[target][operation];
        require(actual.q_quotient == expected.q_quotient &&
                actual.c_quotient == expected.c_quotient,
                "C2 prelude quotient mismatch");
        semantic_checks += 2u;
        for (std::size_t i = 0; i < kBaseWords; ++i) {
          require(actual.q_m[i] == expected.q_m[i] &&
                  actual.q_n[i] == expected.q_n[i] &&
                  actual.c_n[i] == expected.c_n[i] &&
                  actual.c_m_uncorrected[i] ==
                      expected.c_m_uncorrected[i] &&
                  actual.c_m_final[i] == expected.c_m_final[i],
                  "C2 prelude trace word mismatch");
          semantic_checks += 5u;
        }
        require(actual.q_redundant == expected.q_redundant &&
                actual.c_redundant == expected.c_redundant &&
                actual.c_uncorrected_redundant ==
                    expected.c_uncorrected_redundant &&
                actual.c_corrected == expected.c_corrected &&
                actual.c_final_redundant == expected.c_final_redundant,
                "C2 prelude trace scalar mismatch");
        semantic_checks += 5u;
      }
      for (std::size_t operation = 0; operation < kC2FullOperations;
           ++operation) {
        const C2DigestFixture& expected = c2.target[target].full[operation];
        const C2DeviceDigest& actual = result->full[target][operation];
        require(actual.first == expected.first &&
                actual.second == expected.second &&
                actual.corrected == expected.corrected &&
                actual.kind == expected.kind,
                "C2 full-chain fingerprint mismatch");
        semantic_checks += 4u;
      }
      for (std::size_t i = 0; i < kBaseWords; ++i) {
        require(result->final_m[target][i] == c2.target[target].final_m[i] &&
                result->final_n[target][i] == c2.target[target].final_n[i],
                "C2 terminal RNS word mismatch");
        semantic_checks += 2u;
      }
      require(result->final_redundant[target] ==
                  c2.target[target].final_redundant,
              "C2 terminal redundant mismatch");
      ++semantic_checks;
    }
    require(semantic_checks == UINT64_C(86936),
            "C2 semantic check accounting mismatch");

    cudaFuncAttributes attributes{};
    cuda_require(cudaFuncGetAttributes(&attributes, rns_tensor_c2_kernel),
                 "cudaFuncGetAttributes C2");
    std::cout << "E03D_RNS_CUDA_C2 status=EXACT_PASS_FULL_EULER"
              << " device_uuid=" << canonical_uuid(observed_uuid)
              << " cc=" << properties.major << properties.minor
              << " c0_fixture_sha256=" << kFixtureSha256
              << " c1_fixture_sha256=" << kC1FixtureSha256
              << " c2_fixture_sha256=" << kC2FixtureSha256
              << " targets=" << kC2Targets
              << " prelude_operations=" << kC2PreludeOperations
              << " full_operations=" << kC2FullOperations
              << " montgomery_operations=" << kC2MontgomeryOperations
              << " tensor_extensions=3106"
              << " logical_wmma_mma_sync_calls=198784"
              << " semantic_checks=" << semantic_checks
              << " gmp_bound_results=8"
              << " gmp_bound_euler_decisions=8"
              << " euler_passes=" << c2.euler_passes
              << " padding_cells_checked=7653184"
              << " padding_nonzero=" << result->prelude.padding_nonzero
              << " prelude_corrections=" << result->prelude_corrections
              << " full_corrections=" << result->full_corrections
              << " q_lifts_fixture=0"
              << " generated=" << result->generated_operations
              << " terminal=" << result->terminal_operations
              << " device_error_mask=" << result->prelude.error_mask
              << " registers_per_thread=" << attributes.numRegs
              << " static_shared_bytes=" << attributes.sharedSizeBytes
              << " local_bytes_per_thread=" << attributes.localSizeBytes
              << " max_threads_per_block=" << attributes.maxThreadsPerBlock
              << " binary_version=" << attributes.binaryVersion
              << " ptx_version=" << attributes.ptxVersion
              << " euler_exponent_claim=1 fermat_n_minus_1_claim=0"
              << " prp_filter_claim=0 performance_claim=0"
              << " e2e_claim=0 promotion=0\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "E03D_RNS_CUDA_C2 FAIL " << error.what() << '\n';
    return 1;
  }
}

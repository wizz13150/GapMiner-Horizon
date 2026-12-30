// SPDX-License-Identifier: GPL-3.0-or-later
// Isolated exact C5 component:
//   shared C4 matrices + division-free reciprocal reduction + fixed-base
//   window-5 + 16 targets per MMA tile + one streamed output plane.
//
// The executable's default gate is host-only and needs no CUDA device.  It
// differentially replays the exact device arithmetic against an independent
// legacy-% implementation and the frozen GMP residues in the C4 fixture.
// The CUDA kernel is compiled for resource/SASS inspection but is not promoted
// by this file; only an actual CUDA execution may make a CUDA throughput claim.

#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <array>
#include <chrono>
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

constexpr std::size_t kTargets = 16u;
constexpr std::size_t kBaseWords = 50u;
constexpr std::size_t kOutputs = 51u;
constexpr std::size_t kPaddedWords = 64u;
constexpr std::size_t kDirections = 2u;
constexpr std::size_t kPlanes = 4u;
constexpr std::size_t kTile = 16u;
constexpr std::size_t kTiles = 4u;
constexpr std::size_t kTileElements = kTile * kTile;
constexpr std::size_t kWindowEntries = 32u;
constexpr std::size_t kWindowBits = 5u;
constexpr std::size_t kExponentBits = 767u;
constexpr std::size_t kWindowRounds = 153u;
constexpr std::size_t kWindowOperations = 918u;
constexpr std::size_t kFixtureTargets = 2160u;
constexpr std::size_t kFixtureBytes = 2355242u;
constexpr std::size_t kTargetBytes = 96u;
constexpr std::size_t kTargetRecordBytes = 1082u;
constexpr std::size_t kFixtureCommonBytes = 18122u;
constexpr std::uint64_t kCorpusFnv = UINT64_C(14499467398653917612);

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
  for (unsigned byte = 0u; byte < 4u; ++byte)
    value |= static_cast<std::uint32_t>(bytes[offset + byte]) <<
             (8u * byte);
  return value;
}

std::uint64_t load_u64(const std::vector<unsigned char>& bytes,
                       std::size_t offset) {
  require(offset + 8u <= bytes.size(), "fixture u64 out of range");
  std::uint64_t value = 0u;
  for (unsigned byte = 0u; byte < 8u; ++byte)
    value |= static_cast<std::uint64_t>(bytes[offset + byte]) <<
             (8u * byte);
  return value;
}

std::vector<unsigned char> read_file(const char* path) {
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  require(static_cast<bool>(stream), "cannot open C4 fixture");
  const std::streamsize length = stream.tellg();
  require(length == static_cast<std::streamsize>(kFixtureBytes),
          "C4 fixture size mismatch");
  stream.seekg(0, std::ios::beg);
  std::vector<unsigned char> bytes(static_cast<std::size_t>(length));
  stream.read(reinterpret_cast<char*>(bytes.data()), length);
  require(stream.gcount() == length, "C4 fixture short read");
  return bytes;
}

std::size_t bit_length(const std::array<unsigned char, kTargetBytes>& value) {
  std::size_t top = value.size();
  while (top != 0u && value[top - 1u] == 0u)
    --top;
  if (top == 0u)
    return 0u;
  unsigned leading = 0u;
  unsigned char word = value[top - 1u];
  while ((word & 0x80u) == 0u) {
    ++leading;
    word = static_cast<unsigned char>(word << 1u);
  }
  return (top - 1u) * 8u + 8u - leading;
}

std::uint32_t mod_le(
    const std::array<unsigned char, kTargetBytes>& value,
    std::uint32_t modulus) {
  require(modulus != 0u, "zero small modulus");
  std::uint32_t result = 0u;
  for (std::size_t index = value.size(); index-- > 0u;)
    result = static_cast<std::uint32_t>(
        (static_cast<std::uint64_t>(result) * 256u + value[index]) %
        modulus);
  return result;
}

__host__ __device__ std::uint32_t extract_bits_le(
    const unsigned char* value, std::uint32_t position,
    std::uint32_t count) {
  std::uint32_t result = 0u;
  for (std::uint32_t bit = 0u; bit < count; ++bit) {
    const std::uint32_t source = position + bit;
    if (source < kTargetBytes * 8u) {
      result |= static_cast<std::uint32_t>(
          (value[source >> 3u] >> (source & 7u)) & 1u) << bit;
    }
  }
  return result;
}

__host__ __device__ std::uint64_t quotient_u128(
    const std::uint16_t* input, const std::uint64_t* weights) {
  std::uint64_t low = 0u;
  std::uint64_t high = 0u;
  for (std::size_t i = 0u; i < kBaseWords; ++i) {
    const std::uint64_t x = input[i];
    const std::uint64_t weight_low =
        static_cast<std::uint32_t>(weights[i]);
    const std::uint64_t weight_high = weights[i] >> 32u;
    const std::uint64_t product0 = x * weight_low;
    const std::uint64_t product1 = x * weight_high;
    const std::uint64_t product_low = product0 + (product1 << 32u);
    const std::uint64_t product_high =
        (product1 >> 32u) + (product_low < product0 ? 1u : 0u);
    const std::uint64_t old_low = low;
    low += product_low;
    high += product_high + (low < old_low ? 1u : 0u);
  }
  return high;
}

std::uint32_t reciprocal32(std::uint32_t modulus) {
  require(modulus >= 2u && modulus < 65536u,
          "reciprocal modulus outside contract");
  return static_cast<std::uint32_t>((UINT64_C(1) << 32u) / modulus);
}

std::uint32_t reduce_reciprocal(std::uint32_t value,
                                std::uint32_t modulus,
                                std::uint32_t reciprocal) {
  const std::uint32_t quotient = static_cast<std::uint32_t>(
      (static_cast<std::uint64_t>(value) * reciprocal) >> 32u);
  std::uint32_t result = value - quotient * modulus;
  if (result >= modulus)
    result -= modulus;
  return result;
}

std::uint32_t multiply_reciprocal(std::uint32_t left,
                                  std::uint32_t right,
                                  std::uint32_t modulus,
                                  std::uint32_t reciprocal) {
  return reduce_reciprocal(left * right, modulus, reciprocal);
}

std::uint32_t add_mod(std::uint32_t left, std::uint32_t right,
                      std::uint32_t modulus) {
  std::uint32_t result = left + right;
  if (result >= modulus)
    result -= modulus;
  return result;
}

std::uint32_t subtract_mod(std::uint32_t left, std::uint32_t right,
                           std::uint32_t modulus) {
  return left >= right ? left - right : left + modulus - right;
}

struct RnsValue {
  std::array<std::uint16_t, kPaddedWords> m{};
  std::array<std::uint16_t, kPaddedWords> n{};
  std::uint16_t redundant = 0u;
};

bool same_value(const RnsValue& left, const RnsValue& right) {
  return left.m == right.m && left.n == right.n &&
         left.redundant == right.redundant;
}

struct HostTarget {
  std::array<unsigned char, kTargetBytes> modulus{};
  std::array<unsigned char, kTargetBytes> exponent{};
  std::array<unsigned char, kTargetBytes> gmp_result{};
  std::array<std::uint16_t, kPaddedWords> neg_inverse_m{};
  std::array<std::uint16_t, kPaddedWords> modulus_n{};
  std::uint16_t modulus_redundant = 0u;
  std::array<RnsValue, kWindowEntries> window{};
  std::array<std::uint16_t, kBaseWords> expected_montgomery_m{};
  bool expected_pass = false;
};

struct HostCommon {
  std::array<unsigned char,
             kDirections * 2u * kTiles * kTiles * kTileElements>
      b_tiles{};
  std::array<std::uint64_t, kDirections * kPaddedWords> weights{};
  std::array<std::uint16_t, kDirections * kPaddedWords> moduli{};
  std::array<std::uint16_t, kDirections * kPaddedWords> products{};
  std::array<std::uint32_t, kDirections * kPaddedWords> reciprocals{};
  std::array<std::uint16_t, kPaddedWords> inverse_m_n{};
  std::uint16_t inverse_m_redundant = 0u;
  std::uint16_t redundant_modulus = 0u;
  std::array<std::array<std::array<std::uint16_t, kBaseWords>, kOutputs>,
             kDirections>
      matrix{};
  std::array<HostTarget, kTargets> target{};
  std::uint64_t corpus_fnv = 0u;
};

template <std::size_t N>
void read_words(const std::vector<unsigned char>& bytes, std::size_t* offset,
                std::array<std::uint16_t, N>* output) {
  for (std::size_t i = 0u; i < N; ++i) {
    (*output)[i] = load_u16(bytes, *offset);
    *offset += 2u;
  }
}

HostCommon parse_fixture(const std::vector<unsigned char>& bytes) {
  require(std::memcmp(bytes.data(), "E03DRNC4", 8u) == 0,
          "C4 fixture magic mismatch");
  std::size_t offset = 8u;
  require(load_u32(bytes, offset) == 1u, "C4 fixture version mismatch");
  offset += 4u;
  require(load_u32(bytes, offset) == 0x01020304u,
          "C4 fixture endian mismatch");
  offset += 4u;
  require(load_u32(bytes, offset) == kFixtureTargets,
          "C4 fixture target count mismatch");
  offset += 4u;
  require(load_u32(bytes, offset) == 8u, "C4 fixture group mismatch");
  offset += 4u;
  require(load_u32(bytes, offset) == 270u,
          "C4 fixture group-count mismatch");
  offset += 4u;
  require(load_u32(bytes, offset) == kBaseWords,
          "C4 fixture base width mismatch");
  offset += 4u;
  require(load_u32(bytes, offset) == kPaddedWords,
          "C4 fixture padded width mismatch");
  offset += 4u;
  require(load_u32(bytes, offset) == kTargetBytes,
          "C4 fixture target width mismatch");
  offset += 4u;
  require(load_u32(bytes, offset) == kExponentBits,
          "C4 fixture exponent width mismatch");
  offset += 4u;
  require(load_u32(bytes, offset) == 1535u,
          "C4 fixture legacy operation mismatch");
  offset += 4u;
  offset += 3u * 4u;

  HostCommon result;
  result.corpus_fnv = load_u64(bytes, offset);
  require(result.corpus_fnv == kCorpusFnv, "C4 corpus identity mismatch");
  offset += 8u;
  result.redundant_modulus =
      static_cast<std::uint16_t>(load_u32(bytes, offset));
  offset += 4u;
  require(result.redundant_modulus == 64333u,
          "C4 redundant modulus mismatch");

  std::copy_n(bytes.data() + offset, result.b_tiles.size(),
              result.b_tiles.data());
  offset += result.b_tiles.size();
  for (std::uint64_t& value : result.weights) {
    value = load_u64(bytes, offset);
    offset += 8u;
  }
  for (std::uint16_t& value : result.moduli) {
    value = load_u16(bytes, offset);
    offset += 2u;
  }
  for (std::uint16_t& value : result.products) {
    value = load_u16(bytes, offset);
    offset += 2u;
  }
  read_words(bytes, &offset, &result.inverse_m_n);
  result.inverse_m_redundant = load_u16(bytes, offset);
  offset += 2u;
  require(offset == kFixtureCommonBytes, "C4 common geometry mismatch");

  for (std::size_t direction = 0u; direction < kDirections; ++direction) {
    for (std::size_t output = 0u; output < kOutputs; ++output) {
      for (std::size_t input = 0u; input < kBaseWords; ++input) {
        std::uint16_t value = 0u;
        for (std::size_t byte = 0u; byte < 2u; ++byte) {
          const std::size_t output_tile = output / kTile;
          const std::size_t column = output % kTile;
          const std::size_t input_tile = input / kTile;
          const std::size_t inner = input % kTile;
          const std::size_t tile_base =
              ((((direction * 2u + byte) * kTiles + output_tile) *
                 kTiles + input_tile) *
                kTileElements);
          value |= static_cast<std::uint16_t>(
                       result.b_tiles[tile_base + column * kTile + inner])
                   << (8u * byte);
        }
        result.matrix[direction][output][input] = value;
      }
    }
    for (std::size_t output = 0u; output < kOutputs; ++output) {
      const std::uint32_t modulus =
          result.moduli[direction * kPaddedWords + output];
      result.reciprocals[direction * kPaddedWords + output] =
          reciprocal32(modulus);
    }
  }

  for (std::size_t target_index = 0u; target_index < kTargets;
       ++target_index) {
    HostTarget& target = result.target[target_index];
    std::size_t record =
        kFixtureCommonBytes + target_index * kTargetRecordBytes;
    record += 3u * 4u;
    require(load_u32(bytes, record) == 768u,
            "C4 target bit width mismatch");
    record += 4u;
    std::copy_n(bytes.data() + record, kTargetBytes,
                target.modulus.data());
    record += kTargetBytes;
    std::copy_n(bytes.data() + record, kTargetBytes,
                target.exponent.data());
    record += kTargetBytes;
    std::copy_n(bytes.data() + record, kTargetBytes,
                target.gmp_result.data());
    record += kTargetBytes;
    read_words(bytes, &record, &target.neg_inverse_m);
    read_words(bytes, &record, &target.modulus_n);
    target.modulus_redundant = load_u16(bytes, record);
    record += 2u;
    read_words(bytes, &record, &target.window[0].m);
    read_words(bytes, &record, &target.window[0].n);
    target.window[0].redundant = load_u16(bytes, record);
    record += 2u;
    read_words(bytes, &record, &target.window[1].m);
    read_words(bytes, &record, &target.window[1].n);
    target.window[1].redundant = load_u16(bytes, record);
    record += 2u;
    target.expected_pass = load_u32(bytes, record) != 0u;
    require(bit_length(target.modulus) == 768u &&
                bit_length(target.exponent) == kExponentBits &&
                (target.modulus[0] & 1u) != 0u,
            "C4 target identity mismatch");
  }
  return result;
}

struct Converted {
  std::array<std::uint16_t, kPaddedWords> words{};
  std::uint16_t redundant = 0u;
  bool corrected = false;
};

Converted convert_legacy(
    const HostCommon& common, std::size_t direction,
    const std::array<std::uint16_t, kPaddedWords>& input,
    std::uint16_t known_redundant, bool exact) {
  Converted result;
  const std::uint64_t quotient = quotient_u128(
      input.data(), common.weights.data() + direction * kPaddedWords);
  std::array<std::uint16_t, kOutputs> raw{};
  for (std::size_t output = 0u; output < kOutputs; ++output) {
    const std::uint32_t modulus =
        common.moduli[direction * kPaddedWords + output];
    const std::uint32_t product =
        common.products[direction * kPaddedWords + output];
    std::uint64_t dot = 0u;
    for (std::size_t input_word = 0u; input_word < kBaseWords;
         ++input_word) {
      dot += static_cast<std::uint64_t>(input[input_word]) *
             common.matrix[direction][output][input_word];
    }
    const std::uint32_t remove = static_cast<std::uint32_t>(
        (quotient % modulus) * product % modulus);
    raw[output] = static_cast<std::uint16_t>(
        (dot % modulus + modulus - remove) % modulus);
  }
  result.redundant = raw[kBaseWords];
  if (exact && result.redundant != known_redundant) {
    const std::uint32_t modulus = common.redundant_modulus;
    const std::uint32_t product =
        common.products[direction * kPaddedWords + kBaseWords];
    const std::uint16_t stripped = static_cast<std::uint16_t>(
        (static_cast<std::uint32_t>(result.redundant) + modulus - product) %
        modulus);
    require(stripped == known_redundant,
            "legacy exact correction invariant mismatch");
    result.redundant = stripped;
    result.corrected = true;
  }
  for (std::size_t output = 0u; output < kBaseWords; ++output) {
    std::uint16_t value = raw[output];
    if (result.corrected) {
      const std::uint32_t modulus =
          common.moduli[direction * kPaddedWords + output];
      const std::uint32_t product =
          common.products[direction * kPaddedWords + output];
      value = static_cast<std::uint16_t>(
          (static_cast<std::uint32_t>(value) + modulus - product) %
          modulus);
    }
    result.words[output] = value;
  }
  return result;
}

Converted convert_streamed(
    const HostCommon& common, std::size_t direction,
    const std::array<std::uint16_t, kPaddedWords>& input,
    std::uint16_t known_redundant, bool exact) {
  Converted result;
  const std::uint64_t quotient64 = quotient_u128(
      input.data(), common.weights.data() + direction * kPaddedWords);
  require(quotient64 <= std::numeric_limits<std::uint32_t>::max(),
          "streamed quotient exceeds u32");
  const std::uint32_t quotient = static_cast<std::uint32_t>(quotient64);
  std::array<std::uint16_t, kOutputs> raw{};
  for (std::size_t output = 0u; output < kOutputs; ++output) {
    const std::uint32_t modulus =
        common.moduli[direction * kPaddedWords + output];
    const std::uint32_t reciprocal =
        common.reciprocals[direction * kPaddedWords + output];
    std::uint32_t dot_modulus = 0u;
    for (std::size_t plane = 0u; plane < kPlanes; ++plane) {
      const std::size_t input_byte = plane >> 1u;
      const std::size_t matrix_byte = plane & 1u;
      std::uint32_t plane_sum = 0u;
      for (std::size_t input_word = 0u; input_word < kBaseWords;
           ++input_word) {
        const std::uint32_t left =
            (input[input_word] >> (8u * input_byte)) & 0xffu;
        const std::uint32_t right =
            (common.matrix[direction][output][input_word] >>
             (8u * matrix_byte)) &
            0xffu;
        plane_sum += left * right;
      }
      const std::uint32_t reduced =
          reduce_reciprocal(plane_sum, modulus, reciprocal);
      const std::uint32_t coefficient =
          plane == 0u ? 1u
                      : (plane == 3u ? 65536u - modulus : 256u);
      const std::uint32_t term = multiply_reciprocal(
          reduced, coefficient, modulus, reciprocal);
      dot_modulus = add_mod(dot_modulus, term, modulus);
    }
    const std::uint32_t quotient_modulus =
        reduce_reciprocal(quotient, modulus, reciprocal);
    const std::uint32_t remove = multiply_reciprocal(
        quotient_modulus,
        common.products[direction * kPaddedWords + output], modulus,
        reciprocal);
    raw[output] = static_cast<std::uint16_t>(
        subtract_mod(dot_modulus, remove, modulus));
  }
  result.redundant = raw[kBaseWords];
  if (exact && result.redundant != known_redundant) {
    const std::uint32_t modulus = common.redundant_modulus;
    const std::uint16_t stripped = static_cast<std::uint16_t>(subtract_mod(
        result.redundant,
        common.products[direction * kPaddedWords + kBaseWords], modulus));
    require(stripped == known_redundant,
            "streamed exact correction invariant mismatch");
    result.redundant = stripped;
    result.corrected = true;
  }
  for (std::size_t output = 0u; output < kBaseWords; ++output) {
    std::uint16_t value = raw[output];
    if (result.corrected) {
      const std::uint32_t modulus =
          common.moduli[direction * kPaddedWords + output];
      value = static_cast<std::uint16_t>(subtract_mod(
          value, common.products[direction * kPaddedWords + output],
          modulus));
    }
    result.words[output] = value;
  }
  return result;
}

enum class Mapping { Legacy, Streamed };

RnsValue multiply_host(const HostCommon& common, const HostTarget& target,
                       const RnsValue& left, const RnsValue& right,
                       Mapping mapping, std::uint64_t* corrections) {
  const auto mul = [&](std::uint32_t a, std::uint32_t b,
                       std::uint32_t modulus, std::uint32_t reciprocal) {
    return mapping == Mapping::Legacy
               ? static_cast<std::uint32_t>(
                     static_cast<std::uint64_t>(a) * b % modulus)
               : multiply_reciprocal(a, b, modulus, reciprocal);
  };
  std::array<std::uint16_t, kPaddedWords> q_m{};
  for (std::size_t word = 0u; word < kBaseWords; ++word) {
    const std::uint32_t modulus = common.moduli[kPaddedWords + word];
    const std::uint32_t reciprocal =
        common.reciprocals[kPaddedWords + word];
    const std::uint32_t ab =
        mul(left.m[word], right.m[word], modulus, reciprocal);
    q_m[word] = static_cast<std::uint16_t>(mul(
        ab, target.neg_inverse_m[word], modulus, reciprocal));
  }
  const Converted q = mapping == Mapping::Legacy
                          ? convert_legacy(common, 0u, q_m, 0u, false)
                          : convert_streamed(common, 0u, q_m, 0u, false);

  RnsValue result;
  for (std::size_t word = 0u; word < kBaseWords; ++word) {
    const std::uint32_t modulus = common.moduli[word];
    const std::uint32_t reciprocal = common.reciprocals[word];
    const std::uint32_t ab =
        mul(left.n[word], right.n[word], modulus, reciprocal);
    const std::uint32_t qp =
        mul(q.words[word], target.modulus_n[word], modulus, reciprocal);
    const std::uint32_t sum = add_mod(ab, qp, modulus);
    result.n[word] = static_cast<std::uint16_t>(mul(
        sum, common.inverse_m_n[word], modulus, reciprocal));
  }
  {
    const std::uint32_t modulus = common.redundant_modulus;
    const std::uint32_t reciprocal = reciprocal32(modulus);
    const std::uint32_t ab =
        mul(left.redundant, right.redundant, modulus, reciprocal);
    const std::uint32_t qp =
        mul(q.redundant, target.modulus_redundant, modulus, reciprocal);
    result.redundant = static_cast<std::uint16_t>(mul(
        add_mod(ab, qp, modulus), common.inverse_m_redundant, modulus,
        reciprocal));
  }
  const Converted final =
      mapping == Mapping::Legacy
          ? convert_legacy(common, 1u, result.n, result.redundant, true)
          : convert_streamed(common, 1u, result.n, result.redundant, true);
  result.m = final.words;
  require(final.redundant == result.redundant,
          "final redundant conservation mismatch");
  *corrections += final.corrected ? 1u : 0u;
  return result;
}

void build_windows(HostCommon* common) {
  for (HostTarget& target : common->target) {
    for (std::size_t index = 2u; index < kWindowEntries; ++index) {
      std::uint64_t corrections = 0u;
      target.window[index] = multiply_host(
          *common, target, target.window[index - 1u], target.window[1u],
          Mapping::Legacy, &corrections);
    }
    const bool positive = (target.modulus[0] & 7u) == 1u ||
                          (target.modulus[0] & 7u) == 7u;
    for (std::size_t word = 0u; word < kBaseWords; ++word) {
      if (positive) {
        target.expected_montgomery_m[word] = target.window[0].m[word];
      } else {
        const std::uint32_t modulus =
            common->moduli[kPaddedWords + word];
        const std::uint32_t p_word = mod_le(target.modulus, modulus);
        target.expected_montgomery_m[word] =
            static_cast<std::uint16_t>(subtract_mod(
                p_word, target.window[0].m[word], modulus));
      }
    }
  }
}

bool montgomery_decision(const HostTarget& target,
                         const RnsValue& value) {
  for (std::size_t word = 0u; word < kBaseWords; ++word) {
    if (value.m[word] != target.expected_montgomery_m[word])
      return false;
  }
  return true;
}

unsigned terminal_representative(const HostCommon& common,
                                 const HostTarget& target,
                                 const RnsValue& decoded) {
  for (std::size_t word = 0u; word < kBaseWords; ++word) {
    const std::uint32_t modulus = common.moduli[kPaddedWords + word];
    if (decoded.m[word] != mod_le(target.gmp_result, modulus))
      return 3u;
  }
  unsigned matched = 3u;
  unsigned matches = 0u;
  for (unsigned representative = 0u; representative < 3u;
       ++representative) {
    bool equal = true;
    for (std::size_t word = 0u; word < kBaseWords; ++word) {
      const std::uint32_t modulus = common.moduli[word];
      const std::uint32_t expected = static_cast<std::uint32_t>(
          (mod_le(target.gmp_result, modulus) +
           static_cast<std::uint64_t>(representative) *
               common.products[word]) %
          modulus);
      equal = equal && decoded.n[word] == expected;
    }
    const std::uint32_t expected_redundant = static_cast<std::uint32_t>(
        (mod_le(target.gmp_result, common.redundant_modulus) +
         static_cast<std::uint64_t>(representative) *
             common.products[kBaseWords]) %
        common.redundant_modulus);
    equal = equal && decoded.redundant == expected_redundant;
    if (equal) {
      matched = representative;
      ++matches;
    }
  }
  require(matches == 1u, "terminal representative ambiguity");
  return matched;
}

void mix_digest(std::uint64_t* digest, std::uint32_t value) {
  for (unsigned byte = 0u; byte < 4u; ++byte) {
    *digest ^= static_cast<unsigned char>((value >> (8u * byte)) & 0xffu);
    *digest *= UINT64_C(1099511628211);
  }
}

// -------------------------------------------------------------------------
// CUDA mapping.  It is compiled and resource-audited offline; this host has
// no CUDA device, so this source never promotes it from that evidence layer.
// -------------------------------------------------------------------------

struct DeviceTarget {
  std::uint16_t neg_inverse_m[kPaddedWords];
  std::uint16_t modulus_n[kPaddedWords];
  std::uint16_t modulus_redundant;
  unsigned char exponent[kTargetBytes];
  std::uint16_t window_m[kWindowEntries][kPaddedWords];
  std::uint16_t window_n[kWindowEntries][kPaddedWords];
  std::uint16_t window_redundant[kWindowEntries];
  std::uint16_t expected_montgomery_m[kBaseWords];
  std::uint32_t expected_pass;
};

struct DeviceGroup {
  std::uint16_t inverse_m_n[kPaddedWords];
  std::uint16_t inverse_m_redundant;
  DeviceTarget target[kTargets];
};

struct DeviceOutput {
  std::uint16_t final_m[kTargets][kBaseWords];
  std::uint16_t final_n[kTargets][kBaseWords];
  std::uint16_t final_redundant[kTargets];
  std::uint32_t decisions[kTargets];
  std::uint32_t error_mask;
  std::uint64_t corrections;
  std::uint64_t operations;
};

struct __align__(32) Shared16 {
  unsigned char a_tiles[kTiles * kTileElements];
  int sums[kTile * kPaddedWords];
  std::uint16_t dot_modulus[kTargets][kPaddedWords];
  std::uint16_t state_m[kTargets][kPaddedWords];
  std::uint16_t state_n[kTargets][kPaddedWords];
  std::uint16_t multiplier_m[kTargets][kPaddedWords];
  std::uint16_t multiplier_n[kTargets][kPaddedWords];
  std::uint16_t q_m[kTargets][kPaddedWords];
  std::uint16_t q_n[kTargets][kPaddedWords];
  std::uint16_t c_n[kTargets][kPaddedWords];
  std::uint16_t c_m_raw[kTargets][kPaddedWords];
  std::uint16_t state_r[kTargets];
  std::uint16_t multiplier_r[kTargets];
  std::uint16_t q_r[kTargets];
  std::uint16_t c_r[kTargets];
  std::uint16_t c_m_raw_r[kTargets];
  std::uint64_t quotients[kTargets];
  std::uint32_t corrected[kTargets];
};

static_assert(sizeof(Shared16) == 23904u, "C5 shared-memory ABI drift");

__device__ __forceinline__ std::uint32_t reduce_device(
    std::uint32_t value, std::uint32_t modulus,
    std::uint32_t reciprocal) {
  const std::uint32_t quotient = __umulhi(value, reciprocal);
  std::uint32_t result = value - quotient * modulus;
  if (result >= modulus)
    result -= modulus;
  return result;
}

__device__ __forceinline__ std::uint32_t multiply_device(
    std::uint32_t left, std::uint32_t right, std::uint32_t modulus,
    std::uint32_t reciprocal) {
  return reduce_device(left * right, modulus, reciprocal);
}

__device__ __forceinline__ std::uint32_t add_device(
    std::uint32_t left, std::uint32_t right, std::uint32_t modulus) {
  std::uint32_t result = left + right;
  if (result >= modulus)
    result -= modulus;
  return result;
}

__device__ __forceinline__ std::uint32_t subtract_device(
    std::uint32_t left, std::uint32_t right, std::uint32_t modulus) {
  return left >= right ? left - right : left + modulus - right;
}

__device__ __forceinline__ void set_error(DeviceOutput* output,
                                          std::uint32_t bit) {
  atomicOr(&output->error_mask, bit);
}

__device__ void convert_device_streamed(
    unsigned direction, const std::uint16_t* input,
    const std::uint16_t* known_redundant, bool exact,
    const unsigned char* b_tiles, const std::uint64_t* weights,
    const std::uint16_t* output_moduli,
    const std::uint16_t* products, const std::uint32_t* reciprocals,
    std::uint16_t redundant_modulus, Shared16& shared,
    std::uint16_t* raw, std::uint16_t* raw_redundant,
    std::uint16_t* final, std::uint16_t* final_redundant,
    DeviceOutput* output) {
  const unsigned lane = threadIdx.x & 31u;
  if (lane < kTargets) {
    shared.quotients[lane] = quotient_u128(
        input + lane * kPaddedWords,
        weights + direction * kPaddedWords);
    if (shared.quotients[lane] > UINT32_MAX)
      set_error(output, 1u);
  }
  constexpr std::size_t active_cells = kTargets * kOutputs;
  for (std::size_t cell = lane; cell < active_cells; cell += 32u)
    shared.dot_modulus[cell / kOutputs][cell % kOutputs] = 0u;
  __syncwarp();

  using namespace nvcuda;
  for (unsigned plane = 0u; plane < kPlanes; ++plane) {
    const unsigned input_byte = plane >> 1u;
    const unsigned matrix_byte = plane & 1u;
    if ((plane & 1u) == 0u) {
      for (std::size_t index = lane; index < kTiles * kTileElements;
           index += 32u) {
        const std::size_t input_tile = index / kTileElements;
        const std::size_t local = index % kTileElements;
        const std::size_t row = local / kTile;
        const std::size_t inner = local % kTile;
        const std::size_t word = input_tile * kTile + inner;
        const std::uint16_t value = word < kBaseWords
            ? input[row * kPaddedWords + word]
            : 0u;
        shared.a_tiles[index] = static_cast<unsigned char>(
            (value >> (8u * input_byte)) & 0xffu);
      }
      __syncwarp();
    }
    for (unsigned output_tile = 0u; output_tile < kTiles;
         ++output_tile) {
      wmma::fragment<wmma::accumulator, 16, 16, 16, int> accumulator;
      wmma::fill_fragment(accumulator, 0);
      for (unsigned input_tile = 0u; input_tile < kTiles; ++input_tile) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16,
                       unsigned char, wmma::row_major> a;
        wmma::fragment<wmma::matrix_b, 16, 16, 16,
                       unsigned char, wmma::col_major> b;
        wmma::load_matrix_sync(
            a, shared.a_tiles + input_tile * kTileElements, 16);
        const std::size_t b_index =
            ((((direction * 2u + matrix_byte) * kTiles + output_tile) *
               kTiles + input_tile) *
              kTileElements);
        wmma::load_matrix_sync(b, b_tiles + b_index, 16);
        wmma::mma_sync(accumulator, a, b, accumulator);
      }
      wmma::store_matrix_sync(
          shared.sums + output_tile * kTile, accumulator, kPaddedWords,
          wmma::mem_row_major);
    }
    __syncwarp();
    for (std::size_t cell = lane; cell < active_cells; cell += 32u) {
      const std::size_t row = cell / kOutputs;
      const std::size_t column = cell % kOutputs;
      const int sum = shared.sums[row * kPaddedWords + column];
      if (sum < 0 || sum > 4161600)
        set_error(output, 2u);
      const std::uint32_t modulus =
          output_moduli[direction * kPaddedWords + column];
      const std::uint32_t reciprocal =
          reciprocals[direction * kPaddedWords + column];
      const std::uint32_t reduced = reduce_device(
          static_cast<std::uint32_t>(sum), modulus, reciprocal);
      const std::uint32_t coefficient =
          plane == 0u ? 1u
                      : (plane == 3u ? 65536u - modulus : 256u);
      const std::uint32_t term = multiply_device(
          reduced, coefficient, modulus, reciprocal);
      shared.dot_modulus[row][column] = static_cast<std::uint16_t>(
          add_device(shared.dot_modulus[row][column], term, modulus));
    }
    __syncwarp();
  }

  for (std::size_t cell = lane; cell < active_cells; cell += 32u) {
    const std::size_t row = cell / kOutputs;
    const std::size_t column = cell % kOutputs;
    const std::uint32_t modulus =
        output_moduli[direction * kPaddedWords + column];
    const std::uint32_t reciprocal =
        reciprocals[direction * kPaddedWords + column];
    const std::uint32_t q = reduce_device(
        static_cast<std::uint32_t>(shared.quotients[row]), modulus,
        reciprocal);
    const std::uint32_t remove = multiply_device(
        q, products[direction * kPaddedWords + column], modulus,
        reciprocal);
    const std::uint16_t value = static_cast<std::uint16_t>(
        subtract_device(shared.dot_modulus[row][column], remove, modulus));
    if (column < kBaseWords)
      raw[row * kPaddedWords + column] = value;
    else
      raw_redundant[row] = value;
  }
  __syncwarp();

  if (lane < kTargets) {
    shared.corrected[lane] = 0u;
    std::uint16_t value = raw_redundant[lane];
    if (exact && value != known_redundant[lane]) {
      value = static_cast<std::uint16_t>(subtract_device(
          value, products[direction * kPaddedWords + kBaseWords],
          redundant_modulus));
      if (value != known_redundant[lane])
        set_error(output, 4u);
      else
        shared.corrected[lane] = 1u;
    }
    final_redundant[lane] = value;
  }
  __syncwarp();
  constexpr std::size_t main_cells = kTargets * kBaseWords;
  for (std::size_t cell = lane; cell < main_cells; cell += 32u) {
    const std::size_t row = cell / kBaseWords;
    const std::size_t column = cell % kBaseWords;
    std::uint16_t value = raw[row * kPaddedWords + column];
    if (shared.corrected[row] != 0u) {
      value = static_cast<std::uint16_t>(subtract_device(
          value, products[direction * kPaddedWords + column],
          output_moduli[direction * kPaddedWords + column]));
    }
    final[row * kPaddedWords + column] = value;
  }
  __syncwarp();
}

__device__ void montgomery_step_device(
    bool square, const unsigned char* b_tiles,
    const std::uint64_t* weights, const std::uint16_t* output_moduli,
    const std::uint16_t* products, const std::uint32_t* reciprocals,
    std::uint16_t redundant_modulus, const DeviceGroup& group,
    Shared16& shared, DeviceOutput* output) {
  const unsigned lane = threadIdx.x & 31u;
  constexpr std::size_t main_cells = kTargets * kBaseWords;
  for (std::size_t cell = lane; cell < main_cells; cell += 32u) {
    const std::size_t target = cell / kBaseWords;
    const std::size_t word = cell % kBaseWords;
    const std::uint32_t modulus = output_moduli[kPaddedWords + word];
    const std::uint32_t reciprocal = reciprocals[kPaddedWords + word];
    const std::uint32_t right = square ? shared.state_m[target][word]
                                       : shared.multiplier_m[target][word];
    const std::uint32_t product = multiply_device(
        shared.state_m[target][word], right, modulus, reciprocal);
    shared.q_m[target][word] = static_cast<std::uint16_t>(multiply_device(
        product, group.target[target].neg_inverse_m[word], modulus,
        reciprocal));
  }
  __syncwarp();
  convert_device_streamed(
      0u, &shared.q_m[0][0], nullptr, false, b_tiles, weights,
      output_moduli, products, reciprocals, redundant_modulus, shared,
      &shared.q_n[0][0], shared.q_r, &shared.q_n[0][0], shared.q_r,
      output);

  for (std::size_t cell = lane; cell < main_cells; cell += 32u) {
    const std::size_t target = cell / kBaseWords;
    const std::size_t word = cell % kBaseWords;
    const std::uint32_t modulus = output_moduli[word];
    const std::uint32_t reciprocal = reciprocals[word];
    const std::uint32_t right = square ? shared.state_n[target][word]
                                       : shared.multiplier_n[target][word];
    const std::uint32_t ab = multiply_device(
        shared.state_n[target][word], right, modulus, reciprocal);
    const std::uint32_t qp = multiply_device(
        shared.q_n[target][word], group.target[target].modulus_n[word],
        modulus, reciprocal);
    shared.c_n[target][word] = static_cast<std::uint16_t>(multiply_device(
        add_device(ab, qp, modulus), group.inverse_m_n[word], modulus,
        reciprocal));
  }
  if (lane < kTargets) {
    const std::uint32_t modulus = redundant_modulus;
    const std::uint32_t reciprocal = reciprocals[kBaseWords];
    const std::uint32_t right = square ? shared.state_r[lane]
                                       : shared.multiplier_r[lane];
    const std::uint32_t ab = multiply_device(
        shared.state_r[lane], right, modulus, reciprocal);
    const std::uint32_t qp = multiply_device(
        shared.q_r[lane], group.target[lane].modulus_redundant, modulus,
        reciprocal);
    shared.c_r[lane] = static_cast<std::uint16_t>(multiply_device(
        add_device(ab, qp, modulus), group.inverse_m_redundant, modulus,
        reciprocal));
  }
  __syncwarp();
  convert_device_streamed(
      1u, &shared.c_n[0][0], shared.c_r, true, b_tiles, weights,
      output_moduli, products, reciprocals, redundant_modulus, shared,
      &shared.c_m_raw[0][0], shared.c_m_raw_r, &shared.state_m[0][0],
      shared.state_r, output);
  for (std::size_t cell = lane; cell < main_cells; cell += 32u) {
    const std::size_t target = cell / kBaseWords;
    const std::size_t word = cell % kBaseWords;
    shared.state_n[target][word] = shared.c_n[target][word];
  }
  if (lane == 0u) {
    for (std::size_t target = 0u; target < kTargets; ++target)
      output->corrections += shared.corrected[target];
    output->operations += kTargets;
  }
  __syncwarp();
}

__global__ void rns_c5_recip_window16_stream_kernel(
    const unsigned char* b_tiles, const std::uint64_t* weights,
    const std::uint16_t* output_moduli, const std::uint16_t* products,
    const std::uint32_t* reciprocals, std::uint16_t redundant_modulus,
    const DeviceGroup* groups, std::size_t group_count,
    DeviceOutput* outputs) {
  if (threadIdx.x >= 32u || blockIdx.x >= group_count)
    return;
  const unsigned lane = threadIdx.x & 31u;
  const DeviceGroup& group = groups[blockIdx.x];
  DeviceOutput* output = outputs + blockIdx.x;
  __shared__ Shared16 shared;
  if (lane == 0u) {
    output->error_mask = 0u;
    output->corrections = 0u;
    output->operations = 0u;
  }
  constexpr std::size_t main_cells = kTargets * kBaseWords;
  const std::uint32_t leading_position = 765u;
  for (std::size_t cell = lane; cell < main_cells; cell += 32u) {
    const std::size_t target = cell / kBaseWords;
    const std::size_t word = cell % kBaseWords;
    const std::uint32_t index = extract_bits_le(
        group.target[target].exponent, leading_position, kWindowBits);
    shared.state_m[target][word] =
        group.target[target].window_m[index][word];
    shared.state_n[target][word] =
        group.target[target].window_n[index][word];
  }
  if (lane < kTargets) {
    const std::uint32_t index = extract_bits_le(
        group.target[lane].exponent, leading_position, kWindowBits);
    shared.state_r[lane] =
        group.target[lane].window_redundant[index];
  }
  __syncwarp();

  std::uint32_t position = leading_position;
  for (std::size_t round = 0u; round < kWindowRounds; ++round) {
    for (std::size_t square = 0u; square < kWindowBits; ++square) {
      montgomery_step_device(
          true, b_tiles, weights, output_moduli, products, reciprocals,
          redundant_modulus, group, shared, output);
    }
    position -= kWindowBits;
    for (std::size_t cell = lane; cell < main_cells; cell += 32u) {
      const std::size_t target = cell / kBaseWords;
      const std::size_t word = cell % kBaseWords;
      const std::uint32_t index = extract_bits_le(
          group.target[target].exponent, position, kWindowBits);
      shared.multiplier_m[target][word] =
          group.target[target].window_m[index][word];
      shared.multiplier_n[target][word] =
          group.target[target].window_n[index][word];
    }
    if (lane < kTargets) {
      const std::uint32_t index = extract_bits_le(
          group.target[lane].exponent, position, kWindowBits);
      shared.multiplier_r[lane] =
          group.target[lane].window_redundant[index];
    }
    __syncwarp();
    montgomery_step_device(
        false, b_tiles, weights, output_moduli, products, reciprocals,
        redundant_modulus, group, shared, output);
  }

  for (std::size_t cell = lane; cell < main_cells; cell += 32u) {
    const std::size_t target = cell / kBaseWords;
    const std::size_t word = cell % kBaseWords;
    output->final_m[target][word] = shared.state_m[target][word];
    output->final_n[target][word] = shared.state_n[target][word];
  }
  if (lane < kTargets) {
    output->final_redundant[lane] = shared.state_r[lane];
    bool match = true;
    for (std::size_t word = 0u; word < kBaseWords; ++word) {
      match = match && shared.state_m[lane][word] ==
                           group.target[lane].expected_montgomery_m[word];
    }
    output->decisions[lane] = match ? 1u : 0u;
    if (output->decisions[lane] != group.target[lane].expected_pass)
      set_error(output, 8u);
  }
}

struct HostGateResult {
  double legacy_seconds = 0.0;
  double streamed_seconds = 0.0;
  std::uint64_t corrections = 0u;
  std::uint64_t differential_values = 0u;
  std::uint64_t digest = UINT64_C(1469598103934665603);
  std::array<std::uint64_t, 3u> representatives{};
  std::uint64_t passes = 0u;
};

HostGateResult run_host_gate(HostCommon* common) {
  build_windows(common);
  std::array<RnsValue, kTargets> legacy{};
  std::array<RnsValue, kTargets> streamed{};
  const std::uint32_t leading_position = 765u;
  for (std::size_t target = 0u; target < kTargets; ++target) {
    const std::uint32_t index = extract_bits_le(
        common->target[target].exponent.data(), leading_position,
        kWindowBits);
    legacy[target] = common->target[target].window[index];
    streamed[target] = legacy[target];
  }

  HostGateResult gate;
  std::uint32_t position = leading_position;
  std::uint64_t operations = 0u;
  auto execute = [&](bool square) {
    std::array<RnsValue, kTargets> legacy_next{};
    std::array<RnsValue, kTargets> streamed_next{};
    const auto legacy_begin = std::chrono::steady_clock::now();
    for (std::size_t target = 0u; target < kTargets; ++target) {
      const std::uint32_t index = square
          ? 0u
          : extract_bits_le(common->target[target].exponent.data(),
                            position, kWindowBits);
      const RnsValue& right =
          square ? legacy[target] : common->target[target].window[index];
      std::uint64_t corrections = 0u;
      legacy_next[target] = multiply_host(
          *common, common->target[target], legacy[target], right,
          Mapping::Legacy, &corrections);
    }
    gate.legacy_seconds += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - legacy_begin).count();

    const auto streamed_begin = std::chrono::steady_clock::now();
    for (std::size_t target = 0u; target < kTargets; ++target) {
      const std::uint32_t index = square
          ? 0u
          : extract_bits_le(common->target[target].exponent.data(),
                            position, kWindowBits);
      const RnsValue& right = square
          ? streamed[target]
          : common->target[target].window[index];
      std::uint64_t corrections = 0u;
      streamed_next[target] = multiply_host(
          *common, common->target[target], streamed[target], right,
          Mapping::Streamed, &corrections);
      gate.corrections += corrections;
    }
    gate.streamed_seconds += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - streamed_begin).count();

    for (std::size_t target = 0u; target < kTargets; ++target) {
      require(same_value(legacy_next[target], streamed_next[target]),
              "legacy/streamed operation mismatch");
      for (std::size_t word = 0u; word < kBaseWords; ++word) {
        mix_digest(&gate.digest, streamed_next[target].m[word]);
        mix_digest(&gate.digest, streamed_next[target].n[word]);
        gate.differential_values += 2u;
      }
      mix_digest(&gate.digest, streamed_next[target].redundant);
      ++gate.differential_values;
    }
    legacy = legacy_next;
    streamed = streamed_next;
    ++operations;
  };

  for (std::size_t round = 0u; round < kWindowRounds; ++round) {
    for (std::size_t square = 0u; square < kWindowBits; ++square)
      execute(true);
    position -= kWindowBits;
    execute(false);
  }
  require(position == 0u && operations == kWindowOperations,
          "window schedule conservation mismatch");

  RnsValue raw_one;
  for (std::size_t word = 0u; word < kBaseWords; ++word) {
    raw_one.m[word] = 1u;
    raw_one.n[word] = 1u;
  }
  raw_one.redundant = 1u;
  for (std::size_t target = 0u; target < kTargets; ++target) {
    require(montgomery_decision(common->target[target], streamed[target]) ==
                common->target[target].expected_pass,
            "Montgomery-domain Euler decision mismatch");
    gate.passes += common->target[target].expected_pass ? 1u : 0u;
    std::uint64_t legacy_corrections = 0u;
    std::uint64_t streamed_corrections = 0u;
    const RnsValue decoded_legacy = multiply_host(
        *common, common->target[target], legacy[target], raw_one,
        Mapping::Legacy, &legacy_corrections);
    const RnsValue decoded_streamed = multiply_host(
        *common, common->target[target], streamed[target], raw_one,
        Mapping::Streamed, &streamed_corrections);
    require(same_value(decoded_legacy, decoded_streamed),
            "terminal decode differential mismatch");
    const unsigned representative = terminal_representative(
        *common, common->target[target], decoded_streamed);
    ++gate.representatives[representative];
  }
  return gate;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3 || std::string(argv[1]) != "--fixture") {
    std::cerr << "usage: e03d-rns-c5-recip-window16-stream "
                 "--fixture e03d-rns-full-corpus-fixture.bin\n";
    return 2;
  }
  try {
    const std::vector<unsigned char> bytes = read_file(argv[2]);
    HostCommon common = parse_fixture(bytes);
    const HostGateResult gate = run_host_gate(&common);
    const double host_ratio = gate.legacy_seconds / gate.streamed_seconds;
    const double static_wmma_ratio =
        (1535.0 / static_cast<double>(kWindowOperations)) *
        (static_cast<double>(kTargets) / 8.0);
    const std::uint64_t legacy_wmma_per_target = 24560u;
    const std::uint64_t successor_wmma_per_target =
        2u * kPlanes * kTiles * kTiles * kWindowOperations / kTargets;
    require(successor_wmma_per_target == 7344u,
            "successor WMMA accounting mismatch");
    std::cout << std::fixed << std::setprecision(9)
              << "E03D_RNS_C5_RECIP_WINDOW16_STREAM status=EXACT_PASS"
              << " corpus_fnv64=" << common.corpus_fnv
              << " targets=" << kTargets
              << " operations_per_target=" << kWindowOperations
              << " differential_values=" << gate.differential_values
              << " corrections=" << gate.corrections
              << " passes=" << gate.passes
              << " representative0=" << gate.representatives[0]
              << " representative1=" << gate.representatives[1]
              << " representative2=" << gate.representatives[2]
              << " digest_fnv64=" << gate.digest
              << " host_legacy_seconds=" << gate.legacy_seconds
              << " host_streamed_seconds=" << gate.streamed_seconds
              << " host_streamed_throughput_ratio=" << host_ratio
              << " legacy_wmma_per_target=" << legacy_wmma_per_target
              << " successor_wmma_per_target="
              << successor_wmma_per_target
              << " static_physical_wmma_ratio=" << static_wmma_ratio
              << " shared_bytes=" << sizeof(Shared16)
              << " exact_claim=1 cuda_compile_claim=1"
              << " cuda_execution_claim=0 miner_e2e_claim=0 promotion=0\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "E03D_RNS_C5_RECIP_WINDOW16_STREAM FAIL "
              << error.what() << '\n';
    return 1;
  }
}

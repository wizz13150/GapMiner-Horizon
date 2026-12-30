// SPDX-License-Identifier: GPL-3.0-or-later
// Exact sm_86 C4 gate: full Euler-Jacobi RNS over 2,160 authentic S512 moduli.
#include <cuda_runtime.h>
#include <mma.h>

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <bcrypt.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// Reuse the sealed C3a device arithmetic without mutating its evidence bytes.
namespace c4_c3a_support { namespace c3_c2_support {} }
namespace c3_c2_support = ::c4_c3a_support::c3_c2_support;
namespace c4_c3a_support {
#include "e03d-fixed-base-rns-tensor-c3a.cu"
}

namespace {

namespace c3a = ::c4_c3a_support;
namespace c2s = ::c4_c3a_support::c3_c2_support;
namespace c1s = ::c4_c3a_support::c3_c2_support::c2_c1_cuda_support;

constexpr std::size_t kTargets = 2160u;
constexpr std::size_t kTargetsPerGroup = c2s::kC2Targets;
constexpr std::size_t kGroups = kTargets / kTargetsPerGroup;
constexpr std::size_t kBaseWords = c2s::kBaseWords;
constexpr std::size_t kPaddedWords = c2s::kPaddedWords;
constexpr std::size_t kTargetBytes = c2s::kC2TargetBytes;
constexpr std::size_t kFullOperations = c2s::kC2FullOperations;
constexpr std::size_t kDirections = c2s::kDirections;
constexpr std::size_t kOutputs = c1s::kOutputs;
constexpr std::size_t kTiles = c2s::kTiles;
constexpr std::size_t kTile = c2s::kTile;
constexpr std::size_t kTileElements = c2s::kTileElements;
constexpr std::size_t kBTilesBytes =
    kDirections * 2u * kTiles * kTiles * kTileElements;
constexpr std::size_t kFixtureBytes = 2355242u;
constexpr std::uint64_t kCorpusFnv = UINT64_C(14499467398653917612);
constexpr std::uint64_t kOperationsPerGroup =
    kTargetsPerGroup * kFullOperations;
constexpr std::uint64_t kOperationsPerLaunch =
    kTargets * kFullOperations;
constexpr std::uint64_t kExtensionsPerLaunch =
    2u * kGroups * kFullOperations;
constexpr std::uint64_t kLogicalMmaPerExtension =
    c2s::kPlanes * kTiles * kTiles;
constexpr std::uint64_t kLogicalMmaPerLaunch =
    kExtensionsPerLaunch * kLogicalMmaPerExtension;
constexpr std::uint64_t kMaximumRepeats = 128u;
constexpr char kFixtureSha256[] =
    "3ae80b3f690234f9e3bb056243a09e6cb54c2bb652f9d3cf4e535e19a8557f5c";

static_assert(kTargets % kTargetsPerGroup == 0u, "C4 group divisibility");
static_assert(kGroups == 270u, "C4 group count drift");
static_assert(kFullOperations == 1535u, "C4 operation count drift");
static_assert(kBTilesBytes == 16384u, "C4 matrix byte count drift");
static_assert(kOperationsPerGroup == 12280u, "C4 group operation drift");
static_assert(kOperationsPerLaunch == 3315600u, "C4 launch operation drift");
static_assert(kExtensionsPerLaunch == 828900u, "C4 extension count drift");
static_assert(kLogicalMmaPerLaunch == 53049600u, "C4 WMMA count drift");

struct CudaEvent {
  cudaEvent_t value{};
  CudaEvent() { c2s::cuda_require(cudaEventCreate(&value), "cudaEventCreate"); }
  ~CudaEvent() { if (value != nullptr) cudaEventDestroy(value); }
  CudaEvent(const CudaEvent&) = delete;
  CudaEvent& operator=(const CudaEvent&) = delete;
};

struct Reader {
  const std::vector<unsigned char>& bytes;
  std::size_t offset = 0u;

  void need(std::size_t count) const {
    c2s::require(offset <= bytes.size() && count <= bytes.size() - offset,
                 "C4 fixture truncated");
  }
  std::uint16_t u16() {
    need(2u);
    const std::uint16_t value = static_cast<std::uint16_t>(bytes[offset]) |
        static_cast<std::uint16_t>(bytes[offset + 1u]) << 8u;
    offset += 2u;
    return value;
  }
  std::uint32_t u32() {
    need(4u);
    std::uint32_t value = 0u;
    for (unsigned shift = 0u; shift < 4u; ++shift)
      value |= static_cast<std::uint32_t>(bytes[offset + shift]) <<
               (8u * shift);
    offset += 4u;
    return value;
  }
  std::uint64_t u64() {
    need(8u);
    std::uint64_t value = 0u;
    for (unsigned shift = 0u; shift < 8u; ++shift)
      value |= static_cast<std::uint64_t>(bytes[offset + shift]) <<
               (8u * shift);
    offset += 8u;
    return value;
  }
  template <std::size_t N>
  void raw(std::array<unsigned char, N>& destination) {
    need(N);
    std::copy_n(bytes.data() + offset, N, destination.data());
    offset += N;
  }
};

struct ExpectedTarget {
  std::uint32_t row = 0u;
  std::uint32_t hazard = 0u;
  std::uint32_t offset = 0u;
  std::array<unsigned char, kTargetBytes> modulus{};
  std::array<unsigned char, kTargetBytes> gmp_result{};
  bool euler_pass = false;
};

struct Fixture {
  std::array<unsigned char, kBTilesBytes> b_tiles{};
  std::array<std::uint64_t, kDirections * kPaddedWords> weights{};
  std::array<std::uint16_t, kDirections * kPaddedWords> output_moduli{};
  std::array<std::uint16_t, kDirections * kPaddedWords> products{};
  std::uint16_t redundant_modulus = 0u;
  std::vector<c2s::C2DeviceInput> groups;
  std::vector<ExpectedTarget> targets;
};

std::vector<unsigned char> read_fixture(const char* path) {
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  c2s::require(stream.good(), "C4 fixture open failed");
  const std::streamoff length = stream.tellg();
  c2s::require(length == static_cast<std::streamoff>(kFixtureBytes),
               "C4 fixture length mismatch");
  stream.seekg(0);
  std::vector<unsigned char> bytes(kFixtureBytes);
  stream.read(reinterpret_cast<char*>(bytes.data()), length);
  c2s::require(stream.good(), "C4 fixture read failed");
  return bytes;
}

std::string lower_hex(std::string value) {
  std::transform(value.begin(), value.end(), value.begin(),
                 [](unsigned char c) {
                   return static_cast<char>(std::tolower(c));
                 });
  return value;
}

std::uint64_t parse_u64(const char* text, const char* name,
                        std::uint64_t minimum, std::uint64_t maximum) {
  c2s::require(text != nullptr && *text != '\0',
               std::string("missing ") + name);
  char* end = nullptr;
  errno = 0;
  const unsigned long long value = std::strtoull(text, &end, 10);
  c2s::require(errno == 0 && end != text && *end == '\0' &&
               value >= minimum && value <= maximum,
               std::string("invalid ") + name);
  return static_cast<std::uint64_t>(value);
}

std::size_t bit_length(
    const std::array<unsigned char, kTargetBytes>& value) {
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

std::array<unsigned char, kTargetBytes> half_modulus_minus_one(
    const std::array<unsigned char, kTargetBytes>& modulus) {
  c2s::require((modulus[0] & 1u) != 0u, "C4 even modulus");
  std::array<unsigned char, kTargetBytes> value = modulus;
  --value[0];
  unsigned carry = 0u;
  for (std::size_t index = value.size(); index-- > 0u;) {
    const unsigned next = value[index] & 1u;
    value[index] = static_cast<unsigned char>(
        (value[index] >> 1u) | (carry << 7u));
    carry = next;
  }
  return value;
}

bool is_one(const std::array<unsigned char, kTargetBytes>& value) {
  if (value[0] != 1u)
    return false;
  return std::all_of(value.begin() + 1u, value.end(),
                     [](unsigned char byte) { return byte == 0u; });
}

bool is_modulus_minus_one(
    const std::array<unsigned char, kTargetBytes>& value,
    const std::array<unsigned char, kTargetBytes>& modulus) {
  std::array<unsigned char, kTargetBytes> expected = modulus;
  --expected[0];
  return value == expected;
}

bool less_than(
    const std::array<unsigned char, kTargetBytes>& left,
    const std::array<unsigned char, kTargetBytes>& right) {
  for (std::size_t index = left.size(); index-- > 0u;) {
    if (left[index] != right[index])
      return left[index] < right[index];
  }
  return false;
}

bool passes_base_two_euler_jacobi(
    const std::array<unsigned char, kTargetBytes>& result,
    const std::array<unsigned char, kTargetBytes>& modulus) {
  const unsigned residue = modulus[0] & 7u;
  if (residue == 1u || residue == 7u)
    return is_one(result);
  if (residue == 3u || residue == 5u)
    return is_modulus_minus_one(result, modulus);
  return false;
}

std::uint64_t fnv_corpus_value(
    std::uint64_t hash,
    const std::array<unsigned char, kTargetBytes>& modulus) {
  std::size_t count = modulus.size();
  while (count != 0u && modulus[count - 1u] == 0u)
    --count;
  for (unsigned shift = 0u; shift < 8u; ++shift) {
    hash ^= static_cast<unsigned char>((count >> (8u * shift)) & 0xffu);
    hash *= UINT64_C(1099511628211);
  }
  for (std::size_t index = count; index-- > 0u;) {
    hash ^= modulus[index];
    hash *= UINT64_C(1099511628211);
  }
  return hash;
}

template <std::size_t N>
void read_words(Reader& reader, std::uint16_t (&destination)[N]) {
  for (std::size_t index = 0u; index < N; ++index)
    destination[index] = reader.u16();
}

Fixture parse_fixture(const std::vector<unsigned char>& bytes) {
  Reader reader{bytes};
  reader.need(8u);
  const char magic[8] = {'E','0','3','D','R','N','C','4'};
  c2s::require(std::equal(magic, magic + 8, bytes.data()),
               "C4 fixture magic mismatch");
  reader.offset = 8u;
  c2s::require(reader.u32() == 1u && reader.u32() == 0x01020304u &&
               reader.u32() == kTargets &&
               reader.u32() == kTargetsPerGroup &&
               reader.u32() == kGroups &&
               reader.u32() == kBaseWords &&
               reader.u32() == kPaddedWords &&
               reader.u32() == kTargetBytes &&
               reader.u32() == 767u &&
               reader.u32() == kFullOperations &&
               reader.u32() == 2440u &&
               reader.u32() == 1u && reader.u32() == 11128u,
               "C4 fixture header mismatch");
  c2s::require(reader.u64() == kCorpusFnv,
               "C4 fixture corpus identity mismatch");

  Fixture fixture{};
  fixture.redundant_modulus = static_cast<std::uint16_t>(reader.u32());
  c2s::require(fixture.redundant_modulus > 49u,
               "C4 redundant modulus bound mismatch");
  reader.raw(fixture.b_tiles);
  for (std::uint64_t& value : fixture.weights)
    value = reader.u64();
  for (std::uint16_t& value : fixture.output_moduli)
    value = reader.u16();
  for (std::uint16_t& value : fixture.products)
    value = reader.u16();

  fixture.groups.resize(kGroups);
  fixture.targets.resize(kTargets);
  std::array<std::uint16_t, kPaddedWords> inverse_m_n{};
  for (std::uint16_t& value : inverse_m_n)
    value = reader.u16();
  const std::uint16_t inverse_m_redundant = reader.u16();
  for (c2s::C2DeviceInput& group : fixture.groups) {
    std::copy(inverse_m_n.begin(), inverse_m_n.end(), group.inverse_m_n);
    group.inverse_m_redundant = inverse_m_redundant;
  }

  std::uint64_t corpus_fnv = UINT64_C(1469598103934665603);
  std::uint64_t euler_passes = 0u;
  std::array<std::uint64_t, 8> rows{};
  for (std::size_t index = 0u; index < kTargets; ++index) {
    ExpectedTarget& expected = fixture.targets[index];
    expected.row = reader.u32();
    expected.hazard = reader.u32();
    expected.offset = reader.u32();
    const std::uint32_t width = reader.u32();
    c2s::require(expected.row < rows.size() &&
                 expected.hazard == 2440u + expected.row &&
                 expected.offset >= 1u && expected.offset < 11128u &&
                 width == 768u,
                 "C4 target identity mismatch");
    ++rows[expected.row];
    std::array<unsigned char, kTargetBytes> exponent{};
    reader.raw(expected.modulus);
    reader.raw(exponent);
    reader.raw(expected.gmp_result);
    c2s::require(bit_length(expected.modulus) == 768u &&
                 bit_length(exponent) == 767u &&
                 exponent == half_modulus_minus_one(expected.modulus),
                 "C4 exponent derivation mismatch");
    corpus_fnv = fnv_corpus_value(corpus_fnv, expected.modulus);

    c2s::C2DeviceTarget& target =
        fixture.groups[index / kTargetsPerGroup]
            .target[index % kTargetsPerGroup];
    read_words(reader, target.neg_p_inverse_m);
    read_words(reader, target.modulus_n);
    target.modulus_redundant = reader.u16();
    read_words(reader, target.mont_one_m);
    read_words(reader, target.mont_one_n);
    target.mont_one_redundant = reader.u16();
    read_words(reader, target.mont_two_m);
    read_words(reader, target.mont_two_n);
    target.mont_two_redundant = reader.u16();
    std::copy(exponent.begin(), exponent.end(), target.exponent_le);
    const std::uint32_t fixture_pass = reader.u32();
    c2s::require(less_than(expected.gmp_result, expected.modulus),
                 "C4 GMP representative outside modulus");
    expected.euler_pass = passes_base_two_euler_jacobi(
        expected.gmp_result, expected.modulus);
    c2s::require(fixture_pass == (expected.euler_pass ? 1u : 0u),
                 "C4 Euler decision mismatch");
    euler_passes += expected.euler_pass;
  }
  c2s::require(reader.offset == bytes.size(), "C4 fixture trailing bytes");
  std::vector<std::array<unsigned char, kTargetBytes>> unique_moduli;
  unique_moduli.reserve(fixture.targets.size());
  for (const ExpectedTarget& target : fixture.targets)
    unique_moduli.push_back(target.modulus);
  std::sort(unique_moduli.begin(), unique_moduli.end());
  c2s::require(std::adjacent_find(unique_moduli.begin(), unique_moduli.end()) ==
                   unique_moduli.end(),
               "C4 duplicate modulus");
  c2s::require(corpus_fnv == kCorpusFnv && euler_passes == 104u &&
               std::all_of(rows.begin(), rows.end(),
                           [](std::uint64_t count) { return count != 0u; }),
               "C4 corpus conservation mismatch");

  std::uint64_t padding_nonzero = 0u;
  for (std::size_t direction = 0u; direction < kDirections; ++direction) {
    for (std::size_t word = kBaseWords; word < kPaddedWords; ++word)
      padding_nonzero += fixture.weights[direction * kPaddedWords + word] != 0u;
    for (std::size_t word = kOutputs; word < kPaddedWords; ++word) {
      padding_nonzero +=
          fixture.output_moduli[direction * kPaddedWords + word] != 0u;
      padding_nonzero +=
          fixture.products[direction * kPaddedWords + word] != 0u;
    }
  }
  for (std::size_t word = kBaseWords; word < kPaddedWords; ++word)
    padding_nonzero += inverse_m_n[word] != 0u;
  for (const c2s::C2DeviceInput& group : fixture.groups) {
    for (const c2s::C2DeviceTarget& target : group.target) {
      for (std::size_t word = kBaseWords; word < kPaddedWords; ++word) {
        padding_nonzero += target.neg_p_inverse_m[word] != 0u;
        padding_nonzero += target.modulus_n[word] != 0u;
        padding_nonzero += target.mont_one_m[word] != 0u;
        padding_nonzero += target.mont_one_n[word] != 0u;
        padding_nonzero += target.mont_two_m[word] != 0u;
        padding_nonzero += target.mont_two_n[word] != 0u;
      }
    }
  }
  for (std::size_t direction = 0u; direction < kDirections; ++direction) {
    for (std::size_t plane = 0u; plane < 2u; ++plane) {
      for (std::size_t out_tile = 0u; out_tile < kTiles; ++out_tile) {
        for (std::size_t k_tile = 0u; k_tile < kTiles; ++k_tile) {
          const std::size_t base =
              ((((direction * 2u + plane) * kTiles + out_tile) *
                 kTiles + k_tile) * kTileElements);
          for (std::size_t column = 0u; column < kTile; ++column) {
            const std::size_t output = out_tile * kTile + column;
            for (std::size_t inner = 0u; inner < kTile; ++inner) {
              const std::size_t word = k_tile * kTile + inner;
              if (word >= kBaseWords || output >= kOutputs)
                padding_nonzero +=
                    fixture.b_tiles[base + column * kTile + inner] != 0u;
            }
          }
        }
      }
    }
  }
  c2s::require(padding_nonzero == 0u, "C4 nonzero host padding");
  return fixture;
}

__global__ void rns_tensor_c4_grid_kernel(
    const unsigned char* b_tiles, const std::uint64_t* weights,
    const std::uint16_t* output_moduli, const std::uint16_t* product_out,
    std::uint16_t redundant_modulus, const c2s::C2DeviceInput* inputs,
    c3a::C3aOutput* outputs, std::size_t group_count) {
  if (blockIdx.x >= group_count || threadIdx.x >= 32u)
    return;
  const unsigned lane = threadIdx.x & 31u;
  const c2s::C2DeviceInput* input = inputs + blockIdx.x;
  c3a::C3aOutput* output = outputs + blockIdx.x;
  __shared__ c2s::C2Shared shared;

  constexpr std::size_t main_cells = kTargetsPerGroup * kBaseWords;
  for (std::size_t index = lane; index < main_cells; index += 32u) {
    const std::size_t target = index / kBaseWords;
    const std::size_t word = index % kBaseWords;
    shared.state_m[target][word] = input->target[target].mont_one_m[word];
    shared.state_n[target][word] = input->target[target].mont_one_n[word];
    shared.base_m[target][word] = input->target[target].mont_one_m[word];
    shared.base_n[target][word] = input->target[target].mont_one_n[word];
  }
  if (lane < kTargetsPerGroup) {
    shared.state_r[lane] = input->target[lane].mont_one_redundant;
    shared.base_r[lane] = input->target[lane].mont_one_redundant;
  }
  __syncwarp();

  for (std::size_t operation = 0u; operation < kFullOperations; ++operation)
    c3a::c3a_montgomery_step(
        true, operation, b_tiles, weights, output_moduli, product_out,
        redundant_modulus, input, shared, output);

  for (std::size_t index = lane; index < main_cells; index += 32u) {
    const std::size_t target = index / kBaseWords;
    const std::size_t word = index % kBaseWords;
    output->final_m[target][word] = shared.state_m[target][word];
    output->final_n[target][word] = shared.state_n[target][word];
  }
  if (lane < kTargetsPerGroup)
    output->final_redundant[lane] = shared.state_r[lane];
}

std::uint16_t mod_le(
    const std::array<unsigned char, kTargetBytes>& value,
    std::uint16_t modulus) {
  std::uint32_t result = 0u;
  for (std::size_t index = value.size(); index-- > 0u;)
    result = (result * 256u + value[index]) % modulus;
  return static_cast<std::uint16_t>(result);
}

void fnv_u16(std::uint64_t& value, std::uint16_t word) {
  for (unsigned shift = 0u; shift < 16u; shift += 8u) {
    value ^= static_cast<unsigned char>((word >> shift) & 0xffu);
    value *= UINT64_C(1099511628211);
  }
}

void fnv_u64(std::uint64_t& value, std::uint64_t word) {
  for (unsigned shift = 0u; shift < 64u; shift += 8u) {
    value ^= static_cast<unsigned char>((word >> shift) & 0xffu);
    value *= UINT64_C(1099511628211);
  }
}

bool terminal_matches(
    const c3a::C3aOutput& output, std::size_t slot,
    const ExpectedTarget& expected, const Fixture& fixture,
    unsigned representative) {
  for (std::size_t word = 0u; word < kBaseWords; ++word) {
    const std::uint16_t modulus_m =
        fixture.output_moduli[kPaddedWords + word];
    const std::uint16_t modulus_n = fixture.output_moduli[word];
    const std::uint32_t expected_m =
        (mod_le(expected.gmp_result, modulus_m) +
         representative * mod_le(expected.modulus, modulus_m)) % modulus_m;
    const std::uint32_t expected_n =
        (mod_le(expected.gmp_result, modulus_n) +
         representative * mod_le(expected.modulus, modulus_n)) % modulus_n;
    if (output.final_m[slot][word] != expected_m ||
        output.final_n[slot][word] != expected_n)
      return false;
  }
  const std::uint32_t expected_r =
      (mod_le(expected.gmp_result, fixture.redundant_modulus) +
       representative * mod_le(expected.modulus, fixture.redundant_modulus)) %
      fixture.redundant_modulus;
  return output.final_redundant[slot] == expected_r;
}

struct Validation {
  std::uint64_t digest = UINT64_C(1469598103934665603);
  std::uint64_t full_corrections = 0u;
  std::uint64_t euler_passes = 0u;
  std::uint64_t terminal_checks = 0u;
  std::array<std::uint64_t, 3> representatives{};
  std::vector<std::uint64_t> corrections_by_group;
};

Validation validate_outputs(
    const std::vector<c3a::C3aOutput>& outputs, const Fixture& fixture,
    std::uint64_t repeats,
    const std::vector<std::uint64_t>* expected_corrections) {
  c2s::require(outputs.size() == kGroups, "C4 output group count mismatch");
  Validation validation{};
  validation.corrections_by_group.resize(kGroups);
  for (std::size_t group = 0u; group < kGroups; ++group) {
    const c3a::C3aOutput& output = outputs[group];
    if (output.error_mask != 0u) {
      std::ostringstream message;
      message << "C4 device error group=" << group
              << " mask=" << output.error_mask
              << " bit=" << output.first_error_bit
              << " op=" << output.first_error_operation
              << " direction=" << output.first_error_direction
              << " index=" << output.first_error_index;
      throw std::runtime_error(message.str());
    }
    c2s::require(output.generated_operations == repeats * kOperationsPerGroup &&
                 output.terminal_operations == repeats * kOperationsPerGroup &&
                 output.prelude_corrections == 0u,
                 "C4 operation conservation mismatch");
    validation.corrections_by_group[group] = output.full_corrections;
    validation.full_corrections += output.full_corrections;
    if (expected_corrections != nullptr) {
      c2s::require((*expected_corrections)[group] <=
                       std::numeric_limits<std::uint64_t>::max() / repeats &&
                   output.full_corrections ==
                       (*expected_corrections)[group] * repeats,
                   "C4 correction conservation mismatch");
    }
    for (std::size_t slot = 0u; slot < kTargetsPerGroup; ++slot) {
      const std::size_t target = group * kTargetsPerGroup + slot;
      const ExpectedTarget& expected = fixture.targets[target];
      unsigned matched = 3u;
      unsigned matches = 0u;
      for (unsigned representative = 0u; representative < 3u;
           ++representative) {
        if (terminal_matches(output, slot, expected, fixture,
                             representative)) {
          matched = representative;
          ++matches;
        }
      }
      c2s::require(matches == 1u && matched < 3u,
                   "C4 terminal GMP representative mismatch");
      ++validation.representatives[matched];
      validation.euler_passes += expected.euler_pass;
      for (std::size_t word = 0u; word < kBaseWords; ++word) {
        fnv_u16(validation.digest, output.final_m[slot][word]);
        fnv_u16(validation.digest, output.final_n[slot][word]);
        validation.terminal_checks += 2u;
      }
      fnv_u16(validation.digest, output.final_redundant[slot]);
      ++validation.terminal_checks;
      fnv_u64(validation.digest, matched);
    }
  }
  c2s::require(validation.euler_passes == 104u &&
               validation.terminal_checks == kTargets * 101u &&
               validation.representatives[0] + validation.representatives[1] +
                   validation.representatives[2] == kTargets,
               "C4 terminal accounting mismatch");
  return validation;
}

struct RunResult {
  double gpu_ms = 0.0;
  double wall_ms = 0.0;
  double d2h_validate_ms = 0.0;
  Validation validation;
};

RunResult run_grid(
    std::uint64_t repeats, const unsigned char* d_b,
    const std::uint64_t* d_weights, const std::uint16_t* d_moduli,
    const std::uint16_t* d_products, std::uint16_t redundant_modulus,
    const c2s::C2DeviceInput* d_inputs, c3a::C3aOutput* d_outputs,
    const Fixture& fixture,
    const std::vector<std::uint64_t>* expected_corrections) {
  c2s::cuda_require(cudaMemset(
      d_outputs, 0, kGroups * sizeof(c3a::C3aOutput)),
      "cudaMemset C4 outputs");
  CudaEvent start;
  CudaEvent stop;
  c2s::cuda_require(cudaEventRecord(start.value), "cudaEventRecord C4 start");
  const auto wall_begin = std::chrono::steady_clock::now();
  for (std::uint64_t repeat = 0u; repeat < repeats; ++repeat) {
    rns_tensor_c4_grid_kernel<<<static_cast<unsigned>(kGroups), 32>>>(
        d_b, d_weights, d_moduli, d_products, redundant_modulus,
        d_inputs, d_outputs, kGroups);
  }
  c2s::cuda_require(cudaGetLastError(), "C4 kernel launch");
  c2s::cuda_require(cudaEventRecord(stop.value), "cudaEventRecord C4 stop");
  c2s::cuda_require(cudaEventSynchronize(stop.value),
                    "cudaEventSynchronize C4 stop");
  const auto wall_end = std::chrono::steady_clock::now();
  float elapsed_ms = 0.0f;
  c2s::cuda_require(cudaEventElapsedTime(&elapsed_ms, start.value, stop.value),
                    "cudaEventElapsedTime C4");

  const auto d2h_begin = std::chrono::steady_clock::now();
  std::vector<c3a::C3aOutput> outputs(kGroups);
  c2s::cuda_require(cudaMemcpy(
      outputs.data(), d_outputs, outputs.size() * sizeof(outputs.front()),
      cudaMemcpyDeviceToHost), "cudaMemcpy C4 outputs D2H");
  Validation validation = validate_outputs(
      outputs, fixture, repeats, expected_corrections);
  const auto d2h_end = std::chrono::steady_clock::now();

  RunResult result{};
  result.gpu_ms = elapsed_ms;
  result.wall_ms = std::chrono::duration<double, std::milli>(
      wall_end - wall_begin).count();
  result.d2h_validate_ms = std::chrono::duration<double, std::milli>(
      d2h_end - d2h_begin).count();
  result.validation = std::move(validation);
  return result;
}

int run_main(int argc, char** argv) {
  const char* fixture_path = c2s::argument(argc, argv, "--fixture");
  const char* expected_fixture = c2s::argument(
      argc, argv, "--expected-fixture-sha256");
  const char* expected_uuid_arg = c2s::argument(
      argc, argv, "--expected-uuid");
  const char* target_ms_arg = c2s::argument(argc, argv, "--target-ms");
  if (argc != 9 || fixture_path == nullptr || expected_fixture == nullptr ||
      expected_uuid_arg == nullptr || target_ms_arg == nullptr) {
    std::cerr << "usage: e03d-fixed-base-rns-tensor-c4-grid-bench "
                 "--fixture FILE --expected-fixture-sha256 HEX "
                 "--expected-uuid GPU-UUID --target-ms 5000..20000\n";
    return 2;
  }

  try {
    c2s::require(lower_hex(expected_fixture) == kFixtureSha256,
                 "caller C4 fixture SHA differs from compiled authority");
    const std::uint64_t target_ms = parse_u64(
        target_ms_arg, "--target-ms", 5000u, 20000u);
    const auto setup_wall_begin = std::chrono::steady_clock::now();
    const std::vector<unsigned char> bytes = read_fixture(fixture_path);
    c2s::require(c2s::sha256_hex(bytes) == kFixtureSha256,
                 "C4 fixture SHA mismatch");
    const Fixture fixture = parse_fixture(bytes);

    int device_count = 0;
    c2s::cuda_require(cudaGetDeviceCount(&device_count),
                      "cudaGetDeviceCount");
    c2s::require(device_count == 1,
                 "C4 requires exactly one visible CUDA device");
    cudaDeviceProp properties{};
    c2s::cuda_require(cudaGetDeviceProperties(&properties, 0),
                      "cudaGetDeviceProperties");
    c2s::require(properties.major == 8 && properties.minor == 6,
                 "C4 binary is restricted to sm_86");
    const std::string expected_uuid =
        c2s::normalize_uuid(expected_uuid_arg);
    const std::string observed_uuid = c2s::device_uuid_hex(properties.uuid);
    c2s::require(observed_uuid == expected_uuid,
                 "C4 CUDA device UUID mismatch");

    c2s::DeviceAllocation<unsigned char> d_b(fixture.b_tiles.size());
    c2s::DeviceAllocation<std::uint64_t> d_weights(fixture.weights.size());
    c2s::DeviceAllocation<std::uint16_t> d_moduli(
        fixture.output_moduli.size());
    c2s::DeviceAllocation<std::uint16_t> d_products(fixture.products.size());
    c2s::DeviceAllocation<c2s::C2DeviceInput> d_inputs(fixture.groups.size());
    c2s::DeviceAllocation<c3a::C3aOutput> d_outputs(kGroups);

    CudaEvent setup_start;
    CudaEvent setup_stop;
    c2s::cuda_require(cudaEventRecord(setup_start.value),
                      "cudaEventRecord C4 setup start");
    c2s::cuda_require(cudaMemcpyAsync(
        d_b.pointer, fixture.b_tiles.data(), fixture.b_tiles.size(),
        cudaMemcpyHostToDevice), "cudaMemcpyAsync C4 matrices");
    c2s::cuda_require(cudaMemcpyAsync(
        d_weights.pointer, fixture.weights.data(), sizeof(fixture.weights),
        cudaMemcpyHostToDevice), "cudaMemcpyAsync C4 weights");
    c2s::cuda_require(cudaMemcpyAsync(
        d_moduli.pointer, fixture.output_moduli.data(),
        sizeof(fixture.output_moduli), cudaMemcpyHostToDevice),
        "cudaMemcpyAsync C4 moduli");
    c2s::cuda_require(cudaMemcpyAsync(
        d_products.pointer, fixture.products.data(), sizeof(fixture.products),
        cudaMemcpyHostToDevice), "cudaMemcpyAsync C4 products");
    c2s::cuda_require(cudaMemcpyAsync(
        d_inputs.pointer, fixture.groups.data(),
        fixture.groups.size() * sizeof(fixture.groups.front()),
        cudaMemcpyHostToDevice), "cudaMemcpyAsync C4 inputs");
    c2s::cuda_require(cudaEventRecord(setup_stop.value),
                      "cudaEventRecord C4 setup stop");
    c2s::cuda_require(cudaEventSynchronize(setup_stop.value),
                      "cudaEventSynchronize C4 setup");
    float setup_gpu_ms = 0.0f;
    c2s::cuda_require(cudaEventElapsedTime(
        &setup_gpu_ms, setup_start.value, setup_stop.value),
        "cudaEventElapsedTime C4 setup");
    const auto setup_wall_end = std::chrono::steady_clock::now();
    const double setup_wall_ms = std::chrono::duration<double, std::milli>(
        setup_wall_end - setup_wall_begin).count();

    const RunResult warm = run_grid(
        1u, d_b.pointer, d_weights.pointer, d_moduli.pointer,
        d_products.pointer, fixture.redundant_modulus, d_inputs.pointer,
        d_outputs.pointer, fixture, nullptr);
    const RunResult calibration = run_grid(
        1u, d_b.pointer, d_weights.pointer, d_moduli.pointer,
        d_products.pointer, fixture.redundant_modulus, d_inputs.pointer,
        d_outputs.pointer, fixture, &warm.validation.corrections_by_group);
    c2s::require(warm.validation.digest == calibration.validation.digest &&
                 warm.validation.full_corrections ==
                     calibration.validation.full_corrections &&
                 calibration.gpu_ms > 0.0 && calibration.gpu_ms < 10000.0,
                 "C4 calibration identity/budget mismatch");
    std::uint64_t repeats = static_cast<std::uint64_t>(std::floor(
        static_cast<double>(target_ms) / calibration.gpu_ms));
    repeats = std::max<std::uint64_t>(
        1u, std::min<std::uint64_t>(kMaximumRepeats, repeats));
    c2s::require(repeats * calibration.gpu_ms <= 30000.0,
                 "C4 projected measurement exceeds internal budget");

    const RunResult measured = run_grid(
        repeats, d_b.pointer, d_weights.pointer, d_moduli.pointer,
        d_products.pointer, fixture.redundant_modulus, d_inputs.pointer,
        d_outputs.pointer, fixture, &warm.validation.corrections_by_group);
    c2s::require(measured.validation.digest == warm.validation.digest,
                 "C4 measured terminal identity mismatch");

    cudaFuncAttributes attributes{};
    c2s::cuda_require(cudaFuncGetAttributes(
        &attributes, rns_tensor_c4_grid_kernel),
        "cudaFuncGetAttributes C4");
    int driver_version = 0;
    int runtime_version = 0;
    c2s::cuda_require(cudaDriverGetVersion(&driver_version),
                      "cudaDriverGetVersion");
    c2s::cuda_require(cudaRuntimeGetVersion(&runtime_version),
                      "cudaRuntimeGetVersion");

    const double seconds = measured.gpu_ms / 1000.0;
    const double full_fermat_per_second =
        static_cast<double>(kTargets * repeats) / seconds;
    const double target_mont_per_second =
        static_cast<double>(kOperationsPerLaunch * repeats) / seconds;
    const double microseconds_per_full_fermat =
        1.0e6 / full_fermat_per_second;
    std::cout << std::fixed << std::setprecision(6)
              << "E03D_RNS_CUDA_C4 status=EXACT_PASS_FULL2160_EULER"
              << " device_uuid=" << c2s::canonical_uuid(observed_uuid)
              << " cc=" << properties.major << properties.minor
              << " driver_version=" << driver_version
              << " runtime_version=" << runtime_version
              << " fixture_sha256=" << kFixtureSha256
              << " targets_per_launch=" << kTargets
              << " groups=" << kGroups
              << " unique_moduli=" << kTargets
              << " exponent_bits=767 operations_per_target="
              << kFullOperations
              << " warm_gpu_ms=" << warm.gpu_ms
              << " calibration_gpu_ms=" << calibration.gpu_ms
              << " repeats=" << repeats
              << " measured_gpu_ms=" << measured.gpu_ms
              << " measured_wall_ms=" << measured.wall_ms
              << " d2h_validate_ms=" << measured.d2h_validate_ms
              << " setup_gpu_ms=" << setup_gpu_ms
              << " setup_wall_ms=" << setup_wall_ms
              << " full_fermat_per_second=" << full_fermat_per_second
              << " microseconds_per_full_fermat="
              << microseconds_per_full_fermat
              << " target_mont_per_second=" << target_mont_per_second
              << " generated=" << repeats * kOperationsPerLaunch
              << " terminal=" << repeats * kOperationsPerLaunch
              << " full_corrections="
              << measured.validation.full_corrections
              << " euler_passes=104 terminal_checks_per_replay="
              << measured.validation.terminal_checks
              << " representative0="
              << measured.validation.representatives[0]
              << " representative1="
              << measured.validation.representatives[1]
              << " representative2="
              << measured.validation.representatives[2]
              << " terminal_fnv64=" << measured.validation.digest
              << " extensions_per_launch=" << kExtensionsPerLaunch
              << " logical_wmma_calls_per_launch=" << kLogicalMmaPerLaunch
              << " registers=" << attributes.numRegs
              << " shared_bytes=" << attributes.sharedSizeBytes
              << " local_bytes=" << attributes.localSizeBytes
              << " exact_claim=1 full_euler_claim=1"
              << " cgbn_comparison_claim=0 miner_e2e_claim=0"
              << " filter_claim=0 promotion=0\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "E03D_RNS_CUDA_C4 FAIL " << error.what() << '\n';
    return 1;
  }
}

}  // namespace

int main(int argc, char** argv) { return run_main(argc, argv); }

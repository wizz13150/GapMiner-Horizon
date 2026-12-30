// SPDX-License-Identifier: GPL-3.0-or-later
// Exact sm_86 CUDA C0 falsifier for the E03d fixed-base RNS extension.
#include <cuda_runtime.h>
#include <mma.h>

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <bcrypt.h>
#pragma comment(lib, "bcrypt.lib")

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr std::size_t kBaseWords = 50u;
constexpr std::size_t kOutputs = 51u;  // 50 base words plus redundant.
constexpr std::size_t kPaddedWords = 64u;
constexpr std::size_t kVectors = 4u;
constexpr std::size_t kDirections = 2u;
constexpr std::size_t kPlanes = 4u;
constexpr std::size_t kTile = 16u;
constexpr std::size_t kTiles = 4u;
constexpr std::size_t kTileElements = kTile * kTile;
constexpr std::size_t kFixtureBytes = 12784u;
constexpr std::uint64_t kCorpusFnv = UINT64_C(14499467398653917612);
constexpr std::uint64_t kFixtureFnv = UINT64_C(3489417048724089121);
constexpr std::uint64_t kSyntheticRelationFnv =
    UINT64_C(3564933891048563067);
constexpr char kFixtureSha256[] =
    "dd20509f87ad5fb05378c2d7b5ad375809dbe7853430c5c19eeab8ef72578140";

const char* argument(int argc, char** argv, const char* name) {
  for (int i = 1; i + 1 < argc; ++i)
    if (std::strcmp(argv[i], name) == 0)
      return argv[i + 1];
  return nullptr;
}

void require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

void cuda_require(cudaError_t status, const char* where) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(where) + ": " +
                             cudaGetErrorString(status));
}

std::vector<unsigned char> read_file(const char* path) {
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  require(stream.good(), "fixture open failed");
  const std::streamoff length = stream.tellg();
  require(length >= 0 && static_cast<std::uint64_t>(length) == kFixtureBytes,
          "fixture length mismatch");
  stream.seekg(0);
  std::vector<unsigned char> bytes(static_cast<std::size_t>(length));
  stream.read(reinterpret_cast<char*>(bytes.data()), length);
  require(stream.good(), "fixture read failed");
  return bytes;
}

std::string sha256_hex(const std::vector<unsigned char>& bytes) {
  BCRYPT_ALG_HANDLE algorithm = nullptr;
  BCRYPT_HASH_HANDLE hash = nullptr;
  DWORD object_bytes = 0, digest_bytes = 0, copied = 0;
  NTSTATUS status = BCryptOpenAlgorithmProvider(
      &algorithm, BCRYPT_SHA256_ALGORITHM, nullptr, 0);
  require(status >= 0, "BCryptOpenAlgorithmProvider failed");
  try {
    status = BCryptGetProperty(
        algorithm, BCRYPT_OBJECT_LENGTH,
        reinterpret_cast<PUCHAR>(&object_bytes), sizeof(object_bytes),
        &copied, 0);
    require(status >= 0 && copied == sizeof(object_bytes),
            "BCrypt object length failed");
    status = BCryptGetProperty(
        algorithm, BCRYPT_HASH_LENGTH,
        reinterpret_cast<PUCHAR>(&digest_bytes), sizeof(digest_bytes),
        &copied, 0);
    require(status >= 0 && digest_bytes == 32u,
            "BCrypt digest length failed");
    std::vector<unsigned char> object(object_bytes);
    std::array<unsigned char, 32> digest{};
    status = BCryptCreateHash(algorithm, &hash, object.data(), object_bytes,
                              nullptr, 0, 0);
    require(status >= 0, "BCryptCreateHash failed");
    status = BCryptHashData(hash, const_cast<PUCHAR>(bytes.data()),
                            static_cast<ULONG>(bytes.size()), 0);
    require(status >= 0, "BCryptHashData failed");
    status = BCryptFinishHash(hash, digest.data(), digest_bytes, 0);
    require(status >= 0, "BCryptFinishHash failed");
    BCryptDestroyHash(hash);
    hash = nullptr;
    BCryptCloseAlgorithmProvider(algorithm, 0);
    algorithm = nullptr;
    std::ostringstream out;
    out << std::hex << std::setfill('0');
    for (unsigned char byte : digest)
      out << std::setw(2) << static_cast<unsigned>(byte);
    return out.str();
  } catch (...) {
    if (hash != nullptr)
      BCryptDestroyHash(hash);
    if (algorithm != nullptr)
      BCryptCloseAlgorithmProvider(algorithm, 0);
    throw;
  }
}

std::uint64_t fnv_bytes(const std::vector<unsigned char>& bytes) {
  std::uint64_t hash = UINT64_C(1469598103934665603);
  for (unsigned char byte : bytes) {
    hash ^= byte;
    hash *= UINT64_C(1099511628211);
  }
  return hash;
}

struct Reader {
  const std::vector<unsigned char>& bytes;
  std::size_t offset = 0;

  void need(std::size_t count) const {
    require(count <= bytes.size() - offset, "fixture truncated");
  }
  std::uint16_t u16() {
    need(2);
    const std::uint16_t value = static_cast<std::uint16_t>(
        bytes[offset] | (static_cast<std::uint16_t>(bytes[offset + 1]) << 8u));
    offset += 2;
    return value;
  }
  std::uint32_t u32() {
    need(4);
    std::uint32_t value = 0;
    for (unsigned i = 0; i < 4; ++i)
      value |= static_cast<std::uint32_t>(bytes[offset + i]) << (8u * i);
    offset += 4;
    return value;
  }
  std::uint64_t u64() {
    need(8);
    std::uint64_t value = 0;
    for (unsigned i = 0; i < 8; ++i)
      value |= static_cast<std::uint64_t>(bytes[offset + i]) << (8u * i);
    offset += 8;
    return value;
  }
};

struct ConversionFixture {
  std::array<std::uint16_t, kBaseWords> input_moduli{};
  std::array<std::uint64_t, kBaseWords> quotient_weight{};
  std::array<std::uint16_t, kBaseWords * kBaseWords> matrix{};
  std::array<std::uint16_t, kBaseWords> matrix_redundant{};
  std::array<std::uint16_t, kBaseWords> product_out{};
  std::uint16_t product_redundant = 0;
};

struct VectorFixture {
  std::uint32_t id = 0;
  std::uint32_t direction = 0;
  std::array<std::uint16_t, kBaseWords> input{};
  std::uint16_t known_redundant = 0;
  std::array<std::uint16_t, kBaseWords> uncorrected{};
  std::uint16_t uncorrected_redundant = 0;
  std::array<std::uint16_t, kBaseWords> final{};
  std::uint16_t final_redundant = 0;
  std::uint64_t quotient = 0;
  std::uint32_t lifted = 0;
  std::uint32_t corrected = 0;
};

struct Fixture {
  std::uint32_t redundant = 0;
  std::uint32_t workload_candidate = 0;
  std::uint32_t workload_row = 0;
  std::uint32_t workload_operation = 0;
  std::uint32_t synthetic_q = 0;
  std::uint64_t synthetic_relation_fnv = 0;
  std::array<ConversionFixture, kDirections> conversion{};
  std::array<VectorFixture, kVectors> vector{};
};

Fixture parse_fixture(const std::vector<unsigned char>& bytes) {
  Reader reader{bytes};
  reader.need(8);
  require(std::memcmp(bytes.data(), "E03DRNS1", 8) == 0,
          "fixture magic mismatch");
  reader.offset += 8;
  require(reader.u32() == 1u, "fixture version mismatch");
  require(reader.u32() == kBaseWords, "fixture base word mismatch");
  require(reader.u32() == kPaddedWords, "fixture padding mismatch");
  require(reader.u32() == kVectors, "fixture vector count mismatch");
  require(reader.u64() == kCorpusFnv, "fixture corpus identity mismatch");
  Fixture fixture;
  fixture.redundant = reader.u32();
  fixture.workload_candidate = reader.u32();
  fixture.workload_row = reader.u32();
  fixture.workload_operation = reader.u32();
  fixture.synthetic_q = reader.u32();
  fixture.synthetic_relation_fnv = reader.u64();
  require(fixture.redundant == 64333u &&
          fixture.workload_candidate == 660u &&
          fixture.workload_row == 2u &&
          fixture.workload_operation == 11891u &&
          fixture.synthetic_q == 1u &&
          fixture.synthetic_relation_fnv == kSyntheticRelationFnv,
          "fixture frozen metadata mismatch");
  for (ConversionFixture& conversion : fixture.conversion) {
    for (std::uint16_t& value : conversion.input_moduli)
      value = reader.u16();
    for (std::uint64_t& value : conversion.quotient_weight)
      value = reader.u64();
    for (std::uint16_t& value : conversion.matrix)
      value = reader.u16();
    for (std::uint16_t& value : conversion.matrix_redundant)
      value = reader.u16();
    for (std::uint16_t& value : conversion.product_out)
      value = reader.u16();
    conversion.product_redundant = reader.u16();
  }
  for (VectorFixture& vector : fixture.vector) {
    vector.id = reader.u32();
    vector.direction = reader.u32();
    for (std::uint16_t& value : vector.input)
      value = reader.u16();
    vector.known_redundant = reader.u16();
    for (std::uint16_t& value : vector.uncorrected)
      value = reader.u16();
    vector.uncorrected_redundant = reader.u16();
    for (std::uint16_t& value : vector.final)
      value = reader.u16();
    vector.final_redundant = reader.u16();
    vector.quotient = reader.u64();
    vector.lifted = reader.u32();
    vector.corrected = reader.u32();
  }
  require(reader.offset == bytes.size(), "fixture trailing bytes");
  const std::array<std::uint32_t, kVectors> directions{{0u, 0u, 1u, 1u}};
  const std::array<std::uint32_t, kVectors> lifts{{0u, 1u, 1u, 1u}};
  const std::array<std::uint32_t, kVectors> corrections{{0u, 0u, 1u, 1u}};
  for (std::size_t v = 0; v < kVectors; ++v) {
    require(fixture.vector[v].id == v &&
            fixture.vector[v].direction == directions[v] &&
            fixture.vector[v].lifted == lifts[v] &&
            fixture.vector[v].corrected == corrections[v],
            "fixture vector semantic flags mismatch");
    const ConversionFixture& conversion =
        fixture.conversion[fixture.vector[v].direction];
    const ConversionFixture& reverse =
        fixture.conversion[1u - fixture.vector[v].direction];
    require(fixture.vector[v].known_redundant < fixture.redundant &&
            fixture.vector[v].uncorrected_redundant < fixture.redundant &&
            fixture.vector[v].final_redundant < fixture.redundant,
            "fixture redundant residue out of range");
    for (std::size_t i = 0; i < kBaseWords; ++i) {
      require(fixture.vector[v].input[i] < conversion.input_moduli[i] &&
              fixture.vector[v].uncorrected[i] < reverse.input_moduli[i] &&
              fixture.vector[v].final[i] < reverse.input_moduli[i],
              "fixture vector residue out of range");
    }
  }
  return fixture;
}

std::string normalize_uuid(std::string value) {
  std::string out;
  std::size_t start = value.rfind("GPU-", 0) == 0 ? 4u : 0u;
  for (std::size_t i = start; i < value.size(); ++i) {
    const unsigned char ch = static_cast<unsigned char>(value[i]);
    if (ch == '-')
      continue;
    require(std::isxdigit(ch) != 0, "invalid expected GPU UUID");
    out.push_back(static_cast<char>(std::tolower(ch)));
  }
  require(out.size() == 32u, "expected GPU UUID must contain 32 hex digits");
  return out;
}

std::string device_uuid_hex(const cudaUUID_t& uuid) {
  std::ostringstream out;
  out << std::hex << std::setfill('0');
  for (unsigned char byte : uuid.bytes)
    out << std::setw(2) << static_cast<unsigned>(byte);
  return out.str();
}

std::string canonical_uuid(const std::string& hex) {
  require(hex.size() == 32u, "internal UUID length mismatch");
  return "GPU-" + hex.substr(0, 8) + "-" + hex.substr(8, 4) + "-" +
         hex.substr(12, 4) + "-" + hex.substr(16, 4) + "-" +
         hex.substr(20, 12);
}

struct DeviceVectorResult {
  std::uint32_t plane[kPlanes][kOutputs];
  std::uint64_t dot[kOutputs];
  std::uint16_t uncorrected[kBaseWords];
  std::uint16_t final[kBaseWords];
  std::uint16_t uncorrected_redundant;
  std::uint16_t final_redundant;
  std::uint64_t quotient;
  std::uint32_t lifted;
  std::uint32_t corrected;
};

struct DeviceOutput {
  DeviceVectorResult vector[kVectors];
  std::uint32_t padding_nonzero;
  std::uint32_t error_mask;
};

__device__ std::uint64_t quotient_u128(
    const std::uint16_t* input, const std::uint64_t* weights) {
  std::uint64_t low = 0u;
  std::uint64_t high = 0u;
  for (std::size_t i = 0; i < kBaseWords; ++i) {
    const std::uint64_t x = input[i];
    const std::uint64_t product_low = x * weights[i];
    const std::uint64_t product_high = __umul64hi(x, weights[i]);
    const std::uint64_t old_low = low;
    low += product_low;
    high += product_high + (low < old_low ? 1u : 0u);
  }
  return high;
}

__global__ void rns_tensor_c0_kernel(
    const unsigned char* a_tiles, const unsigned char* b_tiles,
    const std::uint16_t* inputs, const std::uint64_t* weights,
    const std::uint16_t* output_moduli,
    const std::uint16_t* product_out,
    const std::uint16_t* known_redundant,
    std::uint16_t redundant_modulus, DeviceOutput* output) {
  __align__(32) __shared__ int sums[kDirections][kPlanes][kTile][kPaddedWords];
  const unsigned warp = threadIdx.x >> 5u;
  if (warp < kDirections) {
    using namespace nvcuda;
    for (unsigned plane = 0; plane < kPlanes; ++plane) {
      const unsigned a_plane = plane >> 1u;
      const unsigned b_plane = plane & 1u;
      for (unsigned out_tile = 0; out_tile < kTiles; ++out_tile) {
        wmma::fragment<wmma::accumulator, 16, 16, 16, int> accumulator;
        wmma::fill_fragment(accumulator, 0);
        for (unsigned k_tile = 0; k_tile < kTiles; ++k_tile) {
          wmma::fragment<wmma::matrix_a, 16, 16, 16,
                         unsigned char, wmma::row_major> a;
          wmma::fragment<wmma::matrix_b, 16, 16, 16,
                         unsigned char, wmma::col_major> b;
          const std::size_t a_index =
              (((warp * 2u + a_plane) * kTiles + k_tile) *
               kTileElements);
          const std::size_t b_index =
              (((((warp * 2u + b_plane) * kTiles + out_tile) *
                  kTiles + k_tile) * kTileElements));
          wmma::load_matrix_sync(a, a_tiles + a_index, 16);
          wmma::load_matrix_sync(b, b_tiles + b_index, 16);
          wmma::mma_sync(accumulator, a, b, accumulator);
        }
        wmma::store_matrix_sync(
            &sums[warp][plane][0][out_tile * kTile], accumulator,
            kPaddedWords, wmma::mem_row_major);
      }
    }
  }
  __syncthreads();

  if (threadIdx.x != 0u)
    return;
  std::uint32_t padding_nonzero = 0u;
  for (std::size_t direction = 0; direction < kDirections; ++direction) {
    for (std::size_t plane = 0; plane < kPlanes; ++plane) {
      for (std::size_t row = 0; row < kTile; ++row) {
        for (std::size_t column = 0; column < kPaddedWords; ++column) {
          if ((row >= 2u || column >= kOutputs) &&
              sums[direction][plane][row][column] != 0)
            ++padding_nonzero;
        }
      }
    }
  }
  output->padding_nonzero = padding_nonzero;

  for (std::size_t vector_index = 0; vector_index < kVectors;
       ++vector_index) {
    const std::size_t direction = vector_index >> 1u;
    const std::size_t row = vector_index & 1u;
    DeviceVectorResult& result = output->vector[vector_index];
    result.quotient = quotient_u128(
        inputs + vector_index * kPaddedWords,
        weights + direction * kPaddedWords);
    for (std::size_t column = 0; column < kOutputs; ++column) {
      std::uint64_t plane_value[kPlanes]{};
      for (std::size_t plane = 0; plane < kPlanes; ++plane) {
        const int signed_value = sums[direction][plane][row][column];
        if (signed_value < 0 || signed_value > 4161600)
          output->error_mask |= 1u;
        result.plane[plane][column] =
            static_cast<std::uint32_t>(signed_value);
        plane_value[plane] = static_cast<std::uint32_t>(signed_value);
      }
      const std::uint64_t dot = plane_value[0] +
          ((plane_value[1] + plane_value[2]) << 8u) +
          (plane_value[3] << 16u);
      result.dot[column] = dot;
      const std::uint32_t modulus =
          output_moduli[direction * kPaddedWords + column];
      const std::uint32_t product =
          product_out[direction * kPaddedWords + column];
      if (modulus == 0u) {
        output->error_mask |= 2u;
        continue;
      }
      const std::uint32_t remove = static_cast<std::uint32_t>(
          (result.quotient % modulus) * product % modulus);
      const std::uint16_t raw = static_cast<std::uint16_t>(
          (dot % modulus + modulus - remove) % modulus);
      if (column < kBaseWords)
        result.uncorrected[column] = raw;
      else
        result.uncorrected_redundant = raw;
    }

    const std::uint16_t known = known_redundant[vector_index];
    const std::uint16_t product_redundant =
        product_out[direction * kPaddedWords + kBaseWords];
    const std::uint16_t stripped = static_cast<std::uint16_t>(
        (static_cast<std::uint32_t>(result.uncorrected_redundant) +
         redundant_modulus - product_redundant) % redundant_modulus);
    if (result.uncorrected_redundant == known) {
      result.lifted = 0u;
    } else if (stripped == known) {
      result.lifted = 1u;
    } else {
      output->error_mask |= 4u;
      result.lifted = 2u;
    }

    result.corrected = direction == 1u && result.lifted == 1u ? 1u : 0u;
    for (std::size_t column = 0; column < kBaseWords; ++column) {
      std::uint16_t value = result.uncorrected[column];
      if (result.corrected) {
        const std::uint32_t modulus =
            output_moduli[direction * kPaddedWords + column];
        const std::uint32_t product =
            product_out[direction * kPaddedWords + column];
        value = static_cast<std::uint16_t>(
            (static_cast<std::uint32_t>(value) + modulus - product) %
            modulus);
      }
      result.final[column] = value;
    }
    result.final_redundant = result.corrected ? stripped :
        result.uncorrected_redundant;
  }
}

template <typename T>
struct DeviceAllocation {
  T* pointer = nullptr;
  std::size_t count = 0;
  explicit DeviceAllocation(std::size_t elements) : count(elements) {
    cuda_require(cudaMalloc(reinterpret_cast<void**>(&pointer),
                            count * sizeof(T)), "cudaMalloc");
  }
  ~DeviceAllocation() {
    if (pointer != nullptr)
      cudaFree(pointer);
  }
  DeviceAllocation(const DeviceAllocation&) = delete;
  DeviceAllocation& operator=(const DeviceAllocation&) = delete;
  void upload(const T* source) {
    cuda_require(cudaMemcpy(pointer, source, count * sizeof(T),
                            cudaMemcpyHostToDevice), "cudaMemcpy H2D");
  }
};

std::uint32_t scalar_plane(const VectorFixture& vector,
                           const ConversionFixture& conversion,
                           std::size_t plane, std::size_t output) {
  const unsigned input_shift = plane >= 2u ? 8u : 0u;
  const unsigned matrix_shift = (plane & 1u) != 0u ? 8u : 0u;
  std::uint32_t sum = 0u;
  for (std::size_t i = 0; i < kBaseWords; ++i) {
    const std::uint32_t x = (vector.input[i] >> input_shift) & 0xffu;
    const std::uint16_t matrix_value = output < kBaseWords ?
        conversion.matrix[output * kBaseWords + i] :
        conversion.matrix_redundant[i];
    const std::uint32_t m = (matrix_value >> matrix_shift) & 0xffu;
    sum += x * m;
  }
  return sum;
}

}  // namespace

int main(int argc, char** argv) {
  const char* fixture_path = argument(argc, argv, "--fixture");
  const char* expected_sha = argument(argc, argv, "--expected-fixture-sha256");
  const char* expected_uuid_arg = argument(argc, argv, "--expected-uuid");
  if (fixture_path == nullptr || expected_sha == nullptr ||
      expected_uuid_arg == nullptr) {
    std::cerr << "usage: e03d-fixed-base-rns-tensor-c0 --fixture FILE "
                 "--expected-fixture-sha256 HEX --expected-uuid GPU-UUID\n";
    return 2;
  }
  try {
    std::string supplied_sha(expected_sha);
    std::transform(supplied_sha.begin(), supplied_sha.end(), supplied_sha.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    require(supplied_sha == kFixtureSha256,
            "caller fixture SHA differs from the compiled authority");
    const std::vector<unsigned char> bytes = read_file(fixture_path);
    require(sha256_hex(bytes) == kFixtureSha256,
            "fixture SHA-256 mismatch");
    require(fnv_bytes(bytes) == kFixtureFnv, "fixture FNV mismatch");
    const Fixture fixture = parse_fixture(bytes);

    int device_count = 0;
    cuda_require(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
    require(device_count == 1,
            "C0 requires exactly one CUDA_VISIBLE_DEVICES device");
    cudaDeviceProp properties{};
    cuda_require(cudaGetDeviceProperties(&properties, 0),
                 "cudaGetDeviceProperties");
    require(properties.major == 8 && properties.minor == 6,
            "C0 binary is restricted to sm_86");
    const std::string expected_uuid = normalize_uuid(expected_uuid_arg);
    const std::string observed_uuid = device_uuid_hex(properties.uuid);
    require(observed_uuid == expected_uuid, "CUDA device UUID mismatch");

    std::vector<unsigned char> a_tiles(
        kDirections * 2u * kTiles * kTileElements, 0u);
    std::vector<unsigned char> b_tiles(
        kDirections * 2u * kTiles * kTiles * kTileElements, 0u);
    std::array<std::uint16_t, kVectors * kPaddedWords> inputs{};
    std::array<std::uint64_t, kDirections * kPaddedWords> weights{};
    std::array<std::uint16_t, kDirections * kPaddedWords> output_moduli{};
    std::array<std::uint16_t, kDirections * kPaddedWords> products{};
    std::array<std::uint16_t, kVectors> known_redundant{};

    for (std::size_t vector_index = 0; vector_index < kVectors;
         ++vector_index) {
      const VectorFixture& vector = fixture.vector[vector_index];
      known_redundant[vector_index] = vector.known_redundant;
      for (std::size_t i = 0; i < kBaseWords; ++i)
        inputs[vector_index * kPaddedWords + i] = vector.input[i];
    }
    for (std::size_t direction = 0; direction < kDirections; ++direction) {
      const ConversionFixture& conversion = fixture.conversion[direction];
      const ConversionFixture& reverse = fixture.conversion[1u - direction];
      for (std::size_t i = 0; i < kBaseWords; ++i) {
        weights[direction * kPaddedWords + i] =
            conversion.quotient_weight[i];
        output_moduli[direction * kPaddedWords + i] =
            reverse.input_moduli[i];
        products[direction * kPaddedWords + i] =
            conversion.product_out[i];
      }
      output_moduli[direction * kPaddedWords + kBaseWords] =
          static_cast<std::uint16_t>(fixture.redundant);
      products[direction * kPaddedWords + kBaseWords] =
          conversion.product_redundant;

      for (std::size_t plane = 0; plane < 2u; ++plane) {
        for (std::size_t k_tile = 0; k_tile < kTiles; ++k_tile) {
          const std::size_t tile_base =
              (((direction * 2u + plane) * kTiles + k_tile) *
               kTileElements);
          for (std::size_t row = 0; row < 2u; ++row) {
            const VectorFixture& vector =
                fixture.vector[direction * 2u + row];
            for (std::size_t inner = 0; inner < kTile; ++inner) {
              const std::size_t word = k_tile * kTile + inner;
              if (word < kBaseWords)
                a_tiles[tile_base + row * kTile + inner] =
                    static_cast<unsigned char>((vector.input[word] >>
                                                (plane * 8u)) & 0xffu);
            }
          }
        }
      }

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

    DeviceAllocation<unsigned char> d_a(a_tiles.size());
    DeviceAllocation<unsigned char> d_b(b_tiles.size());
    DeviceAllocation<std::uint16_t> d_inputs(inputs.size());
    DeviceAllocation<std::uint64_t> d_weights(weights.size());
    DeviceAllocation<std::uint16_t> d_moduli(output_moduli.size());
    DeviceAllocation<std::uint16_t> d_products(products.size());
    DeviceAllocation<std::uint16_t> d_known(known_redundant.size());
    DeviceAllocation<DeviceOutput> d_output(1u);
    d_a.upload(a_tiles.data());
    d_b.upload(b_tiles.data());
    d_inputs.upload(inputs.data());
    d_weights.upload(weights.data());
    d_moduli.upload(output_moduli.data());
    d_products.upload(products.data());
    d_known.upload(known_redundant.data());
    cuda_require(cudaMemset(d_output.pointer, 0, sizeof(DeviceOutput)),
                 "cudaMemset output");

    rns_tensor_c0_kernel<<<1, 64>>>(
        d_a.pointer, d_b.pointer, d_inputs.pointer, d_weights.pointer,
        d_moduli.pointer, d_products.pointer, d_known.pointer,
        static_cast<std::uint16_t>(fixture.redundant), d_output.pointer);
    cuda_require(cudaGetLastError(), "C0 kernel launch");
    cuda_require(cudaDeviceSynchronize(), "C0 kernel synchronize");
    DeviceOutput result{};
    cuda_require(cudaMemcpy(&result, d_output.pointer, sizeof(result),
                            cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
    require(result.error_mask == 0u, "device fail-closed error mask");
    require(result.padding_nonzero == 0u, "nonzero padded tensor lane");

    std::uint64_t plane_checks = 0u;
    std::uint64_t dot_checks = 0u;
    std::uint64_t residue_checks = 0u;
    for (std::size_t v = 0; v < kVectors; ++v) {
      const VectorFixture& expected = fixture.vector[v];
      const ConversionFixture& conversion =
          fixture.conversion[expected.direction];
      const DeviceVectorResult& actual = result.vector[v];
      require(actual.quotient == expected.quotient,
              "device quotient mismatch at vector " + std::to_string(v));
      for (std::size_t output = 0; output < kOutputs; ++output) {
        std::uint64_t planes[kPlanes]{};
        for (std::size_t plane = 0; plane < kPlanes; ++plane) {
          planes[plane] = scalar_plane(expected, conversion, plane, output);
          require(actual.plane[plane][output] == planes[plane],
                  "tensor plane mismatch at vector " + std::to_string(v) +
                  " output " + std::to_string(output));
          ++plane_checks;
        }
        const std::uint64_t dot = planes[0] +
            ((planes[1] + planes[2]) << 8u) + (planes[3] << 16u);
        require(actual.dot[output] == dot,
                "u64 dot recombination mismatch at vector " +
                std::to_string(v) + " output " +
                std::to_string(output));
        ++dot_checks;
      }
      require(actual.uncorrected_redundant ==
                  expected.uncorrected_redundant &&
              actual.final_redundant == expected.final_redundant &&
              actual.lifted == expected.lifted &&
              actual.corrected == expected.corrected,
              "redundant/lift/correction mismatch at vector " +
              std::to_string(v));
      for (std::size_t i = 0; i < kBaseWords; ++i) {
        require(actual.uncorrected[i] == expected.uncorrected[i] &&
                actual.final[i] == expected.final[i],
                "base residue mismatch at vector " + std::to_string(v) +
                " word " + std::to_string(i));
        residue_checks += 2u;
      }
      residue_checks += 4u;
    }

    cudaFuncAttributes attributes{};
    cuda_require(cudaFuncGetAttributes(&attributes, rns_tensor_c0_kernel),
                 "cudaFuncGetAttributes");
    std::cout << "E03D_RNS_CUDA_C0 status=EXACT_PASS_BASE_EXTENSION"
              << " device_uuid=" << canonical_uuid(observed_uuid)
              << " cc=" << properties.major << properties.minor
              << " fixture_sha256=" << kFixtureSha256
              << " vectors=" << kVectors
              << " tensor_mma=128"
              << " plane_checks=" << plane_checks
              << " dot_checks=" << dot_checks
              << " residue_checks=" << residue_checks
              << " padding_nonzero=" << result.padding_nonzero
              << " device_error_mask=" << result.error_mask
              << " registers_per_thread=" << attributes.numRegs
              << " static_shared_bytes=" << attributes.sharedSizeBytes
              << " local_bytes_per_thread=" << attributes.localSizeBytes
              << " max_threads_per_block=" << attributes.maxThreadsPerBlock
              << " binary_version=" << attributes.binaryVersion
              << " ptx_version=" << attributes.ptxVersion
              << " full_montgomery_claim=0 full_fermat_claim=0"
              << " prp_filter_claim=0 performance_claim=0"
              << " e2e_claim=0 promotion=0\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "E03D_RNS_CUDA_C0 FAIL " << error.what() << '\n';
    return 1;
  }
}

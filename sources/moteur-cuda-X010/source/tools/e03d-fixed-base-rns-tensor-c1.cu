// SPDX-License-Identifier: GPL-3.0-or-later
// Exact sm_86 CUDA C1 falsifier for a repeated fixed-base RNS Montgomery chain.
#define main e03d_fixed_base_rns_tensor_c0_embedded_main
#include "e03d-fixed-base-rns-tensor-c0.cu"
#undef main

namespace {

constexpr std::size_t kC1Targets = 8u;
constexpr std::size_t kC1Operations = 18u;
constexpr std::size_t kC1TargetBytes = 96u;
constexpr std::size_t kC1FixtureBytes = 83790u;
constexpr std::uint64_t kC1FixtureFnv = UINT64_C(1520431222080444470);
constexpr std::uint64_t kC1SelectedFnv = UINT64_C(14081298911171886983);
constexpr std::uint64_t kC1ResultFnv = UINT64_C(1095652279249415576);
constexpr std::uint64_t kC1MontgomeryOperations = 144u;
constexpr std::uint64_t kC1Corrections = 0u;
constexpr std::uint64_t kC1QLifts = 0u;
constexpr char kC1FixtureSha256[] =
    "ec697d4a9dbaeb9d32f54340badabf17f33a15f503c44ff16cf965b8f81b1063";
constexpr char kHostV3Sha256[] =
    "579509925acfe6f83a8bcdff173c4b73b5cc7ff5adec6225e6592aefd974bd4e";
constexpr char kCudaC0Sha256[] =
    "9478a277fcb617daa25e2349d3eaa34c0c3f248d77bd5ba292513d288e6a3af6";
constexpr std::uint32_t kC1FirstHazard = 2440u;
constexpr std::uint32_t kC1Exponent = 65537u;
constexpr std::uint32_t kC1EndianTag = 0x01020304u;

struct C1TraceFixture {
  std::uint32_t operation = 0;
  std::uint32_t kind = 0;
  std::uint64_t q_quotient = 0;
  std::uint64_t c_quotient = 0;
  std::uint32_t q_lifted = 0;
  std::uint32_t c_corrected = 0;
  std::array<std::uint16_t, kBaseWords> q_m{};
  std::array<std::uint16_t, kBaseWords> q_n{};
  std::uint16_t q_redundant = 0;
  std::array<std::uint16_t, kBaseWords> c_n{};
  std::uint16_t c_redundant = 0;
  std::array<std::uint16_t, kBaseWords> c_m_uncorrected{};
  std::uint16_t c_uncorrected_redundant = 0;
  std::array<std::uint16_t, kBaseWords> c_m_final{};
  std::uint16_t c_final_redundant = 0;
};

struct C1TargetFixture {
  std::uint32_t corpus_index = 0;
  std::uint32_t row = 0;
  std::uint32_t hazard = 0;
  std::uint32_t offset = 0;
  std::uint32_t bit_length = 0;
  std::array<unsigned char, kC1TargetBytes> modulus_le{};
  std::array<std::uint16_t, kBaseWords> neg_p_inverse_m{};
  std::array<std::uint16_t, kBaseWords> modulus_n{};
  std::uint16_t modulus_redundant = 0;
  std::array<std::uint16_t, kBaseWords> mont_two_m{};
  std::array<std::uint16_t, kBaseWords> mont_two_n{};
  std::uint16_t mont_two_redundant = 0;
  std::array<unsigned char, kC1TargetBytes> final_gmp_le{};
  std::array<unsigned char, kC1TargetBytes> final_representative_le{};
  std::array<C1TraceFixture, kC1Operations> trace{};
};

struct C1Fixture {
  std::uint64_t selected_fnv = 0;
  std::uint64_t result_fnv = 0;
  std::uint64_t corrections = 0;
  std::uint64_t q_lifts = 0;
  std::uint32_t redundant = 0;
  std::array<std::uint16_t, kBaseWords> inverse_m_n{};
  std::uint16_t inverse_m_redundant = 0;
  std::array<C1TargetFixture, kC1Targets> target{};
};

std::vector<unsigned char> c1_read_file(const char* path) {
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  require(stream.good(), "C1 fixture open failed");
  const std::streamoff length = stream.tellg();
  require(length >= 0 && static_cast<std::uint64_t>(length) == kC1FixtureBytes,
          "C1 fixture length mismatch");
  stream.seekg(0);
  std::vector<unsigned char> bytes(static_cast<std::size_t>(length));
  stream.read(reinterpret_cast<char*>(bytes.data()), length);
  require(stream.good(), "C1 fixture read failed");
  return bytes;
}

std::array<unsigned char, 32> c1_sha_bytes(const char* hex) {
  require(std::strlen(hex) == 64u, "compiled SHA length mismatch");
  std::array<unsigned char, 32> out{};
  auto digit = [](char value) -> unsigned {
    if (value >= '0' && value <= '9')
      return static_cast<unsigned>(value - '0');
    if (value >= 'a' && value <= 'f')
      return static_cast<unsigned>(value - 'a' + 10);
    throw std::runtime_error("compiled SHA digit mismatch");
  };
  for (std::size_t i = 0; i < out.size(); ++i)
    out[i] = static_cast<unsigned char>((digit(hex[2u * i]) << 4u) |
                                        digit(hex[2u * i + 1u]));
  return out;
}

template <std::size_t N>
void c1_read_bytes(Reader& reader, std::array<unsigned char, N>& out) {
  reader.need(N);
  std::memcpy(out.data(), reader.bytes.data() + reader.offset, N);
  reader.offset += N;
}

template <std::size_t N>
void c1_read_words(Reader& reader, std::array<std::uint16_t, N>& out) {
  for (std::uint16_t& value : out)
    value = reader.u16();
}

std::uint32_t c1_bit_length(
    const std::array<unsigned char, kC1TargetBytes>& value) {
  for (std::size_t i = value.size(); i > 0; --i) {
    const unsigned char byte = value[i - 1u];
    if (byte == 0u)
      continue;
    unsigned high = 0u;
    for (unsigned v = byte; v != 0u; v >>= 1u)
      ++high;
    return static_cast<std::uint32_t>((i - 1u) * 8u + high);
  }
  return 0u;
}

std::uint32_t c1_mod_word(
    const std::array<unsigned char, kC1TargetBytes>& value,
    std::uint32_t modulus) {
  std::uint64_t residue = 0u;
  for (std::size_t i = value.size(); i > 0; --i)
    residue = (residue * 256u + value[i - 1u]) % modulus;
  return static_cast<std::uint32_t>(residue);
}

C1Fixture c1_parse_fixture(const std::vector<unsigned char>& bytes,
                           const Fixture& c0) {
  Reader reader{bytes};
  reader.need(8);
  require(std::memcmp(bytes.data(), "E03DRNC1", 8) == 0,
          "C1 fixture magic mismatch");
  reader.offset += 8;
  require(reader.u32() == 1u, "C1 fixture version mismatch");
  require(reader.u32() == kC1EndianTag, "C1 endian tag mismatch");
  require(reader.u32() == kBaseWords, "C1 base word mismatch");
  require(reader.u32() == kPaddedWords, "C1 padded word mismatch");
  require(reader.u32() == kC1Targets, "C1 target count mismatch");
  require(reader.u32() == kC1Operations, "C1 operation count mismatch");
  require(reader.u32() == kC1Exponent, "C1 exponent mismatch");
  require(reader.u32() == kC1FirstHazard, "C1 first hazard mismatch");
  require(reader.u32() == kC1TargetBytes, "C1 target byte count mismatch");
  require(reader.u64() == kCorpusFnv, "C1 corpus identity mismatch");
  C1Fixture fixture;
  fixture.selected_fnv = reader.u64();
  fixture.result_fnv = reader.u64();
  require(fixture.selected_fnv == kC1SelectedFnv &&
          fixture.result_fnv == kC1ResultFnv,
          "C1 selected/result identity mismatch");
  require(reader.u64() == kC1MontgomeryOperations,
          "C1 multiplication count mismatch");
  fixture.corrections = reader.u64();
  fixture.q_lifts = reader.u64();
  require(fixture.corrections == kC1Corrections &&
          fixture.q_lifts == kC1QLifts,
          "C1 branch count mismatch");
  require(reader.u64() == kFixtureFnv, "C1 C0 fixture FNV mismatch");
  std::array<unsigned char, 32> observed{};
  c1_read_bytes(reader, observed);
  require(observed == c1_sha_bytes(kFixtureSha256),
          "C1 C0 fixture SHA link mismatch");
  c1_read_bytes(reader, observed);
  require(observed == c1_sha_bytes(kHostV3Sha256),
          "C1 host-v3 SHA link mismatch");
  c1_read_bytes(reader, observed);
  require(observed == c1_sha_bytes(kCudaC0Sha256),
          "C1 CUDA-C0 SHA link mismatch");
  fixture.redundant = reader.u32();
  require(fixture.redundant == c0.redundant,
          "C1 redundant modulus mismatch");
  c1_read_words(reader, fixture.inverse_m_n);
  fixture.inverse_m_redundant = reader.u16();
  for (std::size_t i = 0; i < kBaseWords; ++i) {
    const std::uint32_t modulus = c0.conversion[1].input_moduli[i];
    require(fixture.inverse_m_n[i] < modulus &&
            static_cast<std::uint64_t>(fixture.inverse_m_n[i]) *
                c0.conversion[0].product_out[i] % modulus == 1u,
            "C1 M inverse in N mismatch");
  }
  require(fixture.inverse_m_redundant < fixture.redundant &&
          static_cast<std::uint64_t>(fixture.inverse_m_redundant) *
              c0.conversion[0].product_redundant % fixture.redundant == 1u,
          "C1 M inverse in redundant mismatch");

  std::uint64_t parsed_corrections = 0u;
  std::uint64_t parsed_lifts = 0u;
  std::uint32_t previous_corpus_index = 0u;
  for (std::size_t target_index = 0; target_index < kC1Targets;
       ++target_index) {
    C1TargetFixture& target = fixture.target[target_index];
    target.corpus_index = reader.u32();
    target.row = reader.u32();
    target.hazard = reader.u32();
    target.offset = reader.u32();
    target.bit_length = reader.u32();
    require(reader.u32() == 0u, "C1 target reserved word mismatch");
    c1_read_bytes(reader, target.modulus_le);
    c1_read_words(reader, target.neg_p_inverse_m);
    c1_read_words(reader, target.modulus_n);
    target.modulus_redundant = reader.u16();
    c1_read_words(reader, target.mont_two_m);
    c1_read_words(reader, target.mont_two_n);
    target.mont_two_redundant = reader.u16();
    c1_read_bytes(reader, target.final_gmp_le);
    c1_read_bytes(reader, target.final_representative_le);
    require(target.row == target_index &&
            target.hazard == kC1FirstHazard + target_index &&
            target.offset >= 1u && target.offset < 11128u &&
            target.bit_length == c1_bit_length(target.modulus_le) &&
            target.bit_length >= 767u && target.bit_length <= 768u &&
            (target.modulus_le[0] & 1u) != 0u,
            "C1 target identity/domain mismatch");
    require(target_index == 0u || target.corpus_index > previous_corpus_index,
            "C1 corpus index order mismatch");
    previous_corpus_index = target.corpus_index;
    for (std::size_t i = 0; i < kBaseWords; ++i) {
      const std::uint32_t m = c0.conversion[0].input_moduli[i];
      const std::uint32_t n = c0.conversion[1].input_moduli[i];
      const std::uint32_t p_m = c1_mod_word(target.modulus_le, m);
      require(p_m != 0u && target.neg_p_inverse_m[i] < m &&
              static_cast<std::uint64_t>(p_m) *
                  target.neg_p_inverse_m[i] % m == m - 1u,
              "C1 target negative inverse mismatch");
      require(target.modulus_n[i] == c1_mod_word(target.modulus_le, n),
              "C1 target N residue mismatch");
      require(target.mont_two_m[i] < m && target.mont_two_n[i] < n,
              "C1 Montgomery base residue out of range");
    }
    require(target.modulus_redundant ==
                c1_mod_word(target.modulus_le, fixture.redundant) &&
            target.modulus_redundant != 0u &&
            target.mont_two_redundant < fixture.redundant,
            "C1 target redundant residue mismatch");

    for (std::size_t operation = 0; operation < kC1Operations; ++operation) {
      C1TraceFixture& trace = target.trace[operation];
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
              "C1 trace operation/branch mismatch");
      parsed_lifts += trace.q_lifted;
      parsed_corrections += trace.c_corrected;
      for (std::size_t i = 0; i < kBaseWords; ++i) {
        const std::uint32_t m = c0.conversion[0].input_moduli[i];
        const std::uint32_t n = c0.conversion[1].input_moduli[i];
        require(trace.q_m[i] < m && trace.q_n[i] < n &&
                trace.c_n[i] < n && trace.c_m_uncorrected[i] < m &&
                trace.c_m_final[i] < m,
                "C1 trace residue out of range");
      }
      require(trace.q_redundant < fixture.redundant &&
              trace.c_redundant < fixture.redundant &&
              trace.c_uncorrected_redundant < fixture.redundant &&
              trace.c_final_redundant == trace.c_redundant,
              "C1 trace redundant mismatch");
    }
  }
  require(parsed_corrections == fixture.corrections &&
          parsed_lifts == fixture.q_lifts,
          "C1 parsed branch conservation mismatch");
  require(reader.offset == bytes.size(), "C1 fixture trailing bytes");
  return fixture;
}

struct C1DeviceTarget {
  std::uint16_t neg_p_inverse_m[kPaddedWords];
  std::uint16_t modulus_n[kPaddedWords];
  std::uint16_t modulus_redundant;
  std::uint16_t mont_two_m[kPaddedWords];
  std::uint16_t mont_two_n[kPaddedWords];
  std::uint16_t mont_two_redundant;
};

struct C1DeviceInput {
  std::uint16_t inverse_m_n[kPaddedWords];
  std::uint16_t inverse_m_redundant;
  C1DeviceTarget target[kC1Targets];
};

struct C1DeviceTrace {
  std::uint64_t q_quotient;
  std::uint64_t c_quotient;
  std::uint16_t q_m[kBaseWords];
  std::uint16_t q_n[kBaseWords];
  std::uint16_t q_redundant;
  std::uint16_t c_n[kBaseWords];
  std::uint16_t c_redundant;
  std::uint16_t c_m_uncorrected[kBaseWords];
  std::uint16_t c_uncorrected_redundant;
  std::uint32_t c_corrected;
  std::uint16_t c_m_final[kBaseWords];
  std::uint16_t c_final_redundant;
};

struct C1DeviceOutput {
  C1DeviceTrace trace[kC1Targets][kC1Operations];
  std::uint32_t padding_nonzero;
  std::uint32_t error_mask;
};

__device__ void c1_tensor_convert(
    unsigned direction, const std::uint16_t* input,
    const std::uint16_t* known_redundant, bool exactify,
    const unsigned char* b_tiles, const std::uint64_t* weights,
    const std::uint16_t* output_moduli, const std::uint16_t* product_out,
    std::uint16_t redundant_modulus, unsigned char* a_tiles, int* sums,
    std::uint16_t* raw, std::uint16_t* raw_redundant,
    std::uint16_t* final, std::uint16_t* final_redundant,
    std::uint64_t* quotients, std::uint32_t* corrected,
    C1DeviceOutput* output) {
  const unsigned lane = threadIdx.x & 31u;
  constexpr std::size_t a_tile_bytes = 2u * kTiles * kTileElements;
  for (std::size_t index = lane; index < a_tile_bytes; index += 32u) {
    const std::size_t half = index / (kTiles * kTileElements);
    const std::size_t remainder = index % (kTiles * kTileElements);
    const std::size_t k_tile = remainder / kTileElements;
    const std::size_t cell = remainder % kTileElements;
    const std::size_t row = cell / kTile;
    const std::size_t inner = cell % kTile;
    const std::size_t word = k_tile * kTile + inner;
    const std::uint16_t value = row < kC1Targets && word < kBaseWords ?
        input[row * kPaddedWords + word] : 0u;
    a_tiles[index] = static_cast<unsigned char>(
        (value >> (half * 8u)) & 0xffu);
  }
  __syncwarp();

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
            (a_plane * kTiles + k_tile) * kTileElements;
        const std::size_t b_index =
            ((((direction * 2u + b_plane) * kTiles + out_tile) *
               kTiles + k_tile) * kTileElements);
        wmma::load_matrix_sync(a, a_tiles + a_index, 16);
        wmma::load_matrix_sync(b, b_tiles + b_index, 16);
        wmma::mma_sync(accumulator, a, b, accumulator);
      }
      wmma::store_matrix_sync(
          sums + (plane * kTile * kPaddedWords) + out_tile * kTile,
          accumulator, kPaddedWords, wmma::mem_row_major);
    }
  }
  __syncwarp();

  if (lane == 0u) {
    for (std::size_t plane = 0; plane < kPlanes; ++plane) {
      for (std::size_t row = 0; row < kTile; ++row) {
        for (std::size_t column = 0; column < kPaddedWords; ++column) {
          const int value = sums[(plane * kTile + row) * kPaddedWords +
                                 column];
          if ((row >= kC1Targets || column >= kOutputs) && value != 0)
            ++output->padding_nonzero;
        }
      }
    }
    for (std::size_t row = 0; row < kC1Targets; ++row) {
      const std::uint16_t* row_input = input + row * kPaddedWords;
      quotients[row] = quotient_u128(
          row_input, weights + direction * kPaddedWords);
      for (std::size_t column = 0; column < kOutputs; ++column) {
        std::uint64_t plane_value[kPlanes]{};
        for (std::size_t plane = 0; plane < kPlanes; ++plane) {
          const int value = sums[(plane * kTile + row) * kPaddedWords +
                                 column];
          if (value < 0 || value > 4161600)
            output->error_mask |= 1u;
          plane_value[plane] = static_cast<std::uint32_t>(value);
        }
        const std::uint64_t dot = plane_value[0] +
            ((plane_value[1] + plane_value[2]) << 8u) +
            (plane_value[3] << 16u);
        const std::uint32_t modulus =
            output_moduli[direction * kPaddedWords + column];
        const std::uint32_t product =
            product_out[direction * kPaddedWords + column];
        if (modulus == 0u) {
          output->error_mask |= 2u;
          continue;
        }
        const std::uint32_t remove = static_cast<std::uint32_t>(
            (quotients[row] % modulus) * product % modulus);
        const std::uint16_t value = static_cast<std::uint16_t>(
            (dot % modulus + modulus - remove) % modulus);
        if (column < kBaseWords)
          raw[row * kPaddedWords + column] = value;
        else
          raw_redundant[row] = value;
      }
      corrected[row] = 0u;
      std::uint16_t stripped = raw_redundant[row];
      if (exactify && raw_redundant[row] != known_redundant[row]) {
        stripped = static_cast<std::uint16_t>(
            (static_cast<std::uint32_t>(raw_redundant[row]) +
             redundant_modulus -
             product_out[direction * kPaddedWords + kBaseWords]) %
            redundant_modulus);
        if (stripped != known_redundant[row]) {
          output->error_mask |= 4u;
          corrected[row] = 2u;
        } else {
          corrected[row] = 1u;
        }
      }
      for (std::size_t column = 0; column < kBaseWords; ++column) {
        std::uint16_t value = raw[row * kPaddedWords + column];
        if (corrected[row] == 1u) {
          const std::uint32_t modulus =
              output_moduli[direction * kPaddedWords + column];
          const std::uint32_t product =
              product_out[direction * kPaddedWords + column];
          value = static_cast<std::uint16_t>(
              (static_cast<std::uint32_t>(value) + modulus - product) %
              modulus);
        }
        final[row * kPaddedWords + column] = value;
      }
      final_redundant[row] = corrected[row] == 1u ? stripped :
          raw_redundant[row];
      if (!exactify && corrected[row] != 0u)
        output->error_mask |= 8u;
    }
  }
  __syncwarp();
}

__global__ void rns_tensor_c1_kernel(
    const unsigned char* b_tiles, const std::uint64_t* weights,
    const std::uint16_t* output_moduli, const std::uint16_t* product_out,
    std::uint16_t redundant_modulus, const C1DeviceInput* input,
    C1DeviceOutput* output) {
  if (blockIdx.x != 0u || threadIdx.x >= 32u)
    return;
  const unsigned lane = threadIdx.x & 31u;
  __align__(32) __shared__ unsigned char
      a_tiles[2u * kTiles * kTileElements];
  __align__(32) __shared__ int sums[kPlanes * kTile * kPaddedWords];
  __shared__ std::uint16_t state_m[kC1Targets][kPaddedWords];
  __shared__ std::uint16_t state_n[kC1Targets][kPaddedWords];
  __shared__ std::uint16_t base_m[kC1Targets][kPaddedWords];
  __shared__ std::uint16_t base_n[kC1Targets][kPaddedWords];
  __shared__ std::uint16_t q_m[kC1Targets][kPaddedWords];
  __shared__ std::uint16_t q_n[kC1Targets][kPaddedWords];
  __shared__ std::uint16_t c_n[kC1Targets][kPaddedWords];
  __shared__ std::uint16_t c_m_raw[kC1Targets][kPaddedWords];
  __shared__ std::uint16_t c_m_final[kC1Targets][kPaddedWords];
  __shared__ std::uint16_t state_r[kC1Targets];
  __shared__ std::uint16_t base_r[kC1Targets];
  __shared__ std::uint16_t q_r[kC1Targets];
  __shared__ std::uint16_t c_r[kC1Targets];
  __shared__ std::uint16_t c_m_raw_r[kC1Targets];
  __shared__ std::uint16_t c_m_final_r[kC1Targets];
  __shared__ std::uint64_t quotients[kC1Targets];
  __shared__ std::uint32_t corrected[kC1Targets];

  if (lane == 0u) {
    for (std::size_t target = 0; target < kC1Targets; ++target) {
      state_r[target] = input->target[target].mont_two_redundant;
      base_r[target] = input->target[target].mont_two_redundant;
      for (std::size_t i = 0; i < kPaddedWords; ++i) {
        state_m[target][i] = input->target[target].mont_two_m[i];
        state_n[target][i] = input->target[target].mont_two_n[i];
        base_m[target][i] = input->target[target].mont_two_m[i];
        base_n[target][i] = input->target[target].mont_two_n[i];
      }
    }
  }
  __syncwarp();

  for (std::size_t operation = 0; operation < kC1Operations; ++operation) {
    const unsigned kind = operation < 16u ? 0u :
        (operation == 16u ? 1u : 2u);
    if (lane == 0u) {
      for (std::size_t target = 0; target < kC1Targets; ++target) {
        const C1DeviceTarget& parameters = input->target[target];
        for (std::size_t i = 0; i < kBaseWords; ++i) {
          const std::uint32_t m = output_moduli[kPaddedWords + i];
          const std::uint32_t n = output_moduli[i];
          const std::uint16_t right_m = kind == 0u ? state_m[target][i] :
              (kind == 1u ? base_m[target][i] : 1u);
          const std::uint16_t right_n = kind == 0u ? state_n[target][i] :
              (kind == 1u ? base_n[target][i] : 1u);
          if (state_m[target][i] >= m || right_m >= m ||
              state_n[target][i] >= n || right_n >= n ||
              parameters.neg_p_inverse_m[i] >= m ||
              parameters.modulus_n[i] >= n)
            output->error_mask |= 16u;
          q_m[target][i] = static_cast<std::uint16_t>(
              (static_cast<std::uint64_t>(state_m[target][i]) * right_m % m) *
              parameters.neg_p_inverse_m[i] % m);
        }
      }
    }
    __syncwarp();

    c1_tensor_convert(
        0u, &q_m[0][0], nullptr, false, b_tiles, weights,
        output_moduli, product_out, redundant_modulus, a_tiles, sums,
        &q_n[0][0], q_r, &q_n[0][0], q_r, quotients, corrected, output);
    if (lane == 0u) {
      for (std::size_t target = 0; target < kC1Targets; ++target) {
        C1DeviceTrace& trace = output->trace[target][operation];
        trace.q_quotient = quotients[target];
        trace.q_redundant = q_r[target];
        const C1DeviceTarget& parameters = input->target[target];
        const std::uint16_t right_r = kind == 0u ? state_r[target] :
            (kind == 1u ? base_r[target] : 1u);
        for (std::size_t i = 0; i < kBaseWords; ++i) {
          trace.q_m[i] = q_m[target][i];
          trace.q_n[i] = q_n[target][i];
          const std::uint32_t n = output_moduli[i];
          const std::uint64_t ab =
              static_cast<std::uint64_t>(state_n[target][i]) *
              (kind == 0u ? state_n[target][i] :
               (kind == 1u ? base_n[target][i] : 1u)) % n;
          const std::uint64_t qp =
              static_cast<std::uint64_t>(q_n[target][i]) *
              parameters.modulus_n[i] % n;
          c_n[target][i] = static_cast<std::uint16_t>(
              ((ab + qp) % n) * input->inverse_m_n[i] % n);
          trace.c_n[i] = c_n[target][i];
        }
        const std::uint64_t ab_r =
            static_cast<std::uint64_t>(state_r[target]) * right_r %
            redundant_modulus;
        const std::uint64_t qp_r =
            static_cast<std::uint64_t>(q_r[target]) *
            parameters.modulus_redundant % redundant_modulus;
        c_r[target] = static_cast<std::uint16_t>(
            ((ab_r + qp_r) % redundant_modulus) *
            input->inverse_m_redundant % redundant_modulus);
        trace.c_redundant = c_r[target];
      }
    }
    __syncwarp();

    c1_tensor_convert(
        1u, &c_n[0][0], c_r, true, b_tiles, weights,
        output_moduli, product_out, redundant_modulus, a_tiles, sums,
        &c_m_raw[0][0], c_m_raw_r, &c_m_final[0][0], c_m_final_r,
        quotients, corrected, output);
    if (lane == 0u) {
      for (std::size_t target = 0; target < kC1Targets; ++target) {
        C1DeviceTrace& trace = output->trace[target][operation];
        trace.c_quotient = quotients[target];
        trace.c_uncorrected_redundant = c_m_raw_r[target];
        trace.c_corrected = corrected[target];
        trace.c_final_redundant = c_m_final_r[target];
        for (std::size_t i = 0; i < kBaseWords; ++i) {
          trace.c_m_uncorrected[i] = c_m_raw[target][i];
          trace.c_m_final[i] = c_m_final[target][i];
          state_m[target][i] = c_m_final[target][i];
          state_n[target][i] = c_n[target][i];
        }
        state_r[target] = c_r[target];
      }
    }
    __syncwarp();
  }
}

template <typename T, std::size_t N>
void c1_copy_padded(T (&destination)[kPaddedWords],
                    const std::array<T, N>& source) {
  static_assert(N == kBaseWords, "C1 padded source arity");
  std::fill(std::begin(destination), std::end(destination), T{});
  std::copy(source.begin(), source.end(), destination);
}

}  // namespace

int main(int argc, char** argv) {
  const char* c0_path = argument(argc, argv, "--c0-fixture");
  const char* c1_path = argument(argc, argv, "--c1-fixture");
  const char* expected_c0 = argument(argc, argv, "--expected-c0-sha256");
  const char* expected_c1 = argument(argc, argv, "--expected-c1-sha256");
  const char* expected_uuid_arg = argument(argc, argv, "--expected-uuid");
  if (c0_path == nullptr || c1_path == nullptr || expected_c0 == nullptr ||
      expected_c1 == nullptr || expected_uuid_arg == nullptr) {
    std::cerr << "usage: e03d-fixed-base-rns-tensor-c1 "
                 "--c0-fixture FILE --expected-c0-sha256 HEX "
                 "--c1-fixture FILE --expected-c1-sha256 HEX "
                 "--expected-uuid GPU-UUID\n";
    return 2;
  }
  try {
    require(std::string(expected_c0) == kFixtureSha256,
            "caller C0 SHA differs from compiled authority");
    require(std::string(expected_c1) == kC1FixtureSha256,
            "caller C1 SHA differs from compiled authority");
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

    int device_count = 0;
    cuda_require(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
    require(device_count == 1,
            "C1 requires exactly one CUDA_VISIBLE_DEVICES device");
    cudaDeviceProp properties{};
    cuda_require(cudaGetDeviceProperties(&properties, 0),
                 "cudaGetDeviceProperties");
    require(properties.major == 8 && properties.minor == 6,
            "C1 binary is restricted to sm_86");
    const std::string expected_uuid = normalize_uuid(expected_uuid_arg);
    const std::string observed_uuid = device_uuid_hex(properties.uuid);
    require(observed_uuid == expected_uuid, "C1 CUDA device UUID mismatch");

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
        products[direction * kPaddedWords + i] =
            conversion.product_out[i];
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

    C1DeviceInput host_input{};
    c1_copy_padded(host_input.inverse_m_n, c1.inverse_m_n);
    host_input.inverse_m_redundant = c1.inverse_m_redundant;
    for (std::size_t target = 0; target < kC1Targets; ++target) {
      const C1TargetFixture& source = c1.target[target];
      C1DeviceTarget& destination = host_input.target[target];
      c1_copy_padded(destination.neg_p_inverse_m, source.neg_p_inverse_m);
      c1_copy_padded(destination.modulus_n, source.modulus_n);
      destination.modulus_redundant = source.modulus_redundant;
      c1_copy_padded(destination.mont_two_m, source.mont_two_m);
      c1_copy_padded(destination.mont_two_n, source.mont_two_n);
      destination.mont_two_redundant = source.mont_two_redundant;
    }

    DeviceAllocation<unsigned char> d_b(b_tiles.size());
    DeviceAllocation<std::uint64_t> d_weights(weights.size());
    DeviceAllocation<std::uint16_t> d_moduli(output_moduli.size());
    DeviceAllocation<std::uint16_t> d_products(products.size());
    DeviceAllocation<C1DeviceInput> d_input(1u);
    DeviceAllocation<C1DeviceOutput> d_output(1u);
    d_b.upload(b_tiles.data());
    d_weights.upload(weights.data());
    d_moduli.upload(output_moduli.data());
    d_products.upload(products.data());
    d_input.upload(&host_input);
    cuda_require(cudaMemset(d_output.pointer, 0, sizeof(C1DeviceOutput)),
                 "cudaMemset C1 output");
    rns_tensor_c1_kernel<<<1, 32>>>(
        d_b.pointer, d_weights.pointer, d_moduli.pointer,
        d_products.pointer, static_cast<std::uint16_t>(c0.redundant),
        d_input.pointer, d_output.pointer);
    cuda_require(cudaGetLastError(), "C1 kernel launch");
    cuda_require(cudaDeviceSynchronize(), "C1 kernel synchronize");
    C1DeviceOutput result{};
    cuda_require(cudaMemcpy(&result, d_output.pointer, sizeof(result),
                            cudaMemcpyDeviceToHost), "cudaMemcpy C1 D2H");
    require(result.error_mask == 0u, "C1 device fail-closed error mask");
    require(result.padding_nonzero == 0u, "C1 nonzero tensor padding");

    std::uint64_t semantic_checks = 0u;
    std::uint64_t observed_corrections = 0u;
    for (std::size_t target = 0; target < kC1Targets; ++target) {
      for (std::size_t operation = 0; operation < kC1Operations;
           ++operation) {
        const C1TraceFixture& expected = c1.target[target].trace[operation];
        const C1DeviceTrace& actual = result.trace[target][operation];
        require(actual.q_quotient == expected.q_quotient,
                "C1 q quotient mismatch");
        require(actual.c_quotient == expected.c_quotient,
                "C1 c quotient mismatch");
        semantic_checks += 2u;
        for (std::size_t i = 0; i < kBaseWords; ++i) {
          require(actual.q_m[i] == expected.q_m[i] &&
                  actual.q_n[i] == expected.q_n[i] &&
                  actual.c_n[i] == expected.c_n[i] &&
                  actual.c_m_uncorrected[i] ==
                      expected.c_m_uncorrected[i] &&
                  actual.c_m_final[i] == expected.c_m_final[i],
                  "C1 trace word mismatch");
          semantic_checks += 5u;
        }
        require(actual.q_redundant == expected.q_redundant &&
                actual.c_redundant == expected.c_redundant &&
                actual.c_uncorrected_redundant ==
                    expected.c_uncorrected_redundant &&
                actual.c_corrected == expected.c_corrected &&
                actual.c_final_redundant == expected.c_final_redundant,
                "C1 trace scalar mismatch");
        semantic_checks += 5u;
        observed_corrections += actual.c_corrected;
      }
    }
    require(semantic_checks == UINT64_C(37008),
            "C1 semantic check accounting mismatch");
    require(observed_corrections == c1.corrections,
            "C1 correction conservation mismatch");

    cudaFuncAttributes attributes{};
    cuda_require(cudaFuncGetAttributes(&attributes, rns_tensor_c1_kernel),
                 "cudaFuncGetAttributes C1");
    std::cout << "E03D_RNS_CUDA_C1 status=EXACT_PASS_MONTGOMERY_CHAIN"
              << " device_uuid=" << canonical_uuid(observed_uuid)
              << " cc=" << properties.major << properties.minor
              << " c0_fixture_sha256=" << kFixtureSha256
              << " c1_fixture_sha256=" << kC1FixtureSha256
              << " targets=" << kC1Targets
              << " operations_per_target=" << kC1Operations
              << " montgomery_operations=" << kC1MontgomeryOperations
              << " tensor_extensions=288"
              << " logical_wmma_mma_sync_calls=2304"
              << " semantic_checks=" << semantic_checks
              << " gmp_bound_results=8"
              << " padding_cells_checked=88704"
              << " padding_nonzero=" << result.padding_nonzero
              << " corrections=" << observed_corrections
              << " q_lifts_fixture=" << c1.q_lifts
              << " device_error_mask=" << result.error_mask
              << " registers_per_thread=" << attributes.numRegs
              << " static_shared_bytes=" << attributes.sharedSizeBytes
              << " local_bytes_per_thread=" << attributes.localSizeBytes
              << " max_threads_per_block=" << attributes.maxThreadsPerBlock
              << " binary_version=" << attributes.binaryVersion
              << " ptx_version=" << attributes.ptxVersion
              << " full_fermat_claim=0 prp_filter_claim=0"
              << " performance_claim=0 e2e_claim=0 promotion=0\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "E03D_RNS_CUDA_C1 FAIL " << error.what() << '\n';
    return 1;
  }
}

// SPDX-License-Identifier: GPL-3.0-or-later
// Create-only full S512 residual-corpus fixture for the CUDA RNS grid gate.
#define main e03d_fixed_base_rns_shared_embedded_main
#include "e03d-fixed-base-rns-shared-screen.cpp"
#undef main

#include <array>
#include <cerrno>
#include <cstdint>
#include <fcntl.h>
#include <io.h>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace {

constexpr std::uint32_t kVersion = 1u;
constexpr std::uint32_t kEndian = 0x01020304u;
constexpr std::size_t kPaddedWords = 64u;
constexpr std::size_t kTargetBytes = 96u;
constexpr std::size_t kGroupSize = 8u;
constexpr std::size_t kGroups = kExpectedUnresolved / kGroupSize;
constexpr std::size_t kDirections = 2u;
constexpr std::size_t kPlanes = 4u;
constexpr std::size_t kTile = 16u;
constexpr std::size_t kTiles = 4u;
constexpr std::size_t kTileElements = kTile * kTile;
constexpr std::size_t kOutputs = kBaseWords + 1u;
constexpr std::size_t kFullOperations = 1535u;

void append_u16(std::vector<unsigned char>& out, std::uint16_t value) {
  out.push_back(static_cast<unsigned char>(value & 0xffu));
  out.push_back(static_cast<unsigned char>((value >> 8u) & 0xffu));
}

void append_u32(std::vector<unsigned char>& out, std::uint32_t value) {
  for (unsigned shift = 0u; shift < 4u; ++shift)
    out.push_back(static_cast<unsigned char>((value >> (8u * shift)) & 0xffu));
}

void append_u64(std::vector<unsigned char>& out, std::uint64_t value) {
  for (unsigned shift = 0u; shift < 8u; ++shift)
    out.push_back(static_cast<unsigned char>((value >> (8u * shift)) & 0xffu));
}

template <typename T, std::size_t N>
void append_array(std::vector<unsigned char>& out,
                  const std::array<T, N>& values) {
  if constexpr (sizeof(T) == 1u) {
    out.insert(out.end(), values.begin(), values.end());
  } else {
    for (const T value : values)
      append_u16(out, static_cast<std::uint16_t>(value));
  }
}

void append_padded_words(std::vector<unsigned char>& out,
                         const std::vector<std::uint32_t>& words) {
  if (words.size() != kBaseWords)
    throw std::runtime_error("RNS word count mismatch");
  for (const std::uint32_t word : words) {
    if (word > 0xffffu)
      throw std::runtime_error("RNS word overflow");
    append_u16(out, static_cast<std::uint16_t>(word));
  }
  for (std::size_t i = kBaseWords; i < kPaddedWords; ++i)
    append_u16(out, 0u);
}

std::array<unsigned char, kTargetBytes> export_le(const mpz_class& value) {
  if (value < 0)
    throw std::runtime_error("negative fixture integer");
  std::array<unsigned char, kTargetBytes> bytes{};
  std::size_t count = 0u;
  mpz_export(bytes.data(), &count, -1, 1, 0, 0, value.get_mpz_t());
  if (count > bytes.size())
    throw std::runtime_error("fixture integer width overflow");
  return bytes;
}

void write_create_only(const char* path,
                       const std::vector<unsigned char>& bytes) {
  const int fd = _open(path, _O_BINARY | _O_WRONLY | _O_CREAT | _O_EXCL,
                       _S_IREAD | _S_IWRITE);
  if (fd < 0)
    throw std::runtime_error("fixture output must not already exist");
  bool ok = true;
  std::size_t offset = 0u;
  while (offset < bytes.size()) {
    const unsigned chunk = static_cast<unsigned>(std::min<std::size_t>(
        bytes.size() - offset, static_cast<std::size_t>(1u << 20u)));
    const int written = _write(fd, bytes.data() + offset, chunk);
    if (written <= 0) {
      ok = false;
      break;
    }
    offset += static_cast<std::size_t>(written);
  }
  if (_commit(fd) != 0 || _close(fd) != 0)
    ok = false;
  if (!ok)
    throw std::runtime_error("fixture output write failed");
}

Engine initialize_engine(const std::vector<std::uint32_t>& primes) {
  std::vector<std::uint32_t> descending;
  for (auto it = primes.rbegin(); it != primes.rend(); ++it) {
    if (*it >= 65536u)
      continue;
    descending.push_back(*it);
    if (descending.size() == 2u * kBaseWords + 1u)
      break;
  }
  if (descending.size() != 2u * kBaseWords + 1u)
    throw std::runtime_error("RNS base construction failed");
  Engine engine;
  engine.m = make_base(std::vector<std::uint32_t>(
      descending.begin(), descending.begin() + kBaseWords));
  engine.n = make_base(std::vector<std::uint32_t>(
      descending.begin() + kBaseWords,
      descending.begin() + 2u * kBaseWords));
  engine.redundant = descending.back();
  engine.m_to_n = make_conversion(engine.m, engine.n, engine.redundant);
  engine.n_to_m = make_conversion(engine.n, engine.m, engine.redundant);
  engine.inverse_m_n.resize(kBaseWords);
  for (std::size_t i = 0; i < kBaseWords; ++i) {
    engine.inverse_m_n[i] = inv_word(static_cast<std::uint32_t>(
        mpz_fdiv_ui(engine.m.product.get_mpz_t(), engine.n.moduli[i])),
        engine.n.moduli[i]);
  }
  engine.inverse_m_redundant = inv_word(static_cast<std::uint32_t>(
      mpz_fdiv_ui(engine.m.product.get_mpz_t(), engine.redundant)),
      engine.redundant);
  return engine;
}

struct PackedTarget {
  std::vector<std::uint32_t> neg_inverse_m;
  std::vector<std::uint32_t> modulus_n;
  std::uint32_t modulus_redundant = 0u;
  Value mont_one;
  Value mont_two;
};

PackedTarget pack_target(const Engine& engine, const mpz_class& modulus) {
  if ((modulus & 1) == 0 || engine.m.product <= 9 * modulus ||
      engine.n.product <= 3 * modulus)
    throw std::runtime_error("RNS target bound rejected");
  PackedTarget out;
  out.neg_inverse_m.resize(kBaseWords);
  for (std::size_t i = 0; i < kBaseWords; ++i) {
    const std::uint32_t base_word = engine.m.moduli[i];
    const std::uint32_t word = static_cast<std::uint32_t>(
        mpz_fdiv_ui(modulus.get_mpz_t(), base_word));
    if (word == 0u)
      throw std::runtime_error("target shares an RNS-base factor");
    const std::uint32_t inverse = inv_word(word, base_word);
    out.neg_inverse_m[i] = inverse == 0u ? 0u : base_word - inverse;
  }
  out.modulus_n = residues(modulus, engine.n);
  out.modulus_redundant = static_cast<std::uint32_t>(
      mpz_fdiv_ui(modulus.get_mpz_t(), engine.redundant));
  if (out.modulus_redundant == 0u)
    throw std::runtime_error("target shares redundant modulus");
  out.mont_one = engine.encode(engine.m.product % modulus);
  out.mont_two = engine.encode((2u * engine.m.product) % modulus);
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 5 || std::string(argv[1]) != "--crt" ||
        std::string(argv[3]) != "--output") {
      std::cerr << "usage: e03d-rns-full-corpus-fixture --crt FILE --output FILE\n";
      return 2;
    }
    ChineseSet crt(argv[2]);
    if (mpz_class(crt.mpz_offset) != mpz_class(kExpectedCrtOffset, 10))
      throw std::runtime_error("official CRT offset mismatch");
    const std::vector<std::uint32_t> primes =
        generate_first_primes(kPrimeCount);
    if (primes.size() != kPrimeCount || primes.back() != 15485863u)
      throw std::runtime_error("prime universe mismatch");
    const Corpus corpus = unresolved_candidates(crt, primes);
    if (corpus.values.size() != kExpectedUnresolved ||
        corpus.rows.size() != kExpectedUnresolved)
      throw std::runtime_error("residual corpus size mismatch");
    Engine engine = initialize_engine(primes);

    std::array<unsigned char,
        kDirections * 2u * kTiles * kTiles * kTileElements> b_tiles{};
    std::array<std::uint64_t, kDirections * kPaddedWords> weights{};
    std::array<std::uint16_t, kDirections * kPaddedWords> output_moduli{};
    std::array<std::uint16_t, kDirections * kPaddedWords> products{};
    const Conversion* conversions[kDirections] = {
        &engine.m_to_n, &engine.n_to_m};
    const Base* outputs[kDirections] = {&engine.n, &engine.m};
    for (std::size_t direction = 0; direction < kDirections; ++direction) {
      const Conversion& conversion = *conversions[direction];
      const Base& output = *outputs[direction];
      for (std::size_t i = 0; i < kBaseWords; ++i) {
        weights[direction * kPaddedWords + i] =
            conversion.in->quotient_weight[i];
        output_moduli[direction * kPaddedWords + i] =
            static_cast<std::uint16_t>(output.moduli[i]);
        products[direction * kPaddedWords + i] =
            static_cast<std::uint16_t>(conversion.product_out[i]);
      }
      output_moduli[direction * kPaddedWords + kBaseWords] =
          static_cast<std::uint16_t>(engine.redundant);
      products[direction * kPaddedWords + kBaseWords] =
          static_cast<std::uint16_t>(conversion.product_redundant);
      for (std::size_t plane = 0; plane < 2u; ++plane) {
        for (std::size_t out_tile = 0; out_tile < kTiles; ++out_tile) {
          for (std::size_t k_tile = 0; k_tile < kTiles; ++k_tile) {
            const std::size_t tile_base =
                ((((direction * 2u + plane) * kTiles + out_tile) *
                   kTiles + k_tile) * kTileElements);
            for (std::size_t column = 0; column < kTile; ++column) {
              const std::size_t output_index = out_tile * kTile + column;
              for (std::size_t inner = 0; inner < kTile; ++inner) {
                const std::size_t word = k_tile * kTile + inner;
                std::uint16_t value = 0u;
                if (word < kBaseWords && output_index < kBaseWords)
                  value = static_cast<std::uint16_t>(conversion.matrix[
                      output_index * kBaseWords + word]);
                else if (word < kBaseWords && output_index == kBaseWords)
                  value = static_cast<std::uint16_t>(
                      conversion.matrix_redundant[word]);
                b_tiles[tile_base + column * kTile + inner] =
                    static_cast<unsigned char>((value >> (plane * 8u)) & 0xffu);
              }
            }
          }
        }
      }
    }

    std::vector<unsigned char> bytes;
    bytes.reserve(2400000u);
    const char magic[8] = {'E','0','3','D','R','N','C','4'};
    bytes.insert(bytes.end(), magic, magic + 8);
    append_u32(bytes, kVersion);
    append_u32(bytes, kEndian);
    append_u32(bytes, static_cast<std::uint32_t>(kExpectedUnresolved));
    append_u32(bytes, static_cast<std::uint32_t>(kGroupSize));
    append_u32(bytes, static_cast<std::uint32_t>(kGroups));
    append_u32(bytes, static_cast<std::uint32_t>(kBaseWords));
    append_u32(bytes, static_cast<std::uint32_t>(kPaddedWords));
    append_u32(bytes, static_cast<std::uint32_t>(kTargetBytes));
    append_u32(bytes, 767u);
    append_u32(bytes, static_cast<std::uint32_t>(kFullOperations));
    append_u32(bytes, static_cast<std::uint32_t>(kFirstHazard));
    append_u32(bytes, kScanBegin);
    append_u32(bytes, kScanEnd);
    append_u64(bytes, kExpectedCorpusFnv);
    append_u32(bytes, engine.redundant);
    append_array(bytes, b_tiles);
    for (const std::uint64_t value : weights)
      append_u64(bytes, value);
    append_array(bytes, output_moduli);
    append_array(bytes, products);
    append_padded_words(bytes, engine.inverse_m_n);
    append_u16(bytes, static_cast<std::uint16_t>(engine.inverse_m_redundant));

    std::uint64_t corpus_hash = UINT64_C(1469598103934665603);
    std::uint64_t euler_passes = 0u;
    for (std::size_t index = 0; index < corpus.values.size(); ++index) {
      const mpz_class& modulus = corpus.values[index];
      const std::uint32_t row = corpus.rows[index];
      if (row >= kRows)
        throw std::runtime_error("corpus row overflow");
      const mpz_class row_value = mpz_class(kCanonicalRow, 10) +
          mpz_class(kPrimorial, 10) * row;
      const mpz_class delta = modulus - row_value;
      if (delta < kScanBegin || delta >= kScanEnd ||
          !mpz_fits_ulong_p(delta.get_mpz_t()))
        throw std::runtime_error("corpus offset mismatch");
      const std::uint32_t offset = static_cast<std::uint32_t>(
          mpz_get_ui(delta.get_mpz_t()));
      if (mpz_sizeinbase(modulus.get_mpz_t(), 2) != 768u)
        throw std::runtime_error("corpus modulus width mismatch");
      corpus_hash = fnv_mix(corpus_hash, modulus);
      const mpz_class exponent = (modulus - 1u) / 2u;
      if (mpz_sizeinbase(exponent.get_mpz_t(), 2) != 767u)
        throw std::runtime_error("corpus exponent width mismatch");
      mpz_class gmp;
      mpz_powm(gmp.get_mpz_t(), mpz_class(2).get_mpz_t(),
               exponent.get_mpz_t(), modulus.get_mpz_t());
      const bool euler_pass = gmp == 1u || gmp == modulus - 1u;
      euler_passes += euler_pass;
      const PackedTarget packed = pack_target(engine, modulus);

      append_u32(bytes, row);
      append_u32(bytes, static_cast<std::uint32_t>(kFirstHazard + row));
      append_u32(bytes, offset);
      append_u32(bytes, 768u);
      append_array(bytes, export_le(modulus));
      append_array(bytes, export_le(exponent));
      append_array(bytes, export_le(gmp));
      append_padded_words(bytes, packed.neg_inverse_m);
      append_padded_words(bytes, packed.modulus_n);
      append_u16(bytes, static_cast<std::uint16_t>(packed.modulus_redundant));
      append_padded_words(bytes, packed.mont_one.m);
      append_padded_words(bytes, packed.mont_one.n);
      append_u16(bytes, static_cast<std::uint16_t>(packed.mont_one.redundant));
      append_padded_words(bytes, packed.mont_two.m);
      append_padded_words(bytes, packed.mont_two.n);
      append_u16(bytes, static_cast<std::uint16_t>(packed.mont_two.redundant));
      append_u32(bytes, euler_pass ? 1u : 0u);
    }
    if (corpus_hash != kExpectedCorpusFnv || euler_passes != 104u)
      throw std::runtime_error("corpus result identity mismatch");

    write_create_only(argv[4], bytes);
    std::cout << "E03D_RNS_FULL_CORPUS_FIXTURE status=PASS"
              << " targets=" << kExpectedUnresolved
              << " groups=" << kGroups
              << " euler_passes=" << euler_passes
              << " bytes=" << bytes.size()
              << " corpus_fnv64=" << corpus_hash
              << " cuda_claim=0 performance_claim=0 promotion=0\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "E03D_RNS_FULL_CORPUS_FIXTURE FAIL " << error.what() << '\n';
    return 1;
  }
}

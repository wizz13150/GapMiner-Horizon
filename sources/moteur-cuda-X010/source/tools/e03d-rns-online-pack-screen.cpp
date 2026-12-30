// SPDX-License-Identifier: GPL-3.0-or-later
// Exact host gate: raw 768-bit moduli -> online fixed-base RNS pack.
#define main e03d_fixed_base_rns_shared_embedded_main
#include "e03d-fixed-base-rns-shared-screen.cpp"
#undef main

#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr std::size_t kTargets = 8u;
constexpr std::size_t kTargetBytes = 96u;
constexpr std::size_t kWords = 50u;
constexpr std::size_t kHeaderBytes = 362u;
constexpr std::size_t kRecordBytes = 47776u;
constexpr std::size_t kFixtureBytes = 382570u;
constexpr std::size_t kPreludeBytes = 18u * 540u;
constexpr std::size_t kFullBytes = 1535u * 24u;
constexpr std::uint64_t kCorpusFnv = UINT64_C(14499467398653917612);
constexpr std::uint64_t kSelectedFnv = UINT64_C(3042280662765683538);

class Reader {
 public:
  explicit Reader(const std::vector<unsigned char>& bytes) : bytes_(bytes) {}

  void require_bytes(std::size_t count) const {
    if (offset_ > bytes_.size() || count > bytes_.size() - offset_)
      throw std::runtime_error("fixture truncated");
  }

  void expect_magic(const char* magic, std::size_t count) {
    require_bytes(count);
    if (std::memcmp(bytes_.data() + offset_, magic, count) != 0)
      throw std::runtime_error("fixture magic mismatch");
    offset_ += count;
  }

  std::uint16_t u16() {
    require_bytes(2u);
    const std::uint16_t value = static_cast<std::uint16_t>(bytes_[offset_]) |
        static_cast<std::uint16_t>(bytes_[offset_ + 1u]) << 8u;
    offset_ += 2u;
    return value;
  }

  std::uint32_t u32() {
    require_bytes(4u);
    std::uint32_t value = 0u;
    for (unsigned shift = 0; shift < 4u; ++shift)
      value |= static_cast<std::uint32_t>(bytes_[offset_ + shift]) <<
          (8u * shift);
    offset_ += 4u;
    return value;
  }

  std::uint64_t u64() {
    require_bytes(8u);
    std::uint64_t value = 0u;
    for (unsigned shift = 0; shift < 8u; ++shift)
      value |= static_cast<std::uint64_t>(bytes_[offset_ + shift]) <<
          (8u * shift);
    offset_ += 8u;
    return value;
  }

  template <std::size_t N>
  std::array<unsigned char, N> byte_array() {
    require_bytes(N);
    std::array<unsigned char, N> value{};
    std::copy_n(bytes_.data() + offset_, N, value.data());
    offset_ += N;
    return value;
  }

  template <std::size_t N>
  std::array<std::uint16_t, N> words() {
    std::array<std::uint16_t, N> value{};
    for (std::uint16_t& word : value)
      word = u16();
    return value;
  }

  void skip(std::size_t count) {
    require_bytes(count);
    offset_ += count;
  }

  std::size_t offset() const { return offset_; }

 private:
  const std::vector<unsigned char>& bytes_;
  std::size_t offset_ = 0u;
};

struct ExpectedTarget {
  std::uint32_t corpus_index = 0u;
  std::uint32_t row = 0u;
  std::uint32_t hazard = 0u;
  std::uint32_t offset = 0u;
  std::array<unsigned char, kTargetBytes> modulus{};
  std::array<unsigned char, kTargetBytes> exponent{};
  std::array<std::uint16_t, kWords> neg_inverse_m{};
  std::array<std::uint16_t, kWords> modulus_n{};
  std::uint16_t modulus_redundant = 0u;
  std::array<std::uint16_t, kWords> mont_one_m{};
  std::array<std::uint16_t, kWords> mont_one_n{};
  std::uint16_t mont_one_redundant = 0u;
  std::array<std::uint16_t, kWords> mont_two_m{};
  std::array<std::uint16_t, kWords> mont_two_n{};
  std::uint16_t mont_two_redundant = 0u;
};

struct ExpectedFixture {
  std::uint32_t redundant = 0u;
  std::array<std::uint16_t, kWords> inverse_m_n{};
  std::uint16_t inverse_m_redundant = 0u;
  std::array<ExpectedTarget, kTargets> target{};
};

struct OnlineTargetPack {
  std::vector<std::uint32_t> neg_inverse_m;
  std::vector<std::uint32_t> modulus_n;
  std::uint32_t modulus_redundant = 0u;
  Value mont_one;
  Value mont_two;
};

std::vector<unsigned char> read_fixture(const char* path) {
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  if (!stream)
    throw std::runtime_error("fixture open failed");
  const std::streamoff size = stream.tellg();
  if (size != static_cast<std::streamoff>(kFixtureBytes))
    throw std::runtime_error("fixture size mismatch");
  stream.seekg(0);
  std::vector<unsigned char> bytes(kFixtureBytes);
  stream.read(reinterpret_cast<char*>(bytes.data()), size);
  if (!stream)
    throw std::runtime_error("fixture read failed");
  return bytes;
}

ExpectedFixture parse_expected(const std::vector<unsigned char>& bytes) {
  Reader reader(bytes);
  reader.expect_magic("E03DRNC2", 8u);
  if (reader.u32() != 1u || reader.u32() != 0x01020304u ||
      reader.u32() != kWords || reader.u32() != 64u ||
      reader.u32() != kTargets || reader.u32() != 18u ||
      reader.u32() != 767u || reader.u32() != 1535u ||
      reader.u32() != 2440u || reader.u32() != kTargetBytes ||
      reader.u32() != 660u || reader.u32() != 10u)
    throw std::runtime_error("fixture geometry mismatch");
  if (reader.u64() != kCorpusFnv || reader.u64() != kSelectedFnv)
    throw std::runtime_error("fixture corpus identity mismatch");
  reader.skip(7u * 8u);  // result hash, counts, lifts and C0 FNV.
  reader.skip(4u * 32u); // pinned source/fixture SHA-256 values.

  ExpectedFixture fixture;
  fixture.redundant = reader.u32();
  fixture.inverse_m_n = reader.words<kWords>();
  fixture.inverse_m_redundant = reader.u16();
  if (reader.offset() != kHeaderBytes)
    throw std::runtime_error("fixture header size mismatch");

  for (ExpectedTarget& target : fixture.target) {
    const std::size_t start = reader.offset();
    target.corpus_index = reader.u32();
    target.row = reader.u32();
    target.hazard = reader.u32();
    target.offset = reader.u32();
    if (reader.u32() != 768u || reader.u32() != 0u)
      throw std::runtime_error("fixture target domain mismatch");
    target.modulus = reader.byte_array<kTargetBytes>();
    target.exponent = reader.byte_array<kTargetBytes>();
    target.neg_inverse_m = reader.words<kWords>();
    target.modulus_n = reader.words<kWords>();
    target.modulus_redundant = reader.u16();
    target.mont_one_m = reader.words<kWords>();
    target.mont_one_n = reader.words<kWords>();
    target.mont_one_redundant = reader.u16();
    target.mont_two_m = reader.words<kWords>();
    target.mont_two_n = reader.words<kWords>();
    target.mont_two_redundant = reader.u16();
    reader.skip(2u * kWords * 2u + 2u + 2u * kTargetBytes +
                kPreludeBytes + kFullBytes);
    if (reader.offset() - start != kRecordBytes)
      throw std::runtime_error("fixture target size mismatch");
  }
  if (reader.offset() != bytes.size())
    throw std::runtime_error("fixture trailing bytes");
  return fixture;
}

mpz_class import_le(const std::array<unsigned char, kTargetBytes>& bytes) {
  mpz_class value;
  mpz_import(value.get_mpz_t(), bytes.size(), -1, 1, 0, 0, bytes.data());
  return value;
}

std::array<unsigned char, kTargetBytes> export_le(const mpz_class& value) {
  std::array<unsigned char, kTargetBytes> bytes{};
  std::size_t count = 0u;
  mpz_export(bytes.data(), &count, -1, 1, 0, 0, value.get_mpz_t());
  if (count > bytes.size())
    throw std::runtime_error("export width overflow");
  return bytes;
}

template <typename Actual>
void require_words(const Actual& actual,
                   const std::array<std::uint16_t, kWords>& expected,
                   const char* field) {
  if (actual.size() != expected.size())
    throw std::runtime_error(std::string(field) + " size mismatch");
  for (std::size_t i = 0; i < expected.size(); ++i)
    if (actual[i] != expected[i])
      throw std::runtime_error(std::string(field) + " mismatch");
}

Engine initialize_engine() {
  const std::vector<std::uint32_t> primes = generate_first_primes(kPrimeCount);
  if (primes.size() != kPrimeCount || primes.back() != 15485863u)
    throw std::runtime_error("prime universe mismatch");
  std::vector<std::uint32_t> descending;
  for (auto it = primes.rbegin(); it != primes.rend(); ++it) {
    if (*it >= 65536u)
      continue;
    descending.push_back(*it);
    if (descending.size() == 2u * kWords + 1u)
      break;
  }
  if (descending.size() != 2u * kWords + 1u)
    throw std::runtime_error("RNS base construction failed");

  Engine engine;
  engine.m = make_base(std::vector<std::uint32_t>(
      descending.begin(), descending.begin() + kWords));
  engine.n = make_base(std::vector<std::uint32_t>(
      descending.begin() + kWords, descending.begin() + 2u * kWords));
  engine.redundant = descending.back();
  engine.m_to_n = make_conversion(engine.m, engine.n, engine.redundant);
  engine.n_to_m = make_conversion(engine.n, engine.m, engine.redundant);
  engine.inverse_m_n.resize(kWords);
  for (std::size_t i = 0; i < kWords; ++i) {
    engine.inverse_m_n[i] = inv_word(static_cast<std::uint32_t>(
        mpz_fdiv_ui(engine.m.product.get_mpz_t(), engine.n.moduli[i])),
        engine.n.moduli[i]);
  }
  engine.inverse_m_redundant = inv_word(static_cast<std::uint32_t>(
      mpz_fdiv_ui(engine.m.product.get_mpz_t(), engine.redundant)),
      engine.redundant);
  return engine;
}

OnlineTargetPack pack_target_for_device(const Engine& engine,
                                        const mpz_class& modulus) {
  if ((modulus & 1) == 0 || engine.m.product <= 9 * modulus ||
      engine.n.product <= 3 * modulus)
    throw std::runtime_error("RNS target bound rejected");
  OnlineTargetPack out;
  out.neg_inverse_m.resize(engine.m.moduli.size());
  for (std::size_t i = 0; i < engine.m.moduli.size(); ++i) {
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
  // The host oracle's Target also computes M^-1 mod p.  That value is used
  // only to audit host multiplication and is absent from C2DeviceTarget, so
  // a production pack must not pay for it.
  out.mont_one = engine.encode(engine.m.product % modulus);
  out.mont_two = engine.encode((2u * engine.m.product) % modulus);
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 3 || std::string(argv[1]) != "--c2-fixture") {
      std::cerr << "usage: e03d-rns-online-pack-screen --c2-fixture FILE\n";
      return 2;
    }
    const ExpectedFixture fixture = parse_expected(read_fixture(argv[2]));

    const auto init_started = std::chrono::steady_clock::now();
    Engine engine = initialize_engine();
    const auto init_finished = std::chrono::steady_clock::now();
    if (engine.redundant != fixture.redundant)
      throw std::runtime_error("online redundant modulus mismatch");
    require_words(engine.inverse_m_n, fixture.inverse_m_n,
                  "online inverse M/N");
    if (engine.inverse_m_redundant != fixture.inverse_m_redundant)
      throw std::runtime_error("online inverse M/redundant mismatch");

    std::uint64_t field_checks = 0u;
    const auto pack_started = std::chrono::steady_clock::now();
    for (std::size_t index = 0; index < fixture.target.size(); ++index) {
      const ExpectedTarget& expected = fixture.target[index];
      if (expected.row != index || expected.hazard != 2440u + index)
        throw std::runtime_error("target row/hazard order mismatch");
      const mpz_class modulus = import_le(expected.modulus);
      if ((modulus & 1) == 0 || mpz_sizeinbase(modulus.get_mpz_t(), 2) != 768u)
        throw std::runtime_error("raw modulus domain mismatch");
      const mpz_class exponent = (modulus - 1u) / 2u;
      if (export_le(exponent) != expected.exponent)
        throw std::runtime_error("online exponent mismatch");

      const OnlineTargetPack packed = pack_target_for_device(engine, modulus);
      require_words(packed.neg_inverse_m, expected.neg_inverse_m,
                    "online neg inverse");
      require_words(packed.modulus_n, expected.modulus_n,
                    "online modulus N");
      require_words(packed.mont_one.m, expected.mont_one_m,
                    "online Mont1 M");
      require_words(packed.mont_one.n, expected.mont_one_n,
                    "online Mont1 N");
      require_words(packed.mont_two.m, expected.mont_two_m,
                    "online Mont2 M");
      require_words(packed.mont_two.n, expected.mont_two_n,
                    "online Mont2 N");
      if (packed.modulus_redundant != expected.modulus_redundant ||
          packed.mont_one.redundant != expected.mont_one_redundant ||
          packed.mont_two.redundant != expected.mont_two_redundant)
        throw std::runtime_error("online redundant target mismatch");
      field_checks += 6u * kWords + 3u + kTargetBytes;
    }
    const auto pack_finished = std::chrono::steady_clock::now();

    const double init_ms = std::chrono::duration<double, std::milli>(
        init_finished - init_started).count();
    const double pack_ms = std::chrono::duration<double, std::milli>(
        pack_finished - pack_started).count();
    std::cout << std::fixed << std::setprecision(6)
              << "E03D_RNS_ONLINE_PACK status=EXACT_PASS"
              << " targets=" << kTargets
              << " generated=" << kTargets
              << " terminal=" << kTargets
              << " field_checks=" << field_checks
              << " mismatches=0"
              << " init_ms=" << init_ms
              << " pack_ms=" << pack_ms
              << " pack_us_per_target=" << (pack_ms * 1000.0 / kTargets)
              << " raw_modulus_only=1"
              << " cuda_claim=0 performance_claim=0 promotion=0\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "E03D_RNS_ONLINE_PACK FAIL " << error.what() << '\n';
    return 1;
  }
}

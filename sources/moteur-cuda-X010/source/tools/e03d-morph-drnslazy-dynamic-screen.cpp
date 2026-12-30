// SPDX-License-Identifier: GPL-3.0-or-later
// Exact host-only screen for a dynamic-modulus DRNS-lazy/BAT construction.
//
// This is deliberately isolated from the production CUDA path.  It ports the
// arithmetic contract of MORPH's DRNSlazyContext to real 768-bit moduli from
// the frozen E03D C4 corpus, including its byte-aligned matrix transform and a
// fixed-base 5-bit exponent schedule.  Timings are diagnostic only: this file
// makes no CUDA, component-throughput, or miner E2E performance claim.

#include <gmpxx.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr std::uint32_t kExpectedTargets = 2160u;
constexpr std::uint32_t kExpectedGroupSize = 8u;
constexpr std::uint32_t kExpectedBaseWords = 50u;
constexpr std::uint32_t kExpectedPaddedWords = 64u;
constexpr std::uint32_t kExpectedTargetBytes = 96u;
constexpr std::uint32_t kExpectedExponentBits = 767u;
constexpr std::uint32_t kExpectedC4Operations = 1535u;
constexpr std::size_t kRnsWords = 56u;
constexpr std::uint32_t kRnsPrecision = 28u;
constexpr std::uint32_t kRadixBits = 32u;
constexpr std::uint32_t kWindowBits = 5u;
constexpr std::size_t kTargetRecordBytes = 1082u;

void require(bool condition, const char* message) {
  if (!condition)
    throw std::runtime_error(message);
}

std::uint32_t load_u32(const std::vector<unsigned char>& bytes,
                       std::size_t offset) {
  require(offset + 4u <= bytes.size(), "fixture u32 out of range");
  std::uint32_t value = 0u;
  for (unsigned shift = 0u; shift < 4u; ++shift)
    value |= static_cast<std::uint32_t>(bytes[offset + shift]) <<
             (8u * shift);
  return value;
}

std::uint64_t load_u64(const std::vector<unsigned char>& bytes,
                       std::size_t offset) {
  require(offset + 8u <= bytes.size(), "fixture u64 out of range");
  std::uint64_t value = 0u;
  for (unsigned shift = 0u; shift < 8u; ++shift)
    value |= static_cast<std::uint64_t>(bytes[offset + shift]) <<
             (8u * shift);
  return value;
}

std::vector<unsigned char> read_file(const char* path) {
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  require(static_cast<bool>(stream), "cannot open fixture");
  const std::streamsize length = stream.tellg();
  require(length > 0, "empty fixture");
  stream.seekg(0, std::ios::beg);
  std::vector<unsigned char> bytes(static_cast<std::size_t>(length));
  stream.read(reinterpret_cast<char*>(bytes.data()), length);
  require(stream.gcount() == length, "fixture short read");
  return bytes;
}

mpz_class import_le(const unsigned char* bytes, std::size_t count) {
  mpz_class value;
  mpz_import(value.get_mpz_t(), count, -1, 1, 0, 0, bytes);
  return value;
}

struct CorpusView {
  std::vector<mpz_class> moduli;
  std::uint64_t corpus_fnv = 0u;
};

CorpusView corpus_targets(const std::vector<unsigned char>& bytes,
                          const std::vector<std::uint32_t>& indices) {
  require(bytes.size() >= 72u, "fixture header truncated");
  const char magic[8] = {'E', '0', '3', 'D', 'R', 'N', 'C', '4'};
  require(std::memcmp(bytes.data(), magic, sizeof(magic)) == 0,
          "fixture magic mismatch");
  std::size_t offset = 8u;
  require(load_u32(bytes, offset) == 1u, "fixture version mismatch");
  offset += 4u;
  require(load_u32(bytes, offset) == 0x01020304u,
          "fixture endian mismatch");
  offset += 4u;
  require(load_u32(bytes, offset) == kExpectedTargets,
          "fixture target-count mismatch");
  offset += 4u;
  require(load_u32(bytes, offset) == kExpectedGroupSize,
          "fixture group-size mismatch");
  offset += 4u;
  require(load_u32(bytes, offset) ==
              kExpectedTargets / kExpectedGroupSize,
          "fixture group-count mismatch");
  offset += 4u;
  require(load_u32(bytes, offset) == kExpectedBaseWords,
          "fixture base-width mismatch");
  offset += 4u;
  require(load_u32(bytes, offset) == kExpectedPaddedWords,
          "fixture padded-width mismatch");
  offset += 4u;
  require(load_u32(bytes, offset) == kExpectedTargetBytes,
          "fixture target-width mismatch");
  offset += 4u;
  require(load_u32(bytes, offset) == kExpectedExponentBits,
          "fixture exponent-width mismatch");
  offset += 4u;
  require(load_u32(bytes, offset) == kExpectedC4Operations,
          "fixture operation-count mismatch");
  offset += 4u;
  offset += 3u * 4u;  // first hazard, scan begin, scan end.
  CorpusView out;
  out.corpus_fnv = load_u64(bytes, offset);
  offset += 8u;
  offset += 4u;  // redundant modulus.

  constexpr std::size_t kDirections = 2u;
  constexpr std::size_t kPlanes = 2u;
  constexpr std::size_t kTiles = 4u;
  constexpr std::size_t kTileElements = 16u * 16u;
  offset += kDirections * kPlanes * kTiles * kTiles * kTileElements;
  offset += kDirections * kExpectedPaddedWords * sizeof(std::uint64_t);
  offset += kDirections * kExpectedPaddedWords * sizeof(std::uint16_t);
  offset += kDirections * kExpectedPaddedWords * sizeof(std::uint16_t);
  offset += kExpectedPaddedWords * sizeof(std::uint16_t);
  offset += sizeof(std::uint16_t);
  const std::size_t records_begin = offset;
  require(records_begin + kExpectedTargets * kTargetRecordBytes ==
              bytes.size(),
          "fixture record geometry mismatch");

  out.moduli.reserve(indices.size());
  for (const std::uint32_t index : indices) {
    require(index < kExpectedTargets, "fixture target index overflow");
    const std::size_t record =
        records_begin + static_cast<std::size_t>(index) * kTargetRecordBytes;
    require(load_u32(bytes, record + 12u) == 768u,
            "fixture target bit-width mismatch");
    const mpz_class modulus =
        import_le(bytes.data() + record + 16u, kExpectedTargetBytes);
    require(mpz_sizeinbase(modulus.get_mpz_t(), 2) == 768u,
            "fixture modulus width mismatch");
    require(mpz_odd_p(modulus.get_mpz_t()) != 0,
            "fixture modulus parity mismatch");
    out.moduli.push_back(modulus);
  }
  return out;
}

mpz_class inverse(const mpz_class& value, const mpz_class& modulus) {
  mpz_class result;
  require(mpz_invert(result.get_mpz_t(), value.get_mpz_t(),
                     modulus.get_mpz_t()) != 0,
          "modular inverse does not exist");
  return result;
}

std::uint32_t gcd_u32(std::uint32_t a, std::uint32_t b) {
  while (b != 0u) {
    const std::uint32_t next = a % b;
    a = b;
    b = next;
  }
  return a;
}

std::vector<std::uint32_t> make_rns_moduli() {
  std::vector<std::uint32_t> result;
  result.reserve(kRnsWords);
  const std::uint32_t top = 1u << kRnsPrecision;
  for (std::uint32_t delta = 1u; result.size() < kRnsWords; ++delta) {
    require(delta < (1u << 20u), "RNS modulus search exhausted");
    const std::uint32_t candidate = top - delta;
    if ((candidate & 1u) == 0u)
      continue;
    bool coprime = true;
    for (const std::uint32_t prior : result) {
      if (gcd_u32(candidate, prior) != 1u) {
        coprime = false;
        break;
      }
    }
    if (coprime)
      result.push_back(candidate);
  }
  return result;
}

std::uint32_t inverse_odd_u32(std::uint32_t value) {
  require((value & 1u) != 0u, "even Montgomery modulus");
  std::uint32_t result = value;
  for (unsigned iteration = 0u; iteration < 5u; ++iteration)
    result *= 2u - value * result;
  require(value * result == 1u, "word inverse mismatch");
  return result;
}

std::uint32_t montgomery_reduce(std::uint64_t value,
                                std::uint32_t modulus,
                                std::uint32_t inverse_word) {
  const std::uint32_t low = static_cast<std::uint32_t>(value);
  const std::uint32_t high = static_cast<std::uint32_t>(value >> 32u);
  const std::uint32_t q = low * inverse_word;
  const std::uint32_t product_high = static_cast<std::uint32_t>(
      (static_cast<std::uint64_t>(q) * modulus) >> 32u);
  return static_cast<std::uint32_t>(high + modulus - product_high);
}

std::uint32_t mod_u32(const mpz_class& value, std::uint32_t modulus) {
  return static_cast<std::uint32_t>(
      mpz_fdiv_ui(value.get_mpz_t(), modulus));
}

std::uint64_t fnv_mix(std::uint64_t hash, std::uint32_t value) {
  for (unsigned byte = 0u; byte < 4u; ++byte) {
    hash ^= static_cast<std::uint64_t>((value >> (8u * byte)) & 0xffu);
    hash *= UINT64_C(1099511628211);
  }
  return hash;
}

std::uint64_t fnv_mix_mpz(std::uint64_t hash, const mpz_class& value) {
  const std::size_t count =
      (mpz_sizeinbase(value.get_mpz_t(), 2) + 7u) / 8u;
  std::vector<unsigned char> bytes(std::max<std::size_t>(count, 1u), 0u);
  std::size_t written = 0u;
  mpz_export(bytes.data(), &written, -1, 1, 0, 0, value.get_mpz_t());
  for (std::size_t i = 0u; i < written; ++i) {
    hash ^= bytes[i];
    hash *= UINT64_C(1099511628211);
  }
  return hash;
}

struct DynamicContext {
  mpz_class prime;
  std::vector<std::uint32_t> moduli;
  std::vector<std::uint32_t> inverse_words;
  mpz_class total_modulus;
  std::vector<mpz_class> crt_factors;
  std::vector<std::uint32_t> bat_e;
  std::vector<std::uint32_t> bat_f;
  std::vector<std::uint32_t> vector_g;
  std::uint64_t matrix_digest = UINT64_C(1469598103934665603);

  explicit DynamicContext(const mpz_class& modulus)
      : prime(modulus), moduli(make_rns_moduli()), total_modulus(1u) {
    require(moduli.size() == kRnsWords, "RNS word-count mismatch");
    for (const std::uint32_t word : moduli)
      total_modulus *= word;
    require(total_modulus > prime * prime,
            "RNS dynamic range does not exceed target square");

    const mpz_class radix = mpz_class(1u) << kRadixBits;
    const mpz_class y = inverse(radix, total_modulus);
    const mpz_class z = radix * radix;
    inverse_words.reserve(kRnsWords);
    crt_factors.reserve(kRnsWords);
    bat_e.resize(kRnsWords * 4u * kRnsWords);
    bat_f.resize(kRnsWords * 4u);
    vector_g.resize(kRnsWords);

    const mpz_class total_mod_prime = total_modulus % prime;
    for (std::size_t j = 0u; j < kRnsWords; ++j) {
      const std::uint32_t word = moduli[j];
      inverse_words.push_back(inverse_odd_u32(word));
      const std::uint64_t negative =
          static_cast<std::uint64_t>(mod_u32(z, word)) *
          mod_u32(total_mod_prime, word) % word;
      vector_g[j] = negative == 0u
                        ? 0u
                        : word - static_cast<std::uint32_t>(negative);
      matrix_digest = fnv_mix(matrix_digest, vector_g[j]);
    }

    for (std::size_t i = 0u; i < kRnsWords; ++i) {
      const std::uint32_t word = moduli[i];
      const mpz_class partial = total_modulus / word;
      const std::uint32_t partial_mod = mod_u32(partial, word);
      const std::uint32_t partial_inverse = static_cast<std::uint32_t>(
          mpz_get_ui(inverse(mpz_class(partial_mod), mpz_class(word))
                         .get_mpz_t()));
      const mpz_class crt = (partial * partial_inverse) % total_modulus;
      crt_factors.push_back(crt);
      const mpz_class i_before = partial * partial_inverse * y;
      for (std::size_t input_byte = 0u; input_byte < 4u; ++input_byte) {
        const mpz_class shifted =
            (i_before << (8u * input_byte)) % total_modulus;
        const mpz_class e_value = z * (shifted % prime);
        const mpz_class numerator = shifted << kRnsPrecision;
        const mpz_class f_value =
            (numerator + total_modulus - 1u) / total_modulus;
        require(mpz_fits_ulong_p(f_value.get_mpz_t()) != 0,
                "BAT quotient weight overflow");
        const std::uint32_t f = static_cast<std::uint32_t>(
            mpz_get_ui(f_value.get_mpz_t()));
        bat_f[i * 4u + input_byte] = f;
        matrix_digest = fnv_mix(matrix_digest, f);
        for (std::size_t j = 0u; j < kRnsWords; ++j) {
          const std::uint32_t e = mod_u32(e_value, moduli[j]);
          bat_e[(i * 4u + input_byte) * kRnsWords + j] = e;
          matrix_digest = fnv_mix(matrix_digest, e);
        }
      }
    }
  }

  std::vector<std::uint32_t> encode(const mpz_class& value) const {
    const mpz_class radix = mpz_class(1u) << kRadixBits;
    std::vector<std::uint32_t> result(kRnsWords);
    for (std::size_t i = 0u; i < kRnsWords; ++i)
      result[i] = mod_u32((value % moduli[i]) * radix, moduli[i]);
    return result;
  }

  std::vector<std::uint64_t> crns_bat(
      const std::vector<std::uint32_t>& input) const {
    require(input.size() == kRnsWords, "BAT input arity mismatch");
    std::array<std::uint64_t, 4u> quotient_bytes{};
    std::vector<std::array<std::uint64_t, 4u> > output_bytes(kRnsWords);
    for (std::size_t i = 0u; i < kRnsWords; ++i) {
      for (std::size_t input_byte = 0u; input_byte < 4u; ++input_byte) {
        const std::uint32_t x =
            (input[i] >> (8u * input_byte)) & 0xffu;
        const std::uint32_t f = bat_f[i * 4u + input_byte];
        for (std::size_t output_byte = 0u; output_byte < 4u;
             ++output_byte) {
          quotient_bytes[output_byte] +=
              static_cast<std::uint64_t>(x) *
              ((f >> (8u * output_byte)) & 0xffu);
        }
        for (std::size_t j = 0u; j < kRnsWords; ++j) {
          const std::uint32_t e =
              bat_e[(i * 4u + input_byte) * kRnsWords + j];
          for (std::size_t output_byte = 0u; output_byte < 4u;
               ++output_byte) {
            output_bytes[j][output_byte] +=
                static_cast<std::uint64_t>(x) *
                ((e >> (8u * output_byte)) & 0xffu);
          }
        }
      }
    }

    std::uint64_t quotient_dot = 0u;
    for (std::size_t byte = 0u; byte < 4u; ++byte) {
      require(quotient_bytes[byte] <=
                  std::numeric_limits<std::uint32_t>::max(),
              "BAT quotient lane accumulation overflow");
      quotient_dot += quotient_bytes[byte] << (8u * byte);
    }
    const std::uint64_t quotient =
        (quotient_dot >> kRnsPrecision) &
        ((UINT64_C(1) << kRnsPrecision) - 1u);

    std::vector<std::uint64_t> result(kRnsWords);
    for (std::size_t j = 0u; j < kRnsWords; ++j) {
      unsigned __int128 reconstructed = 0u;
      for (std::size_t byte = 0u; byte < 4u; ++byte) {
        require(output_bytes[j][byte] <=
                    std::numeric_limits<std::uint32_t>::max(),
                "BAT matrix lane accumulation overflow");
        reconstructed += static_cast<unsigned __int128>(
                             output_bytes[j][byte]) << (8u * byte);
      }
      reconstructed += static_cast<unsigned __int128>(quotient) *
                       vector_g[j];
      require(reconstructed <= std::numeric_limits<std::uint64_t>::max(),
              "BAT reconstructed word overflow");
      result[j] = static_cast<std::uint64_t>(reconstructed);
    }
    return result;
  }

  std::vector<std::uint32_t> multiply(
      const std::vector<std::uint32_t>& left,
      const std::vector<std::uint32_t>& right) const {
    require(left.size() == kRnsWords && right.size() == kRnsWords,
            "multiply input arity mismatch");
    std::vector<std::uint32_t> first(kRnsWords);
    for (std::size_t i = 0u; i < kRnsWords; ++i) {
      const std::uint64_t product =
          static_cast<std::uint64_t>(left[i]) * right[i];
      first[i] = montgomery_reduce(product, moduli[i], inverse_words[i]);
    }
    const std::vector<std::uint64_t> reconstructed = crns_bat(first);
    std::vector<std::uint32_t> result(kRnsWords);
    for (std::size_t i = 0u; i < kRnsWords; ++i)
      result[i] = montgomery_reduce(
          reconstructed[i], moduli[i], inverse_words[i]);
    return result;
  }

  mpz_class decode(const std::vector<std::uint32_t>& input) const {
    require(input.size() == kRnsWords, "decode input arity mismatch");
    mpz_class result(0u);
    for (std::size_t i = 0u; i < kRnsWords; ++i) {
      const std::uint32_t reduced =
          montgomery_reduce(input[i], moduli[i], inverse_words[i]);
      result += mpz_class(reduced) * crt_factors[i];
      result %= total_modulus;
    }
    return result % prime;
  }
};

std::uint64_t next_random(std::uint64_t& state) {
  state ^= state >> 12u;
  state ^= state << 25u;
  state ^= state >> 27u;
  return state * UINT64_C(2685821657736338717);
}

mpz_class random_modulus_value(std::uint64_t& state,
                               const mpz_class& modulus) {
  mpz_class value(0u);
  for (unsigned word = 0u; word < 24u; ++word) {
    value <<= 32u;
    value += static_cast<std::uint32_t>(next_random(state));
  }
  return value % modulus;
}

std::uint32_t extract_bits(const mpz_class& value, std::uint32_t position,
                           std::uint32_t count) {
  mpz_class shifted = value >> position;
  return static_cast<std::uint32_t>(
      mpz_fdiv_ui(shifted.get_mpz_t(), 1u << count));
}

struct WindowResult {
  mpz_class value;
  std::uint32_t operations = 0u;
};

WindowResult fixed_base_window(const DynamicContext& context) {
  const mpz_class exponent = (context.prime - 1u) / 2u;
  require(mpz_sizeinbase(exponent.get_mpz_t(), 2) ==
              kExpectedExponentBits,
          "window exponent width mismatch");
  std::array<std::vector<std::uint32_t>, 1u << kWindowBits> table;
  for (std::size_t index = 0u; index < table.size(); ++index)
    table[index] = context.encode(mpz_class(1u) << index);

  std::int32_t position = static_cast<std::int32_t>(kExpectedExponentBits);
  const std::int32_t leading = position % kWindowBits;
  position -= leading == 0 ? static_cast<std::int32_t>(kWindowBits) : leading;
  std::uint32_t index = extract_bits(
      exponent, static_cast<std::uint32_t>(position), kWindowBits);
  std::vector<std::uint32_t> power = table[index];
  WindowResult result;
  while (position > 0) {
    for (std::uint32_t square = 0u; square < kWindowBits; ++square) {
      power = context.multiply(power, power);
      ++result.operations;
    }
    position -= static_cast<std::int32_t>(kWindowBits);
    index = extract_bits(exponent, static_cast<std::uint32_t>(position),
                         kWindowBits);
    power = context.multiply(power, table[index]);
    ++result.operations;
  }
  require(result.operations == 918u, "window operation count mismatch");
  result.value = context.decode(power);
  return result;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3 || std::string(argv[1]) != "--fixture") {
    std::cerr << "usage: e03d-morph-drnslazy-dynamic-screen "
                 "--fixture e03d-rns-full-corpus-fixture.bin\n";
    return 2;
  }
  try {
    const std::vector<unsigned char> bytes = read_file(argv[2]);
    const std::vector<std::uint32_t> target_indices = {0u, 1080u, 2159u};
    const CorpusView corpus = corpus_targets(bytes, target_indices);
    std::uint64_t digest = UINT64_C(1469598103934665603);
    std::uint64_t random_state = UINT64_C(0x52a7f19de31c6b45);
    std::vector<std::uint64_t> matrix_digests;
    std::uint64_t pair_checks = 0u;
    std::uint64_t full_chain_checks = 0u;
    double setup_seconds = 0.0;
    double pair_seconds = 0.0;
    double chain_seconds = 0.0;
    std::size_t rns_bits = 0u;

    for (std::size_t target = 0u; target < corpus.moduli.size(); ++target) {
      const auto setup_begin = std::chrono::steady_clock::now();
      const DynamicContext context(corpus.moduli[target]);
      setup_seconds += std::chrono::duration<double>(
          std::chrono::steady_clock::now() - setup_begin).count();
      matrix_digests.push_back(context.matrix_digest);
      rns_bits = mpz_sizeinbase(context.total_modulus.get_mpz_t(), 2);
      digest = fnv_mix_mpz(digest, context.prime);
      digest ^= context.matrix_digest;
      digest *= UINT64_C(1099511628211);

      const std::array<mpz_class, 8u> edge = {
          mpz_class(0u), mpz_class(1u), mpz_class(2u), mpz_class(3u),
          context.prime / 2u, context.prime / 2u + 1u,
          context.prime - 2u, context.prime - 1u};
      const auto pair_begin = std::chrono::steady_clock::now();
      for (std::size_t i = 0u; i < edge.size(); ++i) {
        const mpz_class left = edge[i];
        const mpz_class right = edge[edge.size() - 1u - i];
        const mpz_class observed = context.decode(
            context.multiply(context.encode(left), context.encode(right)));
        const mpz_class expected = (left * right) % context.prime;
        require(observed == expected, "edge multiply mismatch");
        digest = fnv_mix_mpz(digest, observed);
        ++pair_checks;
      }
      for (std::uint32_t trial = 0u; trial < 32u; ++trial) {
        const mpz_class left =
            random_modulus_value(random_state, context.prime);
        const mpz_class right =
            random_modulus_value(random_state, context.prime);
        const mpz_class observed = context.decode(
            context.multiply(context.encode(left), context.encode(right)));
        const mpz_class expected = (left * right) % context.prime;
        require(observed == expected, "random multiply mismatch");
        digest = fnv_mix_mpz(digest, observed);
        ++pair_checks;
      }
      pair_seconds += std::chrono::duration<double>(
          std::chrono::steady_clock::now() - pair_begin).count();

      if (target == 0u) {
        const auto chain_begin = std::chrono::steady_clock::now();
        const WindowResult result = fixed_base_window(context);
        chain_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - chain_begin).count();
        mpz_class expected;
        const mpz_class exponent = (context.prime - 1u) / 2u;
        mpz_powm(expected.get_mpz_t(), mpz_class(2u).get_mpz_t(),
                 exponent.get_mpz_t(), context.prime.get_mpz_t());
        require(result.value == expected, "full window chain mismatch");
        require(result.operations == 918u,
                "full window chain operation mismatch");
        digest = fnv_mix_mpz(digest, result.value);
        ++full_chain_checks;
      }
    }

    require(std::adjacent_find(matrix_digests.begin(), matrix_digests.end()) ==
                matrix_digests.end(),
            "target-specific matrices unexpectedly collided");
    const std::size_t bat_matrix_bytes =
        kRnsWords * 4u * (kRnsWords + 1u) * 4u;
    const std::size_t corpus_matrix_bytes =
        bat_matrix_bytes * kExpectedTargets;
    const std::size_t macs_per_modular_multiply = bat_matrix_bytes;
    const std::size_t macs_per_window_chain =
        macs_per_modular_multiply * 918u;

    std::cout << std::fixed << std::setprecision(9)
              << "E03D_MORPH_DRNSLAZY_DYNAMIC_SCREEN status=EXACT_PASS"
              << " corpus_fnv64=" << corpus.corpus_fnv
              << " sampled_targets=" << corpus.moduli.size()
              << " pair_checks=" << pair_checks
              << " full_window_chains=" << full_chain_checks
              << " window_operations=918"
              << " rns_words=" << kRnsWords
              << " rns_precision=" << kRnsPrecision
              << " rns_product_bits=" << rns_bits
              << " target_bits=768"
              << " matrix_bytes_per_target=" << bat_matrix_bytes
              << " matrix_bytes_full_corpus=" << corpus_matrix_bytes
              << " u8_macs_per_modular_multiply="
              << macs_per_modular_multiply
              << " u8_macs_per_window_chain=" << macs_per_window_chain
              << " target_specific_matrix=1"
              << " setup_seconds=" << setup_seconds
              << " pair_seconds=" << pair_seconds
              << " chain_seconds=" << chain_seconds
              << " digest_fnv64=" << digest
              << " mismatches=0 exact_claim=1 cuda_claim=0"
              << " performance_claim=0 miner_e2e_claim=0 promotion=0\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "E03D_MORPH_DRNSLAZY_DYNAMIC_SCREEN FAIL "
              << error.what() << '\n';
    return 1;
  }
}

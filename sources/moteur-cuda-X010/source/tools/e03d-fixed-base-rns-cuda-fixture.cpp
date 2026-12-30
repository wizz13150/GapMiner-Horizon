// SPDX-License-Identifier: GPL-3.0-or-later
// Create-only frozen fixture for the E03d fixed-base RNS CUDA C0 gate.
#define main e03d_fixed_base_rns_host_screen_embedded_main
#include "e03d-fixed-base-rns-shared-screen.cpp"
#undef main

#include <cerrno>
#include <fcntl.h>
#include <io.h>
#include <sys/stat.h>

#include <array>
#include <sstream>

namespace {

constexpr std::uint32_t kFixtureVersion = 1u;
constexpr std::uint32_t kPaddedWords = 64u;
constexpr std::uint32_t kFixtureVectors = 4u;

struct ExtensionVector {
  std::uint32_t id = 0;
  std::uint32_t direction = 0;  // 0=M->N, 1=N->M.
  std::vector<std::uint32_t> input;
  std::uint32_t known_redundant = 0;
  Converted uncorrected;
  Converted final;
  std::uint64_t approximate_quotient = 0;
  std::uint32_t lifted = 0;
  std::uint32_t corrected = 0;
};

struct DerivedMontgomeryInput {
  std::vector<std::uint32_t> q_m;
  std::uint32_t q_known_redundant = 0;
  Converted q_uncorrected;
  std::vector<std::uint32_t> c_n;
  std::uint32_t c_redundant = 0;
};

std::uint64_t approximate_quotient(const std::vector<std::uint32_t>& input,
                                   const Base& base) {
  if (input.size() != base.moduli.size())
    throw std::runtime_error("quotient input arity mismatch");
  unsigned __int128 sum = 0;
  for (std::size_t i = 0; i < input.size(); ++i)
    sum += static_cast<unsigned __int128>(input[i]) *
           base.quotient_weight[i];
  return static_cast<std::uint64_t>(sum >> 64u);
}

ExtensionVector make_extension_vector(
    std::uint32_t id, std::uint32_t direction,
    const std::vector<std::uint32_t>& input,
    std::uint32_t known_redundant, const Conversion& conversion,
    bool apply_exact_correction) {
  ExtensionVector out;
  out.id = id;
  out.direction = direction;
  out.input = input;
  out.known_redundant = known_redundant;
  out.approximate_quotient = approximate_quotient(input, *conversion.in);
  out.uncorrected = conversion.uncorrected(input);
  out.final = out.uncorrected;

  const std::uint32_t stripped_redundant = static_cast<std::uint32_t>(
      (out.uncorrected.redundant + conversion.redundant_modulus -
       conversion.product_redundant) % conversion.redundant_modulus);
  if (out.uncorrected.redundant != known_redundant) {
    if (stripped_redundant != known_redundant)
      throw std::runtime_error("fixture representative is not X or X+product");
    out.lifted = 1u;
  }

  if (apply_exact_correction) {
    Conversion copy = conversion;
    copy.corrections = 0u;
    out.final = copy.exact(input, known_redundant);
    out.corrected = copy.corrections == 1u ? 1u : 0u;
    if (out.corrected != out.lifted)
      throw std::runtime_error("fixture correction/lift mismatch");
  }
  return out;
}

DerivedMontgomeryInput derive_n_input(const Engine& engine,
                                      const Target& target,
                                      const Value& a,
                                      const Value& b) {
  DerivedMontgomeryInput out;
  out.q_m.resize(engine.m.moduli.size());
  for (std::size_t i = 0; i < engine.m.moduli.size(); ++i) {
    const std::uint32_t modulus = engine.m.moduli[i];
    out.q_m[i] = static_cast<std::uint32_t>(
        (static_cast<std::uint64_t>(a.m[i]) * b.m[i] % modulus) *
        target.neg_inverse_m[i] % modulus);
  }
  out.q_uncorrected = engine.m_to_n.uncorrected(out.q_m);
  const mpz_class q_value = reconstruct(out.q_m, engine.m);
  out.q_known_redundant = static_cast<std::uint32_t>(
      mpz_fdiv_ui(q_value.get_mpz_t(), engine.redundant));
  out.c_n.resize(engine.n.moduli.size());
  for (std::size_t j = 0; j < engine.n.moduli.size(); ++j) {
    const std::uint32_t modulus = engine.n.moduli[j];
    const std::uint64_t ab =
        static_cast<std::uint64_t>(a.n[j]) * b.n[j] % modulus;
    const std::uint64_t qp =
        static_cast<std::uint64_t>(out.q_uncorrected.words[j]) *
        target.modulus_n[j] %
        modulus;
    out.c_n[j] = static_cast<std::uint32_t>(
        ((ab + qp) % modulus) * engine.inverse_m_n[j] % modulus);
  }
  const std::uint64_t ab_r =
      static_cast<std::uint64_t>(a.redundant) * b.redundant %
      engine.redundant;
  const std::uint64_t qp_r =
      static_cast<std::uint64_t>(out.q_uncorrected.redundant) *
      target.modulus_redundant % engine.redundant;
  out.c_redundant = static_cast<std::uint32_t>(
      ((ab_r + qp_r) % engine.redundant) *
      engine.inverse_m_redundant % engine.redundant);
  return out;
}

struct SyntheticLift {
  mpz_class a;
  mpz_class b;
  mpz_class modulus;
  std::uint32_t q = 0;
  ExtensionVector vector;
};

SyntheticLift find_montgomery_m_to_n_lift(Engine& engine) {
  const std::uint32_t q = 1u;
  mpz_class base;
  mpz_ui_pow_ui(base.get_mpz_t(), 2u, 768u);
  mpz_class stride;
  mpz_ui_pow_ui(stride.get_mpz_t(), 2u, 760u);
  SyntheticLift out;
  out.q = q;
  bool found = false;
  for (std::uint32_t sample = 0u; sample < 512u && !found; ++sample) {
    mpz_class a = base + stride * sample + (2u * sample + 1u);
    if ((a & 1) == 0)
      ++a;
    const mpz_class b = (engine.m.product - 1) / a;
    const mpz_class remainder = engine.m.product - a * b;
    if (remainder <= 0)
      continue;
    const mpz_class modulus = remainder;
    if (modulus <= 3 || (modulus & 1) == 0 ||
        mpz_sizeinbase(modulus.get_mpz_t(), 2) != 768u ||
        a >= 3 * modulus || b >= 3 * modulus)
      continue;
    try {
      const Target target = engine.target(modulus);
      const Value av = engine.encode(a);
      const Value bv = engine.encode(b);
      std::vector<std::uint32_t> q_m(engine.m.moduli.size());
      for (std::size_t i = 0; i < engine.m.moduli.size(); ++i) {
        const std::uint32_t m = engine.m.moduli[i];
        q_m[i] = static_cast<std::uint32_t>(
            (static_cast<std::uint64_t>(av.m[i]) * bv.m[i] % m) *
            target.neg_inverse_m[i] % m);
      }
      if (q_m != residues(mpz_class(q), engine.m) ||
          a * b + q * modulus != engine.m.product)
        continue;
      out.a = a;
      out.b = b;
      out.modulus = modulus;
      out.vector = make_extension_vector(
          1u, 0u, q_m,
          static_cast<std::uint32_t>(q % engine.redundant),
          engine.m_to_n, false);
      if (out.vector.lifted != 1u)
        throw std::runtime_error("synthetic quotient did not lift");
      found = true;
    } catch (const std::runtime_error&) {
      continue;
    }
  }
  if (!found)
    throw std::runtime_error("bounded 768-bit Montgomery q+M witness search failed");
  return out;
}

struct WorkloadCorrection {
  ExtensionVector vector;
  std::uint32_t candidate_index = 0;
  std::uint32_t row = 0;
  std::uint32_t operation_index = 0;
};

struct WorkloadVectors {
  ExtensionVector canonical_q;
  WorkloadCorrection correction;
};

WorkloadVectors find_workload_vectors(Engine& engine,
                                      const Corpus& corpus) {
  std::uint32_t operation = 0u;
  bool have_canonical = false;
  bool have_correction = false;
  WorkloadVectors out;
  for (std::size_t index = 0; index < corpus.values.size(); ++index) {
    Target target = engine.target(corpus.values[index]);
    Value accumulator = engine.encode((2 * engine.m.product) % target.modulus);
    const Value base = accumulator;
    auto step = [&](const Value& left, const Value& right) {
      const DerivedMontgomeryInput derived =
          derive_n_input(engine, target, left, right);
      if (!have_canonical &&
          derived.q_uncorrected.redundant == derived.q_known_redundant) {
        out.canonical_q = make_extension_vector(
            0u, 0u, derived.q_m, derived.q_known_redundant,
            engine.m_to_n, false);
        if (out.canonical_q.lifted != 0u)
          throw std::runtime_error("canonical workload quotient lifted");
        have_canonical = true;
      }
      const std::uint64_t before = engine.n_to_m.corrections;
      Value result = engine.multiply(target, left, right, false);
      ++operation;
      if (!have_correction && engine.n_to_m.corrections == before + 1u) {
        out.correction.vector = make_extension_vector(
            3u, 1u, derived.c_n, derived.c_redundant,
            engine.n_to_m, true);
        out.correction.candidate_index = static_cast<std::uint32_t>(index);
        out.correction.row = corpus.rows[index];
        out.correction.operation_index = operation;
        if (out.correction.vector.corrected != 1u)
          throw std::runtime_error("captured workload did not correct");
        have_correction = true;
      }
      return result;
    };

    for (int bit = 15; bit >= 0; --bit) {
      accumulator = step(accumulator, accumulator);
      if (have_canonical && have_correction)
        return out;
      if (bit == 0) {
        accumulator = step(accumulator, base);
        if (have_canonical && have_correction)
          return out;
      }
    }
    accumulator = step(accumulator, engine.encode(mpz_class(1)));
    if (have_canonical && have_correction)
      return out;
  }
  throw std::runtime_error("natural canonical quotient/correction pair missing");
}

void append_u16(std::vector<unsigned char>& out, std::uint32_t value) {
  if (value > 0xffffu)
    throw std::runtime_error("fixture u16 overflow");
  out.push_back(static_cast<unsigned char>(value));
  out.push_back(static_cast<unsigned char>(value >> 8u));
}

void append_u32(std::vector<unsigned char>& out, std::uint32_t value) {
  for (unsigned shift = 0; shift < 32u; shift += 8u)
    out.push_back(static_cast<unsigned char>(value >> shift));
}

void append_u64(std::vector<unsigned char>& out, std::uint64_t value) {
  for (unsigned shift = 0; shift < 64u; shift += 8u)
    out.push_back(static_cast<unsigned char>(value >> shift));
}

void append_words(std::vector<unsigned char>& out,
                  const std::vector<std::uint32_t>& words) {
  if (words.size() != kBaseWords)
    throw std::runtime_error("fixture word arity mismatch");
  for (const std::uint32_t value : words)
    append_u16(out, value);
}

void append_conversion(std::vector<unsigned char>& out,
                       const Conversion& conversion) {
  for (const std::uint32_t value : conversion.in->moduli)
    append_u16(out, value);
  for (const std::uint64_t value : conversion.in->quotient_weight)
    append_u64(out, value);
  for (const std::uint32_t value : conversion.matrix)
    append_u16(out, value);
  for (const std::uint32_t value : conversion.matrix_redundant)
    append_u16(out, value);
  for (const std::uint32_t value : conversion.product_out)
    append_u16(out, value);
  append_u16(out, conversion.product_redundant);
}

std::uint64_t fnv_bytes(const std::vector<unsigned char>& bytes) {
  std::uint64_t hash = UINT64_C(1469598103934665603);
  for (const unsigned char byte : bytes) {
    hash ^= byte;
    hash *= UINT64_C(1099511628211);
  }
  return hash;
}

void write_create_only(const char* path,
                       const std::vector<unsigned char>& bytes) {
  const int fd = _open(path, _O_BINARY | _O_WRONLY | _O_CREAT | _O_EXCL,
                       _S_IREAD | _S_IWRITE);
  if (fd < 0)
    throw std::runtime_error("fixture create-only open failed errno=" +
                             std::to_string(errno));
  std::size_t offset = 0;
  try {
    while (offset < bytes.size()) {
      const unsigned chunk = static_cast<unsigned>(std::min<std::size_t>(
          bytes.size() - offset, static_cast<std::size_t>(1u << 20u)));
      const int written = _write(fd, bytes.data() + offset, chunk);
      if (written <= 0)
        throw std::runtime_error("fixture write failed");
      offset += static_cast<std::size_t>(written);
    }
    if (_commit(fd) != 0)
      throw std::runtime_error("fixture commit failed");
    if (_close(fd) != 0)
      throw std::runtime_error("fixture close failed");
  } catch (...) {
    _close(fd);
    throw;
  }
}

}  // namespace

int main(int argc, char** argv) {
  const char* input = argument(argc, argv, "--input");
  const char* output = argument(argc, argv, "--output");
  if (input == nullptr || output == nullptr) {
    std::cerr << "usage: e03d-fixed-base-rns-cuda-fixture --input CRT --output FILE\n";
    return 2;
  }
  try {
    ChineseSet crt(input);
    const mpz_class expected_offset(kExpectedCrtOffset, 10);
    if (mpz_cmp(crt.mpz_offset, expected_offset.get_mpz_t()) != 0)
      throw std::runtime_error("official CRT offset mismatch");
    const std::vector<std::uint32_t> primes =
        generate_first_primes(kPrimeCount);
    const Corpus corpus = unresolved_candidates(crt, primes);

    std::vector<std::uint32_t> descending;
    for (auto it = primes.rbegin(); it != primes.rend(); ++it) {
      if (*it >= 65536u)
        continue;
      descending.push_back(*it);
      if (descending.size() == 2u * kBaseWords + 1u)
        break;
    }
    if (descending.size() != 2u * kBaseWords + 1u)
      throw std::runtime_error("insufficient fixed RNS words");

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
    for (std::size_t j = 0; j < kBaseWords; ++j)
      engine.inverse_m_n[j] = inv_word(static_cast<std::uint32_t>(
          mpz_fdiv_ui(engine.m.product.get_mpz_t(), engine.n.moduli[j])),
          engine.n.moduli[j]);
    engine.inverse_m_redundant = inv_word(static_cast<std::uint32_t>(
        mpz_fdiv_ui(engine.m.product.get_mpz_t(), engine.redundant)),
        engine.redundant);

    const WorkloadVectors workload = find_workload_vectors(engine, corpus);
    std::array<ExtensionVector, kFixtureVectors> vectors;
    vectors[0] = workload.canonical_q;
    const SyntheticLift synthetic = find_montgomery_m_to_n_lift(engine);
    vectors[1] = synthetic.vector;
    vectors[2] = make_extension_vector(
        2u, 1u, residues(mpz_class(1), engine.n), 1u,
        engine.n_to_m, true);
    if (vectors[2].corrected != 1u)
      throw std::runtime_error("unit N-to-M correction missing");
    vectors[3] = workload.correction.vector;

    std::vector<unsigned char> bytes;
    const char magic[8] = {'E','0','3','D','R','N','S','1'};
    bytes.insert(bytes.end(), magic, magic + 8);
    append_u32(bytes, kFixtureVersion);
    append_u32(bytes, static_cast<std::uint32_t>(kBaseWords));
    append_u32(bytes, kPaddedWords);
    append_u32(bytes, kFixtureVectors);
    append_u64(bytes, kExpectedCorpusFnv);
    append_u32(bytes, engine.redundant);
    append_u32(bytes, workload.correction.candidate_index);
    append_u32(bytes, workload.correction.row);
    append_u32(bytes, workload.correction.operation_index);
    append_u32(bytes, synthetic.q);
    std::uint64_t synthetic_hash = UINT64_C(1469598103934665603);
    synthetic_hash = fnv_mix(synthetic_hash, synthetic.a);
    synthetic_hash = fnv_mix(synthetic_hash, synthetic.b);
    synthetic_hash = fnv_mix(synthetic_hash, synthetic.modulus);
    synthetic_hash ^= synthetic.q;
    synthetic_hash *= UINT64_C(1099511628211);
    append_u64(bytes, synthetic_hash);
    append_conversion(bytes, engine.m_to_n);
    append_conversion(bytes, engine.n_to_m);
    for (const ExtensionVector& vector : vectors) {
      append_u32(bytes, vector.id);
      append_u32(bytes, vector.direction);
      append_words(bytes, vector.input);
      append_u16(bytes, vector.known_redundant);
      append_words(bytes, vector.uncorrected.words);
      append_u16(bytes, vector.uncorrected.redundant);
      append_words(bytes, vector.final.words);
      append_u16(bytes, vector.final.redundant);
      append_u64(bytes, vector.approximate_quotient);
      append_u32(bytes, vector.lifted);
      append_u32(bytes, vector.corrected);
    }

    write_create_only(output, bytes);
    std::cout << "E03D_RNS_CUDA_FIXTURE status=PASS"
              << " bytes=" << bytes.size()
              << " fixture_fnv64=" << fnv_bytes(bytes)
              << " vectors=" << vectors.size()
              << " synthetic_q=" << synthetic.q
              << " synthetic_relation_fnv64=" << synthetic_hash
              << " workload_candidate_index="
              << workload.correction.candidate_index
              << " workload_row="
              << (kFirstHazard + workload.correction.row)
              << " workload_operation_index="
              << workload.correction.operation_index
              << " corpus_fnv64=" << kExpectedCorpusFnv
              << " cuda_claim=0 promotion=0\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "E03D_RNS_CUDA_FIXTURE FAIL " << error.what() << '\n';
    return 1;
  }
}

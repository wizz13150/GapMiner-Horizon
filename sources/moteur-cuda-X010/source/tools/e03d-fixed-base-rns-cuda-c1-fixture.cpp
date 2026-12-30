// SPDX-License-Identifier: GPL-3.0-or-later
// Create-only frozen fixture for the E03d fixed-base RNS CUDA C1 gate.
#define main e03d_fixed_base_rns_host_screen_embedded_main
#include "e03d-fixed-base-rns-shared-screen.cpp"
#undef main

#include <array>
#include <cerrno>
#include <fcntl.h>
#include <io.h>
#include <sys/stat.h>

namespace {

constexpr std::uint32_t kC1Version = 1u;
constexpr std::uint32_t kC1EndianTag = 0x01020304u;
constexpr std::uint32_t kC1PaddedWords = 64u;
constexpr std::uint32_t kC1Targets = 8u;
constexpr std::uint32_t kC1Operations = 18u;
constexpr std::uint32_t kC1Exponent = 65537u;
constexpr std::uint32_t kC1TargetBytes = 96u;
constexpr std::uint64_t kC0FixtureFnv = UINT64_C(3489417048724089121);
constexpr const char kC0FixtureSha[] =
    "dd20509f87ad5fb05378c2d7b5ad375809dbe7853430c5c19eeab8ef72578140";
constexpr const char kHostV3Sha[] =
    "579509925acfe6f83a8bcdff173c4b73b5cc7ff5adec6225e6592aefd974bd4e";
constexpr const char kCudaC0Sha[] =
    "9478a277fcb617daa25e2349d3eaa34c0c3f248d77bd5ba292513d288e6a3af6";

struct C1Trace {
  std::uint32_t operation = 0;
  std::uint32_t kind = 0;  // 0=square, 1=multiply base, 2=decode.
  std::uint64_t q_quotient = 0;
  std::uint64_t c_quotient = 0;
  std::uint32_t q_lifted = 0;
  std::uint32_t c_corrected = 0;
  std::vector<std::uint32_t> q_m;
  std::vector<std::uint32_t> q_n;
  std::uint32_t q_redundant = 0;
  std::vector<std::uint32_t> c_n;
  std::uint32_t c_redundant = 0;
  std::vector<std::uint32_t> c_m_uncorrected;
  std::uint32_t c_uncorrected_redundant = 0;
  std::vector<std::uint32_t> c_m_final;
  std::uint32_t c_final_redundant = 0;
  Value next;
};

struct C1TargetRecord {
  std::uint32_t corpus_index = 0;
  std::uint32_t row = 0;
  std::uint32_t hazard = 0;
  std::uint32_t offset = 0;
  std::uint32_t bit_length = 0;
  mpz_class modulus;
  Target target;
  Value mont_two;
  std::array<C1Trace, kC1Operations> trace;
  mpz_class final_gmp;
  mpz_class final_representative;
};

void c1_initialize_engine(Engine& engine,
                          const std::vector<std::uint32_t>& primes) {
  std::vector<std::uint32_t> descending;
  for (auto it = primes.rbegin(); it != primes.rend(); ++it) {
    if (*it >= 65536u)
      continue;
    descending.push_back(*it);
    if (descending.size() == 2u * kBaseWords + 1u)
      break;
  }
  if (descending.size() != 2u * kBaseWords + 1u)
    throw std::runtime_error("C1 insufficient fixed RNS words");
  engine.m = make_base(std::vector<std::uint32_t>(
      descending.begin(), descending.begin() + kBaseWords));
  engine.n = make_base(std::vector<std::uint32_t>(
      descending.begin() + kBaseWords,
      descending.begin() + 2u * kBaseWords));
  engine.redundant = descending.back();
  engine.m_to_n = make_conversion(engine.m, engine.n, engine.redundant);
  engine.n_to_m = make_conversion(engine.n, engine.m, engine.redundant);
  engine.inverse_m_n.resize(kBaseWords);
  for (std::size_t j = 0; j < kBaseWords; ++j) {
    engine.inverse_m_n[j] = inv_word(static_cast<std::uint32_t>(
        mpz_fdiv_ui(engine.m.product.get_mpz_t(), engine.n.moduli[j])),
        engine.n.moduli[j]);
  }
  engine.inverse_m_redundant = inv_word(static_cast<std::uint32_t>(
      mpz_fdiv_ui(engine.m.product.get_mpz_t(), engine.redundant)),
      engine.redundant);
}

std::uint64_t c1_quotient(const std::vector<std::uint32_t>& words,
                          const Base& base) {
  if (words.size() != base.moduli.size())
    throw std::runtime_error("C1 quotient arity mismatch");
  unsigned __int128 sum = 0;
  for (std::size_t i = 0; i < words.size(); ++i)
    sum += static_cast<unsigned __int128>(words[i]) *
           base.quotient_weight[i];
  return static_cast<std::uint64_t>(sum >> 64u);
}

void c1_equal_value(const Value& left, const Value& right,
                    const char* label) {
  if (left.m != right.m || left.n != right.n ||
      left.redundant != right.redundant ||
      left.representative != right.representative)
    throw std::runtime_error(std::string("C1 traced/oracle mismatch: ") + label);
}

C1Trace c1_trace_multiply(Engine& engine, const Target& target,
                          const Value& a, const Value& b,
                          std::uint32_t operation, std::uint32_t kind) {
  if (a.representative < 0 || b.representative < 0 ||
      a.representative >= 3 * target.modulus ||
      b.representative >= 3 * target.modulus)
    throw std::runtime_error("C1 Montgomery input bound mismatch");

  C1Trace trace;
  trace.operation = operation;
  trace.kind = kind;
  trace.q_m.resize(kBaseWords);
  for (std::size_t i = 0; i < kBaseWords; ++i) {
    const std::uint32_t modulus = engine.m.moduli[i];
    trace.q_m[i] = static_cast<std::uint32_t>(
        (static_cast<std::uint64_t>(a.m[i]) * b.m[i] % modulus) *
        target.neg_inverse_m[i] % modulus);
  }
  trace.q_quotient = c1_quotient(trace.q_m, engine.m);
  const Converted q = engine.m_to_n.uncorrected(trace.q_m);
  trace.q_n = q.words;
  trace.q_redundant = q.redundant;

  mpz_class q_value = reconstruct(trace.q_m, engine.m);
  const std::uint32_t canonical_q_redundant = static_cast<std::uint32_t>(
      mpz_fdiv_ui(q_value.get_mpz_t(), engine.redundant));
  if (trace.q_redundant != canonical_q_redundant) {
    q_value += engine.m.product;
    if (trace.q_redundant !=
        mpz_fdiv_ui(q_value.get_mpz_t(), engine.redundant))
      throw std::runtime_error("C1 q representative exceeds q-plus-M");
    trace.q_lifted = 1u;
  }
  for (std::size_t j = 0; j < kBaseWords; ++j) {
    if (trace.q_n[j] != mpz_fdiv_ui(q_value.get_mpz_t(),
                                    engine.n.moduli[j]))
      throw std::runtime_error("C1 q N-base mismatch");
  }

  trace.c_n.resize(kBaseWords);
  for (std::size_t j = 0; j < kBaseWords; ++j) {
    const std::uint32_t modulus = engine.n.moduli[j];
    const std::uint64_t ab =
        static_cast<std::uint64_t>(a.n[j]) * b.n[j] % modulus;
    const std::uint64_t qp =
        static_cast<std::uint64_t>(trace.q_n[j]) *
        target.modulus_n[j] % modulus;
    trace.c_n[j] = static_cast<std::uint32_t>(
        ((ab + qp) % modulus) * engine.inverse_m_n[j] % modulus);
  }
  const std::uint64_t ab_r =
      static_cast<std::uint64_t>(a.redundant) * b.redundant %
      engine.redundant;
  const std::uint64_t qp_r =
      static_cast<std::uint64_t>(trace.q_redundant) *
      target.modulus_redundant % engine.redundant;
  trace.c_redundant = static_cast<std::uint32_t>(
      ((ab_r + qp_r) % engine.redundant) *
      engine.inverse_m_redundant % engine.redundant);

  trace.c_quotient = c1_quotient(trace.c_n, engine.n);
  const Converted c_raw = engine.n_to_m.uncorrected(trace.c_n);
  trace.c_m_uncorrected = c_raw.words;
  trace.c_uncorrected_redundant = c_raw.redundant;
  trace.c_m_final = c_raw.words;
  trace.c_final_redundant = c_raw.redundant;
  if (c_raw.redundant != trace.c_redundant) {
    const std::uint32_t stripped = static_cast<std::uint32_t>(
        (c_raw.redundant + engine.redundant -
         engine.n_to_m.product_redundant) % engine.redundant);
    if (stripped != trace.c_redundant)
      throw std::runtime_error("C1 N-to-M correction exceeds one");
    for (std::size_t i = 0; i < kBaseWords; ++i) {
      trace.c_m_final[i] = static_cast<std::uint32_t>(
          (trace.c_m_final[i] + engine.m.moduli[i] -
           engine.n_to_m.product_out[i]) % engine.m.moduli[i]);
    }
    trace.c_final_redundant = stripped;
    trace.c_corrected = 1u;
  }

  const mpz_class numerator =
      a.representative * b.representative + q_value * target.modulus;
  if (numerator % engine.m.product != 0)
    throw std::runtime_error("C1 Montgomery numerator is not divisible by M");
  const mpz_class representative = numerator / engine.m.product;
  if (representative < 0 || representative >= 3 * target.modulus)
    throw std::runtime_error("C1 Montgomery output bound mismatch");
  for (std::size_t i = 0; i < kBaseWords; ++i) {
    if (trace.c_m_final[i] != mpz_fdiv_ui(
            representative.get_mpz_t(), engine.m.moduli[i]))
      throw std::runtime_error("C1 final M-base mismatch");
    if (trace.c_n[i] != mpz_fdiv_ui(
            representative.get_mpz_t(), engine.n.moduli[i]))
      throw std::runtime_error("C1 final N-base mismatch");
  }
  if (trace.c_redundant !=
      mpz_fdiv_ui(representative.get_mpz_t(), engine.redundant))
    throw std::runtime_error("C1 final redundant mismatch");

  const std::uint64_t lifts_before = engine.lifted_q_representatives;
  const std::uint64_t corrections_before = engine.n_to_m.corrections;
  const Value oracle = engine.multiply(target, a, b, true);
  if (engine.lifted_q_representatives - lifts_before != trace.q_lifted ||
      engine.n_to_m.corrections - corrections_before != trace.c_corrected)
    throw std::runtime_error("C1 branch accounting mismatch");
  const Value traced{trace.c_m_final, trace.c_n, trace.c_redundant,
                     representative};
  c1_equal_value(traced, oracle, "operation");
  trace.next = oracle;
  return trace;
}

void c1_append_u16(std::vector<unsigned char>& out, std::uint32_t value) {
  if (value > 0xffffu)
    throw std::runtime_error("C1 u16 overflow");
  out.push_back(static_cast<unsigned char>(value));
  out.push_back(static_cast<unsigned char>(value >> 8u));
}

void c1_append_u32(std::vector<unsigned char>& out, std::uint32_t value) {
  for (unsigned shift = 0; shift < 32u; shift += 8u)
    out.push_back(static_cast<unsigned char>(value >> shift));
}

void c1_append_u64(std::vector<unsigned char>& out, std::uint64_t value) {
  for (unsigned shift = 0; shift < 64u; shift += 8u)
    out.push_back(static_cast<unsigned char>(value >> shift));
}

void c1_append_words(std::vector<unsigned char>& out,
                     const std::vector<std::uint32_t>& words) {
  if (words.size() != kBaseWords)
    throw std::runtime_error("C1 word arity mismatch");
  for (const std::uint32_t word : words)
    c1_append_u16(out, word);
}

unsigned c1_hex_digit(char value) {
  if (value >= '0' && value <= '9')
    return static_cast<unsigned>(value - '0');
  if (value >= 'a' && value <= 'f')
    return static_cast<unsigned>(value - 'a' + 10);
  throw std::runtime_error("C1 invalid compiled SHA digit");
}

void c1_append_sha(std::vector<unsigned char>& out, const char* hex) {
  if (std::strlen(hex) != 64u)
    throw std::runtime_error("C1 compiled SHA length mismatch");
  for (std::size_t i = 0; i < 64u; i += 2u)
    out.push_back(static_cast<unsigned char>(
        (c1_hex_digit(hex[i]) << 4u) | c1_hex_digit(hex[i + 1u])));
}

void c1_append_mpz_le(std::vector<unsigned char>& out,
                      const mpz_class& value) {
  if (value < 0 || mpz_sizeinbase(value.get_mpz_t(), 2) >
                       kC1TargetBytes * 8u)
    throw std::runtime_error("C1 fixed mpz range mismatch");
  std::array<unsigned char, kC1TargetBytes> bytes{};
  std::size_t count = 0;
  mpz_export(bytes.data(), &count, -1, 1, 0, 0, value.get_mpz_t());
  if (count > bytes.size())
    throw std::runtime_error("C1 fixed mpz export overflow");
  out.insert(out.end(), bytes.begin(), bytes.end());
}

std::uint64_t c1_fnv_bytes(const std::vector<unsigned char>& bytes) {
  std::uint64_t hash = UINT64_C(1469598103934665603);
  for (const unsigned char byte : bytes) {
    hash ^= byte;
    hash *= UINT64_C(1099511628211);
  }
  return hash;
}

void c1_write_create_only(const char* path,
                          const std::vector<unsigned char>& bytes) {
  const int fd = _open(path, _O_BINARY | _O_WRONLY | _O_CREAT | _O_EXCL,
                       _S_IREAD | _S_IWRITE);
  if (fd < 0)
    throw std::runtime_error("C1 create-only open failed errno=" +
                             std::to_string(errno));
  std::size_t offset = 0;
  try {
    while (offset < bytes.size()) {
      const unsigned chunk = static_cast<unsigned>(std::min<std::size_t>(
          bytes.size() - offset, static_cast<std::size_t>(1u << 20u)));
      const int written = _write(fd, bytes.data() + offset, chunk);
      if (written <= 0)
        throw std::runtime_error("C1 fixture write failed");
      offset += static_cast<std::size_t>(written);
    }
    if (_commit(fd) != 0)
      throw std::runtime_error("C1 fixture commit failed");
    if (_close(fd) != 0)
      throw std::runtime_error("C1 fixture close failed");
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
    std::cerr << "usage: e03d-fixed-base-rns-cuda-c1-fixture "
                 "--input CRT --output FILE\n";
    return 2;
  }
  try {
    ChineseSet crt(input);
    const mpz_class expected_offset(kExpectedCrtOffset, 10);
    if (mpz_cmp(crt.mpz_offset, expected_offset.get_mpz_t()) != 0)
      throw std::runtime_error("C1 official CRT offset mismatch");
    const std::vector<std::uint32_t> primes =
        generate_first_primes(kPrimeCount);
    if (primes.back() != 15485863u)
      throw std::runtime_error("C1 one-million-prime universe mismatch");
    const Corpus corpus = unresolved_candidates(crt, primes);

    Engine engine;
    c1_initialize_engine(engine, primes);
    std::array<std::size_t, kC1Targets> selected{};
    selected.fill(std::numeric_limits<std::size_t>::max());
    for (std::size_t index = 0; index < corpus.values.size(); ++index) {
      const std::uint32_t row = corpus.rows[index];
      if (selected[row] == std::numeric_limits<std::size_t>::max())
        selected[row] = index;
    }
    if (std::any_of(selected.begin(), selected.end(),
                    [](std::size_t value) {
                      return value == std::numeric_limits<std::size_t>::max();
                    }))
      throw std::runtime_error("C1 missing hazard target");

    std::array<C1TargetRecord, kC1Targets> records;
    std::uint64_t selected_hash = UINT64_C(1469598103934665603);
    std::uint64_t result_hash = UINT64_C(1469598103934665603);
    const mpz_class row0(kCanonicalRow, 10);
    const mpz_class primorial(kPrimorial, 10);
    for (std::size_t row = 0; row < kC1Targets; ++row) {
      C1TargetRecord& record = records[row];
      record.corpus_index = static_cast<std::uint32_t>(selected[row]);
      record.row = static_cast<std::uint32_t>(row);
      record.hazard = static_cast<std::uint32_t>(kFirstHazard + row);
      record.modulus = corpus.values[selected[row]];
      if (corpus.rows[selected[row]] != row)
        throw std::runtime_error("C1 row selection mismatch");
      const mpz_class delta = record.modulus -
          (row0 + primorial * static_cast<unsigned long>(row));
      if (delta < kScanBegin || delta >= kScanEnd ||
          !mpz_fits_ulong_p(delta.get_mpz_t()))
        throw std::runtime_error("C1 selected offset mismatch");
      record.offset = static_cast<std::uint32_t>(
          mpz_get_ui(delta.get_mpz_t()));
      record.bit_length = static_cast<std::uint32_t>(
          mpz_sizeinbase(record.modulus.get_mpz_t(), 2));
      if (record.bit_length > kC1TargetBytes * 8u ||
          (record.modulus & 1) == 0)
        throw std::runtime_error("C1 selected modulus domain mismatch");
      selected_hash = fnv_mix(selected_hash, record.modulus);
      record.target = engine.target(record.modulus);
      const mpz_class mont_two_value =
          (2 * engine.m.product) % record.modulus;
      record.mont_two = engine.encode(mont_two_value);
      const Value one = engine.encode(mpz_class(1));
      Value accumulator = record.mont_two;
      for (std::uint32_t operation = 0; operation < kC1Operations;
           ++operation) {
        const std::uint32_t kind = operation < 16u ? 0u :
            (operation == 16u ? 1u : 2u);
        const Value& right = kind == 0u ? accumulator :
            (kind == 1u ? record.mont_two : one);
        record.trace[operation] = c1_trace_multiply(
            engine, record.target, accumulator, right, operation, kind);
        accumulator = record.trace[operation].next;
      }
      mpz_powm_ui(record.final_gmp.get_mpz_t(), mpz_class(2).get_mpz_t(),
                  kC1Exponent, record.modulus.get_mpz_t());
      record.final_representative = accumulator.representative;
      if (reconstruct(accumulator.m, engine.m) % record.modulus !=
              record.final_gmp ||
          accumulator.representative % record.modulus != record.final_gmp)
        throw std::runtime_error("C1 final GMP mismatch");
      result_hash = fnv_mix(result_hash, record.final_gmp);
    }
    if (engine.montgomery_multiplications !=
        static_cast<std::uint64_t>(kC1Targets) * kC1Operations)
      throw std::runtime_error("C1 multiplication conservation mismatch");

    std::vector<unsigned char> bytes;
    const char magic[8] = {'E','0','3','D','R','N','C','1'};
    bytes.insert(bytes.end(), magic, magic + 8);
    c1_append_u32(bytes, kC1Version);
    c1_append_u32(bytes, kC1EndianTag);
    c1_append_u32(bytes, static_cast<std::uint32_t>(kBaseWords));
    c1_append_u32(bytes, kC1PaddedWords);
    c1_append_u32(bytes, kC1Targets);
    c1_append_u32(bytes, kC1Operations);
    c1_append_u32(bytes, kC1Exponent);
    c1_append_u32(bytes, static_cast<std::uint32_t>(kFirstHazard));
    c1_append_u32(bytes, kC1TargetBytes);
    c1_append_u64(bytes, kExpectedCorpusFnv);
    c1_append_u64(bytes, selected_hash);
    c1_append_u64(bytes, result_hash);
    c1_append_u64(bytes, engine.montgomery_multiplications);
    c1_append_u64(bytes, engine.n_to_m.corrections);
    c1_append_u64(bytes, engine.lifted_q_representatives);
    c1_append_u64(bytes, kC0FixtureFnv);
    c1_append_sha(bytes, kC0FixtureSha);
    c1_append_sha(bytes, kHostV3Sha);
    c1_append_sha(bytes, kCudaC0Sha);
    c1_append_u32(bytes, engine.redundant);
    for (const std::uint32_t value : engine.inverse_m_n)
      c1_append_u16(bytes, value);
    c1_append_u16(bytes, engine.inverse_m_redundant);

    for (const C1TargetRecord& record : records) {
      c1_append_u32(bytes, record.corpus_index);
      c1_append_u32(bytes, record.row);
      c1_append_u32(bytes, record.hazard);
      c1_append_u32(bytes, record.offset);
      c1_append_u32(bytes, record.bit_length);
      c1_append_u32(bytes, 0u);
      c1_append_mpz_le(bytes, record.modulus);
      c1_append_words(bytes, record.target.neg_inverse_m);
      c1_append_words(bytes, record.target.modulus_n);
      c1_append_u16(bytes, record.target.modulus_redundant);
      c1_append_words(bytes, record.mont_two.m);
      c1_append_words(bytes, record.mont_two.n);
      c1_append_u16(bytes, record.mont_two.redundant);
      c1_append_mpz_le(bytes, record.final_gmp);
      c1_append_mpz_le(bytes, record.final_representative);
      for (const C1Trace& trace : record.trace) {
        c1_append_u32(bytes, trace.operation);
        c1_append_u32(bytes, trace.kind);
        c1_append_u64(bytes, trace.q_quotient);
        c1_append_u64(bytes, trace.c_quotient);
        c1_append_u32(bytes, trace.q_lifted);
        c1_append_u32(bytes, trace.c_corrected);
        c1_append_words(bytes, trace.q_m);
        c1_append_words(bytes, trace.q_n);
        c1_append_u16(bytes, trace.q_redundant);
        c1_append_words(bytes, trace.c_n);
        c1_append_u16(bytes, trace.c_redundant);
        c1_append_words(bytes, trace.c_m_uncorrected);
        c1_append_u16(bytes, trace.c_uncorrected_redundant);
        c1_append_words(bytes, trace.c_m_final);
        c1_append_u16(bytes, trace.c_final_redundant);
      }
    }
    c1_write_create_only(output, bytes);
    std::cout << "E03D_RNS_CUDA_C1_FIXTURE status=PASS"
              << " bytes=" << bytes.size()
              << " fixture_fnv64=" << c1_fnv_bytes(bytes)
              << " targets=" << kC1Targets
              << " operations=" << kC1Operations
              << " montgomery_multiplications="
              << engine.montgomery_multiplications
              << " corrections=" << engine.n_to_m.corrections
              << " q_lifts=" << engine.lifted_q_representatives
              << " corpus_fnv64=" << kExpectedCorpusFnv
              << " selected_fnv64=" << selected_hash
              << " result_fnv64=" << result_hash
              << " cuda_claim=0 performance_claim=0 promotion=0\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "E03D_RNS_CUDA_C1_FIXTURE FAIL " << error.what() << '\n';
    return 1;
  }
}

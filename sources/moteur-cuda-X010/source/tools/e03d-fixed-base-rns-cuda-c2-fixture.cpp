// SPDX-License-Identifier: GPL-3.0-or-later
// Create-only hostile-branch and full-Fermat fixture for CUDA C2.
#include "../src/ChineseSet.h"
#include "../src/utils.h"

#include <gmpxx.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <iomanip>
#include <io.h>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <vector>

// C1 is immutable evidence.  Include its implementation in a private namespace
// so its program entry point is an ordinary namespaced function, while all
// dependency declarations above remain in their original global namespaces.
namespace c2_c1_fixture_support {
#include "e03d-fixed-base-rns-cuda-c1-fixture.cpp"
}
using namespace c2_c1_fixture_support;

namespace {

constexpr std::uint32_t kC2Version = 1u;
constexpr std::uint32_t kC2Targets = 8u;
constexpr std::uint32_t kC2PreludeOperations = 18u;
constexpr std::uint32_t kC2ExponentBits = 767u;
constexpr std::uint32_t kC2FullOperations = 2u * kC2ExponentBits + 1u;
constexpr std::uint32_t kC2HostileCorpusIndex = 660u;
constexpr std::uint32_t kC2HostileRow = 2u;
constexpr std::uint32_t kC2HostileOperation = 10u;  // zero based.
constexpr const char kC1FixtureSha[] =
    "ec697d4a9dbaeb9d32f54340badabf17f33a15f503c44ff16cf965b8f81b1063";
constexpr const char kC1CudaSha[] =
    "b0fcc709c7980cd6f127dbfee679e99e76889564c5783d3496d200d8c2b22a46";

struct C2Digest {
  std::uint64_t first = 0;
  std::uint64_t second = 0;
  std::uint32_t corrected = 0;
  std::uint32_t kind = 0;
};

struct C2Record {
  std::uint32_t corpus_index = 0;
  std::uint32_t row = 0;
  std::uint32_t hazard = 0;
  std::uint32_t offset = 0;
  std::uint32_t bit_length = 0;
  mpz_class modulus;
  mpz_class exponent;
  Target target;
  Value mont_one;
  Value mont_two;
  std::array<C1Trace, kC2PreludeOperations> prelude;
  std::vector<C2Digest> full;
  Value final;
  mpz_class gmp;
};

std::uint64_t c2_rotate_left(std::uint64_t value, unsigned count) {
  return (value << count) | (value >> (64u - count));
}

void c2_mix(std::uint64_t& first, std::uint64_t& second,
            std::uint64_t value) {
  first ^= value + UINT64_C(0x9e3779b97f4a7c15) +
           (first << 6u) + (first >> 2u);
  first *= UINT64_C(1099511628211);
  second ^= value * UINT64_C(0xd6e8feb86659fd93);
  second = c2_rotate_left(second, 27u) * UINT64_C(0x94d049bb133111eb) +
           UINT64_C(0x2545f4914f6cdd1d);
}

C2Digest c2_digest(std::uint32_t target, const C1Trace& trace) {
  C2Digest out;
  out.first = UINT64_C(1469598103934665603);
  out.second = UINT64_C(0x6a09e667f3bcc909);
  out.corrected = trace.c_corrected;
  out.kind = trace.kind;
  c2_mix(out.first, out.second, target);
  c2_mix(out.first, out.second, trace.operation);
  c2_mix(out.first, out.second, trace.kind);
  c2_mix(out.first, out.second, trace.q_quotient);
  c2_mix(out.first, out.second, trace.c_quotient);
  c2_mix(out.first, out.second, trace.c_corrected);
  for (const std::uint32_t value : trace.q_m)
    c2_mix(out.first, out.second, value);
  for (const std::uint32_t value : trace.q_n)
    c2_mix(out.first, out.second, value);
  c2_mix(out.first, out.second, trace.q_redundant);
  for (const std::uint32_t value : trace.c_n)
    c2_mix(out.first, out.second, value);
  c2_mix(out.first, out.second, trace.c_redundant);
  for (const std::uint32_t value : trace.c_m_uncorrected)
    c2_mix(out.first, out.second, value);
  c2_mix(out.first, out.second, trace.c_uncorrected_redundant);
  for (const std::uint32_t value : trace.c_m_final)
    c2_mix(out.first, out.second, value);
  c2_mix(out.first, out.second, trace.c_final_redundant);
  return out;
}

bool c2_bit(const mpz_class& value, std::uint32_t bit) {
  return mpz_tstbit(value.get_mpz_t(), bit) != 0;
}

void c2_append_trace(std::vector<unsigned char>& bytes,
                     const C1Trace& trace) {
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

}  // namespace

int main(int argc, char** argv) {
  const char* input = argument(argc, argv, "--input");
  const char* output = argument(argc, argv, "--output");
  if (input == nullptr || output == nullptr) {
    std::cerr << "usage: e03d-fixed-base-rns-cuda-c2-fixture "
                 "--input CRT --output FILE\n";
    return 2;
  }
  try {
    ChineseSet crt(input);
    const mpz_class expected_offset(kExpectedCrtOffset, 10);
    if (mpz_cmp(crt.mpz_offset, expected_offset.get_mpz_t()) != 0)
      throw std::runtime_error("C2 official CRT offset mismatch");
    const std::vector<std::uint32_t> primes =
        generate_first_primes(kPrimeCount);
    if (primes.back() != 15485863u)
      throw std::runtime_error("C2 prime universe mismatch");
    const Corpus corpus = unresolved_candidates(crt, primes);
    if (corpus.rows[kC2HostileCorpusIndex] != kC2HostileRow)
      throw std::runtime_error("C2 hostile corpus identity mismatch");

    std::array<std::size_t, kC2Targets> selected{};
    selected.fill(std::numeric_limits<std::size_t>::max());
    for (std::size_t index = 0; index < corpus.values.size(); ++index) {
      const std::uint32_t row = corpus.rows[index];
      if (selected[row] == std::numeric_limits<std::size_t>::max())
        selected[row] = index;
    }
    selected[kC2HostileRow] = kC2HostileCorpusIndex;
    if (std::any_of(selected.begin(), selected.end(),
                    [](std::size_t value) {
                      return value == std::numeric_limits<std::size_t>::max();
                    }))
      throw std::runtime_error("C2 missing selected target");

    Engine engine;
    c1_initialize_engine(engine, primes);
    std::array<C2Record, kC2Targets> records;
    std::uint64_t selected_hash = UINT64_C(1469598103934665603);
    std::uint64_t result_hash = UINT64_C(1469598103934665603);
    std::uint64_t prelude_corrections = 0u;
    std::uint64_t full_corrections = 0u;
    std::uint64_t prelude_lifts = 0u;
    std::uint64_t full_lifts = 0u;
    const mpz_class row0(kCanonicalRow, 10);
    const mpz_class primorial(kPrimorial, 10);

    for (std::size_t row = 0; row < kC2Targets; ++row) {
      C2Record& record = records[row];
      record.corpus_index = static_cast<std::uint32_t>(selected[row]);
      record.row = static_cast<std::uint32_t>(row);
      record.hazard = static_cast<std::uint32_t>(kFirstHazard + row);
      record.modulus = corpus.values[selected[row]];
      if (corpus.rows[selected[row]] != row)
        throw std::runtime_error("C2 row selection mismatch");
      const mpz_class delta = record.modulus -
          (row0 + primorial * static_cast<unsigned long>(row));
      if (delta < kScanBegin || delta >= kScanEnd ||
          !mpz_fits_ulong_p(delta.get_mpz_t()))
        throw std::runtime_error("C2 selected offset mismatch");
      record.offset = static_cast<std::uint32_t>(mpz_get_ui(delta.get_mpz_t()));
      record.bit_length = static_cast<std::uint32_t>(
          mpz_sizeinbase(record.modulus.get_mpz_t(), 2));
      if (record.bit_length != 768u || (record.modulus & 1) == 0)
        throw std::runtime_error("C2 selected modulus domain mismatch");
      record.exponent = (record.modulus - 1) / 2;
      if (mpz_sizeinbase(record.exponent.get_mpz_t(), 2) != kC2ExponentBits)
        throw std::runtime_error("C2 exponent width mismatch");
      selected_hash = fnv_mix(selected_hash, record.modulus);
      record.target = engine.target(record.modulus);
      record.mont_one = engine.encode(engine.m.product % record.modulus);
      record.mont_two = engine.encode(
          (2 * engine.m.product) % record.modulus);
      const Value regular_one = engine.encode(mpz_class(1));

      Value accumulator = record.mont_two;
      for (std::uint32_t operation = 0;
           operation < kC2PreludeOperations; ++operation) {
        const std::uint32_t kind = operation < 16u ? 0u :
            (operation == 16u ? 1u : 2u);
        const Value& right = kind == 0u ? accumulator :
            (kind == 1u ? record.mont_two : regular_one);
        record.prelude[operation] = c1_trace_multiply(
            engine, record.target, accumulator, right, operation, kind);
        prelude_corrections += record.prelude[operation].c_corrected;
        prelude_lifts += record.prelude[operation].q_lifted;
        accumulator = record.prelude[operation].next;
      }
      if (row == kC2HostileRow &&
          record.prelude[kC2HostileOperation].c_corrected != 1u)
        throw std::runtime_error("C2 hostile correction did not execute");

      accumulator = record.mont_one;
      record.full.reserve(kC2FullOperations);
      std::uint32_t operation = 0u;
      for (int bit = static_cast<int>(kC2ExponentBits) - 1;
           bit >= 0; --bit) {
        C1Trace square = c1_trace_multiply(
            engine, record.target, accumulator, accumulator, operation, 0u);
        full_corrections += square.c_corrected;
        full_lifts += square.q_lifted;
        record.full.push_back(c2_digest(static_cast<std::uint32_t>(row), square));
        accumulator = square.next;
        ++operation;

        const bool one_bit = c2_bit(record.exponent,
                                    static_cast<std::uint32_t>(bit));
        const Value& multiplier = one_bit ? record.mont_two : record.mont_one;
        C1Trace multiply = c1_trace_multiply(
            engine, record.target, accumulator, multiplier, operation,
            one_bit ? 1u : 3u);
        full_corrections += multiply.c_corrected;
        full_lifts += multiply.q_lifted;
        record.full.push_back(c2_digest(
            static_cast<std::uint32_t>(row), multiply));
        accumulator = multiply.next;
        ++operation;
      }
      C1Trace decode = c1_trace_multiply(
          engine, record.target, accumulator, regular_one, operation, 2u);
      full_corrections += decode.c_corrected;
      full_lifts += decode.q_lifted;
      record.full.push_back(c2_digest(static_cast<std::uint32_t>(row), decode));
      accumulator = decode.next;
      ++operation;
      if (operation != kC2FullOperations ||
          record.full.size() != kC2FullOperations)
        throw std::runtime_error("C2 full operation conservation mismatch");
      record.final = accumulator;
      mpz_powm(record.gmp.get_mpz_t(), mpz_class(2).get_mpz_t(),
               record.exponent.get_mpz_t(), record.modulus.get_mpz_t());
      if (reconstruct(record.final.m, engine.m) % record.modulus != record.gmp ||
          record.final.representative % record.modulus != record.gmp)
        throw std::runtime_error("C2 full Fermat GMP mismatch");
      result_hash = fnv_mix(result_hash, record.gmp);
    }

    const std::uint64_t expected_operations =
        static_cast<std::uint64_t>(kC2Targets) *
        (kC2PreludeOperations + kC2FullOperations);
    if (engine.montgomery_multiplications != expected_operations ||
        prelude_corrections == 0u)
      throw std::runtime_error("C2 total operation/hostile conservation mismatch");

    std::vector<unsigned char> bytes;
    const char magic[8] = {'E','0','3','D','R','N','C','2'};
    bytes.insert(bytes.end(), magic, magic + 8);
    c1_append_u32(bytes, kC2Version);
    c1_append_u32(bytes, kC1EndianTag);
    c1_append_u32(bytes, static_cast<std::uint32_t>(kBaseWords));
    c1_append_u32(bytes, kC1PaddedWords);
    c1_append_u32(bytes, kC2Targets);
    c1_append_u32(bytes, kC2PreludeOperations);
    c1_append_u32(bytes, kC2ExponentBits);
    c1_append_u32(bytes, kC2FullOperations);
    c1_append_u32(bytes, static_cast<std::uint32_t>(kFirstHazard));
    c1_append_u32(bytes, kC1TargetBytes);
    c1_append_u32(bytes, kC2HostileCorpusIndex);
    c1_append_u32(bytes, kC2HostileOperation);
    c1_append_u64(bytes, kExpectedCorpusFnv);
    c1_append_u64(bytes, selected_hash);
    c1_append_u64(bytes, result_hash);
    c1_append_u64(bytes, engine.montgomery_multiplications);
    c1_append_u64(bytes, prelude_corrections);
    c1_append_u64(bytes, full_corrections);
    c1_append_u64(bytes, prelude_lifts);
    c1_append_u64(bytes, full_lifts);
    c1_append_u64(bytes, kC0FixtureFnv);
    c1_append_sha(bytes, kC0FixtureSha);
    c1_append_sha(bytes, kC1FixtureSha);
    c1_append_sha(bytes, kHostV3Sha);
    c1_append_sha(bytes, kC1CudaSha);
    c1_append_u32(bytes, engine.redundant);
    for (const std::uint32_t value : engine.inverse_m_n)
      c1_append_u16(bytes, value);
    c1_append_u16(bytes, engine.inverse_m_redundant);

    for (const C2Record& record : records) {
      c1_append_u32(bytes, record.corpus_index);
      c1_append_u32(bytes, record.row);
      c1_append_u32(bytes, record.hazard);
      c1_append_u32(bytes, record.offset);
      c1_append_u32(bytes, record.bit_length);
      c1_append_u32(bytes, 0u);
      c1_append_mpz_le(bytes, record.modulus);
      c1_append_mpz_le(bytes, record.exponent);
      c1_append_words(bytes, record.target.neg_inverse_m);
      c1_append_words(bytes, record.target.modulus_n);
      c1_append_u16(bytes, record.target.modulus_redundant);
      c1_append_words(bytes, record.mont_one.m);
      c1_append_words(bytes, record.mont_one.n);
      c1_append_u16(bytes, record.mont_one.redundant);
      c1_append_words(bytes, record.mont_two.m);
      c1_append_words(bytes, record.mont_two.n);
      c1_append_u16(bytes, record.mont_two.redundant);
      c1_append_words(bytes, record.final.m);
      c1_append_words(bytes, record.final.n);
      c1_append_u16(bytes, record.final.redundant);
      c1_append_mpz_le(bytes, record.gmp);
      c1_append_mpz_le(bytes, record.final.representative);
      for (const C1Trace& trace : record.prelude)
        c2_append_trace(bytes, trace);
      for (const C2Digest& digest : record.full) {
        c1_append_u64(bytes, digest.first);
        c1_append_u64(bytes, digest.second);
        c1_append_u32(bytes, digest.corrected);
        c1_append_u32(bytes, digest.kind);
      }
    }
    c1_write_create_only(output, bytes);
    std::cout << "E03D_RNS_CUDA_C2_FIXTURE status=PASS"
              << " bytes=" << bytes.size()
              << " fixture_fnv64=" << c1_fnv_bytes(bytes)
              << " targets=" << kC2Targets
              << " prelude_operations=" << kC2PreludeOperations
              << " full_operations=" << kC2FullOperations
              << " montgomery_operations="
              << engine.montgomery_multiplications
              << " prelude_corrections=" << prelude_corrections
              << " full_corrections=" << full_corrections
              << " prelude_q_lifts=" << prelude_lifts
              << " full_q_lifts=" << full_lifts
              << " hostile_target=" << kC2HostileCorpusIndex
              << " hostile_operation=" << kC2HostileOperation
              << " corpus_fnv64=" << kExpectedCorpusFnv
              << " selected_fnv64=" << selected_hash
              << " result_fnv64=" << result_hash
              << " cuda_claim=0 performance_claim=0 promotion=0\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "E03D_RNS_CUDA_C2_FIXTURE FAIL " << error.what() << '\n';
    return 1;
  }
}

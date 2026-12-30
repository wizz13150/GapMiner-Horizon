#include "../src/gpu/GapcoinTrunkPowValidGate.h"
#include "../src/PoWCore/src/PoW.h"

#include <gmp.h>

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using gapminer::gpu::GapcoinTrunkPowValidGate;
using gapminer::gpu::GpuMiningMode;
using gapminer::gpu::GpuPowCandidate;
using gapminer::gpu::GpuWork;
using gapminer::gpu::LittleEndianWords;

const char kPrimorial[] =
    "4537256214929832278320159810864229603125529382310666386381981807541745792186181037160896178046321340395764004807452678699031415026934730229082521540090";
const char kCrtOffset[] =
    "1875887105388069727102807378323960833605233627723301608833057066344822268455813619811410296880504231616067621752626649177623607359432552257732935422260";
const char kCanonicalAdder[] =
    "11075803506771372440142169088481305357296477016242075973487720415334734494835110710201695604147761993233522907674282822244679789148590146531574859310677649";
const char kCanonicalGapStart[] =
    "1376308976837530464587073788665080065994016834650061562069080947091344379564327409220029141560111550986107820068449905776363503071397440163668490040495220843597126580925426309607711984683760046883438410419603573676950032091202305681";
const char kCanonicalGapEnd[] =
    "1376308976837530464587073788665080065994016834650061562069080947091344379564327409220029141560111550986107820068449905776363503071397440163668490040495220843597126580925426309607711984683760046883438410419603573676950032091202318609";
const char kCanonicalRowBase[] =
    "1376308976837530464587073788665080065994016834650061562069080947091344379564327409220029141560111550986107820068449905776363503071397440163668490040495220843597126580925426309607711984683760046883438410419603573676950032091202305810";

const std::uint64_t kTarget = UINT64_C(5881689389564030);
const std::uint64_t kMerit = UINT64_C(6837270315297335);
const std::uint64_t kWinningRow = UINT64_C(2440);
const std::uint64_t kGapLength = UINT64_C(12928);
const std::uint32_t kNonce = 380u;
const std::uint16_t kShift = 512u;

void require(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error(message);
}

void set_decimal(mpz_t value, const char *text, const char *name) {
  if (mpz_set_str(value, text, 10) != 0)
    throw std::runtime_error(std::string("invalid frozen ") + name);
}

LittleEndianWords export_words(mpz_srcptr value) {
  if (mpz_sgn(value) == 0)
    return LittleEndianWords(1u, 0u);
  LittleEndianWords words((mpz_sizeinbase(value, 2) + 31u) / 32u, 0u);
  std::size_t written = 0u;
  mpz_export(words.data(), &written, -1, sizeof(std::uint32_t), 0, 0,
             value);
  words.resize(written);
  return words;
}

}  // namespace

int main() {
  try {
    mpz_t primorial;
    mpz_t offset;
    mpz_t adder;
    mpz_t gap_start;
    mpz_t gap_end;
    mpz_t frozen_row;
    mpz_t shifted;
    mpz_t hash;
    mpz_t row_base;
    mpz_t row;
    mpz_t previous;
    mpz_t next;
    mpz_t delta;
    mpz_inits(primorial, offset, adder, gap_start, gap_end, frozen_row,
              shifted, hash, row_base, row, previous, next, delta,
              nullptr);
    set_decimal(primorial, kPrimorial, "primorial");
    set_decimal(offset, kCrtOffset, "CRT offset");
    set_decimal(adder, kCanonicalAdder, "adder");
    set_decimal(gap_start, kCanonicalGapStart, "gap start");
    set_decimal(gap_end, kCanonicalGapEnd, "gap end");
    set_decimal(frozen_row, kCanonicalRowBase, "winning CRT row");

    mpz_sub(shifted, gap_start, adder);
    require(mpz_divisible_2exp_p(shifted, kShift) != 0,
            "canonical START-adder is not divisible by 2^shift");
    mpz_fdiv_q_2exp(hash, shifted, kShift);
    require(mpz_sizeinbase(hash, 2) == 256u,
            "canonical replay hash is not 256 bits");

    mpz_fdiv_q(row_base, shifted, primorial);
    mpz_add_ui(row_base, row_base, 1u);
    mpz_mul(row_base, row_base, primorial);
    mpz_add(row_base, row_base, offset);
    require(mpz_even_p(row_base) != 0,
            "canonical CRT base is not even");
    mpz_set(row, row_base);
    mpz_addmul_ui(row, primorial, kWinningRow);
    require(mpz_cmp(row, frozen_row) == 0,
            "reconstructed winning CRT row differs from frozen evidence");

    mpz_prevprime(previous, row);
    require(mpz_cmp(previous, gap_start) == 0,
            "prevprime(winning CRT row) differs from canonical gap start");
    mpz_sub(delta, row, gap_start);
    require(mpz_cmp_ui(delta, 129u) == 0,
            "canonical predecessor-to-row distance differs from 129");
    mpz_nextprime(next, gap_start);
    require(mpz_cmp(next, gap_end) == 0,
            "nextprime(canonical gap start) differs from frozen gap end");
    mpz_sub(delta, next, gap_start);
    require(mpz_cmp_ui(delta, kGapLength) == 0,
            "canonical exact gap length differs from 12928");

    const LittleEndianWords hash_words = export_words(hash);
    require(hash_words.size() == 8u,
            "canonical replay hash does not occupy eight words");
    GpuWork work;
    work.generation = 1u;
    work.device_index = 0u;
    work.mode = GpuMiningMode::kGpuCrt;
    work.shift = kShift;
    work.target = kTarget;
    work.nonce = kNonce;
    for (std::size_t i = 0u; i < hash_words.size(); ++i)
      work.header_hash_words_le[i] = hash_words[i];

    GpuPowCandidate candidate;
    candidate.generation = work.generation;
    candidate.device_index = work.device_index;
    candidate.nonce = work.nonce;
    candidate.adder = export_words(adder);
    GapcoinTrunkPowValidGate gate;
    require(gate.pow_valid(work, candidate),
            "production GPU-CRT PoW gate rejected the canonical witness");

    PoW pow(hash, kShift, adder, kTarget, kNonce);
    require(pow.valid(), "direct PoW::valid rejected the canonical witness");
    require(pow.gap_len() == kGapLength,
            "PoW::gap_len differs from frozen exact gap length");
    require(pow.merit() == kMerit,
            "PoW::merit differs from frozen exact encoded merit");

    mpz_clears(delta, next, previous, row, row_base, hash, shifted,
               frozen_row, gap_end, gap_start, adder, offset, primorial,
               nullptr);
    std::cout
        << "canonical-gpu-crt-replay PASS: h2504376 row2440 "
        << "prevprime distance 129, gap 12928, M24.290863774813456, "
        << "production PoW gate accepted\n";
    return EXIT_SUCCESS;
  } catch (const std::exception &exception) {
    std::cerr << "canonical-gpu-crt-replay FAIL: "
              << exception.what() << '\n';
    return EXIT_FAILURE;
  }
}

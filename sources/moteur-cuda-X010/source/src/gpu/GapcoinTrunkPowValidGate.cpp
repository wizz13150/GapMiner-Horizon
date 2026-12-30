#include "GapcoinTrunkPowValidGate.h"

#include "../PoWCore/src/PoW.h"

#include <gmp.h>

namespace gapminer {
namespace gpu {

namespace {

void import_words(mpz_t output, const LittleEndianWords &words) {
  mpz_import(output,
             words.size(),
             -1,
             sizeof(std::uint32_t),
             0,
             0,
             words.data());
}

void import_hash(mpz_t output,
                 const std::array<std::uint32_t, 8> &words) {
  mpz_import(output,
             words.size(),
             -1,
             sizeof(std::uint32_t),
             0,
             0,
             words.data());
}

}  // namespace

bool GapcoinTrunkPowValidGate::pow_valid(
    const GpuWork &work,
    const GpuPowCandidate &candidate) const {
  if (candidate.generation != work.generation ||
      candidate.device_index != work.device_index ||
      candidate.nonce != work.nonce ||
      candidate.adder.empty())
    return false;

  mpz_t hash;
  mpz_t adder;
  mpz_init(hash);
  mpz_init(adder);
  import_hash(hash, work.header_hash_words_le);
  import_words(adder, candidate.adder);

  PoW pow(hash,
          work.shift,
          adder,
          work.target,
          work.nonce);
  /* The existing PoW::valid() remains the sole consensus calculation. */
  const bool accepted = pow.valid();
  mpz_clear(adder);
  mpz_clear(hash);
  return accepted;
}

}  // namespace gpu
}  // namespace gapminer

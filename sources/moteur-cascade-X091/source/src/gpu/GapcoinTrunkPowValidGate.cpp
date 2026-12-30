#include "GapcoinTrunkPowValidGate.h"

#include "../PoWCore/src/PoW.h"
#include "../ResultJournal.h"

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
  /*
   * Scientific discovery is not network eligibility. An explicit search
   * threshold may be lower than network difficulty, and those verified gaps
   * must survive even though this gate still rejects their submission.
   * merit() uses the canonical endpoint/adjacency path, not GPU estimates.
   * These existing event types feed the durable audit and the UI respectively;
   * their common result_id allows consumers to deduplicate the same gap.
   * A journal failure is reported by ResultJournal and never changes accepted.
   */
  if (work.search_target_q48 != 0u &&
      pow.merit() >= work.search_target_q48) {
    const std::string detail = accepted
        ? "scientific_gap_verified;network_eligible"
        : "scientific_gap_verified;below_network_target;not_submitted";
    ResultJournal::instance().record_pow(
        "gpu_gap_discovered", pow, "gpu_pow_gate",
        static_cast<int>(work.device_index), detail);
    ResultJournal::instance().record_pow(
        "gpu_host_validated", pow, "gpu_pow_gate",
        static_cast<int>(work.device_index), detail);
  }
  mpz_clear(adder);
  mpz_clear(hash);
  return accepted;
}

}  // namespace gpu
}  // namespace gapminer

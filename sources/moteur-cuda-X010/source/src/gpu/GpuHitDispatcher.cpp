#include "GpuHitDispatcher.h"

#include "../PoWCore/src/PoW.h"

#include <gmp.h>

#include <stdexcept>

namespace gapminer {
namespace gpu {

namespace {

void import_words(mpz_t output,
                  const LittleEndianWords &words) {
  mpz_import(output,
             words.size(),
             -1,
             sizeof(std::uint32_t),
             0,
             0,
             words.data());
}

void import_hash(
    mpz_t output,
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

GpuHitDispatcher::GpuHitDispatcher(PoWProcessor *processor)
    : processor_(processor) {
  if (processor_ == nullptr)
    throw std::invalid_argument(
        "GpuHitDispatcher requires a PoWProcessor");
}

GpuHitDispatchResult GpuHitDispatcher::dispatch(
    const GpuWork &work,
    const GpuHit &hit) const {
  GpuHitDispatchResult result;
  if (hit.generation != work.generation ||
      hit.device_index != work.device_index ||
      hit.nonce != work.nonce) {
    result.status = GpuHitDispatchStatus::kStaleOrForeign;
    return result;
  }
  if (hit.adder.empty()) {
    result.status = GpuHitDispatchStatus::kMalformed;
    return result;
  }

  mpz_t hash;
  mpz_t adder;
  mpz_init(hash);
  mpz_init(adder);
  import_hash(hash, work.header_hash_words_le);
  import_words(adder, hit.adder);

  PoW pow(hash,
          work.shift,
          adder,
          work.target,
          work.nonce);
  mpz_clear(adder);
  mpz_clear(hash);

  result.reset_requested = processor_->process(&pow);
  result.status = GpuHitDispatchStatus::kDispatched;
  return result;
}

}  // namespace gpu
}  // namespace gapminer

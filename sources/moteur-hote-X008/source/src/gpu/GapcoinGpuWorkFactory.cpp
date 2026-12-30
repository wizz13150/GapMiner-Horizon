#include "GapcoinGpuWorkFactory.h"

#include <gmp.h>

#include <cstddef>
#include <stdexcept>

namespace gapminer {
namespace gpu {

GpuWork make_gpu_work(BlockHeader *header,
                      std::uint64_t generation,
                      std::uint32_t device_index,
                      GpuMiningMode mode,
                      std::uint64_t search_target_q48) {
  if (header == nullptr)
    throw std::invalid_argument("GPU work requires a BlockHeader");
  if (header->shift < 14 || header->shift > MAX_SHIFT)
    throw std::invalid_argument(
        "GPU work shift is outside Gapcoin consensus limits");
  if (header->target == 0)
    throw std::invalid_argument("GPU work target must be non-zero");

  mpz_t hash;
  mpz_init(hash);
  header->get_hash(hash);
  if (mpz_sizeinbase(hash, 2) != 256) {
    mpz_clear(hash);
    throw std::invalid_argument(
        "GPU work requires a canonical 256-bit header hash");
  }

  GpuWork work;
  work.generation = generation;
  work.device_index = device_index;
  work.mode = mode;
  work.shift = header->shift;
  work.target = header->target;
  work.search_target_q48 = search_target_q48;
  work.nonce = header->nonce;
  std::size_t words_written = 0;
  mpz_export(work.header_hash_words_le.data(),
             &words_written,
             -1,
             sizeof(std::uint32_t),
             0,
             0,
             hash);
  mpz_clear(hash);
  if (words_written != work.header_hash_words_le.size())
    throw std::logic_error(
        "256-bit Gapcoin hash did not export to eight words");
  return work;
}

}  // namespace gpu
}  // namespace gapminer

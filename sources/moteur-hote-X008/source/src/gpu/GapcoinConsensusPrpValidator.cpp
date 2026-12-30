#include "GapcoinConsensusPrpValidator.h"

#include <gmp.h>

namespace gapminer {
namespace gpu {

bool GapcoinConsensusPrpValidator::passes_gapcoin_prp_gate(
    const LittleEndianWords &value) const {
  if (value.empty())
    return false;
  mpz_t candidate;
  mpz_init(candidate);
  mpz_import(candidate,
             value.size(),
             -1,
             sizeof(std::uint32_t),
             0,
             0,
             value.data());
  const bool is_probable_prime =
      mpz_cmp_ui(candidate, 2u) >= 0 &&
      mpz_probab_prime_p(candidate, 25) != 0;
  mpz_clear(candidate);
  return is_probable_prime;
}

}  // namespace gpu
}  // namespace gapminer

#include "../src/gpu/cuda/ExactFrontierRowClassifier.h"

#include <gmp.h>

#include <cstdint>
#include <iostream>
#include <stdexcept>

namespace {

bool gmp25(std::uint32_t value) {
  mpz_t candidate;
  mpz_init_set_ui(candidate, value);
  const bool probable = mpz_probab_prime_p(candidate, 25) > 0;
  mpz_clear(candidate);
  return probable;
}

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

}  // namespace

int main() {
  using gapminer::gpu::cuda::classify_exact_frontier_row;

  mpz_t base;
  mpz_t exponent;
  mpz_t modulus;
  mpz_t residue;
  mpz_inits(base, exponent, modulus, residue, nullptr);
  mpz_set_ui(base, 2u);
  mpz_set_ui(exponent, 340u);
  mpz_set_ui(modulus, 341u);
  mpz_powm(residue, base, exponent, modulus);
  require(mpz_cmp_ui(residue, 1u) == 0,
          "341 fixture is not a base-2 Fermat pseudoprime");
  require(!gmp25(341u), "GMP failed to reject composite 341");
  require(gmp25(347u), "GMP failed to accept prime 347");
  mpz_clears(residue, modulus, exponent, base, nullptr);

  std::uint32_t row[1] = {UINT32_C(1)};
  std::uint32_t calls = 0u;
  auto only_pseudoprime = classify_exact_frontier_row(
      row, 1u, 2u, [&](std::uint32_t offset) {
        ++calls;
        return gmp25(offset == 0u ? 341u : 347u);
      });
  require(only_pseudoprime.raw_positive_count == 1u &&
              !only_pseudoprime.exact_nonempty && calls == 1u,
          "all-pseudoprime row was not exact-empty");

  row[0] = UINT32_C(3);
  calls = 0u;
  auto pseudoprime_then_prime = classify_exact_frontier_row(
      row, 1u, 2u, [&](std::uint32_t offset) {
        ++calls;
        return gmp25(offset == 0u ? 341u : 347u);
      });
  require(pseudoprime_then_prime.raw_positive_count == 2u &&
              pseudoprime_then_prime.exact_nonempty && calls == 2u,
          "prime after pseudoprime was lost");

  row[0] = UINT32_C(3);
  calls = 0u;
  auto prime_then_unqueried = classify_exact_frontier_row(
      row, 1u, 2u, [&](std::uint32_t offset) {
        ++calls;
        return offset == 0u;
      });
  require(prime_then_unqueried.raw_positive_count == 2u &&
              prime_then_unqueried.exact_nonempty && calls == 1u,
          "row accounting did not stop only the exact predicate");

  std::cout << "PASS frontier-pseudoprime-row checks=8\n";
  return 0;
}

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <vector>

#include "../src/GapCandidate.h"

namespace {

bool check_row(
    const std::shared_ptr<const GapCandidateStartContext>& context,
    const mpz_t base,
    const mpz_t primorial,
    uint64_t row) {
  GapCandidate candidate(
      7u, 11u, context, row, 1u, 3u, 1.0, 1.0, 1.0);
  candidate.materialize_gap_start();

  mpz_t expected;
  mpz_t multiplier;
  mpz_init_set(expected, base);
  mpz_init(multiplier);
  mpz_import(multiplier, 1u, 1, sizeof(row), 0, 0, &row);
  mpz_addmul(expected, primorial, multiplier);
  const bool equal = mpz_cmp(candidate.mpz_gap_start, expected) == 0;
  if (!equal)
    std::cerr << "lazy CRT start mismatch at row " << row << '\n';
  mpz_clear(multiplier);
  mpz_clear(expected);
  return equal;
}

}  // namespace

int main() {
  mpz_t base;
  mpz_t primorial;
  mpz_init_set_ui(base, 1u);
  mpz_mul_2exp(base, base, 1279u);
  mpz_add_ui(base, base, 0x12345u);
  mpz_init_set_ui(primorial, 1u);
  for (unsigned prime = 3u; prime < 200u; prime += 2u)
    mpz_mul_ui(primorial, primorial, prime);

  std::shared_ptr<const GapCandidateStartContext> context(
      new GapCandidateStartContext(base, primorial));
  const uint64_t rows[] = {
      0u,
      1u,
      17u,
      UINT64_C(0xffffffff),
      UINT64_C(0x100000000),
      UINT64_C(0x100000001),
      UINT64_C(0x7fffffffffffffff),
      UINT64_C(0xffffffffffffffff)};

  bool ok = true;
  for (size_t index = 0;
       index < sizeof(rows) / sizeof(rows[0]); ++index)
    ok = check_row(context, base, primorial, rows[index]) && ok;

  mpz_clear(primorial);
  mpz_clear(base);
  if (!ok)
    return EXIT_FAILURE;
  std::cout << "lazy CRT candidate start: PASS\n";
  return EXIT_SUCCESS;
}

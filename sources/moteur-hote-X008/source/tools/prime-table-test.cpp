#include <cstdlib>
#include <iostream>
#include <stdexcept>

#include "../src/PoWCore/src/PoWProcessor.h"
#include "../src/PoWCore/src/Sieve.h"

namespace {

class NullProcessor : public PoWProcessor {
 public:
  bool process(PoW *) override { return false; }
};

class InspectSieve : public Sieve {
 public:
  InspectSieve(PoWProcessor *processor, uint64_t count)
      : Sieve(processor, count, 64) {}

  const sieve_t *prime_data() const { return primes; }
  sieve_t prime(uint64_t index) const { return primes[index]; }
  sieve_t doubled_prime(uint64_t index) const { return primes2[index]; }
};

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

}  // namespace

int main() {
  try {
    NullProcessor processor;
    InspectSieve small(&processor, 1000);
    mpz_t current;
    mpz_t next;
    mpz_init_set_ui(current, 1);
    mpz_init(next);
    for (uint64_t i = 0; i < 1000; ++i) {
      mpz_nextprime(next, current);
      require(mpz_get_ui(next) == small.prime(i),
              "generated prime differs from GMP");
      require(small.doubled_prime(i) == small.prime(i) * 2,
              "doubled-prime table is inconsistent");
      mpz_set(current, next);
    }
    mpz_clear(next);
    mpz_clear(current);

    InspectSieve large_a(&processor, 512000);
    InspectSieve large_b(&processor, 512000);
    require(large_a.prime_data() == large_b.prime_data(),
            "equal-depth workers did not share the prime table");
    require(large_a.prime(511999) == 7559173,
            "unexpected 512000th prime");

    std::cout << "prime-table tests: PASS\n";
    return EXIT_SUCCESS;
  } catch (const std::exception &error) {
    std::cerr << "prime-table tests: FAIL: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}

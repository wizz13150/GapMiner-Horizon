/**
 * Implementation of Gapcoins Proof of Work calculation unit.
 *
 * Copyright (C)  2014  Jonny Frey  <j0nn9.fr39@gmail.com>
 * 
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 * 
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 * 
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */
#ifndef __STDC_FORMAT_MACROS 
#define __STDC_FORMAT_MACROS 
#endif
#ifndef __STDC_LIMIT_MACROS  
#define __STDC_LIMIT_MACROS  
#endif
#include <stdlib.h>
#include <inttypes.h>
#include <string.h>
#include <math.h>
#include <gmp.h>
#include <mpfr.h>
#include <algorithm>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

#include "Sieve.h"

using namespace std;

struct SievePrimeTable {
  vector<sieve_t> primes;
  vector<sieve_t> primes2;
  long double survival_probability;
};

namespace {

mutex prime_table_mutex;
map<uint64_t, weak_ptr<const SievePrimeTable> > prime_table_cache;

shared_ptr<const SievePrimeTable> build_prime_table(uint64_t count) {
  if (count == 0)
    throw runtime_error("prime table size must be positive");

  shared_ptr<SievePrimeTable> table(new SievePrimeTable());
  table->primes.resize(count);
  table->primes2.resize(count);

  uint64_t limit = 16;
  if (count >= 6) {
    const long double n = static_cast<long double>(count);
    limit = static_cast<uint64_t>(
        n * (log(n) + log(log(n))) + 32.0L);
  }

  for (;;) {
    const uint64_t rounded =
        bound(limit + 1, sizeof(sieve_t) * 8);
    vector<sieve_t> bits(
        static_cast<size_t>(rounded / (sizeof(sieve_t) * 8)), 0);
    set_bit(bits.data(), 0);
    set_bit(bits.data(), 1);

    const uint64_t root =
        static_cast<uint64_t>(sqrt(static_cast<long double>(limit)));
    for (uint64_t value = 3; value <= root; value += 2) {
      if (!is_prime(bits.data(), value))
        continue;
      for (uint64_t composite = value * value;
           composite <= limit; composite += value << 1)
        set_composite(bits.data(), composite);
    }

    uint64_t found = 0;
    table->primes[found] = 2;
    table->primes2[found] = 4;
    ++found;
    for (uint64_t value = 3; value <= limit && found < count;
         value += 2) {
      if (is_prime(bits.data(), value)) {
        table->primes[found] = static_cast<sieve_t>(value);
        table->primes2[found] = static_cast<sieve_t>(value << 1);
        ++found;
      }
    }
    if (found == count)
    {
      table->survival_probability = 1.0L;
      for (uint64_t i = 0; i < count; ++i) {
        table->survival_probability *=
            1.0L - 1.0L /
                static_cast<long double>(table->primes[i]);
      }
      return table;
    }
    limit *= 2;
  }
}

shared_ptr<const SievePrimeTable> acquire_prime_table(uint64_t count) {
  lock_guard<mutex> lock(prime_table_mutex);
  map<uint64_t, weak_ptr<const SievePrimeTable> >::iterator it =
      prime_table_cache.find(count);
  if (it != prime_table_cache.end()) {
    shared_ptr<const SievePrimeTable> existing = it->second.lock();
    if (existing)
      return existing;
  }
  shared_ptr<const SievePrimeTable> created =
      build_prime_table(count);
  prime_table_cache[count] = created;
  return created;
}

}  // namespace

/**
 * create a new Sieve
 */
Sieve::Sieve(PoWProcessor *pprocessor,
             uint64_t n_primes,
             uint64_t sievesize,
             bool allocate_work_buffers) {

  this->pprocessor       = pprocessor;
  this->sievesize        = bound(sievesize, sizeof(sieve_t) * 8);
  this->n_primes         = n_primes;
  this->found_primes     = 0;
  this->n_gaps           = 0;
  this->cur_n_gaps       = 0;
  this->tests            = 0;
  this->cur_tests        = 0;
  this->passed_time      = 1;
  this->cur_found_primes = 0;
  this->cur_passed_time  = 1;
  this->sieve            =
      allocate_work_buffers
          ? (sieve_t *) malloc(this->sievesize / 8)
          : NULL;
  this->primes           = NULL;
  this->primes2          = NULL;
  this->starts           =
      allocate_work_buffers
          ? (sieve_t *) malloc(sizeof(sieve_t) * n_primes)
          : NULL;
  this->utils            = new PoWUtils();
  mpz_init(this->mpz_start);
  mpz_init(this->mpz_e);
  mpz_init(this->mpz_r);
  mpz_init_set_ui64(this->mpz_two, 2);
  init_primes(n_primes);
}


Sieve::~Sieve() {
  
  free(sieve);
  free(starts);

  mpz_clear(mpz_start);
  mpz_clear(mpz_e);
  mpz_clear(mpz_r);
  mpz_clear(mpz_two);

  delete utils;
}

/**
 * sets the PoWProcessor of this
 */
void Sieve::set_pprocessor(PoWProcessor *pprocessor) {
  this->pprocessor = pprocessor;
}

/** 
 * sieve for the given header hash 
 *
 * Sets the pow adder to a prime starting a gap greater than difficulty,
 * if found
 *
 * The Sieve works in two stages, first it checks every odd number
 * if it is divisible by one of the pre-calculated primes.
 * Then it uses the Fermat-test to test the remaining numbers.
 */
void Sieve::run_sieve(PoW *pow, vector<uint8_t> *offset) {

  /* speed measurement */
  uint64_t start_time = PoWUtils::gettime_usec();
  
  mpz_t mpz_offset;
  mpz_init_set_ui64(mpz_offset, 0);

  if (offset != NULL)
    ary_to_mpz(mpz_offset, offset->data(), offset->size());

  /* make sure offset (and later start) is divisible by two */
  if (mpz_get_ui64(mpz_offset) & 0x1)
    mpz_add_ui(mpz_offset, mpz_offset, 1L);

  mpz_t mpz_adder, mpz_tmp;
  mpz_init(mpz_tmp);
  mpz_init(mpz_adder);

  pow->get_hash(mpz_start);
  mpz_mul_2exp(mpz_start, mpz_start, pow->get_shift());
  mpz_add(mpz_start, mpz_start, mpz_offset);

  /* clear the sieve */
  memset(sieve, 0, sievesize / 8);

  /* calculates for each prime, the first index in the sieve
   * which is divisible by that prime */
  calc_muls();

  /* sieve all small primes (skip 2) */
  for (sieve_t i = 4; i < n_primes; i++) {

    /**
     * sieve all odd multiplies of the current prime
     */
    for (sieve_t p = starts[i]; p < sievesize; p += primes2[i])
      set_composite(sieve, p);
  }

  /* make sure min_len is divisible by two */
  sieve_t min_len    = pow->target_size(mpz_start) & ~((sieve_t) 1);
  sieve_t i          = 1;
  sieve_t start      = sievesize + 4;

  sieve_t offset3 = 3 - mpz_tdiv_ui(mpz_start, 3);
  sieve_t offset5 = 5 - mpz_tdiv_ui(mpz_start, 5);
  sieve_t offset7 = 7 - mpz_tdiv_ui(mpz_start, 7);

  // x mod n == 0: no offset, set to 0
  if (offset3 == 3) offset3 = 0;
  if (offset5 == 5) offset5 = 0;
  if (offset7 == 7) offset7 = 0;

  /* find the first prime */
  for (/* declared */; i < sievesize; i += 2) {
    
    if (is_prime(sieve, i)) {
      if((i % 3) == offset3) continue;
      if((i % 5) == offset5) continue;
      if((i % 7) == offset7) continue;

      cur_tests++;
      tests++;
      mpz_add_ui(mpz_tmp, mpz_start, i);

      if (fermat_test(mpz_tmp))
        break;
    }
  }

  start = i;
  i    += min_len;

  /* scan the sieve in steps of size min_len */
  bool finished = false;
  uint64_t n_test = 0;
  uint64_t gap_count = 0;
  while (i < sievesize && !finished) {
    
    /* scan the current gap */
    for (/* declared */; i > start; i -= 2) {

      if (is_prime(sieve, i)) {
        if((i % 3) == offset3) continue;
        if((i % 5) == offset5) continue;
        if((i % 7) == offset7) continue;

        n_test++;
        mpz_add_ui(mpz_tmp, mpz_start, i);
     
        if (fermat_test(mpz_tmp)) {
          start = i;
          i += min_len + 2;
          gap_count++;

          if (i >= sievesize) {
            i = 2;
            finished = true;
          }
        }
      }
    }

    if (!finished) {
      gap_count++;
      mpz_set_ui64(mpz_adder, (uint64_t) start);
      mpz_add(mpz_adder, mpz_adder, mpz_offset);
 
      pow->set_adder(mpz_adder);
 
      if (pow->valid()) {
        if (pprocessor->process(pow))
          i = sievesize;
      }

      i += min_len << 1;
    }
  }

  mpz_clear(mpz_offset);
  mpz_clear(mpz_adder);
  mpz_clear(mpz_tmp);
  passed_time     += PoWUtils::gettime_usec() - start_time;
  cur_passed_time  = (cur_passed_time + 3 * (PoWUtils::gettime_usec() - start_time)) / 4;

  tests += n_test;
  cur_tests = (cur_tests + 3 * n_test) / 4;

  n_gaps += gap_count;
  cur_n_gaps = (cur_n_gaps + 3 * gap_count) / 4;

  /* approximate the number of primes within the sieve */
  double log_start = log(mpz_get_d(mpz_start));
  cur_found_primes = (cur_found_primes + 3 * (sievesize / log_start)) / 4;
  found_primes += sievesize / log_start;

  if (debug && is_sieve_valid(i))
    printf("[DD] sieve check [PASSED]\n");
  else if (debug)
    printf("[EE] sieve check [FAILED]\n");
}

/**
 * returns the average primes per seconds
 */
double Sieve::avg_primes_per_sec() {

  if (passed_time < 10)
    return 0;

  return (((double) found_primes) * 1000000.0L) / 
         ((double) passed_time);
}

/**
 * returns the primes per seconds
 */
double Sieve::primes_per_sec() {

  if (passed_time < 10)
    return 0;

  return (((double) cur_found_primes) * 1000000.0L) / 
         ((double) cur_passed_time);
}


/**
 * return the total number of found primes
 */
uint64_t Sieve::get_found_primes() {
  return found_primes;
}

/**
 * returns the prime gaps per second
 */
double Sieve::gaps_per_second() {

  if (passed_time < 10)
    return 0;

  return (((double)  cur_n_gaps) * 1000000.0L) / 
         ((double) cur_passed_time);
}

/**
 * returns average the prime gaps per second
 */
double Sieve::avg_gaps_per_second() {

  if (passed_time < 10)
    return 0;

  return (((double)  n_gaps) * 1000000.0L) / 
         ((double) passed_time);
}

/**
 * returns the prime tests per second
 */
double Sieve::tests_per_second() {

  if (passed_time < 10)
    return 0;

  return (((double) cur_tests) * 1000000.0L)  / 
         ((double) cur_passed_time);
}

/**
 * returns average the prime tests per second
 */
double Sieve::avg_tests_per_second() {

  if (passed_time < 10)
    return 0;

  return (((double)  tests) * 1000000.0L) / 
         ((double) passed_time);
}


/**
 * Generates the first n primes using the sieve of Eratosthenes
 */
void Sieve::init_primes(uint64_t n) {
  prime_table = acquire_prime_table(n);
  primes = prime_table->primes.data();
  primes2 = prime_table->primes2.data();

  if (debug && are_primes_valid())
    printf("[DD] primes check [PASSED]\n");
  else if (debug)
    printf("[EE] primes check [FAILED]\n");
}

long double Sieve::prime_survival_probability() const {
  return prime_table->survival_probability;
}

/**
 * calculate for every prime the first
 * index in the sieve which is divisible by that prime
 * (and not divisible by two)
 */
void Sieve::calc_muls() {

  for (sieve_t i = 0; i < n_primes; i++) {

    starts[i] = primes[i] - mpz_tdiv_ui(mpz_start, primes[i]);

    if (starts[i] == primes[i])
      starts[i] = 0;

    /* is start index divisible by two 
     * (this check works because mpz_start is divisible by two)
     */
    if ((starts[i] & 1) == 0)
      starts[i] += primes[i];
  }
}

/**
 * Fermat pseudo prime test
 */
inline bool Sieve::fermat_test(mpz_t mpz_p) {

  /* tmp = p - 1 */
  mpz_sub_ui(mpz_e, mpz_p, 1);

  /* res = 2^tmp mod p */
  mpz_powm(mpz_r, mpz_two, mpz_e, mpz_p);

  if (mpz_cmp_ui(mpz_r, 1) == 0)
    return true;

  return false;
}

/**
 * verifies a given gap
 */
bool Sieve::is_gap_valid(uint64_t index, uint64_t length) {
  
  mpz_t mpz_start, mpz_end, mpz_len;
  mpz_init(mpz_len);
  mpz_init(mpz_end);

  mpz_init_set_ui64(mpz_start, index);
  mpz_add(mpz_start, mpz_start, this->mpz_start);
  
  mpz_nextprime(mpz_end, mpz_start);

  mpz_sub(mpz_len, mpz_end, mpz_start);
  
  bool result = !mpz_cmp_ui(mpz_len, length);
  mpz_clear(mpz_start);
  mpz_clear(mpz_end);
  mpz_clear(mpz_len);

  return result;
}

/**
 * verifies that the sieve was sieved correctly
 */
bool Sieve::is_sieve_valid(sieve_t db_break) {

  mpz_t mpz_p;
  mpz_init(mpz_p);

  bool result = true;

  /* run primality test for all remaining prime candidates */
  for (sieve_t i = 1; i < db_break && i < sievesize && result; i += 2) {
    
    mpz_add_ui(mpz_p, mpz_start, i);

    /* is_prime(sieve, i) <=> miller_rabin_test(start + i) */
    result = !(is_prime(sieve, i) xor (mpz_probab_prime_p(mpz_p, 25) > 0));
  }

  mpz_clear(mpz_p);
  return result;
}

/**
 * verify the first n primes
 */
bool Sieve::are_primes_valid() {

  mpz_t mpz_p, mpz_next;
  mpz_init_set_ui64(mpz_next, 0);
  mpz_init_set_ui64(mpz_p, 2);
  
  bool result = primes[0] == 2 && primes2[0] == (2 << 1);

  for (sieve_t i = 1; i < n_primes && result; i++) {
    
    mpz_nextprime(mpz_next, mpz_p);
    result = mpz_get_ui64(mpz_next) == primes[i] && 
             (mpz_get_ui64(mpz_next) << 1) == primes2[i];

    if (!result)
      printf("[EE] primes[%" PRISIEVE "] = %" PRISIEVE
             ", primes[%" PRISIEVE "] = %" PRISIEVE ", next: %" PRIu64 "\n",
             i - 1, primes[i - 1], i, primes[i], mpz_get_ui64(mpz_next));

    mpz_set(mpz_p, mpz_next);
  }

  mpz_clear(mpz_next);
  mpz_clear(mpz_p);

  return result;
}

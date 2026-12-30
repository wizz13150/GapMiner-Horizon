/**
 * Implementation of a storage class of a chinese reminder theorem resut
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
#include <stdlib.h>
#include <stdio.h>
#include <algorithm>
#include <cerrno>
#include <iostream>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string.h>
#include <string>
#include <unistd.h>
#include <time.h>
#include <math.h>
#include "ChineseSet.h"
#include "utils.h"

using namespace std;

namespace {

string trim_crt_field(const string &value) {
  const string whitespace = " \t\r\n";
  const size_t first = value.find_first_not_of(whitespace);
  if (first == string::npos)
    return string();
  const size_t last = value.find_last_not_of(whitespace);
  return value.substr(first, last - first + 1);
}

string read_crt_value(ifstream &file, const char *expected_key) {
  string line;
  if (!getline(file, line))
    throw runtime_error(string("missing CRT field: ") + expected_key);

  const size_t separator = line.find(':');
  if (separator == string::npos ||
      trim_crt_field(line.substr(0, separator)) != expected_key) {
    throw runtime_error(string("invalid CRT field, expected: ") + expected_key);
  }
  return trim_crt_field(line.substr(separator + 1));
}

uint64_t parse_crt_uint(const string &value, const char *field) {
  if (value.empty() || value[0] == '-')
    throw runtime_error(string("invalid CRT integer: ") + field);

  char *end = NULL;
  errno = 0;
  const unsigned long long parsed = strtoull(value.c_str(), &end, 10);
  if (errno != 0 || end == value.c_str() || *end != '\0')
    throw runtime_error(string("invalid CRT integer: ") + field);
  return static_cast<uint64_t>(parsed);
}

bool is_extra_prime(sieve_t value) {
  if (value < 2)
    return false;
  for (sieve_t divisor = 2; divisor <= value / divisor; ++divisor)
    if (value % divisor == 0)
      return false;
  return true;
}

}  // namespace

/* creats a new ChineseSet */
ChineseSet::ChineseSet(sieve_t n_primes, 
                       sieve_t size, 
                       sieve_t n_candidates, 
                       const char *offset) {

  log_str("creating ChineseSet with" + itoa(n_primes) + " primes", LOG_D);
  mpz_init_set_str(mpz_offset, offset, 0);
  mpz_init_set_ui(mpz_primorial, 1);

  this->n_primes     = n_primes;
  this->size         = size;
  this->n_candidates = n_candidates;
  
  init();
}

/* creats a new ChineseSet */
ChineseSet::ChineseSet(sieve_t n_primes, 
                       sieve_t size, 
                       sieve_t n_candidates, 
                       mpz_t mpz_offset) {

  log_str("creating ChineseSet with" + itoa(n_primes) + " primes", LOG_D);
  mpz_init_set(this->mpz_offset, mpz_offset);
  mpz_init_set_ui(mpz_primorial, 1);

  this->n_primes     = n_primes;
  this->size         = size;
  this->n_candidates = n_candidates;

  init();
}

/* creats a new ChineseSet */
ChineseSet::ChineseSet(const char *fname) {
  
  log_str("creating ChineseSet from file: " + fname, LOG_D);
  ifstream file(fname, ios::in | ios::binary);
  if (!file)
    throw runtime_error(string("cannot open CRT file: ") + fname);

  string header;
  if (!getline(file, header) ||
      trim_crt_field(header) != "|== ChineseSet ==|") {
    throw runtime_error(string("invalid CRT header: ") + fname);
  }

  const uint64_t parsed_primes =
      parse_crt_uint(read_crt_value(file, "n_primes"), "n_primes");
  const uint64_t parsed_size =
      parse_crt_uint(read_crt_value(file, "size"), "size");
  const uint64_t parsed_candidates =
      parse_crt_uint(read_crt_value(file, "n_candidates"), "n_candidates");
  const string offset = read_crt_value(file, "offset");

  if (parsed_primes == 0 || parsed_primes > 1000 ||
      parsed_size == 0 ||
      parsed_size > numeric_limits<sieve_t>::max() ||
      parsed_candidates > parsed_size ||
      parsed_candidates > numeric_limits<sieve_t>::max()) {
    throw runtime_error(string("CRT values out of range: ") + fname);
  }

  this->n_primes = static_cast<sieve_t>(parsed_primes);
  this->size = static_cast<sieve_t>(parsed_size);
  this->n_candidates = static_cast<sieve_t>(parsed_candidates);

  /* Legacy four-field files remain unchanged. A fifth field is an explicit,
   * strictly validated factor extension; never infer a skipped prefix prime. */
  string optional_line;
  if (getline(file, optional_line) && !trim_crt_field(optional_line).empty()) {
    const size_t colon = optional_line.find(':');
    if (colon == string::npos ||
        trim_crt_field(optional_line.substr(0, colon)) != "extra_primes")
      throw runtime_error(string("invalid CRT extra factors: ") + fname);
    const string list = trim_crt_field(optional_line.substr(colon + 1));
    if (list.empty())
      throw runtime_error(string("empty CRT extra factors: ") + fname);
    istringstream values(list);
    string token;
    while (getline(values, token, ',')) {
      if (extra_primes.size() >= 16)
        throw runtime_error("too many CRT extra prime factors");
      const uint64_t parsed =
          parse_crt_uint(trim_crt_field(token), "extra_primes");
      if (parsed > numeric_limits<sieve_t>::max())
        throw runtime_error("CRT extra prime exceeds sieve type");
      const sieve_t factor = static_cast<sieve_t>(parsed);
      if (!is_extra_prime(factor))
        throw runtime_error("CRT extra factor is not prime");
      for (sieve_t i = 0; i < n_primes; ++i)
        if (first_primes[i] == factor)
          throw runtime_error("CRT extra factor repeats prefix prime");
      if (find(extra_primes.begin(), extra_primes.end(), factor) !=
          extra_primes.end())
        throw runtime_error("CRT extra factor is repeated");
      extra_primes.push_back(factor);
    }
    if (list[list.size() - 1] == ',')
      throw runtime_error("CRT extra factor list has trailing comma");
    while (getline(file, optional_line))
      if (!trim_crt_field(optional_line).empty())
        throw runtime_error("unexpected CRT trailing field");
  }

  mpz_init(mpz_offset);
  mpz_init_set_ui(mpz_primorial, 1);
  if (offset.empty() || offset[0] == '-' ||
      mpz_set_str(mpz_offset, offset.c_str(), 10) != 0) {
    mpz_clear(mpz_offset);
    mpz_clear(mpz_primorial);
    throw runtime_error(string("invalid CRT offset: ") + fname);
  }

  init();
}

/* init this */
void ChineseSet::init() {

  /* generate the primorial */
  for (sieve_t i = 0; i < n_primes; i++)
    mpz_mul_ui(mpz_primorial, mpz_primorial, first_primes[i]);
  for (sieve_t factor : extra_primes)
    mpz_mul_ui(mpz_primorial, mpz_primorial, factor);

  this->max_merit = size / (mpz_log(mpz_primorial) + log(2) * (256 + 20));
  this->byte_size = bound(size, sizeof(sieve_t) * 8) / 8;
  this->bit_size  = mpz_sizeinbase(mpz_primorial, 2);

  sieve = (sieve_t *) malloc(byte_size);

  /*
   * For a uniformly distributed residue modulo each distinct prime, a
   * position survives with probability product(1 - 1/p). This is the exact
   * expectation that the former 10,000-run Monte Carlo approximated.
   */
  long double survival_probability = 1.0L;
  for (sieve_t i = 0; i < n_primes; ++i) {
    survival_probability *=
        (1.0L - 1.0L / static_cast<long double>(first_primes[i]));
  }
  for (sieve_t factor : extra_primes)
    survival_probability *=
        (1.0L - 1.0L / static_cast<long double>(factor));
  this->avg_candidates = static_cast<double>(
      static_cast<long double>(size) * survival_probability);
  memset(this->sieve, 0, byte_size);

  /* make offset divisible by two */
  if (mpz_get_ui(mpz_offset) & 1)
    mpz_sub_ui(mpz_offset, mpz_offset, 1);

  /* sieve all small primes */
  for (sieve_t i = 0; i < n_primes; i++) {

    /* calculates for each prime, the first index in the sieve
     * which is divisible by that prime */
    sieve_t start = first_primes[i] - mpz_tdiv_ui(mpz_offset, first_primes[i]);

    if (start == first_primes[i])
      start = 0;

    /**
     * sieve all odd multiplies of the current prime
     */
    for (sieve_t p = start; p < size; p += first_primes[i])
      set_composite(sieve, p);
  }
  for (sieve_t factor : extra_primes) {
    sieve_t start = factor - mpz_tdiv_ui(mpz_offset, factor);
    if (start == factor)
      start = 0;
    for (sieve_t p = start; p < size; p += factor)
      set_composite(sieve, p);
  }

  /* check the candidates */
  sieve_t n = 0;
  for (sieve_t i = 0; i < size; i++)
    if (is_prime(sieve, i))
      n++;

  if (n != n_candidates) {
    cout << "[WW] ChineseSet candidate count corrected for "
         << n_primes << " primes";
    cout << endl << "     n_candidates: " << n_candidates;
    cout << endl << "     n:            " << n;
    cout << endl << "     sievesize:    " << size << endl;
    n_candidates = n;
  }
}

/* saves this to a file */
void ChineseSet::save(const char *fname) {

  log_str("saving ChineseSet to file: " + fname, LOG_D);
  FILE *file = fopen(fname, "w");
  fprintf(file, "|== ChineseSet ==|\n");
  save(file);
  fclose(file);
}

/* saves this to a file */
void ChineseSet::save(FILE *file) {

  log_str("saving ChineseSet to file", LOG_D);
  fprintf(file, "n_primes:     %" PRISIEVE "\n", n_primes);
  fprintf(file, "size:         %" PRISIEVE "\n", size);
  fprintf(file, "n_candidates: %" PRISIEVE "\n", n_candidates);
  fprintf(file, "offset:       ");
  mpz_out_str(file, 10, mpz_offset);
  if (!extra_primes.empty()) {
    fprintf(file, "\nextra_primes: ");
    for (size_t i = 0; i < extra_primes.size(); ++i)
      fprintf(file, "%s%" PRISIEVE, i == 0 ? "" : ",", extra_primes[i]);
  }
}

ChineseSet::~ChineseSet() {

  log_str("deleting ChineseSet", LOG_D);
  free(sieve);
  mpz_clear(mpz_offset);
  mpz_clear(mpz_primorial);
}

/* returns the theoreticaly speed increas factor for a given merit */
double ChineseSet::get_speed_factor(double merit) { 
    
  if (merit > max_merit)
    merit = max_merit;

  return exp((1.0 - (n_candidates / avg_candidates)) * merit);
}

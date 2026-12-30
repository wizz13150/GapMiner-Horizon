// SPDX-License-Identifier: GPL-3.0-or-later
#include <gmp.h>
#include <openssl/bn.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

struct GmpValue {
  mpz_t value;
  GmpValue() { mpz_init(value); }
  ~GmpValue() { mpz_clear(value); }
  GmpValue(const GmpValue&) = delete;
  GmpValue& operator=(const GmpValue&) = delete;
};

struct OpenSslValue {
  BIGNUM* value;
  OpenSslValue() : value(BN_new()) {
    if (value == NULL)
      throw std::bad_alloc();
  }
  ~OpenSslValue() { BN_free(value); }
  OpenSslValue(const OpenSslValue&) = delete;
  OpenSslValue& operator=(const OpenSslValue&) = delete;
};

template <typename Function>
double median_seconds(unsigned repetitions, Function function) {
  std::vector<double> samples;
  for (unsigned i = 0; i < repetitions; ++i) {
    const std::chrono::steady_clock::time_point begin =
        std::chrono::steady_clock::now();
    function();
    const std::chrono::steady_clock::time_point end =
        std::chrono::steady_clock::now();
    samples.push_back(
        std::chrono::duration<double>(end - begin).count());
  }
  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2];
}

void mpz_to_bn(const mpz_t input, BIGNUM* output,
               std::vector<unsigned char>* scratch) {
  const std::size_t bytes = (mpz_sizeinbase(input, 2) + 7u) / 8u;
  scratch->assign(bytes, 0);
  std::size_t written = 0;
  mpz_export(scratch->data(), &written, -1, 1, 0, 0, input);
  if (BN_lebin2bn(
          scratch->data(), static_cast<int>(written), output) == NULL)
    throw std::runtime_error("BN_lebin2bn failed");
}

void verify_equal(const std::vector<GmpValue>& expected,
                  const std::vector<OpenSslValue>& actual,
                  std::vector<unsigned char>* scratch) {
  GmpValue imported;
  for (std::size_t i = 0; i < expected.size(); ++i) {
    const int bytes = BN_num_bytes(actual[i].value);
    scratch->assign(static_cast<std::size_t>(bytes), 0);
    if (BN_bn2lebinpad(
            actual[i].value, scratch->data(), bytes) != bytes)
      throw std::runtime_error("BN_bn2lebinpad failed");
    mpz_import(imported.value, scratch->size(), -1, 1, 0, 0,
               scratch->data());
    if (mpz_cmp(imported.value, expected[i].value) != 0)
      throw std::runtime_error("Fermat backend result mismatch");
  }
}

}  // namespace

int main(int argc, char** argv) {
  const unsigned bits =
      argc > 1 ? static_cast<unsigned>(std::strtoul(argv[1], NULL, 10))
               : 768u;
  const unsigned tests =
      argc > 2 ? static_cast<unsigned>(std::strtoul(argv[2], NULL, 10))
               : 2048u;
  const unsigned repetitions =
      argc > 3 ? static_cast<unsigned>(std::strtoul(argv[3], NULL, 10))
               : 5u;
  const unsigned lanes = 16u;
  if (bits < 128u || tests < lanes || repetitions < 3u) {
    std::cerr << "usage: fermat-kernel-bench [bits tests repetitions]\n";
    return 2;
  }

  std::vector<GmpValue> modulus(lanes);
  std::vector<GmpValue> exponent(lanes);
  std::vector<GmpValue> gmp_result(lanes);
  std::vector<OpenSslValue> bn_modulus(lanes);
  std::vector<OpenSslValue> bn_exponent(lanes);
  std::vector<OpenSslValue> bn_result(lanes);
  std::vector<unsigned char> scratch;

  for (unsigned i = 0; i < lanes; ++i) {
    mpz_set_ui(modulus[i].value, 0);
    mpz_setbit(modulus[i].value, bits - 1u);
    mpz_add_ui(
        modulus[i].value, modulus[i].value,
        static_cast<unsigned long>(0x10001u + 2u * i));
    mpz_set(exponent[i].value, modulus[i].value);
    mpz_sub_ui(exponent[i].value, exponent[i].value, 1u);
    mpz_to_bn(modulus[i].value, bn_modulus[i].value, &scratch);
    mpz_to_bn(exponent[i].value, bn_exponent[i].value, &scratch);
  }

  mpz_t base;
  mpz_init_set_ui(base, 2u);
  BIGNUM* bn_base = BN_new();
  BN_set_word(bn_base, 2u);
  BN_CTX* context = BN_CTX_new();
  if (bn_base == NULL || context == NULL)
    throw std::bad_alloc();

  const unsigned rounds = (tests + lanes - 1u) / lanes;
  const double gmp_seconds = median_seconds(repetitions, [&]() {
    for (unsigned round = 0; round < rounds; ++round)
      for (unsigned i = 0; i < lanes; ++i)
        mpz_powm(gmp_result[i].value, base, exponent[i].value,
                 modulus[i].value);
  });

  const double openssl_seconds = median_seconds(repetitions, [&]() {
    for (unsigned round = 0; round < rounds; ++round)
      for (unsigned i = 0; i < lanes; ++i)
        if (BN_mod_exp_mont(
                bn_result[i].value, bn_base, bn_exponent[i].value,
                bn_modulus[i].value, context, NULL) != 1)
          throw std::runtime_error("BN_mod_exp_mont failed");
  });
  verify_equal(gmp_result, bn_result, &scratch);

  const double openssl_word_seconds = median_seconds(
      repetitions, [&]() {
        for (unsigned round = 0; round < rounds; ++round)
          for (unsigned i = 0; i < lanes; ++i)
            if (BN_mod_exp_mont_word(
                    bn_result[i].value, 2u,
                    bn_exponent[i].value,
                    bn_modulus[i].value, context, NULL) != 1)
              throw std::runtime_error(
                  "BN_mod_exp_mont_word failed");
      });
  verify_equal(gmp_result, bn_result, &scratch);

  const double openssl_x2_seconds = median_seconds(repetitions, [&]() {
    for (unsigned round = 0; round < rounds; ++round) {
      for (unsigned i = 0; i < lanes; i += 2u) {
        if (BN_mod_exp_mont_consttime_x2(
                bn_result[i].value, bn_base, bn_exponent[i].value,
                bn_modulus[i].value, NULL,
                bn_result[i + 1u].value, bn_base,
                bn_exponent[i + 1u].value,
                bn_modulus[i + 1u].value, NULL,
                context) != 1)
          throw std::runtime_error(
              "BN_mod_exp_mont_consttime_x2 failed");
      }
    }
  });
  verify_equal(gmp_result, bn_result, &scratch);

  std::cout << std::fixed << std::setprecision(1)
            << "bits=" << bits
            << " tests=" << rounds * lanes
            << " gmp_tests_s=" << rounds * lanes / gmp_seconds
            << " openssl_tests_s="
            << rounds * lanes / openssl_seconds
            << " openssl_word_tests_s="
            << rounds * lanes / openssl_word_seconds
            << " openssl_x2_tests_s="
            << rounds * lanes / openssl_x2_seconds
            << " openssl_vs_gmp="
            << gmp_seconds / openssl_seconds
            << " openssl_word_vs_gmp="
            << gmp_seconds / openssl_word_seconds
            << " openssl_x2_vs_gmp="
            << gmp_seconds / openssl_x2_seconds
            << " exact=PASS"
            << '\n';

  BN_CTX_free(context);
  BN_free(bn_base);
  mpz_clear(base);
  return 0;
}

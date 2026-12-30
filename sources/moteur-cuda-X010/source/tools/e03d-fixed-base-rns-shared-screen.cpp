// SPDX-License-Identifier: GPL-3.0-or-later
// Exact host falsifier for a tier-shared, variable-modulus RNS Montgomery core.
#include "../src/ChineseSet.h"
#include "../src/utils.h"

#include <gmpxx.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr std::uint32_t kCrtPrimeCount = 74u;
constexpr std::uint32_t kPrimeCount = 1000000u;
constexpr std::uint32_t kScanBegin = 1u;
constexpr std::uint32_t kScanEnd = 11128u;
constexpr std::uint32_t kRows = 8u;
constexpr std::uint64_t kFirstHazard = UINT64_C(2440);
constexpr std::size_t kBaseWords = 50u;
constexpr std::size_t kExpectedRanks = 749u;
constexpr std::size_t kExpectedUnresolved = 2160u;
constexpr std::uint64_t kExpectedCorpusFnv = UINT64_C(14499467398653917612);

const char kPrimorial[] =
    "4537256214929832278320159810864229603125529382310666386381981807541745792186181037160896178046321340395764004807452678699031415026934730229082521540090";
const char kCanonicalRow[] =
    "1376308976837530464587073788665080065994016834650061562069080947091344379564327409220029141560111550986107820068449905776363503071397440163668490040495220843597126580925426309607711984683760046883438410419603573676950032091202305810";
const char kExpectedCrtOffset[] =
    "1875887105388069727102807378323960833605233627723301608833057066344822268455813619811410296880504231616067621752626649177623607359432552257732935422260";

const char* argument(int argc, char** argv, const char* name) {
  for (int i = 1; i + 1 < argc; ++i)
    if (std::strcmp(argv[i], name) == 0)
      return argv[i + 1];
  return nullptr;
}

std::vector<std::uint32_t> generate_first_primes(std::uint32_t count) {
  const double n = static_cast<double>(count);
  std::uint32_t limit = static_cast<std::uint32_t>(
      n * (std::log(n) + std::log(std::log(n))) + 128.0);
  for (;;) {
    std::vector<unsigned char> composite(
        static_cast<std::size_t>(limit) + 1u, 0u);
    for (std::uint32_t p = 2u;
         static_cast<std::uint64_t>(p) * p <= limit; ++p) {
      if (composite[p])
        continue;
      for (std::uint64_t v = static_cast<std::uint64_t>(p) * p;
           v <= limit; v += p)
        composite[static_cast<std::size_t>(v)] = 1u;
    }
    std::vector<std::uint32_t> out;
    out.reserve(count);
    for (std::uint32_t v = 2u; v <= limit && out.size() < count; ++v)
      if (!composite[v])
        out.push_back(v);
    if (out.size() == count)
      return out;
    if (limit > std::numeric_limits<std::uint32_t>::max() / 2u)
      throw std::runtime_error("prime sieve overflow");
    limit *= 2u;
  }
}

std::uint32_t inv_word(std::uint32_t a, std::uint32_t modulus) {
  std::int64_t t = 0, next_t = 1;
  std::int64_t r = modulus, next_r = a;
  while (next_r != 0) {
    const std::int64_t q = r / next_r;
    const std::int64_t old_t = t;
    t = next_t;
    next_t = old_t - q * next_t;
    const std::int64_t old_r = r;
    r = next_r;
    next_r = old_r - q * next_r;
  }
  if (r != 1)
    throw std::runtime_error("non-invertible RNS word");
  t %= static_cast<std::int64_t>(modulus);
  if (t < 0)
    t += modulus;
  return static_cast<std::uint32_t>(t);
}

std::vector<std::uint32_t> sparse_ranks(
    const ChineseSet& crt, const std::vector<std::uint32_t>& primes) {
  if (crt.n_primes != kCrtPrimeCount || crt.size != 11319u ||
      crt.n_candidates != 761u)
    throw std::runtime_error("official CRT geometry mismatch");
  std::vector<std::uint32_t> residues(kCrtPrimeCount);
  for (std::uint32_t i = 0; i < kCrtPrimeCount; ++i) {
    if (primes[i] != static_cast<std::uint32_t>(first_primes[i]))
      throw std::runtime_error("production prime prefix mismatch");
    residues[i] = static_cast<std::uint32_t>(
        mpz_fdiv_ui(crt.mpz_offset, primes[i]));
  }
  std::vector<std::uint32_t> out;
  for (std::uint32_t offset = kScanBegin; offset < kScanEnd; ++offset) {
    bool admissible = true;
    for (std::uint32_t i = 0; i < kCrtPrimeCount; ++i) {
      if ((residues[i] + offset % primes[i]) % primes[i] == 0u) {
        admissible = false;
        break;
      }
    }
    if (admissible)
      out.push_back(offset);
  }
  if (out.size() != kExpectedRanks || out.front() != 7u ||
      out.back() != 11109u)
    throw std::runtime_error("sparse-rank identity mismatch");
  return out;
}

struct Corpus {
  std::vector<mpz_class> values;
  std::vector<std::uint32_t> rows;
};

Corpus unresolved_candidates(
    const ChineseSet& crt, const std::vector<std::uint32_t>& primes) {
  const std::vector<std::uint32_t> ranks = sparse_ranks(crt, primes);
  std::vector<int> rank_by_offset(kScanEnd, -1);
  for (std::size_t i = 0; i < ranks.size(); ++i)
    rank_by_offset[ranks[i]] = static_cast<int>(i);

  const mpz_class primorial(kPrimorial, 10);
  const mpz_class row0(kCanonicalRow, 10);
  std::vector<std::uint32_t> witnesses(kRows * ranks.size(), 0u);
  std::uint64_t factor_events = 0u;
  std::uint64_t duplicate_events = 0u;
  for (std::uint32_t prime_index = kCrtPrimeCount;
       prime_index < kPrimeCount; ++prime_index) {
    const std::uint32_t p = primes[prime_index];
    const std::uint32_t step = static_cast<std::uint32_t>(
        mpz_fdiv_ui(primorial.get_mpz_t(), p));
    std::uint32_t row_residue = static_cast<std::uint32_t>(
        mpz_fdiv_ui(row0.get_mpz_t(), p));
    for (std::uint32_t row = 0; row < kRows; ++row) {
      const std::uint32_t first = row_residue == 0u ? 0u : p - row_residue;
      for (std::uint32_t offset = first; offset < kScanEnd;) {
        if (offset >= kScanBegin && rank_by_offset[offset] >= 0) {
          const std::size_t cell = row * ranks.size() +
              static_cast<std::size_t>(rank_by_offset[offset]);
          const mpz_class candidate = row0 + primorial * row + offset;
          if (candidate <= p ||
              mpz_divisible_ui_p(candidate.get_mpz_t(), p) == 0)
            throw std::runtime_error("invalid proper-factor event");
          ++factor_events;
          if (witnesses[cell] == 0u)
            witnesses[cell] = p;
          else
            ++duplicate_events;
        }
        if (p > kScanEnd - offset)
          break;
        offset += p;
      }
      row_residue = static_cast<std::uint32_t>(
          (static_cast<std::uint64_t>(row_residue) + step) % p);
    }
  }

  Corpus out;
  out.values.reserve(kExpectedUnresolved);
  out.rows.reserve(kExpectedUnresolved);
  std::uint64_t covered = 0u;
  for (std::uint32_t row = 0; row < kRows; ++row) {
    const mpz_class start = row0 + primorial * row;
    for (std::size_t rank = 0; rank < ranks.size(); ++rank) {
      const std::size_t cell = row * ranks.size() + rank;
      const mpz_class candidate = start + ranks[rank];
      if (witnesses[cell] != 0u) {
        ++covered;
        if (mpz_divisible_ui_p(candidate.get_mpz_t(), witnesses[cell]) == 0)
          throw std::runtime_error("stored proper-factor mismatch");
      } else {
        out.values.push_back(candidate);
        out.rows.push_back(row);
      }
    }
  }
  if (out.values.size() != kExpectedUnresolved || covered != 3832u ||
      factor_events != 6173u || duplicate_events != 2341u)
    throw std::runtime_error("unresolved production corpus mismatch");
  return out;
}

struct Base {
  std::vector<std::uint32_t> moduli;
  mpz_class product = 1;
  std::vector<mpz_class> crt;
  std::vector<std::uint64_t> quotient_weight;
};

Base make_base(const std::vector<std::uint32_t>& moduli) {
  Base base;
  base.moduli = moduli;
  for (const std::uint32_t m : moduli)
    base.product *= m;
  for (const std::uint32_t m : moduli) {
    const mpz_class partial = base.product / m;
    const std::uint32_t inverse = inv_word(
        static_cast<std::uint32_t>(mpz_fdiv_ui(partial.get_mpz_t(), m)), m);
    base.crt.push_back(partial * inverse);
    const unsigned __int128 numerator =
        static_cast<unsigned __int128>(inverse) << 64u;
    base.quotient_weight.push_back(
        static_cast<std::uint64_t>(numerator / m));
  }
  return base;
}

struct Converted {
  std::vector<std::uint32_t> words;
  std::uint32_t redundant = 0;
};

struct Conversion {
  const Base* in = nullptr;
  const Base* out = nullptr;
  std::uint32_t redundant_modulus = 0;
  std::vector<std::uint32_t> matrix;  // out-major
  std::vector<std::uint32_t> matrix_redundant;
  std::vector<std::uint32_t> product_out;
  std::uint32_t product_redundant = 0;
  std::uint64_t corrections = 0;

  Converted uncorrected(const std::vector<std::uint32_t>& x) const {
    if (x.size() != in->moduli.size())
      throw std::runtime_error("RNS conversion arity mismatch");
    unsigned __int128 fixed_sum = 0;
    for (std::size_t i = 0; i < x.size(); ++i)
      fixed_sum += static_cast<unsigned __int128>(x[i]) *
                   in->quotient_weight[i];
    const std::uint64_t quotient = static_cast<std::uint64_t>(fixed_sum >> 64u);

    Converted result;
    result.words.resize(out->moduli.size());
    for (std::size_t j = 0; j < out->moduli.size(); ++j) {
      const std::uint32_t modulus = out->moduli[j];
      std::uint64_t sum = 0;
      for (std::size_t i = 0; i < x.size(); ++i)
        sum += static_cast<std::uint64_t>(x[i]) *
               matrix[j * x.size() + i];
      const std::uint32_t remove = static_cast<std::uint32_t>(
          (quotient % modulus) * product_out[j] % modulus);
      result.words[j] = static_cast<std::uint32_t>(
          (sum % modulus + modulus - remove) % modulus);
    }
    std::uint64_t sum = 0;
    for (std::size_t i = 0; i < x.size(); ++i)
      sum += static_cast<std::uint64_t>(x[i]) * matrix_redundant[i];
    const std::uint32_t remove = static_cast<std::uint32_t>(
        (quotient % redundant_modulus) * product_redundant %
        redundant_modulus);
    result.redundant = static_cast<std::uint32_t>(
        (sum % redundant_modulus + redundant_modulus - remove) %
        redundant_modulus);
    return result;
  }

  Converted exact(const std::vector<std::uint32_t>& x,
                  std::uint32_t known_redundant) {
    Converted result = uncorrected(x);
    if (result.redundant == known_redundant)
      return result;
    const std::uint32_t corrected_redundant = static_cast<std::uint32_t>(
        (result.redundant + redundant_modulus - product_redundant) %
        redundant_modulus);
    if (corrected_redundant != known_redundant)
      throw std::runtime_error("base-extension correction exceeded one");
    for (std::size_t j = 0; j < result.words.size(); ++j) {
      const std::uint32_t modulus = out->moduli[j];
      result.words[j] = static_cast<std::uint32_t>(
          (result.words[j] + modulus - product_out[j]) % modulus);
    }
    result.redundant = corrected_redundant;
    ++corrections;
    return result;
  }
};

Conversion make_conversion(const Base& in, const Base& out,
                           std::uint32_t redundant) {
  Conversion conversion;
  conversion.in = &in;
  conversion.out = &out;
  conversion.redundant_modulus = redundant;
  conversion.matrix.resize(in.moduli.size() * out.moduli.size());
  conversion.matrix_redundant.resize(in.moduli.size());
  conversion.product_out.resize(out.moduli.size());
  for (std::size_t j = 0; j < out.moduli.size(); ++j) {
    const std::uint32_t modulus = out.moduli[j];
    conversion.product_out[j] = static_cast<std::uint32_t>(
        mpz_fdiv_ui(in.product.get_mpz_t(), modulus));
    for (std::size_t i = 0; i < in.moduli.size(); ++i)
      conversion.matrix[j * in.moduli.size() + i] =
          static_cast<std::uint32_t>(
              mpz_fdiv_ui(in.crt[i].get_mpz_t(), modulus));
  }
  conversion.product_redundant = static_cast<std::uint32_t>(
      mpz_fdiv_ui(in.product.get_mpz_t(), redundant));
  for (std::size_t i = 0; i < in.moduli.size(); ++i)
    conversion.matrix_redundant[i] = static_cast<std::uint32_t>(
        mpz_fdiv_ui(in.crt[i].get_mpz_t(), redundant));
  return conversion;
}

std::vector<std::uint32_t> residues(const mpz_class& value,
                                    const Base& base) {
  std::vector<std::uint32_t> out(base.moduli.size());
  for (std::size_t i = 0; i < base.moduli.size(); ++i)
    out[i] = static_cast<std::uint32_t>(
        mpz_fdiv_ui(value.get_mpz_t(), base.moduli[i]));
  return out;
}

mpz_class reconstruct(const std::vector<std::uint32_t>& words,
                      const Base& base) {
  mpz_class value = 0;
  for (std::size_t i = 0; i < words.size(); ++i)
    value += base.crt[i] * words[i];
  value %= base.product;
  return value;
}

struct Value {
  std::vector<std::uint32_t> m;
  std::vector<std::uint32_t> n;
  std::uint32_t redundant = 0;
  mpz_class representative = 0;
};

struct Target {
  mpz_class modulus;
  std::vector<std::uint32_t> neg_inverse_m;
  std::vector<std::uint32_t> modulus_n;
  std::uint32_t modulus_redundant = 0;
  mpz_class inverse_m_mod_target;
};

struct Engine {
  Base m;
  Base n;
  std::uint32_t redundant = 0;
  Conversion m_to_n;
  Conversion n_to_m;
  std::vector<std::uint32_t> inverse_m_n;
  std::uint32_t inverse_m_redundant = 0;
  std::uint64_t montgomery_multiplications = 0;
  std::uint64_t lifted_q_representatives = 0;

  Value encode(const mpz_class& value) const {
    Value out;
    out.m = residues(value, m);
    out.n = residues(value, n);
    out.redundant = static_cast<std::uint32_t>(
        mpz_fdiv_ui(value.get_mpz_t(), redundant));
    out.representative = value;
    return out;
  }

  Target target(const mpz_class& modulus) const {
    if ((modulus & 1) == 0 || m.product <= 9 * modulus ||
        n.product <= 3 * modulus)
      throw std::runtime_error("RNS target bound rejected");
    Target out;
    out.modulus = modulus;
    out.neg_inverse_m.resize(m.moduli.size());
    for (std::size_t i = 0; i < m.moduli.size(); ++i) {
      const std::uint32_t word = static_cast<std::uint32_t>(
          mpz_fdiv_ui(modulus.get_mpz_t(), m.moduli[i]));
      if (word == 0u)
        throw std::runtime_error("target shares an RNS-base factor");
      const std::uint32_t inverse = inv_word(word, m.moduli[i]);
      out.neg_inverse_m[i] = inverse == 0u ? 0u : m.moduli[i] - inverse;
    }
    out.modulus_n = residues(modulus, n);
    out.modulus_redundant = static_cast<std::uint32_t>(
        mpz_fdiv_ui(modulus.get_mpz_t(), redundant));
    if (out.modulus_redundant == 0u)
      throw std::runtime_error("target shares redundant modulus");
    if (mpz_invert(out.inverse_m_mod_target.get_mpz_t(),
                   m.product.get_mpz_t(), modulus.get_mpz_t()) == 0)
      throw std::runtime_error("M inverse modulo target missing");
    return out;
  }

  Value multiply(const Target& target, const Value& a, const Value& b,
                 bool audit_bound) {
    if (a.representative < 0 || b.representative < 0 ||
        a.representative >= 3 * target.modulus ||
        b.representative >= 3 * target.modulus)
      throw std::runtime_error("Montgomery input bound mismatch");
    ++montgomery_multiplications;
    std::vector<std::uint32_t> q_m(m.moduli.size());
    for (std::size_t i = 0; i < m.moduli.size(); ++i) {
      const std::uint32_t modulus = m.moduli[i];
      q_m[i] = static_cast<std::uint32_t>(
          (static_cast<std::uint64_t>(a.m[i]) * b.m[i] % modulus) *
          target.neg_inverse_m[i] % modulus);
    }
    const Converted q = m_to_n.uncorrected(q_m);
    mpz_class q_value = reconstruct(q_m, m);
    const std::uint32_t q_redundant = static_cast<std::uint32_t>(
        mpz_fdiv_ui(q_value.get_mpz_t(), redundant));
    if (q.redundant != q_redundant) {
      q_value += m.product;
      if (q.redundant != mpz_fdiv_ui(q_value.get_mpz_t(), redundant))
        throw std::runtime_error("M-to-N quotient lift exceeded one");
      ++lifted_q_representatives;
    }
    for (std::size_t j = 0; j < n.moduli.size(); ++j)
      if (mpz_fdiv_ui(q_value.get_mpz_t(), n.moduli[j]) != q.words[j])
        throw std::runtime_error("M-to-N quotient residue mismatch");

    std::vector<std::uint32_t> c_n(n.moduli.size());
    for (std::size_t j = 0; j < n.moduli.size(); ++j) {
      const std::uint32_t modulus = n.moduli[j];
      const std::uint64_t ab =
          static_cast<std::uint64_t>(a.n[j]) * b.n[j] % modulus;
      const std::uint64_t qp =
          static_cast<std::uint64_t>(q.words[j]) *
          target.modulus_n[j] % modulus;
      c_n[j] = static_cast<std::uint32_t>(
          ((ab + qp) % modulus) * inverse_m_n[j] % modulus);
    }
    const std::uint64_t ab_r =
        static_cast<std::uint64_t>(a.redundant) * b.redundant % redundant;
    const std::uint64_t qp_r =
        static_cast<std::uint64_t>(q.redundant) *
        target.modulus_redundant % redundant;
    const std::uint32_t c_r = static_cast<std::uint32_t>(
        ((ab_r + qp_r) % redundant) * inverse_m_redundant % redundant);
    const Converted c_m = n_to_m.exact(c_n, c_r);

    const mpz_class numerator =
        a.representative * b.representative + q_value * target.modulus;
    if (numerator % m.product != 0)
      throw std::runtime_error("Montgomery numerator is not divisible by M");
    const mpz_class representative = numerator / m.product;
    if (representative < 0 || representative >= 3 * target.modulus)
      throw std::runtime_error("Montgomery output bound mismatch");
    for (std::size_t j = 0; j < n.moduli.size(); ++j)
      if (mpz_fdiv_ui(representative.get_mpz_t(), n.moduli[j]) != c_n[j])
        throw std::runtime_error("N-base representative mismatch");
    for (std::size_t i = 0; i < m.moduli.size(); ++i)
      if (mpz_fdiv_ui(representative.get_mpz_t(), m.moduli[i]) !=
          c_m.words[i])
        throw std::runtime_error("M-base representative mismatch");
    if (mpz_fdiv_ui(representative.get_mpz_t(), redundant) != c_r)
      throw std::runtime_error("redundant representative mismatch");

    Value out{c_m.words, c_n, c_r, representative};
    if (audit_bound) {
      const mpz_class av = reconstruct(a.m, m);
      const mpz_class bv = reconstruct(b.m, m);
      const mpz_class cv = reconstruct(out.m, m);
      if (cv >= 3 * target.modulus ||
          cv % target.modulus !=
              (av * bv * target.inverse_m_mod_target) % target.modulus)
        throw std::runtime_error("Montgomery bound/congruence mismatch");
      for (std::size_t j = 0; j < n.moduli.size(); ++j)
        if (mpz_fdiv_ui(cv.get_mpz_t(), n.moduli[j]) != out.n[j])
          throw std::runtime_error("dual-base coherence mismatch");
      if (mpz_fdiv_ui(cv.get_mpz_t(), redundant) != out.redundant)
        throw std::runtime_error("redundant residue mismatch");
    }
    return out;
  }
};

std::uint64_t fnv_mix(std::uint64_t hash, const mpz_class& value) {
  std::size_t count = 0;
  std::vector<unsigned char> bytes(
      (mpz_sizeinbase(value.get_mpz_t(), 2) + 7u) / 8u);
  mpz_export(bytes.data(), &count, 1, 1, 1, 0, value.get_mpz_t());
  for (unsigned shift = 0; shift < 8u; ++shift) {
    hash ^= static_cast<std::uint64_t>((count >> (shift * 8u)) & 0xffu);
    hash *= UINT64_C(1099511628211);
  }
  for (std::size_t i = 0; i < count; ++i) {
    hash ^= bytes[i];
    hash *= UINT64_C(1099511628211);
  }
  return hash;
}

}  // namespace

int main(int argc, char** argv) {
  const char* input = argument(argc, argv, "--input");
  if (input == nullptr) {
    std::cerr << "usage: e03d-fixed-base-rns-shared-screen --input CRT\n";
    return 2;
  }
  const auto started = std::chrono::steady_clock::now();
  try {
    ChineseSet crt(input);
    const mpz_class expected_offset(kExpectedCrtOffset, 10);
    if (mpz_cmp(crt.mpz_offset, expected_offset.get_mpz_t()) != 0)
      throw std::runtime_error("official CRT offset mismatch");
    const std::vector<std::uint32_t> primes =
        generate_first_primes(kPrimeCount);
    if (primes.back() != 15485863u)
      throw std::runtime_error("one-million-prime universe mismatch");
    const Corpus corpus = unresolved_candidates(crt, primes);

    std::vector<std::uint32_t> descending;
    for (auto it = primes.rbegin(); it != primes.rend(); ++it)
      if (*it < 65536u) {
        descending.push_back(*it);
        if (descending.size() == 2u * kBaseWords + 1u)
          break;
      }
    if (descending.size() != 2u * kBaseWords + 1u)
      throw std::runtime_error("insufficient fixed RNS words");
    Engine engine;
    engine.m = make_base(std::vector<std::uint32_t>(
        descending.begin(), descending.begin() + kBaseWords));
    engine.n = make_base(std::vector<std::uint32_t>(
        descending.begin() + kBaseWords,
        descending.begin() + 2u * kBaseWords));
    engine.redundant = descending.back();
    engine.m_to_n = make_conversion(engine.m, engine.n, engine.redundant);
    engine.n_to_m = make_conversion(engine.n, engine.m, engine.redundant);
    std::uint64_t quotient_error_numerator_bound = 0u;
    for (const std::uint32_t word : engine.m.moduli)
      quotient_error_numerator_bound += word - 1u;
    for (const std::uint32_t word : engine.n.moduli)
      quotient_error_numerator_bound += word - 1u;
    if (quotient_error_numerator_bound >=
        std::numeric_limits<std::uint64_t>::max())
      throw std::runtime_error("fixed-point quotient error is not below one");
    engine.inverse_m_n.resize(kBaseWords);
    for (std::size_t j = 0; j < kBaseWords; ++j)
      engine.inverse_m_n[j] = inv_word(static_cast<std::uint32_t>(
          mpz_fdiv_ui(engine.m.product.get_mpz_t(), engine.n.moduli[j])),
          engine.n.moduli[j]);
    engine.inverse_m_redundant = inv_word(static_cast<std::uint32_t>(
        mpz_fdiv_ui(engine.m.product.get_mpz_t(), engine.redundant)),
        engine.redundant);

    const mpz_class m_boundary = 1;
    const std::vector<std::uint32_t> m_boundary_words =
        residues(m_boundary, engine.m);
    mpz_class m_boundary_sum = 0;
    unsigned __int128 m_boundary_fixed_sum = 0;
    for (std::size_t i = 0; i < kBaseWords; ++i) {
      m_boundary_sum += engine.m.crt[i] * m_boundary_words[i];
      m_boundary_fixed_sum +=
          static_cast<unsigned __int128>(m_boundary_words[i]) *
          engine.m.quotient_weight[i];
    }
    const mpz_class m_boundary_quotient =
        m_boundary_sum / engine.m.product;
    const std::uint64_t m_boundary_exact_quotient =
        mpz_get_ui(m_boundary_quotient.get_mpz_t());
    const std::uint64_t m_boundary_approx_quotient =
        static_cast<std::uint64_t>(m_boundary_fixed_sum >> 64u);
    if (m_boundary_exact_quotient != m_boundary_approx_quotient + 1u)
      throw std::runtime_error(
          "unit quotient delta=" +
          std::to_string(m_boundary_exact_quotient -
                         m_boundary_approx_quotient));
    const Converted m_boundary_conversion =
        engine.m_to_n.uncorrected(m_boundary_words);
    const mpz_class lifted_m_boundary = m_boundary + engine.m.product;
    if (m_boundary_conversion.redundant !=
        mpz_fdiv_ui(lifted_m_boundary.get_mpz_t(), engine.redundant))
      throw std::runtime_error("unit did not exercise quotient underestimation");
    for (std::size_t j = 0; j < kBaseWords; ++j)
      if (m_boundary_conversion.words[j] !=
          mpz_fdiv_ui(lifted_m_boundary.get_mpz_t(), engine.n.moduli[j]))
        throw std::runtime_error("lifted unit conversion mismatch");

    const mpz_class n_boundary = 1;
    const std::uint64_t correction_before = engine.n_to_m.corrections;
    const Converted n_boundary_conversion = engine.n_to_m.exact(
        residues(n_boundary, engine.n), static_cast<std::uint32_t>(
            mpz_fdiv_ui(n_boundary.get_mpz_t(), engine.redundant)));
    if (engine.n_to_m.corrections != correction_before + 1u)
      throw std::runtime_error("unit did not exercise exact correction");
    for (std::size_t i = 0; i < kBaseWords; ++i)
      if (n_boundary_conversion.words[i] !=
          mpz_fdiv_ui(n_boundary.get_mpz_t(), engine.m.moduli[i]))
        throw std::runtime_error("corrected unit conversion mismatch");

    std::uint64_t corpus_hash = UINT64_C(1469598103934665603);
    std::uint64_t result_hash = UINT64_C(1469598103934665603);
    std::uint64_t exact_results = 0;
    std::vector<unsigned char> audited_row(kRows, 0u);
    for (std::size_t index = 0; index < corpus.values.size(); ++index) {
      const mpz_class& modulus = corpus.values[index];
      const std::uint32_t row = corpus.rows[index];
      corpus_hash = fnv_mix(corpus_hash, modulus);
      const bool audit = audited_row[row] == 0u ||
                         index + 1u == corpus.values.size();
      audited_row[row] = 1u;
      Target target = engine.target(modulus);
      const mpz_class mont_one = engine.m.product % modulus;
      const mpz_class mont_two = (2 * engine.m.product) % modulus;
      Value accumulator = engine.encode(mont_two);
      const Value base = accumulator;
      for (int bit = 15; bit >= 0; --bit) {
        accumulator = engine.multiply(
            target, accumulator, accumulator, audit);
        if (bit == 0)
          accumulator = engine.multiply(
              target, accumulator, base, audit);
      }
      const Value decoded = engine.multiply(
          target, accumulator, engine.encode(mpz_class(1)), audit);
      const mpz_class rns_result = reconstruct(decoded.m, engine.m) % modulus;
      mpz_class gmp_result;
      mpz_powm_ui(gmp_result.get_mpz_t(), mpz_class(2).get_mpz_t(),
                  65537u, modulus.get_mpz_t());
      if (rns_result != gmp_result)
        throw std::runtime_error("RNS/GMP exponentiation mismatch");
      result_hash = fnv_mix(result_hash, rns_result);
      ++exact_results;

      if (audit) {
        const mpz_class adversarial = 3 * modulus - 1;
        const Value adversarial_value = engine.encode(adversarial);
        (void)engine.multiply(target, adversarial_value,
                              adversarial_value, true);
      }
      (void)mont_one;
    }
    if (corpus_hash != kExpectedCorpusFnv ||
        !std::all_of(audited_row.begin(), audited_row.end(),
                     [](unsigned char value) { return value != 0u; }))
      throw std::runtime_error("framed corpus identity/audit coverage mismatch");

    const std::uint64_t matrix_bytes =
        2u * kBaseWords * kBaseWords * sizeof(std::uint16_t);
    const std::uint64_t shared_bytes = matrix_bytes +
        2u * kBaseWords * sizeof(std::uint64_t) +
        (4u * kBaseWords + 4u) * sizeof(std::uint16_t);
    const std::uint64_t target_bytes =
        (2u * kBaseWords + 1u) * sizeof(std::uint16_t);
    const std::uint64_t int8_plane_max =
        64u * UINT64_C(255) * UINT64_C(255);
    if (int8_plane_max >= (UINT64_C(1) << 31u))
      throw std::runtime_error("INT8 tensor accumulator bound failed");
    const double wall = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - started).count();
    std::cout << std::fixed << std::setprecision(9)
              << "E03D_FIXED_BASE_RNS status=EXACT_PASS_SHARED_STATE"
              << " targets=" << corpus.values.size()
              << " first_hazard=" << kFirstHazard
              << " last_hazard=" << (kFirstHazard + kRows - 1u)
              << " exponent=65537"
              << " exact_results=" << exact_results
              << " base_words=" << kBaseWords
              << " m_bits=" << mpz_sizeinbase(engine.m.product.get_mpz_t(), 2)
              << " n_bits=" << mpz_sizeinbase(engine.n.product.get_mpz_t(), 2)
              << " projected_packed_shared_bytes=" << shared_bytes
              << " projected_packed_target_bytes=" << target_bytes
              << " projected_packed_matrix_bytes=" << matrix_bytes
              << " host_matrix_storage_bytes=" << (2u * matrix_bytes)
              << " montgomery_multiplications="
              << engine.montgomery_multiplications
              << " exact_corrections=" << engine.n_to_m.corrections
              << " boundary_m_lift=1 boundary_n_correction=1"
              << " lifted_q_representatives="
              << engine.lifted_q_representatives
              << " quotient_error_numerator_bound="
              << quotient_error_numerator_bound
              << " int8_plane_max=" << int8_plane_max
              << " corpus_fnv64=" << corpus_hash
              << " result_fnv64=" << result_hash
              << " full_fermat_claim=0 prp_filter_claim=0"
              << " e2e_claim=0 promotion=0"
              << " wall_seconds=" << wall << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "E03D_FIXED_BASE_RNS FAIL " << error.what() << '\n';
    return 1;
  }
}

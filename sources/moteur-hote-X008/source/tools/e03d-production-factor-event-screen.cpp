// SPDX-License-Identifier: GPL-3.0-or-later
#include "../src/ChineseSet.h"
#include "../src/utils.h"

#include <gmp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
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
constexpr std::uint32_t kRowCount = 8u;
constexpr std::uint64_t kFirstHazard = UINT64_C(2440);
constexpr std::uint32_t kExpectedRankCount = 749u;

const char kPrimorial[] =
    "4537256214929832278320159810864229603125529382310666386381981807541745792186181037160896178046321340395764004807452678699031415026934730229082521540090";
const char kCanonicalRow[] =
    "1376308976837530464587073788665080065994016834650061562069080947091344379564327409220029141560111550986107820068449905776363503071397440163668490040495220843597126580925426309607711984683760046883438410419603573676950032091202305810";

const char* argument(int argc, char** argv, const char* name) {
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::strcmp(argv[i], name) == 0)
      return argv[i + 1];
  }
  return NULL;
}

bool file_exists(const std::string& path) {
  std::ifstream stream(path.c_str(), std::ios::in | std::ios::binary);
  return stream.good();
}

void set_decimal(mpz_t value, const char* text, const char* name) {
  if (mpz_set_str(value, text, 10) != 0)
    throw std::runtime_error(std::string("invalid frozen ") + name);
}

std::vector<std::uint32_t> generate_first_primes(std::uint32_t count) {
  if (count < 6u)
    throw std::runtime_error("prime universe is too small");
  const double n = static_cast<double>(count);
  std::uint32_t limit = static_cast<std::uint32_t>(
      n * (std::log(n) + std::log(std::log(n))) + 128.0);
  for (;;) {
    std::vector<unsigned char> composite(
        static_cast<std::size_t>(limit) + 1u, 0u);
    for (std::uint32_t p = 2u;
         static_cast<std::uint64_t>(p) * p <= limit; ++p) {
      if (composite[p] != 0u)
        continue;
      for (std::uint64_t multiple =
               static_cast<std::uint64_t>(p) * p;
           multiple <= limit; multiple += p) {
        composite[static_cast<std::size_t>(multiple)] = 1u;
      }
    }
    std::vector<std::uint32_t> primes;
    primes.reserve(count);
    for (std::uint32_t value = 2u;
         value <= limit && primes.size() < count; ++value) {
      if (composite[value] == 0u)
        primes.push_back(value);
    }
    if (primes.size() == count)
      return primes;
    if (limit > std::numeric_limits<std::uint32_t>::max() / 2u)
      throw std::runtime_error("prime sieve limit overflow");
    limit *= 2u;
  }
}

std::vector<std::uint32_t> authenticated_sparse_ranks(
    const ChineseSet& crt, const std::vector<std::uint32_t>& primes) {
  if (crt.n_primes != kCrtPrimeCount || crt.size != 11319u ||
      crt.n_candidates != 761u)
    throw std::runtime_error("official CRT geometry mismatch");
  for (std::uint32_t i = 0u; i < kCrtPrimeCount; ++i) {
    if (primes[i] != static_cast<std::uint32_t>(first_primes[i]))
      throw std::runtime_error("prime prefix differs from production table");
  }

  std::vector<std::uint32_t> base_residues(kCrtPrimeCount, 0u);
  for (std::uint32_t i = 0u; i < kCrtPrimeCount; ++i)
    base_residues[i] = static_cast<std::uint32_t>(
        mpz_fdiv_ui(crt.mpz_offset, primes[i]));

  std::vector<std::uint32_t> ranks;
  for (std::uint32_t offset = kScanBegin; offset < kScanEnd; ++offset) {
    bool admissible = true;
    for (std::uint32_t i = 0u; i < kCrtPrimeCount; ++i) {
      const std::uint32_t p = primes[i];
      if ((base_residues[i] + offset % p) % p == 0u) {
        admissible = false;
        break;
      }
    }
    if (admissible)
      ranks.push_back(offset);
  }
  if (ranks.size() != kExpectedRankCount || ranks.front() != 7u ||
      ranks.back() != 11109u)
    throw std::runtime_error("authenticated sparse-rank identity mismatch");
  return ranks;
}

void write_ranks_little_endian(const std::string& path,
                               const std::vector<std::uint32_t>& ranks) {
  if (file_exists(path))
    throw std::runtime_error("rank output already exists");
  const std::string temporary = path + ".tmp";
  if (file_exists(temporary))
    throw std::runtime_error("rank temporary output already exists");
  {
    std::ofstream stream(temporary.c_str(),
                         std::ios::out | std::ios::binary | std::ios::trunc);
    if (!stream)
      throw std::runtime_error("cannot create rank output");
    for (std::size_t i = 0; i < ranks.size(); ++i) {
      const std::uint32_t value = ranks[i];
      const unsigned char bytes[4] = {
          static_cast<unsigned char>(value & 0xffu),
          static_cast<unsigned char>((value >> 8u) & 0xffu),
          static_cast<unsigned char>((value >> 16u) & 0xffu),
          static_cast<unsigned char>((value >> 24u) & 0xffu)};
      stream.write(reinterpret_cast<const char*>(bytes), sizeof(bytes));
    }
    stream.flush();
    if (!stream)
      throw std::runtime_error("cannot write rank output");
  }
  if (std::rename(temporary.c_str(), path.c_str()) != 0) {
    std::remove(temporary.c_str());
    throw std::runtime_error("cannot atomically publish rank output");
  }
}

bool euler_jacobi_base2(mpz_srcptr candidate) {
  mpz_t exponent;
  mpz_t residue;
  mpz_t expected;
  mpz_t two;
  mpz_inits(exponent, residue, expected, two, NULL);
  mpz_set_ui(two, 2u);
  mpz_sub_ui(exponent, candidate, 1u);
  mpz_fdiv_q_2exp(exponent, exponent, 1u);
  mpz_powm(residue, two, exponent, candidate);
  const unsigned long modulo_eight = mpz_fdiv_ui(candidate, 8u);
  bool probable = false;
  if (modulo_eight == 1u || modulo_eight == 7u) {
    probable = mpz_cmp_ui(residue, 1u) == 0;
  } else {
    mpz_sub_ui(expected, candidate, 1u);
    probable = mpz_cmp(residue, expected) == 0;
  }
  mpz_clears(two, expected, residue, exponent, NULL);
  return probable;
}

}  // namespace

int main(int argc, char** argv) {
  const char* input_text = argument(argc, argv, "--input");
  const char* ranks_text = argument(argc, argv, "--ranks-output");
  if (input_text == NULL || ranks_text == NULL) {
    std::cerr << "usage: e03d-production-factor-event-screen --input CRT "
                 "--ranks-output FRESH_BIN\n";
    return 2;
  }

  const auto total_begin = std::chrono::steady_clock::now();
  try {
    ChineseSet crt(input_text);
    mpz_t expected_offset;
    mpz_init(expected_offset);
    set_decimal(expected_offset,
                "1875887105388069727102807378323960833605233627723301608833057066344822268455813619811410296880504231616067621752626649177623607359432552257732935422260",
                "CRT offset");
    if (mpz_cmp(crt.mpz_offset, expected_offset) != 0) {
      mpz_clear(expected_offset);
      throw std::runtime_error("official CRT offset mismatch");
    }
    mpz_clear(expected_offset);

    const auto prime_begin = std::chrono::steady_clock::now();
    const std::vector<std::uint32_t> primes =
        generate_first_primes(kPrimeCount);
    const double prime_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - prime_begin).count();
    if (primes.size() != kPrimeCount || primes.front() != 2u ||
        primes.back() != 15485863u)
      throw std::runtime_error("one-million-prime universe mismatch");

    const std::vector<std::uint32_t> ranks =
        authenticated_sparse_ranks(crt, primes);
    write_ranks_little_endian(ranks_text, ranks);

    std::vector<int> rank_by_offset(kScanEnd, -1);
    for (std::size_t rank = 0; rank < ranks.size(); ++rank)
      rank_by_offset[ranks[rank]] = static_cast<int>(rank);

    mpz_t primorial;
    mpz_t canonical_row;
    mpz_t candidate;
    mpz_inits(primorial, canonical_row, candidate, NULL);
    set_decimal(primorial, kPrimorial, "primorial");
    set_decimal(canonical_row, kCanonicalRow, "canonical row");

    mpz_t rows[kRowCount];
    for (std::uint32_t local = 0u; local < kRowCount; ++local) {
      mpz_init(rows[local]);
      mpz_set(rows[local], canonical_row);
      mpz_addmul_ui(rows[local], primorial, local);
    }

    const std::size_t cell_count =
        static_cast<std::size_t>(kRowCount) * ranks.size();
    std::vector<std::uint32_t> witnesses(cell_count, 0u);
    std::uint64_t factor_events = 0u;
    std::uint64_t duplicate_events = 0u;
    const auto project_begin = std::chrono::steady_clock::now();
    for (std::uint32_t prime_index = kCrtPrimeCount;
         prime_index < kPrimeCount; ++prime_index) {
      const std::uint32_t p = primes[prime_index];
      const std::uint32_t step = static_cast<std::uint32_t>(
          mpz_fdiv_ui(primorial, p));
      std::uint32_t row_residue = static_cast<std::uint32_t>(
          mpz_fdiv_ui(canonical_row, p));
      for (std::uint32_t local = 0u; local < kRowCount; ++local) {
        const std::uint32_t target =
            row_residue == 0u ? 0u : p - row_residue;
        for (std::uint32_t offset = target; offset < kScanEnd;) {
          if (offset >= kScanBegin) {
            const int rank = rank_by_offset[offset];
            if (rank >= 0) {
              ++factor_events;
              mpz_set(candidate, rows[local]);
              mpz_add_ui(candidate, candidate, offset);
              if (p <= 1u || mpz_cmp_ui(candidate, p) <= 0 ||
                  mpz_divisible_ui_p(candidate, p) == 0)
                throw std::runtime_error("invalid proper-factor event");
              const std::size_t cell =
                  static_cast<std::size_t>(local) * ranks.size() +
                  static_cast<std::size_t>(rank);
              if (witnesses[cell] == 0u)
                witnesses[cell] = p;
              else
                ++duplicate_events;
            }
          }
          if (p > kScanEnd - offset)
            break;
          offset += p;
        }
        row_residue = static_cast<std::uint32_t>(
            (static_cast<std::uint64_t>(row_residue) + step) % p);
      }
    }
    const double projection_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - project_begin).count();

    std::uint64_t covered = 0u;
    std::uint64_t unresolved = 0u;
    std::uint64_t residual_prp_tests = 0u;
    std::uint64_t residual_prp_positives = 0u;
    const auto residual_begin = std::chrono::steady_clock::now();
    for (std::uint32_t local = 0u; local < kRowCount; ++local) {
      for (std::size_t rank = 0; rank < ranks.size(); ++rank) {
        const std::size_t cell =
            static_cast<std::size_t>(local) * ranks.size() + rank;
        mpz_set(candidate, rows[local]);
        mpz_add_ui(candidate, candidate, ranks[rank]);
        if (witnesses[cell] != 0u) {
          ++covered;
          if (mpz_divisible_ui_p(candidate, witnesses[cell]) == 0)
            throw std::runtime_error("stored proper-factor witness mismatch");
        } else {
          ++unresolved;
          ++residual_prp_tests;
          residual_prp_positives +=
              euler_jacobi_base2(candidate) ? 1u : 0u;
        }
      }
    }
    const double residual_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - residual_begin).count();

    for (std::uint32_t local = 0u; local < kRowCount; ++local)
      mpz_clear(rows[local]);
    mpz_clears(candidate, canonical_row, primorial, NULL);

    if (covered + unresolved != cell_count ||
        residual_prp_tests != unresolved)
      throw std::runtime_error("factor-event conservation mismatch");
    const double unresolved_fraction =
        static_cast<double>(unresolved) / static_cast<double>(cell_count);
    const bool causal_pass = unresolved * 100u < cell_count * 3u;
    const double total_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - total_begin).count();

    std::cout << std::fixed << std::setprecision(12)
              << "status=" << (causal_pass ? "PASS_CAUSAL" : "REJECT_CAUSAL")
              << " first_hazard=" << kFirstHazard
              << " rows=" << kRowCount
              << " ranks_per_row=" << ranks.size()
              << " cells=" << cell_count
              << " covered=" << covered
              << " unresolved=" << unresolved
              << " coverage_fraction="
              << static_cast<double>(covered) / static_cast<double>(cell_count)
              << " unresolved_fraction=" << unresolved_fraction
              << " factor_events=" << factor_events
              << " duplicate_events=" << duplicate_events
              << " residual_prp_tests=" << residual_prp_tests
              << " residual_prp_positives=" << residual_prp_positives
              << " prime_count=" << primes.size()
              << " first_post_crt_prime=" << primes[kCrtPrimeCount]
              << " last_prime=" << primes.back()
              << " prime_seconds=" << prime_seconds
              << " projection_seconds=" << projection_seconds
              << " residual_seconds=" << residual_seconds
              << " total_seconds=" << total_seconds
              << " proper_factor_checks=" << factor_events + covered
              << " clear_cells_routed_unresolved=" << unresolved
              << " synthetic_residues=0 decisions_from_clear=0\n";
    return causal_pass ? 0 : 3;
  } catch (const std::exception& error) {
    std::cerr << "E03d production factor-event screen failed: "
              << error.what() << '\n';
    return 1;
  }
}

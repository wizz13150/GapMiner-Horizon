/*
 * Copyright (C) 2026 GapMiner contributors
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * B04 finite GMP oracle. It consumes only a precommitted candidate ledger
 * and publishes one complete base-2 Fermat residue per ordered candidate.
 */

#include <gmp.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <sys/stat.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {

std::vector<std::string> split_tabs(const std::string &line) {
  std::vector<std::string> fields;
  std::size_t begin = 0;
  while (true) {
    const std::size_t tab = line.find('\t', begin);
    fields.push_back(line.substr(begin, tab - begin));
    if (tab == std::string::npos)
      return fields;
    begin = tab + 1;
  }
}

std::uint64_t parse_u64(const std::string &text, const char *label) {
  if (text.empty())
    throw std::runtime_error(std::string("empty ") + label);
  char *end = nullptr;
  errno = 0;
  const unsigned long long value = std::strtoull(text.c_str(), &end, 10);
  if (errno != 0 || end == nullptr || *end != '\0')
    throw std::runtime_error(std::string("invalid ") + label);
  return static_cast<std::uint64_t>(value);
}

std::string hex_string(mpz_srcptr value) {
  std::vector<char> buffer(mpz_sizeinbase(value, 16) + 2u, '\0');
  if (mpz_get_str(buffer.data(), 16, value) == nullptr)
    throw std::runtime_error("mpz_get_str failed");
  return std::string(buffer.data());
}

FILE *open_create_only(const std::string &path) {
#ifdef _WIN32
  const int descriptor = _open(path.c_str(),
      _O_WRONLY | _O_CREAT | _O_EXCL | _O_BINARY,
      _S_IREAD | _S_IWRITE);
  if (descriptor < 0)
    throw std::runtime_error("cannot create output exclusively: " + path);
  FILE *stream = _fdopen(descriptor, "wb");
#else
  const int descriptor = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
  if (descriptor < 0)
    throw std::runtime_error("cannot create output exclusively: " + path);
  FILE *stream = fdopen(descriptor, "wb");
#endif
  if (stream == nullptr) {
#ifdef _WIN32
    _close(descriptor);
#else
    close(descriptor);
#endif
    throw std::runtime_error("cannot bind output stream: " + path);
  }
  return stream;
}

void durable_close(FILE *stream) {
  if (std::fflush(stream) != 0)
    throw std::runtime_error("fflush failed");
#ifdef _WIN32
  if (_commit(_fileno(stream)) != 0)
    throw std::runtime_error("_commit failed");
#else
  if (fsync(fileno(stream)) != 0)
    throw std::runtime_error("fsync failed");
#endif
  if (std::fclose(stream) != 0)
    throw std::runtime_error("fclose failed");
}

}  // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 5 || std::string(argv[1]) != "--input" ||
        std::string(argv[3]) != "--output") {
      std::cerr << "usage: horizon-gmp-oracle --input INPUT.tsv "
                   "--output LEDGER.tsv\n";
      return 2;
    }
    std::ifstream input(argv[2], std::ios::binary);
    if (!input)
      throw std::runtime_error("cannot open input ledger");
    FILE *output = open_create_only(argv[4]);
    std::fprintf(output,
        "# schema=gapminer-horizon-0163-gmp-oracle-ledger-v1\n"
        "# gmp_version=%s\n"
        "record_id\tordinal\tsource\tshift\tindex\tactual_bits\t"
        "candidate_hex\tresidue_hex\tfermat_pass\n",
        gmp_version);

    mpz_t candidate;
    mpz_t exponent;
    mpz_t residue;
    mpz_t base;
    mpz_inits(candidate, exponent, residue, base, nullptr);
    mpz_set_ui(base, 2u);

    std::string line;
    std::uint64_t expected_ordinal = 0;
    bool saw_header = false;
    while (std::getline(input, line)) {
      if (!line.empty() && line.back() == '\r')
        line.pop_back();
      if (line.empty() || line[0] == '#')
        continue;
      if (!saw_header) {
        if (line != "record_id\tordinal\tsource\tshift\tindex\tactual_bits\t"
                    "header_hex\tadder_hex\tcandidate_hex")
          throw std::runtime_error("unexpected input columns");
        saw_header = true;
        continue;
      }
      const std::vector<std::string> fields = split_tabs(line);
      if (fields.size() != 9u)
        throw std::runtime_error("input row does not have nine fields");
      const std::uint64_t ordinal = parse_u64(fields[1], "ordinal");
      const std::uint64_t shift = parse_u64(fields[3], "shift");
      const std::uint64_t index = parse_u64(fields[4], "index");
      const std::uint64_t actual_bits = parse_u64(fields[5], "actual_bits");
      if (ordinal != expected_ordinal++)
        throw std::runtime_error("input ordinal is not contiguous");
      if (shift < 14u || shift > 1024u || actual_bits != shift + 256u)
        throw std::runtime_error("input width contract failed");
      if (fields[0].size() != 64u ||
          (fields[2] != "B02" && fields[2] != "B03"))
        throw std::runtime_error("input identity contract failed");
      if (mpz_set_str(candidate, fields[8].c_str(), 16) != 0 ||
          mpz_sgn(candidate) <= 0 || mpz_even_p(candidate) != 0 ||
          mpz_sizeinbase(candidate, 2) != actual_bits)
        throw std::runtime_error("candidate is not canonical odd exact-width");
      mpz_sub_ui(exponent, candidate, 1u);
      mpz_powm(residue, base, exponent, candidate);
      const std::string canonical_candidate = hex_string(candidate);
      const std::string canonical_residue = hex_string(residue);
      if (canonical_candidate != fields[8])
        throw std::runtime_error("candidate hex is not canonical lowercase");
      std::fprintf(output, "%s\t%llu\t%s\t%llu\t%llu\t%llu\t%s\t%s\t%d\n",
          fields[0].c_str(),
          static_cast<unsigned long long>(ordinal),
          fields[2].c_str(),
          static_cast<unsigned long long>(shift),
          static_cast<unsigned long long>(index),
          static_cast<unsigned long long>(actual_bits),
          canonical_candidate.c_str(), canonical_residue.c_str(),
          mpz_cmp_ui(residue, 1u) == 0 ? 1 : 0);
    }
    mpz_clears(base, residue, exponent, candidate, nullptr);
    if (!saw_header || expected_ordinal == 0u)
      throw std::runtime_error("input ledger is empty");
    durable_close(output);
    std::cout << "GMP oracle PASS rows=" << expected_ordinal
              << " gmp=" << gmp_version << "\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "GMP oracle ERROR: " << error.what() << "\n";
    return 1;
  }
}

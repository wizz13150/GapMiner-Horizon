#ifndef GAPMINER_CRT_GEOMETRY_IDENTITY_H
#define GAPMINER_CRT_GEOMETRY_IDENTITY_H

#include <cstdint>
#include <string>

/*
 * Content-addressed identity of the exact CRT search geometry consumed by a
 * mining run. offset_sha256 binds the canonical decimal offset without
 * repeating a potentially large integer in every durable journal record.
 */
struct CrtGeometryIdentity {
  std::string path;
  std::string content_sha256;
  std::uint64_t n_primes = 0u;
  std::uint64_t size = 0u;
  std::uint64_t n_candidates = 0u;
  std::string offset_sha256;
  std::uint64_t offset_decimal_digits = 0u;

  bool valid() const;
};

CrtGeometryIdentity load_crt_geometry_identity(const std::string &path);

bool same_crt_geometry(const CrtGeometryIdentity &left,
                       const CrtGeometryIdentity &right);

#endif

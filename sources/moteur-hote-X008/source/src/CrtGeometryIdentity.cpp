#include "CrtGeometryIdentity.h"

#include <openssl/sha.h>

#include <cctype>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace {

std::string trim(const std::string &value) {
  const std::string whitespace = " \t\r\n";
  const std::size_t first = value.find_first_not_of(whitespace);
  if (first == std::string::npos)
    return std::string();
  const std::size_t last = value.find_last_not_of(whitespace);
  return value.substr(first, last - first + 1u);
}

std::string sha256_hex(const std::string &bytes) {
  unsigned char digest[SHA256_DIGEST_LENGTH];
  SHA256(reinterpret_cast<const unsigned char *>(bytes.data()),
         bytes.size(), digest);
  std::ostringstream out;
  out << std::hex << std::setfill('0');
  for (std::size_t index = 0u; index < sizeof(digest); ++index)
    out << std::setw(2) << static_cast<unsigned>(digest[index]);
  return out.str();
}

std::string read_field(std::istringstream &input,
                       const char *expected_key) {
  std::string line;
  if (!std::getline(input, line))
    throw std::runtime_error(
        std::string("missing CRT identity field: ") + expected_key);
  const std::size_t separator = line.find(':');
  if (separator == std::string::npos ||
      trim(line.substr(0u, separator)) != expected_key) {
    throw std::runtime_error(
        std::string("invalid CRT identity field: ") + expected_key);
  }
  return trim(line.substr(separator + 1u));
}

std::uint64_t parse_u64(const std::string &text, const char *name) {
  if (text.empty() || text[0] == '-')
    throw std::runtime_error(std::string("invalid CRT identity ") + name);
  std::uint64_t value = 0u;
  for (std::size_t index = 0u; index < text.size(); ++index) {
    const unsigned char digit = static_cast<unsigned char>(text[index]);
    if (!std::isdigit(digit))
      throw std::runtime_error(std::string("invalid CRT identity ") + name);
    const std::uint64_t decoded = static_cast<std::uint64_t>(digit - '0');
    if (value > ((std::numeric_limits<std::uint64_t>::max)() - decoded) / 10u)
      throw std::runtime_error(std::string("overflowing CRT identity ") + name);
    value = value * 10u + decoded;
  }
  return value;
}

std::string canonical_decimal(const std::string &text) {
  if (text.empty() || text[0] == '-')
    throw std::runtime_error("invalid CRT identity offset");
  for (std::size_t index = 0u; index < text.size(); ++index) {
    if (!std::isdigit(static_cast<unsigned char>(text[index])))
      throw std::runtime_error("invalid CRT identity offset");
  }
  const std::size_t first = text.find_first_not_of('0');
  return first == std::string::npos ? std::string("0") : text.substr(first);
}

}  // namespace

bool CrtGeometryIdentity::valid() const {
  return !path.empty() && content_sha256.size() == 64u && n_primes > 0u &&
         size > 0u && n_candidates <= size && offset_sha256.size() == 64u &&
         offset_decimal_digits > 0u;
}

CrtGeometryIdentity load_crt_geometry_identity(const std::string &path) {
  std::ifstream file(path.c_str(), std::ios::in | std::ios::binary);
  if (!file)
    throw std::runtime_error("cannot fingerprint CRT file: " + path);
  const std::string bytes((std::istreambuf_iterator<char>(file)),
                          std::istreambuf_iterator<char>());
  if (!file.eof() && file.fail())
    throw std::runtime_error("could not read complete CRT file: " + path);

  std::istringstream input(bytes);
  std::string header;
  if (!std::getline(input, header) || trim(header) != "|== ChineseSet ==|")
    throw std::runtime_error("invalid CRT identity header: " + path);

  CrtGeometryIdentity result;
  result.path = path;
  result.content_sha256 = sha256_hex(bytes);
  result.n_primes = parse_u64(read_field(input, "n_primes"), "n_primes");
  result.size = parse_u64(read_field(input, "size"), "size");
  result.n_candidates =
      parse_u64(read_field(input, "n_candidates"), "n_candidates");
  const std::string offset = canonical_decimal(read_field(input, "offset"));
  result.offset_sha256 = sha256_hex(offset);
  result.offset_decimal_digits = static_cast<std::uint64_t>(offset.size());

  if (result.n_candidates > result.size || !result.valid())
    throw std::runtime_error("CRT identity values out of range: " + path);
  return result;
}

bool same_crt_geometry(const CrtGeometryIdentity &left,
                       const CrtGeometryIdentity &right) {
  return left.valid() && right.valid() &&
         left.content_sha256 == right.content_sha256 &&
         left.n_primes == right.n_primes && left.size == right.size &&
         left.n_candidates == right.n_candidates &&
         left.offset_sha256 == right.offset_sha256 &&
         left.offset_decimal_digits == right.offset_decimal_digits;
}

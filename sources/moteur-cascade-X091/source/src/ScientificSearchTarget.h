#ifndef GAPMINER_SCIENTIFIC_SEARCH_TARGET_H
#define GAPMINER_SCIENTIFIC_SEARCH_TARGET_H

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace gapminer {
namespace search_target {

static const std::uint64_t kQ48One = UINT64_C(1) << 48u;

/*
 * Parse an unsigned decimal merit into Gapcoin's Q48 representation without
 * passing through binary floating point.  The fractional part is rounded
 * upward: a user-requested minimum can therefore never become weaker during
 * conversion.
 */
inline std::uint64_t parse_q48(const std::string &text) {
  if (text.empty())
    throw std::invalid_argument("search merit is empty");

  const std::size_t dot = text.find('.');
  if (dot != std::string::npos && text.find('.', dot + 1u) != std::string::npos)
    throw std::invalid_argument("search merit has more than one decimal point");

  const std::string whole =
      dot == std::string::npos ? text : text.substr(0u, dot);
  std::string fraction =
      dot == std::string::npos ? std::string() : text.substr(dot + 1u);
  if (whole.empty() || (dot != std::string::npos && fraction.empty()))
    throw std::invalid_argument("search merit must use digits[.digits]");
  if (fraction.size() > 64u)
    throw std::out_of_range("search merit has more than 64 fractional digits");

  std::uint64_t integer = 0u;
  for (std::size_t index = 0u; index < whole.size(); ++index) {
    const char digit = whole[index];
    if (digit < '0' || digit > '9')
      throw std::invalid_argument("search merit contains a non-decimal character");
    const std::uint64_t value = static_cast<std::uint64_t>(digit - '0');
    if (integer > (UINT64_C(65535) - value) / 10u)
      throw std::out_of_range("search merit exceeds the Q48 range");
    integer = integer * 10u + value;
  }

  for (std::size_t index = 0u; index < fraction.size(); ++index) {
    if (fraction[index] < '0' || fraction[index] > '9')
      throw std::invalid_argument("search merit contains a non-decimal character");
  }

  std::uint64_t fractional_q48 = 0u;
  for (unsigned bit = 0u; bit < 48u; ++bit) {
    unsigned carry = 0u;
    for (std::size_t index = fraction.size(); index > 0u; --index) {
      const unsigned doubled =
          static_cast<unsigned>(fraction[index - 1u] - '0') * 2u + carry;
      fraction[index - 1u] = static_cast<char>('0' + (doubled % 10u));
      carry = doubled / 10u;
    }
    fractional_q48 = (fractional_q48 << 1u) | carry;
  }

  bool discarded_nonzero = false;
  for (std::size_t index = 0u; index < fraction.size(); ++index)
    discarded_nonzero = discarded_nonzero || fraction[index] != '0';
  if (discarded_nonzero)
    ++fractional_q48;

  const std::uint64_t base = integer << 48u;
  if (fractional_q48 > (std::numeric_limits<std::uint64_t>::max)() - base)
    throw std::out_of_range("search merit exceeds the Q48 range");
  const std::uint64_t result = base + fractional_q48;
  if (result == 0u)
    throw std::out_of_range("search merit must be greater than zero");
  return result;
}

inline std::uint64_t effective_q48(std::uint64_t network_target_q48,
                                   std::uint64_t configured_target_q48) {
  return configured_target_q48 == 0u
      ? network_target_q48 : configured_target_q48;
}

}  // namespace search_target
}  // namespace gapminer

#endif

#include <chrono>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

#include "../src/ScientificSearchTarget.h"

namespace {

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

bool rejects(const std::string &text) {
  try {
    (void) gapminer::search_target::parse_q48(text);
    return false;
  } catch (const std::exception &) {
    return true;
  }
}

void one_pass() {
  using gapminer::search_target::effective_q48;
  using gapminer::search_target::kQ48One;
  using gapminer::search_target::parse_q48;

  const std::uint64_t m22 = UINT64_C(22) * kQ48One;
  const std::uint64_t m30 = UINT64_C(30) * kQ48One;
  require(parse_q48("22") == m22, "integer M22 mismatch");
  require(parse_q48("30.0") == m30, "decimal M30 mismatch");
  require(parse_q48("30.5") == m30 + (kQ48One >> 1u),
          "half merit mismatch");
  require(parse_q48("0.0000000000000000000000000000000000000000000000000000000000000001") == 1u,
          "directed ceiling mismatch");
  require(effective_q48(m22, 0u) == m22, "inheritance mismatch");
  require(effective_q48(m22, m30) == m30, "override mismatch");

  require(rejects(""), "empty input accepted");
  require(rejects("0"), "zero input accepted");
  require(rejects(".5"), "missing integer accepted");
  require(rejects("30."), "missing fraction accepted");
  require(rejects("-30"), "negative input accepted");
  require(rejects("+30"), "signed input accepted");
  require(rejects("3e1"), "exponent input accepted");
  require(rejects("65536"), "overflow integer accepted");
  require(rejects("65535.9999999999999999999999999999999999999999999999999999999999"),
          "rounded overflow accepted");
}

}  // namespace

int main() {
  const std::chrono::steady_clock::time_point begin =
      std::chrono::steady_clock::now();
  std::uint64_t iterations = 0u;
  do {
    one_pass();
    ++iterations;
  } while (std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::steady_clock::now() - begin).count() < 30);

  const std::uint64_t wall = static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::seconds>(
          std::chrono::steady_clock::now() - begin).count());
  std::cout << "SCIENTIFIC_SEARCH_TARGET_JSON {\"status\":\"PASS\","
            << "\"wall_seconds\":" << wall << ','
            << "\"iterations\":" << iterations << ','
            << "\"rounding\":\"ceil\","
            << "\"default\":\"inherit-network\"}" << std::endl;
  return 0;
}

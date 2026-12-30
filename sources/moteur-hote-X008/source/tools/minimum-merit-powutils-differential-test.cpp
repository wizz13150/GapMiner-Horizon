#include "../src/MinimumMeritFilter.h"
#include "../src/PoWCore/src/PoWUtils.h"

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace mm = gapminer::minimum_merit;

namespace {

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

std::uint64_t q48(std::uint64_t integer, std::uint64_t fraction = 0u) {
  require(integer <= (std::numeric_limits<std::uint64_t>::max() >> 48u),
          "Q48 integer overflow");
  require(fraction < (UINT64_C(1) << 48u), "Q48 fraction overflow");
  return (integer << 48u) | fraction;
}

void make_start(mpz_t start, unsigned bits, std::uint64_t state) {
  require(bits >= 270u && bits <= 1280u, "invalid protocol bit width");
  mpz_set_ui(start, 0u);
  mpz_setbit(start, bits - 1u);
  mpz_setbit(start, 0u);
  for (unsigned word = 0u; word != 8u; ++word) {
    state = state * UINT64_C(6364136223846793005) +
            UINT64_C(1442695040888963407);
    const unsigned position =
        1u + static_cast<unsigned>(state % static_cast<std::uint64_t>(bits - 1u));
    mpz_setbit(start, position);
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    unsigned seconds = 30u;
    if (argc == 3 && std::string(argv[1]) == "--seconds") {
      seconds = static_cast<unsigned>(std::stoul(argv[2]));
      if (seconds < 30u || seconds > 60u)
        throw std::invalid_argument("--seconds must be in 30..60");
    } else if (argc != 1) {
      throw std::invalid_argument("usage: test [--seconds 30..60]");
    }

    constexpr std::array<unsigned, 20> bit_widths = {
        270u, 271u, 319u, 320u, 321u, 383u, 384u, 385u, 511u, 512u,
        513u, 767u, 768u, 769u, 1023u, 1024u, 1025u, 1151u, 1279u,
        1280u};
    const std::array<std::uint64_t, 8> targets = {
        q48(18u), q48(22u), q48(25u, UINT64_C(1) << 47u), q48(30u),
        q48(33u), q48(35u, UINT64_C(3) << 46u), q48(42u),
        q48(63u, (UINT64_C(1) << 48u) - 1u)};

    PoWUtils utils;
    mpz_t start;
    mpz_t end;
    mpz_init(start);
    mpz_init(end);

    const auto begin = std::chrono::steady_clock::now();
    const auto deadline = begin + std::chrono::seconds(seconds);
    std::uint64_t state = UINT64_C(0xD1B54A32D192ED03);
    std::uint64_t checks = 0u;
    std::uint64_t canonical_rejects = 0u;
    std::uint64_t canonical_unknowns = 0u;
    std::uint64_t boundary_checks = 0u;
    std::uint64_t rounds = 0u;

    do {
      for (const unsigned bits : bit_widths) {
        state = state * UINT64_C(2862933555777941757) +
                UINT64_C(3037000493);
        make_start(start, bits, state);

        for (const std::uint64_t target_value : targets) {
          const mm::RequestedMeritQ48 target(target_value);
          const std::uint64_t k = utils.target_size(start, target_value);
          require(k >= 4u, "canonical target_size unexpectedly small");
          const auto certificate =
              mm::make_below_target_certificate(target, k);

          const std::uint64_t safe =
              certificate.greatest_rejectable_even_span;
          for (int delta = -8; delta <= 8; delta += 2) {
            std::uint64_t gap = safe;
            if (delta < 0) {
              const auto magnitude = static_cast<std::uint64_t>(-delta);
              gap = gap > magnitude ? gap - magnitude : 2u;
            } else {
              gap += static_cast<std::uint64_t>(delta);
            }
            gap &= ~UINT64_C(1);
            if (gap < 2u) gap = 2u;

            mpz_add_ui(end, start, static_cast<unsigned long>(gap));
            const auto decision = mm::classify_verified_bracket(
                UINT64_C(4096), mm::EndpointProof::exact_prime,
                UINT64_C(4096) + gap / 2u,
                mm::EndpointProof::exact_prime, certificate);
            const std::uint64_t actual = utils.difficulty(start, end);
            if (decision == mm::IntervalDecision::reject_below_target) {
              ++canonical_rejects;
              require(gap <= safe, "unsafe gap structurally rejected");
              require(actual < target_value,
                      "canonical randomized difficulty reached target after reject");
            } else {
              ++canonical_unknowns;
              require(gap > safe, "safe canonical gap failed open");
            }
            ++checks;
            ++boundary_checks;
          }

          require(mm::classify_verified_bracket(
                      0u, mm::EndpointProof::unknown_or_probable, 1u,
                      mm::EndpointProof::exact_prime, certificate) ==
                      mm::IntervalDecision::unknown_must_examine,
                  "probable left anchor was trusted");
          require(mm::classify_verified_bracket(
                      std::numeric_limits<std::uint64_t>::max() - 1u,
                      mm::EndpointProof::exact_prime,
                      std::numeric_limits<std::uint64_t>::max(),
                      mm::EndpointProof::exact_prime, certificate) ==
                      (certificate.greatest_rejectable_even_span >= 2u
                           ? mm::IntervalDecision::reject_below_target
                           : mm::IntervalDecision::unknown_must_examine),
                  "index-edge classification mismatch");
        }
      }
      ++rounds;
    } while (std::chrono::steady_clock::now() < deadline);

    mpz_clear(end);
    mpz_clear(start);

    const double wall = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - begin).count();
    require(wall >= static_cast<double>(seconds), "runtime floor violated");
    require(canonical_rejects > 0u && canonical_unknowns > 0u,
            "differential did not exercise both decisions");
    std::cout << "MINIMUM_MERIT_POWUTILS_DIFFERENTIAL status=PASS checks="
              << checks << " boundary_checks=" << boundary_checks
              << " rejects=" << canonical_rejects
              << " unknowns=" << canonical_unknowns
              << " rounds=" << rounds << " wall_seconds=" << wall << '\n';
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    std::cerr << "MINIMUM_MERIT_POWUTILS_DIFFERENTIAL status=FAIL reason="
              << error.what() << '\n';
    return EXIT_FAILURE;
  }
}

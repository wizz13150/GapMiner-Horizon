#include "../src/MinimumMeritFilter.h"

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

std::uint64_t reference_even_floor(std::uint64_t target_size) {
  if (target_size <= 2u) return 0u;
  return (target_size - 2u) & ~std::uint64_t{1u};
}

}  // namespace

int main(int argc, char** argv) {
  try {
    unsigned seconds = 30u;
    if (argc == 3 && std::string(argv[1]) == "--seconds") {
      seconds = static_cast<unsigned>(std::stoul(argv[2]));
      if (seconds < 20u || seconds > 60u)
        throw std::invalid_argument("--seconds must be in 20..60");
    } else if (argc != 1) {
      throw std::invalid_argument("usage: test [--seconds 20..60]");
    }

    bool rejected_zero = false;
    try {
      (void)mm::RequestedMeritQ48(0u);
    } catch (const std::invalid_argument&) {
      rejected_zero = true;
    }
    require(rejected_zero, "zero target accepted");

    const mm::RequestedMeritQ48 target(30ull << 48u);
    for (std::uint64_t k = 0; k != 100000u; ++k) {
      const auto certificate = mm::make_below_target_certificate(target, k);
      require(certificate.target.value() == target.value(),
              "target identity drift");
      require(certificate.target_size_floor == k,
              "target-size identity drift");
      require(certificate.greatest_rejectable_even_span ==
                  reference_even_floor(k),
              "directed even rounding mismatch");
      require((certificate.greatest_rejectable_even_span & 1u) == 0u,
              "odd certificate span");
    }

    const auto certificate =
        mm::make_below_target_certificate(target, 6001u);
    require(mm::classify_verified_bracket(
                100u, mm::EndpointProof::exact_prime,
                3099u, mm::EndpointProof::exact_prime, certificate) ==
                mm::IntervalDecision::reject_below_target,
            "largest safe even span was not rejected");
    require(mm::classify_verified_bracket(
                100u, mm::EndpointProof::exact_prime,
                3100u, mm::EndpointProof::exact_prime, certificate) ==
                mm::IntervalDecision::unknown_must_examine,
            "unsafe boundary span was rejected");
    require(mm::classify_verified_bracket(
                100u, mm::EndpointProof::unknown_or_probable,
                3099u, mm::EndpointProof::exact_prime, certificate) ==
                mm::IntervalDecision::unknown_must_examine,
            "probable endpoint was trusted");
    require(mm::classify_verified_bracket(
                3099u, mm::EndpointProof::exact_prime,
                100u, mm::EndpointProof::exact_prime, certificate) ==
                mm::IntervalDecision::unknown_must_examine,
            "reversed bracket was rejected");

    const auto begin = std::chrono::steady_clock::now();
    const auto deadline = begin + std::chrono::seconds(seconds);
    std::uint64_t state = UINT64_C(0x9e3779b97f4a7c15);
    std::uint64_t checks = 0u;
    do {
      for (unsigned batch = 0; batch != 100000u; ++batch) {
        state = state * UINT64_C(6364136223846793005) +
                UINT64_C(1442695040888963407);
        const std::uint64_t k = 3u + (state & UINT64_C(0x000fffff));
        const auto cert = mm::make_below_target_certificate(target, k);
        state = state * UINT64_C(2862933555777941757) +
                UINT64_C(3037000493);
        const std::uint64_t span = 2u * (1u + (state & UINT64_C(0x0007ffff)));
        const std::uint64_t left = state >> 21u;
        const std::uint64_t right = left + span / 2u;
        const bool expected = span <= reference_even_floor(k);
        const bool observed = mm::classify_verified_bracket(
                                  left, mm::EndpointProof::exact_prime,
                                  right, mm::EndpointProof::exact_prime,
                                  cert) ==
                              mm::IntervalDecision::reject_below_target;
        require(observed == expected, "hostile property mismatch");
        ++checks;
      }
    } while (std::chrono::steady_clock::now() < deadline);

    const double wall = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - begin).count();
    require(wall >= static_cast<double>(seconds), "runtime floor violated");
    std::cout << "MINIMUM_MERIT_FILTER_CONTRACT status=PASS checks="
              << checks << " wall_seconds=" << wall
              << " target_q48=" << target.value() << '\n';
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    std::cerr << "MINIMUM_MERIT_FILTER_CONTRACT status=FAIL reason="
              << error.what() << '\n';
    return EXIT_FAILURE;
  }
}

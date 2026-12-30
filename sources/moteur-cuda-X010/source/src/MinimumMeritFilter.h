#pragma once

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace gapminer {
namespace minimum_merit {

// A requested scientific/network threshold in Gapcoin's native Q48 unit.
// It is deliberately not interchangeable with a CRT label or geometry id.
class RequestedMeritQ48 {
 public:
  explicit RequestedMeritQ48(std::uint64_t value) : value_(value) {
    if (value_ == 0u)
      throw std::invalid_argument("minimum-merit Q48 target must be positive");
  }

  std::uint64_t value() const noexcept { return value_; }

 private:
  std::uint64_t value_;
};

enum class EndpointProof : std::uint8_t {
  unknown_or_probable,
  exact_prime,
};

enum class IntervalDecision : std::uint8_t {
  unknown_must_examine,
  reject_below_target,
};

// The target-size value must come from the bit-exact Gapcoin target_size
// arithmetic evaluated at the verified left prime.  If K is that integer,
// Gapcoin's random refinement cannot lift any gap g <= K-2 to the requested
// target.  Gaps are even, so the certificate stores the greatest even value
// no larger than K-2.
struct BelowTargetCertificate {
  RequestedMeritQ48 target;
  std::uint64_t target_size_floor;
  std::uint64_t greatest_rejectable_even_span;
};

inline BelowTargetCertificate make_below_target_certificate(
    RequestedMeritQ48 target, std::uint64_t exact_target_size_floor) {
  const std::uint64_t raw =
      exact_target_size_floor > 2u ? exact_target_size_floor - 2u : 0u;
  return {target, exact_target_size_floor, raw & ~std::uint64_t{1u}};
}

// Coordinates are odd-number indices: value(i) = n0 + 2*i.  L and R need
// not be consecutive.  When both are exact primes, every consecutive-prime
// gap wholly inside [L,R] has a numerator no larger than R-L and a logarithm
// no smaller than ln(L).  Therefore an interval covered by the certificate
// cannot contain a gap meeting the requested target.  Any missing proof,
// overflow or wider span fails open to exhaustive examination.
inline IntervalDecision classify_verified_bracket(
    std::uint64_t left_index,
    EndpointProof left_proof,
    std::uint64_t right_index,
    EndpointProof right_proof,
    const BelowTargetCertificate& certificate) noexcept {
  if (left_proof != EndpointProof::exact_prime ||
      right_proof != EndpointProof::exact_prime ||
      right_index <= left_index)
    return IntervalDecision::unknown_must_examine;

  const std::uint64_t index_span = right_index - left_index;
  if (index_span > std::numeric_limits<std::uint64_t>::max() / 2u)
    return IntervalDecision::unknown_must_examine;
  const std::uint64_t even_span = 2u * index_span;
  return certificate.greatest_rejectable_even_span >= 2u &&
                 even_span <= certificate.greatest_rejectable_even_span
             ? IntervalDecision::reject_below_target
             : IntervalDecision::unknown_must_examine;
}

}  // namespace minimum_merit
}  // namespace gapminer


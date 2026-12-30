#pragma once

#include "../src/MinimumMeritFilter.h"

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace gapminer {
namespace d23n_merit_gate {

namespace mm = minimum_merit;

// This is the narrow host-side shape of one ordered D23N queue item after the
// producer has made its two endpoint proofs available.  The gate never
// derives an endpoint and never owns queue, lane or mining state.
struct VerifiedBracket {
  std::uint64_t work_id = 0u;
  std::uint32_t lane_id = 0u;
  std::uint64_t left_index = 0u;
  std::uint64_t right_index = 0u;
  std::uint64_t target_q48 = 0u;
  std::uint64_t exact_target_size_floor = 0u;
  mm::EndpointProof left_proof = mm::EndpointProof::unknown_or_probable;
  mm::EndpointProof right_proof = mm::EndpointProof::unknown_or_probable;

  // These are producer-owned boundary facts.  Any asserted hazard routes the
  // item to the complete oracle path; it is never a reason to discard a lane.
  bool endpoint_arithmetic_overflow = false;
  bool crosses_lane_boundary = false;
  bool source_queue_verified = true;
};

struct OracleObservation {
  bool qualifies = false;
  std::uint64_t prp_checks = 0u;
};

enum class TerminalKind : std::uint8_t {
  certified_below_target,
  exhaustive_oracle,
};

enum class FallbackReason : std::uint8_t {
  none,
  source_queue_unverified,
  endpoint_arithmetic_overflow,
  lane_boundary,
  target_identity,
  endpoint_proof,
  span_or_order,
};

struct GateConfig {
  explicit GateConfig(std::uint64_t target_q48_value)
      : target_q48(target_q48_value), target(target_q48_value) {}

  std::uint64_t target_q48;
  mm::RequestedMeritQ48 target;
};

struct GateStats {
  std::uint64_t records_seen = 0u;
  std::uint64_t terminal_records = 0u;
  std::uint64_t certificate_evaluations = 0u;
  std::uint64_t certified_rejections = 0u;
  std::uint64_t fallback_records = 0u;
  std::uint64_t fallback_source_queue = 0u;
  std::uint64_t fallback_endpoint_overflow = 0u;
  std::uint64_t fallback_lane_boundary = 0u;
  std::uint64_t fallback_target_identity = 0u;
  std::uint64_t fallback_endpoint_proof = 0u;
  std::uint64_t fallback_span_or_order = 0u;
  std::uint64_t oracle_calls = 0u;
  std::uint64_t oracle_prp_checks = 0u;
  std::uint64_t oracle_qualifying_records = 0u;
  std::uint64_t prp_avoided = 0u;
};

struct TerminalRecord {
  std::uint64_t ordinal = 0u;
  std::uint64_t work_id = 0u;
  std::uint32_t lane_id = 0u;
  TerminalKind kind = TerminalKind::exhaustive_oracle;
  FallbackReason fallback_reason = FallbackReason::none;
  bool qualifies = false;
  std::uint64_t prp_checks = 0u;
  std::uint64_t prp_avoided = 0u;
};

struct GateResult {
  GateStats stats;
  std::vector<TerminalRecord> terminal_ledger;
};

inline void checked_add(std::uint64_t& destination,
                        std::uint64_t increment) {
  if (increment > std::numeric_limits<std::uint64_t>::max() - destination) {
    throw std::overflow_error("D23N merit gate statistics overflow");
  }
  destination += increment;
}

inline bool interior_prp_cost(const VerifiedBracket& record,
                              std::uint64_t& cost) noexcept {
  if (record.right_index <= record.left_index) return false;
  const std::uint64_t index_span = record.right_index - record.left_index;
  cost = index_span - 1u;
  return true;
}

inline FallbackReason fallback_reason(const VerifiedBracket& record,
                                      const GateConfig& config) noexcept {
  if (!record.source_queue_verified) {
    return FallbackReason::source_queue_unverified;
  }
  if (record.endpoint_arithmetic_overflow) {
    return FallbackReason::endpoint_arithmetic_overflow;
  }
  if (record.crosses_lane_boundary) {
    return FallbackReason::lane_boundary;
  }
  if (record.target_q48 != config.target_q48) {
    return FallbackReason::target_identity;
  }
  if (record.left_proof != mm::EndpointProof::exact_prime ||
      record.right_proof != mm::EndpointProof::exact_prime) {
    return FallbackReason::endpoint_proof;
  }
  if (record.right_index <= record.left_index) {
    return FallbackReason::span_or_order;
  }
  const std::uint64_t index_span = record.right_index - record.left_index;
  if (index_span > std::numeric_limits<std::uint64_t>::max() / 2u) {
    return FallbackReason::span_or_order;
  }
  return FallbackReason::none;
}

inline void count_fallback_reason(GateStats& stats, FallbackReason reason) {
  switch (reason) {
    case FallbackReason::source_queue_unverified:
      ++stats.fallback_source_queue;
      break;
    case FallbackReason::endpoint_arithmetic_overflow:
      ++stats.fallback_endpoint_overflow;
      break;
    case FallbackReason::lane_boundary:
      ++stats.fallback_lane_boundary;
      break;
    case FallbackReason::target_identity:
      ++stats.fallback_target_identity;
      break;
    case FallbackReason::endpoint_proof:
      ++stats.fallback_endpoint_proof;
      break;
    case FallbackReason::span_or_order:
      ++stats.fallback_span_or_order;
      break;
    case FallbackReason::none:
      break;
  }
}

// Oracle must expose:
//   OracleObservation examine(const VerifiedBracket&)
// The gate only supplies records that it did not certify.  A caller-owned
// exhaustive oracle therefore remains the authority for every unsupported or
// hazardous item.
template <class Oracle>
GateResult apply(const std::vector<VerifiedBracket>& records,
                 const GateConfig& config, Oracle& oracle) {
  GateResult result;
  result.terminal_ledger.reserve(records.size());

  for (std::size_t index = 0u; index < records.size(); ++index) {
    const VerifiedBracket& record = records[index];
    ++result.stats.records_seen;

    const FallbackReason reason = fallback_reason(record, config);
    if (reason == FallbackReason::none) {
      ++result.stats.certificate_evaluations;
      const auto certificate = mm::make_below_target_certificate(
          config.target, record.exact_target_size_floor);
      if (mm::classify_verified_bracket(
              record.left_index, record.left_proof, record.right_index,
              record.right_proof, certificate) ==
          mm::IntervalDecision::reject_below_target) {
        std::uint64_t avoided = 0u;
        if (!interior_prp_cost(record, avoided)) {
          // This is defensive: the exact same record is re-routed rather than
          // being published as a certificate if its cost cannot be represented.
        } else {
          TerminalRecord terminal;
          terminal.ordinal = static_cast<std::uint64_t>(index);
          terminal.work_id = record.work_id;
          terminal.lane_id = record.lane_id;
          terminal.kind = TerminalKind::certified_below_target;
          terminal.qualifies = false;
          terminal.prp_avoided = avoided;
          result.terminal_ledger.push_back(terminal);
          ++result.stats.certified_rejections;
          checked_add(result.stats.prp_avoided, avoided);
          ++result.stats.terminal_records;
          continue;
        }
      }
    }

    const FallbackReason effective_reason =
        reason == FallbackReason::none ? FallbackReason::span_or_order : reason;
    const OracleObservation observation = oracle.examine(record);
    ++result.stats.oracle_calls;
    checked_add(result.stats.oracle_prp_checks, observation.prp_checks);
    if (observation.qualifies) ++result.stats.oracle_qualifying_records;
    ++result.stats.fallback_records;
    count_fallback_reason(result.stats, effective_reason);

    TerminalRecord terminal;
    terminal.ordinal = static_cast<std::uint64_t>(index);
    terminal.work_id = record.work_id;
    terminal.lane_id = record.lane_id;
    terminal.kind = TerminalKind::exhaustive_oracle;
    terminal.fallback_reason = effective_reason;
    terminal.qualifies = observation.qualifies;
    terminal.prp_checks = observation.prp_checks;
    result.terminal_ledger.push_back(terminal);
    ++result.stats.terminal_records;
  }

  if (result.stats.terminal_records != records.size() ||
      result.terminal_ledger.size() != records.size()) {
    throw std::logic_error("D23N merit gate lost an ordered queue record");
  }
  return result;
}

}  // namespace d23n_merit_gate
}  // namespace gapminer

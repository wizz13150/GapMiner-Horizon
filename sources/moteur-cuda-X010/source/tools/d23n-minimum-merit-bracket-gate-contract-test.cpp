#include "d23n-minimum-merit-bracket-gate-v1.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <map>
#include <stdexcept>
#include <vector>

namespace gate = gapminer::d23n_merit_gate;
namespace mm = gapminer::minimum_merit;

namespace {

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

struct Truth {
  std::vector<std::uint64_t> prime_indices;
  std::uint64_t prp_checks = 0u;
};

// Independent finite oracle: it receives the complete verified-prime ledger
// for a bracket and enumerates every listed prime relation itself.  It does
// not call the E03a classifier.  The fixture's prp_checks is the sealed count
// of interior candidates inspected by this exhaustive path.
class FixtureOracle {
 public:
  explicit FixtureOracle(std::map<std::uint64_t, Truth> truths)
      : truths_(std::move(truths)) {}

  gate::OracleObservation examine(const gate::VerifiedBracket& record) {
    const auto found = truths_.find(record.work_id);
    if (found == truths_.end()) {
      throw std::runtime_error("oracle fixture missing work identity");
    }
    calls.push_back(record.work_id);
    const Truth& truth = found->second;

    std::vector<std::uint64_t> primes = truth.prime_indices;
    if (!std::is_sorted(primes.begin(), primes.end())) {
      throw std::runtime_error("oracle prime ledger is not ordered");
    }
    for (std::size_t index = 1u; index < primes.size(); ++index) {
      if (primes[index] == primes[index - 1u]) {
        throw std::runtime_error("oracle prime ledger is duplicated");
      }
    }

    // This is an exhaustive relation check over the independent ledger.  Every
    // interior coordinate is inspected and membership in the complete prime
    // ledger stands in for that coordinate's independent PRP result.  The
    // E03a lower bound is reconstructed as arithmetic here, not dispatched
    // through the candidate classifier.
    std::vector<std::uint64_t> bracket_primes;
    std::uint64_t checks = 0u;
    if (record.left_index <= record.right_index) {
      if (std::binary_search(primes.begin(), primes.end(),
                             record.left_index)) {
        bracket_primes.push_back(record.left_index);
      }
      if (record.left_index != UINT64_MAX) {
        for (std::uint64_t position = record.left_index + 1u;
             position < record.right_index; ++position) {
          ++checks;
          if (std::binary_search(primes.begin(), primes.end(), position)) {
            bracket_primes.push_back(position);
          }
        }
      }
      if (record.right_index != record.left_index &&
          std::binary_search(primes.begin(), primes.end(),
                             record.right_index)) {
        bracket_primes.push_back(record.right_index);
      }
    }
    if (checks != truth.prp_checks) {
      throw std::runtime_error("oracle PRP cost is not exhaustive");
    }

    const std::uint64_t raw =
        record.exact_target_size_floor > 2u
            ? record.exact_target_size_floor - 2u
            : 0u;
    const std::uint64_t safe_span = raw & ~std::uint64_t{1u};
    bool qualifies = false;
    for (std::size_t index = 1u; index < bracket_primes.size(); ++index) {
      const std::uint64_t previous = bracket_primes[index - 1u];
      const std::uint64_t current = bracket_primes[index];
      if (current <= previous) {
        throw std::runtime_error("oracle prime ledger is not strictly increasing");
      }
      const std::uint64_t index_span = current - previous;
      if (index_span > UINT64_MAX / 2u ||
          2u * index_span > safe_span) {
        qualifies = true;
      }
    }
    return {qualifies, checks};
  }

  std::vector<std::uint64_t> calls;

 private:
  std::map<std::uint64_t, Truth> truths_;
};

gate::VerifiedBracket record(
    std::uint64_t work_id, std::uint32_t lane_id, std::uint64_t left,
    std::uint64_t right, std::uint64_t target,
    mm::EndpointProof left_proof = mm::EndpointProof::exact_prime,
    mm::EndpointProof right_proof = mm::EndpointProof::exact_prime) {
  gate::VerifiedBracket result;
  result.work_id = work_id;
  result.lane_id = lane_id;
  result.left_index = left;
  result.right_index = right;
  result.target_q48 = target;
  result.exact_target_size_floor = 10u;  // greatest rejectable span is 8.
  result.left_proof = left_proof;
  result.right_proof = right_proof;
  return result;
}

void compare_replays(const gate::GateResult& first,
                     const gate::GateResult& second) {
  require(first.terminal_ledger.size() == second.terminal_ledger.size(),
          "replay terminal size changed");
  require(first.stats.records_seen == second.stats.records_seen,
          "replay record count changed");
  require(first.stats.certified_rejections == second.stats.certified_rejections,
          "replay certificate count changed");
  require(first.stats.fallback_records == second.stats.fallback_records,
          "replay fallback count changed");
  require(first.stats.oracle_calls == second.stats.oracle_calls,
          "replay oracle count changed");
  require(first.stats.oracle_prp_checks == second.stats.oracle_prp_checks,
          "replay oracle cost changed");
  require(first.stats.prp_avoided == second.stats.prp_avoided,
          "replay avoided cost changed");
  for (std::size_t index = 0u; index < first.terminal_ledger.size(); ++index) {
    const gate::TerminalRecord& a = first.terminal_ledger[index];
    const gate::TerminalRecord& b = second.terminal_ledger[index];
    require(a.ordinal == b.ordinal && a.work_id == b.work_id &&
                a.lane_id == b.lane_id && a.kind == b.kind &&
                a.fallback_reason == b.fallback_reason &&
                a.qualifies == b.qualifies && a.prp_checks == b.prp_checks &&
                a.prp_avoided == b.prp_avoided,
            "replay terminal ledger changed");
  }
}

}  // namespace

int main() {
  try {
    constexpr std::uint64_t target = 30ull << 48u;
    bool zero_rejected = false;
    try {
      (void)gate::GateConfig(0u);
    } catch (const std::invalid_argument&) {
      zero_rejected = true;
    }
    require(zero_rejected, "zero target accepted");

    std::vector<gate::VerifiedBracket> records;
    records.push_back(record(1u, 0u, 100u, 104u, target));
    records.push_back(record(2u, 0u, 200u, 205u, target));
    records.push_back(record(3u, 0u, 300u, 304u, target,
                            mm::EndpointProof::unknown_or_probable));
    records.push_back(record(4u, 1u, 400u, 404u, target));
    records.back().endpoint_arithmetic_overflow = true;
    records.push_back(record(5u, 1u, 500u, 505u, target));
    records.back().crosses_lane_boundary = true;
    records.push_back(record(6u, 1u, 600u, 604u, target + 1u));
    records.push_back(record(7u, 2u, 700u, 700u, target));
    records.push_back(record(8u, 3u, 800u, 804u, target));
    records.back().source_queue_verified = false;

    const std::map<std::uint64_t, Truth> truths = {
        {1u, {{100u, 104u}, 3u}},
        {2u, {{200u, 205u}, 4u}},
        {3u, {{300u, 304u}, 3u}},
        {4u, {{400u, 404u}, 3u}},
        {5u, {{500u, 505u}, 4u}},
        {6u, {{600u, 604u}, 3u}},
        {7u, {{700u}, 0u}},
        {8u, {{800u, 804u}, 3u}},
    };

    // Establish the exhaustive answer independently before applying the gate.
    FixtureOracle expected_oracle(truths);
    std::map<std::uint64_t, bool> exhaustive_answer;
    std::uint64_t exhaustive_prp_checks = 0u;
    for (const gate::VerifiedBracket& candidate : records) {
      const gate::OracleObservation observation =
          expected_oracle.examine(candidate);
      exhaustive_answer[candidate.work_id] = observation.qualifies;
      exhaustive_prp_checks += observation.prp_checks;
    }
    require(exhaustive_prp_checks == 23u, "fixture exhaustive cost drift");

    FixtureOracle oracle(truths);
    const gate::GateConfig config(target);
    const gate::GateResult result = gate::apply(records, config, oracle);

    require(result.stats.records_seen == 8u, "record count mismatch");
    require(result.stats.terminal_records == 8u,
            "terminal conservation mismatch");
    require(result.terminal_ledger.size() == records.size(),
            "ordered ledger lost a queue item");
    require(result.stats.certificate_evaluations == 2u,
            "unexpected certificate evaluation count");
    require(result.stats.certified_rejections == 1u,
            "safe exact bracket was not certified");
    require(result.stats.fallback_records == 7u,
            "unsupported bracket did not fail open");
    require(result.stats.fallback_endpoint_overflow == 1u,
            "endpoint overflow was not fail-open");
    require(result.stats.fallback_lane_boundary == 1u,
            "lane boundary was not fail-open");
    require(result.stats.fallback_endpoint_proof == 1u,
            "non-exact endpoint was not fail-open");
    require(result.stats.fallback_target_identity == 1u,
            "target identity mismatch was not fail-open");
    require(result.stats.fallback_source_queue == 1u,
            "unverified source queue was not fail-open");
    require(result.stats.fallback_span_or_order == 2u,
            "unsafe or reversed bracket was not fail-open");
    require(result.stats.oracle_calls == 7u, "oracle call count mismatch");
    require(result.stats.oracle_prp_checks == 20u,
            "oracle verification cost mismatch");
    require(result.stats.oracle_qualifying_records == 2u,
            "oracle qualifying count mismatch");
    require(result.stats.prp_avoided == 3u,
            "avoided PRP count mismatch");
    require(result.stats.prp_avoided + result.stats.oracle_prp_checks ==
                exhaustive_prp_checks,
            "avoided plus verified PRP conservation mismatch");

    require(oracle.calls.size() == 7u, "oracle was not called per fallback");
    require(std::find(oracle.calls.begin(), oracle.calls.end(), 1u) ==
                oracle.calls.end(),
            "certified record reached the oracle");
    require(std::find(oracle.calls.begin(), oracle.calls.end(), 5u) !=
                oracle.calls.end(),
            "boundary record disappeared before oracle examination");

    for (std::size_t index = 0u; index < result.terminal_ledger.size(); ++index) {
      const gate::TerminalRecord& terminal = result.terminal_ledger[index];
      require(terminal.ordinal == index, "ordered terminal ordinal changed");
      const auto expected = exhaustive_answer.find(terminal.work_id);
      require(expected != exhaustive_answer.end(), "missing oracle answer");
      if (terminal.kind == gate::TerminalKind::certified_below_target) {
        require(terminal.work_id == 1u && !terminal.qualifies &&
                    terminal.prp_avoided == 3u,
                "wrong certified terminal");
      } else {
        require(terminal.qualifies == expected->second,
                "fallback terminal differs from exhaustive oracle");
      }
    }

    FixtureOracle replay_oracle(truths);
    const gate::GateResult replay = gate::apply(records, config, replay_oracle);
    compare_replays(result, replay);

    std::cout << "D23N_MINIMUM_MERIT_BRACKET_GATE status=PASS"
              << " records=" << result.stats.records_seen
              << " certified_rejections=" << result.stats.certified_rejections
              << " oracle_calls=" << result.stats.oracle_calls
              << " prp_avoided=" << result.stats.prp_avoided
              << " oracle_prp_checks=" << result.stats.oracle_prp_checks
              << " qualifying_fallbacks="
              << result.stats.oracle_qualifying_records << '\n';
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    std::cerr << "D23N_MINIMUM_MERIT_BRACKET_GATE status=FAIL reason="
              << error.what() << '\n';
    return EXIT_FAILURE;
  }
}

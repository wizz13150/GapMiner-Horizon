#include "riecoin_canary_gate.h"

#include <iostream>

int main() {
    RiecoinCanaryNetworkGate valid;
    valid.process_clean = valid.stage_exact = valid.network_completed = true;
    valid.work_matches = valid.counters_present = valid.pool_verified = true;
    valid.submitted = valid.accepted = 10;
    if (!valid.verified()) return 1;
    auto check = [&](auto mutate) { auto gate = valid; mutate(gate); return !gate.verified(); };
    const bool pass = check([](auto& g) { g.process_clean = false; }) &&
        check([](auto& g) { g.stage_exact = false; }) &&
        check([](auto& g) { g.network_completed = false; }) &&
        check([](auto& g) { g.work_matches = false; }) &&
        check([](auto& g) { g.counters_present = false; }) &&
        check([](auto& g) { g.pool_verified = false; }) &&
        check([](auto& g) { g.submitted = g.accepted = 0; }) &&
        check([](auto& g) { g.accepted = 9; }) &&
        check([](auto& g) { g.pending = 1; }) &&
        check([](auto& g) { g.rejected = 1; }) &&
        check([](auto& g) { g.stale = 1; }) &&
        check([](auto& g) { g.errors = 1; }) &&
        check([](auto& g) { g.unknown = 1; });
    auto stale = valid;
    stale.accepted = 9; stale.stale = 1;
    auto reject = valid;
    reject.accepted = 9; reject.rejected = 1;
    const auto drain_rejects = [&](auto mutate) { auto g = stale; mutate(g); return !g.safelyDrained(); };
    const bool drain_pass = valid.safelyDrained() && stale.safelyDrained() && !stale.verified() &&
        reject.safelyDrained() && !reject.verified() &&
        drain_rejects([](auto& g) { g.process_clean = false; }) &&
        drain_rejects([](auto& g) { g.network_completed = false; }) &&
        drain_rejects([](auto& g) { g.work_matches = false; }) &&
        drain_rejects([](auto& g) { g.counters_present = false; }) &&
        drain_rejects([](auto& g) { g.pending = 1; }) &&
        drain_rejects([](auto& g) { g.unknown = 1; }) &&
        drain_rejects([](auto& g) { g.errors = 1; }) &&
        drain_rejects([](auto& g) { g.accepted = 11; }) &&
        drain_rejects([](auto& g) { g.rejected = UINT64_MAX; }) &&
        drain_rejects([](auto& g) { g.stale = 0; });
    RiecoinHandoffGate handoff;
    handoff.process_clean = handoff.receipt_matches = handoff.counters_present = handoff.journaled = true;
    auto reject_handoff = [&](auto mutate) { auto gate = handoff; mutate(gate); return !gate.verified(); };
    const bool handoff_pass = handoff.verified() &&
        reject_handoff([](auto& g) { g.process_clean = false; }) &&
        reject_handoff([](auto& g) { g.receipt_matches = false; }) &&
        reject_handoff([](auto& g) { g.counters_present = false; }) &&
        reject_handoff([](auto& g) { g.journaled = false; }) &&
        reject_handoff([](auto& g) { g.pending = 1; }) &&
        reject_handoff([](auto& g) { g.unknown = 1; }) &&
        reject_handoff([](auto& g) { g.errors = 1; });
    std::cout << "Riecoin canary/handoff/rollback gates: " << (pass && handoff_pass && drain_pass ? "PASS" : "FAIL") << '\n';
    return pass && handoff_pass && drain_pass ? 0 : 1;
}

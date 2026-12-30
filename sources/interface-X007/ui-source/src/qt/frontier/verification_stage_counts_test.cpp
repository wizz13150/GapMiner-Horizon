#include "verification_stage_counts.h"
#include <array>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

static FrontierVerificationStageCounts scan(const std::vector<int>& states)
{
    FrontierVerificationStageCounts result;
    for (int stage : states) {
        if (stage == -99) { ++result.chainErrors; continue; }
        if (std::abs(stage) >= 2) ++result.hostValidated;
        if (std::abs(stage) >= 4) ++result.submitted;
        if (stage == 5) ++result.pendingCanonical;
        if (stage < 0) ++result.rejected;
    }
    return result;
}

static bool equal(const FrontierVerificationStageCounts& a,
                  const FrontierVerificationStageCounts& b)
{
    return a.hostValidated == b.hostValidated && a.submitted == b.submitted &&
        a.pendingCanonical == b.pendingCanonical && a.rejected == b.rejected &&
        a.chainErrors == b.chainErrors;
}

int main()
{
    constexpr std::array<int, 12> stages{0, 1, 2, 3, 4, 5, -1, -2, -3, -4, -5, -99};
    unsigned checks = 0;
    for (int old : stages) for (int next : stages) {
        auto counts = scan({old});
        counts.transition(old, next);
        if (!equal(counts, scan({next}))) return 1;
        ++checks;
        counts.transition(next, next); // Duplicate event changes nothing.
        if (!equal(counts, scan({next}))) return 2;
        ++checks;
    }
    std::mt19937 generator(0xa432026u);
    for (std::size_t size : {1u, 10u, 10000u}) {
        std::vector<int> states(size, 0);
        FrontierVerificationStageCounts counts;
        for (unsigned event = 0; event < 10000; ++event) {
            const std::size_t id = generator() % size;
            const int next = stages[generator() % stages.size()];
            counts.transition(states[id], next);
            states[id] = next;
            if (!equal(counts, scan(states))) return 3;
            ++checks;
        }
        counts = {}; // Run/session reset must reset both representations.
        states.assign(size, 0);
        if (!equal(counts, scan(states))) return 4;
        ++checks;
    }
    std::cout << "verification_stage_counts checks=" << checks << " errors=0\n";
}

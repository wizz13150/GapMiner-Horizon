#pragma once

// Display-only aggregate of the existing per-result verification states.
// State ownership/ordering and all authoritative journal records stay outside.
struct FrontierVerificationStageCounts {
    int hostValidated = 0;
    int submitted = 0;
    int pendingCanonical = 0;
    int rejected = 0;
    int chainErrors = 0;

    void transition(int previous, int next)
    {
        if (previous == next) return;
        contribute(previous, -1);
        contribute(next, 1);
    }

private:
    // Legal stored states are 0, +/-1..5 and -99 (broken chain).
    void contribute(int stage, int delta)
    {
        if (stage == -99) { chainErrors += delta; return; }
        const int magnitude = stage < 0 ? -stage : stage;
        if (magnitude >= 2) hostValidated += delta;
        if (magnitude >= 4) submitted += delta;
        if (stage == 5) pendingCanonical += delta;
        if (stage < 0) rejected += delta;
    }
};

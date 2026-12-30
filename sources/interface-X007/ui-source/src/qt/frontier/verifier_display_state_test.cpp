#include "verifier_display_state.h"

#include <cstdlib>
#include <iostream>

namespace {
void Require(bool condition, const char* message)
{
    if (!condition) {
        std::cerr << "verifier_display_state_test: " << message << '\n';
        std::exit(1);
    }
}
}

int main()
{
    FrontierVerifierProgress exactTwo;
    exactTwo.sessionClaimed = 2;
    exactTwo.sessionVerified = 2;
    exactTwo.sessionExact = 2;
    exactTwo.sourceSeenTotal = 2;
    exactTwo.immutableReceiptTotal = 2;
    Require(FrontierVerifierDisplay(true, false, true, "stopped", exactTwo) ==
                FrontierVerifierDisplayState::SealedArchive,
            "stopped exact 2/2 must remain visible as a sealed archive");
    Require(FrontierVerifierDisplay(true, true, false, "running", exactTwo) ==
                FrontierVerifierDisplayState::Online,
            "live verifier must be online");
    exactTwo.immutableReceiptTotal = 1;
    Require(FrontierVerifierDisplay(true, false, true, "stopped", exactTwo) ==
                FrontierVerifierDisplayState::Unavailable,
            "incomplete archive must not be promoted");
    std::cout << "VERIFIER_DISPLAY_STATE status=PASS cases=3\n";
    return 0;
}

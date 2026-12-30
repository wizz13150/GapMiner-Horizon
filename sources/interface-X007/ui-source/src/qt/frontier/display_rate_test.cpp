#include "display_rate.h"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <optional>

namespace {
void Require(bool condition, const char* message)
{
    if (!condition) {
        std::cerr << "display_rate_test: " << message << '\n';
        std::exit(1);
    }
}
}

int main()
{
    using O = std::optional<double>;
    Require(!FrontierDisplayedRate({}, {}).has_value(), "missing remains missing");
    Require(FrontierDisplayedRate(O{0.0}, {}).value() == 0.0,
            "zero window remains zero without producer rate");
    Require(std::abs(FrontierDisplayedRate(O{0.0}, O{1714.14}).value() - 1714.14) < 1e-9,
            "positive producer rate must survive a zero heartbeat window");
    Require(std::abs(FrontierDisplayedRate(O{1600.0}, O{1714.14}).value() - 1600.0) < 1e-9,
            "positive durable window remains authoritative");
    Require(std::abs(FrontierDisplayedRate({}, O{333.47}).value() - 333.47) < 1e-9,
            "producer rate is used before a window exists");
    std::cout << "DISPLAY_RATE status=PASS cases=5\n";
    return 0;
}

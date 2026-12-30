#pragma once

#include <optional>

// A zero counter-window sample means that no durable counter advanced during
// this heartbeat.  It must not hide a positive producer-emitted E2E rate for
// a long-running GPU slice whose durable result is only committed at the end.
inline std::optional<double> FrontierDisplayedRate(
    const std::optional<double>& windowRate,
    const std::optional<double>& emittedRate)
{
    if (windowRate && *windowRate > 0.0) return windowRate;
    if (emittedRate) return emittedRate;
    return windowRate;
}

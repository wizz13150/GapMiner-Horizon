"""Fail-safe, UUID-bound GPU controller support for GapMiner."""

from .controller import (
    ActionResult,
    AdaptiveClockDecision,
    AdaptiveClockStateMachine,
    ClockPolicy,
    ControllerConfig,
    DeviceConfig,
    GpuController,
    GpuTelemetry,
    ThermalHysteresis,
    load_config,
    parse_config,
)

__all__ = [
    "ActionResult",
    "AdaptiveClockDecision",
    "AdaptiveClockStateMachine",
    "ClockPolicy",
    "ControllerConfig",
    "DeviceConfig",
    "GpuController",
    "GpuTelemetry",
    "ThermalHysteresis",
    "load_config",
    "parse_config",
]

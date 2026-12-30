"""Offline-only hardware autotuner semantics for R-20260828-001.

This package intentionally has no hardware, process, miner, network, or vendor
API adapter.  It is safe to import in tests and replay tools.
"""

from .frontier import FrontierConstraints, OperatingWindow, ParetoFrontier
from .plant import DeterministicThermalPlant, PlantParameters, PlantState
from .policy import PredictiveSafetyPolicy, WorkOnlyProjection
from .replay import ReplayPoint, ReplayResult, run_replay
from .types import (
    ControlProfile,
    DeviceBounds,
    NumericBounds,
    PolicyDecision,
    SafetyLimits,
    TelemetryFrame,
)

__all__ = [
    "ControlProfile",
    "DeterministicThermalPlant",
    "DeviceBounds",
    "FrontierConstraints",
    "NumericBounds",
    "OperatingWindow",
    "ParetoFrontier",
    "PlantParameters",
    "PlantState",
    "PolicyDecision",
    "PredictiveSafetyPolicy",
    "ReplayPoint",
    "ReplayResult",
    "SafetyLimits",
    "TelemetryFrame",
    "WorkOnlyProjection",
    "run_replay",
]

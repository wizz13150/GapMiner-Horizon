"""Workload-conditioned, non-scalarized verified operating frontiers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

from .types import TelemetryFrame, finite, optional_finite


@dataclass(frozen=True, slots=True)
class FrontierConstraints:
    max_temperature_c: float
    minimum_coverage: float = 1.0
    minimum_precision: float = 1.0
    max_fan_noise_proxy: float | None = None
    max_average_voltage_mv: float | None = None
    reject_any_throttle: bool = True

    def __post_init__(self) -> None:
        finite(self.max_temperature_c, "max_temperature_c")
        for name in ("minimum_coverage", "minimum_precision"):
            value = finite(getattr(self, name), name)
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be in [0,1]")
        optional_finite(self.max_fan_noise_proxy, "max_fan_noise_proxy")
        optional_finite(self.max_average_voltage_mv, "max_average_voltage_mv")


@dataclass(frozen=True, slots=True)
class OperatingWindow:
    device_id: str
    workload_id: str
    profile_id: str
    duration_s: float
    verified_useful_yield: float
    e2e_work_units: float
    energy_j: float
    average_power_w: float
    max_temperature_c: float
    average_voltage_mv: float | None
    fan_noise_proxy: float | None
    thermal_stress: float
    coverage: float = 1.0
    precision: float = 1.0
    instability_events: int = 0
    throttle_seconds: float = 0.0
    stale_samples: int = 0
    exactness_verified: bool = True
    conservation_ok: bool = True

    def __post_init__(self) -> None:
        if not self.device_id or not self.workload_id or not self.profile_id:
            raise ValueError("device, workload and profile identities must be non-empty")
        for name in (
            "duration_s",
            "verified_useful_yield",
            "e2e_work_units",
            "energy_j",
            "average_power_w",
            "max_temperature_c",
            "thermal_stress",
            "coverage",
            "precision",
            "throttle_seconds",
        ):
            finite(getattr(self, name), name)
        optional_finite(self.average_voltage_mv, "average_voltage_mv")
        optional_finite(self.fan_noise_proxy, "fan_noise_proxy")
        if self.duration_s <= 0:
            raise ValueError("duration_s must be positive")
        if min(self.verified_useful_yield, self.e2e_work_units, self.energy_j) < 0:
            raise ValueError("work and energy must be non-negative")
        if not 0 <= self.coverage <= 1 or not 0 <= self.precision <= 1:
            raise ValueError("coverage and precision must be in [0,1]")
        if self.instability_events < 0 or self.stale_samples < 0 or self.throttle_seconds < 0:
            raise ValueError("failure counters must be non-negative")

    @property
    def useful_yield_per_second(self) -> float:
        return self.verified_useful_yield / self.duration_s

    @property
    def e2e_throughput_per_second(self) -> float:
        return self.e2e_work_units / self.duration_s

    @property
    def joules_per_useful_yield(self) -> float:
        return self.energy_j / self.verified_useful_yield if self.verified_useful_yield else math.inf

    @property
    def support_signature(self) -> tuple[str, ...]:
        optional = []
        if self.average_voltage_mv is not None:
            optional.append("voltage")
        if self.fan_noise_proxy is not None:
            optional.append("fan_noise")
        return tuple(optional)

    def violations(self, constraints: FrontierConstraints) -> tuple[str, ...]:
        failures: list[str] = []
        if not self.exactness_verified or self.instability_events:
            failures.append("exactness/stability")
        if not self.conservation_ok:
            failures.append("conservation")
        if self.stale_samples:
            failures.append("stale telemetry")
        if constraints.reject_any_throttle and self.throttle_seconds > 0:
            failures.append("hardware throttle")
        if self.max_temperature_c > constraints.max_temperature_c:
            failures.append("temperature")
        if self.coverage < constraints.minimum_coverage:
            failures.append("coverage")
        if self.precision < constraints.minimum_precision:
            failures.append("precision")
        if (
            constraints.max_fan_noise_proxy is not None
            and self.fan_noise_proxy is not None
            and self.fan_noise_proxy > constraints.max_fan_noise_proxy
        ):
            failures.append("fan noise")
        if (
            constraints.max_average_voltage_mv is not None
            and self.average_voltage_mv is not None
            and self.average_voltage_mv > constraints.max_average_voltage_mv
        ):
            failures.append("voltage")
        if self.verified_useful_yield <= 0:
            failures.append("zero verified yield")
        return tuple(failures)

    @classmethod
    def from_frames(
        cls,
        profile_id: str,
        frames: Iterable[TelemetryFrame],
        *,
        coverage: float = 1.0,
        precision: float = 1.0,
        stale_samples: int = 0,
    ) -> "OperatingWindow":
        rows = tuple(frames)
        if not rows:
            raise ValueError("at least one telemetry frame is required")
        device_ids = {row.device_id for row in rows}
        workload_ids = {row.workload_id for row in rows}
        if len(device_ids) != 1 or len(workload_ids) != 1:
            raise ValueError("an operating window cannot mix device or workload identities")
        duration = sum(row.interval_s for row in rows)
        voltages = [row.voltage_mv for row in rows]
        noises = [row.fan_noise_proxy for row in rows]
        average_voltage = (
            sum(float(value) * row.interval_s for value, row in zip(voltages, rows)) / duration
            if all(value is not None for value in voltages)
            else None
        )
        average_noise = (
            sum(float(value) * row.interval_s for value, row in zip(noises, rows)) / duration
            if all(value is not None for value in noises)
            else None
        )
        energy = sum(row.energy_j for row in rows)
        return cls(
            device_id=rows[0].device_id,
            workload_id=rows[0].workload_id,
            profile_id=profile_id,
            duration_s=duration,
            verified_useful_yield=sum(row.verified_useful_yield for row in rows),
            e2e_work_units=sum(row.e2e_work_units for row in rows),
            energy_j=energy,
            average_power_w=energy / duration,
            max_temperature_c=max(row.temperature_c for row in rows),
            average_voltage_mv=average_voltage,
            fan_noise_proxy=average_noise,
            thermal_stress=sum(row.thermal_stress for row in rows),
            coverage=coverage,
            precision=precision,
            instability_events=sum(row.instability_events for row in rows),
            throttle_seconds=sum(row.interval_s for row in rows if row.throttled),
            stale_samples=stale_samples,
            exactness_verified=all(row.exactness_verified for row in rows),
            conservation_ok=all(row.conservation_ok for row in rows),
        )


@dataclass(frozen=True, slots=True)
class FrontierUpdate:
    accepted: bool
    reason: str
    removed_profile_ids: tuple[str, ...] = ()


def dominates(left: OperatingWindow, right: OperatingWindow) -> bool:
    if (left.device_id, left.workload_id) != (right.device_id, right.workload_id):
        return False
    # Missing legacy sensors are not silently treated as zeros.  Windows with
    # different observed dimensions remain incomparable rather than producing
    # a false Pareto win.
    if left.support_signature != right.support_signature:
        return False
    maximize_left = [
        left.useful_yield_per_second,
        left.e2e_throughput_per_second,
        left.coverage,
        left.precision,
    ]
    maximize_right = [
        right.useful_yield_per_second,
        right.e2e_throughput_per_second,
        right.coverage,
        right.precision,
    ]
    minimize_left = [
        left.joules_per_useful_yield,
        left.average_power_w,
        left.max_temperature_c,
        left.thermal_stress,
    ]
    minimize_right = [
        right.joules_per_useful_yield,
        right.average_power_w,
        right.max_temperature_c,
        right.thermal_stress,
    ]
    if left.average_voltage_mv is not None:
        minimize_left.append(left.average_voltage_mv)
        minimize_right.append(float(right.average_voltage_mv))
    if left.fan_noise_proxy is not None:
        minimize_left.append(left.fan_noise_proxy)
        minimize_right.append(float(right.fan_noise_proxy))
    no_worse = all(a >= b - 1e-12 for a, b in zip(maximize_left, maximize_right)) and all(
        a <= b + 1e-12 for a, b in zip(minimize_left, minimize_right)
    )
    strictly_better = any(a > b + 1e-12 for a, b in zip(maximize_left, maximize_right)) or any(
        a < b - 1e-12 for a, b in zip(minimize_left, minimize_right)
    )
    return no_worse and strictly_better


class ParetoFrontier:
    def __init__(self, constraints: FrontierConstraints) -> None:
        self.constraints = constraints
        self._windows: dict[tuple[str, str], list[OperatingWindow]] = {}

    def add(self, window: OperatingWindow) -> FrontierUpdate:
        failures = window.violations(self.constraints)
        if failures:
            return FrontierUpdate(False, "constraint failure: " + ", ".join(failures))
        key = (window.device_id, window.workload_id)
        current = self._windows.setdefault(key, [])
        if any(existing.profile_id == window.profile_id for existing in current):
            return FrontierUpdate(False, "duplicate profile identity")
        if any(dominates(existing, window) for existing in current):
            return FrontierUpdate(False, "dominated by existing verified profile")
        removed = tuple(existing.profile_id for existing in current if dominates(window, existing))
        current[:] = [existing for existing in current if existing.profile_id not in removed]
        current.append(window)
        current.sort(key=lambda item: item.profile_id)
        return FrontierUpdate(True, "verified non-dominated profile", removed)

    def points(self, device_id: str, workload_id: str) -> tuple[OperatingWindow, ...]:
        return tuple(self._windows.get((device_id, workload_id), ()))


"""Typed, device-neutral control and telemetry objects.

The types encode capabilities explicitly.  An absent vendor capability is not
silently emulated, and an unsupported field may only retain its baseline value.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


def finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def optional_finite(value: float | None, name: str) -> float | None:
    return None if value is None else finite(value, name)


@dataclass(frozen=True, slots=True)
class NumericBounds:
    minimum: float
    maximum: float
    step: float
    max_rise_per_second: float
    max_fall_per_second: float

    def __post_init__(self) -> None:
        minimum = finite(self.minimum, "minimum")
        maximum = finite(self.maximum, "maximum")
        step = finite(self.step, "step")
        rise = finite(self.max_rise_per_second, "max_rise_per_second")
        fall = finite(self.max_fall_per_second, "max_fall_per_second")
        if minimum > maximum:
            raise ValueError("minimum must not exceed maximum")
        if step <= 0 or rise <= 0 or fall <= 0:
            raise ValueError("step and ramp rates must be positive")

    def validate(self, value: float, name: str) -> float:
        result = finite(value, name)
        if result < self.minimum - 1e-9 or result > self.maximum + 1e-9:
            raise ValueError(
                f"{name}={result:g} is outside [{self.minimum:g},{self.maximum:g}]"
            )
        steps = (result - self.minimum) / self.step
        if abs(steps - round(steps)) > 1e-8:
            raise ValueError(f"{name}={result:g} is not on the supported {self.step:g} step")
        return result

    def rate_limit(self, current: float, target: float, seconds: float) -> float:
        current = self.validate(current, "current")
        target = self.validate(target, "target")
        seconds = finite(seconds, "seconds")
        if seconds < 0:
            raise ValueError("seconds must be non-negative")
        if target >= current:
            limited = min(target, current + self.max_rise_per_second * seconds)
            steps = math.floor((limited - self.minimum) / self.step + 1e-12)
        else:
            limited = max(target, current - self.max_fall_per_second * seconds)
            steps = math.ceil((limited - self.minimum) / self.step - 1e-12)
        quantized = self.minimum + steps * self.step
        if target >= current:
            quantized = min(quantized, target)
        else:
            quantized = max(quantized, target)
        return min(max(quantized, self.minimum), self.maximum)


@dataclass(frozen=True, slots=True)
class ControlProfile:
    profile_id: str
    work_fraction: float
    power_limit_w: float | None = None
    clock_cap_mhz: float | None = None
    voltage_offset_mv: float | None = None
    fan_percent: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.profile_id, str) or not self.profile_id.strip():
            raise ValueError("profile_id must be non-empty")
        work = finite(self.work_fraction, "work_fraction")
        if not 0.0 <= work <= 1.0:
            raise ValueError("work_fraction must be in [0,1]")
        for name in (
            "power_limit_w",
            "clock_cap_mhz",
            "voltage_offset_mv",
            "fan_percent",
        ):
            optional_finite(getattr(self, name), name)

    def with_work(self, work_fraction: float, *, profile_id: str | None = None) -> "ControlProfile":
        return ControlProfile(
            profile_id=profile_id or self.profile_id,
            work_fraction=work_fraction,
            power_limit_w=self.power_limit_w,
            clock_cap_mhz=self.clock_cap_mhz,
            voltage_offset_mv=self.voltage_offset_mv,
            fan_percent=self.fan_percent,
        )


@dataclass(frozen=True, slots=True)
class DeviceBounds:
    device_id: str
    baseline: ControlProfile
    power_limit_w: NumericBounds | None = None
    clock_cap_mhz: NumericBounds | None = None
    voltage_offset_mv: NumericBounds | None = None
    fan_percent: NumericBounds | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.device_id, str) or not self.device_id.strip():
            raise ValueError("device_id must be non-empty")
        self.validate_profile(self.baseline)

    def validate_profile(self, profile: ControlProfile) -> None:
        if not isinstance(profile, ControlProfile):
            raise TypeError("profile must be a ControlProfile")
        for name in (
            "power_limit_w",
            "clock_cap_mhz",
            "voltage_offset_mv",
            "fan_percent",
        ):
            value = getattr(profile, name)
            capability = getattr(self, name)
            baseline_value = getattr(self.baseline, name)
            if capability is None:
                if value != baseline_value:
                    raise ValueError(
                        f"{name} is unsupported; only baseline value {baseline_value!r} is valid"
                    )
            elif value is not None:
                capability.validate(value, name)

    def capability_signature(self) -> tuple[str, ...]:
        return tuple(
            name
            for name in (
                "power_limit_w",
                "clock_cap_mhz",
                "voltage_offset_mv",
                "fan_percent",
            )
            if getattr(self, name) is not None
        )


@dataclass(frozen=True, slots=True)
class TelemetryFrame:
    device_id: str
    workload_id: str
    observed_at_s: float
    interval_s: float
    temperature_c: float
    sink_temperature_c: float
    power_w: float
    energy_j: float
    verified_useful_yield: float
    e2e_work_units: float
    clock_mhz: float | None
    voltage_mv: float | None
    fan_percent: float | None
    fan_noise_proxy: float | None
    thermal_stress: float
    instability_events: int = 0
    throttled: bool = False
    exactness_verified: bool = True
    conservation_ok: bool = True

    def __post_init__(self) -> None:
        if not self.device_id or not self.workload_id:
            raise ValueError("device_id and workload_id must be non-empty")
        for name in (
            "observed_at_s",
            "interval_s",
            "temperature_c",
            "sink_temperature_c",
            "power_w",
            "energy_j",
            "verified_useful_yield",
            "e2e_work_units",
            "thermal_stress",
        ):
            finite(getattr(self, name), name)
        for name in ("clock_mhz", "voltage_mv", "fan_percent", "fan_noise_proxy"):
            optional_finite(getattr(self, name), name)
        if self.interval_s <= 0:
            raise ValueError("interval_s must be positive")
        if self.energy_j < 0 or self.verified_useful_yield < 0 or self.e2e_work_units < 0:
            raise ValueError("energy and work counters must be non-negative")
        if isinstance(self.instability_events, bool) or self.instability_events < 0:
            raise ValueError("instability_events must be a non-negative integer")


@dataclass(frozen=True, slots=True)
class SafetyLimits:
    release_temperature_c: float
    soft_temperature_c: float
    hard_temperature_c: float
    stale_after_seconds: float
    forecast_horizon_seconds: float
    work_ramp_up_per_second: float
    work_ramp_down_per_second: float
    minimum_increase_dwell_seconds: float

    def __post_init__(self) -> None:
        for name in (
            "release_temperature_c",
            "soft_temperature_c",
            "hard_temperature_c",
            "stale_after_seconds",
            "forecast_horizon_seconds",
            "work_ramp_up_per_second",
            "work_ramp_down_per_second",
            "minimum_increase_dwell_seconds",
        ):
            finite(getattr(self, name), name)
        if not self.release_temperature_c < self.soft_temperature_c < self.hard_temperature_c:
            raise ValueError("temperature limits must satisfy release < soft < hard")
        if self.stale_after_seconds <= 0 or self.forecast_horizon_seconds < 0:
            raise ValueError("stale timeout must be positive and forecast horizon non-negative")
        if self.work_ramp_up_per_second <= 0 or self.work_ramp_down_per_second <= 0:
            raise ValueError("work ramp rates must be positive")
        if self.minimum_increase_dwell_seconds < 0:
            raise ValueError("minimum increase dwell must be non-negative")


@dataclass(frozen=True, slots=True)
class PolicyDecision:
    action: ControlProfile
    mode: str
    reason: str
    source_age_s: float | None
    forecast_temperature_c: float | None
    emergency: bool = False

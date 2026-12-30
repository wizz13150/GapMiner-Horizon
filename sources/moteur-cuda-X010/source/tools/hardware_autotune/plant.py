"""Deterministic two-node thermal/electrical plant for offline falsification."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .types import ControlProfile, DeviceBounds, TelemetryFrame, finite


@dataclass(frozen=True, slots=True)
class PlantParameters:
    device_id: str
    workload_id: str
    ambient_temperature_c: float
    initial_core_temperature_c: float
    initial_sink_temperature_c: float
    core_heat_capacity_j_per_c: float
    sink_heat_capacity_j_per_c: float
    core_to_sink_resistance_c_per_w: float
    sink_to_ambient_resistance_c_per_w: float
    fan_cooling_gain: float
    idle_power_w: float
    dynamic_power_w: float
    base_clock_mhz: float
    base_voltage_mv: float
    base_verified_yield_per_s: float
    base_e2e_work_units_per_s: float
    throttle_temperature_c: float
    throttle_rate_factor: float = 0.70
    minimum_stable_voltage_offset_mv: float = -100.0
    required_mv_per_extra_mhz: float = 0.10
    thermal_stress_reference_c: float = 70.0

    def __post_init__(self) -> None:
        if not self.device_id or not self.workload_id:
            raise ValueError("device_id and workload_id must be non-empty")
        for name in self.__dataclass_fields__:
            if name in {"device_id", "workload_id"}:
                continue
            finite(getattr(self, name), name)
        for name in (
            "core_heat_capacity_j_per_c",
            "sink_heat_capacity_j_per_c",
            "core_to_sink_resistance_c_per_w",
            "sink_to_ambient_resistance_c_per_w",
            "idle_power_w",
            "dynamic_power_w",
            "base_clock_mhz",
            "base_voltage_mv",
            "base_verified_yield_per_s",
            "base_e2e_work_units_per_s",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.fan_cooling_gain < 0:
            raise ValueError("fan_cooling_gain must be non-negative")
        if not 0 < self.throttle_rate_factor <= 1:
            raise ValueError("throttle_rate_factor must be in (0,1]")


@dataclass(slots=True)
class PlantState:
    elapsed_s: float
    core_temperature_c: float
    sink_temperature_c: float
    cumulative_energy_j: float = 0.0
    cumulative_verified_yield: float = 0.0
    cumulative_e2e_work_units: float = 0.0
    instability_events: int = 0


class DeterministicThermalPlant:
    """A deliberately small two-node RC model, not a hardware safety claim.

    The model exists to expose controller errors under known inertia, lag,
    bounds and stability surfaces.  Promotion requires calibration and real
    read-only telemetry later; this synthetic model cannot certify hardware.
    """

    def __init__(self, parameters: PlantParameters, bounds: DeviceBounds) -> None:
        if parameters.device_id != bounds.device_id:
            raise ValueError("plant and bounds device identities differ")
        self.parameters = parameters
        self.bounds = bounds
        self.state = PlantState(
            elapsed_s=0.0,
            core_temperature_c=parameters.initial_core_temperature_c,
            sink_temperature_c=parameters.initial_sink_temperature_c,
        )

    def reset(self) -> None:
        p = self.parameters
        self.state = PlantState(
            elapsed_s=0.0,
            core_temperature_c=p.initial_core_temperature_c,
            sink_temperature_c=p.initial_sink_temperature_c,
        )

    def _resolved(self, profile: ControlProfile) -> tuple[float, float, float, float | None]:
        self.bounds.validate_profile(profile)
        baseline = self.bounds.baseline
        clock = profile.clock_cap_mhz or baseline.clock_cap_mhz or self.parameters.base_clock_mhz
        voltage_offset = (
            profile.voltage_offset_mv
            if profile.voltage_offset_mv is not None
            else baseline.voltage_offset_mv or 0.0
        )
        fan = profile.fan_percent
        if fan is None:
            fan = baseline.fan_percent
        power_limit = profile.power_limit_w
        if power_limit is None:
            power_limit = baseline.power_limit_w
        return float(clock), float(voltage_offset), float(fan) if fan is not None else math.nan, power_limit

    def step(self, profile: ControlProfile, interval_s: float) -> TelemetryFrame:
        interval_s = finite(interval_s, "interval_s")
        if not 0 < interval_s <= 60:
            raise ValueError("interval_s must be in (0,60]")
        p = self.parameters
        clock, voltage_offset, requested_fan, power_limit = self._resolved(profile)
        voltage_mv = p.base_voltage_mv + voltage_offset
        if voltage_mv <= 0:
            raise ValueError("resolved voltage must be positive")
        clock_ratio = clock / p.base_clock_mhz
        voltage_ratio = voltage_mv / p.base_voltage_mv
        dynamic_power = (
            p.dynamic_power_w
            * profile.work_fraction
            * max(clock_ratio, 0.0)
            * voltage_ratio**2
        )
        raw_power = p.idle_power_w + dynamic_power
        power_w = min(raw_power, power_limit) if power_limit is not None else raw_power

        fan_percent = requested_fan
        if not math.isfinite(fan_percent):
            fan_percent = min(max(25.0 + 2.0 * (self.state.core_temperature_c - 50.0), 25.0), 100.0)
        fan_fraction = fan_percent / 100.0
        sink_resistance = p.sink_to_ambient_resistance_c_per_w / (
            1.0 + p.fan_cooling_gain * fan_fraction
        )

        previous_core = self.state.core_temperature_c
        substeps = max(1, math.ceil(interval_s / 0.25))
        dt = interval_s / substeps
        for _ in range(substeps):
            core_to_sink_w = (
                self.state.core_temperature_c - self.state.sink_temperature_c
            ) / p.core_to_sink_resistance_c_per_w
            sink_to_ambient_w = (
                self.state.sink_temperature_c - p.ambient_temperature_c
            ) / sink_resistance
            self.state.core_temperature_c += (
                power_w - core_to_sink_w
            ) * dt / p.core_heat_capacity_j_per_c
            self.state.sink_temperature_c += (
                core_to_sink_w - sink_to_ambient_w
            ) * dt / p.sink_heat_capacity_j_per_c

        throttled = self.state.core_temperature_c >= p.throttle_temperature_c
        rate_factor = p.throttle_rate_factor if throttled else 1.0
        required_offset = p.minimum_stable_voltage_offset_mv + max(
            0.0, clock - p.base_clock_mhz
        ) * p.required_mv_per_extra_mhz
        stable = voltage_offset + 1e-9 >= required_offset
        instability_events = 0 if stable or profile.work_fraction == 0 else 1
        e2e_rate = p.base_e2e_work_units_per_s * profile.work_fraction * clock_ratio * rate_factor
        useful_rate = p.base_verified_yield_per_s * profile.work_fraction * clock_ratio * rate_factor
        if instability_events:
            useful_rate = 0.0
        energy_j = power_w * interval_s
        e2e_work_units = max(0.0, e2e_rate * interval_s)
        verified_yield = max(0.0, useful_rate * interval_s)
        temperature_delta = abs(self.state.core_temperature_c - previous_core)
        thermal_stress = (
            max(0.0, self.state.core_temperature_c - p.thermal_stress_reference_c) / 10.0
        ) ** 2 * interval_s + temperature_delta / 10.0
        fan_noise_proxy = fan_fraction**3

        self.state.elapsed_s += interval_s
        self.state.cumulative_energy_j += energy_j
        self.state.cumulative_e2e_work_units += e2e_work_units
        self.state.cumulative_verified_yield += verified_yield
        self.state.instability_events += instability_events
        return TelemetryFrame(
            device_id=p.device_id,
            workload_id=p.workload_id,
            observed_at_s=self.state.elapsed_s,
            interval_s=interval_s,
            temperature_c=self.state.core_temperature_c,
            sink_temperature_c=self.state.sink_temperature_c,
            power_w=power_w,
            energy_j=energy_j,
            verified_useful_yield=verified_yield,
            e2e_work_units=e2e_work_units,
            clock_mhz=clock,
            voltage_mv=voltage_mv,
            fan_percent=fan_percent,
            fan_noise_proxy=fan_noise_proxy,
            thermal_stress=thermal_stress,
            instability_events=instability_events,
            throttled=throttled,
            exactness_verified=not instability_events,
            conservation_ok=not instability_events,
        )

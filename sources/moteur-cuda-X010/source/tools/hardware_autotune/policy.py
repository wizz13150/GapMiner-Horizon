"""Pure safety projections; no actuator or telemetry collector exists here."""

from __future__ import annotations

import math

from .types import (
    ControlProfile,
    DeviceBounds,
    PolicyDecision,
    SafetyLimits,
    TelemetryFrame,
    finite,
)


class WorkOnlyProjection:
    """Best-part-is-no-part route: preserve firmware settings, shape work only."""

    def __init__(self, bounds: DeviceBounds) -> None:
        self.bounds = bounds

    def project(self, requested: ControlProfile) -> ControlProfile:
        # Validate the requested work fraction but deliberately discard all
        # requested hardware settings.  The physical baseline remains exact.
        if not 0.0 <= requested.work_fraction <= 1.0:
            raise ValueError("work_fraction must be in [0,1]")
        baseline = self.bounds.baseline
        return ControlProfile(
            profile_id=f"work-only:{requested.profile_id}",
            work_fraction=requested.work_fraction,
            power_limit_w=baseline.power_limit_w,
            clock_cap_mhz=baseline.clock_cap_mhz,
            voltage_offset_mv=baseline.voltage_offset_mv,
            fan_percent=baseline.fan_percent,
        )


class PredictiveSafetyPolicy:
    """A hard supervisor around an arbitrary proposed profile.

    This is not the optimizer.  It is the invariant-preserving projection that
    every optimizer must pass through.  It uses a short temperature forecast,
    explicit freshness, a deadman action, minimum dwell and bounded ramps.
    """

    def __init__(
        self,
        bounds: DeviceBounds,
        limits: SafetyLimits,
        *,
        safe_profile: ControlProfile,
    ) -> None:
        bounds.validate_profile(safe_profile)
        if safe_profile.work_fraction != 0.0:
            raise ValueError("safe_profile must have zero work_fraction")
        self.bounds = bounds
        self.limits = limits
        self.safe_profile = safe_profile
        self._last_action = safe_profile
        self._last_frame: TelemetryFrame | None = None
        self._last_decision_s: float | None = None
        self._last_increase_s: float | None = None
        self._workload_id: str | None = None

    @property
    def last_action(self) -> ControlProfile:
        return self._last_action

    def _commit(
        self,
        now_s: float,
        telemetry: TelemetryFrame | None,
        decision: PolicyDecision,
    ) -> PolicyDecision:
        self._last_action = decision.action
        self._last_decision_s = now_s
        if telemetry is not None:
            self._last_frame = telemetry
            self._workload_id = telemetry.workload_id
        return decision

    def _deadman(
        self,
        now_s: float,
        telemetry: TelemetryFrame | None,
        reason: str,
        source_age_s: float | None,
        forecast: float | None = None,
    ) -> PolicyDecision:
        return self._commit(
            now_s,
            telemetry,
            PolicyDecision(
                action=self.safe_profile,
                mode="emergency",
                reason=reason,
                source_age_s=source_age_s,
                forecast_temperature_c=forecast,
                emergency=True,
            ),
        )

    def _rate_limited_profile(
        self,
        requested: ControlProfile,
        seconds: float,
        *,
        permit_increase: bool,
    ) -> ControlProfile:
        current = self._last_action
        if requested.work_fraction >= current.work_fraction:
            if permit_increase:
                work = min(
                    requested.work_fraction,
                    current.work_fraction + self.limits.work_ramp_up_per_second * seconds,
                )
            else:
                work = current.work_fraction
        else:
            work = max(
                requested.work_fraction,
                current.work_fraction - self.limits.work_ramp_down_per_second * seconds,
            )

        values: dict[str, float | None] = {}
        for name in (
            "power_limit_w",
            "clock_cap_mhz",
            "voltage_offset_mv",
            "fan_percent",
        ):
            capability = getattr(self.bounds, name)
            current_value = getattr(current, name)
            target_value = getattr(requested, name)
            if capability is None or current_value == target_value:
                values[name] = current_value
                continue
            if current_value is None or target_value is None:
                values[name] = target_value if permit_increase else current_value
                continue
            # Fan increase is protective and may proceed while other increases
            # are held.  A fan decrease follows the same dwell/ramp gate as an
            # increase in heat-producing controls.
            protective_fan_increase = name == "fan_percent" and target_value > current_value
            increasing_heat_control = name in {"power_limit_w", "clock_cap_mhz"} and target_value > current_value
            fan_decrease = name == "fan_percent" and target_value < current_value
            # Either voltage direction changes the stability surface.  A more
            # negative offset can cool a device but is not a protective action:
            # silent wrong answers are possible before a crash is observed.
            voltage_change = name == "voltage_offset_mv" and target_value != current_value
            if (increasing_heat_control or fan_decrease or voltage_change) and not permit_increase:
                values[name] = current_value
            elif protective_fan_increase or permit_increase or target_value < current_value:
                values[name] = capability.rate_limit(current_value, target_value, seconds)
            else:
                values[name] = current_value
        result = ControlProfile(
            profile_id=requested.profile_id,
            work_fraction=work,
            power_limit_w=values["power_limit_w"],
            clock_cap_mhz=values["clock_cap_mhz"],
            voltage_offset_mv=values["voltage_offset_mv"],
            fan_percent=values["fan_percent"],
        )
        self.bounds.validate_profile(result)
        return result

    def decide(
        self,
        *,
        now_s: float,
        telemetry: TelemetryFrame | None,
        requested: ControlProfile,
    ) -> PolicyDecision:
        now_s = finite(now_s, "now_s")
        self.bounds.validate_profile(requested)
        if self._last_decision_s is not None and now_s <= self._last_decision_s:
            raise ValueError("decision time must be strictly increasing")
        seconds = 0.0 if self._last_decision_s is None else now_s - self._last_decision_s

        if telemetry is None:
            return self._deadman(now_s, None, "telemetry missing; deadman safe profile", None)
        if telemetry.device_id != self.bounds.device_id:
            raise ValueError("telemetry device identity does not match policy bounds")
        source_age = now_s - telemetry.observed_at_s
        if source_age < -1e-9:
            raise ValueError("telemetry timestamp is in the future")
        if source_age > self.limits.stale_after_seconds:
            return self._deadman(
                now_s,
                telemetry,
                "telemetry stale; deadman safe profile",
                source_age,
            )
        if self._workload_id is not None and telemetry.workload_id != self._workload_id:
            self._last_frame = None
            self._last_increase_s = now_s
            return self._deadman(
                now_s,
                telemetry,
                "workload identity changed; recondition from safe profile",
                source_age,
            )
        if self._last_frame is not None and telemetry.observed_at_s <= self._last_frame.observed_at_s:
            # Repeated source timestamps are fresh only in wall-clock age, not
            # new evidence.  Hold or deadman; never increase from them.
            held = self._rate_limited_profile(self._last_action, seconds, permit_increase=False)
            return self._commit(
                now_s,
                telemetry,
                PolicyDecision(
                    action=held,
                    mode="hold",
                    reason="telemetry did not advance; no increase permitted",
                    source_age_s=source_age,
                    forecast_temperature_c=telemetry.temperature_c,
                ),
            )

        slope = 0.0
        if self._last_frame is not None:
            frame_dt = telemetry.observed_at_s - self._last_frame.observed_at_s
            if frame_dt > 0:
                slope = (telemetry.temperature_c - self._last_frame.temperature_c) / frame_dt
        forecast = telemetry.temperature_c + max(0.0, slope) * self.limits.forecast_horizon_seconds

        if (
            telemetry.temperature_c >= self.limits.hard_temperature_c
            or telemetry.throttled
            or telemetry.instability_events > 0
            or not telemetry.exactness_verified
            or not telemetry.conservation_ok
        ):
            reasons = []
            if telemetry.temperature_c >= self.limits.hard_temperature_c:
                reasons.append("hard temperature")
            if telemetry.throttled:
                reasons.append("hardware throttle")
            if telemetry.instability_events > 0 or not telemetry.exactness_verified:
                reasons.append("instability/exactness failure")
            if not telemetry.conservation_ok:
                reasons.append("conservation failure")
            return self._deadman(
                now_s,
                telemetry,
                ", ".join(reasons) + "; deadman safe profile",
                source_age,
                forecast,
            )

        if telemetry.temperature_c >= self.limits.soft_temperature_c or forecast >= self.limits.soft_temperature_c:
            target = self._last_action.with_work(
                max(
                    0.0,
                    self._last_action.work_fraction
                    - self.limits.work_ramp_down_per_second * seconds,
                ),
                profile_id=f"protect:{requested.profile_id}",
            )
            action = self._rate_limited_profile(target, seconds, permit_increase=False)
            return self._commit(
                now_s,
                telemetry,
                PolicyDecision(
                    action=action,
                    mode="protect",
                    reason="measured or forecast temperature reached soft envelope",
                    source_age_s=source_age,
                    forecast_temperature_c=forecast,
                ),
            )

        dwell_ready = (
            self._last_increase_s is None
            or now_s - self._last_increase_s >= self.limits.minimum_increase_dwell_seconds
        )
        cool_ready = telemetry.temperature_c <= self.limits.release_temperature_c
        permit_increase = dwell_ready and cool_ready
        action = self._rate_limited_profile(requested, seconds, permit_increase=permit_increase)
        increased = (
            action.work_fraction > self._last_action.work_fraction + 1e-12
            or any(
                getattr(action, name) is not None
                and getattr(self._last_action, name) is not None
                and getattr(action, name) > getattr(self._last_action, name) + 1e-12
                for name in ("power_limit_w", "clock_cap_mhz", "voltage_offset_mv")
            )
            or (
                action.fan_percent is not None
                and self._last_action.fan_percent is not None
                and action.fan_percent < self._last_action.fan_percent - 1e-12
            )
            or (
                action.voltage_offset_mv is not None
                and self._last_action.voltage_offset_mv is not None
                and abs(action.voltage_offset_mv - self._last_action.voltage_offset_mv) > 1e-12
            )
        )
        if increased:
            self._last_increase_s = now_s
        mode = "ramp" if permit_increase else "hold"
        reason = (
            "cool, fresh sample; bounded ramp permitted"
            if permit_increase
            else "release threshold or minimum dwell not satisfied; no increase"
        )
        return self._commit(
            now_s,
            telemetry,
            PolicyDecision(
                action=action,
                mode=mode,
                reason=reason,
                source_age_s=source_age,
                forecast_temperature_c=forecast,
            ),
        )

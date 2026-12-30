from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLS_ROOT = HERE.parent
if str(TOOLS_ROOT) not in sys.path:
    sys.path.insert(0, str(TOOLS_ROOT))

from hardware_autotune.frontier import (  # noqa: E402
    FrontierConstraints,
    OperatingWindow,
    ParetoFrontier,
)
from hardware_autotune.plant import (  # noqa: E402
    DeterministicThermalPlant,
    PlantParameters,
)
from hardware_autotune.policy import PredictiveSafetyPolicy, WorkOnlyProjection  # noqa: E402
from hardware_autotune.replay import ReplayPoint, run_replay  # noqa: E402
from hardware_autotune.types import (  # noqa: E402
    ControlProfile,
    DeviceBounds,
    NumericBounds,
    SafetyLimits,
    TelemetryFrame,
)


DEVICE = "GPU-test-0001"
WORKLOAD = "gapminer-s512-crt-hash"


def profile(
    profile_id: str,
    work: float,
    *,
    power: float | None = 100.0,
    clock: float | None = 1000.0,
    voltage: float | None = 0.0,
    fan: float | None = 50.0,
) -> ControlProfile:
    return ControlProfile(
        profile_id=profile_id,
        work_fraction=work,
        power_limit_w=power,
        clock_cap_mhz=clock,
        voltage_offset_mv=voltage,
        fan_percent=fan,
    )


def bounds(*, voltage: bool = True, fan: bool = True) -> DeviceBounds:
    baseline = profile(
        "baseline",
        0.0,
        voltage=0.0 if voltage else None,
        fan=50.0 if fan else None,
    )
    return DeviceBounds(
        device_id=DEVICE,
        baseline=baseline,
        power_limit_w=NumericBounds(80, 200, 10, 10, 40),
        clock_cap_mhz=NumericBounds(800, 1600, 50, 50, 200),
        voltage_offset_mv=NumericBounds(-200, 100, 10, 10, 40) if voltage else None,
        fan_percent=NumericBounds(20, 100, 5, 20, 10) if fan else None,
    )


def limits() -> SafetyLimits:
    return SafetyLimits(
        release_temperature_c=70,
        soft_temperature_c=80,
        hard_temperature_c=90,
        stale_after_seconds=2,
        forecast_horizon_seconds=2,
        work_ramp_up_per_second=0.2,
        work_ramp_down_per_second=0.5,
        minimum_increase_dwell_seconds=2,
    )


def frame(
    observed: float,
    temperature: float,
    *,
    workload: str = WORKLOAD,
    throttled: bool = False,
    instability: int = 0,
    exact: bool = True,
    conservation: bool = True,
) -> TelemetryFrame:
    return TelemetryFrame(
        device_id=DEVICE,
        workload_id=workload,
        observed_at_s=observed,
        interval_s=1,
        temperature_c=temperature,
        sink_temperature_c=temperature - 5,
        power_w=100,
        energy_j=100,
        verified_useful_yield=10 if exact and not instability else 0,
        e2e_work_units=100,
        clock_mhz=1000,
        voltage_mv=900,
        fan_percent=50,
        fan_noise_proxy=0.125,
        thermal_stress=max(temperature - 70, 0) / 10,
        instability_events=instability,
        throttled=throttled,
        exactness_verified=exact,
        conservation_ok=conservation,
    )


def policy() -> PredictiveSafetyPolicy:
    device_bounds = bounds()
    return PredictiveSafetyPolicy(
        device_bounds,
        limits(),
        safe_profile=device_bounds.baseline,
    )


def plant_parameters(*, core_capacity: float = 100.0, sink_capacity: float = 500.0) -> PlantParameters:
    return PlantParameters(
        device_id=DEVICE,
        workload_id=WORKLOAD,
        ambient_temperature_c=25,
        initial_core_temperature_c=40,
        initial_sink_temperature_c=35,
        core_heat_capacity_j_per_c=core_capacity,
        sink_heat_capacity_j_per_c=sink_capacity,
        core_to_sink_resistance_c_per_w=0.15,
        sink_to_ambient_resistance_c_per_w=0.25,
        fan_cooling_gain=2,
        idle_power_w=20,
        dynamic_power_w=160,
        base_clock_mhz=1000,
        base_voltage_mv=900,
        base_verified_yield_per_s=10,
        base_e2e_work_units_per_s=100,
        throttle_temperature_c=88,
    )


class SafetyPolicyTests(unittest.TestCase):
    def test_stale_telemetry_deadman_is_immediate_and_reversible(self) -> None:
        controller = policy()
        requested = profile("fast", 1.0, power=180, clock=1500, voltage=-50, fan=60)
        controller.decide(now_s=0, telemetry=frame(0, 60), requested=requested)
        ramp = controller.decide(now_s=1, telemetry=frame(1, 60), requested=requested)
        self.assertGreater(ramp.action.work_fraction, 0)
        stale = controller.decide(now_s=4, telemetry=frame(1, 60), requested=requested)
        self.assertTrue(stale.emergency)
        self.assertEqual(stale.action, bounds().baseline)
        self.assertIn("stale", stale.reason)

    def test_missing_telemetry_never_holds_high_actuation(self) -> None:
        controller = policy()
        requested = profile("fast", 1.0, power=180, clock=1500, voltage=-50, fan=60)
        controller.decide(now_s=0, telemetry=frame(0, 60), requested=requested)
        controller.decide(now_s=1, telemetry=frame(1, 60), requested=requested)
        missing = controller.decide(now_s=2, telemetry=None, requested=requested)
        self.assertTrue(missing.emergency)
        self.assertEqual(missing.action.work_fraction, 0)
        self.assertEqual(missing.action.power_limit_w, 100)

    def test_hard_temperature_throttle_or_exactness_failure_trip_deadman(self) -> None:
        cases = (
            frame(1, 90),
            frame(1, 70, throttled=True),
            frame(1, 70, instability=1, exact=False),
            frame(1, 70, conservation=False),
        )
        requested = profile("fast", 1.0, power=180, clock=1500, voltage=-50, fan=60)
        for telemetry in cases:
            with self.subTest(telemetry=telemetry):
                controller = policy()
                decision = controller.decide(now_s=1, telemetry=telemetry, requested=requested)
                self.assertTrue(decision.emergency)
                self.assertEqual(decision.action.work_fraction, 0)

    def test_temperature_forecast_reduces_work_before_hard_trip(self) -> None:
        controller = policy()
        requested = profile("fast", 1.0, power=180, clock=1500, voltage=-50, fan=60)
        controller.decide(now_s=0, telemetry=frame(0, 60), requested=requested)
        ramp = controller.decide(now_s=1, telemetry=frame(1, 60), requested=requested)
        self.assertEqual(ramp.action.work_fraction, 0.2)
        protect = controller.decide(now_s=2, telemetry=frame(2, 76), requested=requested)
        self.assertEqual(protect.mode, "protect")
        self.assertEqual(protect.action.work_fraction, 0)
        self.assertGreaterEqual(protect.forecast_temperature_c, 80)

    def test_dwell_and_ramps_prevent_sample_to_sample_ping_pong(self) -> None:
        controller = policy()
        requested = profile("fast", 1.0, power=180, clock=1500, voltage=-50, fan=60)
        actions = []
        for now, temperature in ((0, 69), (1, 69), (2, 71), (3, 69), (4, 69)):
            actions.append(
                controller.decide(
                    now_s=now,
                    telemetry=frame(now, temperature),
                    requested=requested,
                ).action.work_fraction
            )
        self.assertEqual(actions, [0.0, 0.2, 0.2, 0.4, 0.4])

    def test_workload_change_reconditions_from_zero(self) -> None:
        controller = policy()
        requested = profile("fast", 1.0)
        controller.decide(now_s=0, telemetry=frame(0, 60), requested=requested)
        controller.decide(now_s=1, telemetry=frame(1, 60), requested=requested)
        changed = controller.decide(
            now_s=2,
            telemetry=frame(2, 60, workload="different-workload"),
            requested=requested,
        )
        self.assertTrue(changed.emergency)
        self.assertEqual(changed.action.work_fraction, 0)
        self.assertIn("workload identity", changed.reason)

    def test_unsupported_legacy_capability_is_not_emulated(self) -> None:
        legacy = bounds(voltage=False, fan=False)
        unsupported = profile("bad", 0.5, voltage=-50, fan=None)
        with self.assertRaisesRegex(ValueError, "voltage_offset_mv is unsupported"):
            legacy.validate_profile(unsupported)

    def test_vendor_bounds_and_steps_are_strict(self) -> None:
        device_bounds = bounds()
        with self.assertRaisesRegex(ValueError, "outside"):
            device_bounds.validate_profile(profile("too-hot", 0.5, power=210))
        with self.assertRaisesRegex(ValueError, "step"):
            device_bounds.validate_profile(profile("off-step", 0.5, power=105))

    def test_quantized_ramp_never_exceeds_physical_rate(self) -> None:
        capability = NumericBounds(0, 100, 10, 10, 10)
        self.assertEqual(capability.rate_limit(0, 100, 0.9), 0)
        self.assertEqual(capability.rate_limit(100, 0, 0.9), 100)

    def test_undervolt_steps_share_the_dwell_gate(self) -> None:
        controller = policy()
        requested = profile("undervolt", 0.5, voltage=-100)
        first = controller.decide(now_s=0, telemetry=frame(0, 60), requested=requested)
        second = controller.decide(now_s=1, telemetry=frame(1, 60), requested=requested)
        third = controller.decide(now_s=2, telemetry=frame(2, 60), requested=requested)
        self.assertEqual(first.action.voltage_offset_mv, 0)
        self.assertEqual(second.action.voltage_offset_mv, -40)
        self.assertEqual(third.action.voltage_offset_mv, -40)

    def test_work_only_projection_removes_every_hardware_action(self) -> None:
        device_bounds = bounds()
        requested = profile("candidate", 0.75, power=180, clock=1500, voltage=-80, fan=80)
        projected = WorkOnlyProjection(device_bounds).project(requested)
        self.assertEqual(projected.work_fraction, 0.75)
        self.assertEqual(projected.power_limit_w, device_bounds.baseline.power_limit_w)
        self.assertEqual(projected.clock_cap_mhz, device_bounds.baseline.clock_cap_mhz)
        self.assertEqual(projected.voltage_offset_mv, device_bounds.baseline.voltage_offset_mv)
        self.assertEqual(projected.fan_percent, device_bounds.baseline.fan_percent)


class PlantAndReplayTests(unittest.TestCase):
    def test_per_device_thermal_inertia_changes_transient(self) -> None:
        device_bounds = bounds()
        fast = DeterministicThermalPlant(plant_parameters(core_capacity=50), device_bounds)
        slow = DeterministicThermalPlant(plant_parameters(core_capacity=200), device_bounds)
        action = profile("load", 1.0, power=180)
        fast_sample = fast.step(action, 1)
        slow_sample = slow.step(action, 1)
        self.assertGreater(fast_sample.temperature_c, slow_sample.temperature_c)

    def test_plant_is_bit_deterministic_for_identical_sequences(self) -> None:
        sequence = [
            profile("a", 0.5, power=120, clock=1000, voltage=-50, fan=50),
            profile("b", 0.8, power=160, clock=1200, voltage=-20, fan=60),
        ] * 5
        samples = []
        for _ in range(2):
            plant = DeterministicThermalPlant(plant_parameters(), bounds())
            samples.append(tuple(plant.step(action, 1) for action in sequence))
        self.assertEqual(samples[0], samples[1])

    def test_unstable_undervolt_produces_no_verified_yield(self) -> None:
        plant = DeterministicThermalPlant(plant_parameters(), bounds())
        sample = plant.step(profile("unstable", 1.0, voltage=-200), 1)
        self.assertEqual(sample.instability_events, 1)
        self.assertFalse(sample.exactness_verified)
        self.assertEqual(sample.verified_useful_yield, 0)

    def test_replay_digest_is_deterministic(self) -> None:
        requested = profile("fast", 1.0, power=180, clock=1500, voltage=-50, fan=60)
        points = tuple(
            ReplayPoint(now, frame(now, temperature), requested)
            for now, temperature in ((0, 60), (1, 60), (2, 75), (3, 78))
        )
        first = run_replay(policy(), points)
        second = run_replay(policy(), points)
        self.assertEqual(first, second)
        self.assertEqual(len(first.canonical_sha256), 64)

    def test_replay_rejects_time_regression(self) -> None:
        requested = profile("fast", 1.0)
        points = (
            ReplayPoint(1, frame(1, 60), requested),
            ReplayPoint(1, frame(1, 60), requested),
        )
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            run_replay(policy(), points)


def window(
    profile_id: str,
    *,
    workload: str = WORKLOAD,
    useful: float,
    e2e: float,
    energy: float,
    power: float,
    temperature: float,
    voltage: float | None,
    noise: float | None,
    stress: float,
    instability: int = 0,
) -> OperatingWindow:
    return OperatingWindow(
        device_id=DEVICE,
        workload_id=workload,
        profile_id=profile_id,
        duration_s=10,
        verified_useful_yield=useful,
        e2e_work_units=e2e,
        energy_j=energy,
        average_power_w=power,
        max_temperature_c=temperature,
        average_voltage_mv=voltage,
        fan_noise_proxy=noise,
        thermal_stress=stress,
        instability_events=instability,
        exactness_verified=not instability,
        conservation_ok=not instability,
    )


class ParetoFrontierTests(unittest.TestCase):
    def setUp(self) -> None:
        self.frontier = ParetoFrontier(FrontierConstraints(max_temperature_c=85))

    def test_tradeoff_points_remain_and_dominated_point_is_removed(self) -> None:
        fast = window(
            "fast",
            useful=100,
            e2e=1000,
            energy=1000,
            power=100,
            temperature=80,
            voltage=900,
            noise=0.4,
            stress=10,
        )
        eco = window(
            "eco",
            useful=80,
            e2e=800,
            energy=600,
            power=60,
            temperature=70,
            voltage=850,
            noise=0.2,
            stress=4,
        )
        dominated = window(
            "dominated",
            useful=70,
            e2e=700,
            energy=700,
            power=70,
            temperature=75,
            voltage=860,
            noise=0.3,
            stress=6,
        )
        self.assertTrue(self.frontier.add(fast).accepted)
        self.assertTrue(self.frontier.add(dominated).accepted)
        update = self.frontier.add(eco)
        self.assertTrue(update.accepted)
        self.assertEqual(update.removed_profile_ids, ("dominated",))
        self.assertEqual(
            {item.profile_id for item in self.frontier.points(DEVICE, WORKLOAD)},
            {"fast", "eco"},
        )

    def test_instability_throttle_stale_or_zero_yield_never_promotes(self) -> None:
        unstable = window(
            "unstable",
            useful=0,
            e2e=1000,
            energy=500,
            power=50,
            temperature=60,
            voltage=750,
            noise=0.1,
            stress=1,
            instability=1,
        )
        update = self.frontier.add(unstable)
        self.assertFalse(update.accepted)
        self.assertIn("exactness", update.reason)

    def test_frontiers_are_conditioned_by_workload_identity(self) -> None:
        a = window(
            "same-profile-a",
            useful=100,
            e2e=1000,
            energy=1000,
            power=100,
            temperature=80,
            voltage=900,
            noise=0.4,
            stress=10,
        )
        b = window(
            "same-profile-b",
            workload="other-workload",
            useful=10,
            e2e=100,
            energy=1000,
            power=100,
            temperature=80,
            voltage=900,
            noise=0.4,
            stress=10,
        )
        self.assertTrue(self.frontier.add(a).accepted)
        self.assertTrue(self.frontier.add(b).accepted)
        self.assertEqual(len(self.frontier.points(DEVICE, WORKLOAD)), 1)
        self.assertEqual(len(self.frontier.points(DEVICE, "other-workload")), 1)

    def test_missing_legacy_sensors_make_windows_incomparable(self) -> None:
        measured = window(
            "measured",
            useful=100,
            e2e=1000,
            energy=500,
            power=50,
            temperature=60,
            voltage=850,
            noise=0.1,
            stress=1,
        )
        legacy = window(
            "legacy",
            useful=50,
            e2e=500,
            energy=500,
            power=50,
            temperature=60,
            voltage=None,
            noise=None,
            stress=1,
        )
        self.assertTrue(self.frontier.add(measured).accepted)
        self.assertTrue(self.frontier.add(legacy).accepted)

    def test_frames_aggregate_exact_energy_and_failure_state(self) -> None:
        plant = DeterministicThermalPlant(plant_parameters(), bounds())
        rows = [plant.step(profile("eco", 0.5), 1) for _ in range(5)]
        result = OperatingWindow.from_frames("eco", rows)
        self.assertAlmostEqual(result.energy_j, sum(row.energy_j for row in rows))
        self.assertAlmostEqual(result.average_power_w, result.energy_j / result.duration_s)
        self.assertTrue(result.exactness_verified)


class OfflineBoundaryTests(unittest.TestCase):
    def test_runtime_modules_have_no_live_adapter_imports(self) -> None:
        forbidden = ("subprocess", "ctypes", "pynvml", "nvidia-smi", "amdsmi", "win32api")
        for path in HERE.glob("*.py"):
            if path.name.startswith("test_"):
                continue
            text = path.read_text(encoding="utf-8").casefold()
            with self.subTest(path=path.name):
                for token in forbidden:
                    self.assertNotIn(token, text)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any

from controller import (
    CONFIG_SCHEMA,
    AdaptiveClockStateMachine,
    NVIDIA_QUERY_FIELDS,
    ActionResult,
    ControllerConfig,
    ClockPolicy,
    DeviceConfig,
    FilePacingAdapter,
    GpuController,
    GpuTelemetry,
    JsonlTelemetrySink,
    NvidiaSmiBackend,
    ProcessOwner,
    TemperaturePolicy,
    ThermalHysteresis,
    parse_config,
    parse_nvidia_inventory,
)
from ui_api import (
    REQUEST_SCHEMA,
    RESPONSE_SCHEMA,
    UiRequest,
    parse_response,
    read_controller_state,
    write_request_create_only,
)


GPU3060 = "GPU-00000000-0000-0000-0000-000000000306"
GPU3090 = "GPU-00000000-0000-0000-0000-000000000309"


def _telemetry(
    uuid: str = GPU3060,
    *,
    temperature: float | None = 70.0,
    power: float = 170.0,
    fan: float | None = 40.0,
    thermal: bool = False,
    sw_thermal: bool | None = None,
    hw_thermal: bool | None = None,
) -> GpuTelemetry:
    if sw_thermal is None:
        sw_thermal = thermal
    if hw_thermal is None:
        hw_thermal = False
    return GpuTelemetry(
        uuid=uuid,
        index=0,
        name="RTX test",
        temperature_c=temperature,
        power_draw_w=120.0,
        power_limit_w=power,
        min_power_limit_w=100.0,
        max_power_limit_w=200.0,
        fan_percent=fan,
        utilization_percent=90.0,
        sw_thermal_slowdown=sw_thermal,
        hw_thermal_slowdown=hw_thermal,
        observed_utc="2026-08-25T10:00:00.000Z",
    )


class FakePacing:
    def __init__(self) -> None:
        self.calls: list[tuple[str, int]] = []

    def set_work_percent(self, uuid: str, requested_percent: int) -> ActionResult:
        self.calls.append((uuid, requested_percent))
        return ActionResult(
            "work_percent",
            uuid,
            requested_percent,
            True,
            True,
            True,
            True,
            "fake pacing applied",
        )


class FakeBackend:
    def __init__(self, samples: list[GpuTelemetry], *, owners: tuple[ProcessOwner, ...] | None = None) -> None:
        self.samples = list(samples)
        self.current = samples[0]
        self.owner_rows = owners
        self.power_calls: list[tuple[str, int]] = []
        self.fan_calls: list[tuple[str, int]] = []
        self.clock_calls: list[tuple[str, int, int]] = []
        self.clock_reset_calls: list[str] = []

    def inventory(self) -> tuple[GpuTelemetry, ...]:
        if self.samples:
            self.current = self.samples.pop(0)
        return (self.current,)

    def owners(self, uuid: str) -> tuple[ProcessOwner, ...] | None:
        return self.owner_rows

    def set_power_limit(self, uuid: str, requested_w: int) -> ActionResult:
        self.power_calls.append((uuid, requested_w))
        self.current = _telemetry(
            uuid,
            temperature=self.current.temperature_c or 70.0,
            power=float(requested_w),
            fan=self.current.fan_percent,
        )
        return ActionResult("power_limit_w", uuid, requested_w, True, True, True, True, "fake power verified", requested_w)

    def set_fan_percent(self, uuid: str, requested_percent: int) -> ActionResult:
        self.fan_calls.append((uuid, requested_percent))
        return ActionResult("fan_percent", uuid, requested_percent, False, False, False, False, "unsupported")

    def set_clock_lock(self, uuid: str, min_mhz: int, max_mhz: int) -> ActionResult:
        self.clock_calls.append((uuid, min_mhz, max_mhz))
        return ActionResult(
            "clock_lock",
            uuid,
            {"min_mhz": min_mhz, "max_mhz": max_mhz},
            True,
            True,
            True,
            True,
            "fake clock lock verified",
            {"min_mhz": min_mhz, "max_mhz": max_mhz},
        )

    def reset_clock_lock(self, uuid: str) -> ActionResult:
        self.clock_reset_calls.append(uuid)
        return ActionResult(
            "clock_reset",
            uuid,
            "driver_default",
            True,
            True,
            True,
            True,
            "fake clock reset verified",
        )


def _config(
    tmp: Path,
    *,
    live: bool = False,
    enabled: bool = True,
    owner_required: bool = True,
    work_pacing: bool = False,
    clock: dict[str, Any] | None = None,
) -> ControllerConfig:
    return parse_config(
        {
            "schema": CONFIG_SCHEMA,
            "state_dir": "state",
            "temperature": {"lower_c": 82, "upper_c": 84},
            "live_mutations": live,
            "restore_on_exit": True,
            "owner_required": owner_required,
            "devices": [
                {
                    "uuid": GPU3060,
                    "enabled": enabled,
                    "normal_power_limit_w": 170,
                    "thermal_power_limit_w": 150,
                    "normal_work_percent": 100,
                    "thermal_work_percent": 50,
                    "work_pacing_enabled": work_pacing,
                    "clock": clock or {},
                    "allowed_process_names": ["GapMiner-Horizon.exe"],
                }
            ],
        },
        base_dir=tmp,
    )


class ControllerTests(unittest.TestCase):
    def test_config_requires_exact_uuid_and_rejects_duplicate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "not an index"):
                _config(root)
                parse_config(
                    {"schema": CONFIG_SCHEMA, "devices": [{"uuid": "0"}]},
                    base_dir=root,
                )
            with self.assertRaisesRegex(ValueError, "duplicate"):
                parse_config(
                    {
                        "schema": CONFIG_SCHEMA,
                        "devices": [{"uuid": GPU3060}, {"uuid": GPU3060}],
                    },
                    base_dir=root,
                )

    def test_inventory_parser_rejects_duplicate_uuid_and_keeps_telemetry(self) -> None:
        row = ", ".join(
            [GPU3060, "0", "RTX test", "84", "120", "170", "100", "200", "40", "90", "Active", "Not Active"]
        )
        devices = parse_nvidia_inventory(row + "\n", observed_utc="t")
        self.assertEqual(len(devices), 1)
        self.assertEqual(devices[0].uuid, GPU3060)
        self.assertTrue(devices[0].thermal_slowdown)
        with self.assertRaisesRegex(Exception, "duplicate"):
            parse_nvidia_inventory(row + "\n" + row + "\n")

    def test_nvidia_backend_uses_exact_uuid_and_readback_verifies_power(self) -> None:
        rows = [
            ", ".join([GPU3060, "0", "RTX test", "70", "120", "170", "100", "200", "40", "90", "Not Active", "Not Active"]),
            ", ".join([GPU3060, "0", "RTX test", "70", "120", "180", "100", "200", "40", "90", "Not Active", "Not Active"]),
        ]
        calls: list[list[str]] = []

        def runner(command: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
            calls.append(command)
            if "--power-limit" in command:
                return subprocess.CompletedProcess(command, 0, stdout="", stderr="")
            return subprocess.CompletedProcess(command, 0, stdout=rows.pop(0) + "\n", stderr="")

        result = NvidiaSmiBackend(runner=runner).set_power_limit(GPU3060, 180)
        self.assertTrue(result.verified)
        self.assertEqual(calls[1], ["nvidia-smi", "-i", GPU3060, "--power-limit", "180"])
        self.assertNotIn("-i", calls[0])

    def test_nvidia_backend_clock_lock_and_reset_are_uuid_bound(self) -> None:
        row = ", ".join(
            [GPU3060, "0", "RTX test", "70", "120", "170", "100", "200", "40", "90", "Not Active", "Not Active"]
        )
        calls: list[list[str]] = []

        def runner(command: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
            calls.append(command)
            return subprocess.CompletedProcess(command, 0, stdout=row + "\n", stderr="")

        backend = NvidiaSmiBackend(runner=runner)
        locked = backend.set_clock_lock(GPU3060, 1200, 1350)
        reset = backend.reset_clock_lock(GPU3060)
        self.assertTrue(locked.verified)
        self.assertTrue(reset.verified)
        self.assertIn(["nvidia-smi", "-i", GPU3060, "-lgc", "1200,1350"], calls)
        self.assertIn(["nvidia-smi", "-i", GPU3060, "-rgc"], calls)
        self.assertNotIn("0", calls)

    def test_power_range_and_fan_capability_fail_closed(self) -> None:
        row = ", ".join([GPU3060, "0", "RTX test", "70", "120", "170", "100", "200", "40", "90", "Not Active", "Not Active"])
        calls: list[list[str]] = []

        def runner(command: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
            calls.append(command)
            return subprocess.CompletedProcess(command, 0, stdout=row + "\n", stderr="")

        backend = NvidiaSmiBackend(runner=runner)
        result = backend.set_power_limit(GPU3060, 250)
        self.assertFalse(result.verified)
        self.assertEqual(len(calls), 1)
        fan = backend.set_fan_percent(GPU3060, 80)
        self.assertFalse(fan.supported)
        self.assertEqual(len(calls), 1)

    def test_hysteresis_enters_on_upper_or_thermal_and_releases_at_lower(self) -> None:
        hysteresis = ThermalHysteresis(TemperaturePolicy(82, 84))
        self.assertEqual(hysteresis.update(_telemetry(temperature=83)), "normal")
        self.assertEqual(hysteresis.update(_telemetry(temperature=84)), "throttled")
        self.assertEqual(hysteresis.update(_telemetry(temperature=83)), "throttled")
        self.assertEqual(hysteresis.update(_telemetry(temperature=82)), "normal")
        self.assertEqual(hysteresis.update(_telemetry(temperature=70, thermal=True)), "throttled")

    def test_adaptive_clock_conditions_then_ramps_and_rebates(self) -> None:
        policy = ClockPolicy(
            enabled=True,
            min_mhz=1200,
            conditioning_max_mhz=1350,
            target_max_mhz=1450,
            step_mhz=50,
        )
        machine = AdaptiveClockStateMachine(policy, TemperaturePolicy(82, 84, 83))
        first = machine.decide(_telemetry(temperature=84))
        self.assertEqual(first.requested, {"min_mhz": 1200, "max_mhz": 1350})
        self.assertEqual(first.mode, "conditioning")
        cooled = machine.decide(_telemetry(temperature=83))
        self.assertEqual(cooled.requested, {"min_mhz": 1200, "max_mhz": 1350})
        self.assertEqual(cooled.mode, "ramping")
        stepped = machine.decide(_telemetry(temperature=82))
        self.assertEqual(stepped.requested, {"min_mhz": 1200, "max_mhz": 1400})
        hot = machine.decide(_telemetry(temperature=84, thermal=True))
        self.assertEqual(hot.requested, {"min_mhz": 1200, "max_mhz": 1350})
        self.assertEqual(hot.mode, "conditioning")

    def test_clock_controller_uses_uuid_and_restores_driver_default(self) -> None:
        owner = ProcessOwner(1234, GPU3060, "GapMiner-Horizon.exe")
        backend = FakeBackend(
            [
                _telemetry(temperature=82),
                _telemetry(temperature=82),
                _telemetry(temperature=85),
            ],
            owners=(owner,),
        )
        clock = {
            "enabled": True,
            "min_mhz": 1200,
            "conditioning_max_mhz": 1350,
            "target_max_mhz": 1400,
            "step_mhz": 50,
        }
        with tempfile.TemporaryDirectory() as directory:
            controller = GpuController(
                _config(Path(directory), live=True, clock=clock), backend, live_gate=True
            )
            controller.tick()
            controller.tick()
            controller.tick()
            controller.close()
        self.assertEqual(
            backend.clock_calls,
            [
                (GPU3060, 1200, 1350),
                (GPU3060, 1200, 1400),
                (GPU3060, 1200, 1350),
            ],
        )
        self.assertEqual(backend.clock_reset_calls, [GPU3060])

    def test_clock_missing_telemetry_and_uuid_owner_mismatch_fail_closed(self) -> None:
        owner = ProcessOwner(1234, GPU3090, "GapMiner-Horizon.exe")
        # The fake row deliberately carries no thermal reason.  A real NVIDIA
        # adapter may report this when the field is unsupported or unavailable.
        missing = GpuTelemetry(
            uuid=GPU3060,
            index=0,
            name="RTX test",
            temperature_c=70,
            power_draw_w=120,
            power_limit_w=170,
            min_power_limit_w=100,
            max_power_limit_w=200,
            fan_percent=40,
            utilization_percent=90,
            sw_thermal_slowdown=None,
            hw_thermal_slowdown=None,
            observed_utc="t",
        )
        clock = {
            "enabled": True,
            "min_mhz": 1200,
            "conditioning_max_mhz": 1350,
            "target_max_mhz": 1400,
            "step_mhz": 50,
        }
        with tempfile.TemporaryDirectory() as directory:
            backend = FakeBackend([missing], owners=(owner,))
            controller = GpuController(
                _config(Path(directory), live=True, clock=clock), backend, live_gate=True
            )
            self.assertEqual(controller.tick(), [])
            controller.close()
        self.assertEqual(backend.clock_calls, [])
        self.assertEqual(backend.clock_reset_calls, [])
        with tempfile.TemporaryDirectory() as directory:
            backend = FakeBackend([_telemetry()], owners=(owner,))
            controller = GpuController(
                _config(Path(directory), live=True, clock=clock), backend, live_gate=True
            )
            actions = controller.tick()
            controller.close()
        self.assertTrue(actions)
        self.assertTrue(all("UUID mismatch" in action.detail for action in actions))
        self.assertEqual(backend.clock_calls, [])
        self.assertEqual(backend.clock_reset_calls, [])

    def test_clock_action_failure_leaves_durable_pending_restore_marker(self) -> None:
        owner = ProcessOwner(1234, GPU3060, "GapMiner-Horizon.exe")
        backend = FakeBackend([_telemetry()], owners=(owner,))

        def fail_lock(uuid: str, min_mhz: int, max_mhz: int) -> ActionResult:
            backend.clock_calls.append((uuid, min_mhz, max_mhz))
            return ActionResult(
                "clock_lock",
                uuid,
                {"min_mhz": min_mhz, "max_mhz": max_mhz},
                True,
                True,
                False,
                False,
                "fake lock failure",
            )

        backend.set_clock_lock = fail_lock  # type: ignore[method-assign]
        clock = {
            "enabled": True,
            "min_mhz": 1200,
            "conditioning_max_mhz": 1350,
            "target_max_mhz": 1400,
            "step_mhz": 50,
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            controller = GpuController(
                _config(root, live=True, clock=clock), backend, live_gate=True
            )
            controller.tick()
            state = json.loads((root / "state" / "controller-state.json").read_text())
            self.assertTrue(state["devices"][GPU3060]["baseline"]["clock_lock"]["pending"])
            controller.close()
        self.assertEqual(backend.clock_reset_calls, [GPU3060])

    def test_default_controller_never_emits_miner_duty_cycle(self) -> None:
        owner = ProcessOwner(1234, GPU3060, "GapMiner-Horizon.exe")
        backend = FakeBackend([_telemetry()], owners=(owner,))
        pacing = FakePacing()
        with tempfile.TemporaryDirectory() as directory:
            controller = GpuController(_config(Path(directory)), backend, pacing=pacing)
            actions = controller.tick()
            controller.close()
        self.assertFalse(any(action.action == "work_percent" for action in actions))
        self.assertEqual(pacing.calls, [])

    def test_live_config_alone_does_not_cross_process_gate(self) -> None:
        owner = ProcessOwner(1234, GPU3060, "GapMiner-Horizon.exe")
        backend = FakeBackend([_telemetry(temperature=85)], owners=(owner,))
        with tempfile.TemporaryDirectory() as directory:
            controller = GpuController(_config(Path(directory), live=True), backend)
            actions = controller.tick()
            controller.close()
        self.assertFalse(controller.live_enabled)
        self.assertEqual(backend.power_calls, [])
        self.assertTrue(actions)
        self.assertTrue(all(not action.attempted for action in actions))

    def test_dry_run_plans_actions_without_backend_mutation(self) -> None:
        owner = ProcessOwner(1234, GPU3060, "GapMiner-Horizon.exe")
        backend = FakeBackend([_telemetry()], owners=(owner,))
        pacing = FakePacing()
        with tempfile.TemporaryDirectory() as directory:
            controller = GpuController(_config(Path(directory)), backend, pacing=pacing)
            actions = controller.tick()
            controller.close()
        self.assertEqual(backend.power_calls, [])
        self.assertEqual(pacing.calls, [])
        self.assertTrue(any(action.action == "power_limit_w" for action in actions))
        self.assertTrue(all(not action.attempted for action in actions))

    def test_unknown_or_unexpected_owner_blocks_control(self) -> None:
        owner = ProcessOwner(1234, GPU3060, "unrelated.exe")
        backend = FakeBackend([_telemetry(temperature=85)], owners=(owner,))
        with tempfile.TemporaryDirectory() as directory:
            controller = GpuController(_config(Path(directory)), backend)
            actions = controller.tick()
            controller.close()
        self.assertTrue(actions)
        self.assertTrue(all("unexpected process" in action.detail for action in actions))
        self.assertEqual(backend.power_calls, [])

    def test_missing_temperature_holds_state_without_increasing_work_or_power(self) -> None:
        owner = ProcessOwner(1234, GPU3060, "GapMiner-Horizon.exe")
        backend = FakeBackend([_telemetry(temperature=None)], owners=(owner,))
        pacing = FakePacing()
        with tempfile.TemporaryDirectory() as directory:
            controller = GpuController(
                _config(Path(directory), live=True, work_pacing=True),
                backend,
                pacing=pacing,
                live_gate=True,
            )
            actions = controller.tick()
            controller.close()
        self.assertEqual(actions, [])
        self.assertEqual(backend.power_calls, [])
        self.assertEqual(pacing.calls, [])

    def test_live_thermal_action_and_restore_are_uuid_bound(self) -> None:
        owner = ProcessOwner(1234, GPU3060, "GapMiner-Horizon.exe")
        backend = FakeBackend([_telemetry(temperature=85)], owners=(owner,))
        pacing = FakePacing()
        with tempfile.TemporaryDirectory() as directory:
            controller = GpuController(
                _config(Path(directory), live=True, work_pacing=True),
                backend,
                pacing=pacing,
                live_gate=True,
            )
            actions = controller.tick()
            self.assertIn((GPU3060, 150), backend.power_calls)
            self.assertIn((GPU3060, 50), pacing.calls)
            controller.close()
            self.assertIn((GPU3060, 170), backend.power_calls)
            self.assertIn((GPU3060, 100), pacing.calls)
        self.assertTrue(any(action.verified for action in actions))

    def test_disabled_device_requests_zero_work_without_power_write(self) -> None:
        owner = ProcessOwner(1234, GPU3060, "GapMiner-Horizon.exe")
        backend = FakeBackend([_telemetry()], owners=(owner,))
        pacing = FakePacing()
        with tempfile.TemporaryDirectory() as directory:
            controller = GpuController(
                _config(Path(directory), enabled=False, work_pacing=True), backend, pacing=pacing
            )
            actions = controller.tick()
            controller.close()
        self.assertEqual(backend.power_calls, [])
        self.assertTrue(any(action.action == "work_percent" and action.requested == 0 for action in actions))

    def test_file_pacing_adapter_is_create_only_and_uuid_named(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            result = FilePacingAdapter(path).set_work_percent(GPU3060, 50)
            pacing_path = path / f"{GPU3060}.pacing.json"
            self.assertTrue(result.verified)
            self.assertEqual(json.loads(pacing_path.read_text())["uuid"], GPU3060)
            self.assertTrue(json.loads(pacing_path.read_text())["requires_miner_opt_in"])

    def test_state_and_telemetry_are_durable_and_bounded(self) -> None:
        owner = ProcessOwner(1234, GPU3060, "GapMiner-Horizon.exe")
        backend = FakeBackend([_telemetry()], owners=(owner,))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = _config(root)
            sink = JsonlTelemetrySink(root / "events.jsonl")
            controller = GpuController(config, backend, telemetry=sink)
            controller.tick()
            controller.close()
            self.assertTrue((root / "state" / "controller-state.json").is_file())
            lines = (root / "events.jsonl").read_text().splitlines()
            self.assertGreaterEqual(len(lines), 2)
            self.assertTrue(all(json.loads(line)["schema"].endswith("telemetry-v1") for line in lines))
            state = read_controller_state(root / "state" / "controller-state.json")
            self.assertIn(GPU3060, state["devices"])


class UiApiTests(unittest.TestCase):
    def _request(self) -> UiRequest:
        return UiRequest(
            request_id="ui-gpu-1",
            uuid=GPU3060,
            enabled=False,
            requested_utc="2026-08-25T10:00:00.000Z",
            lower_c=82,
            upper_c=84,
            thermal_work_percent=50,
            clock={
                "enabled": True,
                "min_mhz": 1200,
                "conditioning_max_mhz": 1350,
                "target_max_mhz": 1400,
                "step_mhz": 50,
            },
        )

    def test_create_only_request_and_exact_schema(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = write_request_create_only(Path(directory), self._request())
            payload = json.loads(path.read_text())
            self.assertEqual(payload["schema"], REQUEST_SCHEMA)
            self.assertEqual(payload["uuid"], GPU3060)
            self.assertEqual(payload["clock"]["conditioning_max_mhz"], 1350)
            with self.assertRaisesRegex(ValueError, "already exists"):
                write_request_create_only(Path(directory), self._request())

    def test_response_requires_exact_request_identity_and_evidence(self) -> None:
        request = self._request()
        response = {
            "schema": RESPONSE_SCHEMA,
            "request_id": request.request_id,
            "uuid": request.uuid,
            "status": "applied",
            "detail": "accepted",
            "observed_utc": "2026-08-25T10:00:01.000Z",
            "controller_generation": "controller-1",
        }
        parsed = parse_response(json.dumps(response).encode(), request)
        self.assertTrue(parsed.applied)
        response["uuid"] = GPU3090
        with self.assertRaisesRegex(ValueError, "UUID mismatch"):
            parse_response(json.dumps(response).encode(), request)

    def test_duplicate_ui_keys_and_forged_rejected_evidence_fail(self) -> None:
        request = self._request()
        duplicate = (
            '{"schema":"%s","request_id":"%s","request_id":"else",'
            '"uuid":"%s","status":"rejected","detail":"no",'
            '"observed_utc":null,"controller_generation":null}'
        ) % (RESPONSE_SCHEMA, request.request_id, request.uuid)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            parse_response(duplicate.encode(), request)
        forged = {
            "schema": RESPONSE_SCHEMA,
            "request_id": request.request_id,
            "uuid": request.uuid,
            "status": "rejected",
            "detail": "no",
            "observed_utc": "2026-08-25T10:00:01.000Z",
            "controller_generation": "controller-1",
        }
        with self.assertRaisesRegex(ValueError, "REJECTED"):
            parse_response(json.dumps(forged).encode(), request)


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""UUID-bound, fail-safe GPU thermal/work controller.

This module deliberately sits outside the mining algorithm.  It observes the
physical devices, computes a bounded thermal policy, and delegates optional
power/fan/work-pacing actions to capability-aware adapters.  Live mutation is
off by default and requires both a config opt-in and the CLI ``--allow-live``
gate.

The control loop is based on the proven WizzDiffusion mechanism:

* pin a physical device by exact NVIDIA UUID rather than a mutable index;
* query a supported range before changing a power limit;
* read back the applied value and only report success when it verifies;
* use temperature hysteresis and bounded work pacing;
* fail closed for unknown ownership/unsupported actions;
* persist a baseline and restore it on shutdown/error when explicitly enabled.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import re
import subprocess
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol


CONFIG_SCHEMA = "gapminer-gpu-controller-config-v1"
TELEMETRY_SCHEMA = "gapminer-gpu-controller-telemetry-v1"
STATE_SCHEMA = "gapminer-gpu-controller-state-v1"
UUID_PATTERN = re.compile(r"\AGPU-[0-9A-Fa-f-]{4,}\Z")
REQUESTED_POWER_TOLERANCE_W = 0.5
MAX_CONFIG_BYTES = 1024 * 1024
MAX_STATE_BYTES = 4 * 1024 * 1024


class ControllerError(RuntimeError):
    """A controller/backend error that must be visible in telemetry."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace(
        "+00:00", "Z"
    )


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def _optional_int(value: Any, name: str, *, minimum: int, maximum: int) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be an integer or null")
    number = float(value)
    if not number.is_integer() or number < minimum or number > maximum:
        raise ValueError(f"{name} must be an integer in [{minimum},{maximum}] or null")
    return int(number)


def _required_int(value: Any, name: str, *, minimum: int, maximum: int) -> int:
    result = _optional_int(value, name, minimum=minimum, maximum=maximum)
    if result is None:
        raise ValueError(f"{name} is required")
    return result


def validate_uuid(value: Any, name: str = "uuid") -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be an NVIDIA GPU UUID")
    uuid = value.strip()
    if not UUID_PATTERN.fullmatch(uuid):
        raise ValueError(f"{name} must be an exact GPU-… UUID, not an index or blank")
    return uuid


@dataclass(frozen=True, slots=True)
class TemperaturePolicy:
    lower_c: float = 82.0
    upper_c: float = 84.0
    condition_release_c: float = 83.0

    def __post_init__(self) -> None:
        lower = _finite(self.lower_c, "temperature.lower_c")
        upper = _finite(self.upper_c, "temperature.upper_c")
        release = _finite(self.condition_release_c, "temperature.condition_release_c")
        if (
            not 20.0 <= lower <= 110.0
            or not 20.0 <= upper <= 110.0
            or not 20.0 <= release <= 110.0
        ):
            raise ValueError("temperature thresholds must be in [20,110] C")
        if lower >= upper:
            raise ValueError("temperature.lower_c must be lower than upper_c")
        if release >= upper:
            raise ValueError("temperature.condition_release_c must be lower than upper_c")


@dataclass(frozen=True, slots=True)
class ClockPolicy:
    """Optional UUID-bound graphics-clock lock policy.

    ``conditioning_max_mhz`` is deliberately a ceiling rather than a duty
    cycle.  The controller first holds this exact lock until the device is at
    or below ``TemperaturePolicy.condition_release_c`` and then raises the
    ceiling one ``step_mhz`` at a time.  A thermal slowdown or the upper
    threshold immediately returns to the conditioning ceiling.
    """

    enabled: bool = False
    min_mhz: int | None = None
    conditioning_max_mhz: int | None = None
    target_max_mhz: int | None = None
    step_mhz: int = 25

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("clock.enabled must be a boolean")
        for name in ("min_mhz", "conditioning_max_mhz", "target_max_mhz"):
            value = getattr(self, name)
            if value is not None:
                if isinstance(value, bool) or not isinstance(value, int):
                    raise ValueError(f"clock.{name} must be an integer or null")
                if not 100 <= value <= 10000:
                    raise ValueError(f"clock.{name} must be in [100,10000] MHz or null")
        if isinstance(self.step_mhz, bool) or not isinstance(self.step_mhz, int):
            raise ValueError("clock.step_mhz must be an integer")
        if not 1 <= self.step_mhz <= 1000:
            raise ValueError("clock.step_mhz must be in [1,1000] MHz")
        if not self.enabled:
            return
        if self.min_mhz is None or self.conditioning_max_mhz is None or self.target_max_mhz is None:
            raise ValueError(
                "enabled clock control requires min_mhz, conditioning_max_mhz and target_max_mhz"
            )
        if self.min_mhz > self.conditioning_max_mhz:
            raise ValueError("clock.min_mhz must not exceed clock.conditioning_max_mhz")
        if self.conditioning_max_mhz > self.target_max_mhz:
            raise ValueError("clock.conditioning_max_mhz must not exceed clock.target_max_mhz")


@dataclass(frozen=True, slots=True)
class DeviceConfig:
    uuid: str
    enabled: bool = False
    normal_power_limit_w: int | None = None
    thermal_power_limit_w: int | None = None
    normal_fan_percent: int | None = None
    thermal_fan_percent: int | None = None
    normal_work_percent: int = 100
    thermal_work_percent: int = 50
    work_pacing_enabled: bool = False
    clock: ClockPolicy = field(default_factory=ClockPolicy)
    allowed_process_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        validate_uuid(self.uuid)
        if not isinstance(self.enabled, bool):
            raise ValueError("device.enabled must be a boolean")
        if not isinstance(self.work_pacing_enabled, bool):
            raise ValueError("device.work_pacing_enabled must be a boolean")
        if not isinstance(self.clock, ClockPolicy):
            raise ValueError("device.clock must be a ClockPolicy")
        for name in ("normal_power_limit_w", "thermal_power_limit_w"):
            value = getattr(self, name)
            if value is not None and not 1 <= value <= 1000:
                raise ValueError(f"{name} must be in [1,1000] W or null")
        for name in ("normal_fan_percent", "thermal_fan_percent"):
            value = getattr(self, name)
            if value is not None and not 0 <= value <= 100:
                raise ValueError(f"{name} must be in [0,100] or null")
        for name in ("normal_work_percent", "thermal_work_percent"):
            value = getattr(self, name)
            if not 0 <= value <= 100:
                raise ValueError(f"{name} must be in [0,100]")
        if not isinstance(self.allowed_process_names, tuple):
            raise ValueError("allowed_process_names must be a tuple")
        if any(not isinstance(name, str) or not name.strip() for name in self.allowed_process_names):
            raise ValueError("allowed_process_names must contain non-empty strings")


@dataclass(frozen=True, slots=True)
class ControllerConfig:
    state_dir: Path
    devices: tuple[DeviceConfig, ...]
    temperature: TemperaturePolicy = field(default_factory=TemperaturePolicy)
    poll_interval_seconds: float = 1.0
    telemetry_path: Path | None = None
    live_mutations: bool = False
    restore_on_exit: bool = True
    owner_required: bool = True

    def __post_init__(self) -> None:
        if not self.devices:
            raise ValueError("at least one GPU device must be configured")
        uuids = [device.uuid for device in self.devices]
        if len(uuids) != len(set(uuids)):
            raise ValueError("duplicate GPU UUIDs are not allowed")
        interval = _finite(self.poll_interval_seconds, "poll_interval_seconds")
        if not 0.25 <= interval <= 60.0:
            raise ValueError("poll_interval_seconds must be in [0.25,60]")
        if not isinstance(self.live_mutations, bool) or not isinstance(self.restore_on_exit, bool):
            raise ValueError("live_mutations and restore_on_exit must be booleans")
        if not isinstance(self.owner_required, bool):
            raise ValueError("owner_required must be a boolean")


def parse_config(data: Mapping[str, Any], *, base_dir: Path | None = None) -> ControllerConfig:
    """Parse and validate the strict v1 JSON config without touching devices."""

    if not isinstance(data, Mapping):
        raise ValueError("controller config root must be an object")
    allowed = {
        "schema",
        "state_dir",
        "telemetry_path",
        "poll_interval_seconds",
        "temperature",
        "live_mutations",
        "restore_on_exit",
        "owner_required",
        "devices",
    }
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"unknown config keys: {', '.join(sorted(unknown))}")
    if data.get("schema") != CONFIG_SCHEMA:
        raise ValueError(f"schema must be {CONFIG_SCHEMA!r}")

    root = (base_dir or Path.cwd()).resolve()
    state_raw = data.get("state_dir", "runtime/gpu-control")
    if not isinstance(state_raw, str) or not state_raw.strip():
        raise ValueError("state_dir must be a non-empty path")
    state_dir = Path(state_raw).expanduser()
    if not state_dir.is_absolute():
        state_dir = root / state_dir

    telemetry_raw = data.get("telemetry_path")
    telemetry_path: Path | None
    if telemetry_raw is None:
        telemetry_path = None
    elif isinstance(telemetry_raw, str) and telemetry_raw.strip():
        telemetry_path = Path(telemetry_raw).expanduser()
        if not telemetry_path.is_absolute():
            telemetry_path = state_dir / telemetry_path
    else:
        raise ValueError("telemetry_path must be a non-empty path or null")

    temperature = data.get("temperature", {})
    if not isinstance(temperature, Mapping):
        raise ValueError("temperature must be an object")
    unknown_temperature = set(temperature) - {"lower_c", "upper_c", "condition_release_c"}
    if unknown_temperature:
        raise ValueError(f"unknown temperature keys: {', '.join(sorted(unknown_temperature))}")
    policy = TemperaturePolicy(
        lower_c=_finite(temperature.get("lower_c", 82.0), "temperature.lower_c"),
        upper_c=_finite(temperature.get("upper_c", 84.0), "temperature.upper_c"),
        condition_release_c=_finite(
            temperature.get("condition_release_c", 83.0),
            "temperature.condition_release_c",
        ),
    )

    raw_devices = data.get("devices")
    if not isinstance(raw_devices, list):
        raise ValueError("devices must be an array")
    devices: list[DeviceConfig] = []
    device_keys = {
        "uuid",
        "enabled",
        "normal_power_limit_w",
        "thermal_power_limit_w",
        "normal_fan_percent",
        "thermal_fan_percent",
        "normal_work_percent",
        "thermal_work_percent",
        "work_pacing_enabled",
        "clock",
        "allowed_process_names",
    }
    for index, raw in enumerate(raw_devices):
        if not isinstance(raw, Mapping):
            raise ValueError(f"devices[{index}] must be an object")
        unknown_device = set(raw) - device_keys
        if unknown_device:
            raise ValueError(
                f"unknown devices[{index}] keys: {', '.join(sorted(unknown_device))}"
            )
        names = raw.get("allowed_process_names", [])
        if not isinstance(names, list) or any(not isinstance(name, str) for name in names):
            raise ValueError(f"devices[{index}].allowed_process_names must be a string array")
        raw_clock = raw.get("clock", {})
        if not isinstance(raw_clock, Mapping):
            raise ValueError(f"devices[{index}].clock must be an object")
        unknown_clock = set(raw_clock) - {
            "enabled",
            "min_mhz",
            "conditioning_max_mhz",
            "target_max_mhz",
            "step_mhz",
        }
        if unknown_clock:
            raise ValueError(
                f"unknown devices[{index}].clock keys: {', '.join(sorted(unknown_clock))}"
            )
        devices.append(
            DeviceConfig(
                uuid=validate_uuid(raw.get("uuid"), f"devices[{index}].uuid"),
                enabled=raw.get("enabled", False),
                normal_power_limit_w=_optional_int(
                    raw.get("normal_power_limit_w"),
                    f"devices[{index}].normal_power_limit_w",
                    minimum=1,
                    maximum=1000,
                ),
                thermal_power_limit_w=_optional_int(
                    raw.get("thermal_power_limit_w"),
                    f"devices[{index}].thermal_power_limit_w",
                    minimum=1,
                    maximum=1000,
                ),
                normal_fan_percent=_optional_int(
                    raw.get("normal_fan_percent"),
                    f"devices[{index}].normal_fan_percent",
                    minimum=0,
                    maximum=100,
                ),
                thermal_fan_percent=_optional_int(
                    raw.get("thermal_fan_percent"),
                    f"devices[{index}].thermal_fan_percent",
                    minimum=0,
                    maximum=100,
                ),
                normal_work_percent=_required_int(
                    raw.get("normal_work_percent", 100),
                    f"devices[{index}].normal_work_percent",
                    minimum=0,
                    maximum=100,
                ),
                thermal_work_percent=_required_int(
                    raw.get("thermal_work_percent", 50),
                    f"devices[{index}].thermal_work_percent",
                    minimum=0,
                    maximum=100,
                ),
                work_pacing_enabled=raw.get("work_pacing_enabled", False),
                clock=ClockPolicy(
                    enabled=raw_clock.get("enabled", False),
                    min_mhz=_optional_int(
                        raw_clock.get("min_mhz"),
                        f"devices[{index}].clock.min_mhz",
                        minimum=100,
                        maximum=10000,
                    ),
                    conditioning_max_mhz=_optional_int(
                        raw_clock.get("conditioning_max_mhz"),
                        f"devices[{index}].clock.conditioning_max_mhz",
                        minimum=100,
                        maximum=10000,
                    ),
                    target_max_mhz=_optional_int(
                        raw_clock.get("target_max_mhz"),
                        f"devices[{index}].clock.target_max_mhz",
                        minimum=100,
                        maximum=10000,
                    ),
                    step_mhz=_required_int(
                        raw_clock.get("step_mhz", 25),
                        f"devices[{index}].clock.step_mhz",
                        minimum=1,
                        maximum=1000,
                    ),
                ),
                allowed_process_names=tuple(name.strip() for name in names),
            )
        )
    return ControllerConfig(
        state_dir=state_dir.resolve(),
        devices=tuple(devices),
        temperature=policy,
        poll_interval_seconds=_finite(
            data.get("poll_interval_seconds", 1.0), "poll_interval_seconds"
        ),
        telemetry_path=telemetry_path.resolve() if telemetry_path else None,
        live_mutations=data.get("live_mutations", False),
        restore_on_exit=data.get("restore_on_exit", True),
        owner_required=data.get("owner_required", True),
    )


def load_config(path: Path | str) -> ControllerConfig:
    config_path = Path(path).expanduser().resolve()
    if config_path.stat().st_size > MAX_CONFIG_BYTES:
        raise ValueError(f"config exceeds {MAX_CONFIG_BYTES} bytes")
    with config_path.open("r", encoding="utf-8") as stream:
        data = json.load(stream)
    return parse_config(data, base_dir=config_path.parent)


@dataclass(frozen=True, slots=True)
class GpuTelemetry:
    uuid: str
    index: int
    name: str
    temperature_c: float | None
    power_draw_w: float | None
    power_limit_w: float | None
    min_power_limit_w: float | None
    max_power_limit_w: float | None
    fan_percent: float | None
    utilization_percent: float | None
    sw_thermal_slowdown: bool | None
    hw_thermal_slowdown: bool | None
    observed_utc: str

    @property
    def thermal_slowdown(self) -> bool:
        return bool(self.sw_thermal_slowdown or self.hw_thermal_slowdown)

    def as_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["thermal_slowdown"] = self.thermal_slowdown
        return result


def _nullable_float(value: str) -> float | None:
    value = value.strip()
    if value.casefold() in {"", "n/a", "na", "not supported", "unknown"}:
        return None
    try:
        result = float(value)
    except ValueError:
        return None
    return result if math.isfinite(result) else None


def _nullable_bool(value: str) -> bool | None:
    normalized = value.strip().casefold()
    if normalized in {"active", "yes", "true", "1"}:
        return True
    if normalized in {"not active", "inactive", "no", "false", "0"}:
        return False
    return None


NVIDIA_QUERY_FIELDS = (
    "uuid",
    "index",
    "name",
    "temperature.gpu",
    "power.draw",
    "power.limit",
    "power.min_limit",
    "power.max_limit",
    "fan.speed",
    "utilization.gpu",
    "clocks_event_reasons.sw_thermal_slowdown",
    "clocks_event_reasons.hw_thermal_slowdown",
)


def parse_nvidia_inventory(output: str, *, observed_utc: str | None = None) -> tuple[GpuTelemetry, ...]:
    rows = list(csv.reader(io.StringIO(output), skipinitialspace=True))
    devices: list[GpuTelemetry] = []
    seen: set[str] = set()
    timestamp = observed_utc or utc_now()
    for row in rows:
        if not row or not any(value.strip() for value in row):
            continue
        if len(row) != len(NVIDIA_QUERY_FIELDS):
            raise ControllerError(
                f"nvidia-smi inventory row has {len(row)} fields; expected {len(NVIDIA_QUERY_FIELDS)}"
            )
        uuid = validate_uuid(row[0], "nvidia-smi uuid")
        if uuid in seen:
            raise ControllerError(f"duplicate NVIDIA UUID in inventory: {uuid}")
        seen.add(uuid)
        try:
            index = int(row[1].strip())
        except ValueError as exc:
            raise ControllerError("nvidia-smi returned an invalid GPU index") from exc
        name = row[2].strip()
        if not name:
            raise ControllerError(f"nvidia-smi returned an empty name for {uuid}")
        devices.append(
            GpuTelemetry(
                uuid=uuid,
                index=index,
                name=name,
                temperature_c=_nullable_float(row[3]),
                power_draw_w=_nullable_float(row[4]),
                power_limit_w=_nullable_float(row[5]),
                min_power_limit_w=_nullable_float(row[6]),
                max_power_limit_w=_nullable_float(row[7]),
                fan_percent=_nullable_float(row[8]),
                utilization_percent=_nullable_float(row[9]),
                sw_thermal_slowdown=_nullable_bool(row[10]),
                hw_thermal_slowdown=_nullable_bool(row[11]),
                observed_utc=timestamp,
            )
        )
    if not devices:
        raise ControllerError("nvidia-smi returned no physical GPUs")
    return tuple(devices)


@dataclass(frozen=True, slots=True)
class ProcessOwner:
    pid: int
    uuid: str
    process_name: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ActionResult:
    action: str
    uuid: str
    requested: Any
    supported: bool
    attempted: bool
    applied: bool
    verified: bool
    detail: str
    observed_after: Any = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class GpuBackend(Protocol):
    def inventory(self) -> tuple[GpuTelemetry, ...]: ...

    def owners(self, uuid: str) -> tuple[ProcessOwner, ...] | None: ...

    def set_power_limit(self, uuid: str, requested_w: int) -> ActionResult: ...

    def set_fan_percent(self, uuid: str, requested_percent: int) -> ActionResult: ...

    def set_clock_lock(self, uuid: str, min_mhz: int, max_mhz: int) -> ActionResult: ...

    def reset_clock_lock(self, uuid: str) -> ActionResult: ...


class WorkPacingAdapter(Protocol):
    def set_work_percent(self, uuid: str, requested_percent: int) -> ActionResult: ...


def _run_options(timeout: float) -> dict[str, Any]:
    options: dict[str, Any] = {
        "capture_output": True,
        "check": False,
        "text": True,
        "timeout": timeout,
    }
    if hasattr(subprocess, "STARTUPINFO"):
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        options["startupinfo"] = startupinfo
        options["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return options


class NvidiaSmiBackend:
    """Capability-aware NVIDIA backend.

    Fan writes are intentionally unsupported because ``nvidia-smi`` exposes
    telemetry for consumer cards but does not provide a portable safe fan-set
    operation.  A future adapter may implement that capability explicitly;
    this backend never guesses or shells to an untrusted command.
    """

    def __init__(
        self,
        *,
        executable: str = "nvidia-smi",
        runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    ) -> None:
        self.executable = executable
        self.runner = runner

    def _run(self, arguments: Sequence[str], timeout: float) -> subprocess.CompletedProcess[str]:
        try:
            return self.runner([self.executable, *arguments], **_run_options(timeout))
        except (OSError, subprocess.SubprocessError) as exc:
            raise ControllerError(f"NVIDIA command failed: {exc}") from exc

    def inventory(self) -> tuple[GpuTelemetry, ...]:
        result = self._run(
            [
                f"--query-gpu={','.join(NVIDIA_QUERY_FIELDS)}",
                "--format=csv,noheader,nounits",
            ],
            5.0,
        )
        if result.returncode != 0:
            detail = (result.stderr or result.stdout or "unknown NVIDIA error").strip()[:800]
            raise ControllerError(f"nvidia-smi inventory failed: {detail}")
        return parse_nvidia_inventory(result.stdout or "")

    def owners(self, uuid: str) -> tuple[ProcessOwner, ...] | None:
        validate_uuid(uuid)
        result = self._run(
            [
                "--query-compute-apps=pid,gpu_uuid,process_name",
                "--format=csv,noheader,nounits",
            ],
            5.0,
        )
        if result.returncode != 0:
            return None
        owners: list[ProcessOwner] = []
        for row in csv.reader(io.StringIO(result.stdout or ""), skipinitialspace=True):
            if not row or not any(value.strip() for value in row):
                continue
            if len(row) != 3:
                return None
            try:
                pid = int(row[0].strip())
            except ValueError:
                return None
            row_uuid = row[1].strip()
            if not UUID_PATTERN.fullmatch(row_uuid):
                return None
            # The UUID comparison is exact and case-sensitive by design; a
            # command for one physical GPU must never inherit an index mapping.
            if row_uuid != uuid:
                continue
            owners.append(ProcessOwner(pid=pid, uuid=row_uuid, process_name=row[2].strip()))
        return tuple(owners)

    def _single(self, uuid: str) -> GpuTelemetry:
        return next((device for device in self.inventory() if device.uuid == uuid), None) or self._missing(uuid)

    @staticmethod
    def _missing(uuid: str) -> GpuTelemetry:
        raise ControllerError(f"GPU UUID is not present in the physical inventory: {uuid}")

    def set_power_limit(self, uuid: str, requested_w: int) -> ActionResult:
        validate_uuid(uuid)
        before = self._single(uuid)
        if before.power_limit_w is None or before.min_power_limit_w is None or before.max_power_limit_w is None:
            return ActionResult(
                "power_limit_w",
                uuid,
                requested_w,
                supported=False,
                attempted=False,
                applied=False,
                verified=False,
                detail="power limit range is unavailable",
                observed_after=before.power_limit_w,
            )
        if not before.min_power_limit_w <= requested_w <= before.max_power_limit_w:
            return ActionResult(
                "power_limit_w",
                uuid,
                requested_w,
                supported=True,
                attempted=False,
                applied=False,
                verified=False,
                detail=(
                    f"requested power {requested_w} W is outside supported range "
                    f"{before.min_power_limit_w:g}-{before.max_power_limit_w:g} W"
                ),
                observed_after=before.power_limit_w,
            )
        if abs(before.power_limit_w - requested_w) <= REQUESTED_POWER_TOLERANCE_W:
            return ActionResult(
                "power_limit_w",
                uuid,
                requested_w,
                supported=True,
                attempted=False,
                applied=False,
                verified=True,
                detail="requested power limit already observed",
                observed_after=before.power_limit_w,
            )
        changed = self._run(
            ["-i", uuid, "--power-limit", str(requested_w)],
            15.0,
        )
        if changed.returncode != 0:
            detail = (changed.stderr or changed.stdout or "unknown NVIDIA error").strip()[:800]
            return ActionResult(
                "power_limit_w",
                uuid,
                requested_w,
                supported=True,
                attempted=True,
                applied=False,
                verified=False,
                detail=f"power-limit command failed: {detail}",
                observed_after=before.power_limit_w,
            )
        after = self._single(uuid)
        verified = after.power_limit_w is not None and abs(after.power_limit_w - requested_w) <= REQUESTED_POWER_TOLERANCE_W
        return ActionResult(
            "power_limit_w",
            uuid,
            requested_w,
            supported=True,
            attempted=True,
            applied=True,
            verified=verified,
            detail="power limit read-back verified" if verified else "power limit read-back mismatch",
            observed_after=after.power_limit_w,
        )

    def set_fan_percent(self, uuid: str, requested_percent: int) -> ActionResult:
        validate_uuid(uuid)
        return ActionResult(
            "fan_percent",
            uuid,
            requested_percent,
            supported=False,
            attempted=False,
            applied=False,
            verified=False,
            detail="fan writes are not supported by the nvidia-smi backend",
        )

    def set_clock_lock(self, uuid: str, min_mhz: int, max_mhz: int) -> ActionResult:
        """Apply an exact UUID-bound graphics-clock ceiling with ``-lgc``.

        NVIDIA exposes no portable read-back field for the requested lock
        itself.  We therefore verify both command success and that the exact
        UUID remains present in a fresh inventory.  The requested pair is
        retained in the action/state receipt so a later independent profiler
        can compare the physical clock and throttle counters.
        """

        validate_uuid(uuid)
        if isinstance(min_mhz, bool) or isinstance(max_mhz, bool):
            raise ValueError("clock bounds must be integers")
        if not isinstance(min_mhz, int) or not isinstance(max_mhz, int):
            raise ValueError("clock bounds must be integers")
        if not 100 <= min_mhz <= 10000 or not 100 <= max_mhz <= 10000:
            raise ValueError("clock bounds must be in [100,10000] MHz")
        if min_mhz > max_mhz:
            raise ValueError("clock minimum must not exceed clock maximum")
        before = self._single(uuid)
        changed = self._run(["-i", uuid, "-lgc", f"{min_mhz},{max_mhz}"], 15.0)
        if changed.returncode != 0:
            detail = (changed.stderr or changed.stdout or "unknown NVIDIA error").strip()[:800]
            return ActionResult(
                "clock_lock",
                uuid,
                {"min_mhz": min_mhz, "max_mhz": max_mhz},
                supported=True,
                attempted=True,
                applied=False,
                verified=False,
                detail=f"graphics-clock lock command failed: {detail}",
            )
        try:
            after = self._single(uuid)
        except ControllerError as exc:
            return ActionResult(
                "clock_lock",
                uuid,
                {"min_mhz": min_mhz, "max_mhz": max_mhz},
                supported=True,
                attempted=True,
                applied=True,
                verified=False,
                detail=f"graphics-clock lock read-back failed: {exc}",
            )
        return ActionResult(
            "clock_lock",
            uuid,
            {"min_mhz": min_mhz, "max_mhz": max_mhz},
            supported=True,
            attempted=True,
            applied=True,
            verified=after.uuid == uuid,
            detail=(
                "graphics-clock lock UUID read-back verified"
                if after.uuid == uuid
                else "graphics-clock lock UUID read-back mismatch"
            ),
            observed_after={
                "uuid": after.uuid,
                "temperature_c": after.temperature_c,
                "graphics_clock_mhz": getattr(after, "graphics_clock_mhz", None),
            },
        )

    def reset_clock_lock(self, uuid: str) -> ActionResult:
        """Restore the driver-selected graphics clock with ``-rgc``."""

        validate_uuid(uuid)
        self._single(uuid)
        changed = self._run(["-i", uuid, "-rgc"], 15.0)
        if changed.returncode != 0:
            detail = (changed.stderr or changed.stdout or "unknown NVIDIA error").strip()[:800]
            return ActionResult(
                "clock_reset",
                uuid,
                "driver_default",
                supported=True,
                attempted=True,
                applied=False,
                verified=False,
                detail=f"graphics-clock reset command failed: {detail}",
            )
        try:
            after = self._single(uuid)
        except ControllerError as exc:
            return ActionResult(
                "clock_reset",
                uuid,
                "driver_default",
                supported=True,
                attempted=True,
                applied=True,
                verified=False,
                detail=f"graphics-clock reset read-back failed: {exc}",
            )
        return ActionResult(
            "clock_reset",
            uuid,
            "driver_default",
            supported=True,
            attempted=True,
            applied=True,
            verified=after.uuid == uuid,
            detail=(
                "graphics-clock reset UUID read-back verified"
                if after.uuid == uuid
                else "graphics-clock reset UUID read-back mismatch"
            ),
            observed_after={"uuid": after.uuid},
        )


class FilePacingAdapter:
    """Create-only work-pacing handoff for a miner that opts into the contract."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def set_work_percent(self, uuid: str, requested_percent: int) -> ActionResult:
        validate_uuid(uuid)
        if not 0 <= requested_percent <= 100:
            raise ValueError("work pacing must be in [0,100]")
        payload = {
            "schema": "gapminer-gpu-work-pacing-v1",
            "uuid": uuid,
            "work_percent": requested_percent,
            "updated_utc": utc_now(),
            "requires_miner_opt_in": True,
        }
        path = self.directory / f"{uuid}.pacing.json"
        _atomic_json_write(path, payload)
        return ActionResult(
            "work_percent",
            uuid,
            requested_percent,
            supported=True,
            attempted=True,
            applied=True,
            verified=path.is_file(),
            detail="create-only pacing handoff written; miner must opt in",
        )


class JsonlTelemetrySink:
    def __init__(self, path: Path) -> None:
        self.path = path

    def emit(self, event: Mapping[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        record = dict(event)
        record.setdefault("schema", TELEMETRY_SCHEMA)
        record.setdefault("observed_utc", utc_now())
        encoded = (json.dumps(record, ensure_ascii=True, sort_keys=True, separators=(",", ":")) + "\n").encode(
            "utf-8"
        )
        with self.path.open("ab") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())


def _atomic_json_write(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=True, sort_keys=True, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, path)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)


class ThermalHysteresis:
    """Two-threshold state machine with thermal slowdown as an independent trigger."""

    def __init__(self, policy: TemperaturePolicy, *, initial_mode: str = "normal") -> None:
        if initial_mode not in {"normal", "throttled"}:
            raise ValueError("initial_mode must be normal or throttled")
        self.policy = policy
        self.mode = initial_mode

    def update(self, telemetry: GpuTelemetry | None) -> str:
        if (
            telemetry is None
            or telemetry.temperature_c is None
            or not math.isfinite(float(telemetry.temperature_c))
        ):
            return self.mode
        if self.mode == "normal":
            if telemetry.thermal_slowdown or telemetry.temperature_c >= self.policy.upper_c:
                self.mode = "throttled"
        elif not telemetry.thermal_slowdown and telemetry.temperature_c <= self.policy.lower_c:
            self.mode = "normal"
        return self.mode


@dataclass(frozen=True, slots=True)
class AdaptiveClockDecision:
    mode: str
    min_mhz: int | None
    max_mhz: int | None
    safe: bool
    reason: str

    @property
    def requested(self) -> dict[str, int] | None:
        if self.min_mhz is None or self.max_mhz is None:
            return None
        return {"min_mhz": self.min_mhz, "max_mhz": self.max_mhz}


class AdaptiveClockStateMachine:
    """Condition, cool, then raise a clock ceiling in bounded steps.

    The state machine has no wall-clock or miner-duty-cycle assumptions.  Each
    valid telemetry sample is one decision point.  A failed backend action is
    handled by the caller by restoring the previous snapshot, so a lost
    ownership/telemetry gate can never silently advance the ceiling.
    """

    MODES = {"conditioning", "ramping", "holding"}

    def __init__(
        self,
        clock: ClockPolicy,
        temperature: TemperaturePolicy,
        *,
        mode: str = "conditioning",
        ceiling_mhz: int | None = None,
    ) -> None:
        if mode not in self.MODES:
            raise ValueError(f"clock mode must be one of {sorted(self.MODES)}")
        self.clock = clock
        self.temperature = temperature
        if not clock.enabled:
            self.mode = "conditioning"
            self.ceiling_mhz = None
            return
        assert clock.conditioning_max_mhz is not None
        candidate = clock.conditioning_max_mhz if ceiling_mhz is None else ceiling_mhz
        if not clock.min_mhz <= candidate <= clock.target_max_mhz:
            raise ValueError("persisted clock ceiling is outside the configured range")
        # A persisted conditioning state is always clamped to the safe entry
        # ceiling.  This also repairs an interrupted write from an older build.
        self.mode = mode
        self.ceiling_mhz = (
            clock.conditioning_max_mhz if mode == "conditioning" else candidate
        )

    def snapshot(self) -> dict[str, Any]:
        return {"mode": self.mode, "ceiling_mhz": self.ceiling_mhz}

    def restore(self, snapshot: Mapping[str, Any]) -> None:
        mode = snapshot.get("mode", "conditioning")
        ceiling = snapshot.get("ceiling_mhz")
        restored = AdaptiveClockStateMachine(
            self.clock,
            self.temperature,
            mode=mode,
            ceiling_mhz=ceiling,
        )
        self.mode = restored.mode
        self.ceiling_mhz = restored.ceiling_mhz

    def decide(self, telemetry: GpuTelemetry | None) -> AdaptiveClockDecision:
        if not self.clock.enabled:
            return AdaptiveClockDecision(
                "conditioning", None, None, True, "clock control disabled"
            )
        assert self.clock.min_mhz is not None
        assert self.clock.conditioning_max_mhz is not None
        assert self.clock.target_max_mhz is not None
        if telemetry is None or telemetry.temperature_c is None:
            return AdaptiveClockDecision(
                self.mode,
                self.clock.min_mhz,
                self.ceiling_mhz,
                False,
                "temperature telemetry unavailable; clock state held",
            )
        try:
            temperature = float(telemetry.temperature_c)
        except (TypeError, ValueError):
            temperature = math.nan
        if not math.isfinite(temperature):
            return AdaptiveClockDecision(
                self.mode,
                self.clock.min_mhz,
                self.ceiling_mhz,
                False,
                "temperature telemetry invalid; clock state held",
            )
        # A missing throttle reason is not interpreted as "not throttling".
        # This is intentionally fail-closed for adapters that cannot provide
        # the two independent NVIDIA slowdown fields.
        if telemetry.sw_thermal_slowdown is None or telemetry.hw_thermal_slowdown is None:
            return AdaptiveClockDecision(
                self.mode,
                self.clock.min_mhz,
                self.ceiling_mhz,
                False,
                "thermal slowdown telemetry unavailable; clock state held",
            )
        if telemetry.thermal_slowdown or temperature >= self.temperature.upper_c:
            self.mode = "conditioning"
            self.ceiling_mhz = self.clock.conditioning_max_mhz
            return AdaptiveClockDecision(
                self.mode,
                self.clock.min_mhz,
                self.ceiling_mhz,
                True,
                "thermal slowdown or upper threshold; conditioning ceiling",
            )

        if self.mode == "conditioning":
            if temperature <= self.temperature.condition_release_c:
                # One complete cool sample establishes that conditioning has
                # succeeded.  The next sample is the first ramp step.
                self.mode = "ramping"
            return AdaptiveClockDecision(
                self.mode,
                self.clock.min_mhz,
                self.ceiling_mhz,
                True,
                "conditioning held until release threshold",
            )

        if temperature > self.temperature.condition_release_c:
            self.mode = "holding"
            return AdaptiveClockDecision(
                self.mode,
                self.clock.min_mhz,
                self.ceiling_mhz,
                True,
                "above release threshold; ceiling held",
            )

        # ``holding`` and ``ramping`` both require a cool sample before the
        # next bounded step.  No step can skip directly to the target ceiling.
        self.mode = "ramping"
        self.ceiling_mhz = min(
            self.clock.target_max_mhz,
            self.ceiling_mhz + self.clock.step_mhz,
        )
        return AdaptiveClockDecision(
            self.mode,
            self.clock.min_mhz,
            self.ceiling_mhz,
            True,
            "cool sample; one clock ceiling step",
        )


class GpuController:
    """A bounded loop that plans or applies system control independently of mining."""

    def __init__(
        self,
        config: ControllerConfig,
        backend: GpuBackend,
        *,
        pacing: WorkPacingAdapter | None = None,
        telemetry: JsonlTelemetrySink | None = None,
        clock: Callable[[], str] = utc_now,
        live_gate: bool = False,
    ) -> None:
        if not isinstance(live_gate, bool):
            raise ValueError("live_gate must be a boolean")
        self.config = config
        self.backend = backend
        self.pacing = pacing
        self.clock = clock
        self.live_gate = live_gate
        telemetry_path = config.telemetry_path or config.state_dir / "telemetry.jsonl"
        self.telemetry = telemetry or JsonlTelemetrySink(telemetry_path)
        self.state_path = config.state_dir / "controller-state.json"
        self._state = self._load_state()
        self._hysteresis: dict[str, ThermalHysteresis] = {
            device.uuid: ThermalHysteresis(
                config.temperature,
                initial_mode=self._state["devices"].get(device.uuid, {}).get("mode", "normal"),
            )
            for device in config.devices
        }
        self._clock_states: dict[str, AdaptiveClockStateMachine] = {}
        for device in config.devices:
            if not device.clock.enabled:
                continue
            persisted = self._state["devices"].get(device.uuid, {}).get("clock", {})
            if not isinstance(persisted, Mapping):
                persisted = {}
            self._clock_states[device.uuid] = AdaptiveClockStateMachine(
                device.clock,
                config.temperature,
                mode=persisted.get("mode", "conditioning"),
                ceiling_mhz=persisted.get("ceiling_mhz"),
            )
        self._closed = False

    @property
    def live_enabled(self) -> bool:
        """Return the conjunction of the config and process-local live gates."""

        return self.config.live_mutations and self.live_gate

    def _load_state(self) -> dict[str, Any]:
        if not self.state_path.exists():
            return {"schema": STATE_SCHEMA, "devices": {}, "created_utc": self.clock()}
        if self.state_path.stat().st_size > MAX_STATE_BYTES:
            raise ControllerError(f"state exceeds {MAX_STATE_BYTES} bytes")
        with self.state_path.open("r", encoding="utf-8") as stream:
            state = json.load(stream)
        if not isinstance(state, dict) or state.get("schema") != STATE_SCHEMA:
            raise ControllerError("controller state schema mismatch; refusing to reuse a baseline")
        if not isinstance(state.get("devices"), dict):
            raise ControllerError("controller state devices object is invalid")
        return state

    def _save_state(self) -> None:
        _atomic_json_write(self.state_path, self._state)

    def _emit(self, event: str, *, uuid: str | None = None, **payload: Any) -> None:
        record: dict[str, Any] = {
            "schema": TELEMETRY_SCHEMA,
            "event": event,
            "observed_utc": self.clock(),
            "controller_live_mutations": self.live_enabled,
        }
        if uuid is not None:
            record["uuid"] = uuid
        record.update(payload)
        self.telemetry.emit(record)

    @staticmethod
    def _owner_detail(
        owners: tuple[ProcessOwner, ...] | None,
        device: DeviceConfig,
    ) -> tuple[bool, str]:
        if owners is None:
            return False, "compute-process ownership query unavailable"
        if not owners:
            return False, "no process is currently bound to this exact GPU UUID"
        mismatched_uuid = [owner.uuid for owner in owners if owner.uuid != device.uuid]
        if mismatched_uuid:
            return False, f"ownership UUID mismatch: {', '.join(mismatched_uuid)}"
        malformed = [owner.process_name for owner in owners if owner.pid <= 0 or not owner.process_name.strip()]
        if malformed:
            return False, "malformed process ownership telemetry"
        if device.allowed_process_names:
            allowed = {name.casefold() for name in device.allowed_process_names}
            unexpected = [owner.process_name for owner in owners if owner.process_name.casefold() not in allowed]
            if unexpected:
                return False, f"unexpected process ownership on UUID: {', '.join(unexpected)}"
        return True, "exact UUID process ownership verified"

    def _baseline(self, uuid: str, telemetry: GpuTelemetry) -> dict[str, Any]:
        runtime = self._state["devices"].setdefault(uuid, {})
        baseline = runtime.get("baseline")
        if baseline is None:
            baseline = {
                "uuid": uuid,
                "captured_utc": self.clock(),
                "power_limit_w": telemetry.power_limit_w,
                "fan_percent": telemetry.fan_percent,
                "work_percent": 100,
            }
            runtime["baseline"] = baseline
            # Persist the baseline before any later action in this tick can
            # mutate hardware.  This is the write-ahead recovery boundary for
            # power/fan/work and for the clock reset marker added by ``tick``.
            self._save_state()
        return baseline

    def _planned_action(
        self,
        action: str,
        uuid: str,
        requested: Any,
        *,
        owner_ok: bool,
        owner_detail: str,
    ) -> ActionResult:
        if not owner_ok:
            return ActionResult(
                action,
                uuid,
                requested,
                supported=True,
                attempted=False,
                applied=False,
                verified=False,
                detail=f"blocked: {owner_detail}",
            )
        return ActionResult(
            action,
            uuid,
            requested,
            supported=True,
            attempted=False,
            applied=False,
            verified=False,
            detail="live mutations disabled; action is planned only",
        )

    def _apply_action(
        self,
        action: str,
        uuid: str,
        requested: Any,
        *,
        owner_ok: bool,
        owner_detail: str,
    ) -> ActionResult:
        if not self.live_enabled:
            return self._planned_action(
                action, uuid, requested, owner_ok=owner_ok, owner_detail=owner_detail
            )
        if not owner_ok:
            return self._planned_action(
                action, uuid, requested, owner_ok=False, owner_detail=owner_detail
            )
        if action == "power_limit_w":
            return self.backend.set_power_limit(uuid, int(requested))
        if action == "fan_percent":
            return self.backend.set_fan_percent(uuid, int(requested))
        if action == "clock_lock":
            method = getattr(self.backend, "set_clock_lock", None)
            if not callable(method):
                return ActionResult(
                    action,
                    uuid,
                    requested,
                    supported=False,
                    attempted=False,
                    applied=False,
                    verified=False,
                    detail="graphics-clock lock capability is unavailable",
                )
            if not isinstance(requested, Mapping):
                raise ControllerError("clock_lock request must be an object")
            return method(
                uuid,
                int(requested["min_mhz"]),
                int(requested["max_mhz"]),
            )
        if action == "work_percent":
            if self.pacing is None:
                return ActionResult(
                    action,
                    uuid,
                    requested,
                    supported=False,
                    attempted=False,
                    applied=False,
                    verified=False,
                    detail="no miner work-pacing adapter is configured",
                )
            return self.pacing.set_work_percent(uuid, int(requested))
        raise ControllerError(f"unknown action: {action}")

    def _restore_action(self, action: str, uuid: str, requested: Any) -> ActionResult:
        if not self.live_enabled:
            return ActionResult(
                action,
                uuid,
                requested,
                supported=True,
                attempted=False,
                applied=False,
                verified=False,
                detail="live mutations disabled; restore is planned only",
            )
        if action == "power_limit_w":
            return self.backend.set_power_limit(uuid, int(requested))
        if action == "work_percent" and self.pacing is not None:
            return self.pacing.set_work_percent(uuid, int(requested))
        if action == "fan_percent":
            return self.backend.set_fan_percent(uuid, int(requested))
        if action == "clock_reset":
            method = getattr(self.backend, "reset_clock_lock", None)
            if not callable(method):
                return ActionResult(
                    action,
                    uuid,
                    requested,
                    supported=False,
                    attempted=False,
                    applied=False,
                    verified=False,
                    detail="graphics-clock reset capability is unavailable",
                )
            return method(uuid)
        return ActionResult(
            action,
            uuid,
            requested,
            supported=False,
            attempted=False,
            applied=False,
            verified=False,
            detail="restore capability is unavailable",
        )

    def tick(self) -> list[ActionResult]:
        if self._closed:
            raise ControllerError("controller is already closed")
        try:
            inventory = self.backend.inventory()
        except Exception as exc:
            self._emit("backend_error", error=str(exc))
            if self.config.restore_on_exit:
                self.restore_all(reason="inventory failure")
            return []
        if len({device.uuid for device in inventory}) != len(inventory):
            self._emit("backend_error", error="backend returned duplicate GPU UUIDs")
            if self.config.restore_on_exit:
                self.restore_all(reason="duplicate inventory UUID")
            return []
        by_uuid = {device.uuid: device for device in inventory}
        results: list[ActionResult] = []
        for device in self.config.devices:
            telemetry = by_uuid.get(device.uuid)
            if telemetry is None:
                self._emit("device_missing", uuid=device.uuid)
                continue
            invalid_temperature = False
            if telemetry.temperature_c is not None:
                try:
                    invalid_temperature = not math.isfinite(float(telemetry.temperature_c))
                except (TypeError, ValueError):
                    invalid_temperature = True
            if telemetry.temperature_c is None or invalid_temperature or (
                device.clock.enabled
                and (
                    telemetry.sw_thermal_slowdown is None
                    or telemetry.hw_thermal_slowdown is None
                )
            ):
                # A missing thermal sample must never be interpreted as a cool
                # GPU.  Hold the previous mode and desired action until a
                # valid sample arrives; in particular do not increase work or
                # power merely because telemetry disappeared.
                detail = "temperature unavailable; holding current control state"
                if invalid_temperature:
                    detail = "temperature telemetry invalid; holding current control state"
                elif telemetry.temperature_c is not None:
                    detail = "thermal slowdown telemetry unavailable; holding current control state"
                self._emit(
                    "telemetry_unavailable",
                    uuid=device.uuid,
                    device=telemetry.as_dict(),
                    detail=detail,
                )
                continue
            baseline = self._baseline(device.uuid, telemetry)
            if device.clock.enabled and "clock_lock" not in baseline:
                # The only portable baseline for an NVIDIA clock lock is the
                # driver-selected state.  Persist the reset action before the
                # first live mutation so an interrupted process remains
                # recoverable by a later close/restore pass.
                baseline["clock_lock"] = {
                    "restore": "driver_default",
                    "captured_utc": self.clock(),
                    "armed": False,
                    "pending": False,
                }
                self._save_state()
            runtime = self._state["devices"].setdefault(device.uuid, {})
            mode = self._hysteresis[device.uuid].update(telemetry)
            runtime["mode"] = mode
            runtime["last_observed"] = telemetry.as_dict()

            clock_machine = self._clock_states.get(device.uuid)
            clock_snapshot: dict[str, Any] | None = None
            clock_decision: AdaptiveClockDecision | None = None
            clock_requested: dict[str, int] | None = None
            clock_action_result: ActionResult | None = None
            if clock_machine is not None and device.enabled:
                clock_snapshot = clock_machine.snapshot()
                clock_decision = clock_machine.decide(telemetry)
                if clock_decision.safe:
                    clock_requested = clock_decision.requested
                runtime["clock"] = clock_machine.snapshot()
                runtime["clock_decision"] = {
                    "mode": clock_decision.mode,
                    "safe": clock_decision.safe,
                    "reason": clock_decision.reason,
                    "requested": clock_requested,
                    "observed_utc": self.clock(),
                }

            owners: tuple[ProcessOwner, ...] | None = ()
            owner_detail = "ownership check disabled by config"
            owner_ok = True
            if self.config.owner_required:
                try:
                    owners = self.backend.owners(device.uuid)
                except Exception as exc:
                    owners = None
                    owner_detail = f"ownership query failed: {exc}"
                else:
                    owner_ok, owner_detail = self._owner_detail(owners, device)
                runtime["owners"] = [owner.as_dict() for owner in (owners or ())]

            desired_work = 0 if not device.enabled else (
                device.thermal_work_percent if mode == "throttled" else device.normal_work_percent
            )
            desired_power = (
                device.thermal_power_limit_w
                if mode == "throttled"
                else device.normal_power_limit_w
            )
            if desired_power is None and mode == "normal":
                desired_power = baseline.get("power_limit_w")
            desired_fan = device.thermal_fan_percent if mode == "throttled" else device.normal_fan_percent
            intents: list[tuple[str, Any]] = []
            if clock_requested is not None:
                intents.append(("clock_lock", clock_requested))
            if desired_power is not None and device.enabled:
                intents.append(("power_limit_w", desired_power))
            if desired_fan is not None and device.enabled:
                intents.append(("fan_percent", desired_fan))
            if device.work_pacing_enabled and self.pacing is not None:
                intents.append(("work_percent", desired_work))

            for action, requested in intents:
                prior = runtime.setdefault("desired", {}).get(action)
                if prior == requested:
                    continue
                if action == "clock_lock" and self.live_enabled and owner_ok:
                    clock_baseline = baseline.get("clock_lock")
                    if isinstance(clock_baseline, dict):
                        # Write-ahead marker: if the process dies after
                        # nvidia-smi accepts -lgc but before the result is
                        # persisted, the next close/recovery pass still knows
                        # to issue -rgc.
                        clock_baseline["pending"] = True
                        self._save_state()
                try:
                    result = self._apply_action(
                        action,
                        device.uuid,
                        requested,
                        owner_ok=owner_ok,
                        owner_detail=owner_detail,
                    )
                except Exception as exc:
                    result = ActionResult(
                        action,
                        device.uuid,
                        requested,
                        supported=True,
                        attempted=True,
                        applied=False,
                        verified=False,
                        detail=f"action failed: {exc}",
                    )
                    self._emit("action_error", uuid=device.uuid, action=result.as_dict())
                # A blocked, dry-run, unsupported, or failed request must not
                # be recorded as completed.  Otherwise an ownership recovery
                # or backend capability change could be hidden by stale state.
                if result.verified:
                    runtime["desired"][action] = requested
                else:
                    runtime.setdefault("desired", {}).pop(action, None)
                if action == "clock_lock":
                    clock_action_result = result
                results.append(result)

            if (
                isinstance(baseline.get("clock_lock"), dict)
                and clock_action_result is not None
                and clock_action_result.verified
            ):
                # Do not reset an untouched GPU on close merely because a
                # clock policy was configured.  ``armed`` is the durable
                # proof that this controller actually applied a lock.
                baseline["clock_lock"]["armed"] = True
                baseline["clock_lock"]["pending"] = False

            if clock_machine is not None and clock_snapshot is not None:
                # A clock transition is committed only after exact ownership
                # and (when a new lock was needed) backend verification.  A
                # blocked or failed action leaves the previous safe state in
                # memory, so ownership recovery retries the same ceiling
                # instead of silently advancing the ramp.
                if (
                    not owner_ok
                    or (
                        clock_requested is not None
                        and clock_action_result is not None
                        and not clock_action_result.verified
                    )
                ):
                    clock_machine.restore(clock_snapshot)
                runtime["clock"] = clock_machine.snapshot()

            self._emit(
                "telemetry",
                uuid=device.uuid,
                device=telemetry.as_dict(),
                mode=mode,
                enabled=device.enabled,
                owners=[owner.as_dict() for owner in (owners or ())],
                ownership_verified=owner_ok,
                ownership_detail=owner_detail,
                clock_control=(
                    {
                        "mode": clock_decision.mode,
                        "safe": clock_decision.safe,
                        "reason": clock_decision.reason,
                        "requested": clock_requested,
                        "state": clock_machine.snapshot() if clock_machine is not None else None,
                    }
                    if clock_decision is not None
                    else None
                ),
                actions=[result.as_dict() for result in results if result.uuid == device.uuid],
            )
        self._save_state()
        return results

    def restore_all(self, *, reason: str) -> list[ActionResult]:
        results: list[ActionResult] = []
        for device in self.config.devices:
            runtime = self._state["devices"].get(device.uuid, {})
            baseline = runtime.get("baseline")
            if not isinstance(baseline, Mapping):
                continue
            if (
                isinstance(baseline.get("clock_lock"), Mapping)
                and (
                    baseline["clock_lock"].get("armed") is True
                    or baseline["clock_lock"].get("pending") is True
                )
            ):
                try:
                    result = self._restore_action(
                        "clock_reset", device.uuid, "driver_default"
                    )
                except Exception as exc:
                    result = ActionResult(
                        "clock_reset",
                        device.uuid,
                        "driver_default",
                        supported=True,
                        attempted=True,
                        applied=False,
                        verified=False,
                        detail=f"restore failed: {exc}",
                    )
                results.append(result)
                if result.verified and isinstance(baseline.get("clock_lock"), dict):
                    baseline["clock_lock"]["armed"] = False
                    baseline["clock_lock"]["pending"] = False
                    runtime.setdefault("desired", {}).pop("clock_lock", None)
                    machine = self._clock_states.get(device.uuid)
                    if machine is not None:
                        machine.restore({"mode": "conditioning", "ceiling_mhz": machine.clock.conditioning_max_mhz})
            if baseline.get("power_limit_w") is not None:
                try:
                    result = self._restore_action(
                        "power_limit_w", device.uuid, baseline["power_limit_w"]
                    )
                except Exception as exc:
                    result = ActionResult(
                        "power_limit_w",
                        device.uuid,
                        baseline["power_limit_w"],
                        supported=True,
                        attempted=True,
                        applied=False,
                        verified=False,
                        detail=f"restore failed: {exc}",
                    )
                results.append(result)
            if device.work_pacing_enabled and self.pacing is not None:
                try:
                    result = self._restore_action("work_percent", device.uuid, baseline.get("work_percent", 100))
                except Exception as exc:
                    result = ActionResult(
                        "work_percent",
                        device.uuid,
                        baseline.get("work_percent", 100),
                        supported=True,
                        attempted=True,
                        applied=False,
                        verified=False,
                        detail=f"restore failed: {exc}",
                    )
                results.append(result)
            if baseline.get("fan_percent") is not None:
                try:
                    result = self._restore_action(
                        "fan_percent", device.uuid, baseline["fan_percent"]
                    )
                except Exception as exc:
                    result = ActionResult(
                        "fan_percent",
                        device.uuid,
                        baseline["fan_percent"],
                        supported=True,
                        attempted=True,
                        applied=False,
                        verified=False,
                        detail=f"restore failed: {exc}",
                    )
                results.append(result)
            self._emit(
                "restore",
                uuid=device.uuid,
                reason=reason,
                actions=[result.as_dict() for result in results if result.uuid == device.uuid],
            )
            runtime["restored_utc"] = self.clock()
        self._save_state()
        return results

    def close(self) -> None:
        if self._closed:
            return
        try:
            if self.config.restore_on_exit:
                self.restore_all(reason="controller close")
        finally:
            self._closed = True

    def run_forever(self) -> None:
        try:
            while True:
                self.tick()
                time.sleep(self.config.poll_interval_seconds)
        except KeyboardInterrupt:
            self._emit("stop_requested", reason="keyboard interrupt")
        except Exception as exc:
            self._emit("controller_error", error=str(exc))
            if self.config.restore_on_exit:
                self.restore_all(reason="controller exception")
            raise
        finally:
            self.close()


def _load_json(path: Path) -> Mapping[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, Mapping):
        raise ValueError("JSON root must be an object")
    return value


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="UUID-bound GapMiner GPU controller")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--once", action="store_true", help="sample and plan/apply one tick")
    parser.add_argument(
        "--allow-live",
        action="store_true",
        help="second explicit gate enabling backend writes; omitted means read/plan only",
    )
    args = parser.parse_args(argv)
    config = load_config(args.config)
    # Live mutation requires both the durable configuration opt-in and this
    # process-local second gate.  Supplying ``--allow-live`` can never turn on
    # a config that was written read-only; omitting it always forces a dry run.
    backend = NvidiaSmiBackend()
    pacing = FilePacingAdapter(config.state_dir / "pacing")
    controller = GpuController(config, backend, pacing=pacing, live_gate=args.allow_live)
    if args.once:
        try:
            controller.tick()
        finally:
            controller.close()
    else:
        controller.run_forever()
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised by CLI smoke only
    raise SystemExit(main())

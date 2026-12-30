"""Small create-only UI/controller handoff.

The Horizon UI (or another operator UI) can use these functions without
owning GPU privileges or sharing miner pages.  Requests are immutable files;
the controller is the only component that may interpret them and its response
must echo the exact request ID and GPU UUID.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

try:  # Supports both package imports and unittest discovery from this folder.
    from .controller import MAX_CONFIG_BYTES, ClockPolicy, validate_uuid
except ImportError:  # pragma: no cover - exercised by direct discovery import.
    from controller import MAX_CONFIG_BYTES, ClockPolicy, validate_uuid


REQUEST_SCHEMA = "gapminer-gpu-controller-ui-request-v1"
RESPONSE_SCHEMA = "gapminer-gpu-controller-ui-response-v1"
MAX_UI_BYTES = 64 * 1024
REQUEST_ID_PATTERN = re.compile(r"\A[a-zA-Z0-9_-]{1,128}\Z")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


@dataclass(frozen=True, slots=True)
class UiRequest:
    request_id: str
    uuid: str
    enabled: bool
    requested_utc: str
    lower_c: float | None = None
    upper_c: float | None = None
    condition_release_c: float | None = None
    thermal_work_percent: int | None = None
    clock: Mapping[str, Any] | None = None

    def validate(self) -> None:
        if not REQUEST_ID_PATTERN.fullmatch(self.request_id):
            raise ValueError("request_id must contain only ASCII letters, digits, '_' or '-'")
        validate_uuid(self.uuid)
        if not isinstance(self.enabled, bool):
            raise ValueError("enabled must be a boolean")
        if not isinstance(self.requested_utc, str) or not self.requested_utc.strip():
            raise ValueError("requested_utc must be a non-empty ISO timestamp")
        if self.lower_c is not None or self.upper_c is not None:
            if self.lower_c is None or self.upper_c is None or self.lower_c >= self.upper_c:
                raise ValueError("lower_c and upper_c must be supplied as an increasing pair")
            if not 20 <= self.lower_c <= 110 or not 20 <= self.upper_c <= 110:
                raise ValueError("temperature thresholds must be in [20,110] C")
        if self.condition_release_c is not None:
            if not 20 <= self.condition_release_c <= 110:
                raise ValueError("condition_release_c must be in [20,110] C")
            if self.upper_c is not None and self.condition_release_c >= self.upper_c:
                raise ValueError("condition_release_c must be lower than upper_c")
        if self.thermal_work_percent is not None and not 0 <= self.thermal_work_percent <= 100:
            raise ValueError("thermal_work_percent must be in [0,100]")
        if self.clock is not None:
            if not isinstance(self.clock, Mapping):
                raise ValueError("clock must be an object or null")
            unknown = set(self.clock) - {
                "enabled",
                "min_mhz",
                "conditioning_max_mhz",
                "target_max_mhz",
                "step_mhz",
            }
            if unknown:
                raise ValueError(f"unknown clock keys: {', '.join(sorted(unknown))}")
            try:
                ClockPolicy(
                    enabled=self.clock.get("enabled", False),
                    min_mhz=self.clock.get("min_mhz"),
                    conditioning_max_mhz=self.clock.get("conditioning_max_mhz"),
                    target_max_mhz=self.clock.get("target_max_mhz"),
                    step_mhz=self.clock.get("step_mhz", 25),
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid clock policy: {exc}") from exc


@dataclass(frozen=True, slots=True)
class UiResponse:
    request_id: str
    uuid: str
    status: str
    detail: str
    observed_utc: str | None
    controller_generation: str | None

    @property
    def applied(self) -> bool:
        return self.status == "applied"


def _json_load_unique(data: bytes) -> Mapping[str, Any]:
    if len(data) > MAX_UI_BYTES:
        raise ValueError(f"UI object exceeds {MAX_UI_BYTES} bytes")

    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate object key: {key}")
            result[key] = value
        return result

    value = json.loads(data.decode("utf-8"), object_pairs_hook=pairs)
    if not isinstance(value, Mapping):
        raise ValueError("UI object root must be an object")
    return value


def _request_payload(request: UiRequest) -> dict[str, Any]:
    request.validate()
    return {
        "schema": REQUEST_SCHEMA,
        "request_id": request.request_id,
        "uuid": request.uuid,
        "enabled": request.enabled,
        "lower_c": request.lower_c,
        "upper_c": request.upper_c,
        "condition_release_c": request.condition_release_c,
        "thermal_work_percent": request.thermal_work_percent,
        "clock": dict(request.clock) if request.clock is not None else None,
        "requested_utc": request.requested_utc,
        "status": "pending",
        "requires_controller_handler": True,
    }


def write_request_create_only(directory: Path | str, request: UiRequest) -> Path:
    """Write one immutable request and refuse every overwrite."""

    payload = _request_payload(request)
    target_dir = Path(directory)
    if not target_dir.is_dir():
        raise ValueError("UI request directory does not exist")
    path = target_dir / f"{request.request_id}.request.json"
    encoded = (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    if len(encoded) > MAX_UI_BYTES:
        raise ValueError("UI request exceeds size limit")
    try:
        with path.open("xb") as stream:
            stream.write(encoded)
            stream.flush()
    except FileExistsError as exc:
        raise ValueError(f"request already exists: {path.name}") from exc
    return path


def parse_response(data: bytes, expected: UiRequest) -> UiResponse:
    expected.validate()
    root = _json_load_unique(data)
    keys = {
        "schema",
        "request_id",
        "uuid",
        "status",
        "detail",
        "observed_utc",
        "controller_generation",
    }
    if set(root) != keys:
        raise ValueError("UI response schema keys are invalid")
    if root.get("schema") != RESPONSE_SCHEMA:
        raise ValueError("UI response schema identity is invalid")
    if root.get("request_id") != expected.request_id:
        raise ValueError("UI response request_id mismatch")
    if root.get("uuid") != expected.uuid:
        raise ValueError("UI response UUID mismatch")
    status = root.get("status")
    if status not in {"applied", "rejected"}:
        raise ValueError("UI response status must be applied or rejected")
    if not isinstance(root.get("detail"), str):
        raise ValueError("UI response detail must be a string")
    observed = root.get("observed_utc")
    generation = root.get("controller_generation")
    if observed is not None and not isinstance(observed, str):
        raise ValueError("UI response observed_utc must be a string or null")
    if generation is not None and not isinstance(generation, str):
        raise ValueError("UI response controller_generation must be a string or null")
    if status == "applied" and (observed is None or generation is None):
        raise ValueError("APPLIED UI response requires observed_utc and controller_generation")
    if status == "rejected" and (observed is not None or generation is not None):
        raise ValueError("REJECTED UI response must not claim controller evidence")
    return UiResponse(
        request_id=expected.request_id,
        uuid=expected.uuid,
        status=status,
        detail=root["detail"],
        observed_utc=observed,
        controller_generation=generation,
    )


def read_response(path: Path | str, expected: UiRequest) -> UiResponse:
    response_path = Path(path)
    if response_path.stat().st_size > MAX_UI_BYTES:
        raise ValueError("UI response exceeds size limit")
    return parse_response(response_path.read_bytes(), expected)


def read_controller_state(path: Path | str) -> Mapping[str, Any]:
    """Read a bounded snapshot for a UI status endpoint; never controls a GPU."""

    state_path = Path(path)
    if state_path.stat().st_size > MAX_CONFIG_BYTES * 4:
        raise ValueError("controller state exceeds bounded UI read size")
    value = _json_load_unique(state_path.read_bytes())
    if value.get("schema") != "gapminer-gpu-controller-state-v1":
        raise ValueError("controller state schema identity is invalid")
    return value

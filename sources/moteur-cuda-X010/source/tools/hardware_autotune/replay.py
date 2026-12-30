"""Strict deterministic in-memory replay for offline policies."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Iterable

from .policy import PredictiveSafetyPolicy
from .types import ControlProfile, PolicyDecision, TelemetryFrame, finite


@dataclass(frozen=True, slots=True)
class ReplayPoint:
    decision_at_s: float
    telemetry: TelemetryFrame | None
    requested: ControlProfile

    def __post_init__(self) -> None:
        finite(self.decision_at_s, "decision_at_s")


@dataclass(frozen=True, slots=True)
class ReplayResult:
    decisions: tuple[PolicyDecision, ...]
    canonical_sha256: str


def run_replay(
    policy: PredictiveSafetyPolicy,
    points: Iterable[ReplayPoint],
) -> ReplayResult:
    rows = tuple(points)
    for index in range(1, len(rows)):
        if rows[index].decision_at_s <= rows[index - 1].decision_at_s:
            raise ValueError("replay decision times must be strictly increasing")
    decisions = tuple(
        policy.decide(
            now_s=point.decision_at_s,
            telemetry=point.telemetry,
            requested=point.requested,
        )
        for point in rows
    )
    payload = [asdict(decision) for decision in decisions]
    encoded = json.dumps(
        payload,
        ensure_ascii=True,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return ReplayResult(decisions=decisions, canonical_sha256=hashlib.sha256(encoded).hexdigest())

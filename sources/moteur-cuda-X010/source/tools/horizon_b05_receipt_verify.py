#!/usr/bin/env python3
"""Strict semantic verifier for Horizon comparable E2E receipt v1."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
from pathlib import Path


HEX64 = re.compile(r"^[0-9a-f]{64}$")
TOP = {"schema", "receipt_id", "run_id", "repetition", "mode",
       "claim_boundary", "authority", "work", "resource", "clock",
       "phases", "counts", "rates", "energy", "thermals", "verification"}
AUTHORITY = {"input_sha256", "oracle_sha256", "executable_sha256",
             "source_root_sha256", "config_sha256", "crt_sha256",
             "plugin_sha256", "harness_sha256", "raw_trace_sha256",
             "ordered_output_sha256"}
WORK_BASE = {"shift", "actual_bits", "target_merit_q48", "rows",
             "ordered_input_count", "expected_output_count"}
WORK_GEOMETRY = {"crt_n_primes", "crt_size", "crt_n_candidates",
                 "crt_offset_sha256"}
WORK = WORK_BASE | WORK_GEOMETRY
RESOURCE = {"kind", "resource_id", "uuid", "model", "driver", "runtime",
            "logical_workers", "power_limit_w"}
CLOCK = {"authority", "start_ns", "end_ns", "e2e_seconds"}
PHASES = {"preparation_seconds", "active_seconds", "drain_seconds",
          "durable_publication_seconds"}
COUNTS = {"generated", "completed", "intervals_completed", "prp_tests",
          "complete_pairs", "exact_gaps", "dropped", "replaced",
          "duplicates", "in_flight_after_drain", "errors"}
RATES = {"intervals_per_second", "prp_per_second",
         "complete_pairs_per_second"}
ENERGY = {"authority", "sampling_interval_ms", "sample_count",
          "gross_joules", "idle_watts", "net_joules", "joules_per_pair"}
THERMALS = {"start_c", "max_c", "end_c", "throttle_events"}
VERIFICATION = {"oracle_mismatches", "ordered_identity_match",
                "conservation_pass", "durable_output", "status"}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def finite_number(value, label: str, *, minimum: float | None = None,
                  positive: bool = False) -> float:
    require(isinstance(value, (int, float)) and not isinstance(value, bool),
            f"{label} is not numeric")
    number = float(value)
    require(math.isfinite(number), f"{label} is not finite")
    if minimum is not None:
        require(number >= minimum, f"{label} is below its minimum")
    if positive:
        require(number > 0.0, f"{label} is not positive")
    return number


def exact_keys(value: dict, expected: set[str], label: str) -> None:
    require(isinstance(value, dict), f"{label} is not an object")
    require(set(value) == expected,
            f"{label} keys differ: missing={sorted(expected-set(value))} "
            f"extra={sorted(set(value)-expected)}")


def close(left: float, right: float, label: str) -> None:
    tolerance = max(1e-9, 1e-9 * max(abs(left), abs(right)))
    require(abs(left - right) <= tolerance,
            f"{label} mismatch: {left} != {right}")


def canonical_receipt_id(receipt: dict) -> str:
    material = copy.deepcopy(receipt)
    material["receipt_id"] = "0" * 64
    payload = json.dumps(material, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def verify_receipt(receipt: dict) -> None:
    exact_keys(receipt, TOP, "receipt")
    require(receipt["schema"] == "gapminer-horizon-0163-e2e-receipt-v1",
            "receipt schema mismatch")
    require(isinstance(receipt["receipt_id"], str) and
            HEX64.fullmatch(receipt["receipt_id"]) is not None,
            "receipt_id is not canonical SHA-256")
    require(receipt["receipt_id"] == canonical_receipt_id(receipt),
            "receipt_id does not bind canonical receipt content")
    require(isinstance(receipt["run_id"], str) and
            re.fullmatch(r"[a-z0-9][a-z0-9._-]{7,127}",
                         receipt["run_id"]) is not None,
            "run_id is not canonical")
    require(type(receipt["repetition"]) is int and receipt["repetition"] >= 0,
            "repetition is invalid")
    require(receipt["mode"] in {"CPU_CRT", "GPU_CRT"}, "mode is invalid")
    require(receipt["claim_boundary"] == "bounded_comparable_measurement",
            "claim boundary is invalid")

    authority = receipt["authority"]
    exact_keys(authority, AUTHORITY, "authority")
    for key, value in authority.items():
        if key == "plugin_sha256" and value is None:
            continue
        require(isinstance(value, str) and HEX64.fullmatch(value) is not None,
                f"authority.{key} is not a canonical SHA-256")

    work = receipt["work"]
    require(isinstance(work, dict), "work is not an object")
    require(set(work) in (WORK_BASE, WORK),
            "work must contain either the legacy base fields or the complete "
            "CRT geometry tuple")
    for key in WORK_BASE | (WORK_GEOMETRY - {"crt_offset_sha256"}):
        if key not in work:
            continue
        require(type(work[key]) is int and work[key] > 0,
                f"work.{key} is not a positive integer")
    if set(work) == WORK:
        require(isinstance(work["crt_offset_sha256"], str) and
                HEX64.fullmatch(work["crt_offset_sha256"]) is not None,
                "work.crt_offset_sha256 is not a canonical SHA-256")
        require(work["crt_n_candidates"] <= work["crt_size"],
                "CRT candidate count exceeds CRT size")
    require(14 <= work["shift"] <= 1024, "shift is outside consensus range")
    require(work["actual_bits"] == 256 + work["shift"],
            "actual_bits does not equal 256 + shift")

    resource = receipt["resource"]
    exact_keys(resource, RESOURCE, "resource")
    require(resource["kind"] in {"CPU", "GPU"}, "resource kind is invalid")
    for key in ("resource_id", "model", "driver", "runtime"):
        require(isinstance(resource[key], str) and 0 < len(resource[key]) <= 256,
                f"resource.{key} is invalid")
    require(type(resource["logical_workers"]) is int and
            resource["logical_workers"] >= 1,
            "logical_workers is invalid")
    finite_number(resource["power_limit_w"], "power_limit_w", positive=True)
    if receipt["mode"] == "GPU_CRT":
        require(resource["kind"] == "GPU" and
                isinstance(resource["uuid"], str) and
                re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", resource["uuid"]) and
                authority["plugin_sha256"] is not None,
                "GPU receipt lacks exact GPU UUID/plugin binding")
    else:
        require(resource["kind"] == "CPU" and resource["uuid"] is None and
                authority["plugin_sha256"] is None,
                "CPU receipt carries GPU identity/plugin data")

    clock = receipt["clock"]
    exact_keys(clock, CLOCK, "clock")
    require(clock["authority"] == "steady_clock_ns", "clock is not monotonic")
    require(type(clock["start_ns"]) is int and type(clock["end_ns"]) is int and
            0 <= clock["start_ns"] < clock["end_ns"], "clock ticks are invalid")
    wall = finite_number(clock["e2e_seconds"], "e2e_seconds", positive=True)
    close(wall, (clock["end_ns"] - clock["start_ns"]) / 1e9,
          "monotonic wall")

    phases = receipt["phases"]
    exact_keys(phases, PHASES, "phases")
    phase_sum = sum(finite_number(phases[key], f"phases.{key}", minimum=0)
                    for key in PHASES)
    close(phase_sum, wall, "non-overlapping E2E phase partition")

    counts = receipt["counts"]
    exact_keys(counts, COUNTS, "counts")
    for key, value in counts.items():
        require(type(value) is int and value >= 0, f"counts.{key} is invalid")
    require(counts["generated"] > 0 and counts["complete_pairs"] > 0 and
            counts["intervals_completed"] > 0 and counts["prp_tests"] > 0,
            "receipt has no completed comparable work")
    require(counts["generated"] == work["ordered_input_count"] and
            counts["completed"] == work["expected_output_count"] and
            counts["generated"] == counts["completed"],
            "generated/completed/input/output conservation failed")
    require(all(counts[key] == 0 for key in
                ("dropped", "replaced", "duplicates",
                 "in_flight_after_drain", "errors")),
            "lossless terminal counters are non-zero")
    require(counts["exact_gaps"] <= counts["complete_pairs"],
            "exact gaps exceed complete pairs")

    rates = receipt["rates"]
    exact_keys(rates, RATES, "rates")
    close(finite_number(rates["intervals_per_second"], "interval rate",
                        minimum=0), counts["intervals_completed"] / wall,
          "interval rate")
    close(finite_number(rates["prp_per_second"], "PRP rate", minimum=0),
          counts["prp_tests"] / wall, "PRP rate")
    close(finite_number(rates["complete_pairs_per_second"], "pair rate",
                        minimum=0), counts["complete_pairs"] / wall,
          "complete-pair rate")

    energy = receipt["energy"]
    exact_keys(energy, ENERGY, "energy")
    require(energy["authority"] in
            {"NVML_TRAPEZOID", "RAPL_TRAPEZOID", "WALL_METER"},
            "energy authority is invalid")
    require(type(energy["sampling_interval_ms"]) is int and
            10 <= energy["sampling_interval_ms"] <= 1000 and
            type(energy["sample_count"]) is int and energy["sample_count"] >= 2,
            "energy sampling contract failed")
    gross = finite_number(energy["gross_joules"], "gross_joules", positive=True)
    idle_watts = finite_number(energy["idle_watts"], "idle_watts", minimum=0)
    net = finite_number(energy["net_joules"], "net_joules", minimum=0)
    close(net, max(0.0, gross - idle_watts * wall), "net energy")
    close(finite_number(energy["joules_per_pair"], "joules_per_pair", minimum=0),
          net / counts["complete_pairs"], "joules per pair")

    thermals = receipt["thermals"]
    exact_keys(thermals, THERMALS, "thermals")
    start = finite_number(thermals["start_c"], "start_c")
    maximum = finite_number(thermals["max_c"], "max_c")
    end = finite_number(thermals["end_c"], "end_c")
    require(-20 <= start <= 120 and -20 <= end <= 120 and
            max(start, end) <= maximum <= 120,
            "thermal range/order is invalid")
    require(type(thermals["throttle_events"]) is int and
            thermals["throttle_events"] >= 0,
            "throttle event count is invalid")

    verification = receipt["verification"]
    exact_keys(verification, VERIFICATION, "verification")
    require(verification == {"oracle_mismatches": 0,
                             "ordered_identity_match": True,
                             "conservation_pass": True,
                             "durable_output": True,
                             "status": "PASS"},
            "verification terminal state is not PASS")

def verify_same_work(left: dict, right: dict) -> None:
    """Reject an A/B whose executed work identity is not exactly comparable."""
    verify_receipt(left)
    verify_receipt(right)
    require(set(left["work"]) == WORK and set(right["work"]) == WORK,
            "A/B lacks the complete CRT geometry tuple")
    require(left["mode"] == right["mode"], "A/B mining mode differs")
    require(left["work"] == right["work"], "A/B work/CRT tuple differs")
    require(left["resource"] == right["resource"], "A/B resource differs")
    for key in ("input_sha256", "oracle_sha256", "crt_sha256",
                "harness_sha256", "ordered_output_sha256"):
        require(left["authority"][key] == right["authority"][key],
                f"A/B authority.{key} differs")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--against", type=Path)
    args = parser.parse_args()
    receipt = json.loads(args.receipt.read_text(encoding="utf-8"))
    verify_receipt(receipt)
    if args.against is not None:
        against = json.loads(args.against.read_text(encoding="utf-8"))
        verify_same_work(receipt, against)
    print(f"B05 receipt verify: PASS id={receipt['receipt_id']} "
          f"mode={receipt['mode']} shift={receipt['work']['shift']}"
          f"{' same-work=PASS' if args.against is not None else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Positive and hostile semantic tests for the B05 receipt contract."""

from __future__ import annotations

import copy
import importlib.util
import sys
from pathlib import Path


def load_verifier(path: Path):
    spec = importlib.util.spec_from_file_location("horizon_b05_receipt_verify", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load B05 verifier")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def receipt(mode: str) -> dict:
    wall = 10.0
    pairs = 250
    value = {
        "schema": "gapminer-horizon-0163-e2e-receipt-v1",
        "receipt_id": "0" * 64,
        "run_id": f"horizon-b05-{mode.lower()}-rep0",
        "repetition": 0,
        "mode": mode,
        "claim_boundary": "bounded_comparable_measurement",
        "authority": {
            "input_sha256": "1" * 64,
            "oracle_sha256": "2" * 64,
            "executable_sha256": "3" * 64,
            "source_root_sha256": "4" * 64,
            "config_sha256": "5" * 64,
            "crt_sha256": "6" * 64,
            "plugin_sha256": "7" * 64 if mode == "GPU_CRT" else None,
            "harness_sha256": "8" * 64,
            "raw_trace_sha256": "9" * 64,
            "ordered_output_sha256": "a" * 64
        },
        "work": {
            "shift": 512, "actual_bits": 768,
            "target_merit_q48": 22 << 48, "rows": 512,
            "ordered_input_count": 1000, "expected_output_count": 1000,
            "crt_n_primes": 74, "crt_size": 11319,
            "crt_n_candidates": 761, "crt_offset_sha256": "b" * 64
        },
        "resource": {
            "kind": "GPU" if mode == "GPU_CRT" else "CPU",
            "resource_id": "GPU-TEST-0" if mode == "GPU_CRT" else "CPU-SOCKET-0",
            "uuid": "GPU-12345678-1234-1234-1234-123456789abc"
                    if mode == "GPU_CRT" else None,
            "model": "Synthetic exact test resource", "driver": "test-1",
            "runtime": "test-runtime-1", "logical_workers": 8,
            "power_limit_w": 250.0
        },
        "clock": {"authority": "steady_clock_ns", "start_ns": 1_000_000_000,
                  "end_ns": 11_000_000_000, "e2e_seconds": wall},
        "phases": {"preparation_seconds": 1.0, "active_seconds": 7.5,
                   "drain_seconds": 1.0, "durable_publication_seconds": 0.5},
        "counts": {"generated": 1000, "completed": 1000,
                   "intervals_completed": 500, "prp_tests": 4000,
                   "complete_pairs": pairs, "exact_gaps": 4,
                   "dropped": 0, "replaced": 0, "duplicates": 0,
                   "in_flight_after_drain": 0, "errors": 0},
        "rates": {"intervals_per_second": 50.0, "prp_per_second": 400.0,
                  "complete_pairs_per_second": 25.0},
        "energy": {"authority": "NVML_TRAPEZOID" if mode == "GPU_CRT"
                                else "RAPL_TRAPEZOID",
                   "sampling_interval_ms": 100, "sample_count": 101,
                   "gross_joules": 2000.0, "idle_watts": 50.0,
                   "net_joules": 1500.0, "joules_per_pair": 6.0},
        "thermals": {"start_c": 45.0, "max_c": 72.0, "end_c": 68.0,
                     "throttle_events": 0},
        "verification": {"oracle_mismatches": 0,
                         "ordered_identity_match": True,
                         "conservation_pass": True,
                         "durable_output": True, "status": "PASS"}
    }
    return value


def seal(verifier, value: dict) -> dict:
    value["receipt_id"] = verifier.canonical_receipt_id(value)
    return value


def main() -> int:
    verifier = load_verifier(Path(__file__).with_name("horizon_b05_receipt_verify.py"))
    for mode in ("CPU_CRT", "GPU_CRT"):
        verifier.verify_receipt(seal(verifier, receipt(mode)))

    legacy = receipt("GPU_CRT")
    for key in ("crt_n_primes", "crt_size", "crt_n_candidates",
                "crt_offset_sha256"):
        del legacy["work"][key]
    verifier.verify_receipt(seal(verifier, legacy))

    ab_left = seal(verifier, receipt("GPU_CRT"))
    ab_right = seal(verifier, receipt("GPU_CRT"))
    verifier.verify_same_work(ab_left, ab_right)
    try:
        verifier.verify_same_work(ab_left, legacy)
    except RuntimeError:
        pass
    else:
        raise RuntimeError("legacy receipt was accepted for a new same-work A/B")

    mutations = [
        lambda r: r["work"].__setitem__("actual_bits", 767),
        lambda r: r["work"].__setitem__("crt_offset_sha256", "offset"),
        lambda r: r["counts"].__setitem__("completed", 999),
        lambda r: r["counts"].__setitem__("dropped", 1),
        lambda r: r["counts"].__setitem__("replaced", 1),
        lambda r: r["counts"].__setitem__("duplicates", 1),
        lambda r: r["counts"].__setitem__("in_flight_after_drain", 1),
        lambda r: r["rates"].__setitem__("complete_pairs_per_second", 2500.0),
        lambda r: r["clock"].__setitem__("e2e_seconds", 11.0),
        lambda r: r["phases"].__setitem__("active_seconds", 8.0),
        lambda r: r["energy"].__setitem__("net_joules", 1900.0),
        lambda r: r["energy"].__setitem__("joules_per_pair", 0.1),
        lambda r: r["thermals"].__setitem__("max_c", 40.0),
        lambda r: r["verification"].__setitem__("oracle_mismatches", 1),
        lambda r: r["authority"].__setitem__("raw_trace_sha256", "self-reported"),
        lambda r: r["resource"].__setitem__("uuid", None),
        lambda r: r.__setitem__("undeclared_metric", 1)
    ]
    rejected = 0
    for mutate in mutations:
        hostile = copy.deepcopy(receipt("GPU_CRT"))
        mutate(hostile)
        seal(verifier, hostile)
        try:
            verifier.verify_receipt(hostile)
        except RuntimeError:
            rejected += 1
        else:
            raise RuntimeError(f"hostile mutation {rejected} was accepted")
    if rejected != len(mutations):
        raise RuntimeError("hostile rejection count mismatch")

    comparison_mutations = [
        lambda r: r["authority"].__setitem__("crt_sha256", "c" * 64),
        lambda r: r["work"].__setitem__("crt_n_primes", 75),
        lambda r: r["work"].__setitem__("crt_size", 11320),
        lambda r: r["work"].__setitem__("crt_n_candidates", 762),
        lambda r: r["work"].__setitem__("crt_offset_sha256", "d" * 64)
    ]
    comparison_rejected = 0
    for mutate in comparison_mutations:
        hostile = receipt("GPU_CRT")
        mutate(hostile)
        seal(verifier, hostile)
        verifier.verify_receipt(hostile)
        try:
            verifier.verify_same_work(ab_left, hostile)
        except RuntimeError:
            comparison_rejected += 1
        else:
            raise RuntimeError(
                f"geometry mismatch {comparison_rejected} was accepted")
    if comparison_rejected != len(comparison_mutations):
        raise RuntimeError("geometry mismatch rejection count changed")
    print("B05 receipt tests: PASS")
    print(f"positive=3 hostile_rejected={rejected} "
          f"same_work_geometry_rejected={comparison_rejected}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

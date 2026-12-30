#!/usr/bin/env python3
"""Fail-closed static/evidence gate for known R5 coverage regressions."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


EXPECTED = {
    "a5-keep10-vs-keep100.jsonl":
        "d2cf7da52e90d0b08f3626eade2fba5cf538b0a4061fe9d9f453060e3ffec7fa",
    "a4-rounded-window-witness.txt":
        "645310e82571110a1393ad4825f7b6bbdfd9ba3c2f4a7b0690211d326bebdfae",
    "a1-r4-r5-summary.json":
        "e95b3b3e66de518cc2c8048ecc583ede7f29a370140c9a0c16a5d29c1c53d178",
    "MANIFEST.json":
        "51654ca9382c5c882123c45e837a40236859c57b04ae75382a4c2bd3ec894e91",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    args = parser.parse_args()

    project = args.project_root.resolve()
    evidence = args.evidence_dir.resolve()
    for name, expected in EXPECTED.items():
        path = evidence / name
        require(path.is_file(), f"missing pinned evidence: {path}")
        require(sha256(path) == expected, f"evidence hash drift: {name}")

    rows = []
    with (evidence / "a5-keep10-vs-keep100.jsonl").open(
            "r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            record = json.loads(line)
            if line_number == 1:
                require(record.get("record_type") == "manifest",
                        "A5 first record is not its manifest")
                require(record.get("rows") == 64 and record.get("shift") == 129,
                        "A5 frozen support changed")
            elif record.get("record_type") == "row":
                rows.append(record)
    require(len(rows) == 64, "A5 does not cover all 64 rows")

    keep100 = sum(len(row["keep100_exact_gaps"]) for row in rows)
    keep10 = sum(len(row["keep10_exact_gaps"]) for row in rows)
    lost = sum(len(row["lost_exact_gaps"]) for row in rows)
    selected = sum(bool(row["keep10_selected"]) for row in rows)
    require((keep100, keep10, lost, selected) == (1282, 147, 1135, 7),
            "A5 causal loss counts drifted")
    for row in rows:
        exhaustive = {
            (gap["left_adder"], gap["gap_length"], gap["merit_fixed"])
            for gap in row["keep100_exact_gaps"]
        }
        retained = {
            (gap["left_adder"], gap["gap_length"], gap["merit_fixed"])
            for gap in row["keep10_exact_gaps"]
        }
        require(retained <= exhaustive, f"A5 subset failure at row {row['row']}")

    witness = (evidence / "a4-rounded-window-witness.txt").read_text(
        encoding="utf-8").strip()
    require("historical=false" in witness and "exhaustive=true" in witness and
            "exact-target-valid=true" in witness,
            "first-positive counterexample lost its semantics")

    geometry = json.loads((evidence / "a1-r4-r5-summary.json").read_text(
        encoding="utf-8"))
    comparison = geometry["exact_set_comparison"]
    require(comparison == {
        "common_identities": 0,
        "r4_only_identities": 64,
        "r5_only_identities": 64,
        "same_row_identity_count": 0,
    }, "geometry-change domain witness drifted")
    require(geometry["r4"]["crt_sha256"] != geometry["r5"]["crt_sha256"],
            "geometry witness no longer compares distinct CRT bytes")

    config = (project / "src" / "MiningConfig.cpp").read_text(encoding="utf-8")
    config_test = (project / "tools" / "mining-config-test.cpp").read_text(
        encoding="utf-8")
    require('queue_policy == "auto" || queue_policy == "blocking"' in config,
            "production auto queue is not lossless blocking")
    require('queue_policy == "topk"' in config and "quarantined for mining" in config,
            "lossy bounded Top-K is not quarantined")
    require("rejected_lossy_topk" in config_test,
            "hostile mining-config Top-K rejection test is missing")

    engine = (project / "src" / "gpu" / "miner" /
              "GpuMiningEngine.cpp").read_text(encoding="utf-8")
    require("retry identical CRT hazard with new id" in engine,
            "OUTPUT_FULL no longer retries identical work")
    require("lane completion remains the drain authority" in engine and
            "context remained non-idle after lane drain" in engine,
            "terminal cancellation drain guards are missing")

    print("anti-R5 gate: PASS")
    print("topk_loss=1135/1282 first_positive_witness=PASS "
          "geometry_identity_guard=PASS drain_static_guard=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Rebuild the finite B02 workset identities without evaluating outcomes."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


TAG = b"horizon-0163-b02-work-v1\0"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    require(manifest.get("schema") == "gapminer-horizon-0163-worksets-v1",
            "unexpected workset schema")
    require(manifest["offline_only"] is True and
            manifest["network_query"] is False and
            manifest["primality_or_gap_outcomes_observed"] is False,
            "B02 workset is not a pre-outcome offline precommit")
    seed = bytes.fromhex(manifest["seed_hex"])
    require(len(seed) == 32, "seed is not 256 bits")
    require(manifest["cases_per_shift"] == 64, "case count drifted")
    shifts = [entry["shift"] for entry in manifest["shifts"]]
    require(shifts == [14, 32, 64, 128, 256, 512, 768, 1024],
            "shift ladder drifted")
    corpus = hashlib.sha256()
    for entry in manifest["shifts"]:
        shift = entry["shift"]
        require(entry["actual_bits"] == shift + 256,
                f"actual_bits mismatch at shift {shift}")
        per_shift = hashlib.sha256()
        for index in range(manifest["cases_per_shift"]):
            work_hash = hashlib.sha256(
                TAG + seed + shift.to_bytes(4, "big") +
                index.to_bytes(4, "big")).digest()
            record = (shift.to_bytes(4, "big") +
                      index.to_bytes(4, "big") + work_hash)
            per_shift.update(record)
            corpus.update(record)
        require(per_shift.hexdigest() == entry["ordered_sha256"],
                f"ordered workset digest mismatch at shift {shift}")
    require(corpus.hexdigest() == manifest["ordered_corpus_sha256"],
            "ordered corpus digest mismatch")
    require(manifest["total_cases"] ==
            len(shifts) * manifest["cases_per_shift"],
            "total case count mismatch")
    print("B02 workset verify: PASS")
    print(f"shifts={len(shifts)} cases={manifest['total_cases']} "
          f"corpus_sha256={corpus.hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

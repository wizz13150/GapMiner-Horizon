#!/usr/bin/env python3
"""Verify every GMP B04 residue with an independent exact Python bigint."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import sys
from pathlib import Path


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def load_materializer(path: Path):
    spec = importlib.util.spec_from_file_location("horizon_b04_materialize", path)
    require(spec is not None and spec.loader is not None,
            "cannot load B04 materializer")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--materializer", type=Path, required=True)
    parser.add_argument("--b02", type=Path, required=True)
    parser.add_argument("--b03", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    args = parser.parse_args()

    materializer = load_materializer(args.materializer)
    expected_input = materializer.input_bytes(args.b02, args.b03)
    actual_input = args.input.read_bytes()
    require(actual_input == expected_input,
            "B04 candidate input differs from deterministic precommit expansion")
    b02 = __import__("json").loads(args.b02.read_text(encoding="utf-8"))
    b03 = __import__("json").loads(args.b03.read_text(encoding="utf-8"))
    cases = materializer.derive_cases(b02, b03)

    raw = args.ledger.read_text(encoding="ascii").splitlines()
    require(raw[:2] == [
        "# schema=gapminer-horizon-0163-gmp-oracle-ledger-v1",
        "# gmp_version=6.3.0",
    ], "unexpected GMP oracle authority header")
    require(raw[2] ==
            "record_id\tordinal\tsource\tshift\tindex\tactual_bits\t"
            "candidate_hex\tresidue_hex\tfermat_pass",
            "unexpected GMP ledger columns")
    rows = raw[3:]
    require(len(rows) == len(cases), "GMP ledger row count mismatch")
    passes = 0
    ordered_semantic = hashlib.sha256()
    for case, line in zip(cases, rows):
        fields = line.split("\t")
        require(len(fields) == 9, "GMP ledger row width mismatch")
        require(fields[:6] == [case.record_id, str(case.ordinal), case.source,
                              str(case.shift), str(case.index),
                              str(case.actual_bits)],
                f"GMP ledger identity mismatch at ordinal {case.ordinal}")
        require(fields[6] == case.candidate_hex,
                f"GMP candidate mismatch at ordinal {case.ordinal}")
        candidate = int(case.candidate_hex, 16)
        expected_residue = pow(2, candidate - 1, candidate)
        residue_hex = format(expected_residue, "x")
        fermat_pass = "1" if expected_residue == 1 else "0"
        require(fields[7] == residue_hex and fields[8] == fermat_pass,
                f"independent residue mismatch at ordinal {case.ordinal}")
        passes += expected_residue == 1
        ordered_semantic.update((line + "\n").encode("ascii"))
    print("B04 GMP oracle verify: PASS")
    print(f"rows={len(rows)} fermat_passes={passes} "
          f"input_sha256={hashlib.sha256(actual_input).hexdigest()} "
          f"ledger_sha256={hashlib.sha256(args.ledger.read_bytes()).hexdigest()} "
          f"semantic_sha256={ordered_semantic.hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

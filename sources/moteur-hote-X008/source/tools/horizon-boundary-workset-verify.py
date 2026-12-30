#!/usr/bin/env python3
"""Rebuild B03 boundary cases without evaluating primality or gaps."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


TAG = b"horizon-0163-b03-boundary-work-v1\0"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bucket_for_actual_bits(actual_bits: int) -> int:
    if actual_bits <= 512:
        return 512
    if actual_bits <= 768:
        return 768
    if actual_bits <= 1024:
        return 1024
    return 1280


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    require(manifest.get("schema") ==
            "gapminer-horizon-0163-boundary-worksets-v1",
            "unexpected B03 schema")
    require(manifest["offline_only"] is True and
            manifest["network_query"] is False and
            manifest["primality_or_gap_outcomes_observed"] is False,
            "B03 is not a pre-outcome offline precommit")

    base_path = args.project_root / manifest["base_workset"]["path"]
    require(base_path.is_file(), "B02 base workset is missing")
    require(sha256_file(base_path) == manifest["base_workset"]["sha256"],
            "B02 base workset hash drifted")
    base = json.loads(base_path.read_text(encoding="utf-8"))
    require(base["seed_hex"] == manifest["seed_hex"],
            "B03 seed differs from its precommitted B02 authority")

    require(manifest["minimum_shift"] == 14 and
            manifest["maximum_shift"] == 1024,
            "consensus shift limits drifted")
    require(manifest["neighbor_radius"] == 1,
            "boundary neighbour radius drifted")
    require(manifest["abi_word_bits"] == 32 and
            manifest["gmp_limb_bits"] == 64,
            "integer storage widths drifted")
    require(manifest["cases_per_shift"] == 8,
            "B03 per-shift case count drifted")

    word = manifest["word_boundaries"]
    require(word == {"first_shift": 32,
                     "last_shift": 1024,
                     "step": 32},
            "LE32 boundary definition drifted")
    word_boundaries = list(range(word["first_shift"],
                                 word["last_shift"] + 1,
                                 word["step"]))
    require(manifest["policy_boundaries"] ==
            [14, 64, 129, 192, 256, 512, 768, 1024],
            "policy boundary set drifted")
    require(manifest["cuda_precision_tiers"] ==
            [512, 768, 1024, 1280],
            "CUDA precision tiers drifted")

    shifts = {14, 15}
    for boundary in sorted(set(word_boundaries +
                               manifest["policy_boundaries"])):
        for delta in (-1, 0, 1):
            shift = boundary + delta
            if manifest["minimum_shift"] <= shift <= manifest["maximum_shift"]:
                shifts.add(shift)
    ordered_shifts = sorted(shifts)
    require(len(ordered_shifts) == manifest["unique_shift_count"],
            "B03 unique shift count mismatch")

    shift_digest = hashlib.sha256()
    corpus_digest = hashlib.sha256()
    seed = bytes.fromhex(manifest["seed_hex"])
    require(len(seed) == 32, "B03 seed is not 256 bits")
    for shift in ordered_shifts:
        shift_bytes = shift.to_bytes(4, "big")
        shift_digest.update(shift_bytes)
        actual_bits = 256 + shift
        abi_words = (actual_bits + 31) // 32
        gmp_limbs = (actual_bits + 63) // 64
        require(9 <= abi_words <= 40,
                f"ABI word count outside v2 capacity at shift {shift}")
        require(5 <= gmp_limbs <= 20,
                f"GMP limb count outside expected range at shift {shift}")
        require(bucket_for_actual_bits(actual_bits) in
                manifest["cuda_precision_tiers"],
                f"no CUDA tier for shift {shift}")
        for index in range(manifest["cases_per_shift"]):
            header = bytearray(hashlib.sha256(
                TAG + seed + shift_bytes + index.to_bytes(4, "big")).digest())
            header[0] |= 0x80
            require(header[0] & 0x80, "header is not canonical 256-bit")
            corpus_digest.update(
                shift_bytes + index.to_bytes(4, "big") + bytes(header))

    require(shift_digest.hexdigest() ==
            manifest["ordered_shifts_sha256"],
            "ordered B03 shift digest mismatch")
    require(corpus_digest.hexdigest() ==
            manifest["ordered_corpus_sha256"],
            "ordered B03 corpus digest mismatch")
    require(manifest["total_cases"] ==
            len(ordered_shifts) * manifest["cases_per_shift"],
            "B03 total case count mismatch")

    print("B03 boundary workset verify: PASS")
    print(f"shifts={len(ordered_shifts)} cases={manifest['total_cases']} "
          f"corpus_sha256={corpus_digest.hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Materialize the precommitted B02+B03 candidates without testing them."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path


B02_TAG = b"horizon-0163-b02-work-v1\0"
B03_TAG = b"horizon-0163-b03-boundary-work-v1\0"
ADDER_TAG = b"horizon-0163-b04-adder-v1\0"
RECORD_TAG = b"horizon-0163-b04-record-v1\0"


@dataclass(frozen=True)
class Case:
    record_id: str
    ordinal: int
    source: str
    shift: int
    index: int
    actual_bits: int
    header_hex: str
    adder_hex: str
    candidate_hex: str

    def tsv(self) -> str:
        return (f"{self.record_id}\t{self.ordinal}\t{self.source}\t"
                f"{self.shift}\t{self.index}\t{self.actual_bits}\t"
                f"{self.header_hex}\t{self.adder_hex}\t"
                f"{self.candidate_hex}\n")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def b03_shifts(manifest: dict) -> list[int]:
    word = manifest["word_boundaries"]
    boundaries = list(range(word["first_shift"],
                            word["last_shift"] + 1,
                            word["step"]))
    boundaries += manifest["policy_boundaries"]
    shifts = {manifest["minimum_shift"], manifest["minimum_shift"] + 1}
    for boundary in sorted(set(boundaries)):
        for delta in (-1, 0, 1):
            shift = boundary + delta
            if manifest["minimum_shift"] <= shift <= manifest["maximum_shift"]:
                shifts.add(shift)
    return sorted(shifts)


def deterministic_adder(source: str, shift: int, index: int,
                        header: bytes) -> int:
    mask = (1 << shift) - 1
    pattern = index % 8
    material = (ADDER_TAG + source.encode("ascii") +
                shift.to_bytes(4, "big") + index.to_bytes(4, "big") + header)
    random_value = int.from_bytes(
        hashlib.shake_256(material).digest((shift + 7) // 8), "big") & mask
    if pattern == 0:
        value = 1
    elif pattern == 1:
        value = 3
    elif pattern == 2:
        value = (1 << min(shift, 32)) - 1
    elif pattern == 3:
        value = (1 << min(shift, 64)) - 1
    elif pattern == 4:
        value = (1 << (shift - 1)) | 1
    elif pattern == 5:
        value = mask
    elif pattern == 6:
        value = random_value | 1
    else:
        value = (1 << (shift - 1)) | (random_value &
                ((1 << (shift - 1)) - 1)) | 1
    if not (0 < value <= mask and value & 1):
        raise RuntimeError("derived adder is not canonical positive odd")
    return value


def make_case(source: str, shift: int, index: int, header: bytes,
              ordinal: int) -> Case:
    canonical_header = bytearray(header)
    canonical_header[0] |= 0x80
    header = bytes(canonical_header)
    adder = deterministic_adder(source, shift, index, header)
    candidate = (int.from_bytes(header, "big") << shift) + adder
    actual_bits = candidate.bit_length()
    if actual_bits != 256 + shift or candidate & 1 == 0:
        raise RuntimeError("candidate width/parity contract failed")
    adder_bytes = adder.to_bytes((shift + 7) // 8, "big")
    identity = hashlib.sha256(
        RECORD_TAG + source.encode("ascii") + shift.to_bytes(4, "big") +
        index.to_bytes(4, "big") + header + adder_bytes).hexdigest()
    return Case(identity, ordinal, source, shift, index, actual_bits,
                header.hex(), format(adder, "x"), format(candidate, "x"))


def derive_cases(b02: dict, b03: dict) -> list[Case]:
    seed = bytes.fromhex(b02["seed_hex"])
    if b03["seed_hex"] != b02["seed_hex"] or len(seed) != 32:
        raise RuntimeError("B02/B03 seed authority mismatch")
    cases: list[Case] = []
    for entry in b02["shifts"]:
        shift = entry["shift"]
        for index in range(b02["cases_per_shift"]):
            header = hashlib.sha256(
                B02_TAG + seed + shift.to_bytes(4, "big") +
                index.to_bytes(4, "big")).digest()
            cases.append(make_case("B02", shift, index, header, len(cases)))
    for shift in b03_shifts(b03):
        for index in range(b03["cases_per_shift"]):
            header = hashlib.sha256(
                B03_TAG + seed + shift.to_bytes(4, "big") +
                index.to_bytes(4, "big")).digest()
            cases.append(make_case("B03", shift, index, header, len(cases)))
    expected = b02["total_cases"] + b03["total_cases"]
    if len(cases) != expected or len({case.record_id for case in cases}) != expected:
        raise RuntimeError("B04 case count or identity uniqueness failed")
    return cases


def input_bytes(b02_path: Path, b03_path: Path) -> bytes:
    b02 = json.loads(b02_path.read_text(encoding="utf-8"))
    b03 = json.loads(b03_path.read_text(encoding="utf-8"))
    cases = derive_cases(b02, b03)
    lines = [
        "# schema=gapminer-horizon-0163-gmp-oracle-input-v1\n",
        f"# b02_sha256={sha256_file(b02_path)}\n",
        f"# b03_sha256={sha256_file(b03_path)}\n",
        "record_id\tordinal\tsource\tshift\tindex\tactual_bits\t"
        "header_hex\tadder_hex\tcandidate_hex\n",
    ]
    lines.extend(case.tsv() for case in cases)
    return "".join(lines).encode("ascii")


def write_create_only(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb", closefd=True) as output:
            descriptor = -1
            output.write(payload)
            output.flush()
            os.fsync(output.fileno())
    except Exception:
        if descriptor >= 0:
            os.close(descriptor)
        raise


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--b02", type=Path, required=True)
    parser.add_argument("--b03", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = input_bytes(args.b02, args.b03)
    write_create_only(args.output, payload)
    print("B04 input materialization: PASS")
    print(f"bytes={len(payload)} sha256={hashlib.sha256(payload).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

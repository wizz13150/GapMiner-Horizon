#!/usr/bin/env python3
"""Verify the immutable B01 comparator tuple and current source inventory."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


SOURCE_EXTENSIONS = {".c", ".cc", ".cpp", ".cxx", ".cu", ".cuh",
                     ".h", ".hpp", ".inl"}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_inventory(root: Path) -> tuple[int, int, str]:
    paths = [
        path for path in (root / "src").rglob("*")
        if path.is_file() and path.suffix.lower() in SOURCE_EXTENSIONS
    ]
    paths.extend([root / "Makefile", root / "CMakeLists.txt"])
    paths.sort(key=lambda path: path.relative_to(root).as_posix())
    digest = hashlib.sha256()
    byte_count = 0
    for path in paths:
        relative = path.relative_to(root).as_posix().encode("utf-8")
        data = path.read_bytes()
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(hashlib.sha256(data).digest())
        byte_count += len(data)
    return len(paths), byte_count, digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    root = args.project_root.resolve()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    require(manifest.get("schema") == "gapminer-horizon-0163-baseline-v1",
            "unexpected baseline schema")
    for artifact in manifest["artifacts"]:
        path = root / artifact["path"]
        require(path.is_file(), f"missing baseline artifact: {path}")
        require(path.stat().st_size == artifact["bytes"],
                f"baseline byte count drift: {artifact['role']}")
        require(file_hash(path) == artifact["sha256"],
                f"baseline hash drift: {artifact['role']}")
    count, byte_count, digest = source_inventory(root)
    expected = manifest["source_inventory"]
    require((count, byte_count, digest) ==
            (expected["files"], expected["bytes"], expected["sha256"]),
            "source inventory drifted after B01 freeze")
    require(manifest["claim_boundary"]["performance_claim"] is False,
            "B01 cannot claim performance before B06")
    require(manifest["claim_boundary"]
            ["source_to_binary_reproducibility_proven"] is False,
            "unproven source-to-binary linkage was promoted")
    print("B01 baseline verify: PASS")
    print(f"artifacts={len(manifest['artifacts'])} source_files={count} "
          f"source_bytes={byte_count} source_sha256={digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

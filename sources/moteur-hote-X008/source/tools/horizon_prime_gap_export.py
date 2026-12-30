#!/usr/bin/env python3
"""Local-only Horizon Prime Gap List/Troisi export backend.

This module is deliberately independent of the mining runtime and of Qt.  It
is the narrow contract used by the Horizon export surface:

    snapshot -> dispatch(one explicit operator action, one history id)

It never opens a network connection and never submits to a third party.  The
only publication it performs is a create-only, fsync-backed local artifact and
its receipt.  Source discoveries remain in the canonical journal; a bounded
20--30 record queue therefore applies backpressure instead of silently
discarding a discovery.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, localcontext
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Optional, Sequence


SCHEMA_VERSION = "horizon-prime-gap-export-v1"
CATALOG_SCHEMA_VERSION = "horizon-prime-gap-list-catalog-v1"
CERTIFICATION_SCHEMA_VERSION = "horizon-troisi-certification-v1"
SUBMISSION_SCHEMA_VERSION = "horizon-troisi-submission-preparation-v1"
RECEIPT_SCHEMA_VERSION = "horizon-prime-gap-export-receipt-v1"
DEFAULT_CAPACITY = 30
MIN_CAPACITY = 20
MAX_CAPACITY = 30
MAX_SOURCE_LINE_BYTES = 256 * 1024
MAX_CATALOG_BYTES = 128 * 1024 * 1024
MAX_CATALOG_ENTRIES = 2_000_000
MAX_ERROR_TEXT = 4096
SHA256_RE = re.compile(r"^[0-9a-f]{64}$", re.IGNORECASE)
DECIMAL_RE = re.compile(r"^(?:0|[1-9][0-9]*)(?:\.[0-9]+)?$")
INTEGER_RE = re.compile(r"^(?:0|[1-9][0-9]*)$")


class ExportError(RuntimeError):
    """A stable, user-visible backend error.

    ``code`` is safe for the UI to branch on.  ``message`` is intentionally
    plain text and bounded before it is written to the durable error trail.
    """

    def __init__(self, code: str, message: str, **details: Any) -> None:
        self.code = str(code)
        self.message = str(message)[:MAX_ERROR_TEXT]
        self.details = details
        super().__init__(f"{self.code}: {self.message}")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _canonical_json(value: Any, *, indent: Optional[int] = None) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":") if indent is None else None,
        indent=indent,
    ).encode("utf-8")


def _canonical_decimal(value: Any, field_name: str) -> str:
    text = str(value).strip()
    if not DECIMAL_RE.fullmatch(text):
        raise ExportError("INVALID_DECIMAL", f"{field_name} is not canonical decimal")
    try:
        number = Decimal(text)
    except InvalidOperation as error:
        raise ExportError("INVALID_DECIMAL", f"{field_name} cannot be parsed") from error
    if not number.is_finite() or number < 0:
        raise ExportError("INVALID_DECIMAL", f"{field_name} must be finite and non-negative")
    # ``format(..., 'f')`` removes exponent notation.  Strip only redundant
    # fractional zeroes; the value, not a presentation spelling, is compared.
    canonical = format(number, "f")
    if "." in canonical:
        canonical = canonical.rstrip("0").rstrip(".")
    if canonical == "":
        canonical = "0"
    if canonical.startswith("0") and len(canonical) > 1 and canonical[1] != ".":
        canonical = canonical.lstrip("0") or "0"
    return canonical


def _decimal(value: str) -> Decimal:
    with localcontext() as context:
        context.prec = max(80, len(value) + 32)
        return Decimal(value)


def _canonical_integer(value: Any, field_name: str, *, minimum: int = 0) -> str:
    text = str(value).strip()
    if not INTEGER_RE.fullmatch(text):
        raise ExportError("INVALID_INTEGER", f"{field_name} is not canonical unsigned decimal")
    number = int(text)
    if number < minimum:
        raise ExportError("INVALID_INTEGER", f"{field_name} is below its minimum")
    return str(number)


def _required_text(value: Any, field_name: str, *, maximum: int = 256) -> str:
    text = str(value or "").strip()
    if not text:
        raise ExportError("MISSING_FIELD", f"{field_name} is required")
    if len(text) > maximum:
        raise ExportError("FIELD_TOO_LARGE", f"{field_name} exceeds its bound")
    if any(ord(character) < 0x20 for character in text):
        raise ExportError("INVALID_TEXT", f"{field_name} contains a control character")
    return text


def _sha256_field(value: Any, field_name: str, *, required: bool = True) -> str:
    text = str(value or "").strip().lower()
    if not text and not required:
        return ""
    if not SHA256_RE.fullmatch(text):
        raise ExportError("INVALID_SHA256", f"{field_name} must be a 64-character SHA-256")
    return text


def _iso_utc(value: Any, field_name: str = "observed_utc") -> str:
    text = _required_text(value, field_name, maximum=80)
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as error:
        raise ExportError("INVALID_TIMESTAMP", f"{field_name} is not ISO-8601") from error
    if parsed.tzinfo is None:
        raise ExportError("INVALID_TIMESTAMP", f"{field_name} must include a timezone")
    return parsed.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _pick(mapping: Mapping[str, Any], *names: str, default: Any = "") -> Any:
    for name in names:
        if name in mapping and mapping[name] not in (None, ""):
            return mapping[name]
    return default


def _history_material(record: Mapping[str, Any]) -> str:
    return "|".join(
        str(record.get(name, ""))
        for name in (
            "run_id",
            "candidate_id",
            "observed_utc",
            "exact_gap",
            "merit_decimal",
            "endpoint_left",
            "endpoint_right",
        )
    )


@dataclass(frozen=True)
class ValidatedGap:
    history_id: str
    candidate_id: str
    run_id: str
    observed_utc: str
    endpoint_left: str
    endpoint_right: str
    exact_gap: int
    merit_decimal: str
    proof_state: str
    epistemic_status: str
    certificate_kind: str
    certificate_sha256: str
    source_path: str
    source_line_number: int
    source_line_sha256: str
    device_id: str = ""
    compute_shift: Optional[int] = None
    actual_bits: Optional[int] = None
    crt_sha256: str = ""
    runtime_sha256: str = ""
    thermal_state: str = ""
    wall_seconds: Optional[str] = None
    energy_joules: Optional[str] = None
    block_height: Optional[str] = None
    block_hash: str = ""
    target_merit_decimal: Optional[str] = None
    extra_provenance: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_journal_object(
        cls,
        source: Mapping[str, Any],
        *,
        raw_line: bytes,
        source_path: Path,
        source_line_number: int,
        require_history_id: bool = True,
        source_line_sha256_override: Optional[str] = None,
    ) -> "ValidatedGap":
        schema = str(source.get("schema", ""))
        if schema not in ("gapminer-r4-exact-gap-history-v1", "horizon-validated-gap-v1"):
            raise ExportError("UNSUPPORTED_SOURCE_SCHEMA", f"unsupported discovery schema: {schema or '<missing>'}")
        run_id = _required_text(source.get("run_id"), "run_id")
        candidate_id = _sha256_field(_pick(source, "candidate_id", "certificate_sha256"), "candidate_id")
        observed = _iso_utc(source.get("observed_utc"))
        left = _canonical_integer(_pick(source, "endpoint_left", "left_prime"), "endpoint_left", minimum=2)
        right = _canonical_integer(_pick(source, "endpoint_right", "right_prime"), "endpoint_right", minimum=3)
        if int(right) <= int(left):
            raise ExportError("INVALID_ENDPOINT_ORDER", "right endpoint must be greater than left endpoint")
        exact_gap = int(right) - int(left)
        supplied_gap = _pick(source, "exact_gap", "gap", default=str(exact_gap))
        if _canonical_integer(supplied_gap, "exact_gap", minimum=1) != str(exact_gap):
            raise ExportError("GAP_MISMATCH", "record gap does not equal endpoint difference")
        merit = _canonical_decimal(_pick(source, "merit_decimal", "merit"), "merit_decimal")
        if _decimal(merit) <= 0:
            raise ExportError("INVALID_MERIT", "merit_decimal must be positive")
        proof_state = str(_pick(source, "proof_state", "proof_status")).strip().lower()
        if proof_state != "host_validated":
            raise ExportError("UNVALIDATED_DISCOVERY", "only host_validated discoveries may enter export custody")
        epistemic = _required_text(_pick(source, "epistemic_status", default="EXACT_GAPCOIN_PRP"), "epistemic_status")
        if not epistemic.upper().startswith("EXACT"):
            raise ExportError("UNVALIDATED_DISCOVERY", "epistemic_status is not exact")
        certificate_kind = _required_text(_pick(source, "certificate_kind"), "certificate_kind")
        certificate_sha256 = _sha256_field(_pick(source, "certificate_sha256", "candidate_id"), "certificate_sha256")
        calculated_history = _sha256_bytes(
            _history_material(
                {
                    "run_id": run_id,
                    "candidate_id": candidate_id,
                    "observed_utc": observed,
                    "exact_gap": str(exact_gap),
                    "merit_decimal": merit,
                    "endpoint_left": left,
                    "endpoint_right": right,
                }
            ).encode("utf-8")
        )
        history_id = str(source.get("history_id", "")).strip().lower()
        if require_history_id and not SHA256_RE.fullmatch(history_id):
            raise ExportError("INVALID_HISTORY_ID", "history_id must be a 64-character SHA-256")
        if history_id and history_id != calculated_history:
            raise ExportError("HISTORY_ID_MISMATCH", "history_id does not commit to the exact source fields", expected=calculated_history)
        history_id = history_id or calculated_history

        def optional_int(*names: str) -> Optional[int]:
            value = _pick(source, *names, default=None)
            if value in (None, ""):
                return None
            text = _canonical_integer(value, names[0], minimum=0)
            return int(text)

        def optional_decimal(*names: str) -> Optional[str]:
            value = _pick(source, *names, default=None)
            if value in (None, ""):
                return None
            return _canonical_decimal(value, names[0])

        provenance_keys = {
            "schema", "history_id", "run_id", "candidate_id", "observed_utc",
            "endpoint_left", "endpoint_right", "exact_gap", "gap", "merit",
            "merit_decimal", "proof_state", "proof_status", "epistemic_status",
            "certificate_kind", "certificate_sha256", "device_id", "device",
            "compute_shift", "shift", "actual_bits", "number_bits", "crt_sha256",
            "runtime_sha256", "thermal_state", "wall_seconds", "energy_joules",
            "block_height", "block_hash", "target_merit_decimal", "target_merit",
        }
        extras = {key: value for key, value in source.items() if key not in provenance_keys}
        return cls(
            history_id=history_id,
            candidate_id=candidate_id,
            run_id=run_id,
            observed_utc=observed,
            endpoint_left=left,
            endpoint_right=right,
            exact_gap=exact_gap,
            merit_decimal=merit,
            proof_state=proof_state,
            epistemic_status=epistemic,
            certificate_kind=certificate_kind,
            certificate_sha256=certificate_sha256,
            source_path=str(source_path.resolve()),
            source_line_number=source_line_number,
            source_line_sha256=(
                _sha256_field(source_line_sha256_override, "source_line_sha256")
                if source_line_sha256_override
                else _sha256_bytes(raw_line)
            ),
            device_id=str(_pick(source, "device_id", "device", default="")).strip(),
            compute_shift=optional_int("compute_shift", "shift"),
            actual_bits=optional_int("actual_bits", "number_bits"),
            crt_sha256=_sha256_field(_pick(source, "crt_sha256", default=""), "crt_sha256", required=False),
            runtime_sha256=_sha256_field(_pick(source, "runtime_sha256", default=""), "runtime_sha256", required=False),
            thermal_state=str(_pick(source, "thermal_state", default="")).strip(),
            wall_seconds=optional_decimal("wall_seconds"),
            energy_joules=optional_decimal("energy_joules"),
            block_height=(str(_pick(source, "block_height", default="")).strip() or None),
            block_hash=_sha256_field(_pick(source, "block_hash", default=""), "block_hash", required=False),
            target_merit_decimal=optional_decimal("target_merit_decimal", "target_merit"),
            extra_provenance=extras,
        )

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "history_id": self.history_id,
            "candidate_id": self.candidate_id,
            "run_id": self.run_id,
            "observed_utc": self.observed_utc,
            "endpoint_left": self.endpoint_left,
            "endpoint_right": self.endpoint_right,
            "exact_gap": self.exact_gap,
            "merit_decimal": self.merit_decimal,
            "proof_state": self.proof_state,
            "epistemic_status": self.epistemic_status,
            "certificate_kind": self.certificate_kind,
            "certificate_sha256": self.certificate_sha256,
            "source_path": self.source_path,
            "source_line_number": self.source_line_number,
            "source_line_sha256": self.source_line_sha256,
            "device_id": self.device_id,
            "compute_shift": self.compute_shift,
            "actual_bits": self.actual_bits,
            "crt_sha256": self.crt_sha256,
            "runtime_sha256": self.runtime_sha256,
            "thermal_state": self.thermal_state,
            "wall_seconds": self.wall_seconds,
            "energy_joules": self.energy_joules,
            "block_height": self.block_height,
            "block_hash": self.block_hash,
            "target_merit_decimal": self.target_merit_decimal,
            "extra_provenance": dict(self.extra_provenance),
        }
        return result


@dataclass(frozen=True)
class PrimeGapListEntry:
    start_prime: str
    gap: int
    merit_decimal: Optional[str]
    end_prime: Optional[str]
    source_ordinal: int
    source_text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_prime": self.start_prime,
            "gap": self.gap,
            "end_prime": self.end_prime,
            "merit_decimal": self.merit_decimal,
            "source_ordinal": self.source_ordinal,
            "source_text": self.source_text,
        }


def _strip_sql_comments(text: str) -> str:
    text = re.sub(r"--[^\r\n]*", "", text)
    return re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)


def _split_sql_values(body: str) -> list[str]:
    values: list[str] = []
    start = 0
    quote: Optional[str] = None
    escaped = False
    depth = 0
    for index, character in enumerate(body):
        if quote:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == quote:
                quote = None
            continue
        if character in "'\"":
            quote = character
        elif character == "(":
            depth += 1
        elif character == ")":
            depth -= 1
        elif character == "," and depth == 0:
            values.append(body[start:index].strip())
            start = index + 1
    values.append(body[start:].strip())
    return values


def _sql_unquote(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == "'" and value[-1] == "'":
        return value[1:-1].replace("''", "'")
    if value.upper() == "NULL":
        return ""
    return value


def _iter_insert_rows(text: str) -> Iterator[tuple[str, Optional[list[str]], list[str], str]]:
    # This scanner intentionally handles only INSERT statements.  It avoids
    # evaluating SQL and remains safe for an untrusted, local snapshot.
    statement = re.compile(
        r"INSERT\s+INTO\s+[`\"]?([A-Za-z_][A-Za-z0-9_]*)[`\"]?\s*",
        re.IGNORECASE,
    )
    cursor = 0
    while True:
        match = statement.search(text, cursor)
        if not match:
            return
        table = match.group(1).lower()
        position = match.end()
        columns: Optional[list[str]] = None
        while position < len(text) and text[position].isspace():
            position += 1
        if position < len(text) and text[position] == "(":
            end = text.find(")", position + 1)
            if end < 0:
                return
            columns = [part.strip().strip('`"').lower() for part in text[position + 1:end].split(",")]
            position = end + 1
        values_match = re.search(r"\bVALUES\b", text[position:], re.IGNORECASE)
        if not values_match:
            cursor = position
            continue
        position += values_match.end()
        while position < len(text):
            while position < len(text) and (text[position].isspace() or text[position] == ","):
                position += 1
            if position >= len(text) or text[position] != "(":
                break
            start = position
            position += 1
            depth = 1
            quote: Optional[str] = None
            escaped = False
            while position < len(text) and depth:
                character = text[position]
                if quote:
                    if escaped:
                        escaped = False
                    elif character == "\\":
                        escaped = True
                    elif character == quote:
                        quote = None
                elif character in "'\"":
                    quote = character
                elif character == "(":
                    depth += 1
                elif character == ")":
                    depth -= 1
                position += 1
            if depth:
                return
            body = text[start + 1:position - 1]
            yield table, columns, [_sql_unquote(item) for item in _split_sql_values(body)], body
            if position < len(text) and text[position] == ";":
                position += 1
                break
        cursor = position


def _entry_from_mapping(mapping: Mapping[str, Any], ordinal: int, source_text: str) -> PrimeGapListEntry:
    start = _canonical_integer(_pick(mapping, "start_prime", "start", "left_prime", "p", "n"), "start_prime", minimum=2)
    raw_gap = _pick(mapping, "gap", "gap_size", "gap_length", default="")
    raw_end = _pick(mapping, "end_prime", "right_prime", "q", default="")
    if raw_gap in (None, "") and raw_end not in (None, ""):
        gap = int(_canonical_integer(raw_end, "end_prime", minimum=3)) - int(start)
    else:
        gap = int(_canonical_integer(raw_gap, "gap", minimum=1))
    if raw_end not in (None, ""):
        end = _canonical_integer(raw_end, "end_prime", minimum=3)
        if int(end) - int(start) != gap:
            raise ExportError("CATALOG_GAP_MISMATCH", "Prime Gap List row endpoints disagree with gap")
    else:
        end = str(int(start) + gap)
    merit_raw = _pick(mapping, "merit_decimal", "merit", "record_merit", default=None)
    merit = None if merit_raw in (None, "") else _canonical_decimal(merit_raw, "catalog merit")
    return PrimeGapListEntry(start, gap, merit, end, ordinal, source_text[:1024])


class PrimeGapListCatalog:
    """Bounded, offline parser for a current Prime Gap List snapshot."""

    def __init__(self, entries: Sequence[PrimeGapListEntry], *, source_path: Path, source_sha256: str) -> None:
        self.entries = tuple(entries)
        self.source_path = str(source_path.resolve())
        self.source_sha256 = source_sha256
        by_key: dict[tuple[str, int], PrimeGapListEntry] = {}
        for entry in self.entries:
            key = (entry.start_prime, entry.gap)
            previous = by_key.get(key)
            if previous and previous != entry:
                raise ExportError("CATALOG_DUPLICATE_CONFLICT", "duplicate Prime Gap List key has conflicting rows", key=key)
            by_key[key] = entry
        self._by_key = by_key

    @classmethod
    def load(cls, path: os.PathLike[str] | str) -> "PrimeGapListCatalog":
        source_path = Path(path)
        try:
            info = source_path.stat()
        except OSError as error:
            raise ExportError("CATALOG_UNAVAILABLE", "Prime Gap List snapshot cannot be read") from error
        if info.st_size <= 0 or info.st_size > MAX_CATALOG_BYTES:
            raise ExportError("CATALOG_SIZE_INVALID", "Prime Gap List snapshot exceeds its bounded size")
        try:
            data = source_path.read_bytes()
        except OSError as error:
            raise ExportError("CATALOG_UNAVAILABLE", "Prime Gap List snapshot cannot be read") from error
        digest = _sha256_bytes(data)
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ExportError("CATALOG_ENCODING_INVALID", "Prime Gap List snapshot is not UTF-8") from error
        entries: list[PrimeGapListEntry] = []
        suffix = source_path.suffix.lower()
        if suffix == ".json" or text.lstrip().startswith(("{", "[")):
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as error:
                raise ExportError("CATALOG_PARSE_ERROR", "Prime Gap List JSON is malformed") from error
            rows = parsed.get("entries", parsed.get("gaps", [])) if isinstance(parsed, dict) else parsed
            if not isinstance(rows, list):
                raise ExportError("CATALOG_PARSE_ERROR", "Prime Gap List JSON must contain an entries array")
            for ordinal, row in enumerate(rows, 1):
                if not isinstance(row, Mapping):
                    raise ExportError("CATALOG_PARSE_ERROR", "Prime Gap List entry is not an object", ordinal=ordinal)
                entries.append(_entry_from_mapping(row, ordinal, json.dumps(row, sort_keys=True)))
        else:
            cleaned = _strip_sql_comments(text)
            for ordinal, (table, columns, values, raw) in enumerate(_iter_insert_rows(cleaned), 1):
                if table not in ("gaps", "gap", "prime_gaps", "allgaps", "records"):
                    continue
                if columns:
                    row = {name: values[index] for index, name in enumerate(columns) if index < len(values)}
                else:
                    # The public allgaps.sql snapshots have changed column
                    # order over time.  Keep this fallback intentionally
                    # conservative: explicit columns are recommended and a
                    # row is rejected if its shape cannot be identified.
                    row = {}
                    numeric = [value for value in values if INTEGER_RE.fullmatch(value)]
                    if len(values) >= 2 and numeric:
                        row["start_prime"] = values[0]
                        row["gap"] = values[1]
                    if len(values) >= 3 and DECIMAL_RE.fullmatch(values[2]):
                        row["merit"] = values[2]
                try:
                    entries.append(_entry_from_mapping(row, ordinal, raw))
                except ExportError:
                    # Non-data seed/configuration INSERTs are ignored.  A
                    # recognized table with an invalid row is a hard error.
                    if table in ("gaps", "gap", "prime_gaps", "allgaps", "records"):
                        raise
            if not entries:
                raise ExportError("CATALOG_EMPTY", "Prime Gap List SQL contains no bounded gap entries")
        if len(entries) > MAX_CATALOG_ENTRIES:
            raise ExportError("CATALOG_TOO_MANY_ENTRIES", "Prime Gap List snapshot exceeds entry bound")
        return cls(entries, source_path=source_path, source_sha256=digest)

    def corresponding(self, gap: ValidatedGap) -> Optional[PrimeGapListEntry]:
        return self._by_key.get((gap.endpoint_left, gap.exact_gap))


@dataclass(frozen=True)
class MeritComparison:
    candidate_merit_decimal: str
    current_merit_decimal: Optional[str]
    delta_decimal: Optional[str]
    relation: str
    corresponding_entry: Optional[PrimeGapListEntry]
    catalog_path: str
    catalog_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_merit_decimal": self.candidate_merit_decimal,
            "current_merit_decimal": self.current_merit_decimal,
            "delta_decimal": self.delta_decimal,
            "relation": self.relation,
            "corresponding_entry": self.corresponding_entry.to_dict() if self.corresponding_entry else None,
            "catalog_path": self.catalog_path,
            "catalog_sha256": self.catalog_sha256,
        }


def compare_merit(gap: ValidatedGap, catalog: PrimeGapListCatalog) -> MeritComparison:
    entry = catalog.corresponding(gap)
    if entry is None:
        return MeritComparison(
            gap.merit_decimal, None, None, "not_listed", None,
            catalog.source_path, catalog.source_sha256,
        )
    if entry.merit_decimal is None:
        return MeritComparison(
            gap.merit_decimal, None, None, "merit_unavailable", entry,
            catalog.source_path, catalog.source_sha256,
        )
    delta = _decimal(gap.merit_decimal) - _decimal(entry.merit_decimal)
    delta_text = _canonical_decimal(str(delta), "merit delta") if delta >= 0 else "-" + _canonical_decimal(str(-delta), "merit delta")
    relation = "higher" if delta > 0 else "equal" if delta == 0 else "lower"
    return MeritComparison(
        gap.merit_decimal, entry.merit_decimal, delta_text, relation, entry,
        catalog.source_path, catalog.source_sha256,
    )


def _create_only(path: Path, payload: bytes) -> None:
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        existing = path.read_bytes()
        if existing == payload:
            return
        raise ExportError("ARTIFACT_CONFLICT", "create-only artifact already exists with different bytes", path=str(path))
    fd, staging_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".staging", dir=str(path.parent))
    staging = Path(staging_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(staging, path)
        except FileExistsError:
            if path.read_bytes() != payload:
                raise ExportError("ARTIFACT_CONFLICT", "create-only artifact raced with different bytes", path=str(path))
        finally:
            try:
                staging.unlink()
            except FileNotFoundError:
                pass
    except ExportError:
        raise
    except OSError as error:
        try:
            staging.unlink()
        except FileNotFoundError:
            pass
        raise ExportError("DURABLE_WRITE_FAILED", "atomic artifact publication failed", path=str(path)) from error


class ExportStore:
    """Durable local state machine for one-record manual export actions."""

    def __init__(self, root: os.PathLike[str] | str, *, capacity: int = DEFAULT_CAPACITY, minimum_merit: str = "0") -> None:
        if capacity < MIN_CAPACITY or capacity > MAX_CAPACITY:
            raise ExportError("CAPACITY_OUT_OF_RANGE", f"capacity must be between {MIN_CAPACITY} and {MAX_CAPACITY}")
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.capacity = int(capacity)
        self.minimum_merit = _canonical_decimal(minimum_merit, "minimum_merit")
        self.state_path = self.root / "state.json"
        self.audit_path = self.root / "audit.jsonl"
        self.overflow_path = self.root / "overflow.jsonl"
        self.rejected_path = self.root / "rejected.jsonl"
        self.artifact_dir = self.root / "artifacts"
        self.receipt_dir = self.root / "receipts"
        self._state = self._load_state()
        self._recover_wal()

    def _initial_state(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA_VERSION,
            "capacity": self.capacity,
            "minimum_merit_decimal": self.minimum_merit,
            "revision": 0,
            "records": {},
            "actions": {},
            "last_error": None,
            "updated_utc": _iso_utc(datetime.now(timezone.utc).isoformat()),
        }

    def _load_state(self) -> dict[str, Any]:
        if not self.state_path.exists():
            return self._initial_state()
        try:
            value = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ExportError("STATE_CORRUPT", "durable export state cannot be parsed") from error
        if not isinstance(value, dict) or value.get("schema") != SCHEMA_VERSION:
            raise ExportError("STATE_SCHEMA_INVALID", "durable export state schema is unsupported")
        if int(value.get("capacity", -1)) != self.capacity:
            raise ExportError("STATE_CAPACITY_MISMATCH", "configured capacity differs from durable state")
        if not isinstance(value.get("records"), dict) or not isinstance(value.get("actions"), dict):
            raise ExportError("STATE_SHAPE_INVALID", "durable export state is missing record/action maps")
        return value

    def _recover_wal(self) -> None:
        wal_dir = self.root / "wal"
        if not wal_dir.exists():
            return
        for path in sorted(wal_dir.glob("*.json")):
            try:
                intent = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                raise ExportError("WAL_CORRUPT", f"cannot recover write-ahead intent: {path.name}")
            target = Path(str(intent.get("artifact_path", "")))
            expected = str(intent.get("artifact_sha256", ""))
            if target.is_file() and SHA256_RE.fullmatch(expected) and _sha256_bytes(target.read_bytes()) == expected:
                # The artifact is durable; retain a visible recovery marker
                # instead of guessing a state transition from an incomplete
                # UI action.  The operator can retry idempotently.
                self._record_error("WAL_RECOVERED_ARTIFACT", "durable artifact requires idempotent retry", path=str(target), operation_id=intent.get("operation_id"))
            else:
                self._record_error("WAL_INCOMPLETE", "incomplete export intent requires operator review", path=str(path))
            try:
                path.unlink()
            except OSError:
                pass

    def _record_error(self, code: str, message: str, **details: Any) -> None:
        bounded = {"code": code, "message": message[:MAX_ERROR_TEXT], "details": details, "utc": _iso_utc(datetime.now(timezone.utc).isoformat())}
        self._state["last_error"] = bounded
        self._commit("error", bounded, clear_error=False)

    def _commit(self, event: str, payload: Mapping[str, Any], *, clear_error: bool = True) -> None:
        next_state = dict(self._state)
        next_state["revision"] = int(next_state.get("revision", 0)) + 1
        next_state["updated_utc"] = _iso_utc(datetime.now(timezone.utc).isoformat())
        if clear_error:
            next_state["last_error"] = None
        state_bytes = _canonical_json(next_state, indent=2) + b"\n"
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        fd, staging_name = tempfile.mkstemp(prefix=f".{self.state_path.name}.", suffix=".staging", dir=str(self.state_path.parent))
        staging = Path(staging_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(state_bytes)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(staging, self.state_path)
            event_object = {
                "schema": SCHEMA_VERSION,
                "revision": next_state["revision"],
                "event": event,
                "payload": dict(payload),
                "state_sha256": _sha256_bytes(state_bytes),
                "utc": next_state["updated_utc"],
            }
            with self.audit_path.open("ab") as handle:
                line = _canonical_json(event_object) + b"\n"
                handle.write(line)
                handle.flush()
                os.fsync(handle.fileno())
        except OSError as error:
            try:
                staging.unlink()
            except FileNotFoundError:
                pass
            raise ExportError("STATE_DURABILITY_FAILED", "durable export state publication failed") from error
        self._state = next_state

    def _write_wal(self, operation_id: str, intent: Mapping[str, Any]) -> Path:
        wal_dir = self.root / "wal"
        wal_dir.mkdir(parents=True, exist_ok=True)
        path = wal_dir / f"{operation_id}.json"
        _create_only(path, _canonical_json(dict(intent), indent=2) + b"\n")
        return path

    def _remove_wal(self, path: Path) -> None:
        try:
            path.unlink()
        except FileNotFoundError:
            pass

    def _append_preserved(self, path: Path, payload: Mapping[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        line = _canonical_json(dict(payload)) + b"\n"
        with path.open("ab") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())

    @property
    def records(self) -> dict[str, Any]:
        return dict(self._state["records"])

    def ingest_journal(self, path: os.PathLike[str] | str) -> dict[str, Any]:
        source_path = Path(path)
        try:
            size = source_path.stat().st_size
        except OSError as error:
            raise ExportError("SOURCE_UNAVAILABLE", "canonical discovery journal cannot be read") from error
        if size > MAX_CATALOG_BYTES:
            raise ExportError("SOURCE_SIZE_INVALID", "canonical discovery journal exceeds its bounded size")
        accepted = 0
        rejected = 0
        errors: list[dict[str, Any]] = []
        with source_path.open("rb") as handle:
            for line_number, raw_line in enumerate(handle, 1):
                if len(raw_line) > MAX_SOURCE_LINE_BYTES:
                    error = {"line": line_number, "code": "SOURCE_LINE_TOO_LARGE", "message": "source line exceeds bound"}
                    errors.append(error)
                    self._append_preserved(self.rejected_path, {"source_path": str(source_path.resolve()), "line": line_number, "raw_line_sha256": _sha256_bytes(raw_line), "error": error})
                    rejected += 1
                    continue
                if not raw_line.strip():
                    continue
                try:
                    source = json.loads(raw_line.decode("utf-8"))
                    if not isinstance(source, Mapping):
                        raise ExportError("SOURCE_SHAPE_INVALID", "journal line is not a JSON object")
                    gap = ValidatedGap.from_journal_object(source, raw_line=raw_line, source_path=source_path, source_line_number=line_number)
                    outcome = self.ingest_gap(gap, source_object=source)
                    if outcome in ("admitted", "duplicate"):
                        accepted += 1
                    else:
                        structured = {"line": line_number, "code": "BELOW_MINIMUM_MERIT", "message": "validated discovery is below the configured interesting-merit floor"}
                        errors.append(structured)
                        rejected += 1
                except (UnicodeDecodeError, json.JSONDecodeError) as error:
                    structured = {"line": line_number, "code": "SOURCE_PARSE_ERROR", "message": str(error)[:MAX_ERROR_TEXT]}
                    errors.append(structured)
                    self._append_preserved(self.rejected_path, {"source_path": str(source_path.resolve()), "line": line_number, "raw_line_sha256": _sha256_bytes(raw_line), "error": structured})
                    rejected += 1
                except ExportError as error:
                    structured = {"line": line_number, "code": error.code, "message": error.message, "details": error.details}
                    errors.append(structured)
                    self._append_preserved(self.rejected_path, {"source_path": str(source_path.resolve()), "line": line_number, "raw_line_sha256": _sha256_bytes(raw_line), "error": structured})
                    rejected += 1
        return {"accepted": accepted, "rejected": rejected, "errors": errors}

    def ingest_gap(self, gap: ValidatedGap, *, source_object: Optional[Mapping[str, Any]] = None) -> str:
        existing = self._state["records"].get(gap.history_id)
        if existing is not None:
            if existing.get("candidate", {}).get("source_line_sha256") == gap.source_line_sha256:
                return "duplicate"
            error = ExportError("ID_CONFLICT", "history_id already exists with different provenance", history_id=gap.history_id)
            self._append_preserved(self.overflow_path, {"reason": error.code, "candidate": gap.to_dict(), "source_object": dict(source_object or {})})
            self._record_error(error.code, error.message, **error.details)
            raise error
        candidate_merit = _decimal(gap.merit_decimal)
        if candidate_merit < _decimal(self.minimum_merit):
            self._append_preserved(self.rejected_path, {"reason": "BELOW_MINIMUM_MERIT", "candidate": gap.to_dict(), "source_object": dict(source_object or {})})
            self._commit("candidate_rejected", {"history_id": gap.history_id, "reason": "BELOW_MINIMUM_MERIT"})
            return "below_minimum"
        if len(self._state["records"]) >= self.capacity:
            error = ExportError("CAPACITY_EXCEEDED", "export custody is full; source discovery preserved in overflow.jsonl", capacity=self.capacity)
            self._append_preserved(self.overflow_path, {"reason": error.code, "candidate": gap.to_dict(), "source_object": dict(source_object or {})})
            self._record_error(error.code, error.message, **error.details, history_id=gap.history_id)
            raise error
        self._state["records"][gap.history_id] = {
            "candidate": gap.to_dict(),
            "status": "VALIDATED_INTERESTING",
            "comparison": None,
            "actions": [],
            "last_error": None,
        }
        self._commit("candidate_admitted", {"history_id": gap.history_id, "source_line_sha256": gap.source_line_sha256})
        return "admitted"

    def _get_gap(self, history_id: str) -> ValidatedGap:
        key = str(history_id).strip().lower()
        record = self._state["records"].get(key)
        if not record:
            raise ExportError("UNKNOWN_HISTORY_ID", "history_id is not in bounded export custody", history_id=key)
        candidate = record.get("candidate")
        if not isinstance(candidate, Mapping):
            raise ExportError("STATE_RECORD_INVALID", "durable candidate record is malformed", history_id=key)
        # The state file is itself a provenance boundary; revalidate before
        # every manual operation so a hand-edited or truncated state cannot
        # produce a certificate packet.
        source_line = b"{}"
        return ValidatedGap.from_journal_object(
            {**candidate, "schema": "horizon-validated-gap-v1"},
            raw_line=source_line,
            source_path=Path(str(candidate.get("source_path", ""))),
            source_line_number=int(candidate.get("source_line_number", 0)),
            require_history_id=True,
            source_line_sha256_override=str(candidate.get("source_line_sha256", "")),
        )

    def compare(self, history_id: str, catalog_path: os.PathLike[str] | str) -> MeritComparison:
        gap = self._get_gap(history_id)
        catalog = PrimeGapListCatalog.load(catalog_path)
        comparison = compare_merit(gap, catalog)
        self._state["records"][gap.history_id]["comparison"] = comparison.to_dict()
        current_status = str(self._state["records"][gap.history_id].get("status", ""))
        if current_status not in ("CERTIFICATION_PREPARED", "SUBMISSION_PREPARED", "EXPORTED_LOCAL_ONLY"):
            self._state["records"][gap.history_id]["status"] = "COMPARED"
        self._commit("merit_compared", {"history_id": gap.history_id, "comparison": comparison.to_dict()})
        return comparison

    def _operation_id(self, action: str, gap: ValidatedGap, comparison: Optional[MeritComparison], *, dry_run: bool) -> str:
        material = {
            "schema": SCHEMA_VERSION,
            "action": action,
            "history_id": gap.history_id,
            "source_line_sha256": gap.source_line_sha256,
            "catalog_sha256": comparison.catalog_sha256 if comparison else "",
            "dry_run": bool(dry_run),
        }
        return _sha256_bytes(_canonical_json(material))

    def _manual_guard(self, history_ids: Sequence[str], operator_confirmed: bool) -> str:
        if len(history_ids) != 1:
            raise ExportError("ONE_RECORD_REQUIRED", "exactly one history_id is required for every export action")
        if not operator_confirmed:
            raise ExportError("OPERATOR_CONFIRMATION_REQUIRED", "the operator button confirmation is required")
        return str(history_ids[0]).strip().lower()

    def prepare_certification(self, history_ids: Sequence[str], catalog_path: os.PathLike[str] | str, *, operator_confirmed: bool, dry_run: bool = True) -> dict[str, Any]:
        history_id = self._manual_guard(history_ids, operator_confirmed)
        comparison = self.compare(history_id, catalog_path)
        gap = self._get_gap(history_id)
        if comparison.relation == "merit_unavailable":
            raise ExportError("CURRENT_MERIT_UNAVAILABLE", "corresponding Prime Gap List entry has no comparable merit")
        if comparison.relation not in ("higher", "not_listed"):
            raise ExportError(
                "MERIT_NOT_INTERESTING",
                "validated discovery does not strictly improve the corresponding Prime Gap List merit",
                relation=comparison.relation,
                candidate_merit=comparison.candidate_merit_decimal,
                current_merit=comparison.current_merit_decimal,
            )
        operation_id = self._operation_id("prepare_certification", gap, comparison, dry_run=dry_run)
        existing = self._existing_action_result(operation_id)
        if existing is not None:
            return existing
        packet = {
            "schema": CERTIFICATION_SCHEMA_VERSION,
            "operation_id": operation_id,
            "created_utc": _iso_utc(datetime.now(timezone.utc).isoformat()),
            "mode": "DRY_RUN_LOCAL_ONLY" if dry_run else "LOCAL_ONLY",
            "external_certification_performed": False,
            "external_submission_performed": False,
            "manual_operator_action": True,
            "candidate": gap.to_dict(),
            "prime_gap_list_comparison": comparison.to_dict(),
            "troisi": {
                "source_family": "sethtroisi/prime-gap",
                "certification_kind": "EXACT_CONSECUTIVE_PRIME_GAP",
                "start_prime": gap.endpoint_left,
                "end_prime": gap.endpoint_right,
                "gap": gap.exact_gap,
                "merit_decimal": gap.merit_decimal,
                "work_queue_submission": "NOT_PERFORMED",
                "network": "NOT_CONNECTED",
            },
            "provenance": {
                "source_journal": gap.source_path,
                "source_line_number": gap.source_line_number,
                "source_line_sha256": gap.source_line_sha256,
                "certificate_sha256": gap.certificate_sha256,
                "catalog_path": comparison.catalog_path,
                "catalog_sha256": comparison.catalog_sha256,
            },
        }
        return self._persist_action(gap, comparison, "CERTIFICATION_PREPARED", "prepare_certification", packet, operation_id)

    def prepare_submission(self, history_ids: Sequence[str], catalog_path: os.PathLike[str] | str, *, operator_confirmed: bool, dry_run: bool = True) -> dict[str, Any]:
        history_id = self._manual_guard(history_ids, operator_confirmed)
        comparison = self.compare(history_id, catalog_path)
        gap = self._get_gap(history_id)
        if comparison.relation not in ("higher", "not_listed"):
            raise ExportError(
                "MERIT_NOT_INTERESTING",
                "validated discovery does not strictly improve the corresponding Prime Gap List merit",
                relation=comparison.relation,
                candidate_merit=comparison.candidate_merit_decimal,
                current_merit=comparison.current_merit_decimal,
            )
        previous_status = str(self._state["records"][history_id].get("status", ""))
        certification_actions = [
            action_id for action_id in self._state["records"][history_id].get("actions", [])
            if self._state["actions"].get(action_id, {}).get("action") == "prepare_certification"
        ]
        if previous_status not in ("CERTIFICATION_PREPARED", "SUBMISSION_PREPARED", "EXPORTED_LOCAL_ONLY") or not certification_actions:
            raise ExportError("CERTIFICATION_REQUIRED", "prepare certification before preparing submission")
        operation_id = self._operation_id("prepare_submission", gap, comparison, dry_run=dry_run)
        existing = self._existing_action_result(operation_id)
        if existing is not None:
            return existing
        packet = {
            "schema": SUBMISSION_SCHEMA_VERSION,
            "operation_id": operation_id,
            "created_utc": _iso_utc(datetime.now(timezone.utc).isoformat()),
            "mode": "DRY_RUN_LOCAL_ONLY" if dry_run else "LOCAL_ONLY",
            "external_certification_performed": False,
            "external_submission_performed": False,
            "manual_operator_action": True,
            "submission_state": "PREPARED_NOT_SENT",
            "candidate": gap.to_dict(),
            "prime_gap_list_comparison": comparison.to_dict(),
            "troisi": {
                "source_family": "sethtroisi/prime-gap",
                "certification_packet_operation_id": self._operation_id("prepare_certification", gap, comparison, dry_run=dry_run),
                "submission_command": "NOT_GENERATED_FOR_EXTERNAL_EXECUTION",
                "network": "NOT_CONNECTED",
            },
            "provenance": {
                "source_journal": gap.source_path,
                "source_line_number": gap.source_line_number,
                "source_line_sha256": gap.source_line_sha256,
                "catalog_path": comparison.catalog_path,
                "catalog_sha256": comparison.catalog_sha256,
            },
        }
        return self._persist_action(gap, comparison, "SUBMISSION_PREPARED", "prepare_submission", packet, operation_id)

    def _existing_action_result(self, operation_id: str) -> Optional[dict[str, Any]]:
        receipt = self._state["actions"].get(operation_id)
        if not receipt:
            return None
        artifact_path = Path(str(receipt.get("artifact_path", "")))
        if not artifact_path.is_file():
            raise ExportError("ARTIFACT_MISSING", "idempotent action receipt points to a missing artifact", operation_id=operation_id)
        try:
            packet = json.loads(artifact_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ExportError("ARTIFACT_CORRUPT", "idempotent action artifact cannot be parsed", operation_id=operation_id) from error
        return {"receipt": receipt, "packet": packet, "idempotent": True}

    def _persist_action(self, gap: ValidatedGap, comparison: MeritComparison, status: str, action: str, packet: Mapping[str, Any], operation_id: str) -> dict[str, Any]:
        payload = _canonical_json(packet, indent=2) + b"\n"
        artifact_path = self.artifact_dir / f"{operation_id}.json"
        receipt_path = self.receipt_dir / f"{operation_id}.json"
        wal = self._write_wal(operation_id, {
            "schema": SCHEMA_VERSION,
            "operation_id": operation_id,
            "action": action,
            "history_id": gap.history_id,
            "artifact_path": str(artifact_path.resolve()),
            "artifact_sha256": _sha256_bytes(payload),
            "expected_status": status,
        })
        completed = False
        try:
            _create_only(artifact_path, payload)
            receipt = {
                "schema": RECEIPT_SCHEMA_VERSION,
                "operation_id": operation_id,
                "created_utc": packet["created_utc"],
                "history_id": gap.history_id,
                "action": action,
                "status": status,
                "artifact_path": str(artifact_path.resolve()),
                "artifact_sha256": _sha256_bytes(payload),
                "artifact_bytes": len(payload),
                "source_line_sha256": gap.source_line_sha256,
                "catalog_sha256": comparison.catalog_sha256,
                "external_submission_performed": False,
            }
            _create_only(receipt_path, _canonical_json(receipt, indent=2) + b"\n")
            record = self._state["records"][gap.history_id]
            record["status"] = status
            record.setdefault("actions", [])
            if operation_id not in record["actions"]:
                record["actions"].append(operation_id)
            self._state["actions"][operation_id] = receipt
            self._commit(action, receipt)
            completed = True
            return {"receipt": receipt, "packet": packet}
        finally:
            if completed:
                self._remove_wal(wal)

    def export_bundle(self, history_ids: Sequence[str], target_path: os.PathLike[str] | str, *, operator_confirmed: bool) -> dict[str, Any]:
        history_id = self._manual_guard(history_ids, operator_confirmed)
        record = self._state["records"].get(history_id)
        if not record:
            raise ExportError("UNKNOWN_HISTORY_ID", "history_id is not in bounded export custody")
        packet_ids = list(record.get("actions", []))
        if not packet_ids:
            raise ExportError("PACKET_REQUIRED", "prepare a local certification or submission packet first")
        packet_receipts = [self._state["actions"].get(item) for item in packet_ids]
        packet_receipt = next((item for item in reversed(packet_receipts) if item), None)
        if not packet_receipt:
            raise ExportError("RECEIPT_MISSING", "durable packet receipt is missing")
        packet_path = Path(str(packet_receipt["artifact_path"]))
        payload = packet_path.read_bytes()
        target = Path(target_path)
        _create_only(target, payload)
        export_id = _sha256_bytes(_canonical_json({"action": "export_bundle", "history_id": history_id, "packet_sha256": _sha256_bytes(payload), "target_path": str(target.resolve())}))
        existing = self._state["actions"].get(export_id)
        if existing is not None:
            return existing
        receipt = {
            "schema": RECEIPT_SCHEMA_VERSION,
            "operation_id": export_id,
            "created_utc": _iso_utc(datetime.now(timezone.utc).isoformat()),
            "history_id": history_id,
            "action": "export_bundle",
            "status": "EXPORTED_LOCAL_ONLY",
            "artifact_path": str(target.resolve()),
            "artifact_sha256": _sha256_bytes(payload),
            "artifact_bytes": len(payload),
            "source_line_sha256": record["candidate"]["source_line_sha256"],
            "catalog_sha256": record.get("comparison", {}).get("catalog_sha256", ""),
            "external_submission_performed": False,
        }
        receipt_path = self.receipt_dir / f"{export_id}.json"
        _create_only(receipt_path, _canonical_json(receipt, indent=2) + b"\n")
        self._state["actions"][export_id] = receipt
        record["status"] = "EXPORTED_LOCAL_ONLY"
        record.setdefault("actions", []).append(export_id)
        self._commit("export_bundle", receipt)
        return receipt

    def ui_snapshot(self) -> dict[str, Any]:
        rows = []
        for history_id, value in self._state["records"].items():
            candidate = value.get("candidate", {})
            rows.append({
                "history_id": history_id,
                "status": value.get("status", "UNKNOWN"),
                "merit_decimal": candidate.get("merit_decimal"),
                "exact_gap": candidate.get("exact_gap"),
                "endpoint_left": candidate.get("endpoint_left"),
                "endpoint_right": candidate.get("endpoint_right"),
                "comparison": value.get("comparison"),
                "requires_explicit_operator_action": True,
            })
        return {
            "schema": SCHEMA_VERSION,
            "mode": "LOCAL_ONLY_DRY_RUN",
            "external_submission_enabled": False,
            "capacity": self.capacity,
            "used": len(rows),
            "available": self.capacity - len(rows),
            "records": rows,
            "actions": [
                "compare_one",
                "prepare_certification_one",
                "prepare_submission_one",
                "export_bundle_one",
            ],
            "batch_actions": [],
            "last_error": self._state.get("last_error"),
        }

    def dispatch(self, action: str, history_ids: Sequence[str], *, operator_confirmed: bool, catalog_path: Optional[os.PathLike[str] | str] = None, target_path: Optional[os.PathLike[str] | str] = None, dry_run: bool = True) -> dict[str, Any]:
        # This is intentionally the only UI-facing mutating entry point.  The
        # one-record guard runs before action routing, so a future UI cannot
        # accidentally turn a manual operation into a batch operation.
        if action == "compare_one":
            history_id = self._manual_guard(history_ids, operator_confirmed)
            if catalog_path is None:
                raise ExportError("CATALOG_REQUIRED", "catalog_path is required for a merit comparison")
            return compare_result(self.compare(history_id, catalog_path))
        if action == "prepare_certification_one":
            if catalog_path is None:
                raise ExportError("CATALOG_REQUIRED", "catalog_path is required for certification preparation")
            return self.prepare_certification(history_ids, catalog_path, operator_confirmed=operator_confirmed, dry_run=dry_run)
        if action == "prepare_submission_one":
            if catalog_path is None:
                raise ExportError("CATALOG_REQUIRED", "catalog_path is required for submission preparation")
            return self.prepare_submission(history_ids, catalog_path, operator_confirmed=operator_confirmed, dry_run=dry_run)
        if action == "export_bundle_one":
            if target_path is None:
                raise ExportError("TARGET_REQUIRED", "target_path is required for local export")
            return self.export_bundle(history_ids, target_path, operator_confirmed=operator_confirmed)
        raise ExportError("ACTION_UNSUPPORTED", "unknown or non-manual export action", action=action)


def compare_result(value: MeritComparison) -> dict[str, Any]:
    return {"comparison": value.to_dict(), "external_submission_performed": False}


def _fixture_history_id(obj: Mapping[str, Any]) -> str:
    canonical = dict(obj)
    canonical["observed_utc"] = _iso_utc(canonical["observed_utc"])
    canonical["exact_gap"] = str(int(canonical["endpoint_right"]) - int(canonical["endpoint_left"]))
    canonical["merit_decimal"] = _canonical_decimal(canonical["merit_decimal"], "merit_decimal")
    return _sha256_bytes(_history_material(canonical).encode("utf-8"))


def _cli() -> int:
    parser = argparse.ArgumentParser(description="Local-only Horizon Prime Gap List/Troisi export backend")
    parser.add_argument("--root", required=True, help="durable local export state directory")
    parser.add_argument("command", choices=("snapshot", "ingest", "dispatch"))
    parser.add_argument("--journal")
    parser.add_argument("--catalog")
    parser.add_argument("--action")
    parser.add_argument("--history-id", action="append", default=[])
    parser.add_argument("--target")
    parser.add_argument("--operator-confirmed", action="store_true")
    parser.add_argument("--capacity", type=int, default=DEFAULT_CAPACITY)
    parser.add_argument("--minimum-merit", default="0")
    parser.add_argument("--no-dry-run", action="store_true", help="retain local-only mode; marks packet non-dry-run but never connects")
    args = parser.parse_args()
    try:
        store = ExportStore(args.root, capacity=args.capacity, minimum_merit=args.minimum_merit)
        if args.command == "snapshot":
            result = store.ui_snapshot()
        elif args.command == "ingest":
            if not args.journal:
                raise ExportError("JOURNAL_REQUIRED", "--journal is required")
            result = store.ingest_journal(args.journal)
        else:
            if not args.action:
                raise ExportError("ACTION_REQUIRED", "--action is required")
            result = store.dispatch(
                args.action,
                args.history_id,
                operator_confirmed=args.operator_confirmed,
                catalog_path=args.catalog,
                target_path=args.target,
                dry_run=not args.no_dry_run,
            )
        print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
        return 0
    except ExportError as error:
        print(json.dumps({"ok": False, "error": {"code": error.code, "message": error.message, "details": error.details}}, sort_keys=True), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(_cli())

#!/usr/bin/env python3
"""Contract tests for the local-only Horizon Prime Gap export backend."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from horizon_prime_gap_export import (  # noqa: E402
    ExportError,
    ExportStore,
    PrimeGapListCatalog,
    ValidatedGap,
    _history_material,
    _iso_utc,
    _sha256_bytes,
)


FIXTURE_DIR = HERE / "fixtures" / "horizon_prime_gap_export"
JOURNAL = FIXTURE_DIR / "journal.jsonl"
CATALOG = FIXTURE_DIR / "prime-gap-list.json"
CATALOG_SQL = FIXTURE_DIR / "prime-gap-list.sql"
HISTORY_ID = "e433ab84751215a2df48816270a0b3f5836e616eb188c349bab9c0b9621b8ab6"


class HorizonPrimeGapExportContractTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="horizon-export-test-")
        self.root = Path(self.temp.name) / "state"

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_catalog_json_and_sql_are_bounded_and_comparable(self) -> None:
        catalog = PrimeGapListCatalog.load(CATALOG)
        self.assertEqual(catalog.source_sha256, _sha256_bytes(CATALOG.read_bytes()))
        self.assertEqual(len(catalog.entries), 2)
        sql_catalog = PrimeGapListCatalog.load(CATALOG_SQL)
        self.assertEqual(len(sql_catalog.entries), 1)
        self.assertEqual(sql_catalog.entries[0].start_prime, "113")
        self.assertEqual(sql_catalog.entries[0].gap, 14)

    def test_manual_one_record_pipeline_is_dry_run_and_idempotent(self) -> None:
        store = ExportStore(self.root, capacity=30, minimum_merit="10")
        self.assertEqual(store.ingest_journal(JOURNAL)["accepted"], 1)
        self.assertEqual(store.ingest_journal(JOURNAL)["accepted"], 1)
        comparison = store.compare(HISTORY_ID, CATALOG)
        self.assertEqual(comparison.relation, "higher")
        self.assertEqual(comparison.current_merit_decimal, "11.75")
        self.assertEqual(comparison.delta_decimal, "0.75")

        with self.assertRaisesRegex(ExportError, "OPERATOR_CONFIRMATION_REQUIRED"):
            store.dispatch("prepare_certification_one", [HISTORY_ID], operator_confirmed=False, catalog_path=CATALOG)
        with self.assertRaisesRegex(ExportError, "ONE_RECORD_REQUIRED"):
            store.dispatch("prepare_certification_one", [HISTORY_ID, HISTORY_ID], operator_confirmed=True, catalog_path=CATALOG)

        prepared = store.dispatch("prepare_certification_one", [HISTORY_ID], operator_confirmed=True, catalog_path=CATALOG)
        self.assertFalse(prepared["packet"]["external_certification_performed"])
        self.assertFalse(prepared["packet"]["external_submission_performed"])
        self.assertEqual(prepared["packet"]["mode"], "DRY_RUN_LOCAL_ONLY")
        self.assertEqual(prepared["packet"]["troisi"]["work_queue_submission"], "NOT_PERFORMED")
        repeated = store.dispatch("prepare_certification_one", [HISTORY_ID], operator_confirmed=True, catalog_path=CATALOG)
        self.assertTrue(repeated["idempotent"])
        self.assertEqual(prepared["receipt"]["operation_id"], repeated["receipt"]["operation_id"])
        self.assertEqual(prepared["receipt"]["artifact_sha256"], repeated["receipt"]["artifact_sha256"])

        submission = store.dispatch("prepare_submission_one", [HISTORY_ID], operator_confirmed=True, catalog_path=CATALOG)
        self.assertFalse(submission["packet"]["external_certification_performed"])
        self.assertFalse(submission["packet"]["external_submission_performed"])
        self.assertEqual(submission["packet"]["submission_state"], "PREPARED_NOT_SENT")
        target = self.root / "operator-export.json"
        receipt = store.dispatch("export_bundle_one", [HISTORY_ID], operator_confirmed=True, target_path=target)
        self.assertTrue(target.is_file())
        self.assertFalse(receipt["external_submission_performed"])
        repeated_export = store.dispatch("export_bundle_one", [HISTORY_ID], operator_confirmed=True, target_path=target)
        self.assertEqual(receipt["operation_id"], repeated_export["operation_id"])
        self.assertEqual(target.read_bytes(), Path(receipt["artifact_path"]).read_bytes())

        restarted = ExportStore(self.root, capacity=30, minimum_merit="10")
        self.assertEqual(restarted.ui_snapshot()["used"], 1)
        self.assertEqual(restarted.records[HISTORY_ID]["candidate"]["source_line_sha256"], store.records[HISTORY_ID]["candidate"]["source_line_sha256"])
        self.assertFalse(restarted.ui_snapshot()["external_submission_enabled"])
        self.assertEqual(restarted.dispatch("prepare_submission_one", [HISTORY_ID], operator_confirmed=True, catalog_path=CATALOG)["receipt"]["operation_id"], submission["receipt"]["operation_id"])

    def test_capacity_is_visible_and_overflow_is_preserved(self) -> None:
        store = ExportStore(self.root, capacity=20, minimum_merit="1")
        for index in range(20):
            store.ingest_gap(self._synthetic_gap(index), source_object={"fixture": True, "index": index})
        self.assertEqual(store.ui_snapshot()["used"], 20)
        with self.assertRaisesRegex(ExportError, "CAPACITY_EXCEEDED"):
            store.ingest_gap(self._synthetic_gap(20), source_object={"fixture": True, "index": 20})
        self.assertTrue(store.overflow_path.is_file())
        overflow = [json.loads(line) for line in store.overflow_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(overflow[-1]["reason"], "CAPACITY_EXCEEDED")
        self.assertEqual(overflow[-1]["candidate"]["history_id"], self._synthetic_gap(20).history_id)

    def test_invalid_and_uninteresting_sources_remain_visible_as_errors(self) -> None:
        store = ExportStore(self.root, capacity=30, minimum_merit="20")
        result = store.ingest_journal(JOURNAL)
        self.assertEqual(result["accepted"], 0)
        self.assertEqual(result["rejected"], 1)
        self.assertEqual(result["errors"][0]["code"], "BELOW_MINIMUM_MERIT")
        self.assertTrue(store.rejected_path.is_file())

        invalid = Path(self.temp.name) / "invalid.jsonl"
        source = json.loads(JOURNAL.read_text(encoding="utf-8"))
        source["proof_state"] = "observed_local"
        invalid.write_text(json.dumps(source) + "\n", encoding="utf-8")
        result = store.ingest_journal(invalid)
        self.assertEqual(result["errors"][0]["code"], "UNVALIDATED_DISCOVERY")

    def test_equal_or_lower_merit_cannot_be_prepared(self) -> None:
        store = ExportStore(self.root, capacity=30, minimum_merit="1")
        self.assertEqual(store.ingest_journal(JOURNAL)["accepted"], 1)
        higher_current = Path(self.temp.name) / "higher-current.json"
        higher_current.write_text(json.dumps({
            "schema": "horizon-prime-gap-list-catalog-v1",
            "entries": [{"start_prime": "113", "gap": 14, "merit": "13.0"}],
        }) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ExportError, "MERIT_NOT_INTERESTING"):
            store.dispatch("prepare_certification_one", [HISTORY_ID],
                           operator_confirmed=True, catalog_path=higher_current)

    def _synthetic_gap(self, index: int) -> ValidatedGap:
        left = str(10_000 + index * 2)
        right = str(10_001 + index * 2)
        candidate_id = f"{index + 1:064x}"
        observed = _iso_utc(f"2026-08-25T11:{index:02d}:00+00:00")
        merit = "5"
        source = {
            "schema": "horizon-validated-gap-v1",
            "run_id": f"capacity-fixture-{index}",
            "candidate_id": candidate_id,
            "observed_utc": observed,
            "endpoint_left": left,
            "endpoint_right": right,
            "exact_gap": "1",
            "merit_decimal": merit,
            "proof_state": "host_validated",
            "epistemic_status": "EXACT_FIXTURE",
            "certificate_kind": "FIXTURE_CERTIFICATE",
            "certificate_sha256": candidate_id,
        }
        source["history_id"] = _sha256_bytes(_history_material(source).encode("utf-8"))
        raw = (json.dumps(source, separators=(",", ":")) + "\n").encode("utf-8")
        return ValidatedGap.from_journal_object(source, raw_line=raw, source_path=Path("capacity-fixture.jsonl"), source_line_number=index + 1)


if __name__ == "__main__":
    unittest.main()

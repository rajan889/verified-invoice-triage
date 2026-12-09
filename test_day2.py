"""Offline unit tests for Day 2 SQLite audit log, duplicate detection, and HITL queue."""

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from db import (
    find_duplicate,
    get_pending_reviews,
    log_audit_record,
    record_human_decision,
)
from extractor import InvoiceExtraction, LineItem
from main import triage_invoice


class TestDay2AuditAndDuplicates(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "test_audit.db"

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_audit_log_schema_and_insert(self) -> None:
        record_id = log_audit_record(
            vendor_name="Acme Corp",
            invoice_number="INV-100",
            total=250.0,
            currency="USD",
            extracted_json='{"vendor_name": "Acme Corp"}',
            deterministic_reasons=["All checks passed."],
            latency_ms=123.45,
            status="AUTO_APPROVE",
            db_path=self.db_path,
        )
        self.assertEqual(record_id, 1)

        conn = sqlite3.connect(str(self.db_path))
        try:
            conn.row_factory = sqlite3.Row
            row = dict(conn.execute("SELECT * FROM audit_log WHERE id = 1").fetchone())
        finally:
            conn.close()

        for col in (
            "timestamp",
            "vendor_name",
            "invoice_number",
            "total",
            "currency",
            "extracted_json",
            "deterministic_reasons",
            "latency_ms",
            "status",
        ):
            self.assertIn(col, row)
        self.assertEqual(row["status"], "AUTO_APPROVE")
        self.assertEqual(row["latency_ms"], 123.45)
        self.assertEqual(json.loads(row["deterministic_reasons"]), ["All checks passed."])

    def test_duplicate_detection_normalized_vendor_and_invoice_number(self) -> None:
        log_audit_record(
            vendor_name="Synthetic Vendor Co.",
            invoice_number="INV-2026-0042",
            total=429.0,
            currency="USD",
            extracted_json="{}",
            deterministic_reasons=["OK"],
            latency_ms=100.0,
            status="AUTO_APPROVE",
            db_path=self.db_path,
        )

        dup = find_duplicate(
            vendor_name="  synthetic   vendor co. ",
            invoice_number=" inv-2026-0042 ",
            total=999.0,
            db_path=self.db_path,
        )
        self.assertIsNotNone(dup)
        self.assertIn("Duplicate detected", dup)

    def test_duplicate_detection_same_batch_vendor_and_total(self) -> None:
        log_audit_record(
            vendor_name="Batch Vendor LLC",
            invoice_number="INV-001",
            total=500.0,
            currency="USD",
            extracted_json="{}",
            deterministic_reasons=["OK"],
            latency_ms=80.0,
            status="AUTO_APPROVE",
            batch_id="batch-1",
            db_path=self.db_path,
        )

        dup_same_batch = find_duplicate(
            vendor_name="batch vendor llc",
            invoice_number="INV-002",
            total=500.0,
            batch_id="batch-1",
            db_path=self.db_path,
        )
        self.assertIsNotNone(dup_same_batch)

        no_dup_other_batch = find_duplicate(
            vendor_name="batch vendor llc",
            invoice_number="INV-002",
            total=500.0,
            batch_id="batch-2",
            db_path=self.db_path,
        )
        self.assertIsNone(no_dup_other_batch)

    def test_hitl_review_queue_approve_and_reject(self) -> None:
        id1 = log_audit_record(
            vendor_name="High Value Co",
            invoice_number="INV-900",
            total=1500.0,
            currency="USD",
            extracted_json="{}",
            deterministic_reasons=["Exceeds 1000.00 limit."],
            latency_ms=110.0,
            status="PENDING_HUMAN_REVIEW",
            db_path=self.db_path,
        )
        id2 = log_audit_record(
            vendor_name="Dup Co",
            invoice_number="INV-901",
            total=200.0,
            currency="USD",
            extracted_json="{}",
            deterministic_reasons=["Duplicate detected."],
            latency_ms=95.0,
            status="PENDING_HUMAN_REVIEW",
            db_path=self.db_path,
        )

        pending = get_pending_reviews(db_path=self.db_path)
        self.assertEqual([r["id"] for r in pending], [id1, id2])

        record_human_decision(id1, "approve", "Verified with PO #77", db_path=self.db_path)
        record_human_decision(id2, "reject", "Confirmed duplicate", db_path=self.db_path)

        self.assertEqual(get_pending_reviews(db_path=self.db_path), [])

        conn = sqlite3.connect(str(self.db_path))
        try:
            conn.row_factory = sqlite3.Row
            r1 = dict(conn.execute("SELECT * FROM audit_log WHERE id = ?", (id1,)).fetchone())
            r2 = dict(conn.execute("SELECT * FROM audit_log WHERE id = ?", (id2,)).fetchone())
        finally:
            conn.close()

        self.assertEqual(r1["status"], "HUMAN_APPROVED")
        self.assertEqual(r1["reviewer_note"], "Verified with PO #77")
        self.assertIsNotNone(r1["reviewed_at"])
        self.assertEqual(r2["status"], "HUMAN_REJECTED")
        self.assertEqual(r2["reviewer_note"], "Confirmed duplicate")

    def test_triage_invoice_routes_duplicate_to_pending_human_review(self) -> None:
        sample = InvoiceExtraction(
            vendor_name="Synthetic Co",
            invoice_number="INV-55",
            currency="USD",
            line_items=[LineItem(description="Item", quantity=1, unit_price=100.0, line_total=100.0)],
            subtotal=100.0,
            tax=10.0,
            total=110.0,
            has_suspicious_instructions=False,
        )
        with patch("main.extract_invoice", return_value=sample):
            _, res1, lat1, _ = triage_invoice("raw 1", db_path=self.db_path)
            _, res2, lat2, _ = triage_invoice("raw 2", db_path=self.db_path)

        self.assertEqual(res1.decision, "AUTO_APPROVE")
        self.assertEqual(res2.decision, "NEEDS_HUMAN_REVIEW")
        self.assertGreaterEqual(lat1, 0.0)
        self.assertGreaterEqual(lat2, 0.0)
        pending = get_pending_reviews(db_path=self.db_path)
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0]["status"], "PENDING_HUMAN_REVIEW")


if __name__ == "__main__":
    unittest.main()

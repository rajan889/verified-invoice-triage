"""Offline unit tests for Section 13 Batch Triage and Human-Gated Outbound Dispatch."""

import os
import tempfile
import urllib.error
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from langgraph.checkpoint.memory import InMemorySaver

import app
import db
import graph_pipeline
import notifier
from extractor import InvoiceExtraction, LineItem


class TestSection13BatchAndNotifier(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "test_section13.db"
        self.saver = InMemorySaver()

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_batch_size_cap_rejects_over_5_files(self) -> None:
        self.assertEqual(app.MAX_BATCH_FILES, 5)
        self.assertTrue(app.validate_batch_size(5))
        self.assertFalse(app.validate_batch_size(6))

    def test_notifier_dry_run_when_webhook_unset(self) -> None:
        with patch.dict(os.environ, {"ESCALATION_WEBHOOK_URL": ""}, clear=False):
            res = notifier.dispatch_dispute(
                audit_id=10,
                batch_id="batch-abc",
                vendor_name="Acme Cloud",
                invoice_number="INV-10",
                total_amount=500.0,
                currency="USD",
                cited_clauses=[{"contract_id": "MSA-1", "clause_id": "CL-01"}],
                dispute_draft="Please review overcharge.",
                reviewer_note="Confirmed mismatch",
            )
        self.assertEqual(res["dispatch_status"], "DRY_RUN")
        self.assertIsNone(res["error"])
        self.assertEqual(res["payload"]["audit_id"], 10)
        self.assertEqual(res["payload"]["batch_id"], "batch-abc")
        self.assertIn("dispatched_at", res["payload"])

    def test_notifier_sent_and_failed_with_mocked_urlopen(self) -> None:
        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_resp.__enter__.return_value = mock_resp

        with (
            patch.dict(
                os.environ,
                {"ESCALATION_WEBHOOK_URL": "https://hooks.example.test/dispute"},
                clear=False,
            ),
            patch("notifier.urllib.request.urlopen", return_value=mock_resp),
        ):
            sent_res = notifier.dispatch_dispute(
                audit_id=11,
                vendor_name="Test Vendor",
                invoice_number="INV-11",
            )
        self.assertEqual(sent_res["dispatch_status"], "SENT")
        self.assertIsNone(sent_res["error"])

        with (
            patch.dict(
                os.environ,
                {"ESCALATION_WEBHOOK_URL": "https://hooks.example.test/dispute"},
                clear=False,
            ),
            patch(
                "notifier.urllib.request.urlopen",
                side_effect=urllib.error.URLError("Connection refused"),
            ),
        ):
            fail_res = notifier.dispatch_dispute(
                audit_id=12,
                vendor_name="Test Vendor",
                invoice_number="INV-12",
            )
        self.assertEqual(fail_res["dispatch_status"], "FAILED")
        self.assertIn("Connection refused", fail_res["error"])

    def test_sequential_batch_duplicate_caught_under_shared_batch_id(self) -> None:
        invoice = InvoiceExtraction(
            vendor_name="Batch Cloud Co",
            invoice_number="INV-BATCH-1",
            currency="USD",
            line_items=[
                LineItem(description="Compute", quantity=2, unit_price=150.0, line_total=300.0)
            ],
            subtotal=300.0,
            tax=0.0,
            total=300.0,
            has_suspicious_instructions=False,
        )
        with (
            patch.dict(os.environ, {"DATABASE_URL": ""}, clear=False),
            patch("graph_pipeline.extract_invoice_from_bytes", return_value=invoice),
        ):
            first = graph_pipeline.run_triage_graph(
                file_bytes=b"pdf-1",
                file_name="inv1.pdf",
                file_mime="application/pdf",
                batch_id="batch-xyz",
                db_path=self.db_path,
                checkpointer=self.saver,
            )
            second = graph_pipeline.run_triage_graph(
                file_bytes=b"pdf-2",
                file_name="inv2.pdf",
                file_mime="application/pdf",
                batch_id="batch-xyz",
                db_path=self.db_path,
                checkpointer=self.saver,
            )

        self.assertEqual(first["audit_result"]["audit_status"], "AUTO_APPROVE")
        self.assertEqual(second["audit_result"]["audit_status"], "PENDING_HUMAN_REVIEW")
        self.assertTrue(
            any("Duplicate detected" in r for r in second["audit_result"]["reasons"])
        )

        second_id = int(second["audit_id"])
        db.update_dispatch_status(second_id, "DRY_RUN", db_path=self.db_path)
        saved = db.get_audit_record_by_id(second_id, db_path=self.db_path)
        self.assertEqual(saved["batch_id"], "batch-xyz")
        self.assertEqual(saved["dispatch_status"], "DRY_RUN")


if __name__ == "__main__":
    unittest.main()

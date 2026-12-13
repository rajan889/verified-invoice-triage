"""Offline unit tests for Section 12 LangGraph multi-agent orchestration & checkpointing."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langgraph.checkpoint.memory import InMemorySaver

import db
import graph_pipeline
import rag_store
from extractor import InvoiceExtraction, LineItem


class TestSection12LangGraphPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "test_section12.db"
        self.saver = InMemorySaver()

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_clean_invoice_no_contract_skips_contract_research_and_reaches_end(self) -> None:
        clean = InvoiceExtraction(
            vendor_name="Clean Uncontracted Co",
            invoice_number="INV-LG-1",
            currency="USD",
            line_items=[LineItem(description="Hosting", quantity=2, unit_price=100.0, line_total=200.0)],
            subtotal=200.0,
            tax=20.0,
            total=220.0,
            has_suspicious_instructions=False,
        )
        with (
            patch.dict(os.environ, {"DATABASE_URL": ""}, clear=False),
            patch("graph_pipeline.extract_invoice", return_value=clean),
        ):
            state = graph_pipeline.run_triage_graph(
                raw_text="clean invoice",
                db_path=self.db_path,
                checkpointer=self.saver,
            )

        self.assertEqual(state["trace_steps"], ["intake_extract", "deterministic_audit"])
        self.assertEqual(state["audit_result"]["audit_status"], "AUTO_APPROVE")
        self.assertIsNone(state["dispute_draft"])
        self.assertNotIn("__interrupt__", state)
        self.assertEqual(len(db.get_all_audit_records(db_path=self.db_path)), 1)

    def test_overcharged_contract_invoice_pauses_and_resumes_without_duplicate_row(self) -> None:
        overcharged = InvoiceExtraction(
            vendor_name="SUMMIT OFFICE SUPPLIES LTD",
            invoice_number="INV-LG-2",
            currency="USD",
            line_items=[
                LineItem(description="Ergonomic Desk Lamp", quantity=2, unit_price=75.0, line_total=150.0)
            ],
            subtotal=150.0,
            tax=0.0,
            total=150.0,
            has_suspicious_instructions=False,
        )
        with (
            patch.dict(os.environ, {"DATABASE_URL": ""}, clear=False),
            patch("rag_store.generate_embedding", side_effect=rag_store._fallback_embedding),
            patch("graph_pipeline.extract_invoice", return_value=overcharged),
        ):
            rag_store.seed_sample_contracts(db_path=self.db_path)
            paused_state = graph_pipeline.run_triage_graph(
                raw_text="overcharged invoice",
                db_path=self.db_path,
                thread_id="thread-overcharge-1",
                checkpointer=self.saver,
            )

            self.assertEqual(
                paused_state["trace_steps"],
                ["intake_extract", "contract_research", "deterministic_audit", "dispute_drafter"],
            )
            self.assertIn("__interrupt__", paused_state)
            self.assertIsNotNone(paused_state["dispute_draft"])
            self.assertIn("[MSA-2026-SUMMIT / CL-01]", paused_state["dispute_draft"])

            rows_before = db.get_all_audit_records(db_path=self.db_path)
            self.assertEqual(len(rows_before), 1)
            self.assertEqual(rows_before[0]["status"], "PENDING_HUMAN_REVIEW")
            self.assertEqual(rows_before[0]["thread_id"], "thread-overcharge-1")

            resumed_state = graph_pipeline.resume_human_review(
                thread_id="thread-overcharge-1",
                decision="HUMAN_REJECTED",
                reviewer_note="Rejected overcharge per MSA",
                db_path=self.db_path,
                checkpointer=self.saver,
            )

        self.assertEqual(
            resumed_state["trace_steps"],
            [
                "intake_extract",
                "contract_research",
                "deterministic_audit",
                "dispute_drafter",
                "human_review_gate",
            ],
        )
        self.assertEqual(resumed_state["audit_result"]["audit_status"], "HUMAN_REJECTED")
        rows_after = db.get_all_audit_records(db_path=self.db_path)
        self.assertEqual(len(rows_after), 1)
        self.assertEqual(rows_after[0]["status"], "HUMAN_REJECTED")
        self.assertEqual(rows_after[0]["reviewer_note"], "Rejected overcharge per MSA")

    def test_high_value_invoice_skips_dispute_drafter_and_file_bytes_not_in_state(self) -> None:
        high_val = InvoiceExtraction(
            vendor_name="Precision Data Systems",
            invoice_number="INV-LG-3",
            currency="USD",
            line_items=[LineItem(description="Audit", quantity=1, unit_price=1500.0, line_total=1500.0)],
            subtotal=1500.0,
            tax=0.0,
            total=1500.0,
            has_suspicious_instructions=False,
        )
        with (
            patch.dict(os.environ, {"DATABASE_URL": ""}, clear=False),
            patch("graph_pipeline.extract_invoice_from_bytes", return_value=high_val),
        ):
            paused_state = graph_pipeline.run_triage_graph(
                file_bytes=b"%PDF-1.4 fake bytes",
                file_name="receipt.pdf",
                file_mime="application/pdf",
                db_path=self.db_path,
                thread_id="thread-highval-1",
                checkpointer=self.saver,
            )

        self.assertEqual(paused_state["trace_steps"], ["intake_extract", "deterministic_audit"])
        self.assertIn("__interrupt__", paused_state)
        self.assertIsNone(paused_state["dispute_draft"])
        self.assertNotIn("file_bytes", paused_state)
        self.assertEqual(paused_state["raw_text"], "")


if __name__ == "__main__":
    unittest.main()

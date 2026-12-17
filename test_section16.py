"""Offline unit tests for Section 16 Persistent Credit Ledger & Billing Export."""

import csv
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langgraph.checkpoint.memory import InMemorySaver

import db
import graph_pipeline
import mcp_server
from extractor import InvoiceExtraction, LineItem


class TestSection16CreditLedgerAndBilling(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "test_section16.db"
        self.saver = InMemorySaver()

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_trial_grant_is_25_and_idempotent(self) -> None:
        with patch.dict(os.environ, {"DATABASE_URL": ""}, clear=False):
            b1 = db.ensure_org_credits("org_trial", db_path=self.db_path)
            b2 = db.ensure_org_credits("org_trial", db_path=self.db_path)
            ledger = db.get_credit_ledger("org_trial", db_path=self.db_path)

        self.assertEqual(b1, 25)
        self.assertEqual(b2, 25)
        self.assertEqual(len(ledger), 1)
        self.assertEqual(ledger[0]["reason"], "TRIAL_GRANT")
        self.assertEqual(ledger[0]["delta"], 25)

    def test_auto_approve_debit_and_idempotent_replay(self) -> None:
        clean = InvoiceExtraction(
            vendor_name="Credit Vendor",
            invoice_number="INV-CR-1",
            currency="USD",
            line_items=[LineItem(description="Plan", quantity=1, unit_price=100.0, line_total=100.0)],
            subtotal=100.0,
            tax=0.0,
            total=100.0,
            has_suspicious_instructions=False,
        )
        with (
            patch.dict(os.environ, {"DATABASE_URL": ""}, clear=False),
            patch("graph_pipeline.extract_invoice", return_value=clean),
        ):
            state = graph_pipeline.run_triage_graph(
                raw_text="clean invoice",
                org_id="org_auto",
                db_path=self.db_path,
                checkpointer=self.saver,
            )
            audit_id = int(state["audit_id"])
            bal_after = db.get_credit_balance("org_auto", db_path=self.db_path)
            replay = db.charge_verified_invoice_credit(
                "org_auto", audit_id, reason="VERIFIED_INVOICE", db_path=self.db_path
            )
            bal_after_replay = db.get_credit_balance("org_auto", db_path=self.db_path)

        self.assertEqual(bal_after, 24)
        self.assertFalse(replay["charged"])
        self.assertTrue(replay["duplicate"])
        self.assertEqual(bal_after_replay, 24)

    def test_human_rejected_zero_credits_and_human_approved_one_credit(self) -> None:
        high_val_1 = InvoiceExtraction(
            vendor_name="HV Vendor",
            invoice_number="INV-HV-1",
            currency="USD",
            line_items=[LineItem(description="Audit", quantity=1, unit_price=1500.0, line_total=1500.0)],
            subtotal=1500.0,
            tax=0.0,
            total=1500.0,
            has_suspicious_instructions=False,
        )
        high_val_2 = InvoiceExtraction(
            vendor_name="HV Vendor",
            invoice_number="INV-HV-2",
            currency="USD",
            line_items=[LineItem(description="Audit", quantity=1, unit_price=1500.0, line_total=1500.0)],
            subtotal=1500.0,
            tax=0.0,
            total=1500.0,
            has_suspicious_instructions=False,
        )
        with (
            patch.dict(os.environ, {"DATABASE_URL": ""}, clear=False),
            patch("graph_pipeline.extract_invoice", side_effect=[high_val_1, high_val_2]),
        ):
            graph_pipeline.run_triage_graph(
                raw_text="hv1",
                org_id="org_hitl",
                db_path=self.db_path,
                thread_id="t-rej",
                checkpointer=self.saver,
            )
            graph_pipeline.run_triage_graph(
                raw_text="hv2",
                org_id="org_hitl",
                db_path=self.db_path,
                thread_id="t-app",
                checkpointer=self.saver,
            )
            # While pending, balance is still 25
            self.assertEqual(db.get_credit_balance("org_hitl", db_path=self.db_path), 25)

            graph_pipeline.resume_human_review(
                "t-rej", "HUMAN_REJECTED", "Bad", org_id="org_hitl", db_path=self.db_path, checkpointer=self.saver
            )
            self.assertEqual(db.get_credit_balance("org_hitl", db_path=self.db_path), 25)

            graph_pipeline.resume_human_review(
                "t-app", "HUMAN_APPROVED", "Good", org_id="org_hitl", db_path=self.db_path, checkpointer=self.saver
            )
            self.assertEqual(db.get_credit_balance("org_hitl", db_path=self.db_path), 24)

    def test_zero_balance_blocks_before_gemini_extraction(self) -> None:
        with patch.dict(os.environ, {"DATABASE_URL": ""}, clear=False):
            db.ensure_org_credits("org_empty", db_path=self.db_path)
            with db.open_connection(self.db_path) as conn:
                conn.execute("UPDATE org_credits SET balance = 0 WHERE org_id = 'org_empty'")

            with patch("graph_pipeline.extract_invoice") as mock_extract:
                res = graph_pipeline.run_triage_graph(
                    raw_text="should not extract",
                    org_id="org_empty",
                    db_path=self.db_path,
                    checkpointer=self.saver,
                )
            mock_extract.assert_not_called()
            self.assertTrue(res.get("credit_exhausted"))
            self.assertEqual(res["audit_result"]["audit_status"], "OUT_OF_CREDITS")

    def test_org_isolation_mcp_and_billing_csv(self) -> None:
        with (
            patch.dict(os.environ, {"DATABASE_URL": ""}, clear=False),
            patch.object(mcp_server, "DEFAULT_DB_PATH", self.db_path),
        ):
            a_id = db.log_audit_record(
                vendor_name="Vendor A",
                invoice_number="INV-A1",
                total=200.0,
                currency="USD",
                extracted_json="{}",
                deterministic_reasons=["OK"],
                latency_ms=10.0,
                status="PENDING_HUMAN_REVIEW",
                estimated_cost_usd=0.001,
                org_id="org_a",
                db_path=self.db_path,
            )
            db.ensure_org_credits("org_b", db_path=self.db_path)

            res = mcp_server.review_invoice_decision(
                a_id, "HUMAN_APPROVED", "MCP Approved", human_confirmed=True, org_id="org_a"
            )
            self.assertTrue(res["updated"])
            self.assertEqual(mcp_server.get_org_credit_balance("org_a")["balance"], 24)
            self.assertEqual(mcp_server.get_org_credit_balance("org_b")["balance"], 25)

            csv_text = db.build_billing_statement_csv("org_a", db_path=self.db_path).decode("utf-8")
            rows = list(csv.DictReader(io.StringIO(csv_text)))
            self.assertEqual(
                list(rows[0].keys()),
                [
                    "ledger_id",
                    "org_id",
                    "audit_id",
                    "invoice_number",
                    "vendor_name",
                    "final_status",
                    "reason",
                    "delta",
                    "balance_after",
                    "unit_price_usd",
                    "estimated_llm_cost_usd",
                    "gross_margin_usd",
                    "created_at",
                ],
            )
            self.assertTrue(all(r["org_id"] == "org_a" for r in rows))
            debit_row = next(r for r in rows if r["delta"] == "-1")
            self.assertEqual(debit_row["invoice_number"], "INV-A1")
            self.assertEqual(float(debit_row["gross_margin_usd"]), 0.049)


if __name__ == "__main__":
    unittest.main()

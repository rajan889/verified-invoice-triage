"""Offline unit tests for Section 15 Multi-Tenant Organization Isolation & Workspace Auth."""

import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langgraph.checkpoint.memory import InMemorySaver

import db
import graph_pipeline
import mcp_server
import rag_store
from extractor import InvoiceExtraction, LineItem


class TestSection15MultiTenantIsolation(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "test_section15.db"
        self.saver = InMemorySaver()

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_workspace_id_sanitization(self) -> None:
        self.assertEqual(db.normalize_org_id(None), "default_org")
        self.assertEqual(db.normalize_org_id("   "), "default_org")
        self.assertEqual(db.normalize_org_id("Acme-Corp_01!@# "), "acme-corp_01")
        self.assertEqual(db.normalize_org_id("!!!"), "default_org")

    def test_non_destructive_legacy_org_id_migration(self) -> None:
        conn = sqlite3.connect(str(self.db_path))
        try:
            conn.execute(
                """
                CREATE TABLE audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    vendor_name TEXT,
                    invoice_number TEXT,
                    total REAL,
                    currency TEXT,
                    extracted_json TEXT NOT NULL,
                    deterministic_reasons TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    status TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                INSERT INTO audit_log (
                    timestamp, vendor_name, invoice_number, total, currency,
                    extracted_json, deterministic_reasons, latency_ms, status
                )
                VALUES ('2026-12-01T00:00:00Z', 'Legacy Vendor', 'INV-OLD', 100.0, 'USD', '{}', '["OK"]', 10.0, 'AUTO_APPROVE')
                """
            )
            conn.execute(
                """
                CREATE TABLE contract_chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    vendor_name TEXT NOT NULL,
                    contract_id TEXT NOT NULL,
                    clause_id TEXT NOT NULL,
                    chunk_text TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                INSERT INTO contract_chunks (
                    vendor_name, contract_id, clause_id, chunk_text, embedding_json, created_at
                )
                VALUES ('LEGACY VENDOR', 'MSA-OLD', 'CL-01', 'Rate $100.00', '[1.0]', '2026-12-01T00:00:00Z')
                """
            )
            conn.commit()
        finally:
            conn.close()

        with patch.dict(os.environ, {"DATABASE_URL": ""}, clear=False):
            db.init_db(self.db_path)
            rag_store.init_contract_store(self.db_path)

            audit_rows = db.get_all_audit_records(org_id="default_org", db_path=self.db_path)
            chunk_rows = rag_store.list_contract_chunks(org_id="default_org", db_path=self.db_path)

        self.assertEqual(len(audit_rows), 1)
        self.assertEqual(audit_rows[0]["org_id"], "default_org")
        self.assertEqual(audit_rows[0]["invoice_number"], "INV-OLD")
        self.assertEqual(len(chunk_rows), 1)
        self.assertEqual(chunk_rows[0]["org_id"], "default_org")
        self.assertEqual(chunk_rows[0]["contract_id"], "MSA-OLD")

    def test_strict_db_and_duplicate_isolation_across_orgs(self) -> None:
        with patch.dict(os.environ, {"DATABASE_URL": ""}, clear=False):
            id_a = db.log_audit_record(
                vendor_name="Shared Vendor",
                invoice_number="INV-100",
                total=500.0,
                currency="USD",
                extracted_json="{}",
                deterministic_reasons=["Flagged"],
                latency_ms=20.0,
                status="PENDING_HUMAN_REVIEW",
                org_id="org_a",
                db_path=self.db_path,
            )
            # Same vendor + invoice_number in org_b must NOT trigger duplicate from org_a
            dup_in_b = db.find_duplicate(
                vendor_name="Shared Vendor",
                invoice_number="INV-100",
                total=500.0,
                org_id="org_b",
                db_path=self.db_path,
            )
            self.assertIsNone(dup_in_b)

            id_b = db.log_audit_record(
                vendor_name="Shared Vendor",
                invoice_number="INV-100",
                total=500.0,
                currency="USD",
                extracted_json="{}",
                deterministic_reasons=["OK"],
                latency_ms=15.0,
                status="AUTO_APPROVE",
                org_id="org_b",
                db_path=self.db_path,
            )

            self.assertEqual([r["id"] for r in db.get_all_audit_records("org_a", self.db_path)], [id_a])
            self.assertEqual([r["id"] for r in db.get_all_audit_records("org_b", self.db_path)], [id_b])
            self.assertEqual([r["id"] for r in db.get_pending_reviews("org_b", self.db_path)], [])
            self.assertIsNone(db.get_audit_record_by_id(id_a, org_id="org_b", db_path=self.db_path))

            with self.assertRaises(ValueError):
                db.record_human_decision(id_a, "approve", "Unauthorized", org_id="org_b", db_path=self.db_path)

    def test_strict_contract_rag_isolation_across_orgs(self) -> None:
        with (
            patch.dict(os.environ, {"DATABASE_URL": ""}, clear=False),
            patch("rag_store.generate_embedding", side_effect=rag_store._fallback_embedding),
        ):
            rag_store.seed_sample_contracts(org_id="org_a", db_path=self.db_path)
            self.assertTrue(
                rag_store.has_vendor_contract("SUMMIT OFFICE SUPPLIES LTD", org_id="org_a", db_path=self.db_path)
            )
            self.assertFalse(
                rag_store.has_vendor_contract("SUMMIT OFFICE SUPPLIES LTD", org_id="org_b", db_path=self.db_path)
            )
            self.assertEqual(
                rag_store.retrieve_contract_clauses(
                    "SUMMIT OFFICE SUPPLIES LTD", "Desk Lamp", org_id="org_b", db_path=self.db_path
                ),
                [],
            )

    def test_graph_pipeline_and_mcp_org_scoping(self) -> None:
        inv = InvoiceExtraction(
            vendor_name="Tenant Vendor",
            invoice_number="INV-T1",
            currency="USD",
            line_items=[LineItem(description="Service", quantity=1, unit_price=1500.0, line_total=1500.0)],
            subtotal=1500.0,
            tax=0.0,
            total=1500.0,
            has_suspicious_instructions=False,
        )
        with (
            patch.dict(os.environ, {"DATABASE_URL": ""}, clear=False),
            patch("graph_pipeline.extract_invoice", return_value=inv),
            patch.object(mcp_server, "DEFAULT_DB_PATH", self.db_path),
        ):
            state = graph_pipeline.run_triage_graph(
                raw_text="tenant invoice",
                org_id="org_alpha",
                db_path=self.db_path,
                thread_id="thread-alpha-1",
                checkpointer=self.saver,
            )
            audit_id = int(state["audit_id"])

            self.assertEqual(len(mcp_server.list_pending_invoices(org_id="org_alpha")), 1)
            self.assertEqual(mcp_server.list_pending_invoices(org_id="org_beta"), [])
            self.assertEqual(mcp_server.get_audit_kpis(org_id="org_beta")["total_processed"], 0)

            denied = mcp_server.review_invoice_decision(
                audit_id, "HUMAN_APPROVED", "Cross-org", human_confirmed=True, org_id="org_beta"
            )
            self.assertFalse(denied["updated"])

            allowed = mcp_server.review_invoice_decision(
                audit_id, "HUMAN_APPROVED", "Approved in alpha", human_confirmed=True, org_id="org_alpha"
            )
            self.assertTrue(allowed["updated"])
            self.assertEqual(mcp_server.get_audit_kpis(org_id="org_alpha")["total_approved_amount"], 1500.0)


if __name__ == "__main__":
    unittest.main()

"""Offline unit tests for Section 10 Contract-Aware RAG & Rate Verification."""

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from extractor import InvoiceExtraction, LineItem
from main import triage_invoice
from rag_store import (
    _fallback_embedding,
    has_vendor_contract,
    ingest_contract,
    retrieve_contract_clauses,
    seed_sample_contracts,
)
from verifier import verify_contract_clauses


class TestSection10ContractRag(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "test_rag.db"

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_contract_chunks_schema_and_ingestion(self) -> None:
        with patch("rag_store.generate_embedding", side_effect=_fallback_embedding):
            count = ingest_contract(
                "  summit office supplies ltd ",
                "MSA-2026-SUMMIT",
                "CL-01: Ergonomic Desk Lamp — approved unit rate $45.00 per unit.\n"
                "CL-02: Wireless Keyboard — approved unit rate $50.00 per unit.",
                db_path=self.db_path,
            )
        self.assertEqual(count, 2)
        self.assertTrue(has_vendor_contract("SUMMIT OFFICE SUPPLIES LTD", db_path=self.db_path))

    def test_strict_vendor_isolation(self) -> None:
        with patch("rag_store.generate_embedding", side_effect=_fallback_embedding):
            ingest_contract(
                "Vendor Alpha",
                "MSA-ALPHA",
                "CL-01: Cloud Compute — approved unit rate $100.00 per unit.",
                db_path=self.db_path,
            )
            ingest_contract(
                "Vendor Beta",
                "MSA-BETA",
                "CL-01: Office Paper — approved unit rate $30.00 per unit.",
                db_path=self.db_path,
            )
            alpha_results = retrieve_contract_clauses(
                "Vendor Alpha", "Office Paper", top_k=3, db_path=self.db_path
            )
            unknown_results = retrieve_contract_clauses(
                "Vendor Gamma", "Cloud Compute", top_k=3, db_path=self.db_path
            )

        self.assertEqual(len(alpha_results), 1)
        self.assertEqual(alpha_results[0]["contract_id"], "MSA-ALPHA")
        self.assertEqual(unknown_results, [])

    def test_hybrid_retrieval_returns_top_3_ordered(self) -> None:
        with patch("rag_store.generate_embedding", side_effect=_fallback_embedding):
            ingest_contract(
                "Acme Cloud Services",
                "MSA-2026-ACME",
                "\n".join(
                    [
                        "CL-01: Cloud Compute — approved unit rate $200.00 per unit.",
                        "CL-02: Cloud Backup Storage — approved unit rate $120.00 per unit.",
                        "CL-03: Synthetic API Support — approved unit rate $150.00 per unit.",
                        "CL-04: Dedicated Firewall — approved unit rate $300.00 per unit.",
                    ]
                ),
                db_path=self.db_path,
            )
            results = retrieve_contract_clauses(
                "acme cloud services", "Cloud Backup Storage", top_k=3, db_path=self.db_path
            )
        self.assertEqual(len(results), 3)
        self.assertEqual(results[0]["clause_id"], "CL-02")

    def test_rate_overcharge_flagged_with_citation(self) -> None:
        invoice = InvoiceExtraction(
            vendor_name="SUMMIT OFFICE SUPPLIES LTD",
            invoice_number="INV-401",
            currency="USD",
            line_items=[
                LineItem(description="Ergonomic Desk Lamp", quantity=2, unit_price=60.0, line_total=120.0)
            ],
            subtotal=120.0,
            tax=0.0,
            total=120.0,
            has_suspicious_instructions=False,
        )
        clauses = [
            [
                {
                    "contract_id": "MSA-2026-SUMMIT",
                    "clause_id": "CL-01",
                    "chunk_text": "Ergonomic Desk Lamp — approved unit rate $45.00 per unit.",
                    "score": 0.95,
                }
            ]
        ]
        flags, cited = verify_contract_clauses(invoice, clauses)
        self.assertEqual(len(flags), 1)
        self.assertIn("[MSA-2026-SUMMIT / CL-01]", flags[0])
        self.assertEqual(cited[0]["clause_id"], "CL-01")

    def test_uncovered_service_flagged_with_citation(self) -> None:
        invoice = InvoiceExtraction(
            vendor_name="SUMMIT OFFICE SUPPLIES LTD",
            invoice_number="INV-402",
            currency="USD",
            line_items=[
                LineItem(description="Executive Massage Chair", quantity=1, unit_price=400.0, line_total=400.0)
            ],
            subtotal=400.0,
            tax=0.0,
            total=400.0,
            has_suspicious_instructions=False,
        )
        clauses = [
            [
                {
                    "contract_id": "MSA-2026-SUMMIT",
                    "clause_id": "CL-01",
                    "chunk_text": "Ergonomic Desk Lamp — approved unit rate $45.00 per unit.",
                    "score": 0.2,
                }
            ]
        ]
        flags, _ = verify_contract_clauses(invoice, clauses)
        self.assertEqual(len(flags), 1)
        self.assertIn("lacks approved contract coverage", flags[0])
        self.assertIn("[MSA-2026-SUMMIT / CL-01]", flags[0])

    def test_compliant_contracted_invoice_auto_approves_with_citations(self) -> None:
        with patch("rag_store.generate_embedding", side_effect=_fallback_embedding):
            seed_sample_contracts(db_path=self.db_path)
            sample = InvoiceExtraction(
                vendor_name="SUMMIT OFFICE SUPPLIES LTD",
                invoice_number="INV-2026-401",
                currency="USD",
                line_items=[
                    LineItem(description="Ergonomic Desk Lamp", quantity=2, unit_price=45.0, line_total=90.0),
                    LineItem(description="Wireless Keyboard", quantity=3, unit_price=50.0, line_total=150.0),
                ],
                subtotal=240.0,
                tax=19.2,
                total=259.2,
                has_suspicious_instructions=False,
            )
            with patch("main.extract_invoice", return_value=sample):
                _, res, _, record_id = triage_invoice("raw", db_path=self.db_path)

        self.assertEqual(res.decision, "AUTO_APPROVE")
        self.assertEqual(len(res.cited_clauses), 2)

        conn = sqlite3.connect(str(self.db_path))
        try:
            conn.row_factory = sqlite3.Row
            row = conn.execute("SELECT status, cited_clauses FROM audit_log WHERE id = ?", (record_id,)).fetchone()
        finally:
            conn.close()
        self.assertEqual(row["status"], "AUTO_APPROVE")
        self.assertEqual(len(json.loads(row["cited_clauses"])), 2)

    def test_overcharge_in_triage_routes_to_pending_human_review(self) -> None:
        with patch("rag_store.generate_embedding", side_effect=_fallback_embedding):
            seed_sample_contracts(db_path=self.db_path)
            overcharged = InvoiceExtraction(
                vendor_name="SUMMIT OFFICE SUPPLIES LTD",
                invoice_number="INV-2026-499",
                currency="USD",
                line_items=[
                    LineItem(description="Ergonomic Desk Lamp", quantity=2, unit_price=75.0, line_total=150.0),
                ],
                subtotal=150.0,
                tax=0.0,
                total=150.0,
                has_suspicious_instructions=False,
            )
            with patch("main.extract_invoice", return_value=overcharged):
                _, res, _, record_id = triage_invoice("raw", db_path=self.db_path)

        self.assertEqual(res.decision, "NEEDS_HUMAN_REVIEW")
        self.assertTrue(any("[MSA-2026-SUMMIT / CL-01]" in r for r in res.reasons))

        conn = sqlite3.connect(str(self.db_path))
        try:
            conn.row_factory = sqlite3.Row
            row = conn.execute("SELECT status FROM audit_log WHERE id = ?", (record_id,)).fetchone()
        finally:
            conn.close()
        self.assertEqual(row["status"], "PENDING_HUMAN_REVIEW")

    def test_no_contract_vendor_preserves_day1_behavior(self) -> None:
        with patch("rag_store.generate_embedding", side_effect=_fallback_embedding):
            sample = InvoiceExtraction(
                vendor_name="Uncontracted Vendor Co",
                invoice_number="INV-777",
                currency="USD",
                line_items=[LineItem(description="Custom Service", quantity=1, unit_price=300.0, line_total=300.0)],
                subtotal=300.0,
                tax=0.0,
                total=300.0,
                has_suspicious_instructions=False,
            )
            with patch("main.extract_invoice", return_value=sample):
                _, res, _, _ = triage_invoice("raw", db_path=self.db_path)
        self.assertEqual(res.decision, "AUTO_APPROVE")
        self.assertEqual(res.cited_clauses, [])


if __name__ == "__main__":
    unittest.main()

"""Offline unit tests for Section 11 dual-mode Postgres/SQLite layer and MCP server."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import db
import mcp_server
import rag_store


class TestSection11DualModeAndMcp(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "test_section11.db"

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_sqlite_fallback_when_database_url_unset_or_custom_path(self) -> None:
        with patch.dict(os.environ, {"DATABASE_URL": ""}, clear=False):
            self.assertFalse(db.is_postgres_mode(db.DEFAULT_DB_PATH))
            self.assertEqual(db.get_storage_backend(db.DEFAULT_DB_PATH), "SQLite (Local)")
            self.assertEqual(db.sql_placeholder(db.DEFAULT_DB_PATH), "?")

        with patch.dict(
            os.environ,
            {"DATABASE_URL": "postgresql://user:pass@localhost:5432/postgres"},
            clear=False,
        ):
            self.assertFalse(db.is_postgres_mode(self.db_path))
            self.assertEqual(db.get_storage_backend(self.db_path), "SQLite (Local)")
            self.assertTrue(db.is_postgres_mode(db.DEFAULT_DB_PATH))
            self.assertEqual(
                db.get_storage_backend(db.DEFAULT_DB_PATH), "PostgreSQL (Supabase)"
            )

    def test_postgres_url_normalization_and_mocked_queries(self) -> None:
        mock_cursor = MagicMock()
        mock_cursor.fetchone.return_value = {"id": 42}
        mock_conn = MagicMock()
        mock_conn.execute.return_value = mock_cursor

        with (
            patch.dict(
                os.environ,
                {"DATABASE_URL": "postgres://user:pass@pooler.example:6543/postgres"},
                clear=False,
            ),
            patch("psycopg.connect", return_value=mock_conn) as mock_connect,
        ):
            self.assertEqual(
                db._get_database_url(),
                "postgresql://user:pass@pooler.example:6543/postgres",
            )
            row_id = db.log_audit_record(
                vendor_name="Cloud Vendor",
                invoice_number="INV-PG-1",
                total=250.0,
                currency="USD",
                extracted_json="{}",
                deterministic_reasons=["OK"],
                latency_ms=12.5,
                status="AUTO_APPROVE",
                db_path=db.DEFAULT_DB_PATH,
            )
            rag_store.init_contract_store(db_path=db.DEFAULT_DB_PATH)

        self.assertEqual(row_id, 42)
        self.assertTrue(mock_connect.called)
        executed_sql = [call.args[0] for call in mock_conn.execute.call_args_list]
        self.assertTrue(any("SERIAL PRIMARY KEY" in sql for sql in executed_sql))
        self.assertTrue(any("RETURNING id" in sql and "%s" in sql for sql in executed_sql))
        self.assertTrue(mock_conn.close.called)

    def test_mcp_tools_read_and_controlled_write(self) -> None:
        with patch.dict(os.environ, {"DATABASE_URL": ""}, clear=False):
            id_auto = db.log_audit_record(
                vendor_name="Auto Vendor",
                invoice_number="INV-1",
                total=300.0,
                currency="USD",
                extracted_json="{}",
                deterministic_reasons=["OK"],
                latency_ms=10.0,
                status="AUTO_APPROVE",
                db_path=self.db_path,
            )
            id_pending = db.log_audit_record(
                vendor_name="Pending Vendor",
                invoice_number="INV-2",
                total=1500.0,
                currency="USD",
                extracted_json="{}",
                deterministic_reasons=["Exceeds 1000.00 limit."],
                latency_ms=15.0,
                status="PENDING_HUMAN_REVIEW",
                db_path=self.db_path,
            )
            with patch("rag_store.generate_embedding", side_effect=rag_store._fallback_embedding):
                rag_store.ingest_contract(
                    "Pending Vendor",
                    "MSA-PV-1",
                    "CL-01: Security Audit — approved unit rate $1500.00 per unit.",
                    db_path=self.db_path,
                )
                rag_store.ingest_contract(
                    "Other Vendor",
                    "MSA-OTHER-1",
                    "CL-01: Security Audit — approved unit rate $9999.00 per unit.",
                    db_path=self.db_path,
                )

            with (
                patch.object(mcp_server, "DEFAULT_DB_PATH", self.db_path),
                patch("rag_store.generate_embedding", side_effect=rag_store._fallback_embedding),
            ):
                pending = mcp_server.list_pending_invoices()
                self.assertEqual([p["id"] for p in pending], [id_pending])

                kpis = mcp_server.get_audit_kpis()
                self.assertEqual(kpis["total_processed"], 2)
                self.assertEqual(kpis["total_approved_amount"], 300.0)
                self.assertEqual(kpis["status_breakdown"]["PENDING_HUMAN_REVIEW"], 1)

                clauses = mcp_server.search_vendor_contracts("Pending Vendor", "Security Audit")
                self.assertEqual(len(clauses), 1)
                self.assertEqual(clauses[0]["contract_id"], "MSA-PV-1")

                # Safety guard: reject without human_confirmed=True
                blocked = mcp_server.review_invoice_decision(
                    id_pending, "HUMAN_APPROVED", "Looks good", human_confirmed=False
                )
                self.assertFalse(blocked["updated"])

                # Safety guard: reject invalid decision string
                invalid = mcp_server.review_invoice_decision(
                    id_pending, "AUTO_APPROVE", "Nope", human_confirmed=True
                )
                self.assertFalse(invalid["updated"])

                # Valid controlled write
                ok = mcp_server.review_invoice_decision(
                    id_pending, "HUMAN_APPROVED", "Approved by CFO", human_confirmed=True
                )
                self.assertTrue(ok["updated"])
                self.assertEqual(ok["status"], "HUMAN_APPROVED")

                kpis_after = mcp_server.get_audit_kpis()
                self.assertEqual(kpis_after["total_approved_amount"], 1800.0)
                self.assertEqual(mcp_server.list_pending_invoices(), [])
                self.assertIsNotNone(db.get_audit_record_by_id(id_auto, db_path=self.db_path))


if __name__ == "__main__":
    unittest.main()

"""Offline unit tests for Section 19: Contract Clause Upsert Idempotency & Uploader Reset."""

import json
import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import app
import db
import rag_store


class TestSection19ContractUpsertAndReset(unittest.TestCase):
    """Offline tests for contract_chunks uniqueness, upsert idempotency, and Tab 4 reset."""

    def setUp(self) -> None:
        self._env_patch = patch.dict(os.environ, {"DATABASE_URL": "", "GEMINI_API_KEY": ""})
        self._env_patch.start()
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test_section19.db"
        db.init_db(self.db_path)
        rag_store.init_contract_store(self.db_path)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()
        self._env_patch.stop()

    def test_resaving_same_clause_updates_in_place_without_duplicates(self) -> None:
        with patch("rag_store.generate_embedding", side_effect=rag_store._fallback_embedding):
            first_count = rag_store.ingest_contract(
                vendor_name="Apex Cloud",
                contract_id="MSA-01",
                contract_text="CL-01: Cloud Compute — approved unit rate $200.00 per unit.",
                org_id="org_alpha",
                db_path=self.db_path,
            )
            second_count = rag_store.ingest_contract(
                vendor_name="Apex Cloud",
                contract_id="  MSA-01 ",
                contract_text="cl-01: Cloud Compute — approved unit rate $215.00 per unit.",
                org_id="ORG_ALPHA",
                db_path=self.db_path,
            )

        self.assertEqual(first_count, 1)
        self.assertEqual(second_count, 1)
        rows = rag_store.list_contract_chunks(org_id="org_alpha", db_path=self.db_path)
        self.assertEqual(len(rows), 1)
        self.assertIn("$215.00", rows[0]["chunk_text"])
        with closing(sqlite3.connect(str(self.db_path))) as conn:
            emb_raw = conn.execute(
                "SELECT embedding_json FROM contract_chunks WHERE org_id = 'org_alpha'"
            ).fetchone()[0]
        self.assertEqual(
            json.loads(emb_raw),
            rag_store._fallback_embedding("Cloud Compute — approved unit rate $215.00 per unit."),
        )

    def test_in_batch_duplicate_clause_ids_keep_last_occurrence(self) -> None:
        contract_text = "\n".join(
            [
                "CL-01: Desk Lamp — approved unit rate $40.00 per unit.",
                "cl-01: Desk Lamp — approved unit rate $45.00 per unit.",
                "CL-02: Wireless Keyboard — approved unit rate $50.00 per unit.",
            ]
        )
        with patch("rag_store.generate_embedding", side_effect=rag_store._fallback_embedding):
            upserted = rag_store.ingest_contract(
                vendor_name="Summit Office",
                contract_id="MSA-2026-SUMMIT",
                contract_text=contract_text,
                org_id="default_org",
                db_path=self.db_path,
            )

        self.assertEqual(upserted, 2)
        rows = rag_store.list_contract_chunks(org_id="default_org", db_path=self.db_path)
        self.assertEqual(len(rows), 2)
        cl_01 = next(r for r in rows if r["clause_id"] == "CL-01")
        self.assertIn("$45.00", cl_01["chunk_text"])

    def test_different_orgs_store_same_contract_and_clause_ids_independently(self) -> None:
        with patch("rag_store.generate_embedding", side_effect=rag_store._fallback_embedding):
            rag_store.ingest_contract(
                vendor_name="Apex Cloud",
                contract_id="MSA-01",
                contract_text="CL-01: Compute — approved unit rate $180.00 per unit.",
                org_id="org_a",
                db_path=self.db_path,
            )
            rag_store.ingest_contract(
                vendor_name="Apex Cloud",
                contract_id="MSA-01",
                contract_text="CL-01: Compute — approved unit rate $250.00 per unit.",
                org_id="org_b",
                db_path=self.db_path,
            )

        rows_a = rag_store.list_contract_chunks(org_id="org_a", db_path=self.db_path)
        rows_b = rag_store.list_contract_chunks(org_id="org_b", db_path=self.db_path)
        self.assertEqual(len(rows_a), 1)
        self.assertEqual(len(rows_b), 1)
        self.assertIn("$180.00", rows_a[0]["chunk_text"])
        self.assertIn("$250.00", rows_b[0]["chunk_text"])

    def test_legacy_sqlite_duplicates_migrate_cleanly_keeping_newest_row(self) -> None:
        legacy_db = Path(self.temp_dir.name) / "legacy_contract.db"
        with closing(sqlite3.connect(str(legacy_db))) as conn:
            conn.execute(
                """
                CREATE TABLE contract_chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    vendor_name TEXT NOT NULL,
                    contract_id TEXT NOT NULL,
                    clause_id TEXT NOT NULL,
                    chunk_text TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    org_id TEXT DEFAULT 'default_org'
                )
                """
            )
            conn.execute(
                """
                INSERT INTO contract_chunks
                    (vendor_name, contract_id, clause_id, chunk_text, embedding_json, created_at, org_id)
                VALUES
                    ('APEX', 'MSA-01', 'CL-01', 'Old rate $100.00', '[]', '2026-01-01T00:00:00+00:00', 'default_org'),
                    ('APEX', 'MSA-01', 'CL-01', 'New rate $150.00', '[]', '2026-02-01T00:00:00+00:00', 'default_org')
                """
            )
            conn.commit()

        rag_store.init_contract_store(legacy_db)
        rows = rag_store.list_contract_chunks(org_id="default_org", db_path=legacy_db)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["chunk_text"], "New rate $150.00")

        with self.assertRaises(sqlite3.IntegrityError):
            with closing(sqlite3.connect(str(legacy_db))) as conn:
                conn.execute(
                    """
                    INSERT INTO contract_chunks
                        (vendor_name, contract_id, clause_id, chunk_text, embedding_json, created_at, org_id)
                    VALUES ('APEX', 'MSA-01', 'CL-01', 'Dup', '[]', '2026-03-01T00:00:00+00:00', 'default_org')
                    """
                )
                conn.commit()

    def test_uploader_key_changes_across_org_switch_and_post_save_reset(self) -> None:
        session_state: dict = {}
        key_a0 = app.get_contract_uploader_key(session_state, "Org_Alpha")
        key_b0 = app.get_contract_uploader_key(session_state, "Org_Beta")
        self.assertEqual(key_a0, "contract_upload_org_alpha_0")
        self.assertEqual(key_b0, "contract_upload_org_beta_0")
        self.assertNotEqual(key_a0, key_b0)

        app.bump_contract_uploader_nonce(session_state, "org_alpha")
        key_a1 = app.get_contract_uploader_key(session_state, "org_alpha")
        self.assertEqual(key_a1, "contract_upload_org_alpha_1")
        self.assertEqual(app.get_contract_uploader_key(session_state, "org_beta"), key_b0)


if __name__ == "__main__":
    unittest.main()

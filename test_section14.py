"""Offline unit tests for Section 14 AI FinOps, Complexity Routing, and Node Tracing."""

import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from langgraph.checkpoint.memory import InMemorySaver

import app
import db
import extractor
import graph_pipeline


class TestSection14FinOpsAndRouting(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "test_section14.db"
        self.saver = InMemorySaver()

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_complexity_model_routing(self) -> None:
        short_models = extractor.select_models_for_input("text", 400)
        self.assertEqual(short_models[0], "gemini-3.5-flash-lite")

        boundary_models = extractor.select_models_for_input("text", 1500)
        self.assertEqual(boundary_models[0], "gemini-3.5-flash-lite")

        long_models = extractor.select_models_for_input("text", 1501)
        self.assertEqual(long_models[0], "gemini-3.8-flash")

        file_models = extractor.select_models_for_input("file", 200)
        self.assertEqual(file_models[0], "gemini-3.8-flash")

    def test_usage_telemetry_and_cost_includes_thoughts_tokens(self) -> None:
        usage = SimpleNamespace(
            prompt_token_count=1000,
            candidates_token_count=200,
            thoughts_token_count=300,
            total_token_count=1500,
        )
        resp = SimpleNamespace(usage_metadata=usage)
        tel = extractor.extract_usage_telemetry(resp, "gemini-3.8-flash")
        self.assertEqual(tel["prompt_tokens"], 1000)
        self.assertEqual(tel["output_tokens"], 500)
        self.assertEqual(tel["total_tokens"], 1500)
        expected_cost = round(
            (1000 / 1_000_000) * 0.30 + (500 / 1_000_000) * 2.50, 8
        )
        self.assertEqual(tel["estimated_cost_usd"], expected_cost)

        missing_tel = extractor.extract_usage_telemetry(SimpleNamespace(), "gemini-3.5-flash-lite")
        self.assertEqual(missing_tel["prompt_tokens"], 0)
        self.assertEqual(missing_tel["output_tokens"], 0)
        self.assertEqual(missing_tel["total_tokens"], 0)
        self.assertEqual(missing_tel["estimated_cost_usd"], 0.0)

    def test_non_destructive_legacy_sqlite_migration(self) -> None:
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
                VALUES ('2026-12-01T00:00:00Z', 'Legacy Co', 'INV-OLD', 100.0, 'USD', '{}', '["OK"]', 50.0, 'AUTO_APPROVE')
                """
            )
            conn.commit()
        finally:
            conn.close()

        with patch.dict(os.environ, {"DATABASE_URL": ""}, clear=False):
            db.init_db(self.db_path)
            new_id = db.log_audit_record(
                vendor_name="Modern Co",
                invoice_number="INV-NEW",
                total=250.0,
                currency="USD",
                extracted_json="{}",
                deterministic_reasons=["OK"],
                latency_ms=120.0,
                status="AUTO_APPROVE",
                model_used="gemini-3.5-flash-lite",
                prompt_tokens=300,
                output_tokens=100,
                total_tokens=400,
                estimated_cost_usd=0.00007,
                node_timings={"intake_extract": 80.5, "deterministic_audit": 1.2},
                db_path=self.db_path,
            )
            rows = db.get_all_audit_records(db_path=self.db_path)

        self.assertEqual(len(rows), 2)
        legacy_row = next(r for r in rows if r["invoice_number"] == "INV-OLD")
        self.assertEqual(legacy_row["vendor_name"], "Legacy Co")
        modern_row = next(r for r in rows if r["id"] == new_id)
        self.assertEqual(modern_row["model_used"], "gemini-3.5-flash-lite")
        self.assertEqual(modern_row["total_tokens"], 400)
        self.assertEqual(json.loads(modern_row["node_timings_json"])["intake_extract"], 80.5)

    def test_graph_node_timings_and_finops_summary(self) -> None:
        clean = extractor.InvoiceExtraction(
            vendor_name="FinOps Vendor",
            invoice_number="INV-FIN-1",
            currency="USD",
            line_items=[extractor.LineItem(description="Plan", quantity=1, unit_price=100.0, line_total=100.0)],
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
                db_path=self.db_path,
                checkpointer=self.saver,
            )

        self.assertIn("intake_extract", state["node_timings"])
        self.assertIn("deterministic_audit", state["node_timings"])

        summary = app.compute_finops_summary(
            [
                {
                    "status": "AUTO_APPROVE",
                    "model_used": "gemini-3.5-flash-lite",
                    "total_tokens": 500,
                    "estimated_cost_usd": 0.0001,
                    "node_timings_json": json.dumps({"intake_extract": 100.0}),
                },
                {
                    "status": "HUMAN_APPROVED",
                    "model_used": "gemini-3.8-flash",
                    "total_tokens": 1500,
                    "estimated_cost_usd": 0.0005,
                    "node_timings_json": json.dumps({"intake_extract": 200.0}),
                },
            ]
        )
        self.assertEqual(summary["total_tokens"], 2000)
        self.assertEqual(summary["verified_units"], 2)
        self.assertEqual(summary["avg_cost_per_verified_usd"], 0.0003)
        self.assertEqual(summary["flash_lite_count"], 1)
        self.assertEqual(summary["flash_count"], 1)
        self.assertEqual(summary["avg_node_timings_ms"]["intake_extract"], 150.0)


if __name__ == "__main__":
    unittest.main()

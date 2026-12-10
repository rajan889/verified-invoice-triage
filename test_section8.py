"""Offline unit tests for Section 8 multimodal extraction and approved CSV export."""

import csv
import io
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from app import MAX_UPLOAD_BYTES, _run_triage_pipeline, build_approved_csv
from extractor import InvoiceExtraction, LineItem, extract_invoice_from_bytes


class TestSection8MultimodalAndCsv(unittest.TestCase):
    def test_max_upload_bytes_is_10mb(self) -> None:
        self.assertEqual(MAX_UPLOAD_BYTES, 10 * 1024 * 1024)

    def test_extract_invoice_from_bytes_uses_part_from_bytes(self) -> None:
        expected = InvoiceExtraction(
            vendor_name="PDF Vendor Co",
            invoice_number="INV-PDF-1",
            currency="USD",
            line_items=[LineItem(description="Service", quantity=1, unit_price=50.0, line_total=50.0)],
            subtotal=50.0,
            tax=0.0,
            total=50.0,
            has_suspicious_instructions=False,
        )
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = SimpleNamespace(parsed=expected, text=None)

        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}),
            patch("extractor.genai.Client", return_value=mock_client),
            patch("extractor.types.Part.from_bytes", return_value="MOCK_PART") as mock_from_bytes,
        ):
            actual = extract_invoice_from_bytes(b"%PDF-1.4 fake", "application/pdf")

        mock_from_bytes.assert_called_once_with(data=b"%PDF-1.4 fake", mime_type="application/pdf")
        call_kwargs = mock_client.models.generate_content.call_args.kwargs
        self.assertEqual(call_kwargs["contents"][0], "MOCK_PART")
        self.assertEqual(actual, expected)

    def test_multimodal_pipeline_verifies_and_logs(self) -> None:
        extracted = InvoiceExtraction(
            vendor_name="Img Vendor",
            invoice_number="INV-IMG-9",
            currency="USD",
            line_items=[LineItem(description="Hosting", quantity=2, unit_price=100.0, line_total=200.0)],
            subtotal=200.0,
            tax=20.0,
            total=220.0,
            has_suspicious_instructions=False,
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "audit.db"
            with patch("app.extract_invoice_from_bytes", return_value=extracted):
                _, res, status, latency_ms, record_id = _run_triage_pipeline(
                    file_bytes=b"pngbytes", mime_type="image/png", db_path=db_path
                )
            self.assertEqual(res.decision, "AUTO_APPROVE")
            self.assertEqual(status, "AUTO_APPROVE")
            self.assertGreaterEqual(latency_ms, 0.0)
            self.assertEqual(record_id, 1)

    def test_build_approved_csv_filters_and_formats_columns(self) -> None:
        records = [
            {
                "timestamp": "2026-12-10T01:00:00Z",
                "vendor_name": "Auto Co",
                "invoice_number": "INV-1",
                "currency": "USD",
                "total": 100.0,
                "status": "AUTO_APPROVE",
                "reviewer_note": None,
            },
            {
                "timestamp": "2026-12-10T02:00:00Z",
                "vendor_name": "Human Co",
                "invoice_number": "INV-2",
                "currency": "USD",
                "total": 1500.0,
                "status": "HUMAN_APPROVED",
                "reviewer_note": "SOW checked",
            },
            {
                "timestamp": "2026-12-10T03:00:00Z",
                "vendor_name": "Pending Co",
                "invoice_number": "INV-3",
                "currency": "USD",
                "total": 2000.0,
                "status": "PENDING_HUMAN_REVIEW",
                "reviewer_note": "",
            },
            {
                "timestamp": "2026-12-10T04:00:00Z",
                "vendor_name": "Reject Co",
                "invoice_number": "INV-4",
                "currency": "USD",
                "total": 50.0,
                "status": "REJECT",
                "reviewer_note": "",
            },
        ]

        csv_text = build_approved_csv(records).decode("utf-8")
        rows = list(csv.DictReader(io.StringIO(csv_text)))
        self.assertEqual(
            list(rows[0].keys()),
            ["timestamp", "vendor", "invoice_number", "currency", "total", "status", "reviewer_note"],
        )
        self.assertEqual([r["invoice_number"] for r in rows], ["INV-1", "INV-2"])
        self.assertEqual(rows[1]["vendor"], "Human Co")
        self.assertEqual(rows[1]["reviewer_note"], "SOW checked")


if __name__ == "__main__":
    unittest.main()

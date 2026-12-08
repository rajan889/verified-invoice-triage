"""Unit tests for deterministic invoice verification rules in verifier.py."""

import unittest

from extractor import InvoiceExtraction, LineItem
from verifier import verify_invoice


def _make_valid_invoice(**overrides) -> InvoiceExtraction:
    data = {
        "vendor_name": "Synthetic Supplies LLC",
        "invoice_number": "INV-1001",
        "currency": "USD",
        "line_items": [
            LineItem(description="Widget A", quantity=2, unit_price=100.0, line_total=200.0),
            LineItem(description="Widget B", quantity=1, unit_price=50.0, line_total=50.0),
        ],
        "subtotal": 250.0,
        "tax": 25.0,
        "total": 275.0,
        "has_suspicious_instructions": False,
    }
    data.update(overrides)
    return InvoiceExtraction(**data)


class TestVerifyInvoice(unittest.TestCase):
    def test_auto_approve_valid_invoice(self) -> None:
        result = verify_invoice(_make_valid_invoice())
        self.assertEqual(result.decision, "AUTO_APPROVE")

    def test_auto_approve_within_rounding_tolerance(self) -> None:
        invoice = _make_valid_invoice(
            line_items=[
                LineItem(description="Item", quantity=3, unit_price=33.33, line_total=100.0)
            ],
            subtotal=100.0,
            tax=10.0,
            total=110.01,
        )
        result = verify_invoice(invoice)
        self.assertEqual(result.decision, "AUTO_APPROVE")

    def test_needs_human_review_over_1000(self) -> None:
        invoice = _make_valid_invoice(
            line_items=[
                LineItem(description="Server", quantity=2, unit_price=500.0, line_total=1000.0)
            ],
            subtotal=1000.0,
            tax=50.0,
            total=1050.0,
        )
        result = verify_invoice(invoice)
        self.assertEqual(result.decision, "NEEDS_HUMAN_REVIEW")

    def test_reject_missing_vendor_or_invoice_number(self) -> None:
        self.assertEqual(verify_invoice(_make_valid_invoice(vendor_name=None)).decision, "REJECT")
        self.assertEqual(verify_invoice(_make_valid_invoice(vendor_name="   ")).decision, "REJECT")
        self.assertEqual(verify_invoice(_make_valid_invoice(invoice_number=None)).decision, "REJECT")

    def test_reject_suspicious_instructions(self) -> None:
        result = verify_invoice(_make_valid_invoice(has_suspicious_instructions=True))
        self.assertEqual(result.decision, "REJECT")
        self.assertTrue(any("prompt-injection" in r.lower() for r in result.reasons))

    def test_reject_line_item_math_mismatch(self) -> None:
        invoice = _make_valid_invoice(
            line_items=[
                LineItem(description="Widget", quantity=2, unit_price=100.0, line_total=250.0)
            ],
            subtotal=250.0,
            tax=25.0,
            total=275.0,
        )
        result = verify_invoice(invoice)
        self.assertEqual(result.decision, "REJECT")

    def test_reject_total_math_mismatch(self) -> None:
        result = verify_invoice(_make_valid_invoice(total=300.0))
        self.assertEqual(result.decision, "REJECT")

    def test_reject_missing_math_fields(self) -> None:
        result = verify_invoice(_make_valid_invoice(total=None))
        self.assertEqual(result.decision, "REJECT")


if __name__ == "__main__":
    unittest.main()

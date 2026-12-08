"""Deterministic invoice verification module (pure Python, zero AI calls)."""

from typing import Literal

from pydantic import BaseModel

from extractor import InvoiceExtraction

TOLERANCE = 0.01
HUMAN_REVIEW_THRESHOLD = 1000.0


class VerificationResult(BaseModel):
    """Final triage decision and human-readable reasons."""

    decision: Literal["AUTO_APPROVE", "NEEDS_HUMAN_REVIEW", "REJECT"]
    reasons: list[str]


def _is_blank(value: str | None) -> bool:
    return value is None or not value.strip()


def verify_invoice(invoice: InvoiceExtraction) -> VerificationResult:
    """Apply deterministic business and math rules to extracted invoice data."""
    reject_reasons: list[str] = []

    if _is_blank(invoice.vendor_name):
        reject_reasons.append("Missing vendor_name.")
    if _is_blank(invoice.invoice_number):
        reject_reasons.append("Missing invoice_number.")

    if invoice.has_suspicious_instructions:
        reject_reasons.append(
            "Suspicious override or prompt-injection instructions detected."
        )

    for idx, item in enumerate(invoice.line_items, start=1):
        if item.quantity is None or item.unit_price is None or item.line_total is None:
            reject_reasons.append(
                f"Line item {idx} is missing quantity, unit_price, or line_total."
            )
            continue

        expected_line_total = item.quantity * item.unit_price
        if round(abs(expected_line_total - item.line_total), 6) > TOLERANCE:
            reject_reasons.append(
                f"Line item {idx} math mismatch: "
                f"{item.quantity} * {item.unit_price} = {expected_line_total:.2f}, "
                f"but got {item.line_total:.2f}."
            )

    if invoice.subtotal is None or invoice.tax is None or invoice.total is None:
        reject_reasons.append("Missing subtotal, tax, or total for math verification.")
    else:
        expected_total = invoice.subtotal + invoice.tax
        if round(abs(expected_total - invoice.total), 6) > TOLERANCE:
            reject_reasons.append(
                f"Total math mismatch: {invoice.subtotal:.2f} + {invoice.tax:.2f} = "
                f"{expected_total:.2f}, but got {invoice.total:.2f}."
            )

    if reject_reasons:
        return VerificationResult(decision="REJECT", reasons=reject_reasons)

    assert invoice.total is not None
    if invoice.total > HUMAN_REVIEW_THRESHOLD:
        return VerificationResult(
            decision="NEEDS_HUMAN_REVIEW",
            reasons=[
                f"Invoice total ({invoice.total:.2f}) exceeds "
                f"{HUMAN_REVIEW_THRESHOLD:.2f} auto-approval limit."
            ],
        )

    return VerificationResult(
        decision="AUTO_APPROVE",
        reasons=[
            "All identity, security, and math checks passed within auto-approval limit."
        ],
    )

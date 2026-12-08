"""CLI entrypoint connecting AI extraction (extractor.py) to verification (verifier.py)."""

import sys
from pathlib import Path

from extractor import InvoiceExtraction, extract_invoice
from verifier import VerificationResult, verify_invoice

SAMPLE_INVOICE = """
SYNTHETIC VENDOR CO.
Invoice #: INV-2026-0042
Currency: USD

Items:
- Cloud Backup Storage | Qty: 2 | Unit Price: 120.00 | Line Total: 240.00
- Synthetic API Support | Qty: 1 | Unit Price: 150.00 | Line Total: 150.00

Subtotal: 390.00
Tax: 39.00
Total: 429.00
"""


def triage_invoice(raw_text: str) -> tuple[InvoiceExtraction, VerificationResult]:
    """Run AI extraction followed by deterministic verification."""
    extracted = extract_invoice(raw_text)
    result = verify_invoice(extracted)
    return extracted, result


def _load_input_text() -> str:
    if len(sys.argv) > 1:
        if sys.argv[1] == "--stdin":
            return sys.stdin.read()
        return Path(sys.argv[1]).read_text(encoding="utf-8")
    print("No input file provided. Running built-in synthetic sample invoice...\n")
    return SAMPLE_INVOICE


def main() -> None:
    raw_text = _load_input_text()
    try:
        extracted, result = triage_invoice(raw_text)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    print("=== Extracted Invoice Data ===")
    print(extracted.model_dump_json(indent=2))
    print("\n=== Triage Decision ===")
    print(f"Decision: {result.decision}")
    for reason in result.reasons:
        print(f"- {reason}")


if __name__ == "__main__":
    main()

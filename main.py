"""CLI entrypoint connecting AI extraction, verification, SQLite audit log, and HITL review."""

import json
import sys
import time
from pathlib import Path
from typing import Optional

from db import (
    DEFAULT_DB_PATH,
    AuditStatus,
    find_duplicate,
    get_pending_reviews,
    log_audit_record,
    record_human_decision,
)
from extractor import ExtractionUnavailableError, InvoiceExtraction, extract_invoice
from rag_store import has_vendor_contract, retrieve_contract_clauses
from verifier import (
    VerificationResult,
    detect_prompt_injection,
    verify_contract_clauses,
    verify_invoice,
)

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


def _to_audit_status(decision: str) -> AuditStatus:
    if decision == "NEEDS_HUMAN_REVIEW":
        return "PENDING_HUMAN_REVIEW"
    if decision in ("AUTO_APPROVE", "REJECT"):
        return decision  # type: ignore[return-value]
    raise ValueError(f"Unexpected decision: {decision}")


def triage_invoice(
    raw_text: str,
    db_path: Path | str = DEFAULT_DB_PATH,
    batch_id: Optional[str] = None,
) -> tuple[InvoiceExtraction, VerificationResult, float, int]:
    """Run AI extraction, deterministic verification, duplicate check, and audit logging."""
    start = time.perf_counter()

    injection_hit = detect_prompt_injection(raw_text)
    if injection_hit:
        extracted = InvoiceExtraction(has_suspicious_instructions=True)
        result = VerificationResult(decision="REJECT", reasons=[injection_hit])
    else:
        try:
            extracted = extract_invoice(raw_text)
            result = verify_invoice(extracted, raw_text=raw_text)
        except ExtractionUnavailableError:
            extracted = InvoiceExtraction()
            result = VerificationResult(
                decision="NEEDS_HUMAN_REVIEW",
                reasons=["Extraction unavailable after API retries"],
            )

    if result.decision != "REJECT":
        dup_reason = find_duplicate(
            vendor_name=extracted.vendor_name,
            invoice_number=extracted.invoice_number,
            total=extracted.total,
            batch_id=batch_id,
            db_path=db_path,
        )
        if dup_reason:
            extra_reasons = (
                result.reasons if result.decision == "NEEDS_HUMAN_REVIEW" else []
            )
            result = VerificationResult(
                decision="NEEDS_HUMAN_REVIEW",
                reasons=[dup_reason, *extra_reasons],
            )

    if (
        result.decision != "REJECT"
        and extracted.vendor_name
        and has_vendor_contract(extracted.vendor_name, db_path=db_path)
    ):
        clauses_by_item = [
            retrieve_contract_clauses(
                extracted.vendor_name,
                item.description or "",
                top_k=3,
                db_path=db_path,
            )
            for item in extracted.line_items
        ]
        contract_flags, cited_clauses = verify_contract_clauses(
            extracted, clauses_by_item
        )
        if contract_flags:
            base_reasons = (
                result.reasons if result.decision == "NEEDS_HUMAN_REVIEW" else []
            )
            result = VerificationResult(
                decision="NEEDS_HUMAN_REVIEW",
                reasons=[*base_reasons, *contract_flags],
                cited_clauses=cited_clauses,
            )
        else:
            result = VerificationResult(
                decision=result.decision,
                reasons=result.reasons,
                cited_clauses=cited_clauses,
            )

    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    audit_status = _to_audit_status(result.decision)
    record_id = log_audit_record(
        vendor_name=extracted.vendor_name,
        invoice_number=extracted.invoice_number,
        total=extracted.total,
        currency=extracted.currency,
        extracted_json=extracted.model_dump_json(),
        deterministic_reasons=result.reasons,
        latency_ms=latency_ms,
        status=audit_status,
        batch_id=batch_id,
        cited_clauses=result.cited_clauses,
        db_path=db_path,
    )
    return extracted, result, latency_ms, record_id


def run_review_queue(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Interactive terminal review queue for PENDING_HUMAN_REVIEW invoices."""
    pending = get_pending_reviews(db_path=db_path)
    if not pending:
        print("No invoices currently in PENDING_HUMAN_REVIEW status.")
        return

    print(f"Found {len(pending)} invoice(s) pending human review.\n")
    for row in pending:
        print("=" * 60)
        print(f"Record ID:      #{row['id']}")
        print(f"Timestamp:      {row['timestamp']}")
        print(f"Vendor:         {row['vendor_name']}")
        print(f"Invoice #:      {row['invoice_number']}")
        print(f"Total:          {row['total']} {row['currency'] or ''}".strip())
        print(f"Latency (ms):   {row['latency_ms']}")
        print("Deterministic Reasons:")
        for reason in json.loads(row["deterministic_reasons"]):
            print(f"  - {reason}")
        print("Extracted Fields:")
        print(json.dumps(json.loads(row["extracted_json"]), indent=2))

        while True:
            action = input("\nEnter action (approve / reject / skip): ").strip().lower()
            if action in ("approve", "reject", "skip"):
                break
            print("Invalid choice. Please type 'approve', 'reject', or 'skip'.")

        if action == "skip":
            print(f"Skipped record #{row['id']} (remains PENDING_HUMAN_REVIEW).\n")
            continue

        note = input("Enter short reviewer note: ").strip()
        record_human_decision(
            record_id=row["id"],
            decision=action,
            note=note,
            db_path=db_path,
        )
        new_status = "HUMAN_APPROVED" if action == "approve" else "HUMAN_REJECTED"
        print(f"Updated record #{row['id']} -> {new_status}.\n")


def _load_input_text() -> str:
    if len(sys.argv) > 1:
        if sys.argv[1] == "--stdin":
            return sys.stdin.read()
        return Path(sys.argv[1]).read_text(encoding="utf-8")
    print("No input file provided. Running built-in synthetic sample invoice...\n")
    return SAMPLE_INVOICE


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "review":
        run_review_queue()
        return

    raw_text = _load_input_text()
    try:
        extracted, result, latency_ms, record_id = triage_invoice(raw_text)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    audit_status = _to_audit_status(result.decision)
    print("=== Extracted Invoice Data ===")
    print(extracted.model_dump_json(indent=2))
    print("\n=== Triage Decision ===")
    print(f"Decision:     {result.decision}")
    print(f"Audit Status: {audit_status} (record #{record_id})")
    print(f"Latency:      {latency_ms:.2f} ms")
    for reason in result.reasons:
        print(f"- {reason}")


if __name__ == "__main__":
    main()

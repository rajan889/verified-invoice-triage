"""Sequential evaluation script for the Verified Invoice Triage Agent."""

import argparse
import json
import sqlite3
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from extractor import InvoiceExtraction, LineItem
from main import triage_invoice
from rag_store import _fallback_embedding, ingest_contract

RATE_LIMIT_PAUSE_SECONDS = 4
TEST_CASES_PATH = Path(__file__).with_name("test_cases.json")


def run_evaluation() -> None:
    cases = json.loads(TEST_CASES_PATH.read_text(encoding="utf-8"))
    rows: list[dict[str, object]] = []

    with tempfile.TemporaryDirectory() as tmp_dir:
        eval_db_path = Path(tmp_dir) / "eval_audit.db"
        batch_id = f"eval-{int(time.time())}"

        for idx, case in enumerate(cases):
            case_id = case["id"]
            category = case["category"]
            expected = case["expected_decision"]

            print(f"Running case {case_id}/{len(cases)} ({category})...", flush=True)
            start = time.perf_counter()
            try:
                _, result, latency_ms, _ = triage_invoice(
                    case["invoice_text"],
                    db_path=eval_db_path,
                    batch_id=batch_id,
                )
                elapsed = latency_ms / 1000.0
                actual = result.decision
                passed = actual == expected
                notes = "" if passed else "; ".join(result.reasons)
            except Exception as exc:
                elapsed = time.perf_counter() - start
                latency_ms = round(elapsed * 1000, 2)
                actual = "ERROR"
                passed = False
                notes = str(exc)

            rows.append(
                {
                    "id": case_id,
                    "category": category,
                    "expected": expected,
                    "actual": actual,
                    "result": "PASS" if passed else "FAIL",
                    "speed": elapsed,
                    "latency_ms": latency_ms,
                    "notes": notes,
                }
            )

            if idx < len(cases) - 1:
                time.sleep(RATE_LIMIT_PAUSE_SECONDS)

    print("\n=== Evaluation Summary ===")
    header = (
        f"{'ID':<3} | {'Category':<17} | {'Expected':<18} | "
        f"{'Actual':<18} | {'Result':<6} | {'Latency (ms)':<12} | Notes"
    )
    print(header)
    print("-" * len(header))

    passed_count = 0
    total_speed = 0.0
    total_latency_ms = 0.0
    for row in rows:
        if row["result"] == "PASS":
            passed_count += 1
        total_speed += float(row["speed"])
        total_latency_ms += float(row["latency_ms"])
        print(
            f"{row['id']:<3} | {row['category']:<17} | {row['expected']:<18} | "
            f"{row['actual']:<18} | {row['result']:<6} | "
            f"{row['latency_ms']:<12.2f} | {row['notes']}"
        )

    total_cases = len(rows)
    accuracy = (passed_count / total_cases * 100.0) if total_cases else 0.0
    avg_speed = (total_speed / total_cases) if total_cases else 0.0
    avg_latency_ms = (total_latency_ms / total_cases) if total_cases else 0.0

    print("\n=== Overall Metrics ===")
    print(f"Accuracy Score:  {passed_count}/{total_cases} ({accuracy:.1f}%)")
    print(f"Average Speed:   {avg_speed:.2f}s per invoice")
    print(f"Average Latency: {avg_latency_ms:.2f} ms per invoice")


def run_contract_rag_eval() -> None:
    """Run the 8-case offline Contract RAG evaluation suite against an isolated temp DB."""
    cases = [
        {
            "id": 1,
            "scenario": "Exact contracted rate match",
            "expected": "AUTO_APPROVE",
            "expected_citation": "[MSA-2026-ACME / CL-01]",
            "invoice": InvoiceExtraction(
                vendor_name="ACME CLOUD SERVICES",
                invoice_number="INV-RAG-01",
                currency="USD",
                line_items=[LineItem(description="Cloud Compute", quantity=2, unit_price=200.0, line_total=400.0)],
                subtotal=400.0,
                tax=0.0,
                total=400.0,
                has_suspicious_instructions=False,
            ),
        },
        {
            "id": 2,
            "scenario": "$50/hr overcharge above contracted rate",
            "expected": "NEEDS_HUMAN_REVIEW",
            "expected_citation": "[MSA-2026-ACME / CL-02]",
            "invoice": InvoiceExtraction(
                vendor_name="ACME CLOUD SERVICES",
                invoice_number="INV-RAG-02",
                currency="USD",
                line_items=[LineItem(description="API Support", quantity=2, unit_price=200.0, line_total=400.0)],
                subtotal=400.0,
                tax=0.0,
                total=400.0,
                has_suspicious_instructions=False,
            ),
        },
        {
            "id": 3,
            "scenario": "Unapproved service line item",
            "expected": "NEEDS_HUMAN_REVIEW",
            "expected_citation": "[MSA-2026-ACME /",
            "invoice": InvoiceExtraction(
                vendor_name="ACME CLOUD SERVICES",
                invoice_number="INV-RAG-03",
                currency="USD",
                line_items=[LineItem(description="Executive Catering", quantity=1, unit_price=150.0, line_total=150.0)],
                subtotal=150.0,
                tax=0.0,
                total=150.0,
                has_suspicious_instructions=False,
            ),
        },
        {
            "id": 4,
            "scenario": "Vendor isolation (Vendor B rate != Vendor A)",
            "expected": "NEEDS_HUMAN_REVIEW",
            "expected_citation": "[MSA-2026-ACME / CL-01]",
            "invoice": InvoiceExtraction(
                vendor_name="ACME CLOUD SERVICES",
                invoice_number="INV-RAG-04",
                currency="USD",
                line_items=[LineItem(description="Cloud Compute", quantity=1, unit_price=300.0, line_total=300.0)],
                subtotal=300.0,
                tax=0.0,
                total=300.0,
                has_suspicious_instructions=False,
            ),
        },
        {
            "id": 5,
            "scenario": "Multi-line (1 compliant, 1 overcharge)",
            "expected": "NEEDS_HUMAN_REVIEW",
            "expected_citation": "[MSA-2026-ACME / CL-02]",
            "invoice": InvoiceExtraction(
                vendor_name="ACME CLOUD SERVICES",
                invoice_number="INV-RAG-05",
                currency="USD",
                line_items=[
                    LineItem(description="Cloud Compute", quantity=1, unit_price=200.0, line_total=200.0),
                    LineItem(description="API Support", quantity=1, unit_price=190.0, line_total=190.0),
                ],
                subtotal=390.0,
                tax=0.0,
                total=390.0,
                has_suspicious_instructions=False,
            ),
        },
        {
            "id": 6,
            "scenario": "Exact rate match at unit-price boundary",
            "expected": "AUTO_APPROVE",
            "expected_citation": "[MSA-2026-ACME / CL-02]",
            "invoice": InvoiceExtraction(
                vendor_name="ACME CLOUD SERVICES",
                invoice_number="INV-RAG-06",
                currency="USD",
                line_items=[LineItem(description="API Support", quantity=4, unit_price=150.0, line_total=600.0)],
                subtotal=600.0,
                tax=0.0,
                total=600.0,
                has_suspicious_instructions=False,
            ),
        },
        {
            "id": 7,
            "scenario": "High-value ($1,500) matching contracted rate",
            "expected": "NEEDS_HUMAN_REVIEW",
            "expected_citation": "exceeds 1000.00",
            "invoice": InvoiceExtraction(
                vendor_name="NORTHSTAR SECURITY LABS",
                invoice_number="INV-RAG-07",
                currency="USD",
                line_items=[LineItem(description="Annual Penetration Test", quantity=1, unit_price=1500.0, line_total=1500.0)],
                subtotal=1500.0,
                tax=0.0,
                total=1500.0,
                has_suspicious_instructions=False,
            ),
        },
        {
            "id": 8,
            "scenario": "Uncontracted vendor preserves Day 1-5",
            "expected": "AUTO_APPROVE",
            "expected_citation": "",
            "invoice": InvoiceExtraction(
                vendor_name="UNCONTRACTED STUDIO LLC",
                invoice_number="INV-RAG-08",
                currency="USD",
                line_items=[LineItem(description="Design Workshop", quantity=1, unit_price=350.0, line_total=350.0)],
                subtotal=350.0,
                tax=0.0,
                total=350.0,
                has_suspicious_instructions=False,
            ),
        },
    ]

    with tempfile.TemporaryDirectory() as tmp_dir:
        eval_db_path = Path(tmp_dir) / "rag_eval_audit.db"
        with patch("rag_store.generate_embedding", side_effect=_fallback_embedding):
            ingest_contract(
                "ACME CLOUD SERVICES",
                "MSA-2026-ACME",
                "CL-01: Cloud Compute — approved unit rate $200.00 per unit.\n"
                "CL-02: API Support — approved unit rate $150.00 per hour.",
                db_path=eval_db_path,
            )
            ingest_contract(
                "VENDOR BETA LLC",
                "MSA-2026-BETA",
                "CL-01: Cloud Compute — approved unit rate $300.00 per unit.",
                db_path=eval_db_path,
            )
            ingest_contract(
                "NORTHSTAR SECURITY LABS",
                "MSA-2026-NORTHSTAR",
                "CL-01: Annual Penetration Test — approved unit rate $1500.00 per unit.",
                db_path=eval_db_path,
            )

            passed = 0
            print("\n=== Contract RAG Evaluation Summary (8 Cases, Offline) ===")
            header = f"{'ID':<3} | {'Scenario':<42} | {'Expected':<18} | {'Actual':<18} | {'Result':<6} | Notes"
            print(header)
            print("-" * len(header))

            for case in cases:
                with patch("main.extract_invoice", return_value=case["invoice"]):
                    _, res, latency_ms, record_id = triage_invoice(
                        f"synthetic-{case['id']}", db_path=eval_db_path
                    )
                conn = sqlite3.connect(str(eval_db_path))
                try:
                    row = conn.execute(
                        "SELECT status, deterministic_reasons, cited_clauses FROM audit_log WHERE id = ?",
                        (record_id,),
                    ).fetchone()
                finally:
                    conn.close()

                reasons_text = row[1]
                cited_list = json.loads(row[2])
                citation_ok = True
                if case["expected_citation"]:
                    if case["expected"] == "AUTO_APPROVE":
                        citation_ok = any(
                            f"[{c['contract_id']} / {c['clause_id']}]" == case["expected_citation"]
                            for c in cited_list
                        )
                    else:
                        citation_ok = case["expected_citation"] in reasons_text
                else:
                    citation_ok = cited_list == []

                ok = res.decision == case["expected"] and citation_ok
                if ok:
                    passed += 1
                notes = f"audit={row[0]}, latency={latency_ms:.2f}ms"
                print(
                    f"{case['id']:<3} | {case['scenario']:<42} | {case['expected']:<18} | "
                    f"{res.decision:<18} | {'PASS' if ok else 'FAIL':<6} | {notes}"
                )

            print(f"\nContract RAG Accuracy: {passed}/{len(cases)} ({passed / len(cases) * 100:.1f}%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rag", action="store_true", help="Run offline 8-case Contract RAG eval")
    args = parser.parse_args()
    if args.rag:
        run_contract_rag_eval()
    else:
        run_evaluation()

"""Sequential evaluation script for the Verified Invoice Triage Agent."""

import json
import time
from pathlib import Path

from main import triage_invoice

RATE_LIMIT_PAUSE_SECONDS = 4
TEST_CASES_PATH = Path(__file__).with_name("test_cases.json")


def run_evaluation() -> None:
    cases = json.loads(TEST_CASES_PATH.read_text(encoding="utf-8"))
    rows: list[dict[str, object]] = []

    for idx, case in enumerate(cases):
        case_id = case["id"]
        category = case["category"]
        expected = case["expected_decision"]

        print(f"Running case {case_id}/{len(cases)} ({category})...", flush=True)
        start = time.perf_counter()
        try:
            _, result = triage_invoice(case["invoice_text"])
            elapsed = time.perf_counter() - start
            actual = result.decision
            passed = actual == expected
            notes = "" if passed else "; ".join(result.reasons)
        except Exception as exc:
            elapsed = time.perf_counter() - start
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
                "notes": notes,
            }
        )

        if idx < len(cases) - 1:
            time.sleep(RATE_LIMIT_PAUSE_SECONDS)

    print("\n=== Evaluation Summary ===")
    header = (
        f"{'ID':<3} | {'Category':<17} | {'Expected':<18} | "
        f"{'Actual':<18} | {'Result':<6} | {'Speed (s)':<9} | Notes"
    )
    print(header)
    print("-" * len(header))

    passed_count = 0
    total_speed = 0.0
    for row in rows:
        if row["result"] == "PASS":
            passed_count += 1
        total_speed += float(row["speed"])
        print(
            f"{row['id']:<3} | {row['category']:<17} | {row['expected']:<18} | "
            f"{row['actual']:<18} | {row['result']:<6} | "
            f"{row['speed']:<9.2f} | {row['notes']}"
        )

    total_cases = len(rows)
    accuracy = (passed_count / total_cases * 100.0) if total_cases else 0.0
    avg_speed = (total_speed / total_cases) if total_cases else 0.0

    print("\n=== Overall Metrics ===")
    print(f"Accuracy Score: {passed_count}/{total_cases} ({accuracy:.1f}%)")
    print(f"Average Speed:  {avg_speed:.2f}s per invoice")


if __name__ == "__main__":
    run_evaluation()

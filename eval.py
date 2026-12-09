"""Sequential evaluation script for the Verified Invoice Triage Agent."""

import json
import tempfile
import time
from pathlib import Path

from main import triage_invoice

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


if __name__ == "__main__":
    run_evaluation()

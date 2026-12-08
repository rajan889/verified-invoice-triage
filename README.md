# Verified Invoice Triage Agent

A **\$0 stack** invoice triage system built with Python, Google Gemini structured extraction, and deterministic Python verification.

---

## Project Overview

The **Verified Invoice Triage Agent** processes raw, messy vendor invoice text (synthetic/fake test data) and outputs a single auditable triage decision: `AUTO_APPROVE`, `NEEDS_HUMAN_REVIEW`, or `REJECT`, along with clear human-readable reasons.

- **AI handles extraction only** (with strict Pydantic schemas and `null` for missing fields).
- **Deterministic Python code handles all business rules, math checks, and final decisions**—the LLM never approves or rejects an invoice.

---

## Architecture

Strict separation of concerns across modules:

- [`SPEC.md`](SPEC.md): Plain-English specification of the schema, rules, and architecture.
- [`extractor.py`](extractor.py): Uses the official `google-genai` SDK with Pydantic Structured Outputs (`InvoiceExtraction`, `LineItem`) and automatic free-tier model fallback (`gemini-3.5-flash-lite` -> `gemini-3.8-flash` -> `gemini-4-hydrogen`).
- [`verifier.py`](verifier.py): Pure deterministic Python verification (zero AI calls) checking required identity fields, prompt-injection flags, line-item and total math (`0.01` rounding tolerance), and the `1000.00` human-review threshold.
- [`main.py`](main.py): CLI entrypoint connecting `extractor.py` -> `verifier.py`.
- [`eval.py`](eval.py) & [`test_cases.json`](test_cases.json): Sequential evaluation harness across 15 synthetic test cases with 4-second rate-limit pauses.
- [`test_verifier.py`](test_verifier.py): Unit tests for deterministic verification rules.

---

## Day 1 Evaluation Results

Evaluated sequentially via `python eval.py` on 15 synthetic test cases (`test_cases.json`):

- **Accuracy Score:** `15/15 (100.0%)` across Normal, Messy Edge, and Attack/Injection cases.
- **Average Speed:** `7.36s` per invoice (excluding rate-limit pauses).

---

## Top 2 Remaining Issues

1. **High tail latency** (up to `44.4s` on Case 11) when primary free-tier models return temporary `503`/`504` errors before fallback triggers.
2. **Text-only input pipeline** (no native PDF/image OCR or multi-currency exchange-rate normalization yet).

---

## Quickstart

```bash
pip install -r requirements.txt
cp .env.example .env   # Add your free GEMINI_API_KEY
python main.py         # Run built-in synthetic smoke test
python eval.py         # Run 15-case evaluation suite
python -m unittest test_verifier.py -v
```

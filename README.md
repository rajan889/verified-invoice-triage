# Verified Invoice Triage Agent

[![CI](https://github.com/rajan889/verified-invoice-triage/actions/workflows/ci.yml/badge.svg)](https://github.com/rajan889/verified-invoice-triage/actions/workflows/ci.yml)

A **\$0 stack** invoice triage system built with Python, Google Gemini structured extraction, deterministic Python verification, and a local SQLite audit log with Human-in-the-Loop (HITL) review.

---

## Project Overview

The **Verified Invoice Triage Agent** processes raw, messy vendor invoice text (synthetic/fake test data) and outputs a single auditable triage decision: `AUTO_APPROVE`, `PENDING_HUMAN_REVIEW`, `HUMAN_APPROVED`, `HUMAN_REJECTED`, or `REJECT`, along with clear human-readable reasons and end-to-end latency tracking (`latency_ms`).

- **AI handles extraction only** (with strict Pydantic schemas and `null` for missing fields).
- **Deterministic Python code handles all business rules, math checks, duplicate detection, and final decisions**—the LLM never approves or rejects an invoice.

---

## Architecture

Strict separation of concerns across modules:

- [`SPEC.md`](SPEC.md): Plain-English specification of Day 1 & Day 2 schemas, rules, and architecture.
- [`extractor.py`](extractor.py): Uses the official `google-genai` SDK with Pydantic Structured Outputs (`InvoiceExtraction`, `LineItem`), automatic free-tier model fallback (`gemini-3.5-flash-lite` -> `gemini-3.8-flash` -> `gemini-4-hydrogen`), and bounded exponential backoff + jitter retries (`MAX_RETRY_PASSES = 3`) on `429`/`503`/`504` spikes.
- [`verifier.py`](verifier.py): Pure deterministic Python verification (zero AI calls) featuring pre-LLM regex prompt-injection defense (`detect_prompt_injection`), identity checks, line-item and total math checks (`0.01` rounding tolerance), and the `1000.00` human-review threshold.
- [`db.py`](db.py): SQLite persistent audit log (`audit.db`) storing every processed invoice (`timestamp`, `vendor_name`, `invoice_number`, `total`, `currency`, `extracted_json`, `deterministic_reasons`, `latency_ms`, `status`, `batch_id`, `reviewer_note`, `reviewed_at`) plus deterministic duplicate fraud detection (normalized `vendor_name` + `invoice_number`, or same-batch `vendor_name` + `total`).
- [`main.py`](main.py): CLI entrypoint connecting `extractor.py` -> `verifier.py` -> `db.py` (with safe failover to `PENDING_HUMAN_REVIEW` if API retries are exhausted) and the `python main.py review` terminal HITL queue.
- [`eval.py`](eval.py) & [`test_cases.json`](test_cases.json): Sequential 25-case evaluation harness (15 Day 1 cases + 10 torture tests) using an isolated temporary SQLite database and 4-second rate-limit pauses.
- [`test_verifier.py`](test_verifier.py) & [`test_day2.py`](test_day2.py): Offline unit tests for Day 1 verification and Day 2 SQLite/duplicate/HITL rules.

---

## Day 2 Evaluation Benchmark (25 Cases)

Evaluated sequentially via `python eval.py` across 15 original cases and 10 torture tests:

| Run | Pass Rate | Average Latency | Failures / Notes |
| --- | --- | --- | --- |
| **Before Fixes (Baseline)** | `21/25 (84.0%)` | `13,947.73 ms` (`13.95s`) | 4 transient `503`/`504` API failures (Cases 2, 17, 23, 24) |
| **After Fixes** | **`25/25 (100.0%)`** | **`11,530.58 ms` (`11.53s`)** | **0 failures**; plus **13/13** offline unit tests passing |

---

## Quickstart

```bash
pip install -r requirements.txt
cp .env.example .env            # Add your free GEMINI_API_KEY
python main.py                  # Run built-in synthetic sample invoice
python main.py review           # Process PENDING_HUMAN_REVIEW queue in audit.db
python eval.py                  # Run 25-case evaluation suite
python -m unittest discover -v  # Run all 13 offline unit tests
```

---

## Day 3: Visual Streamlit Web Dashboard

Launch the interactive 3-tab dashboard locally from the project root:

```bash
streamlit run app.py
```

Then open **`http://localhost:8501`** in your browser.

### Dashboard Tabs
1. **Tab 1 — Triage Invoice:** Paste raw invoice text or click one of the three sample buttons (`"Clean Invoice"`, `"Math Fraud Invoice"`, `"Prompt Injection Attack"`), then run the full pipeline (`extractor.py` -> `verifier.py` -> `db.py`) with colored status banners (`AUTO_APPROVE`, `PENDING_HUMAN_REVIEW`, `REJECT`), extracted line-item table/JSON, deterministic reasons, and `latency_ms`.
2. **Tab 2 — HITL Review Queue:** Inspect all records in `PENDING_HUMAN_REVIEW`, enter a reviewer note, and click `"Approve"` (`HUMAN_APPROVED`) or `"Reject"` (`HUMAN_REJECTED`) to update `audit.db` immediately.
3. **Tab 3 — Audit Ledger & Metrics:** View live KPI cards (`Total Invoices`, `Auto-Approved`, `Needs Review`, `Rejected`, `Avg Latency`), search/filter `audit_log` history, and click `"Load Demo Records"` to seed realistic synthetic rows.

### Cloud Deployment Notes (Streamlit Community Cloud)
- **Secrets:** Set `GEMINI_API_KEY` in Streamlit Cloud **App Settings -> Secrets** (`app.py` automatically falls back to `st.secrets["GEMINI_API_KEY"]` when `.env` / `os.environ` is not set).
- **Ephemeral SQLite Recovery:** Streamlit Community Cloud resets local filesystem storage on app sleep; use the `"Load Demo Records"` button in Tab 3 to repopulate `audit.db` in one click.

---

## Day 4: Multimodal File Upload & CSV Export

- **Tab 1 Native Multimodal File Upload:** Upload PDF (`.pdf`) and image (`.png`, `.jpg`, `.jpeg`) invoices up to `10 MB` directly in Tab 1. `extractor.py` passes file bytes and MIME type to Gemini using `google.genai.types.Part.from_bytes` with the existing `InvoiceExtraction` schema, retry/fallback logic, and latency measurement—with zero external OCR libraries.
- **Startup Database Safety:** `app.py` automatically initializes the SQLite `audit_log` table on startup/page load so cold cloud container restarts never fail.
- **Tab 3 Accounting CSV Export:** Click `"Download Approved CSV"` in Tab 3 to export all `AUTO_APPROVE` and `HUMAN_APPROVED` records (`timestamp`, `vendor`, `invoice_number`, `currency`, `total`, `status`, `reviewer_note`).
- **Offline Tests:** `python -m unittest discover -v` runs **17/17** passing unit tests across Day 1, Day 2, and Day 4 (`test_section8.py`).

---

## Day 5: Silent Session Quota Guard & Usage Metering

- **Silent Session Quota Guard:** `app.py` keeps the UI clean with no sidebar and no visitor API key input box (using `st.secrets` / environment key only). Each browser session allows up to **10** invoice triage runs via `st.session_state`; attempting an 11th run blocks the Gemini API call and invites visitors to reach out for a custom pilot test.
- **Verified Units Usage Metering:** Tab 3 displays a `"Verified Units Processed"` metric card counting total approved invoices (`AUTO_APPROVE + HUMAN_APPROVED`) alongside a pay-per-verified-invoice usage summary note.
- **Offline Tests:** `python -m unittest discover -v` runs **19/19** passing unit tests (including `test_section9.py`).

---

## Day 6: Contract-Aware RAG & Grounded Rate Verification

- **Lightweight SQLite Contract Knowledge Store (`rag_store.py`):** Stores vendor contract clauses in `contract_chunks` inside `audit.db` using SQLite + standard Python math + `google-genai` embeddings (`gemini-embedding-001` with retry and local fallback)—with zero heavy ML dependencies added to `requirements.txt`.
- **Vendor-Isolated Hybrid Retrieval:** Filters `contract_chunks` strictly by normalized `vendor_name` first so clauses never leak across vendors, then ranks matching clauses via hybrid scoring (cosine similarity + keyword overlap) to return the top 3 clauses.
- **Grounded Rate & Scope Verification (`verifier.py`):** Deterministically checks line items against contracted unit rates and approved service scope, flagging overcharges or uncovered services as `PENDING_HUMAN_REVIEW` with exact `[contract_id / clause_id]` citations in `deterministic_reasons` and `cited_clauses` while preserving Day 1–5 behavior for uncontracted vendors.
- **Vendor Contracts UI (`app.py`):** Added a **Vendor Contracts** tab with paste/save and one-click `"Load Sample Contracts"` seeding, plus cited contract clauses displayed in Tab 1 triage results and Tab 2 HITL review.
- **Test & Eval Coverage:** **27/27** offline unit tests (`python -m unittest discover -v`), **25/25** baseline evals (`python eval.py`), and **8/8** Contract RAG evals (`python eval.py --rag`) passing.

---

## Day 14: Self-Service PDF/TXT Vendor Contract Ingestion

- **PDF/TXT Contract Upload (`extractor.py` + `.streamlit/config.toml`):** Tab 4 (`Vendor Contracts`) supports uploading `.pdf` and `.txt` vendor contracts up to `10 MB` (`[server] maxUploadSize = 10` plus Python-side size/MIME/UTF-8 validation), reusing `google-genai` `types.Part.from_bytes` with zero heavy OCR/ML dependencies.
- **Prompt-Injection Screening & Editable Preview (`app.py` + `verifier.py`):** `.txt` uploads are screened with `detect_prompt_injection(...)` before Gemini is called, extracted clauses are screened again and populated into an editable preview (`Vendor Name`, `Contract ID`, and numbered clauses), and clicking `"Save Clauses to Contract RAG"` ingests strictly under the active `org_id` without debiting invoice credits.
- **Workspace-Switch State Reset:** Switching workspaces in the sidebar immediately clears stale Tab 4 contract preview state alongside Tab 1/Tab 2 session keys.

---

## CI & Automated Verification

- **GitHub Actions CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)):** Runs automatically on every push and pull request to `main` on Python 3.12 with **zero secrets**, **zero API keys**, and **no `DATABASE_URL`** (forcing local SQLite fallback), executing `python -m unittest discover -v` and `python eval.py --rag`.

---

## Security Posture & Supabase RLS

- **Multi-Tenant `org_id` Isolation:** Every query across `audit_log`, `contract_chunks`, `org_credits`, `credit_ledger`, LangGraph resume ownership checks, and all 5 FastMCP tools filters strictly by normalized `org_id`.
- **Supabase Data API Hardening ([`sql/harden_supabase_rls.sql`](sql/harden_supabase_rls.sql)):** Idempotently enables Row Level Security (`ENABLE ROW LEVEL SECURITY`) and revokes `anon`/`authenticated` privileges on all application and LangGraph checkpoint tables in `public`.
- **Pooler Role Caveat:** Enabling RLS + revoking `anon`/`authenticated` locks down Supabase's public Data API surface. The pooler/owner role behind `DATABASE_URL` typically bypasses RLS unless paired with a separate non-owner database role, `FORCE ROW LEVEL SECURITY`, and `set_config` tenant session context.

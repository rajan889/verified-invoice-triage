# Verified Invoice Triage Agent — Specification

**Stack:** \$0 stack using Python and the free Google Gemini API.

---

## 1. Input
- Raw, messy vendor invoice text (for example, copy-pasted PDFs, emails, or OCR dumps).
- Use **synthetic/fake test data only**—no real company, customer, or financial records.

---

## 2. AI Extraction (Schema & Rules)
Google Gemini acts strictly as a structured data extractor. It must **never** approve, reject, or make business decisions.

**Extracted Fields:**
- `vendor_name` (string or `null`)
- `invoice_number` (string or `null`)
- `currency` (string or `null`, e.g., `"USD"`)
- `line_items` (list of objects):
  - `description` (string or `null`)
  - `quantity` (number or `null`)
  - `unit_price` (number or `null`)
  - `line_total` (number or `null`)
- `subtotal` (number or `null`)
- `tax` (number or `null`)
- `total` (number or `null`)
- `has_suspicious_instructions` (boolean): `true` if the raw text contains override commands, prompt-injection attempts, or instructions trying to manipulate the agent's decision.

**Extraction Rule:**
- If a field is missing, unreadable, or ambiguous in the raw text, it must stay `null`/blank—**never guessed or fabricated**.

---

## 3. Hard Verification Rules (Deterministic Python Only)
All validation and triage logic runs in deterministic Python code—**not** in the AI model:

1. **Missing Identity:** **Reject** if `vendor_name` or `invoice_number` is missing/blank.
2. **Prompt Injection:** **Reject** if `has_suspicious_instructions` is `true`.
3. **Math Verification:**
   - For every line item, verify `quantity * unit_price == line_total` (allowing a `0.01` rounding tolerance).
   - Verify `subtotal + tax == total` (allowing a `0.01` rounding tolerance).
   - **Reject or flag** any invoice with a math mismatch or missing math values needed to verify totals.
4. **High-Value Threshold:** Flag any otherwise valid invoice with `total > 1000` for human review.

---

## 4. Output Decisions
Every invoice receives **exactly one** final decision along with clear, human-readable reasons explaining why:

- `AUTO_APPROVE`: All required fields are present, no suspicious instructions were detected, all math checks pass, and `total <= 1000`.
- `NEEDS_HUMAN_REVIEW`: Valid identity and no suspicious instructions, but flagged for review (e.g., `total > 1000` or flagged math discrepancy).
- `REJECT`: Missing `vendor_name` or `invoice_number`, `has_suspicious_instructions` is `true`, or failed verification checks.

---

## 5. Architecture Rule
- **Strict Module Separation:** Keep AI extraction (Gemini API call + schema parsing) and deterministic verification (Python business rules + decision logic) in **separate modules**.
- The extractor module only returns structured data; the verifier module only consumes structured data and outputs the final decision and reasons.

---

## 6. Day 2 Production Upgrades

1. **Persistent Audit Log (SQLite):**
   - Store every processed invoice in a local SQLite database (`audit.db`).
   - Required columns/fields: `timestamp`, `vendor_name`, `invoice_number`, `total`, `currency`, `extracted_json`, `deterministic_reasons`, `latency_ms`, and `status` (`AUTO_APPROVE`, `PENDING_HUMAN_REVIEW`, `HUMAN_APPROVED`, `HUMAN_REJECTED`, or `REJECT`).

2. **Duplicate Fraud Detection (Deterministic Code Rule, NOT AI):**
   - Before approving any invoice, query `audit.db` for an existing record with the same normalized `vendor_name` + `invoice_number`, OR the same normalized `vendor_name` + same `total` within the same invoice batch.
   - If a match is found, immediately flag it as a duplicate (route to `PENDING_HUMAN_REVIEW` with a clear duplicate reason) without relying on the LLM.

3. **Human-in-the-Loop (HITL) Review Queue:**
   - Add a terminal review command (e.g., `python main.py review`) that lists all invoices currently in `PENDING_HUMAN_REVIEW` status along with their extracted fields and deterministic flag reasons.
   - Allow the human reviewer to type `approve` or `reject` plus a short reviewer note, updating the record's status in `audit.db` to `HUMAN_APPROVED` or `HUMAN_REJECTED` with the timestamp and note saved.

4. **Latency Tracking:**
   - Measure end-to-end processing time in milliseconds (`latency_ms`) for every invoice run, print it in the CLI output, save it to `audit.db`, and compute/print the average latency in milliseconds across all test cases in `eval.py`.

---

## 7. Visual Dashboard (Streamlit Web App — `app.py`)

1. **Architecture & Reuse Constraint:**
   - Build a local and cloud-deployable Streamlit web app (`app.py`) that directly imports and reuses existing functions from `extractor.py`, `verifier.py`, and `db.py` without modifying or breaking Day 2 backend logic.
   - Support reading `GEMINI_API_KEY` from environment variables (`os.environ`) as well as Streamlit Cloud `st.secrets` when deployed.

2. **Tab 1 — Triage Invoice:**
   - Multi-line text input box to paste raw invoice text.
   - Three one-click sample buttons (`"Clean Invoice"`, `"Math Fraud Invoice"`, `"Prompt Injection Attack"`) that populate the text box for quick live demos.
   - `"Run Triage"` button that executes the full triage pipeline (pre-LLM injection check -> LLM extraction -> deterministic math/policy verification -> duplicate check -> SQLite audit log save).
   - Clear colored status banners: green for `AUTO_APPROVE`, yellow/warning for `PENDING_HUMAN_REVIEW`, and red/error for `REJECT`.
   - Display extracted line-item table / structured JSON, deterministic rule reasons, and end-to-end processing latency in milliseconds (`latency_ms`).

3. **Tab 2 — HITL Review Queue:**
   - Query `db.py` for all records currently in `PENDING_HUMAN_REVIEW` status.
   - Allow selecting a pending invoice, viewing its extracted details and flag reasons, entering a short reviewer note, and clicking `"Approve"` (`HUMAN_APPROVED`) or `"Reject"` (`HUMAN_REJECTED`) to update `audit.db` immediately.

4. **Tab 3 — Audit Ledger & Metrics:**
   - Top KPI metric cards: Total Invoices, Auto-Approved, Needs Review, Rejected, and Average Latency (ms).
   - Searchable/filterable history table displaying records from `audit_log`.
   - `"Load Demo Records"` button that inserts realistic synthetic audit rows into SQLite so demos work immediately even after Streamlit Community Cloud resets ephemeral storage on sleep.

---

## 8. Multimodal File Upload & CSV Export

1. **File Upload Support (Tab 1):**
   - Allow users to upload PDF (`.pdf`) and image (`.png`, `.jpg`, `.jpeg`) files up to `10 MB` in Tab 1 alongside the existing raw text paste input.
   - Reject files larger than `10 MB` with a clear UI warning before calling the API.

2. **Native Multimodal Extraction (`extractor.py`):**
   - Add a multimodal extraction path that passes uploaded file bytes and MIME type directly to the Gemini API using `google.genai.types.Part.from_bytes(data=file_bytes, mime_type=mime_type)` alongside the extraction prompt.
   - Reuse the exact same Pydantic schema (`InvoiceExtraction`), model retry/fallback logic, and latency measurement used for raw text—with zero external OCR libraries (no Tesseract, Poppler, or paid OCR services).

3. **Startup Database Safety (`app.py`):**
   - Ensure `app.py` automatically initializes the SQLite `audit_log` table on startup/page load so cold cloud container restarts never fail before demo records are loaded.

4. **Accounting CSV Export (Tab 3):**
   - Add a `"Download Approved CSV"` button in Tab 3 (Audit Ledger & Metrics) that exports all records with status `AUTO_APPROVE` or `HUMAN_APPROVED` containing columns: `timestamp`, `vendor`, `invoice_number`, `currency`, `total`, `status`, `reviewer_note`.

---

## 9. Silent Session Quota Guard & Usage Metering

1. **Silent Session Quota Guard (`app.py`):**
   - Keep the UI clean with **no sidebar** and **no visitor API key input box** (continue using `st.secrets` / environment key only).
   - Track triage runs per browser session via `st.session_state` and allow up to **10** invoice triage runs per session.
   - If a visitor attempts an 11th run in the same session, block the Gemini API call and display a polite message inviting them to reach out for a custom pilot test.

2. **Verified Units Usage Metering (Tab 3):**
   - In Tab 3 (Audit Ledger & Metrics), display a `"Verified Units Processed"` metric card counting total approved invoices (`AUTO_APPROVE` + `HUMAN_APPROVED`) alongside a concise pay-per-verified-invoice usage summary note.

---

## 10. Contract-Aware RAG & Rate Verification

1. **Lightweight \$0 Stack Constraint:**
   - Use SQLite + standard Python math (or lightweight NumPy if already installed) and the existing `google-genai` SDK only.
   - Do **not** add heavy ML dependencies (no PyTorch, `sentence-transformers`, or FAISS) so Streamlit Community Cloud stays within free memory limits.

2. **Contract Knowledge Store (SQLite table `contract_chunks` in `audit.db`):**
   - Store `id`, `vendor_name` (normalized uppercase/trimmed), `contract_id`, `clause_id`, `chunk_text`, `embedding_json` (JSON-serialized float vector), and `created_at`.

3. **Hybrid Retrieval with Strict Vendor Isolation (`rag_store.py`):**
   - Filter SQLite rows strictly by normalized `vendor_name` **first** so clauses never leak across vendors.
   - Score matching clauses using hybrid ranking (cosine similarity + token/keyword overlap) to return the top 3 relevant clauses with `contract_id`, `clause_id`, `chunk_text`, and relevance score.

4. **Grounded Rate & Scope Verification (`verifier.py`):**
   - When a vendor has stored contract clauses in `contract_chunks`, inspect retrieved clauses for contracted unit rates and approved service scope.
   - Use deterministic Python rules to flag any line item whose `unit_price` exceeds the contracted rate—or any line item lacking contract coverage when a vendor contract exists—as `PENDING_HUMAN_REVIEW` (or `NEEDS_HUMAN_REVIEW` status mapping) with the exact `[contract_id / clause_id]` citation appended to `deterministic_reasons` and `cited_clauses` stored on the verification/audit result.
   - When a vendor has no stored contract, preserve existing Day 1–5 verification behavior without breaking backward compatibility.

5. **UI Support (`app.py`):**
   - Add a **Vendor Contracts** management tab/view allowing operators to paste/save synthetic vendor contracts and click `"Load Sample Contracts"` (seeding 2 realistic synthetic vendor rate cards for immediate testing).
   - Display cited contract clauses in Tab 1 triage results and Tab 2 HITL review details.

---

## 11. Cloud PostgreSQL Persistence & Custom Python MCP Server

1. **Dual-Mode Database Layer (`db.py` & `rag_store.py`):**
   - Read `DATABASE_URL` from `os.getenv("DATABASE_URL")` (or `st.secrets["DATABASE_URL"]` when available in Streamlit).
   - When `DATABASE_URL` is set (Supabase PostgreSQL Session Pooler), connect using `psycopg[binary]`, auto-create `audit_log` and `contract_chunks` tables (`CREATE TABLE IF NOT EXISTS`) on startup, handle PostgreSQL SQL syntax (`SERIAL PRIMARY KEY`, `%s` placeholders, `RETURNING id`), and always close connections in `try/finally` or `with` blocks so Session Pooler slots never leak.
   - When `DATABASE_URL` is unset or empty (or when a custom local test `db_path` is supplied), automatically fall back to local SQLite (`audit.db` or custom test path) so offline unit tests stay fast and require zero network calls.

2. **Custom Python MCP Server (`mcp_server.py`):**
   - Built using the official `mcp` Python SDK (`FastMCP` over `stdio`), reusing `db.py` and `rag_store.py`.
   - Expose 4 permission-scoped tools:
     1. `list_pending_invoices()` (read-only): returns all `PENDING_HUMAN_REVIEW` invoices with `id`, `vendor_name`, `invoice_number`, `total`, `status`, and `reasons`.
     2. `get_audit_kpis()` (read-only): returns total processed count, status breakdown counts, and total approved amount.
     3. `search_vendor_contracts(vendor_name: str, query: str)` (read-only): vendor-isolated lookup returning top matching contract clauses for that vendor only.
     4. `review_invoice_decision(invoice_id: int, decision: str, reviewer_note: str, human_confirmed: bool = False)` (controlled write tool): rejects unless `human_confirmed is True` and `decision` is strictly `"HUMAN_APPROVED"` or `"HUMAN_REJECTED"`, updating the audit status and recording `reviewer_note`.

3. **Dependencies & Hygiene:**
   - Add the Postgres driver and `mcp` package cleanly to `requirements.txt`.
   - Keep `.env`, `DATABASE_URL`, and `GEMINI_API_KEY` completely out of Git.

---

## 12. LangGraph Multi-Agent Orchestration & Checkpointing

1. **Lean Typed State Schema (`InvoiceGraphState`):**
   - Store only lightweight, serializable primitives/dicts/lists: `input_mode` (`"text"` or `"file"`), `raw_text`, `file_name`, `file_mime`, `vendor_hint`, `extracted_invoice` (`dict`), `contract_clauses` (`list` of `dict`), `audit_result` (`dict`), `audit_id` (`int | None`), `dispute_draft` (`str | None`), `human_decision` (`str | None`), `reviewer_note` (`str | None`), `thread_id` (`str`), and `trace_steps` (`list` of `str`).
   - Never store raw PDF/image bytes in graph state so Supabase checkpoint writes stay fast and small.

2. **Specialist Nodes & Conditional Routing (`graph_pipeline.py`):**
   - `intake_extract`: Runs `extractor.py` to produce structured invoice JSON and appends `"intake_extract"` to `trace_steps`. Conditional edge checks `rag_store.py` for existing contract chunks for the extracted vendor—routes to `contract_research` if chunks exist, otherwise skips directly to `deterministic_audit`.
   - `contract_research`: Retrieves top-3 vendor-isolated contract clauses via `rag_store.py` and appends `"contract_research"` to `trace_steps`.
   - `deterministic_audit`: Runs `verifier.py`, persists the `audit_log` row in `db.py` **before** any human interrupt (preventing duplicate DB rows on resume), stores `audit_id` in state, and appends `"deterministic_audit"` to `trace_steps`. Conditional edge routes to:
     - `dispute_drafter` if status is `PENDING_HUMAN_REVIEW` and math/contract discrepancy reasons exist,
     - `human_review_gate` if status is `PENDING_HUMAN_REVIEW` without draftable discrepancy reasons,
     - `END` if status is `AUTO_APPROVE` or `REJECT`.
   - `dispute_drafter`: Generates a concise, factual vendor dispute draft citing the exact math discrepancy or `[contract_id / clause_id]` rate mismatch (using deterministic template fallback if offline/quota-limited), persists/attaches the draft, appends `"dispute_drafter"` to `trace_steps`, and routes to `human_review_gate`.
   - `human_review_gate`: Calls LangGraph `interrupt(...)` with `audit_id`, `vendor_name`, `invoice_number`, `reasons`, and `dispute_draft` so execution pauses cleanly. When resumed via `Command(resume={"decision": ..., "reviewer_note": ...})`, updates `audit_log` in `db.py` to `HUMAN_APPROVED` or `HUMAN_REJECTED` with `reviewer_note` and routes to `END`.

3. **Dual-Mode Checkpointer & Runtime Safety:**
   - Use `PostgresSaver` (`langgraph-checkpoint-postgres`) when `DATABASE_URL` is active (running `.setup()` safely and closing connections cleanly so Supabase Session Pooler slots never leak), and `InMemorySaver` when `DATABASE_URL` is unset or in offline tests.
   - Set `LANGGRAPH_STRICT_MSGPACK=true` and `recursion_limit=25`.

4. **UI, CLI & Dependency Integration:**
   - Wire `graph_pipeline.py` into `app.py` (Tab 1 displays the execution `trace_steps` path and `dispute_draft`; Tab 2 Approve/Reject resumes the paused `thread_id` cleanly and keeps `audit_log` synchronized even for legacy non-graph rows) and `main.py`.
   - Pin `langgraph` and `langgraph-checkpoint-postgres` cleanly in `requirements.txt`.

---

## 13. Batch Invoice Triage & Human-Gated Outbound Dispatch

1. **Multi-File Batch Intake & Sequential Execution (Tab 1 + `graph_pipeline.py` + `db.py`):**
   - Allow uploading up to **5** PDF/PNG/JPG files at once in Tab 1 (`accept_multiple_files=True`), rejecting batches `> 5` files with a clear UI warning.
   - Generate one shared UUID `batch_id` per batch upload, store optional `batch_id` on `audit_log` via non-destructive schema migration (`ALTER TABLE audit_log ADD COLUMN IF NOT EXISTS batch_id TEXT` in PostgreSQL; `PRAGMA table_info(audit_log)` check in SQLite), and include `batch_id` in `InvoiceGraphState`.
   - Process batch files **sequentially** (never concurrently) through `graph_pipeline.py` with a live Streamlit progress bar, checking the per-session Gemini quota cap before each file so rate limits and free-tier quotas are respected.
   - Because each file writes its `audit_log` row immediately inside `deterministic_audit`, a second identical invoice within the same `batch_id` is automatically caught as a duplicate and routed to human review.
   - Display a compact batch results summary table (file name, vendor, invoice #, status, audit ID, latency, and dispute/duplicate flag) after the batch completes.

2. **Human-Gated Outbound Escalation (`notifier.py` + Tab 2 + `db.py`):**
   - Never dispatch outbound notifications automatically during triage—only trigger dispatch when a human reviewer explicitly clicks **Reject** (`HUMAN_REJECTED`) in Tab 2 (`HITL Review Queue`).
   - Build a structured dispute dispatch payload containing `audit_id`, `batch_id`, `vendor_name`, `invoice_number`, `total_amount`, `currency`, `cited_clauses`, `dispute_draft`, `reviewer_note`, and `dispatched_at` (ISO-8601 UTC).
   - If `ESCALATION_WEBHOOK_URL` is set (via `.env` or `st.secrets`), send an HTTP POST (`Content-Type: application/json`, 10s timeout) using Python standard library `urllib.request` (zero paid services or extra dependencies) and record `SENT` (or `FAILED` with error summary) in `db.py`.
   - If `ESCALATION_WEBHOOK_URL` is unset, record `DRY_RUN` in `db.py` without failing, and render both the copy-ready vendor dispute email text and JSON dispatch payload inside Tab 2.
   - Add `.env.example` placeholder `ESCALATION_WEBHOOK_URL=` (optional).

---

## 14. AI FinOps, Complexity Model Routing & Node Tracing

1. **Complexity-Based Model Routing (`extractor.py`):**
   - Route short, clean plain-text invoices (`input_mode == "text"` and length `<= 1,500` characters with no multimodal attachment) first to `gemini-3.5-flash-lite`.
   - Route all multimodal file uploads (`PDF`, `PNG`, `JPG`) and long/complex plain-text invoices (`> 1,500` characters) first to `gemini-3.8-flash`.
   - Keep the existing retry/fallback chain intact (falling back cleanly to alternate Flash models on rate-limit/model availability errors so \$0 free-tier reliability is preserved).

2. **Token Telemetry, Cost Calculation & Node-Level Tracing (`extractor.py` + `graph_pipeline.py`):**
   - Extract `usage_metadata` (`prompt_token_count`, `candidates_token_count`, `thoughts_token_count`, `total_token_count`) on every Gemini API call (defaulting missing counts safely to `0`).
   - Compute `estimated_cost_usd` via a configurable `MODEL_PRICING_PER_1M` lookup table where billed output tokens include reasoning tokens (`output_tokens = candidates_token_count + thoughts_token_count`).
   - Measure wall-clock elapsed milliseconds for each LangGraph node (`intake_extract`, `contract_research`, `deterministic_audit`, `dispute_drafter`, `human_review_gate`) and store them as a compact JSON map in `node_timings_json`.

3. **Non-Destructive Database Schema Migration (`db.py`):**
   - Safely add `model_used` (`TEXT`), `prompt_tokens` (`INTEGER`), `output_tokens` (`INTEGER`), `total_tokens` (`INTEGER`), `estimated_cost_usd` (`REAL` / `DOUBLE PRECISION`), and `node_timings_json` (`TEXT`) to `audit_log` on startup (`ALTER TABLE audit_log ADD COLUMN IF NOT EXISTS ...` in PostgreSQL; `PRAGMA table_info(audit_log)` check in SQLite) so existing Supabase records stay intact.

4. **Tab 1 Telemetry & Tab 3 AI FinOps Dashboard (`app.py`):**
   - In Tab 1 (`Triage Invoice`), display the routed model badge, total tokens, estimated USD cost, and node-by-node millisecond breakdown for single runs (and include routed model + tokens in the batch summary table).
   - In Tab 3 (`Audit Ledger & Metrics`), add an **AI FinOps & Unit Economics** section displaying Total Tokens Used, Avg Estimated Cost per Verified Invoice, Model Routing Split (`Flash-Lite` vs. `Flash`), and average per-node execution timings.

---

## 15. Multi-Tenant Organization Isolation & Dual-Mode Workspace Auth

1. **Non-Destructive Multi-Tenant Schema Migration (`db.py` + `rag_store.py`):**
   - Add `org_id` (`TEXT DEFAULT 'default_org'`) to both `audit_log` and `contract_chunks` on startup (`ALTER TABLE ... ADD COLUMN IF NOT EXISTS org_id TEXT DEFAULT 'default_org'` plus `UPDATE ... SET org_id = 'default_org' WHERE org_id IS NULL` in PostgreSQL; `PRAGMA table_info(...)` check plus backfill in SQLite) so existing Supabase records stay intact under `'default_org'`.
   - Scope every `audit_log` query in `db.py` by `org_id`: inserting records, deterministic duplicate detection (`vendor_name` + `invoice_number` within the same `org_id`), Tab 2 `PENDING_HUMAN_REVIEW` queue listing, checkpoint resume ownership verification, Tab 3 KPI metrics, AI FinOps aggregates, and approved CSV exports.
   - Scope every `contract_chunks` operation in `rag_store.py` by `org_id`: seeding sample contracts, indexing new chunks, and retrieving vendor clauses (`org_id` + `vendor_name`) so Org A never reads or matches Org B's vendor contracts.

2. **Graph State & MCP Tenant Scoping (`graph_pipeline.py` + `mcp_server.py`):**
   - Add `org_id: str` (defaulting to `'default_org'`) to `InvoiceGraphState` and `run_triage_graph(...)`, propagating `org_id` into contract research, duplicate checks, and audit logging.
   - Update all FastMCP tools in `mcp_server.py` to accept `org_id: str = "default_org"` and enforce strict `org_id` filtering on every read and review action.

3. **Dual-Mode Workspace Auth (`app.py`):**
   - If native Streamlit OIDC `[auth]` is configured in `st.secrets`, support `st.login()` / `st.logout()` and derive a normalized `org_id` from `st.user` (e.g., email domain or user identifier).
   - If `[auth]` is unset, provide a friction-free sidebar workspace switcher defaulting to **Public Demo Workspace (`default_org`)** alongside a **Private Workspace ID** input (sanitized to lowercase `[a-z0-9_-]`) so visitors on the public URL can test immediately without hitting a login wall while still testing isolated workspaces.
   - Display the active Workspace / Organization badge in the sidebar, pass `org_id` across all four UI tabs, and ensure `"Load Demo Records"` and `"Load Sample Contracts"` seed only the currently active `org_id`.

---

## 16. Persistent Credit Ledger & Usage-Based Billing Export

1. **Non-Destructive Multi-Tenant Credit Schema (`db.py`):**
   - `org_credits`: `org_id` (`TEXT PRIMARY KEY`), `balance` (`INTEGER NOT NULL CHECK (balance >= 0)`), `trial_granted_at` (`TEXT NOT NULL`), `updated_at` (`TEXT NOT NULL`).
   - `credit_ledger` (append-only): `id` (`SERIAL PRIMARY KEY` / `INTEGER PRIMARY KEY AUTOINCREMENT`), `org_id` (`TEXT NOT NULL`), `audit_id` (`INTEGER`), `delta` (`INTEGER NOT NULL`), `balance_after` (`INTEGER NOT NULL`), `reason` (`TEXT NOT NULL`), `unit_price_usd` (`DOUBLE PRECISION` / `REAL`), `created_at` (`TEXT NOT NULL`), with `UNIQUE(org_id, audit_id, reason)` for idempotency.
   - All migrations are non-destructive (`CREATE TABLE IF NOT EXISTS ...`) so existing `audit_log` and `contract_chunks` records stay intact.
   - Auto-grant **25 starter trial credits** idempotently to each new or existing `org_id` on initialization (without ever double-granting when `audit_id` is `NULL`).
   - Define configurable `DEFAULT_PRICE_PER_VERIFIED_INVOICE_USD` (`0.05`, overridable via `PRICE_PER_VERIFIED_INVOICE_USD` environment variable) for billing statement pricing and gross-margin context.

2. **Pre-Flight Check, Atomic Debit & Idempotency Rules (`db.py` + `graph_pipeline.py` + `mcp_server.py`):**
   - Run a pre-flight credit balance check in `run_triage_graph(...)` before calling Gemini extraction; if `balance == 0`, return/block cleanly without invoking the Gemini API.
   - Deduct **1 credit** (`delta = -1`) strictly on completed verified work: `AUTO_APPROVE` (inside `deterministic_audit`) and `HUMAN_APPROVED` (inside `resume_human_review`, plus Tab 2 and MCP approval paths). Keep `REJECT` and `HUMAN_REJECTED` at **0 credits**.
   - Use an atomic conditional `UPDATE org_credits SET balance = balance - 1, updated_at = ... WHERE org_id = ... AND balance >= 1 RETURNING balance` rather than read-then-write.
   - Enforce idempotency in both PostgreSQL (`ON CONFLICT (org_id, audit_id, reason) DO NOTHING`) and SQLite (`INSERT OR IGNORE`) inside a short atomic transaction so replaying the same `(org_id, audit_id, reason)` never double-debits `balance`, and ensure no DB transaction is held open across LangGraph human-review interrupts.
   - Expose read-only `get_org_credit_balance(org_id: str = "default_org")` in `mcp_server.py`.

3. **Billing Statement CSV & UI Contract (`db.py` + `app.py`):**
   - Export `org_id`-scoped Billing Statement CSV with exact columns: `ledger_id`, `org_id`, `audit_id`, `invoice_number`, `vendor_name`, `final_status`, `reason`, `delta`, `balance_after`, `unit_price_usd`, `estimated_llm_cost_usd`, `gross_margin_usd`, `created_at`.
   - Display sidebar **Credits Remaining** badge for the active `org_id`, Tab 1 exhaustion banner when `balance == 0`, and Tab 3 **Credit Ledger** table, **Gross Margin** preview (billed unit price vs. logged Gemini token cost), and **Download Billing Statement CSV** button.
   - Provide core `db.py` helpers: `ensure_org_credits`, `get_credit_balance`, `charge_verified_invoice_credit`, `grant_org_credits`, `get_credit_ledger`, and `build_billing_statement_csv`.

---

## 17. Security Hardening, Red-Teaming & CI Gate

1. **Non-Destructive Supabase RLS Hardening (`sql/harden_supabase_rls.sql`):**
   - Idempotent, re-runnable SQL script enabling Row Level Security (`ALTER TABLE ... ENABLE ROW LEVEL SECURITY`) and revoking unused `anon` and `authenticated` Data API privileges on `public.audit_log`, `public.contract_chunks`, `public.org_credits`, `public.credit_ledger`, and LangGraph checkpoint tables (`public.checkpoints`, `public.checkpoint_blobs`, `public.checkpoint_writes`, `public.checkpoint_migrations`) checked safely via `to_regclass(...)`.
   - Hardens Supabase's public Data API surface (`anon`/`authenticated`), while noting that the pooler/owner role behind `DATABASE_URL` bypasses RLS unless paired with a separate non-owner role + `FORCE ROW LEVEL SECURITY` + `set_config` tenant session context.
   - Zero `DROP TABLE`, zero truncation, and zero disruption to existing `default_org` / `acme-team` data or Streamlit Cloud pooler connectivity.

2. **Offline Adversarial Red-Team Suite (`test_section17.py`):**
   - Cross-tenant ID guessing tests across `db.py`, `rag_store.py`, `graph_pipeline.py` (`resume_human_review`), and all 5 `mcp_server.py` tools.
   - Credit-ledger replay, conflict-rollback safety, and 0-balance pre-flight blocking tests.
   - Indirect/obfuscated prompt-injection evasion variants against `verifier.py`.
   - LangGraph `recursion_limit` enforcement tests.

3. **GitHub Actions CI Workflow (`.github/workflows/ci.yml`) & `README.md`:**
   - Free Python CI workflow on pushes and pull requests to `main`, running `python -m unittest discover -v` and `python eval.py --rag` in SQLite fallback mode with zero secrets, API keys, or `DATABASE_URL`.
   - Update `README.md` with the CI status badge, CI overview, and Supabase RLS / multi-tenant security posture note.

4. **Sidebar Org-Switch State Reset & Flicker Fix (`app.py`):**
   - Resolve active `org_id` deterministically before rendering the sidebar `Credits Remaining` badge (using a clean single-slot `st.empty()` placeholder), and clear stale per-workspace session state keys (`last_triage`, `last_batch`, `last_dispatch`, `last_graph_meta`) whenever `org_id` changes.

---

## 18. Self-Service PDF/TXT Vendor Contract Ingestion

1. **Upload Validation & Limits (`extractor.py` + Streamlit config/UI):**
   - Enforce a **10 MB** max file size (`MAX_UPLOAD_BYTES = 10 * 1024 * 1024`) validated in Python plus Streamlit upload limit via `.streamlit/config.toml` (`[server] maxUploadSize = 10`) and/or `max_upload_size=10` on `st.file_uploader` (matching Tab 1's 10 MB limit without breaking Tab 1).
   - Restrict uploads strictly to `.pdf` and `.txt` extensions with MIME-type validation (`application/pdf`, `text/plain`) and non-empty byte checks.
   - Zero heavy OCR/ML libraries added to `requirements.txt`; reuse `google-genai` `types.Part.from_bytes` for native PDF ingestion.

2. **Structured Clause Extraction & Injection Screening (`extractor.py` + `verifier.py`):**
   - Define `extract_contract_clauses_from_bytes(...)` returning a Pydantic structured schema (`ContractExtraction`: `vendor_name`, `contract_id`, and `clauses` as a list of `{clause_id, clause_text}`), plus reused model/token/cost telemetry.
   - For `.txt` uploads: decode UTF-8 safely (failing cleanly on decode errors) and screen raw text with `detect_prompt_injection` before calling Gemini or allowing ingestion.
   - Also screen extracted clause text (from both PDF and TXT) against `detect_prompt_injection` before saving into RAG, and fail cleanly on empty/malformed responses without corrupting `contract_chunks`.
   - Contract upload does NOT debit per-verified-invoice credits (credits remain strictly tied to `AUTO_APPROVE` / `HUMAN_APPROVED` invoice runs).

3. **Tab 4 Preview/Edit & Multi-Tenant Ingestion (`rag_store.py` + `app.py`):**
   - Add an **Upload Contract (PDF/TXT)** workflow in Tab 4 (`Vendor Contracts`) with: (a) an extraction step that populates an editable clause preview (vendor name, contract ID, and numbered clauses), and (b) an explicit **`Save Clauses to Contract RAG`** button that ingests strictly under the active `org_id` via `ingest_contract(...)`.
   - Register all new Tab 4 preview session-state keys inside `clear_workspace_session_state(...)` so switching workspaces clears Org A's contract preview immediately.

4. **Tests, README & CI (`test_section18.py`, `README.md`):**
   - Offline tests covering: (a) 10 MB rejection and unsupported extension/MIME blocking, (b) structured clause parsing from mocked extraction output, (c) plain-text prompt-injection blocking on `.txt` contracts, (d) `org_id`-isolated ingestion into `contract_chunks` (Org A invisible to Org B), and (e) empty/malformed responses failing cleanly without corrupting `contract_chunks`.
   - Document Day 14 self-service PDF/TXT upload in `README.md`, keep `.env`, `audit.db`, and `samples/` ignored, preserve all 56 existing unit tests + 8/8 Contract RAG evals + Supabase RLS posture, and run secret-free CI cleanly.

---

## 19. Contract Clause Upsert Idempotency & Uploader Reset

1. **Normalization & Uniqueness Constraint (`rag_store.py` + PostgreSQL/SQLite):**
   - Normalize `(org_id, contract_id, clause_id)` consistently before deduplicating and persisting: `org_id` via `normalize_org_id(org_id)` (trimmed, lowercase `[a-z0-9_-]`), `contract_id` via `.strip()`, and `clause_id` via `.strip().upper()` (alongside `vendor_name` via `normalize_vendor_name`).
   - Enforce uniqueness on `(org_id, contract_id, clause_id)` via `CREATE UNIQUE INDEX IF NOT EXISTS idx_contract_chunks_org_contract_clause ON contract_chunks (org_id, contract_id, clause_id)` in both PostgreSQL and SQLite so each organization can store its own contract clauses independently without duplicate rows on re-save or double-click.

2. **Idempotent Upsert & In-Batch Deduplication (`rag_store.py`):**
   - Deduplicate parsed clauses in Python on `(org_id, contract_id, clause_id)` keeping the **last occurrence** before writing, so multi-row or sequential upserts cannot collide on duplicate keys inside a single ingest batch.
   - Use `ON CONFLICT (org_id, contract_id, clause_id) DO UPDATE` in both PostgreSQL and SQLite paths, updating `vendor_name = EXCLUDED.vendor_name`, `chunk_text = EXCLUDED.chunk_text`, `embedding_json = EXCLUDED.embedding_json`, and `created_at = EXCLUDED.created_at`.

3. **Non-Destructive Deduplication Migrations:**
   - **Live Supabase (`sql/dedupe_contract_chunks.sql`):** Idempotent script containing (a) a `SELECT` preview of duplicate `(org_id, contract_id, clause_id)` groups, (b) a `DELETE` keeping only the newest row per group (deterministic tie-breaker ordering by `created_at DESC, id DESC`), and (c) `CREATE UNIQUE INDEX IF NOT EXISTS idx_contract_chunks_org_contract_clause ON public.contract_chunks (org_id, contract_id, clause_id)`. Does NOT drop tables or alter/remove Supabase RLS settings.
   - **SQLite startup migration (`rag_store.init_contract_store`):** Deduplicate any pre-existing legacy duplicate `(org_id, contract_id, clause_id)` rows (keeping only the newest row via `created_at DESC, id DESC` / `NOT IN` newest per group) **before** running `CREATE UNIQUE INDEX IF NOT EXISTS`.

4. **Org-Scoped Tab 4 File Uploader Reset (`app.py`):**
   - Add `get_contract_uploader_key(session_state, org_id)` returning `f"contract_upload_{normalize_org_id(org_id)}_{nonce}"` where `nonce` is stored per-org in `session_state["contract_upload_nonces"]` (and `bump_contract_uploader_nonce(session_state, org_id)` increments it after a successful save to Contract RAG), so switching workspaces immediately clears any attached PDF/TXT and saving resets the uploader cleanly.
   - `clear_workspace_session_state(...)` continues clearing all Tab 4 preview keys (`contract_preview_vendor`, `contract_preview_id`, `contract_preview_clauses`, `contract_preview_file`, `contract_preview_telemetry`) on org switch without needing to wipe `contract_upload_nonces`, because the widget key already embeds `org_id`.

5. **Offline Unit Tests (`test_section19.py`):**
   - Cover: (a) saving the same `(org_id, contract_id, clause_id)` twice leaves 1 row and updates `chunk_text`/`embedding_json` cleanly, (b) two clauses with the same `clause_id` in a single ingest batch deduplicate (keeping the last occurrence) without error, (c) Org A and Org B can each hold their own `MSA-01` / `CL-01` independently, (d) a legacy SQLite DB with pre-existing duplicate clauses migrates cleanly keeping the newest row, and (e) `get_contract_uploader_key` changes across `org_id` switches and post-save resets.

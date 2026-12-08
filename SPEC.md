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

"""Dual-mode SQLite / PostgreSQL audit log and deterministic duplicate detection."""

import csv
import io
import json
import os
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Literal, Optional

from dotenv import load_dotenv

DEFAULT_DB_PATH = Path(__file__).with_name("audit.db")
DEFAULT_ORG_ID = "default_org"
TRIAL_CREDITS = 25
DEFAULT_PRICE_PER_VERIFIED_INVOICE_USD = 0.05

AuditStatus = Literal[
    "AUTO_APPROVE",
    "PENDING_HUMAN_REVIEW",
    "HUMAN_APPROVED",
    "HUMAN_REJECTED",
    "REJECT",
]


def _get_database_url() -> str:
    """Return normalized DATABASE_URL when set, without overriding explicit env changes."""
    load_dotenv(override=False)
    url = (os.getenv("DATABASE_URL") or "").strip()
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://") :]
    return url


def is_postgres_mode(db_path: Path | str = DEFAULT_DB_PATH) -> bool:
    """Use PostgreSQL when DATABASE_URL is set and no custom local db_path overrides it."""
    return Path(db_path) == DEFAULT_DB_PATH and bool(_get_database_url())


def get_storage_backend(db_path: Path | str = DEFAULT_DB_PATH) -> str:
    """Return human-readable active storage backend label."""
    return "PostgreSQL (Supabase)" if is_postgres_mode(db_path) else "SQLite (Local)"


def sql_placeholder(db_path: Path | str = DEFAULT_DB_PATH) -> str:
    """Return parameter placeholder for the active SQL dialect."""
    return "%s" if is_postgres_mode(db_path) else "?"


def normalize_text(value: Optional[str]) -> str:
    """Normalize text for deterministic matching (lowercase, collapsed whitespace)."""
    if not value:
        return ""
    return " ".join(value.strip().lower().split())


def normalize_org_id(org_id: Optional[str]) -> str:
    """Sanitize org_id to lowercase [a-z0-9_-], falling back to 'default_org'."""
    if not org_id:
        return DEFAULT_ORG_ID
    cleaned = re.sub(r"[^a-z0-9_-]", "", org_id.strip().lower())
    return cleaned or DEFAULT_ORG_ID


@contextmanager
def open_connection(db_path: Path | str = DEFAULT_DB_PATH) -> Iterator[object]:
    """Open and cleanly close a PostgreSQL or SQLite connection."""
    if is_postgres_mode(db_path):
        import psycopg
        from psycopg.rows import dict_row

        conn = psycopg.connect(_get_database_url(), row_factory=dict_row)
    else:
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row

    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Create the audit_log table if it does not already exist."""
    if is_postgres_mode(db_path):
        with open_connection(db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_log (
                    id SERIAL PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    vendor_name TEXT,
                    invoice_number TEXT,
                    total DOUBLE PRECISION,
                    currency TEXT,
                    extracted_json TEXT NOT NULL,
                    deterministic_reasons TEXT NOT NULL,
                    latency_ms DOUBLE PRECISION NOT NULL,
                    status TEXT NOT NULL,
                    batch_id TEXT,
                    reviewer_note TEXT,
                    reviewed_at TEXT,
                    cited_clauses TEXT,
                    thread_id TEXT,
                    dispute_draft TEXT,
                    dispatch_status TEXT,
                    model_used TEXT,
                    prompt_tokens INTEGER,
                    output_tokens INTEGER,
                    total_tokens INTEGER,
                    estimated_cost_usd DOUBLE PRECISION,
                    node_timings_json TEXT,
                    org_id TEXT DEFAULT 'default_org'
                )
                """
            )
            pg_migrations = (
                ("cited_clauses", "TEXT"),
                ("thread_id", "TEXT"),
                ("dispute_draft", "TEXT"),
                ("batch_id", "TEXT"),
                ("dispatch_status", "TEXT"),
                ("model_used", "TEXT"),
                ("prompt_tokens", "INTEGER"),
                ("output_tokens", "INTEGER"),
                ("total_tokens", "INTEGER"),
                ("estimated_cost_usd", "DOUBLE PRECISION"),
                ("node_timings_json", "TEXT"),
                ("org_id", "TEXT DEFAULT 'default_org'"),
            )
            for col_name, col_type in pg_migrations:
                conn.execute(
                    f"ALTER TABLE audit_log ADD COLUMN IF NOT EXISTS {col_name} {col_type}"
                )
            conn.execute(
                "UPDATE audit_log SET org_id = 'default_org' WHERE org_id IS NULL"
            )
        return

    with open_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                vendor_name TEXT,
                invoice_number TEXT,
                total REAL,
                currency TEXT,
                extracted_json TEXT NOT NULL,
                deterministic_reasons TEXT NOT NULL,
                latency_ms REAL NOT NULL,
                status TEXT NOT NULL,
                batch_id TEXT,
                reviewer_note TEXT,
                reviewed_at TEXT,
                cited_clauses TEXT,
                thread_id TEXT,
                dispute_draft TEXT,
                dispatch_status TEXT,
                model_used TEXT,
                prompt_tokens INTEGER,
                output_tokens INTEGER,
                total_tokens INTEGER,
                estimated_cost_usd REAL,
                node_timings_json TEXT,
                org_id TEXT DEFAULT 'default_org'
            )
            """
        )
        existing_cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(audit_log)").fetchall()
        }
        sqlite_migrations = (
            ("cited_clauses", "TEXT"),
            ("thread_id", "TEXT"),
            ("dispute_draft", "TEXT"),
            ("batch_id", "TEXT"),
            ("dispatch_status", "TEXT"),
            ("model_used", "TEXT"),
            ("prompt_tokens", "INTEGER"),
            ("output_tokens", "INTEGER"),
            ("total_tokens", "INTEGER"),
            ("estimated_cost_usd", "REAL"),
            ("node_timings_json", "TEXT"),
            ("org_id", "TEXT DEFAULT 'default_org'"),
        )
        for col_name, col_type in sqlite_migrations:
            if col_name not in existing_cols:
                conn.execute(f"ALTER TABLE audit_log ADD COLUMN {col_name} {col_type}")
        conn.execute(
            "UPDATE audit_log SET org_id = 'default_org' WHERE org_id IS NULL"
        )


def find_duplicate(
    vendor_name: Optional[str],
    invoice_number: Optional[str],
    total: Optional[float],
    batch_id: Optional[str] = None,
    org_id: str = DEFAULT_ORG_ID,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> Optional[str]:
    """Check audit_log for a duplicate vendor+invoice_number or batch vendor+total within org_id."""
    init_db(db_path)
    norm_vendor = normalize_text(vendor_name)
    norm_inv = normalize_text(invoice_number)
    if not norm_vendor:
        return None

    clean_org = normalize_org_id(org_id)
    ph = sql_placeholder(db_path)
    with open_connection(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT id, vendor_name, invoice_number, total, batch_id
            FROM audit_log
            WHERE org_id = {ph} AND vendor_name IS NOT NULL
            """,
            (clean_org,),
        ).fetchall()

    for row in rows:
        if normalize_text(row["vendor_name"]) != norm_vendor:
            continue
        if norm_inv and normalize_text(row["invoice_number"]) == norm_inv:
            return (
                f"Duplicate detected: matching vendor_name and invoice_number "
                f"already exists in audit.db (record #{row['id']})."
            )
        if (
            batch_id is not None
            and row["batch_id"] == batch_id
            and total is not None
            and row["total"] is not None
            and round(abs(float(row["total"]) - float(total)), 6) <= 0.01
        ):
            return (
                f"Duplicate detected in batch '{batch_id}': matching vendor_name "
                f"and total ({total:.2f}) already exists in audit.db (record #{row['id']})."
            )
    return None


def log_audit_record(
    vendor_name: Optional[str],
    invoice_number: Optional[str],
    total: Optional[float],
    currency: Optional[str],
    extracted_json: str,
    deterministic_reasons: list[str],
    latency_ms: float,
    status: AuditStatus,
    batch_id: Optional[str] = None,
    cited_clauses: Optional[list[dict]] = None,
    thread_id: Optional[str] = None,
    dispute_draft: Optional[str] = None,
    model_used: Optional[str] = None,
    prompt_tokens: int = 0,
    output_tokens: int = 0,
    total_tokens: int = 0,
    estimated_cost_usd: float = 0.0,
    node_timings: Optional[dict[str, float]] = None,
    org_id: str = DEFAULT_ORG_ID,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> int:
    """Insert a processed invoice record into audit_log and return its row ID."""
    init_db(db_path)
    timestamp = datetime.now(timezone.utc).isoformat()
    reasons_json = json.dumps(deterministic_reasons)
    cited_json = json.dumps(cited_clauses or [])
    timings_json = json.dumps(node_timings or {})
    clean_org = normalize_org_id(org_id)
    ph = sql_placeholder(db_path)
    returning = " RETURNING id" if is_postgres_mode(db_path) else ""

    with open_connection(db_path) as conn:
        cursor = conn.execute(
            f"""
            INSERT INTO audit_log (
                timestamp, vendor_name, invoice_number, total, currency,
                extracted_json, deterministic_reasons, latency_ms, status, batch_id,
                cited_clauses, thread_id, dispute_draft,
                model_used, prompt_tokens, output_tokens, total_tokens,
                estimated_cost_usd, node_timings_json, org_id
            )
            VALUES ({", ".join([ph] * 20)}){returning}
            """,
            (
                timestamp,
                vendor_name,
                invoice_number,
                total,
                currency,
                extracted_json,
                reasons_json,
                latency_ms,
                status,
                batch_id,
                cited_json,
                thread_id,
                dispute_draft,
                model_used,
                prompt_tokens,
                output_tokens,
                total_tokens,
                estimated_cost_usd,
                timings_json,
                clean_org,
            ),
        )
        if is_postgres_mode(db_path):
            return int(cursor.fetchone()["id"])
        return int(cursor.lastrowid)


def update_audit_node_timings(
    record_id: int,
    node_timings: dict[str, float],
    db_path: Path | str = DEFAULT_DB_PATH,
) -> None:
    """Update node_timings_json on an existing audit_log record."""
    init_db(db_path)
    ph = sql_placeholder(db_path)
    with open_connection(db_path) as conn:
        conn.execute(
            f"UPDATE audit_log SET node_timings_json = {ph} WHERE id = {ph}",
            (json.dumps(node_timings), record_id),
        )


def update_audit_dispute_draft(
    record_id: int,
    dispute_draft: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> None:
    """Attach a generated vendor dispute draft to an existing audit_log record."""
    init_db(db_path)
    ph = sql_placeholder(db_path)
    with open_connection(db_path) as conn:
        conn.execute(
            f"UPDATE audit_log SET dispute_draft = {ph} WHERE id = {ph}",
            (dispute_draft, record_id),
        )


def update_dispatch_status(
    audit_id: int,
    dispatch_status: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> None:
    """Persist outbound dispute dispatch status (DRY_RUN, SENT, or FAILED)."""
    init_db(db_path)
    ph = sql_placeholder(db_path)
    with open_connection(db_path) as conn:
        conn.execute(
            f"UPDATE audit_log SET dispatch_status = {ph} WHERE id = {ph}",
            (dispatch_status, audit_id),
        )


def get_price_per_verified_invoice_usd() -> float:
    """Return configured unit price per verified invoice with safe float fallback."""
    load_dotenv(override=False)
    raw = (os.getenv("DEFAULT_PRICE_PER_VERIFIED_INVOICE_USD") or "").strip()
    if not raw:
        return DEFAULT_PRICE_PER_VERIFIED_INVOICE_USD
    try:
        return float(raw)
    except ValueError:
        return DEFAULT_PRICE_PER_VERIFIED_INVOICE_USD


def init_credit_tables(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Non-destructively create org_credits and credit_ledger tables if missing."""
    pg_mode = is_postgres_mode(db_path)
    id_col = "SERIAL PRIMARY KEY" if pg_mode else "INTEGER PRIMARY KEY AUTOINCREMENT"
    float_col = "DOUBLE PRECISION" if pg_mode else "REAL"
    with open_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS org_credits (
                org_id TEXT PRIMARY KEY,
                balance INTEGER NOT NULL CHECK (balance >= 0),
                trial_granted_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS credit_ledger (
                id {id_col},
                org_id TEXT NOT NULL,
                audit_id INTEGER,
                delta INTEGER NOT NULL,
                balance_after INTEGER NOT NULL,
                reason TEXT NOT NULL,
                unit_price_usd {float_col},
                created_at TEXT NOT NULL,
                UNIQUE(org_id, audit_id, reason)
            )
            """
        )


def ensure_org_credits(
    org_id: str = DEFAULT_ORG_ID, db_path: Path | str = DEFAULT_DB_PATH
) -> int:
    """Idempotently grant 25 starter trial credits to org_id and return balance."""
    init_credit_tables(db_path)
    clean_org = normalize_org_id(org_id)
    now = datetime.now(timezone.utc).isoformat()
    ph = sql_placeholder(db_path)
    pg_mode = is_postgres_mode(db_path)

    with open_connection(db_path) as conn:
        if pg_mode:
            cur = conn.execute(
                f"""
                INSERT INTO org_credits (org_id, balance, trial_granted_at, updated_at)
                VALUES ({ph}, {ph}, {ph}, {ph})
                ON CONFLICT (org_id) DO NOTHING
                """,
                (clean_org, TRIAL_CREDITS, now, now),
            )
        else:
            cur = conn.execute(
                f"""
                INSERT OR IGNORE INTO org_credits (org_id, balance, trial_granted_at, updated_at)
                VALUES ({ph}, {ph}, {ph}, {ph})
                """,
                (clean_org, TRIAL_CREDITS, now, now),
            )

        if cur.rowcount == 1:
            conn.execute(
                f"""
                INSERT INTO credit_ledger (
                    org_id, audit_id, delta, balance_after, reason, unit_price_usd, created_at
                )
                VALUES ({ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph})
                """,
                (clean_org, None, TRIAL_CREDITS, TRIAL_CREDITS, "TRIAL_GRANT", 0.0, now),
            )

        row = conn.execute(
            f"SELECT balance FROM org_credits WHERE org_id = {ph}", (clean_org,)
        ).fetchone()
        return int(row["balance"]) if row is not None else 0


def get_credit_balance(
    org_id: str = DEFAULT_ORG_ID, db_path: Path | str = DEFAULT_DB_PATH
) -> int:
    """Ensure org_credits exists for org_id and return its current balance."""
    return ensure_org_credits(org_id=org_id, db_path=db_path)


def charge_verified_invoice_credit(
    org_id: str,
    audit_id: int,
    reason: str = "VERIFIED_INVOICE",
    db_path: Path | str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Atomically and idempotently debit 1 credit for a verified invoice."""
    clean_org = normalize_org_id(org_id)
    ensure_org_credits(org_id=clean_org, db_path=db_path)
    now = datetime.now(timezone.utc).isoformat()
    unit_price = get_price_per_verified_invoice_usd()
    ph = sql_placeholder(db_path)
    pg_mode = is_postgres_mode(db_path)

    with open_connection(db_path) as conn:
        if pg_mode:
            guard_cur = conn.execute(
                f"""
                INSERT INTO credit_ledger (
                    org_id, audit_id, delta, balance_after, reason, unit_price_usd, created_at
                )
                VALUES ({ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph})
                ON CONFLICT (org_id, audit_id, reason) DO NOTHING
                """,
                (clean_org, audit_id, -1, 0, reason, unit_price, now),
            )
        else:
            guard_cur = conn.execute(
                f"""
                INSERT OR IGNORE INTO credit_ledger (
                    org_id, audit_id, delta, balance_after, reason, unit_price_usd, created_at
                )
                VALUES ({ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph})
                """,
                (clean_org, audit_id, -1, 0, reason, unit_price, now),
            )

        if guard_cur.rowcount == 0:
            row = conn.execute(
                f"SELECT balance FROM org_credits WHERE org_id = {ph}", (clean_org,)
            ).fetchone()
            return {
                "charged": False,
                "duplicate": True,
                "insufficient": False,
                "balance": int(row["balance"]) if row is not None else 0,
            }

        upd_cur = conn.execute(
            f"""
            UPDATE org_credits
            SET balance = balance - 1, updated_at = {ph}
            WHERE org_id = {ph} AND balance >= 1
            RETURNING balance
            """,
            (now, clean_org),
        )
        updated = upd_cur.fetchone()
        if updated is None:
            conn.rollback()
            return {
                "charged": False,
                "duplicate": False,
                "insufficient": True,
                "balance": 0,
            }

        new_balance = int(updated["balance"])
        conn.execute(
            f"""
            UPDATE credit_ledger
            SET balance_after = {ph}
            WHERE org_id = {ph} AND audit_id = {ph} AND reason = {ph}
            """,
            (new_balance, clean_org, audit_id, reason),
        )
        return {
            "charged": True,
            "duplicate": False,
            "insufficient": False,
            "balance": new_balance,
        }


def grant_org_credits(
    org_id: str,
    amount: int,
    reason: str = "MANUAL_GRANT",
    db_path: Path | str = DEFAULT_DB_PATH,
) -> int:
    """Grant positive credits to org_id and append a ledger entry."""
    if amount <= 0:
        raise ValueError("Grant amount must be positive.")
    clean_org = normalize_org_id(org_id)
    ensure_org_credits(org_id=clean_org, db_path=db_path)
    now = datetime.now(timezone.utc).isoformat()
    ph = sql_placeholder(db_path)

    with open_connection(db_path) as conn:
        upd_cur = conn.execute(
            f"""
            UPDATE org_credits
            SET balance = balance + {ph}, updated_at = {ph}
            WHERE org_id = {ph}
            RETURNING balance
            """,
            (amount, now, clean_org),
        )
        new_balance = int(upd_cur.fetchone()["balance"])
        conn.execute(
            f"""
            INSERT INTO credit_ledger (
                org_id, audit_id, delta, balance_after, reason, unit_price_usd, created_at
            )
            VALUES ({ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph})
            """,
            (clean_org, None, amount, new_balance, reason, 0.0, now),
        )
        return new_balance


def get_credit_ledger(
    org_id: str = DEFAULT_ORG_ID, db_path: Path | str = DEFAULT_DB_PATH
) -> list[dict]:
    """Return all credit_ledger entries for org_id ordered newest-first."""
    init_credit_tables(db_path)
    clean_org = normalize_org_id(org_id)
    ph = sql_placeholder(db_path)
    with open_connection(db_path) as conn:
        rows = conn.execute(
            f"SELECT * FROM credit_ledger WHERE org_id = {ph} ORDER BY id DESC",
            (clean_org,),
        ).fetchall()
    return [dict(row) for row in rows]


def build_billing_statement_csv(
    org_id: str = DEFAULT_ORG_ID, db_path: Path | str = DEFAULT_DB_PATH
) -> bytes:
    """Build org_id-scoped Billing Statement CSV with margin context."""
    init_db(db_path)
    init_credit_tables(db_path)
    clean_org = normalize_org_id(org_id)
    ph = sql_placeholder(db_path)
    with open_connection(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT
                l.id AS ledger_id,
                l.org_id,
                l.audit_id,
                a.invoice_number,
                a.vendor_name,
                a.status AS final_status,
                l.reason,
                l.delta,
                l.balance_after,
                l.unit_price_usd,
                a.estimated_cost_usd AS estimated_llm_cost_usd,
                l.created_at
            FROM credit_ledger l
            LEFT JOIN audit_log a ON l.audit_id = a.id
            WHERE l.org_id = {ph}
            ORDER BY l.id DESC
            """,
            (clean_org,),
        ).fetchall()

    fieldnames = [
        "ledger_id",
        "org_id",
        "audit_id",
        "invoice_number",
        "vendor_name",
        "final_status",
        "reason",
        "delta",
        "balance_after",
        "unit_price_usd",
        "estimated_llm_cost_usd",
        "gross_margin_usd",
        "created_at",
    ]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    for row in rows:
        r = dict(row)
        unit_price = float(r.get("unit_price_usd") or 0.0)
        llm_cost = float(r.get("estimated_llm_cost_usd") or 0.0)
        gross_margin = round(unit_price - llm_cost, 6) if int(r["delta"]) < 0 else 0.0
        writer.writerow(
            {
                "ledger_id": r["ledger_id"],
                "org_id": r["org_id"],
                "audit_id": r["audit_id"] if r["audit_id"] is not None else "",
                "invoice_number": r.get("invoice_number") or "",
                "vendor_name": r.get("vendor_name") or "",
                "final_status": r.get("final_status") or "",
                "reason": r["reason"],
                "delta": r["delta"],
                "balance_after": r["balance_after"],
                "unit_price_usd": f"{unit_price:.4f}",
                "estimated_llm_cost_usd": f"{llm_cost:.6f}",
                "gross_margin_usd": f"{gross_margin:.6f}",
                "created_at": r["created_at"],
            }
        )
    return buf.getvalue().encode("utf-8")


def get_pending_reviews(
    org_id: str = DEFAULT_ORG_ID, db_path: Path | str = DEFAULT_DB_PATH
) -> list[dict]:
    """Return all audit_log records in PENDING_HUMAN_REVIEW status for org_id."""
    init_db(db_path)
    clean_org = normalize_org_id(org_id)
    ph = sql_placeholder(db_path)
    with open_connection(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT * FROM audit_log
            WHERE org_id = {ph} AND status = 'PENDING_HUMAN_REVIEW'
            ORDER BY id ASC
            """,
            (clean_org,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_all_audit_records(
    org_id: str = DEFAULT_ORG_ID, db_path: Path | str = DEFAULT_DB_PATH
) -> list[dict]:
    """Return all audit_log records for org_id ordered newest-first."""
    init_db(db_path)
    clean_org = normalize_org_id(org_id)
    ph = sql_placeholder(db_path)
    with open_connection(db_path) as conn:
        rows = conn.execute(
            f"SELECT * FROM audit_log WHERE org_id = {ph} ORDER BY id DESC",
            (clean_org,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_audit_record_by_id(
    record_id: int,
    org_id: Optional[str] = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> Optional[dict]:
    """Return a single audit_log row by ID (scoped by org_id if provided)."""
    init_db(db_path)
    ph = sql_placeholder(db_path)
    with open_connection(db_path) as conn:
        if org_id is not None:
            clean_org = normalize_org_id(org_id)
            row = conn.execute(
                f"SELECT * FROM audit_log WHERE id = {ph} AND org_id = {ph}",
                (record_id, clean_org),
            ).fetchone()
        else:
            row = conn.execute(
                f"SELECT * FROM audit_log WHERE id = {ph}", (record_id,)
            ).fetchone()
    return dict(row) if row is not None else None


def record_human_decision(
    record_id: int,
    decision: str,
    note: str = "",
    org_id: Optional[str] = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> None:
    """Update a pending record to HUMAN_APPROVED or HUMAN_REJECTED with timestamp and note."""
    normalized = decision.strip().lower()
    if normalized in ("approve", "human_approved"):
        new_status = "HUMAN_APPROVED"
    elif normalized in ("reject", "human_rejected"):
        new_status = "HUMAN_REJECTED"
    else:
        raise ValueError(f"Unsupported reviewer decision: {decision}")

    init_db(db_path)
    reviewed_at = datetime.now(timezone.utc).isoformat()
    ph = sql_placeholder(db_path)
    with open_connection(db_path) as conn:
        if org_id is not None:
            clean_org = normalize_org_id(org_id)
            cursor = conn.execute(
                f"""
                UPDATE audit_log
                SET status = {ph}, reviewer_note = {ph}, reviewed_at = {ph}
                WHERE id = {ph} AND org_id = {ph}
                """,
                (new_status, note.strip(), reviewed_at, record_id, clean_org),
            )
            if cursor.rowcount == 0:
                raise ValueError(
                    f"Record #{record_id} not found for organization '{clean_org}'."
                )
        else:
            conn.execute(
                f"""
                UPDATE audit_log
                SET status = {ph}, reviewer_note = {ph}, reviewed_at = {ph}
                WHERE id = {ph}
                """,
                (new_status, note.strip(), reviewed_at, record_id),
            )

"""SQLite audit log and deterministic duplicate fraud detection module."""

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Literal, Optional

DEFAULT_DB_PATH = Path(__file__).with_name("audit.db")

AuditStatus = Literal[
    "AUTO_APPROVE",
    "PENDING_HUMAN_REVIEW",
    "HUMAN_APPROVED",
    "HUMAN_REJECTED",
    "REJECT",
]


def normalize_text(value: Optional[str]) -> str:
    """Normalize text for deterministic matching (lowercase, collapsed whitespace)."""
    if not value:
        return ""
    return " ".join(value.strip().lower().split())


@contextmanager
def _connect(db_path: Path | str) -> Iterator[sqlite3.Connection]:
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
    with _connect(db_path) as conn:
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
                cited_clauses TEXT
            )
            """
        )
        existing_cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(audit_log)").fetchall()
        }
        if "cited_clauses" not in existing_cols:
            conn.execute("ALTER TABLE audit_log ADD COLUMN cited_clauses TEXT")


def find_duplicate(
    vendor_name: Optional[str],
    invoice_number: Optional[str],
    total: Optional[float],
    batch_id: Optional[str] = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> Optional[str]:
    """Check audit.db for a duplicate vendor+invoice_number or batch vendor+total."""
    init_db(db_path)
    norm_vendor = normalize_text(vendor_name)
    norm_inv = normalize_text(invoice_number)
    if not norm_vendor:
        return None

    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, vendor_name, invoice_number, total, batch_id
            FROM audit_log
            WHERE vendor_name IS NOT NULL
            """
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
    db_path: Path | str = DEFAULT_DB_PATH,
) -> int:
    """Insert a processed invoice record into audit_log and return its row ID."""
    init_db(db_path)
    timestamp = datetime.now(timezone.utc).isoformat()
    reasons_json = json.dumps(deterministic_reasons)
    cited_json = json.dumps(cited_clauses or [])

    with _connect(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO audit_log (
                timestamp, vendor_name, invoice_number, total, currency,
                extracted_json, deterministic_reasons, latency_ms, status, batch_id,
                cited_clauses
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
            ),
        )
        return int(cursor.lastrowid)


def get_pending_reviews(db_path: Path | str = DEFAULT_DB_PATH) -> list[dict]:
    """Return all audit_log records currently in PENDING_HUMAN_REVIEW status."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT * FROM audit_log
            WHERE status = 'PENDING_HUMAN_REVIEW'
            ORDER BY id ASC
            """
        ).fetchall()
    return [dict(row) for row in rows]


def record_human_decision(
    record_id: int,
    decision: str,
    note: str = "",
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
    with _connect(db_path) as conn:
        conn.execute(
            """
            UPDATE audit_log
            SET status = ?, reviewer_note = ?, reviewed_at = ?
            WHERE id = ?
            """,
            (new_status, note.strip(), reviewed_at, record_id),
        )

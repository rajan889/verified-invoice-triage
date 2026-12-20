"""Lightweight SQLite + Gemini embedding contract knowledge store and hybrid retriever."""

import hashlib
import json
import math
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from google import genai
from google.genai import types

from db import (
    DEFAULT_DB_PATH,
    DEFAULT_ORG_ID,
    is_postgres_mode,
    normalize_org_id,
    open_connection,
    sql_placeholder,
)
EMBEDDING_MODEL = "gemini-embedding-001"
STOPWORDS = frozenset({"the", "and", "for", "with", "per", "unit", "rate", "max", "usd"})

SAMPLE_CONTRACTS = [
    (
        "SUMMIT OFFICE SUPPLIES LTD",
        "MSA-2026-SUMMIT",
        "\n".join(
            [
                "CL-01: Ergonomic Desk Lamp — approved unit rate $45.00 per unit.",
                "CL-02: Wireless Keyboard — approved unit rate $50.00 per unit.",
                "CL-03: Standard Shipping & Handling — approved flat rate $25.00 per order.",
            ]
        ),
    ),
    (
        "ACME CLOUD SERVICES",
        "MSA-2026-ACME",
        "\n".join(
            [
                "CL-01: Cloud Compute — approved unit rate $200.00 per unit.",
                "CL-02: Cloud Backup Storage — approved unit rate $120.00 per unit.",
                "CL-03: Synthetic API Support — approved unit rate $150.00 per unit.",
            ]
        ),
    ),
]


def normalize_vendor_name(vendor_name: Optional[str]) -> str:
    """Normalize vendor_name to uppercase with collapsed whitespace."""
    if not vendor_name:
        return ""
    return " ".join(vendor_name.strip().upper().split())


def init_contract_store(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Create the contract_chunks table if it does not already exist."""
    pg_mode = is_postgres_mode(db_path)
    id_col = "SERIAL PRIMARY KEY" if pg_mode else "INTEGER PRIMARY KEY AUTOINCREMENT"
    with open_connection(db_path) as conn:
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS contract_chunks (
                id {id_col},
                vendor_name TEXT NOT NULL,
                contract_id TEXT NOT NULL,
                clause_id TEXT NOT NULL,
                chunk_text TEXT NOT NULL,
                embedding_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                org_id TEXT DEFAULT 'default_org'
            )
            """
        )
        if pg_mode:
            conn.execute(
                "ALTER TABLE contract_chunks ADD COLUMN IF NOT EXISTS org_id TEXT DEFAULT 'default_org'"
            )
        else:
            existing_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(contract_chunks)").fetchall()
            }
            if "org_id" not in existing_cols:
                conn.execute(
                    "ALTER TABLE contract_chunks ADD COLUMN org_id TEXT DEFAULT 'default_org'"
                )
        conn.execute(
            "UPDATE contract_chunks SET org_id = 'default_org' WHERE org_id IS NULL"
        )
        if not pg_mode:
            conn.execute(
                """
                DELETE FROM contract_chunks
                WHERE id IN (
                    SELECT id
                    FROM (
                        SELECT
                            id,
                            ROW_NUMBER() OVER (
                                PARTITION BY org_id, contract_id, clause_id
                                ORDER BY created_at DESC, id DESC
                            ) AS rn
                        FROM contract_chunks
                    )
                    WHERE rn > 1
                )
                """
            )
        conn.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS idx_contract_chunks_org_contract_clause
            ON contract_chunks (org_id, contract_id, clause_id)
            """
        )


def _tokenize(text: str) -> set[str]:
    tokens = {
        tok
        for tok in re.findall(r"[a-z0-9]+", text.lower())
        if len(tok) >= 2 and tok not in STOPWORDS
    }
    return tokens


def _fallback_embedding(text: str, dims: int = 64) -> list[float]:
    """Deterministic lightweight hash vector fallback when embedding API is unavailable."""
    vec = [0.0] * dims
    tokens = re.findall(r"[a-z0-9]+", text.lower()) or ["empty"]
    for tok in tokens:
        digest = hashlib.sha256(tok.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:2], "big") % dims
        sign = 1.0 if digest[2] % 2 == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec] if norm > 0 else vec


def generate_embedding(text: str) -> list[float]:
    """Generate a Gemini text embedding with retry and lightweight local fallback."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "your_free_gemini_api_key_here":
        return _fallback_embedding(text)

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=15_000),
    )
    for attempt in range(2):
        try:
            response = client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=text,
            )
            if response.embeddings and response.embeddings[0].values:
                return list(response.embeddings[0].values)
        except Exception:
            if attempt == 0:
                time.sleep(1.0)
    return _fallback_embedding(text)


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(0.0, dot / (norm_a * norm_b))


def _keyword_overlap(query: str, text: str) -> float:
    q_tokens = _tokenize(query)
    if not q_tokens:
        return 0.0
    t_tokens = _tokenize(text)
    return len(q_tokens & t_tokens) / len(q_tokens)


def ingest_contract(
    vendor_name: str,
    contract_id: str,
    contract_text: str,
    org_id: str = DEFAULT_ORG_ID,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> int:
    """Chunk a vendor contract into clauses, embed each, and store in contract_chunks."""
    init_contract_store(db_path)
    norm_vendor = normalize_vendor_name(vendor_name)
    if not norm_vendor or not contract_id.strip():
        raise ValueError("vendor_name and contract_id are required.")

    lines = [line.strip() for line in contract_text.splitlines() if line.strip()]
    if not lines:
        return 0

    clean_org = normalize_org_id(org_id)
    clean_contract_id = contract_id.strip()
    created_at = datetime.now(timezone.utc).isoformat()
    ph = sql_placeholder(db_path)

    deduped_clauses: dict[tuple[str, str, str], str] = {}
    for idx, line in enumerate(lines, start=1):
        match = re.match(r"^(CL-\d+)\s*[:\-]\s*(.+)$", line, re.IGNORECASE)
        if match:
            clause_id = match.group(1).strip().upper()
            chunk_text = match.group(2).strip()
        else:
            clause_id = f"CL-{idx:02d}"
            chunk_text = line
        deduped_clauses[(clean_org, clean_contract_id, clause_id)] = chunk_text

    upserted = 0
    with open_connection(db_path) as conn:
        for (row_org, row_contract_id, clause_id), chunk_text in deduped_clauses.items():
            embedding = generate_embedding(chunk_text)
            conn.execute(
                f"""
                INSERT INTO contract_chunks (
                    vendor_name, contract_id, clause_id, chunk_text, embedding_json, created_at, org_id
                )
                VALUES ({ph}, {ph}, {ph}, {ph}, {ph}, {ph}, {ph})
                ON CONFLICT (org_id, contract_id, clause_id) DO UPDATE SET
                    vendor_name = EXCLUDED.vendor_name,
                    chunk_text = EXCLUDED.chunk_text,
                    embedding_json = EXCLUDED.embedding_json,
                    created_at = EXCLUDED.created_at
                """,
                (
                    norm_vendor,
                    row_contract_id,
                    clause_id,
                    chunk_text,
                    json.dumps(embedding),
                    created_at,
                    row_org,
                ),
            )
            upserted += 1
    return upserted


def has_vendor_contract(
    vendor_name: Optional[str],
    org_id: str = DEFAULT_ORG_ID,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> bool:
    """Return True if at least one contract clause exists for this org_id + vendor."""
    norm_vendor = normalize_vendor_name(vendor_name)
    if not norm_vendor:
        return False
    init_contract_store(db_path)
    clean_org = normalize_org_id(org_id)
    ph = sql_placeholder(db_path)
    with open_connection(db_path) as conn:
        row = conn.execute(
            f"SELECT 1 FROM contract_chunks WHERE org_id = {ph} AND vendor_name = {ph} LIMIT 1",
            (clean_org, norm_vendor),
        ).fetchone()
    return row is not None


def retrieve_contract_clauses(
    vendor_name: str,
    query_text: str,
    top_k: int = 3,
    org_id: str = DEFAULT_ORG_ID,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[dict]:
    """Filter strictly by org_id + normalized vendor_name first, then hybrid rank."""
    init_contract_store(db_path)
    norm_vendor = normalize_vendor_name(vendor_name)
    if not norm_vendor:
        return []

    clean_org = normalize_org_id(org_id)
    ph = sql_placeholder(db_path)
    with open_connection(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT contract_id, clause_id, chunk_text, embedding_json
            FROM contract_chunks
            WHERE org_id = {ph} AND vendor_name = {ph}
            """,
            (clean_org, norm_vendor),
        ).fetchall()

    if not rows:
        return []

    query_vec = generate_embedding(query_text)
    scored: list[dict] = []
    for row in rows:
        row_vec = json.loads(row["embedding_json"])
        cos_score = _cosine_similarity(query_vec, row_vec)
        kw_score = _keyword_overlap(query_text, row["chunk_text"])
        hybrid_score = 0.65 * cos_score + 0.35 * kw_score
        scored.append(
            {
                "contract_id": row["contract_id"],
                "clause_id": row["clause_id"],
                "chunk_text": row["chunk_text"],
                "score": round(hybrid_score, 4),
                "keyword_overlap": round(kw_score, 4),
            }
        )

    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored[:top_k]


def list_contract_chunks(
    org_id: str = DEFAULT_ORG_ID, db_path: Path | str = DEFAULT_DB_PATH
) -> list[dict]:
    """Return all stored contract clauses for org_id without raw embedding vectors."""
    init_contract_store(db_path)
    clean_org = normalize_org_id(org_id)
    ph = sql_placeholder(db_path)
    with open_connection(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT id, org_id, vendor_name, contract_id, clause_id, chunk_text, created_at
            FROM contract_chunks
            WHERE org_id = {ph}
            ORDER BY vendor_name ASC, contract_id ASC, clause_id ASC
            """,
            (clean_org,),
        ).fetchall()
    return [dict(row) for row in rows]


def seed_sample_contracts(
    org_id: str = DEFAULT_ORG_ID, db_path: Path | str = DEFAULT_DB_PATH
) -> int:
    """Seed 2 synthetic vendor rate cards for org_id if not already present."""
    init_contract_store(db_path)
    clean_org = normalize_org_id(org_id)
    total_inserted = 0
    for vendor_name, contract_id, contract_text in SAMPLE_CONTRACTS:
        if has_vendor_contract(vendor_name, org_id=clean_org, db_path=db_path):
            continue
        total_inserted += ingest_contract(
            vendor_name=vendor_name,
            contract_id=contract_id,
            contract_text=contract_text,
            org_id=clean_org,
            db_path=db_path,
        )
    return total_inserted

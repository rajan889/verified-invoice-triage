"""Lightweight SQLite + Gemini embedding contract knowledge store and hybrid retriever."""

import hashlib
import json
import math
import os
import re
import sqlite3
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Optional

from dotenv import load_dotenv
from google import genai
from google.genai import types

DEFAULT_DB_PATH = Path(__file__).with_name("audit.db")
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


def init_contract_store(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Create the contract_chunks table if it does not already exist."""
    with _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS contract_chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                vendor_name TEXT NOT NULL,
                contract_id TEXT NOT NULL,
                clause_id TEXT NOT NULL,
                chunk_text TEXT NOT NULL,
                embedding_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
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

    created_at = datetime.now(timezone.utc).isoformat()
    inserted = 0
    with _connect(db_path) as conn:
        for idx, line in enumerate(lines, start=1):
            match = re.match(r"^(CL-\d+)\s*[:\-]\s*(.+)$", line, re.IGNORECASE)
            if match:
                clause_id = match.group(1).upper()
                chunk_text = match.group(2).strip()
            else:
                clause_id = f"CL-{idx:02d}"
                chunk_text = line

            embedding = generate_embedding(chunk_text)
            conn.execute(
                """
                INSERT INTO contract_chunks (
                    vendor_name, contract_id, clause_id, chunk_text, embedding_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    norm_vendor,
                    contract_id.strip(),
                    clause_id,
                    chunk_text,
                    json.dumps(embedding),
                    created_at,
                ),
            )
            inserted += 1
    return inserted


def has_vendor_contract(
    vendor_name: Optional[str], db_path: Path | str = DEFAULT_DB_PATH
) -> bool:
    """Return True if at least one contract clause exists for this normalized vendor."""
    norm_vendor = normalize_vendor_name(vendor_name)
    if not norm_vendor:
        return False
    init_contract_store(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT 1 FROM contract_chunks WHERE vendor_name = ? LIMIT 1",
            (norm_vendor,),
        ).fetchone()
    return row is not None


def retrieve_contract_clauses(
    vendor_name: str,
    query_text: str,
    top_k: int = 3,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[dict]:
    """Filter strictly by normalized vendor_name first, then rank via hybrid scoring."""
    init_contract_store(db_path)
    norm_vendor = normalize_vendor_name(vendor_name)
    if not norm_vendor:
        return []

    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT contract_id, clause_id, chunk_text, embedding_json
            FROM contract_chunks
            WHERE vendor_name = ?
            """,
            (norm_vendor,),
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


def list_contract_chunks(db_path: Path | str = DEFAULT_DB_PATH) -> list[dict]:
    """Return all stored contract clauses without raw embedding vectors."""
    init_contract_store(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, vendor_name, contract_id, clause_id, chunk_text, created_at
            FROM contract_chunks
            ORDER BY vendor_name ASC, contract_id ASC, clause_id ASC
            """
        ).fetchall()
    return [dict(row) for row in rows]


def seed_sample_contracts(db_path: Path | str = DEFAULT_DB_PATH) -> int:
    """Seed 2 synthetic vendor rate cards if not already present."""
    init_contract_store(db_path)
    total_inserted = 0
    for vendor_name, contract_id, contract_text in SAMPLE_CONTRACTS:
        if has_vendor_contract(vendor_name, db_path=db_path):
            continue
        total_inserted += ingest_contract(
            vendor_name=vendor_name,
            contract_id=contract_id,
            contract_text=contract_text,
            db_path=db_path,
        )
    return total_inserted

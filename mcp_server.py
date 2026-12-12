"""Permission-scoped MCP server (stdio) exposing audit, contract RAG, and HITL tools."""

import json

from mcp.server.mcpserver import MCPServer

from db import (
    DEFAULT_DB_PATH,
    get_all_audit_records,
    get_audit_record_by_id,
    get_pending_reviews,
    record_human_decision,
)
from rag_store import retrieve_contract_clauses

mcp = MCPServer("verified-invoice-triage")


@mcp.tool()
def list_pending_invoices() -> list[dict]:
    """Read-only: list all invoices currently in PENDING_HUMAN_REVIEW status."""
    rows = get_pending_reviews(db_path=DEFAULT_DB_PATH)
    return [
        {
            "id": row["id"],
            "vendor_name": row["vendor_name"],
            "invoice_number": row["invoice_number"],
            "total": row["total"],
            "currency": row["currency"],
            "status": row["status"],
            "reasons": json.loads(row["deterministic_reasons"]),
        }
        for row in rows
    ]


@mcp.tool()
def get_audit_kpis() -> dict:
    """Read-only: return total processed count, status breakdown, and approved total."""
    rows = get_all_audit_records(db_path=DEFAULT_DB_PATH)
    breakdown: dict[str, int] = {}
    approved_amount = 0.0
    for row in rows:
        status = row["status"]
        breakdown[status] = breakdown.get(status, 0) + 1
        if status in ("AUTO_APPROVE", "HUMAN_APPROVED") and row["total"] is not None:
            approved_amount += float(row["total"])
    return {
        "total_processed": len(rows),
        "status_breakdown": breakdown,
        "total_approved_amount": round(approved_amount, 2),
    }


@mcp.tool()
def search_vendor_contracts(vendor_name: str, query: str) -> list[dict]:
    """Read-only: vendor-isolated lookup returning top matching contract clauses."""
    return retrieve_contract_clauses(
        vendor_name=vendor_name,
        query_text=query,
        top_k=3,
        db_path=DEFAULT_DB_PATH,
    )


@mcp.tool()
def review_invoice_decision(
    invoice_id: int,
    decision: str,
    reviewer_note: str,
    human_confirmed: bool = False,
) -> dict:
    """Controlled write: update an invoice to HUMAN_APPROVED or HUMAN_REJECTED."""
    if human_confirmed is not True:
        return {
            "updated": False,
            "error": "Rejected: human_confirmed must be True to record a human decision.",
        }
    if decision not in ("HUMAN_APPROVED", "HUMAN_REJECTED"):
        return {
            "updated": False,
            "error": "Rejected: decision must be strictly 'HUMAN_APPROVED' or 'HUMAN_REJECTED'.",
        }
    existing = get_audit_record_by_id(invoice_id, db_path=DEFAULT_DB_PATH)
    if existing is None:
        return {
            "updated": False,
            "error": f"Invoice record #{invoice_id} not found.",
        }

    record_human_decision(
        record_id=invoice_id,
        decision=decision,
        note=reviewer_note,
        db_path=DEFAULT_DB_PATH,
    )
    return {
        "updated": True,
        "invoice_id": invoice_id,
        "status": decision,
        "reviewer_note": reviewer_note.strip(),
    }


if __name__ == "__main__":
    mcp.run(transport="stdio")

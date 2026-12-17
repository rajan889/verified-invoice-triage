"""Permission-scoped MCP server (stdio) exposing multi-tenant audit, RAG, and HITL tools."""

import json

from mcp.server.mcpserver import MCPServer

from db import (
    DEFAULT_DB_PATH,
    DEFAULT_ORG_ID,
    charge_verified_invoice_credit,
    get_all_audit_records,
    get_audit_record_by_id,
    get_credit_balance,
    get_pending_reviews,
    normalize_org_id,
    record_human_decision,
)
from rag_store import retrieve_contract_clauses

mcp = MCPServer("verified-invoice-triage")


@mcp.tool()
def list_pending_invoices(org_id: str = DEFAULT_ORG_ID) -> list[dict]:
    """Read-only: list all PENDING_HUMAN_REVIEW invoices scoped by org_id."""
    clean_org = normalize_org_id(org_id)
    rows = get_pending_reviews(org_id=clean_org, db_path=DEFAULT_DB_PATH)
    return [
        {
            "id": row["id"],
            "org_id": row.get("org_id", clean_org),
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
def get_audit_kpis(org_id: str = DEFAULT_ORG_ID) -> dict:
    """Read-only: return total processed count, status breakdown, and approved total for org_id."""
    clean_org = normalize_org_id(org_id)
    rows = get_all_audit_records(org_id=clean_org, db_path=DEFAULT_DB_PATH)
    breakdown: dict[str, int] = {}
    approved_amount = 0.0
    for row in rows:
        status = row["status"]
        breakdown[status] = breakdown.get(status, 0) + 1
        if status in ("AUTO_APPROVE", "HUMAN_APPROVED") and row["total"] is not None:
            approved_amount += float(row["total"])
    return {
        "org_id": clean_org,
        "total_processed": len(rows),
        "status_breakdown": breakdown,
        "total_approved_amount": round(approved_amount, 2),
    }


@mcp.tool()
def search_vendor_contracts(
    vendor_name: str, query: str, org_id: str = DEFAULT_ORG_ID
) -> list[dict]:
    """Read-only: org-isolated + vendor-isolated lookup returning top matching clauses."""
    clean_org = normalize_org_id(org_id)
    return retrieve_contract_clauses(
        vendor_name=vendor_name,
        query_text=query,
        top_k=3,
        org_id=clean_org,
        db_path=DEFAULT_DB_PATH,
    )


@mcp.tool()
def get_org_credit_balance(org_id: str = DEFAULT_ORG_ID) -> dict:
    """Read-only: return remaining verified invoice credits for org_id."""
    clean_org = normalize_org_id(org_id)
    balance = get_credit_balance(org_id=clean_org, db_path=DEFAULT_DB_PATH)
    return {"org_id": clean_org, "balance": balance}


@mcp.tool()
def review_invoice_decision(
    invoice_id: int,
    decision: str,
    reviewer_note: str,
    human_confirmed: bool = False,
    org_id: str = DEFAULT_ORG_ID,
) -> dict:
    """Controlled write: update an org-scoped invoice to HUMAN_APPROVED or HUMAN_REJECTED."""
    clean_org = normalize_org_id(org_id)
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
    existing = get_audit_record_by_id(
        invoice_id, org_id=clean_org, db_path=DEFAULT_DB_PATH
    )
    if existing is None:
        return {
            "updated": False,
            "error": f"Invoice record #{invoice_id} not found for organization '{clean_org}'.",
        }

    record_human_decision(
        record_id=invoice_id,
        decision=decision,
        note=reviewer_note,
        org_id=clean_org,
        db_path=DEFAULT_DB_PATH,
    )
    balance = get_credit_balance(org_id=clean_org, db_path=DEFAULT_DB_PATH)
    if decision == "HUMAN_APPROVED":
        charge_res = charge_verified_invoice_credit(
            org_id=clean_org,
            audit_id=invoice_id,
            reason="VERIFIED_INVOICE",
            db_path=DEFAULT_DB_PATH,
        )
        balance = charge_res["balance"]
    return {
        "updated": True,
        "org_id": clean_org,
        "invoice_id": invoice_id,
        "status": decision,
        "reviewer_note": reviewer_note.strip(),
        "credit_balance": balance,
    }


if __name__ == "__main__":
    mcp.run(transport="stdio")

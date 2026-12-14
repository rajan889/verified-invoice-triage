"""Human-gated outbound dispute escalation dispatcher (Python stdlib only)."""

import json
import os
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any, Optional


def dispatch_dispute(
    audit_id: int,
    batch_id: Optional[str] = None,
    vendor_name: Optional[str] = None,
    invoice_number: Optional[str] = None,
    total_amount: Optional[float] = None,
    currency: Optional[str] = None,
    cited_clauses: Optional[list[dict[str, Any]]] = None,
    dispute_draft: Optional[str] = None,
    reviewer_note: str = "",
    webhook_url: Optional[str] = None,
) -> dict[str, Any]:
    """Build dispute payload and POST to ESCALATION_WEBHOOK_URL if configured."""
    payload: dict[str, Any] = {
        "audit_id": audit_id,
        "batch_id": batch_id,
        "vendor_name": vendor_name,
        "invoice_number": invoice_number,
        "total_amount": total_amount,
        "currency": currency,
        "cited_clauses": cited_clauses or [],
        "dispute_draft": dispute_draft or "",
        "reviewer_note": reviewer_note,
        "dispatched_at": datetime.now(timezone.utc).isoformat(),
    }

    target_url = (
        webhook_url
        if webhook_url is not None
        else os.getenv("ESCALATION_WEBHOOK_URL") or ""
    ).strip()
    if not target_url:
        return {"dispatch_status": "DRY_RUN", "payload": payload, "error": None}

    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        target_url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            status_code = getattr(resp, "status", 200)
            if 200 <= status_code < 300:
                return {"dispatch_status": "SENT", "payload": payload, "error": None}
            return {
                "dispatch_status": "FAILED",
                "payload": payload,
                "error": f"Unexpected HTTP status {status_code}",
            }
    except (urllib.error.HTTPError, urllib.error.URLError, Exception) as exc:
        return {
            "dispatch_status": "FAILED",
            "payload": payload,
            "error": str(exc)[:300],
        }

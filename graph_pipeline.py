"""Stateful LangGraph multi-agent orchestration with dual-mode checkpointing."""

import os

os.environ.setdefault("LANGGRAPH_STRICT_MSGPACK", "true")

import time
import uuid
from pathlib import Path
from typing import Any, Callable, Optional, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from db import (
    DEFAULT_DB_PATH,
    DEFAULT_ORG_ID,
    _get_database_url,
    charge_verified_invoice_credit,
    find_duplicate,
    get_audit_record_by_id,
    get_credit_balance,
    is_postgres_mode,
    log_audit_record,
    normalize_org_id,
    open_connection,
    record_human_decision,
    sql_placeholder,
    update_audit_dispute_draft,
    update_audit_node_timings,
)
from extractor import (
    ExtractionUnavailableError,
    InvoiceExtraction,
    extract_invoice,
    extract_invoice_from_bytes,
    extract_invoice_from_bytes_with_telemetry,
    extract_invoice_with_telemetry,
)
from rag_store import has_vendor_contract, retrieve_contract_clauses
from verifier import (
    VerificationResult,
    detect_prompt_injection,
    verify_contract_clauses,
    verify_invoice,
)

DEFAULT_RECURSION_LIMIT = 25
_MEMORY_SAVER = InMemorySaver()
_DEFAULT_EXTRACT_INVOICE = extract_invoice
_DEFAULT_EXTRACT_BYTES = extract_invoice_from_bytes


def _empty_telemetry(model_used: Optional[str] = None) -> dict[str, Any]:
    return {
        "model_used": model_used,
        "prompt_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "estimated_cost_usd": 0.0,
    }


class InvoiceGraphState(TypedDict):
    """Lean serializable state for invoice triage orchestration (no raw file bytes)."""

    input_mode: str
    raw_text: str
    file_name: Optional[str]
    file_mime: Optional[str]
    vendor_hint: Optional[str]
    extracted_invoice: dict[str, Any]
    contract_clauses: list[list[dict[str, Any]]]
    audit_result: dict[str, Any]
    audit_id: Optional[int]
    dispute_draft: Optional[str]
    human_decision: Optional[str]
    reviewer_note: Optional[str]
    batch_id: Optional[str]
    org_id: str
    thread_id: str
    trace_steps: list[str]
    telemetry: dict[str, Any]
    node_timings: dict[str, float]


def _cfg_value(config: RunnableConfig, key: str, default: Any = None) -> Any:
    return config.get("configurable", {}).get(key, default)


def _intake_extract_node(
    state: InvoiceGraphState, config: RunnableConfig
) -> dict[str, Any]:
    t0 = time.perf_counter()
    file_bytes: Optional[bytes] = _cfg_value(config, "file_bytes")
    pre_audit: Optional[dict[str, Any]] = None
    telemetry = _empty_telemetry()

    if state["input_mode"] == "file" and file_bytes is not None:
        try:
            if extract_invoice_from_bytes is _DEFAULT_EXTRACT_BYTES:
                extracted, telemetry = extract_invoice_from_bytes_with_telemetry(
                    file_bytes, state["file_mime"] or "application/pdf"
                )
            else:
                extracted = extract_invoice_from_bytes(
                    file_bytes, state["file_mime"] or "application/pdf"
                )
        except ExtractionUnavailableError:
            extracted = InvoiceExtraction()
            pre_audit = {
                "decision": "NEEDS_HUMAN_REVIEW",
                "reasons": ["Extraction unavailable after API retries"],
            }
    else:
        raw_text = state["raw_text"]
        injection_hit = detect_prompt_injection(raw_text)
        if injection_hit:
            extracted = InvoiceExtraction(has_suspicious_instructions=True)
            pre_audit = {"decision": "REJECT", "reasons": [injection_hit]}
            telemetry = _empty_telemetry("deterministic-guard")
        else:
            try:
                if extract_invoice is _DEFAULT_EXTRACT_INVOICE:
                    extracted, telemetry = extract_invoice_with_telemetry(raw_text)
                else:
                    extracted = extract_invoice(raw_text)
            except ExtractionUnavailableError:
                extracted = InvoiceExtraction()
                pre_audit = {
                    "decision": "NEEDS_HUMAN_REVIEW",
                    "reasons": ["Extraction unavailable after API retries"],
                }

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    timings = {**state.get("node_timings", {}), "intake_extract": elapsed_ms}
    updates: dict[str, Any] = {
        "extracted_invoice": extracted.model_dump(),
        "telemetry": telemetry,
        "node_timings": timings,
        "trace_steps": [*state["trace_steps"], "intake_extract"],
    }
    if pre_audit is not None:
        updates["audit_result"] = pre_audit
    return updates


def _route_after_intake(state: InvoiceGraphState, config: RunnableConfig) -> str:
    if state.get("audit_result"):
        return "deterministic_audit"
    vendor_name = state["extracted_invoice"].get("vendor_name")
    db_path = _cfg_value(config, "db_path", DEFAULT_DB_PATH)
    org_id = state.get("org_id", DEFAULT_ORG_ID)
    if vendor_name and has_vendor_contract(vendor_name, org_id=org_id, db_path=db_path):
        return "contract_research"
    return "deterministic_audit"


def _contract_research_node(
    state: InvoiceGraphState, config: RunnableConfig
) -> dict[str, Any]:
    t0 = time.perf_counter()
    db_path = _cfg_value(config, "db_path", DEFAULT_DB_PATH)
    org_id = state.get("org_id", DEFAULT_ORG_ID)
    extracted = InvoiceExtraction(**state["extracted_invoice"])
    clauses_by_item = [
        retrieve_contract_clauses(
            extracted.vendor_name or "",
            item.description or "",
            top_k=3,
            org_id=org_id,
            db_path=db_path,
        )
        for item in extracted.line_items
    ]
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    timings = {**state.get("node_timings", {}), "contract_research": elapsed_ms}
    return {
        "contract_clauses": clauses_by_item,
        "node_timings": timings,
        "trace_steps": [*state["trace_steps"], "contract_research"],
    }


def _deterministic_audit_node(
    state: InvoiceGraphState, config: RunnableConfig
) -> dict[str, Any]:
    t0 = time.perf_counter()
    db_path = _cfg_value(config, "db_path", DEFAULT_DB_PATH)
    batch_id = state.get("batch_id") or _cfg_value(config, "batch_id")
    started_at = _cfg_value(config, "started_at")

    extracted = InvoiceExtraction(**state["extracted_invoice"])
    pre_audit = state.get("audit_result") or {}

    if pre_audit:
        result = VerificationResult(
            decision=pre_audit["decision"],
            reasons=pre_audit["reasons"],
        )
    else:
        raw_for_check = state["raw_text"] if state["input_mode"] == "text" else None
        result = verify_invoice(extracted, raw_text=raw_for_check)

    if result.decision != "REJECT":
        dup_reason = find_duplicate(
            vendor_name=extracted.vendor_name,
            invoice_number=extracted.invoice_number,
            total=extracted.total,
            batch_id=batch_id,
            org_id=state.get("org_id", DEFAULT_ORG_ID),
            db_path=db_path,
        )
        if dup_reason:
            extra = result.reasons if result.decision == "NEEDS_HUMAN_REVIEW" else []
            result = VerificationResult(
                decision="NEEDS_HUMAN_REVIEW",
                reasons=[dup_reason, *extra],
            )

    if result.decision != "REJECT" and state.get("contract_clauses"):
        contract_flags, cited_clauses = verify_contract_clauses(
            extracted, state["contract_clauses"]
        )
        if contract_flags:
            base = result.reasons if result.decision == "NEEDS_HUMAN_REVIEW" else []
            result = VerificationResult(
                decision="NEEDS_HUMAN_REVIEW",
                reasons=[*base, *contract_flags],
                cited_clauses=cited_clauses,
            )
        else:
            result = VerificationResult(
                decision=result.decision,
                reasons=result.reasons,
                cited_clauses=cited_clauses,
            )

    audit_status = (
        "PENDING_HUMAN_REVIEW"
        if result.decision == "NEEDS_HUMAN_REVIEW"
        else result.decision
    )
    node_elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    timings = {**state.get("node_timings", {}), "deterministic_audit": node_elapsed_ms}
    telemetry = state.get("telemetry") or _empty_telemetry()
    latency_ms = (
        round((time.perf_counter() - float(started_at)) * 1000, 2)
        if started_at is not None
        else 0.0
    )
    audit_id = log_audit_record(
        vendor_name=extracted.vendor_name,
        invoice_number=extracted.invoice_number,
        total=extracted.total,
        currency=extracted.currency,
        extracted_json=extracted.model_dump_json(),
        deterministic_reasons=result.reasons,
        latency_ms=latency_ms,
        status=audit_status,  # type: ignore[arg-type]
        batch_id=batch_id,
        cited_clauses=result.cited_clauses,
        thread_id=state["thread_id"],
        model_used=telemetry.get("model_used"),
        prompt_tokens=int(telemetry.get("prompt_tokens", 0)),
        output_tokens=int(telemetry.get("output_tokens", 0)),
        total_tokens=int(telemetry.get("total_tokens", 0)),
        estimated_cost_usd=float(telemetry.get("estimated_cost_usd", 0.0)),
        node_timings=timings,
        org_id=state.get("org_id", DEFAULT_ORG_ID),
        db_path=db_path,
    )
    if audit_status == "AUTO_APPROVE":
        charge_verified_invoice_credit(
            org_id=state.get("org_id", DEFAULT_ORG_ID),
            audit_id=audit_id,
            reason="VERIFIED_INVOICE",
            db_path=db_path,
        )
    return {
        "audit_id": audit_id,
        "node_timings": timings,
        "audit_result": {
            "decision": result.decision,
            "audit_status": audit_status,
            "reasons": result.reasons,
            "cited_clauses": result.cited_clauses,
            "latency_ms": latency_ms,
            "model_used": telemetry.get("model_used"),
            "prompt_tokens": int(telemetry.get("prompt_tokens", 0)),
            "output_tokens": int(telemetry.get("output_tokens", 0)),
            "total_tokens": int(telemetry.get("total_tokens", 0)),
            "estimated_cost_usd": float(telemetry.get("estimated_cost_usd", 0.0)),
        },
        "trace_steps": [*state["trace_steps"], "deterministic_audit"],
    }


def _has_draftable_discrepancy(reasons: list[str]) -> bool:
    keywords = (
        "mismatch",
        "exceeds contracted rate",
        "lacks approved contract coverage",
    )
    return any(any(k in r.lower() for k in keywords) for r in reasons)


def _route_after_audit(state: InvoiceGraphState) -> str:
    audit_result = state["audit_result"]
    if audit_result["audit_status"] != "PENDING_HUMAN_REVIEW":
        return END
    if _has_draftable_discrepancy(audit_result["reasons"]):
        return "dispute_drafter"
    return "human_review_gate"


def _dispute_drafter_node(
    state: InvoiceGraphState, config: RunnableConfig
) -> dict[str, Any]:
    t0 = time.perf_counter()
    db_path = _cfg_value(config, "db_path", DEFAULT_DB_PATH)
    extracted = state["extracted_invoice"]
    vendor = extracted.get("vendor_name") or "Vendor"
    inv_no = extracted.get("invoice_number") or "N/A"
    reasons = state["audit_result"].get("reasons", [])

    bullet_lines = "\n".join(f"- {reason}" for reason in reasons)
    draft = (
        f"Subject: Invoice {inv_no} Billing Discrepancy Review\n\n"
        f"Hello {vendor} Billing Team,\n\n"
        f"Our automated audit flagged invoice {inv_no} for review due to the following "
        f"discrepancy(ies):\n{bullet_lines}\n\n"
        f"Please provide a corrected invoice or supporting documentation so we can complete approval."
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    timings = {**state.get("node_timings", {}), "dispute_drafter": elapsed_ms}
    if state.get("audit_id") is not None:
        update_audit_dispute_draft(
            record_id=int(state["audit_id"]),
            dispute_draft=draft,
            db_path=db_path,
        )
        update_audit_node_timings(
            record_id=int(state["audit_id"]),
            node_timings=timings,
            db_path=db_path,
        )
    return {
        "dispute_draft": draft,
        "node_timings": timings,
        "trace_steps": [*state["trace_steps"], "dispute_drafter"],
    }


def _human_review_gate_node(
    state: InvoiceGraphState, config: RunnableConfig
) -> dict[str, Any]:
    db_path = _cfg_value(config, "db_path", DEFAULT_DB_PATH)
    extracted = state["extracted_invoice"]
    resume_payload = interrupt(
        {
            "audit_id": state["audit_id"],
            "vendor_name": extracted.get("vendor_name"),
            "invoice_number": extracted.get("invoice_number"),
            "reasons": state["audit_result"].get("reasons", []),
            "dispute_draft": state.get("dispute_draft"),
        }
    )

    t0 = time.perf_counter()
    decision = str(resume_payload.get("decision", "HUMAN_REJECTED")).strip()
    reviewer_note = str(resume_payload.get("reviewer_note", "")).strip()
    org_id = _cfg_value(config, "org_id") or state.get("org_id", DEFAULT_ORG_ID)
    if state.get("audit_id") is not None:
        record_human_decision(
            record_id=int(state["audit_id"]),
            decision=decision,
            note=reviewer_note,
            org_id=org_id,
            db_path=db_path,
        )

    final_status = (
        "HUMAN_APPROVED"
        if decision.lower() in ("approve", "human_approved")
        else "HUMAN_REJECTED"
    )
    if final_status == "HUMAN_APPROVED" and state.get("audit_id") is not None:
        charge_verified_invoice_credit(
            org_id=org_id,
            audit_id=int(state["audit_id"]),
            reason="VERIFIED_INVOICE",
            db_path=db_path,
        )
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    timings = {**state.get("node_timings", {}), "human_review_gate": elapsed_ms}
    if state.get("audit_id") is not None:
        update_audit_node_timings(
            record_id=int(state["audit_id"]),
            node_timings=timings,
            db_path=db_path,
        )
    updated_audit = dict(state["audit_result"])
    updated_audit["audit_status"] = final_status
    return {
        "human_decision": final_status,
        "reviewer_note": reviewer_note,
        "audit_result": updated_audit,
        "node_timings": timings,
        "trace_steps": [*state["trace_steps"], "human_review_gate"],
    }


def _build_workflow() -> StateGraph:
    builder = StateGraph(InvoiceGraphState)
    builder.add_node("intake_extract", _intake_extract_node)
    builder.add_node("contract_research", _contract_research_node)
    builder.add_node("deterministic_audit", _deterministic_audit_node)
    builder.add_node("dispute_drafter", _dispute_drafter_node)
    builder.add_node("human_review_gate", _human_review_gate_node)

    builder.add_edge(START, "intake_extract")
    builder.add_conditional_edges(
        "intake_extract",
        _route_after_intake,
        {
            "contract_research": "contract_research",
            "deterministic_audit": "deterministic_audit",
        },
    )
    builder.add_edge("contract_research", "deterministic_audit")
    builder.add_conditional_edges(
        "deterministic_audit",
        _route_after_audit,
        {
            "dispute_drafter": "dispute_drafter",
            "human_review_gate": "human_review_gate",
            END: END,
        },
    )
    builder.add_edge("dispute_drafter", "human_review_gate")
    builder.add_edge("human_review_gate", END)
    return builder


def _execute_with_checkpointer(
    db_path: Path | str,
    runner: Callable[[Any], dict[str, Any]],
    checkpointer: Optional[Any] = None,
) -> dict[str, Any]:
    builder = _build_workflow()
    if checkpointer is not None:
        compiled = builder.compile(checkpointer=checkpointer)
        return runner(compiled)

    if is_postgres_mode(db_path):
        import psycopg
        from langgraph.checkpoint.postgres import PostgresSaver

        conn = psycopg.connect(
            _get_database_url(), autocommit=True, prepare_threshold=0
        )
        try:
            saver = PostgresSaver(conn)
            saver.setup()
            compiled = builder.compile(checkpointer=saver)
            return runner(compiled)
        finally:
            conn.close()

    compiled = builder.compile(checkpointer=_MEMORY_SAVER)
    return runner(compiled)


def run_triage_graph(
    raw_text: str = "",
    file_bytes: Optional[bytes] = None,
    file_name: Optional[str] = None,
    file_mime: Optional[str] = None,
    vendor_hint: Optional[str] = None,
    db_path: Path | str = DEFAULT_DB_PATH,
    batch_id: Optional[str] = None,
    org_id: str = DEFAULT_ORG_ID,
    thread_id: Optional[str] = None,
    checkpointer: Optional[Any] = None,
) -> dict[str, Any]:
    """Run the LangGraph invoice triage pipeline up to completion or HITL interrupt."""
    tid = thread_id or f"triage-{uuid.uuid4().hex[:12]}"
    clean_org = normalize_org_id(org_id)
    if get_credit_balance(org_id=clean_org, db_path=db_path) <= 0:
        return {
            "input_mode": "file" if file_bytes is not None else "text",
            "raw_text": "",
            "file_name": file_name,
            "file_mime": file_mime,
            "vendor_hint": vendor_hint,
            "extracted_invoice": {},
            "contract_clauses": [],
            "audit_result": {
                "decision": "REJECT",
                "audit_status": "OUT_OF_CREDITS",
                "reasons": [
                    "Credit balance is 0 for this workspace. Please top up credits to continue."
                ],
                "cited_clauses": [],
                "latency_ms": 0.0,
            },
            "audit_id": None,
            "dispute_draft": None,
            "human_decision": None,
            "reviewer_note": None,
            "batch_id": batch_id,
            "org_id": clean_org,
            "thread_id": tid,
            "trace_steps": [],
            "telemetry": {},
            "node_timings": {},
            "credit_exhausted": True,
        }

    started_at = time.perf_counter()
    initial_state: InvoiceGraphState = {
        "input_mode": "file" if file_bytes is not None else "text",
        "raw_text": raw_text if file_bytes is None else "",
        "file_name": file_name,
        "file_mime": file_mime,
        "vendor_hint": vendor_hint,
        "extracted_invoice": {},
        "contract_clauses": [],
        "audit_result": {},
        "audit_id": None,
        "dispute_draft": None,
        "human_decision": None,
        "reviewer_note": None,
        "batch_id": batch_id,
        "org_id": clean_org,
        "thread_id": tid,
        "trace_steps": [],
        "telemetry": {},
        "node_timings": {},
    }
    config: RunnableConfig = {
        "recursion_limit": DEFAULT_RECURSION_LIMIT,
        "configurable": {
            "thread_id": tid,
            "db_path": db_path,
            "batch_id": batch_id,
            "org_id": clean_org,
            "started_at": started_at,
            "file_bytes": file_bytes,
        },
    }
    return _execute_with_checkpointer(
        db_path=db_path,
        checkpointer=checkpointer,
        runner=lambda graph: graph.invoke(initial_state, config=config),
    )


def resume_human_review(
    thread_id: str,
    decision: str,
    reviewer_note: str = "",
    org_id: Optional[str] = None,
    db_path: Path | str = DEFAULT_DB_PATH,
    checkpointer: Optional[Any] = None,
) -> dict[str, Any]:
    """Resume a paused human_review_gate thread with Approve/Reject decision."""
    clean_org = normalize_org_id(org_id) if org_id is not None else None
    if clean_org is not None:
        ph = sql_placeholder(db_path)
        with open_connection(db_path) as conn:
            row = conn.execute(
                f"SELECT id, org_id FROM audit_log WHERE thread_id = {ph} LIMIT 1",
                (thread_id,),
            ).fetchone()
        if row is not None and row["org_id"] != clean_org:
            raise ValueError(
                f"Thread '{thread_id}' does not belong to organization '{clean_org}'."
            )

    config: RunnableConfig = {
        "recursion_limit": DEFAULT_RECURSION_LIMIT,
        "configurable": {
            "thread_id": thread_id,
            "db_path": db_path,
            "org_id": clean_org,
        },
    }
    payload = {"decision": decision, "reviewer_note": reviewer_note}
    return _execute_with_checkpointer(
        db_path=db_path,
        checkpointer=checkpointer,
        runner=lambda graph: graph.invoke(Command(resume=payload), config=config),
    )

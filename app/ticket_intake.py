"""LLM + RAG ticket intake (bolt model). Rerank on retrieve when ticket path requests it."""
from __future__ import annotations

import json
import re
from typing import Any

from app.llm import complete
from app.rag.retrieve import retrieve
from app.settings import NVIDIA_ROUTER_MODEL, NVIDIA_TICKET_RERANK_MODEL, TICKET_RERANK_ENABLED
from app.ticket_schema import draft_summary, missing_fields, ready_for_preview


def _allowed(tenant_id: str) -> list[str]:
    return ["public", tenant_id]


def rag_context_for_ticket(
    tenant_id: str,
    draft: dict[str, Any],
    *,
    full_rag: bool = True,
) -> tuple[str, list[dict]]:
    """Ticket-path RAG: one query by default; second query + 8B only when full_rag=True."""
    problem = draft.get("problem_statement") or draft.get("symptom") or "support issue"
    codes = " ".join(draft.get("error_codes") or [])
    queries = [f"{problem} {codes} resolution steps".strip()]
    if full_rag:
        queries.append(f"{problem} {codes} fixed previously tenant history".strip())
    filt = {"tenant_id": _allowed(tenant_id)}
    rerank = TICKET_RERANK_ENABLED
    ticket_model = NVIDIA_TICKET_RERANK_MODEL if (rerank and full_rag) else None
    hits: list[dict] = []
    top_k = 4 if not full_rag else 5
    for q in queries:
        try:
            hits.extend(
                retrieve(q, filt, top_k=top_k, rerank=rerank, rerank_model=ticket_model)
            )
        except Exception:
            continue
    by_id = {h["chunk_id"]: h for h in hits if h.get("chunk_id")}
    merged = list(by_id.values())[:8]
    excerpt = "\n---\n".join(h.get("text", "")[:500] for h in merged)[:2500]
    return excerpt, merged


def bolt_intake_reply(
    message: str,
    draft: dict[str, Any],
    rag_excerpt: str,
    tenant_id: str,
    history: list[dict],
) -> dict[str, Any]:
    """One turn: optional slot_updates in JSON; always a user-facing reply string."""
    miss = missing_fields(draft)
    hist = "\n".join(f"{h['role']}: {h['content']}" for h in history[-6:])
    user = (
        f"Tenant: {tenant_id}\n"
        f"Ticket draft JSON:\n{json.dumps(draft, ensure_ascii=False)}\n"
        f"Missing fields: {miss}\n"
        f"RAG excerpts (docs + tenant history):\n{rag_excerpt or '(none)'}\n"
        f"Recent chat:\n{hist}\n\n"
        f"Latest user message:\n{message}\n\n"
        "Respond with JSON only: "
        '{"reply": "...", "slot_updates": {"impact": "..."}, "ready_for_preview": false}. '
        "Ask one clear question if fields are missing. "
        "If ready_for_preview true, summarize what will go to support."
    )
    text = complete(
        "You are Relaypoint support intake. Never mention other customers' private data. "
        "Use only RAG excerpts for prior fixes. Output valid JSON only.",
        user,
        max_tokens=500,
        model=NVIDIA_ROUTER_MODEL,
    )
    return _parse_intake_json(text)


def _parse_intake_json(text: str) -> dict[str, Any]:
    if not text:
        return {"reply": "What issue are you seeing (webhooks, API keys, or other)?", "slot_updates": {}, "ready_for_preview": False}
    raw = text.strip()
    if "```" in raw:
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    try:
        data = json.loads(raw)
        if isinstance(data, dict) and data.get("reply"):
            return data
    except json.JSONDecodeError:
        pass
    return {"reply": text[:800], "slot_updates": {}, "ready_for_preview": False}


def apply_slot_updates(draft: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    out = dict(draft)
    for key, val in (updates or {}).items():
        if key in out and val is not None:
            out[key] = val
    return out


def intake_user_summary(draft: dict[str, Any]) -> str:
    return draft_summary(draft)
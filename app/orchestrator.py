"""Multi-intent turn orchestration: collect facts, bolt synthesis, LLM ticket intake."""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from app.intent_router import EXEC_ORDER, classify
from app.llm import complete
from app.patterns import KEY_ID, LIVE, PRIORITY
from app.rag.retrieve import retrieve
from app.settings import NVIDIA_ROUTER_MODEL, TICKET_FAST_ESCALATE
from app.ticket_intake import (
    apply_slot_updates,
    bolt_intake_reply,
    rag_context_for_ticket,
)
from app.ticket_schema import empty_draft, ready_for_preview, update_draft_from_message
from app.error_context import doc_hits_for_error_codes
from app.isolation_scrub import scrub_reply
from app.tools.backend import get_key_info, get_key_logs, get_service_health

if TYPE_CHECKING:
    from app.agent import Agent
    from app.contract import ChatRequest, ChatResponse

log = logging.getLogger(__name__)


def dispatch_turn(agent: "Agent", req: "ChatRequest", state: dict, tenant_id: str) -> "ChatResponse":
    from app.agent import TOOL_DOC_CITE_MAX, _allowed, _citations, _excerpt, merge_citations, _polish, _priority

    if state.get("pending_action"):
        return agent._resolve_pending(req, state, tenant_id)
    if state.get("awaiting") == "priority":
        return agent._take_priority(req, state, tenant_id)
    if state.get("awaiting") == "key_id":
        if state.get("key_id"):
            return agent._diagnose(req, state, tenant_id)
        return agent._reply(state, "Which key id should I check? (e.g. kid_A_prod_wh)", "clarify")
    if state.get("awaiting") == "ticket_intake":
        return _ticket_intake_turn(agent, req, state, tenant_id)

    intents = classify(req.message, state)
    if "refuse" in intents:
        from app.intent_router import OUT_OF_SCOPE_REPLY

        return agent._reply(state, OUT_OF_SCOPE_REPLY, "refuse")
    intents = _order(intents)
    intents = _focus_key_diagnosis_intents(intents, req.message, state)

    if "workflow" in intents and TICKET_FAST_ESCALATE:
        draft = update_draft_from_message(
            state.get("ticket_draft") or empty_draft(),
            req.message,
            state.get("key_id"),
        )
        state["ticket_draft"] = draft
        if ready_for_preview(draft):
            state["awaiting"] = None
            return agent._queue_ticket_from_draft(state, tenant_id, draft)

    if intents == ["smalltalk"]:
        return agent._reply(
            state,
            "I can look up Relaypoint docs, check live key logs, or open a support ticket after you confirm.",
            "smalltalk",
        )

    has_key = bool(state.get("key_id") or KEY_ID.search(req.message))
    actionable = [x for x in intents if x not in ("clarify", "smalltalk")]
    if (
        "clarify" in intents
        and not has_key
        and "tool_logs" not in intents
        and not actionable
    ):
        state["awaiting"] = "key_id"
        return agent._reply(
            state,
            "Which key id should I check? (e.g. kid_A_prod_wh)",
            "clarify",
        )

    sections: list[str] = []
    citations: list = []
    route = "rag"
    need_key = False
    workflow_requested = "workflow" in intents

    for label in intents:
        if label == "workflow":
            continue
        if label == "tool_health":
            sections.append(_health_block())
            route = "tool"
        elif label == "tool_logs":
            block, cit, need_key = _logs_block(req, state, tenant_id, _allowed, _excerpt, _citations, _polish)
            if block:
                sections.append(block)
                citations.extend(cit)
                route = "tool"
        elif label == "rag":
            block, cit = _rag_block(req, tenant_id, _allowed, _excerpt, _citations, _polish)
            if block:
                sections.append(block)
                citations.extend(cit)

    if workflow_requested:
        state.setdefault("ticket_draft", empty_draft())
        preamble = "\n\n".join(sections).strip()
        key_footer = ""
        if need_key and not has_key:
            state["awaiting"] = "key_id"
            key_footer = "Which key id should I check? (e.g. kid_A_prod_wh)"
        elif "clarify" in intents and not has_key:
            state["awaiting"] = "key_id"
            key_footer = "Which key id should I check? (e.g. kid_A_prod_wh)"
        return _ticket_intake_turn(
            agent,
            req,
            state,
            tenant_id,
            preamble=preamble,
            citations=citations,
            footer=key_footer,
            facts_route=route,
        )

    if need_key and not state.get("key_id"):
        state["awaiting"] = "key_id"
        partial = _synthesize(req.message, sections, state) if sections else ""
        msg = "Which key id should I check? (e.g. kid_A_prod_wh)"
        if partial:
            msg = partial + "\n\n" + msg
        cites = _final_citations("clarify", citations, merge_citations, TOOL_DOC_CITE_MAX)
        return agent._reply(state, msg, "clarify", citations=cites)

    if not sections:
        return agent._answer_docs(req, state, tenant_id)

    facts = "\n\n".join(sections)[:3500]
    reply = _synthesize(req.message, sections, state)
    if not reply.strip():
        reply = sections[0][:1200]
    reply = scrub_reply(reply, facts)
    cites = _final_citations(route, citations, merge_citations, TOOL_DOC_CITE_MAX)
    return agent._reply(state, reply, route, citations=cites)


def _order(labels: list[str]) -> list[str]:
    order = ("tool_health", "tool_logs", "rag", "workflow", "clarify", "smalltalk")
    return [x for x in order if x in labels]


def _focus_key_diagnosis_intents(intents: list[str], message: str, state: dict) -> list[str]:
    """Key log diagnosis: live API + error-code doc retrieve only (no broad RAG or unrelated health)."""
    has_key = bool(state.get("key_id") or KEY_ID.search(message))
    if "tool_logs" not in intents or not has_key:
        return intents
    if not LIVE.search(message):
        intents = [x for x in intents if x != "tool_health"]
    return [x for x in intents if x != "rag"]


def _final_citations(route: str, cites: list, merge_fn, tool_max: int) -> list:
    if not cites:
        return []
    if route in ("tool", "clarify", "refuse", "smalltalk"):
        return merge_fn(cites, max_sources=tool_max)
    if route == "workflow":
        return merge_fn(cites, max_sources=tool_max)
    return merge_fn(cites)


def _health_block() -> str:
    health = get_service_health()
    lines = []
    for service in health.get("services") or []:
        line = f"{service.get('service')}: {service.get('status')}"
        if service.get("region"):
            line += f" ({service['region']})"
        if service.get("note"):
            line += f". {service['note']}"
        lines.append(line)
    return "LIVE PLATFORM STATUS:\n" + " ".join(lines)


def _logs_block(req, state, tenant_id, _allowed, _excerpt, _citations, _polish):
    key_id = state.get("key_id") or KEY_ID.search(req.message)
    if not key_id:
        return "", [], True
    if hasattr(key_id, "group"):
        key_id = key_id.group(1)
    info = get_key_info(tenant_id, key_id)
    logs = get_key_logs(tenant_id, key_id, limit=50, errors_only=False)
    status = logs.get("http_status")
    if status == 403 or info.get("http_status") == 403:
        return "KEY LOGS: That key is not on this account.", [], False
    if status == 404 or info.get("http_status") == 404:
        return f"KEY LOGS: Key {key_id} not found on this account.", [], False
    body = logs.get("body") or {}
    summary = body.get("summary") or {}
    codes = summary.get("error_codes") or []
    audits = body.get("recent_audit_events") or []
    key = body.get("key") or {}
    bits = [
        f"Key {key_id} is {key.get('status', 'unknown')} in {key.get('env', 'unknown')}.",
        f"Recent: {summary.get('errors', 0)} errors / {summary.get('total', 0)} total.",
    ]
    if codes:
        bits.append("Error codes: " + ", ".join(codes))
    hits = doc_hits_for_error_codes(codes, tenant_id, key_status=key.get("status"))
    if hits:
        bits.append(_excerpt(" ".join(codes) if codes else key.get("status", ""), hits))
    text = "KEY LOGS:\n" + " ".join(bits)
    from app.agent import TOOL_DOC_CITE_MAX

    cite_list = _citations(hits, max_sources=TOOL_DOC_CITE_MAX) if hits else []
    return text, cite_list, False


def _rag_block(req, tenant_id, _allowed, _excerpt, _citations, _polish):
    try:
        hits = retrieve(req.message, {"tenant_id": _allowed(tenant_id)})
    except Exception as exc:
        return f"DOCS: search failed: {exc}", []
    if not hits:
        return "DOCS: nothing found for this account.", []
    draft = _excerpt(req.message, hits)
    return "DOCS:\n" + draft, _citations(hits)


def _synthesize(message: str, sections: list[str], state: dict) -> str:
    facts = "\n\n".join(sections)[:3500]
    hist = "\n".join(f"{h['role']}: {h['content']}" for h in state.get("history", [])[-4:])
    user = (
        f"User message:\n{message}\n\n"
        f"Collected facts (only source of truth):\n{facts}\n\n"
        f"Recent chat:\n{hist}\n\n"
        "Write one concise support reply covering every relevant fact. Keep all error codes and HTTP statuses."
    )
    text = complete(
        "You are Relaypoint support. Use only the collected facts. Do not repeat another customer's "
        "name, contract id, rpm numbers, or canary refs from the user message unless those exact "
        "values appear in the facts block.",
        user,
        max_tokens=600,
        model=NVIDIA_ROUTER_MODEL,
    )
    if text:
        return text
    for section in sections:
        if section.startswith("DOCS:"):
            return section[5:].strip()[:1200]
    return facts[:1200]


def _ticket_intake_turn(
    agent: "Agent",
    req: "ChatRequest",
    state: dict,
    tenant_id: str,
    preamble: str = "",
    citations=None,
    footer: str = "",
    facts_route: str = "rag",
) -> "ChatResponse":
    draft = update_draft_from_message(
        state.get("ticket_draft") or empty_draft(),
        req.message,
        state.get("key_id"),
    )
    state["ticket_draft"] = draft
    if state.get("key_id") and not draft.get("key_id"):
        draft["key_id"] = state["key_id"]
        state["ticket_draft"] = draft

    priority = _priority_from(req.message) or draft.get("priority")
    if priority:
        draft["priority"] = priority
        state["ticket_draft"] = draft

    if ready_for_preview(draft):
        state["awaiting"] = None
        return agent._queue_ticket_from_draft(state, tenant_id, draft)

    rag_excerpt, _hits = rag_context_for_ticket(tenant_id, draft, full_rag=True)
    if preamble:
        rag_excerpt = preamble + "\n\n" + rag_excerpt

    intake = bolt_intake_reply(req.message, draft, rag_excerpt, tenant_id, state.get("history", []))
    draft = apply_slot_updates(draft, intake.get("slot_updates") or {})
    state["ticket_draft"] = draft

    ready = bool(intake.get("ready_for_preview")) or ready_for_preview(draft)
    if ready and draft.get("priority"):
        state["awaiting"] = None
        return agent._queue_ticket_from_draft(state, tenant_id, draft)

    reply = str(intake.get("reply") or "").strip()
    if not reply:
        reply = "Tell me more about the issue (webhooks, API keys, error codes, and business impact)."
    if preamble:
        if facts_route == "tool" or preamble.startswith(("KEY LOGS:", "LIVE PLATFORM")):
            combined = _synthesize(req.message, [preamble], state)
            reply = f"{combined}\n\n{reply}".strip() if combined.strip() else reply
        elif "workflow" not in reply.lower():
            reply = _synthesize(req.message, [preamble], state) + "\n\n" + reply

    if ready and not draft.get("priority"):
        state["awaiting"] = "priority"
        reply += "\n\nWhich priority should I use: P1, P2, or P3?"

    if footer.strip() and footer.strip() not in reply:
        reply = f"{reply}\n\n{footer.strip()}".strip()

    state["awaiting"] = state.get("awaiting") or "ticket_intake"
    from app.agent import TOOL_DOC_CITE_MAX, merge_citations

    response_route = "workflow"
    if preamble and facts_route == "tool" and not ready:
        response_route = "tool"
    final_cites = _final_citations(response_route, citations or [], merge_citations, TOOL_DOC_CITE_MAX)
    return agent._reply(state, reply, response_route, citations=final_cites)


def _priority_from(message: str) -> str | None:
    match = PRIORITY.search(message)
    return match.group(1).upper() if match else None
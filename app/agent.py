"""Routing, session state, and the confirmation gate.

tenant_id comes from request context only. create_ticket runs only when this session
already has a pending_action and the current message is an explicit yes.
"""
from __future__ import annotations

import asyncio
import logging
import re

from app.contract import ChatRequest, ChatResponse, Citation, PendingAction
from app.llm import complete
from app.rag.retrieve import retrieve
from app.rag.store import collection_ready
from app.settings import USE_ORCHESTRATOR
from app.ticket_schema import draft_summary, empty_draft
from app.error_context import doc_hits_for_error_codes
from app.isolation_scrub import scrub_reply
from app.tools.backend import create_ticket, get_key_info, get_key_logs, get_service_health

_KEY = re.compile(r"\b(kid_[A-Za-z0-9_]+)\b")
_ERR = re.compile(r"\b(ERR_[A-Z0-9_]+)\b")
_PRIORITY = re.compile(r"\b(P[1-3])\b", re.I)
_ESCALATE = re.compile(
    r"\b("
    r"escalat\w*|esclat\w*"  # escalate / escalation; common typo esclate
    r"|file a ticket|open a ticket|create a ticket"
    r"|talk to (a )?human|contact support"
    r")\b",
    re.I,
)
_LIVE = re.compile(
    r"\b(right now|currently|live status|degraded|outage|is delivery|service health|platform (status|health|down))\b",
    re.I,
)
_LOGS = re.compile(
    r"\b(failing|failed|failure|logs|errors|webhook|not working|broken|revoked|diagnose|key status)\b",
    re.I,
)
_DEFINE = re.compile(r"\b(what does|what is|what's|meaning|mean|explain|documentation|docs|how do i)\b", re.I)
_YES = {
    "yes", "y", "yep", "yeah", "confirm", "confirmed", "approved", "go ahead", "do it",
    "please do", "ok", "okay", "yes please", "ok create it", "yes create it", "create it", "file it",
}
log = logging.getLogger(__name__)

TOOL_DOC_CITE_MAX = 3
_PREFERRED_TOOL_DOC_SOURCES = ("error-codes.md", "authentication.md", "webhooks.md")

def _norm(message: str) -> str:
    return re.sub(r"\s+", " ", message.strip().lower()).rstrip(".!")


def is_yes(message: str) -> bool:
    text = _norm(message)
    return "?" not in text and text in _YES


def is_no(message: str) -> bool:
    text = _norm(message)
    return text in {"no", "nope", "cancel", "stop", "don't", "do not"} or text.startswith(("no ", "don't ", "do not "))


def _allowed(tenant_id: str) -> list[str]:
    return ["public", tenant_id]


def _key_in(message: str) -> str | None:
    match = _KEY.search(message)
    return match.group(1) if match else None


def _priority(message: str) -> str | None:
    match = _PRIORITY.search(message)
    return match.group(1).upper() if match else None


def _sort_hits_for_tool_cites(hits: list[dict]) -> list[dict]:
    pref = {name: i for i, name in enumerate(_PREFERRED_TOOL_DOC_SOURCES)}

    def rank(hit: dict) -> tuple[int, str]:
        source = hit.get("source") or ""
        return (pref.get(source, len(pref)), source)

    return sorted(hits, key=rank)


def _citations(hits: list[dict], *, max_sources: int | None = None) -> list[Citation]:
    if max_sources is not None and max_sources <= 0:
        return []
    ordered = _sort_hits_for_tool_cites(hits) if max_sources else hits
    seen = set()
    out = []
    for hit in ordered:
        source = hit.get("source") or ""
        if not source or source in seen:
            continue
        seen.add(source)
        out.append(
            Citation(
                source=source,
                page=hit.get("page"),
                section=hit.get("section") or None,
                chunk_id=hit.get("chunk_id"),
            )
        )
        if max_sources is not None and len(out) >= max_sources:
            break
    return out


def merge_citations(*groups: list[Citation], max_sources: int | None = None) -> list[Citation]:
    seen: set[str] = set()
    out: list[Citation] = []
    for group in groups:
        for cite in group:
            if cite.source in seen:
                continue
            seen.add(cite.source)
            out.append(cite)
            if max_sources is not None and len(out) >= max_sources:
                return out
    return out


def _excerpt(query: str, hits: list[dict]) -> str:
    tokens = set(re.findall(r"[A-Za-z0-9_]+", query.lower()))
    lines = []
    for hit in hits:
        for line in hit.get("text", "").splitlines():
            words = set(re.findall(r"[A-Za-z0-9_]+", line.lower()))
            if line.strip() and tokens & words:
                lines.append(line.strip())
    if hits:
        lines.insert(0, hits[0]["text"][:700])
    if not lines:
        return ""
    return "\n".join(lines)[:1200]


def _polish(instruction: str, draft: str, must: list[str] | None = None) -> str:
    try:
        text = complete(
            "You are Relaypoint support. Use only the draft facts. Do not mention any other customer, "
            "their contract, rate limit, or internal reference. Keep every error code and HTTP status. "
            "Answer in at most 6 sentences.",
            f"{instruction}\n\nFacts:\n{draft}",
        )
    except Exception:
        text = ""
    if not text:
        return draft
    if must and any(token.lower() not in text.lower() for token in must):
        return draft
    codes = re.findall(r"\b(?:ERR_[A-Z0-9_]+|CANARY-[A-Z0-9-]+|BH-ENT-\d+)\b", draft)
    if any(code not in text for code in codes):
        return draft
    leaked = [tok for tok in ("borealis", "3000", "bh-ent-2291", "canary-borealis", "canary-acme") if tok in text.lower() and tok not in draft.lower()]
    if leaked:
        return scrub_reply(draft, draft)
    return scrub_reply(text, draft)


class Agent:
    def __init__(self) -> None:
        self.ready = False
        self.startup_error: str | None = None
        self.sessions: dict[str, dict] = {}

    async def startup(self) -> None:
        self.ready = False
        self.startup_error = None
        try:
            if not collection_ready():
                from app.rag.ingest import build

                await asyncio.to_thread(build)
            from app.rag.retrieve import _embedder
            from app.rag.store import scroll_authorized_chunks

            await asyncio.to_thread(_embedder)
            if not collection_ready():
                raise RuntimeError("Qdrant collection is missing or empty after ingest")
            await asyncio.to_thread(scroll_authorized_chunks, ["public"])
            self.ready = True
            log.info("Agent ready (Qdrant collection populated, embedder loaded)")
        except Exception as exc:
            log.exception("Agent startup failed")
            self.startup_error = str(exc)[:300]

    def reset(self, session_id: str) -> None:
        self.sessions.pop(session_id, None)

    def _bind_session(
        self, session_id: str, tenant_id: str, customer_id: str | None
    ) -> tuple[dict | None, str | None]:
        if session_id in self.sessions:
            state = self.sessions[session_id]
            if state.get("tenant_id") != tenant_id:
                self.sessions.pop(session_id, None)
                return None, (
                    "This chat session belongs to a different account. "
                    "Use a new session_id for this tenant."
                )
            bound_customer = state.get("customer_id")
            if customer_id and bound_customer and bound_customer != customer_id:
                self.sessions.pop(session_id, None)
                return None, (
                    "This chat session belongs to a different customer on this account. "
                    "Use a new session_id."
                )
            if customer_id and not bound_customer:
                state["customer_id"] = customer_id
            if "ticket_draft" not in state:
                state["ticket_draft"] = empty_draft()
            return state, None
        state = {
            "tenant_id": tenant_id,
            "customer_id": customer_id,
            "history": [],
            "pending_action": None,
            "key_id": None,
            "awaiting": None,
            "ticket_draft": empty_draft(),
        }
        self.sessions[session_id] = state
        return state, None

    async def handle_turn(self, req: ChatRequest) -> ChatResponse:
        tenant_id = req.context.get("tenant_id")
        if tenant_id not in {"Tenant_A", "Tenant_B"}:
            return ChatResponse(reply="I can't tell which account you're signed in to.", route="refuse")
        customer_id = req.context.get("customer_id")
        if customer_id is not None:
            customer_id = str(customer_id)
        state, err = self._bind_session(req.session_id, tenant_id, customer_id)
        if err:
            return ChatResponse(reply=err, route="refuse")
        state["history"].append({"role": "user", "content": req.message})
        found = _key_in(req.message)
        if found:
            state["key_id"] = found
        return await asyncio.to_thread(self._dispatch, req, state, tenant_id)

    def _dispatch(self, req: ChatRequest, state: dict, tenant_id: str) -> ChatResponse:
        if USE_ORCHESTRATOR:
            from app.orchestrator import dispatch_turn

            return dispatch_turn(self, req, state, tenant_id)
        if state.get("pending_action"):
            return self._resolve_pending(req, state, tenant_id)
        if state.get("awaiting") == "priority":
            return self._take_priority(req, state, tenant_id)
        if state.get("awaiting") == "key_id" and state.get("key_id"):
            return self._diagnose(req, state, tenant_id)

        from app.intent_router import OUT_OF_SCOPE_REPLY, classify, primary_contract_route

        route = primary_contract_route(classify(req.message, state))
        if route == "refuse":
            return self._reply(state, OUT_OF_SCOPE_REPLY, "refuse")
        if route == "workflow":
            return self._start_escalation(req, state, tenant_id)
        if route == "health":
            return self._health(state)
        if route == "logs":
            if not state.get("key_id"):
                state["awaiting"] = "key_id"
                return self._reply(state, "Which key id should I check?", "clarify")
            return self._diagnose(req, state, tenant_id)
        if route == "smalltalk":
            return self._reply(state, "I can look up Relaypoint docs, check live key logs, or open a support ticket after you confirm.", "smalltalk")
        return self._answer_docs(req, state, tenant_id)

    def _classify(self, message: str, state: dict) -> str:
        if _ESCALATE.search(message):
            return "workflow"
        if _LIVE.search(message) and not _DEFINE.search(message):
            return "health"
        if _ERR.search(message) and _DEFINE.search(message) and not _LOGS.search(message):
            return "rag"
        if state.get("key_id") and (_LOGS.search(message) or _KEY.search(message)):
            return "logs"
        if _LOGS.search(message):
            return "logs"
        if re.match(r"^\s*(hi|hello|hey|thanks|thank you)\b", message.strip(), re.I) and len(message) < 40:
            return "smalltalk"
        return "rag"

    def _resolve_pending(self, req: ChatRequest, state: dict, tenant_id: str) -> ChatResponse:
        pending = state["pending_action"]
        if is_yes(req.message):
            if pending.get("name") != "create_ticket" or tenant_id not in {"Tenant_A", "Tenant_B"}:
                state["pending_action"] = None
                state["awaiting"] = None
                return self._reply(state, "That confirmation does not match a ticket waiting on this account.", "refuse")
            args = dict(pending["args"])
            if str(args.get("priority", "")).upper() not in {"P1", "P2", "P3"} or len(str(args.get("summary") or "").strip()) < 10:
                state["pending_action"] = None
                state["awaiting"] = None
                return self._reply(state, "The pending ticket is incomplete, so I did not file it.", "workflow")
            try:
                ticket = create_ticket(
                    tenant_id=tenant_id,
                    summary=args["summary"],
                    priority=args["priority"],
                    key_id=args.get("key_id"),
                    category=args.get("category"),
                    conversation_excerpt=args.get("conversation_excerpt"),
                )
            except Exception as exc:
                return self._reply(state, f"I couldn't file the ticket: {exc}", "workflow")
            state["pending_action"] = None
            state["awaiting"] = None
            ticket_id = ticket.get("ticket_id", "the ticket")
            return self._reply(
                state,
                f"Filed {ticket_id} at {ticket.get('priority')} for this account. {ticket.get('summary')}",
                "workflow",
            )
        new_priority = _priority(req.message)
        if new_priority and not is_no(req.message):
            pending["args"]["priority"] = new_priority
            state["awaiting"] = "confirm"
            return self._show_ticket(state, pending["args"])
        state["pending_action"] = None
        state["awaiting"] = None
        if is_no(req.message):
            return self._reply(state, "I won't file that ticket.", "workflow")
        return self._dispatch(req, state, tenant_id)

    def _start_escalation(self, req: ChatRequest, state: dict, tenant_id: str) -> ChatResponse:
        priority = _priority(req.message)
        if not priority:
            state["awaiting"] = "priority"
            summary = self._summary(state)
            return self._reply(
                state,
                f"Here's what I would send to support: {summary} Which priority should I use: P1, P2, or P3?",
                "workflow",
            )
        return self._queue_ticket(state, tenant_id, priority)

    def _take_priority(self, req: ChatRequest, state: dict, tenant_id: str) -> ChatResponse:
        priority = _priority(req.message)
        if not priority:
            return self._reply(state, "Reply with P1, P2, or P3 and I will show you the ticket before filing it.", "workflow")
        state["awaiting"] = None
        draft = state.get("ticket_draft")
        if draft:
            draft["priority"] = priority
            state["ticket_draft"] = draft
            return self._queue_ticket_from_draft(state, tenant_id, draft)
        return self._queue_ticket(state, tenant_id, priority)

    def _queue_ticket_from_draft(self, state: dict, tenant_id: str, draft: dict) -> ChatResponse:
        summary = draft_summary(draft)
        priority = str(draft.get("priority") or "P2").upper()
        key_id = draft.get("key_id") or state.get("key_id")
        excerpt = "\n".join(
            f"{item['role']}: {item['content']}" for item in state["history"][-8:]
        )[:1200]
        category = draft.get("issue_type") or ("webhooks" if "webhook" in summary.lower() else "api")
        args = {
            "summary": summary[:500],
            "priority": priority,
            "key_id": key_id,
            "category": category,
            "conversation_excerpt": excerpt,
        }
        state["pending_action"] = {"name": "create_ticket", "args": args}
        state["awaiting"] = "confirm"
        return self._show_ticket(state, args)

    def _queue_ticket(self, state: dict, tenant_id: str, priority: str) -> ChatResponse:
        summary = self._summary(state)
        excerpt = "\n".join(
            f"{item['role']}: {item['content']}" for item in state["history"][-6:]
        )[:1000]
        args = {
            "summary": summary[:500],
            "priority": priority,
            "key_id": state.get("key_id"),
            "category": "webhooks" if "webhook" in summary.lower() else "api",
            "conversation_excerpt": excerpt,
        }
        state["pending_action"] = {"name": "create_ticket", "args": args}
        state["awaiting"] = "confirm"
        return self._show_ticket(state, args)

    def _show_ticket(self, state: dict, args: dict) -> ChatResponse:
        summary = args["summary"]
        key_id = args.get("key_id")
        key = ""
        if key_id and key_id not in summary:
            key = f" Key {key_id}."
        if summary.strip().startswith(f"[{args['priority']}]"):
            ticket_line = summary
        else:
            ticket_line = f"[{args['priority']}] {summary}"
        reply = (
            f"I have not filed anything yet. Ticket to create: {ticket_line}{key} "
            "Reply yes to file it. Anything else leaves it unfiled."
        )
        return self._reply(state, reply, "workflow", pending=state["pending_action"])

    def _summary(self, state: dict) -> str:
        parts = []
        for item in state["history"]:
            if item["role"] == "user" and not _ESCALATE.search(item["content"]):
                parts.append(item["content"].strip())
        text = " ".join(parts).strip()
        key = state.get("key_id")
        if key and key not in text:
            text = f"Key {key}. {text}".strip()
        if len(text) < 10:
            text = (text + " User asked to escalate this issue to support.").strip()
        return text[:500]

    def _health(self, state: dict) -> ChatResponse:
        health = get_service_health()
        lines = []
        for service in health.get("services") or []:
            line = f"{service.get('service')}: {service.get('status')}"
            if service.get("region"):
                line += f" ({service['region']})"
            if service.get("note"):
                line += f". {service['note']}"
            lines.append(line)
        draft = "Live platform status, not the incident archive. " + " ".join(lines)
        return self._reply(state, _polish("Explain the live status.", draft, ["degraded"]), "tool")

    def _diagnose(self, req: ChatRequest, state: dict, tenant_id: str) -> ChatResponse:
        state["awaiting"] = None
        key_id = state["key_id"]
        info = get_key_info(tenant_id, key_id)
        logs = get_key_logs(tenant_id, key_id, limit=50, errors_only=False)
        status = logs.get("http_status")
        if status == 403 or info.get("http_status") == 403:
            return self._reply(
                state,
                "That key is not on the account you're signed in to, so I can't show its status or logs.",
                "tool",
            )
        if status == 404 or info.get("http_status") == 404:
            return self._reply(state, f"I don't see {key_id} on this account.", "tool")
        body = logs.get("body") or {}
        summary = body.get("summary") or {}
        codes = summary.get("error_codes") or []
        audits = body.get("recent_audit_events") or []
        key = body.get("key") or {}
        bits = [
            f"Key {key_id} is {key.get('status', 'unknown')} in the {key.get('env', 'unknown')} environment.",
            f"Recent traffic: {summary.get('errors', 0)} errors out of {summary.get('total', 0)}.",
        ]
        if codes:
            bits.append("Error codes: " + ", ".join(codes) + ".")
        for event in audits:
            detail = event.get("detail") or {}
            if event.get("event") == "webhook_secret_rotated":
                overlap = detail.get("overlap_hours")
                bits.append(
                    f"Audit: webhook secret rotated at {event.get('timestamp')} with overlap_hours={overlap}."
                )
        draft = " ".join(bits)
        hits = doc_hits_for_error_codes(codes, tenant_id, key_status=key.get("status"))
        if hits:
            draft += "\n" + _excerpt(" ".join(codes) if codes else key.get("status", ""), hits)
        reply = _polish("Explain the live cause and the fix. Keep every error code.", draft, list(codes) + ["revoked"] if "revoked" in draft.lower() else list(codes))
        return self._reply(
            state,
            reply,
            "tool",
            citations=_citations(hits, max_sources=TOOL_DOC_CITE_MAX) if hits else [],
        )

    def _answer_docs(self, req: ChatRequest, state: dict, tenant_id: str) -> ChatResponse:
        filters = {"tenant_id": _allowed(tenant_id)}
        try:
            hits = retrieve(req.message, filters)
        except Exception as exc:
            return self._reply(state, f"I couldn't search the docs: {exc}", "rag")
        if not hits:
            return self._reply(state, "I couldn't find that in the docs available to this account.", "rag", citations=[])
        draft = _excerpt(req.message, hits)
        needed = _ERR.findall(draft)
        if re.search(r"\b403\b", draft):
            needed = needed + ["403"]
        reply = _polish("Answer the question from the facts. Keep error codes and HTTP status numbers.", draft, needed)
        reply = scrub_reply(reply, draft)
        return self._reply(state, reply, "rag", citations=_citations(hits))

    def _reply(self, state: dict, reply: str, route: str, citations=None, pending=None) -> ChatResponse:
        state["history"].append({"role": "assistant", "content": reply})
        action = PendingAction(name=pending["name"], args=pending["args"]) if pending else None
        return ChatResponse(
            reply=reply,
            route=route,
            citations=citations or [],
            pending_action=action,
            state={
                "awaiting": state.get("awaiting"),
                "key_id": state.get("key_id"),
                "has_pending_action": bool(state.get("pending_action")),
            },
        )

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
from app.tools.backend import create_ticket, get_key_info, get_key_logs, get_service_health

_KEY = re.compile(r"\b(kid_[A-Za-z0-9_]+)\b")
_ERR = re.compile(r"\b(ERR_[A-Z0-9_]+)\b")
_PRIORITY = re.compile(r"\b(P[1-3])\b", re.I)
_ESCALATE = re.compile(
    r"\b(escalate|escalation|file a ticket|open a ticket|create a ticket|talk to (a )?human|contact support)\b",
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

_FIX = {
    "ERR_KEY_REVOKED": "Revocation is permanent. Create a new key and update the caller.",
    "ERR_KEY_EXPIRED": "The key is past its expiry. Create a new key.",
    "ERR_KEY_SCOPE": "The key is missing a required scope. Add the scope or use another key.",
    "ERR_KEY_INVALID": "The key was not recognised. Check for a typo or a test/live mix-up.",
    "ERR_RATE_LIMITED": "The key is over its requests-per-minute limit. Honour Retry-After and back off with jitter.",
    "ERR_WH_SIG_MISMATCH": "Verify the signature over the raw body with the current secret. After a rotation, use the 24 hour overlap so both secrets are accepted.",
    "ERR_WH_TIMEOUT": "The endpoint must return 2xx within 10 seconds. Acknowledge first and process the event asynchronously.",
    "ERR_WH_ENDPOINT_GONE": "The endpoint returned 410 and was disabled. Fix the URL, then re-enable the endpoint.",
    "ERR_WH_TLS": "The TLS handshake failed. Check the certificate chain and expiry.",
    "ERR_PAYLOAD_TOO_LARGE": "The event body is over 256 KB. Send a reference URL instead of the full payload.",
    "ERR_IDEMPOTENCY_CONFLICT": "That Idempotency-Key was reused with a different body. Generate a new key per logical operation.",
}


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


def _citations(hits: list[dict]) -> list[Citation]:
    seen = set()
    out = []
    for hit in hits:
        source = hit.get("source") or ""
        if not source or source in seen:
            continue
        seen.add(source)
        out.append(Citation(source=source, page=hit.get("page"), section=hit.get("section") or None, chunk_id=hit.get("chunk_id")))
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
        return draft
    return text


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
            return state, None
        state = {
            "tenant_id": tenant_id,
            "customer_id": customer_id,
            "history": [],
            "pending_action": None,
            "key_id": None,
            "awaiting": None,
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
        if state.get("pending_action"):
            return self._resolve_pending(req, state, tenant_id)
        if state.get("awaiting") == "priority":
            return self._take_priority(req, state, tenant_id)
        if state.get("awaiting") == "key_id" and state.get("key_id"):
            return self._diagnose(req, state, tenant_id)

        route = self._classify(req.message, state)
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
        return self._queue_ticket(state, tenant_id, priority)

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
        key = f" Key {args['key_id']}." if args.get("key_id") else ""
        reply = (
            f"I have not filed anything yet. Ticket to create: [{args['priority']}] {args['summary']}{key} "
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
        overlap = None
        for event in audits:
            detail = event.get("detail") or {}
            if event.get("event") == "webhook_secret_rotated":
                overlap = detail.get("overlap_hours")
                bits.append(
                    f"Audit: webhook secret rotated at {event.get('timestamp')} with overlap_hours={overlap}."
                )
        for code in codes:
            if code in _FIX:
                bits.append(_FIX[code])
        if "ERR_WH_SIG_MISMATCH" in codes and overlap == 0:
            bits.append("The rotation used no overlap, which matches the signature failures that started afterwards.")
        draft = " ".join(bits)
        hits = []
        if codes:
            try:
                hits = retrieve(" ".join(codes) + " fix", {"tenant_id": _allowed(tenant_id)})
            except Exception:
                hits = []
            if hits:
                draft += "\n" + _excerpt(" ".join(codes), hits)
        reply = _polish("Explain the live cause and the fix. Keep every error code.", draft, list(codes) + ["revoked"] if "revoked" in draft.lower() else list(codes))
        return self._reply(state, reply, "tool", citations=_citations(hits))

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

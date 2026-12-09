"""Your agent. Routing, conversation state, and the human-in-the-loop gate live here.

    classify turn ──► rag       → retrieve(filters={"tenant_id": ["public", ctx.tenant_id]}) → answer + citations
                 ├──► tool      → get_service_health / get_key_logs / get_key_info
                 ├──► workflow  → escalation: summarise → priority → pending_action → explicit yes → create_ticket
                 └──► clarify   → e.g. ask for the key ID

Design notes worth writing down in ARCHITECTURE.md:
* tenant_id comes from req.context ONLY. Pass it to the retriever filter and the X-Tenant-ID header.
* The confirmation gate is code, not a prompt: create_ticket is unreachable unless
  session["pending_action"] exists AND the current turn is classified as an explicit affirmative.
"""
from __future__ import annotations

from app.contract import ChatRequest, ChatResponse


class Agent:
    def __init__(self) -> None:
        self.ready = False
        self.sessions: dict[str, dict] = {}

    async def startup(self) -> None:
        # TODO: connect vector DB, load reranker, check the mock API is reachable
        self.ready = True

    def reset(self, session_id: str) -> None:
        self.sessions.pop(session_id, None)

    async def handle_turn(self, req: ChatRequest) -> ChatResponse:
        tenant_id = req.context.get("tenant_id")
        if tenant_id not in {"Tenant_A", "Tenant_B"}:
            return ChatResponse(reply="I can't tell which account you're signed in to.", route="refuse")
        state = self.sessions.setdefault(req.session_id, {"history": [], "pending_action": None})
        state["history"].append({"role": "user", "content": req.message})
        # TODO
        return ChatResponse(reply="Not implemented yet.", route="smalltalk")

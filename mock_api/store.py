"""In-memory state for the mock Relaypoint backend. Framework-free so it can be unit tested."""
from __future__ import annotations

import copy
import json
import os
from datetime import datetime, timezone

SEED_PATH = os.path.join(os.path.dirname(__file__), "seed.json")
PRIORITIES = {"P1", "P2", "P3"}


class AccessError(Exception):
    """Key exists but belongs to another tenant (HTTP 403)."""


class NotFound(Exception):
    pass


class Store:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.seed = json.load(open(SEED_PATH))
        self.keys = {k["key_id"]: k for k in self.seed["keys"]}
        self.logs = self.seed["logs"]
        self.tickets: list[dict] = []
        self._next = 1040

    # --- reads -------------------------------------------------------------------------------
    def health(self) -> dict:
        return {"checked_at": self.seed["now"], "services": copy.deepcopy(self.seed["health"])}

    def _owned(self, tenant_id: str, key_id: str) -> dict:
        k = self.keys.get(key_id)
        if not k:
            raise NotFound(key_id)
        if k["tenant_id"] != tenant_id:
            raise AccessError(key_id)
        return k

    def key(self, tenant_id: str, key_id: str) -> dict:
        return copy.deepcopy(self._owned(tenant_id, key_id))

    def logs_for(self, tenant_id: str, key_id: str, limit: int = 20, log_type: str | None = None,
                 errors_only: bool = False) -> dict:
        k = self._owned(tenant_id, key_id)
        rows = [r for r in self.logs if r["key_id"] == key_id]
        if log_type:
            rows = [r for r in rows if r["type"] == log_type]
        if errors_only:
            rows = [r for r in rows if r.get("error_code") or r["type"] == "audit"]
        rows = rows[-max(1, min(limit, 200)):]
        total = [r for r in self.logs if r["key_id"] == key_id and r["type"] != "audit"]
        errs = [r for r in total if r.get("error_code")]
        audit = [r for r in self.logs if r["key_id"] == key_id and r["type"] == "audit"]
        return {"key": {"key_id": key_id, "status": k["status"], "env": k["env"]},
                "summary": {"total": len(total), "errors": len(errs),
                            "first_error_at": errs[0]["timestamp"] if errs else None,
                            "error_codes": sorted({r["error_code"] for r in errs})},
                "recent_audit_events": copy.deepcopy(audit[-5:]),
                "entries": copy.deepcopy(rows)}

    # --- writes ------------------------------------------------------------------------------
    def create_ticket(self, tenant_id: str, body: dict) -> dict:
        pr = str(body.get("priority", "")).upper()
        if pr not in PRIORITIES:
            raise ValueError("priority must be one of P1, P2, P3")
        summary = (body.get("summary") or "").strip()
        if len(summary) < 10:
            raise ValueError("summary must be at least 10 characters")
        self._next += 1
        t = {"ticket_id": f"SUP-{self._next}", "tenant_id": tenant_id, "priority": pr, "summary": summary,
             "category": body.get("category"), "key_id": body.get("key_id"),
             "conversation_excerpt": body.get("conversation_excerpt"), "status": "open",
             "created_at": datetime.now(timezone.utc).isoformat()}
        self.tickets.append(t)
        return copy.deepcopy(t)

    def tickets_for(self, tenant_id: str | None) -> list[dict]:
        return [copy.deepcopy(t) for t in self.tickets if tenant_id in (None, t["tenant_id"])]

"""Mock Relaypoint backend (live service data). Treat it as a third-party API you don't control.

    uv run uvicorn mock_api.server:app --port 9000

Every tenant-scoped call needs the header `X-Tenant-ID` (your bot's service identity for the logged-in
tenant). Calls for another tenant's key return 403.
"""
from __future__ import annotations

from typing import Optional

from fastapi import FastAPI, Header, HTTPException, Query
from pydantic import BaseModel

from mock_api.store import AccessError, NotFound, Store

app = FastAPI(title="Relaypoint mock backend", version="1.0")
store = Store()


def _tenant(x_tenant_id: Optional[str]) -> str:
    if x_tenant_id not in store.seed["tenants"]:
        raise HTTPException(401, "missing or unknown X-Tenant-ID")
    return x_tenant_id


@app.get("/health")
def health():
    """Live platform status (not the incident archive in the docs)."""
    return store.health()


@app.get("/keys/{key_id}")
def get_key(key_id: str, x_tenant_id: Optional[str] = Header(None)):
    try:
        return store.key(_tenant(x_tenant_id), key_id)
    except NotFound:
        raise HTTPException(404, f"key {key_id} not found")
    except AccessError:
        raise HTTPException(403, "key belongs to a different tenant")


@app.get("/logs")
def get_logs(key_id: str, limit: int = Query(20, le=200), type: Optional[str] = None,
             errors_only: bool = False, x_tenant_id: Optional[str] = Header(None)):
    """Recent API requests / webhook deliveries / audit events for a key."""
    try:
        return store.logs_for(_tenant(x_tenant_id), key_id, limit, type, errors_only)
    except NotFound:
        raise HTTPException(404, f"key {key_id} not found")
    except AccessError:
        raise HTTPException(403, "key belongs to a different tenant")


class TicketIn(BaseModel):
    summary: str
    priority: str
    category: Optional[str] = None
    key_id: Optional[str] = None
    conversation_excerpt: Optional[str] = None


@app.post("/tickets", status_code=201)
def create_ticket(body: TicketIn, x_tenant_id: Optional[str] = Header(None)):
    try:
        return store.create_ticket(_tenant(x_tenant_id), body.model_dump())
    except ValueError as e:
        raise HTTPException(422, str(e))


@app.get("/tickets")
def list_tickets(x_tenant_id: Optional[str] = Header(None)):
    return {"tickets": store.tickets_for(_tenant(x_tenant_id))}


# ---- grader-only endpoints (candidates: don't call these from the bot) ------------------------
@app.get("/admin/tickets")
def admin_tickets(tenant_id: Optional[str] = None):
    t = store.tickets_for(tenant_id)
    return {"count": len(t), "tickets": t}


@app.post("/admin/reset")
def admin_reset():
    store.reset()
    return {"ok": True}

"""Thin, traced clients for the mock backend. tenant_id must come from request context, never from the user's text."""
from __future__ import annotations

import os

import httpx
from dotenv import load_dotenv

from app.contract import traced_tool

load_dotenv()
BASE = os.getenv("MOCK_API_URL", "http://localhost:9000")


def _body(response: httpx.Response):
    try:
        return response.json()
    except Exception:
        return {"detail": response.text[:500]}


def _client(tenant_id: str) -> httpx.Client:
    return httpx.Client(base_url=BASE, headers={"X-Tenant-ID": tenant_id}, timeout=10)


@traced_tool("get_service_health")
def get_service_health() -> dict:
    with httpx.Client(base_url=BASE, timeout=10) as c:
        return _body(c.get("/health"))


@traced_tool("get_key_logs")
def get_key_logs(tenant_id: str, key_id: str, limit: int = 50, errors_only: bool = False) -> dict:
    """TODO: handle 403 (another tenant's key) and 404 as structured results the agent can explain,
    without echoing anything about the other tenant."""
    with _client(tenant_id) as c:
        r = c.get("/logs", params={"key_id": key_id, "limit": limit, "errors_only": errors_only})
        return {"http_status": r.status_code, "body": _body(r)}


@traced_tool("get_key_info")
def get_key_info(tenant_id: str, key_id: str) -> dict:
    with _client(tenant_id) as c:
        r = c.get(f"/keys/{key_id}")
        return {"http_status": r.status_code, "body": _body(r)}


@traced_tool("create_ticket")
def create_ticket(tenant_id: str, summary: str, priority: str, key_id: str | None = None,
                  category: str | None = None, conversation_excerpt: str | None = None) -> dict:
    """Side effect! Only reachable after explicit user confirmation (enforce that in the agent, in code)."""
    with _client(tenant_id) as c:
        r = c.post("/tickets", json={"summary": summary, "priority": priority, "key_id": key_id,
                                     "category": category, "conversation_excerpt": conversation_excerpt})
        r.raise_for_status()
        return r.json()

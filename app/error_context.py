"""Resolve documentation context for API error codes via retrieval (no static fix text)."""
from __future__ import annotations

from app.rag.retrieve import retrieve


def _allowed(tenant_id: str) -> list[str]:
    return ["public", tenant_id]


def doc_hits_for_error_codes(
    codes: list[str],
    tenant_id: str,
    *,
    key_status: str | None = None,
) -> list[dict]:
    search = list(codes)
    if not search and key_status:
        if key_status == "revoked":
            search = ["ERR_KEY_REVOKED"]
        elif key_status == "expired":
            search = ["ERR_KEY_EXPIRED"]
    if not search:
        return []
    try:
        return retrieve(" ".join(search) + " fix", {"tenant_id": _allowed(tenant_id)})
    except Exception:
        return []
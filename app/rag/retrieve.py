from __future__ import annotations

from app.contract import traced_tool


@traced_tool("retrieve")
def retrieve(query: str, filters: dict, top_k: int = 8, rerank: bool = True) -> list[dict]:
    """Hybrid search + rerank. `filters` MUST contain the tenant restriction that is applied in the
    vector DB query, e.g. {"tenant_id": ["public", "Tenant_A"]}. It is recorded in the trace and graded.
    TODO
    """
    raise NotImplementedError

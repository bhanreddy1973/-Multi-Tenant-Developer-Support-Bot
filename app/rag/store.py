"""Qdrant connection, tenant filters, and chunk hydration from payloads."""
from __future__ import annotations

import json
import logging
from functools import lru_cache

from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

from app.settings import COLLECTION, CORPUS_PATH, QDRANT_API_KEY, QDRANT_URL

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def client() -> QdrantClient:
    return QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=30)


def tenant_filter(allowed: list[str]) -> Filter:
    """Database-level OR filter. Callers must pass only public + the logged-in tenant."""
    return Filter(
        should=[FieldCondition(key="tenant_id", match=MatchValue(value=value)) for value in allowed]
    )


def chunk_from_payload(payload: dict) -> dict:
    if not payload.get("chunk_id") or not payload.get("text"):
        raise ValueError("Qdrant payload missing chunk_id or text")
    return {
        "chunk_id": payload["chunk_id"],
        "tenant_id": payload["tenant_id"],
        "source": payload.get("source") or "",
        "doc_type": payload.get("doc_type") or "",
        "section": payload.get("section") or "",
        "page": payload.get("page"),
        "date": payload.get("date") or "",
        "text": payload["text"],
    }


def load_corpus() -> list[dict]:
    if not CORPUS_PATH.exists():
        return []
    return json.loads(CORPUS_PATH.read_text(encoding="utf-8"))


def save_corpus(rows: list[dict]) -> None:
    CORPUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    CORPUS_PATH.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")


def collection_ready() -> bool:
    c = client()
    return c.collection_exists(COLLECTION) and c.count(COLLECTION, exact=True).count > 0


def scroll_authorized_chunks(allowed: list[str], batch_size: int = 256) -> list[dict]:
    """Load chunk payloads from Qdrant for BM25 / hydration (tenant filter applied in Qdrant)."""
    if not collection_ready():
        return []
    c = client()
    rows: list[dict] = []
    offset = None
    filt = tenant_filter(allowed)
    while True:
        points, offset = c.scroll(
            collection_name=COLLECTION,
            scroll_filter=filt,
            limit=batch_size,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for point in points:
            if point.payload:
                try:
                    rows.append(chunk_from_payload(point.payload))
                except ValueError as exc:
                    log.warning("Skipping malformed Qdrant payload: %s", exc)
        if offset is None:
            break
    return rows


def authorized_corpus(allowed: list[str]) -> list[dict]:
    """BM25 corpus: prefer local cache, else rebuild from Qdrant payloads."""
    allowed_set = set(allowed)
    local = [row for row in load_corpus() if row.get("tenant_id") in allowed_set]
    if local:
        return local
    remote = scroll_authorized_chunks(allowed)
    if remote:
        log.info("BM25 corpus loaded from Qdrant (%d chunks, tenants=%s)", len(remote), allowed)
        return remote
    if collection_ready():
        total = client().count(COLLECTION, exact=True).count
        if total > 0:
            raise RuntimeError(
                f"Qdrant has {total} points but no chunks matched tenant filter {allowed}. "
                "Re-run ingest or check payload tenant_id values."
            )
    return []
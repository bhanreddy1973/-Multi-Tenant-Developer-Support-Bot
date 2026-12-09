"""Qdrant connection and the on-disk chunk corpus used by BM25."""
from __future__ import annotations

import json
from functools import lru_cache

from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

from app.settings import COLLECTION, CORPUS_PATH, QDRANT_API_KEY, QDRANT_URL


@lru_cache(maxsize=1)
def client() -> QdrantClient:
    return QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=30)


def tenant_filter(allowed: list[str]) -> Filter:
    """Database-level OR filter. Callers must pass only public + the logged-in tenant."""
    return Filter(
        should=[FieldCondition(key="tenant_id", match=MatchValue(value=value)) for value in allowed]
    )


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

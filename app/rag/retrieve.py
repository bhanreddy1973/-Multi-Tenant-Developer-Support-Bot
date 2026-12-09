"""Hybrid search: Qdrant dense + in-process BM25, fused with RRF, tenant filter on both."""
from __future__ import annotations

import re
from functools import lru_cache

from rank_bm25 import BM25Okapi

from app.contract import traced_tool
from app.rag.store import COLLECTION, client, load_corpus, tenant_filter
from app.settings import EMBED_MODEL

_TOKEN = re.compile(r"[A-Za-z0-9_]+")
_reranker = None
_reranker_failed = False


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


@lru_cache(maxsize=1)
def _embedder():
    from fastembed import TextEmbedding

    return TextEmbedding(EMBED_MODEL)


def _query_vector(query: str) -> list[float]:
    model = _embedder()
    embed = getattr(model, "query_embed", None)
    if embed is not None:
        vec = next(iter(embed([query])))
    else:
        vec = next(iter(model.embed([query])))
    return [float(x) for x in vec]


def _dense(query: str, allowed: list[str], limit: int) -> list[str]:
    response = client().query_points(
        collection_name=COLLECTION,
        query=_query_vector(query),
        query_filter=tenant_filter(allowed),
        limit=limit,
        with_payload=True,
    )
    return [hit.payload["chunk_id"] for hit in response.points if hit.payload]


def _sparse(query: str, allowed: set[str], limit: int) -> list[str]:
    rows = [row for row in load_corpus() if row["tenant_id"] in allowed]
    if not rows:
        return []
    tokenized = [_tokens(row["text"]) for row in rows]
    if not any(tokenized):
        return []
    scores = BM25Okapi(tokenized).get_scores(_tokens(query))
    ranked = sorted(range(len(rows)), key=lambda i: scores[i], reverse=True)
    return [rows[i]["chunk_id"] for i in ranked[:limit] if scores[i] > 0]


def _rrf(lists: list[list[str]], k: int = 60) -> list[str]:
    scores: dict[str, float] = {}
    for ids in lists:
        for rank, chunk_id in enumerate(ids):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank + 1)
    return [chunk_id for chunk_id, _ in sorted(scores.items(), key=lambda item: item[1], reverse=True)]


def _maybe_rerank(query: str, hits: list[dict]) -> list[dict]:
    global _reranker, _reranker_failed
    if _reranker_failed or len(hits) < 2:
        return hits
    try:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        if _reranker is None:
            _reranker = TextCrossEncoder("BAAI/bge-reranker-base")
        raw = list(_reranker.rerank(query, [hit["text"] for hit in hits]))
        if not raw:
            return hits
        if isinstance(raw[0], (int, float)):
            order = sorted(range(len(hits)), key=lambda i: float(raw[i]), reverse=True)
            return [hits[i] for i in order]
        if hasattr(raw[0], "index"):
            ranked = sorted(raw, key=lambda item: item.score, reverse=True)
            return [hits[item.index] for item in ranked]
        return hits
    except Exception:
        _reranker_failed = True
        return hits


@traced_tool("retrieve")
def retrieve(query: str, filters: dict, top_k: int = 8, rerank: bool = True) -> list[dict]:
    allowed = list(filters.get("tenant_id") or [])
    if not allowed:
        raise ValueError("retrieve requires filters.tenant_id")
    allowed_set = set(allowed)
    fused = _rrf([_dense(query, allowed, 20), _sparse(query, allowed_set, 20)])
    by_id = {row["chunk_id"]: row for row in load_corpus() if row["tenant_id"] in allowed_set}
    hits = [by_id[chunk_id] for chunk_id in fused if chunk_id in by_id][:20]
    if rerank:
        hits = _maybe_rerank(query, hits)
    out = []
    for hit in hits[:top_k]:
        out.append({
            "chunk_id": hit["chunk_id"],
            "source": hit["source"],
            "section": hit.get("section") or "",
            "tenant_id": hit["tenant_id"],
            "text": hit["text"],
        })
    return out

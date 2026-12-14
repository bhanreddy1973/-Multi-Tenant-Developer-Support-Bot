"""Hybrid search: Qdrant dense (payload hydration) + BM25, RRF, optional BGE rerank."""
from __future__ import annotations

import logging
import re
from functools import lru_cache

from rank_bm25 import BM25Okapi

from app.contract import traced_tool
from app.rag.store import (
    COLLECTION,
    authorized_corpus,
    chunk_from_payload,
    client,
    collection_ready,
    tenant_filter,
)
from app.rerank import rerank_passage_indices
from app.settings import EMBED_MODEL, RERANK_ENABLED

log = logging.getLogger(__name__)

_TOKEN = re.compile(r"[A-Za-z0-9_]+")
_last_rerank_status = "skipped:not_run"


def last_rerank_status() -> str:
    return _last_rerank_status


@lru_cache(maxsize=1)
def _embedder():
    from fastembed import TextEmbedding

    return TextEmbedding(EMBED_MODEL)


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def _query_vector(query: str) -> list[float]:
    model = _embedder()
    embed = getattr(model, "query_embed", None)
    if embed is not None:
        vec = next(iter(embed([query])))
    else:
        vec = next(iter(model.embed([query])))
    return [float(x) for x in vec]


def _dense(query: str, allowed: list[str], limit: int) -> tuple[list[str], dict[str, dict]]:
    response = client().query_points(
        collection_name=COLLECTION,
        query=_query_vector(query),
        query_filter=tenant_filter(allowed),
        limit=limit,
        with_payload=True,
    )
    order: list[str] = []
    by_id: dict[str, dict] = {}
    for hit in response.points:
        if not hit.payload:
            continue
        row = chunk_from_payload(hit.payload)
        order.append(row["chunk_id"])
        by_id[row["chunk_id"]] = row
    return order, by_id


def _sparse(query: str, allowed: list[str], limit: int) -> list[str]:
    rows = authorized_corpus(allowed)
    allowed_set = set(allowed)
    rows = [row for row in rows if row.get("tenant_id") in allowed_set]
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


def _maybe_rerank(
    query: str,
    hits: list[dict],
    rerank: bool,
    rerank_model: str | None = None,
) -> list[dict]:
    global _last_rerank_status
    if not rerank or not RERANK_ENABLED:
        _last_rerank_status = "skipped:disabled"
        return hits
    if len(hits) < 2:
        _last_rerank_status = "skipped:few_hits"
        return hits
    order = rerank_passage_indices(query, [hit["text"] for hit in hits], model=rerank_model)
    if not order:
        _last_rerank_status = "skipped:unavailable"
        return hits
    _last_rerank_status = "applied"
    return [hits[i] for i in order]


def _hit_dict(hit: dict) -> dict:
    return {
        "chunk_id": hit["chunk_id"],
        "source": hit["source"],
        "section": hit.get("section") or "",
        "page": hit.get("page"),
        "tenant_id": hit["tenant_id"],
        "text": hit["text"],
    }


@traced_tool("retrieve")
def retrieve(
    query: str,
    filters: dict,
    top_k: int = 8,
    rerank: bool = True,
    rerank_model: str | None = None,
) -> list[dict]:
    allowed = list(filters.get("tenant_id") or [])
    if not allowed:
        raise ValueError("retrieve requires filters.tenant_id")

    dense_ids, dense_by_id = _dense(query, allowed, 20)
    sparse_ids = _sparse(query, allowed, 20)
    fused = _rrf([dense_ids, sparse_ids])

    corpus_rows = authorized_corpus(allowed)
    by_id = {row["chunk_id"]: row for row in corpus_rows if row.get("tenant_id") in set(allowed)}
    by_id.update(dense_by_id)

    hits: list[dict] = []
    missing: list[str] = []
    for chunk_id in fused:
        row = by_id.get(chunk_id)
        if row:
            hits.append(row)
        else:
            missing.append(chunk_id)
        if len(hits) >= 20:
            break

    if missing:
        log.warning("RRF returned %d chunk ids without hydrated payloads (e.g. %s)", len(missing), missing[:3])

    if fused and not hits and collection_ready():
        raise RuntimeError(
            "Retrieval could not hydrate ranked chunks from Qdrant payloads. "
            "Re-run ingest or restore the local corpus cache."
        )

    hits = _maybe_rerank(query, hits, rerank, rerank_model=rerank_model)
    return [_hit_dict(hit) for hit in hits[:top_k]]
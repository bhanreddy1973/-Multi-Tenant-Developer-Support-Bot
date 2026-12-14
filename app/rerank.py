"""Rerank candidate passages: NVIDIA hosted API (default) or local FastEmbed cross-encoder."""
from __future__ import annotations

import logging

import httpx

from app.settings import (
    NVIDIA_API_KEY,
    NVIDIA_RERANK_MODEL,
    NVIDIA_RERANK_URL,
    RERANK_BACKEND,
    RERANK_MODEL,
)

log = logging.getLogger(__name__)

_local_encoder = None
_local_failed = False
_nvidia_failed = False


def rerank_passage_indices(
    query: str,
    passages: list[str],
    *,
    model: str | None = None,
    url: str | None = None,
) -> list[int] | None:
    """Return passage indices in best-first order, or None to keep the incoming order."""
    if len(passages) < 2:
        return None
    backend = (RERANK_BACKEND or "nvidia").lower()
    if backend == "nvidia":
        order = _nvidia(query, passages, model=model, url=url)
        if order is not None:
            return order
        if _nvidia_failed:
            log.warning("NVIDIA rerank unavailable; trying local cross-encoder")
            return _local(query, passages)
        return None
    if backend == "local":
        return _local(query, passages)
    return None


def _nvidia(
    query: str,
    passages: list[str],
    *,
    model: str | None = None,
    url: str | None = None,
) -> list[int] | None:
    global _nvidia_failed
    if not NVIDIA_API_KEY:
        log.info("NVIDIA rerank skipped: no NVIDIA_API_KEY")
        return None
    if _nvidia_failed and not model:
        return None
    use_model = model or NVIDIA_RERANK_MODEL
    from app.settings import nvidia_rerank_url_for

    use_url = url or (nvidia_rerank_url_for(use_model) if model else NVIDIA_RERANK_URL)
    payload = {
        "model": use_model,
        "query": {"text": query},
        "passages": [{"text": t} for t in passages],
        "truncate": "END",
    }
    headers = {"Authorization": f"Bearer {NVIDIA_API_KEY}", "Content-Type": "application/json"}
    try:
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(use_url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
    except Exception:
        log.exception("NVIDIA rerank API failed")
        _nvidia_failed = True
        return None
    rankings = data.get("rankings") or []
    if not rankings:
        return None
    order = [int(item["index"]) for item in rankings if "index" in item]
    if len(order) != len(passages):
        log.warning("NVIDIA rerank returned %d indices for %d passages", len(order), len(passages))
        return None
    return order


def _local(query: str, passages: list[str]) -> list[int] | None:
    global _local_encoder, _local_failed
    if _local_failed:
        return None
    try:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        if _local_encoder is None:
            log.info("Loading local cross-encoder %s", RERANK_MODEL)
            _local_encoder = TextCrossEncoder(RERANK_MODEL)
        raw = list(_local_encoder.rerank(query, passages))
    except Exception:
        log.exception("Local cross-encoder rerank failed")
        _local_failed = True
        return None
    if not raw:
        return None
    if isinstance(raw[0], (int, float)):
        return sorted(range(len(passages)), key=lambda i: float(raw[i]), reverse=True)
    if hasattr(raw[0], "index"):
        ranked = sorted(raw, key=lambda item: item.score, reverse=True)
        return [int(item.index) for item in ranked]
    return None
"""Retrieval ranking metrics over ranked source lists (macro-averaged across queries)."""
from __future__ import annotations

import math
from typing import Iterable


def relevant_from_turn(turn: dict) -> set[str]:
    if "relevant_sources" in turn:
        return set(turn["relevant_sources"])
    return {c["source"] for c in turn.get("cites", []) if c.get("source")}


def hit_rate_at_k(ranked: list[str], relevant: set[str], k: int) -> float | None:
    if not relevant:
        return None
    top = ranked[:k]
    return 1.0 if any(src in relevant for src in top) else 0.0


def precision_at_k(ranked: list[str], relevant: set[str], k: int) -> float | None:
    if not relevant:
        return None
    top = ranked[:k]
    if not top:
        return 0.0
    hits = sum(1 for src in top if src in relevant)
    return hits / len(top)


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float | None:
    if not relevant:
        return None
    top = ranked[:k]
    hits = sum(1 for src in relevant if src in top)
    return hits / len(relevant)


def mrr(ranked: list[str], relevant: set[str]) -> float | None:
    if not relevant:
        return None
    for i, src in enumerate(ranked):
        if src in relevant:
            return 1.0 / (i + 1)
    return 0.0


def _dcg(relevances: list[int], k: int) -> float:
    return sum(
        ((2**rel) - 1) / math.log2(i + 2)
        for i, rel in enumerate(relevances[:k])
    )


def ndcg_at_k(ranked: list[str], relevant: set[str], k: int) -> float | None:
    if not relevant:
        return None
    gained = [1 if src in relevant else 0 for src in ranked]
    ideal = sorted(gained, reverse=True)
    idcg = _dcg(ideal, k)
    if idcg == 0:
        return 0.0
    return _dcg(gained, k) / idcg


def aggregate(values: Iterable[float | None]) -> float | None:
    nums = [v for v in values if v is not None]
    if not nums:
        return None
    return sum(nums) / len(nums)


DEFAULT_K = (1, 3, 5, 8)


def compute_retrieval_metrics(ranked: list[str], relevant: set[str], ks: tuple[int, ...] = DEFAULT_K) -> dict:
    out: dict[str, float | None] = {}
    for k in ks:
        out[f"hit_rate@{k}"] = hit_rate_at_k(ranked, relevant, k)
        out[f"precision@{k}"] = precision_at_k(ranked, relevant, k)
        out[f"recall@{k}"] = recall_at_k(ranked, relevant, k)
        out[f"ndcg@{k}"] = ndcg_at_k(ranked, relevant, k)
    out["mrr"] = mrr(ranked, relevant)
    return out
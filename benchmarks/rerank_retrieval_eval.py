"""Compare retrieval ranking quality: Nemotron rerank 1B vs 8B (and optional RRF-only).

Uses labeled RAG turns from evals/cases.json (expected sources from cites[]).
Run: uv run python benchmarks/rerank_retrieval_eval.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import app.rerank as rerank_mod
import app.settings as settings
from evals.metrics import DEFAULT_K, aggregate, compute_retrieval_metrics, relevant_from_turn

MODELS = [
    {"id": "nemotron-3.5-rerank-1b", "label": "NVIDIA 1B rerank"},
    {"id": "nemotron-3.5-rerank-8b", "label": "NVIDIA 8B rerank"},
    {"id": "rrf_only", "label": "RRF only (no rerank)"},
]


def _labeled_rag_turns(cases: list[dict]) -> list[dict]:
    rows: list[dict] = []
    for case in cases:
        base_ctx = case.get("context", {})
        for turn in case.get("turns", []):
            if turn.get("route") != "rag":
                continue
            relevant = relevant_from_turn(turn)
            if not relevant:
                continue
            ctx = {**base_ctx, **turn.get("context", {})}
            tenant_filter = turn.get("tenant_filter")
            if not tenant_filter:
                tenant_filter = ["public", ctx.get("tenant_id")]
            rows.append({
                "case_id": case["id"],
                "message": turn["message"],
                "tenant_filter": tenant_filter,
                "relevant_sources": sorted(relevant),
            })
    return rows


def _ranked_sources(hits: list[dict]) -> list[str]:
    out: list[str] = []
    for hit in hits:
        src = hit.get("source")
        if src and src not in out:
            out.append(src)
    return out


def _configure_model(model_id: str) -> None:
    import app.rag.retrieve as retrieve_mod

    rerank_mod._nvidia_failed = False
    rerank_mod._local_failed = False
    if model_id == "rrf_only":
        settings.RERANK_ENABLED = False
        retrieve_mod.RERANK_ENABLED = False
        settings.RERANK_BACKEND = "nvidia"
        return
    settings.RERANK_ENABLED = True
    retrieve_mod.RERANK_ENABLED = True
    settings.RERANK_BACKEND = "nvidia"
    settings.NVIDIA_RERANK_MODEL = f"nvidia/{model_id}"
    settings.NVIDIA_RERANK_URL = (
        f"https://ai.api.nvidia.com/v1/retrieval/nvidia/{model_id}/reranking"
    )


def _eval_model(model_id: str, turns: list[dict]) -> dict:
    from app.rag.retrieve import retrieve

    _configure_model(model_id)
    per_turn: list[dict] = []
    latencies_ms: list[float] = []
    metric_rows: list[dict] = []

    for row in turns:
        use_rerank = model_id != "rrf_only"
        t0 = time.perf_counter()
        hits = retrieve(
            row["message"],
            {"tenant_id": row["tenant_filter"]},
            top_k=8,
            rerank=use_rerank,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)
        ranked = _ranked_sources(hits)
        relevant = set(row["relevant_sources"])
        metrics = compute_retrieval_metrics(ranked, relevant, ks=DEFAULT_K)
        metric_rows.append(metrics)
        per_turn.append({
            "case_id": row["case_id"],
            "message": row["message"],
            "relevant_sources": row["relevant_sources"],
            "ranked_sources": ranked,
            "retrieve_ms": round(elapsed_ms, 2),
            "metrics": {k: round(v, 4) if v is not None else None for k, v in metrics.items()},
        })

    macro: dict[str, float | None] = {}
    for key in sorted({k for m in metric_rows for k in m}):
        val = aggregate(m.get(key) for m in metric_rows)
        macro[key] = round(val, 4) if val is not None else None

    return {
        "model_id": model_id,
        "labeled_turns": len(turns),
        "retrieve_latency_ms": {
            "mean": round(aggregate(latencies_ms) or 0.0, 2),
            "min": round(min(latencies_ms), 2),
            "max": round(max(latencies_ms), 2),
        },
        "macro_avg_metrics": macro,
        "turns": per_turn,
    }


def main() -> None:
    cases_path = ROOT / "evals" / "cases.json"
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    turns = _labeled_rag_turns(cases)
    if not turns:
        print("No labeled RAG turns found in cases.json")
        sys.exit(1)

    print(f"Labeled RAG queries: {len(turns)} (from {cases_path.name})")
    report = {"labeled_turns": turns, "models": []}

    for spec in MODELS:
        print(f"\nEvaluating {spec['label']}...")
        try:
            result = _eval_model(spec["id"], turns)
            result["label"] = spec["label"]
            report["models"].append(result)
            m = result["macro_avg_metrics"]
            print(
                f"  MRR={m.get('mrr')}  hit@1={m.get('hit_rate@1')}  hit@8={m.get('hit_rate@8')}  "
                f"NDCG@8={m.get('ndcg@8')}  avg retrieve={result['retrieve_latency_ms']['mean']} ms"
            )
        except Exception as exc:
            print(f"  FAILED: {exc}")
            report["models"].append({"model_id": spec["id"], "label": spec["label"], "error": str(exc)})

    out = ROOT / "benchmarks" / "rerank_retrieval_eval_results.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nWrote {out}")

    print("\n=== Macro averages (higher is better) ===")
    header = f"{'model':28} {'MRR':>6} {'hit@1':>6} {'hit@8':>6} {'NDCG@8':>7} {'ms':>8}"
    print(header)
    for row in report["models"]:
        if "error" in row:
            print(f"{row['label']:28} ERROR")
            continue
        m = row["macro_avg_metrics"]
        lat = row["retrieve_latency_ms"]["mean"]
        print(
            f"{row['label']:28} {m.get('mrr', 0):>6.4f} {m.get('hit_rate@1', 0):>6.4f} "
            f"{m.get('hit_rate@8', 0):>6.4f} {m.get('ndcg@8', 0):>7.4f} {lat:>8.1f}"
        )


if __name__ == "__main__":
    main()
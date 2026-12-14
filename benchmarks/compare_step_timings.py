"""Print legacy vs orchestrator per-step timings from e2e JSON artifacts."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

STAGE_ORDER = [
    "llm.complete_polish",
    "retrieve.total",
    "retrieve.dense_qdrant",
    "retrieve.embed_query",
    "retrieve.sparse_bm25",
    "retrieve.rrf_merge",
    "retrieve.rerank",
    "tool.get_service_health",
    "tool.get_key_info",
    "tool.get_key_logs",
    "tool.create_ticket",
]


def _sort_stage(name: str) -> int:
    try:
        return STAGE_ORDER.index(name)
    except ValueError:
        return 999


def load(name: str) -> dict:
    return json.loads((Path(__file__).parent / name).read_text(encoding="utf-8"))


def aggregate(runs: list[dict]) -> tuple[dict, dict]:
    by_id = {r["id"]: r for r in runs}
    by_type: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in runs:
        for stage, ms in row.get("stages_ms", {}).items():
            by_type[row["type"]][stage].append(ms)

    def mean(vals: list[float]) -> float | None:
        return sum(vals) / len(vals) if vals else None

    type_avg = {t: {s: mean(v) for s, v in stages.items()} for t, stages in by_type.items()}
    return by_id, type_avg


def main() -> None:
    leg = load("e2e_stage_timing_results_legacy.json")
    orc = load("e2e_stage_timing_results_orchestrator.json")
    by_l, type_l = aggregate(leg["runs"])
    by_o, type_o = aggregate(orc["runs"])

    print("Earlier = USE_ORCHESTRATOR=false | Current = USE_ORCHESTRATOR=true + LLM router")
    print("llm.complete_polish = all complete() calls (legacy: 1x120B; current: classify+synth+intake bolt)\n")

    print("=" * 90)
    print(f"{'Query':<18} {'Type':<10} {'Earlier total':>14} {'Current total':>14} {'Δ total':>10}")
    print("-" * 90)
    for qid in [r["id"] for r in leg["runs"]]:
        l, o = by_l[qid], by_o[qid]
        delta = o["turn_total_ms"] - l["turn_total_ms"]
        print(
            f"{qid:<18} {l['type']:<10} {l['turn_total_ms']:>12.1f} ms {o['turn_total_ms']:>12.1f} ms {delta:>+9.1f}"
        )

    print("\n" + "=" * 90)
    print("PER QUERY — step times (ms): earlier | current")
    print("=" * 90)
    for qid in [r["id"] for r in leg["runs"]]:
        l, o = by_l[qid], by_o[qid]
        print(f"\n{qid} [{l['type']}] routes: {l['route']} → {o['route']}")
        keys = sorted(set(l["stages_ms"]) | set(o["stages_ms"]), key=_sort_stage)
        if not keys:
            print("  (no hooked stages — regex/router only)")
            continue
        for k in keys:
            lv = l["stages_ms"].get(k)
            ov = o["stages_ms"].get(k)
            ls = f"{lv:.1f}" if lv is not None else "—"
            os_ = f"{ov:.1f}" if ov is not None else "—"
            print(f"  {k:<30} {ls:>10}  {os_:>10}")

    print("\n" + "=" * 90)
    print("AVG BY BENCH TYPE — step means (ms) across turns that ran that step")
    print("=" * 90)
    all_types = sorted(set(type_l) | set(type_o))
    for t in all_types:
        print(f"\n[{t}]  turn total avg: earlier {leg['avg_by_query_type_ms'][t]:.1f} | current {orc['avg_by_query_type_ms'][t]:.1f}")
        keys = sorted(set(type_l.get(t, {})) | set(type_o.get(t, {})), key=_sort_stage)
        for k in keys:
            lv = type_l.get(t, {}).get(k)
            ov = type_o.get(t, {}).get(k)
            if lv is None and ov is None:
                continue
            ls = f"{lv:.1f}" if lv is not None else "—"
            os_ = f"{ov:.1f}" if ov is not None else "—"
            print(f"  {k:<30} {ls:>10}  {os_:>10}")


if __name__ == "__main__":
    main()
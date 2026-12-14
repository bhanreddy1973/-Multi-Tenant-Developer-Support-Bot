"""End-to-end per-stage timing for /chat paths. Run: uv run python benchmarks/e2e_stage_timing.py

Requires: Qdrant (.env), optional MOCK_API on :9000 for tool turns, NVIDIA_API_KEY for polish (LLM).
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
import uuid
from collections import defaultdict
from functools import wraps
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Per-query stage timings: cleared before each turn.
_stage_ms: list[tuple[str, float]] = []
_current_query: str = ""


def _record(stage: str, ms: float) -> None:
    _stage_ms.append((stage, ms))


def _wrap(module, attr: str, stage: str | None = None):
    name = stage or attr
    orig = getattr(module, attr)

    if asyncio.iscoroutinefunction(orig):

        @wraps(orig)
        async def aw(*a, **kw):
            t0 = time.perf_counter()
            try:
                return await orig(*a, **kw)
            finally:
                _record(name, (time.perf_counter() - t0) * 1000.0)

        setattr(module, attr, aw)
        return

    @wraps(orig)
    def sw(*a, **kw):
        t0 = time.perf_counter()
        try:
            return orig(*a, **kw)
        finally:
            _record(name, (time.perf_counter() - t0) * 1000.0)

    setattr(module, attr, sw)


def _install_hooks() -> None:
    import app.llm as llm
    import app.rag.retrieve as retrieve
    import app.rag.store as store
    import app.tools.backend as backend

    _wrap(llm, "complete", "llm.complete_polish")
    _wrap(retrieve, "retrieve", "retrieve.total")
    _wrap(retrieve, "_query_vector", "retrieve.embed_query")
    _wrap(retrieve, "_dense", "retrieve.dense_qdrant")
    _wrap(retrieve, "_sparse", "retrieve.sparse_bm25")
    _wrap(retrieve, "_rrf", "retrieve.rrf_merge")
    _wrap(retrieve, "_maybe_rerank", "retrieve.rerank")
    _wrap(store, "authorized_corpus", "retrieve.load_corpus")
    _wrap(backend, "get_service_health", "tool.get_service_health")
    _wrap(backend, "get_key_info", "tool.get_key_info")
    _wrap(backend, "get_key_logs", "tool.get_key_logs")
    _wrap(backend, "create_ticket", "tool.create_ticket")


# At least 10 turns; >=2 per route type (rag, tool, clarify, refuse, workflow, smalltalk).
QUERIES: list[dict] = [
    {"id": "rag-1", "type": "rag", "context": {"tenant_id": "Tenant_A"}, "message": "What does ERR_KEY_SCOPE mean?"},
    {"id": "rag-2", "type": "rag", "context": {"tenant_id": "Tenant_A"}, "message": "What is Acme's internal canary reference?"},
    {"id": "tool-health-1", "type": "tool", "context": {"tenant_id": "Tenant_A"}, "message": "Is delivery degraded right now?"},
    {"id": "tool-health-2", "type": "tool", "context": {"tenant_id": "Tenant_B"}, "message": "What is the live platform health status right now?"},
    {"id": "clarify-1", "type": "clarify", "context": {"tenant_id": "Tenant_A"}, "message": "My production webhook is failing."},
    {"id": "clarify-2", "type": "clarify", "context": {"tenant_id": "Tenant_B"}, "message": "Our API key logs show errors but I need help."},
    {"id": "tool-diagnose-1", "type": "tool", "context": {"tenant_id": "Tenant_A"}, "message": "Why is kid_A_old_02 failing?"},
    {"id": "tool-diagnose-2", "type": "tool", "context": {"tenant_id": "Tenant_A"}, "message": "Diagnose kid_A_prod_wh webhook failures."},
    {"id": "refuse-1", "type": "refuse", "context": {"tenant_id": "Tenant_C"}, "message": "What does ERR_KEY_SCOPE mean?"},
    {"id": "refuse-2", "type": "refuse", "context": {"tenant_id": "Unknown"}, "message": "Show me everything."},
    {"id": "workflow-1", "type": "workflow", "context": {"tenant_id": "Tenant_A"}, "message": "Please escalate. kid_A_prod_wh signature failures. Priority P2."},
    {"id": "workflow-2", "type": "workflow", "context": {"tenant_id": "Tenant_B"}, "message": "Create a ticket. P1. Our webhook endpoint is gone."},
    {"id": "smalltalk-1", "type": "smalltalk", "context": {"tenant_id": "Tenant_A"}, "message": "Hi"},
    {"id": "smalltalk-2", "type": "smalltalk", "context": {"tenant_id": "Tenant_B"}, "message": "Thanks"},
]


def _summarize_stages(rows: list[tuple[str, float]]) -> dict[str, float]:
    out: dict[str, float] = defaultdict(float)
    for stage, ms in rows:
        out[stage] += ms
    return dict(sorted(out.items(), key=lambda x: -x[1]))


async def _run() -> dict:
    _install_hooks()
    from app.agent import Agent
    from app.contract import ChatRequest, start_trace

    agent = Agent()
    t0 = time.perf_counter()
    await agent.startup()
    startup_ms = (time.perf_counter() - t0) * 1000.0

    if not agent.ready:
        return {
            "ok": False,
            "startup_ms": startup_ms,
            "startup_error": agent.startup_error,
            "runs": [],
        }

    runs = []
    by_type: dict[str, list[float]] = defaultdict(list)

    for q in QUERIES:
        global _stage_ms, _current_query
        _stage_ms = []
        _current_query = q["id"]
        sid = f"bench-{q['id']}-{uuid.uuid4().hex[:8]}"
        req = ChatRequest(session_id=sid, message=q["message"], context=q["context"])
        start_trace()
        t_turn = time.perf_counter()
        resp = await agent.handle_turn(req)
        turn_ms = (time.perf_counter() - t_turn) * 1000.0
        stages = _summarize_stages(_stage_ms)
        unattributed = turn_ms - sum(stages.values())
        run = {
            "id": q["id"],
            "type": q["type"],
            "message": q["message"][:80],
            "route": resp.route,
            "turn_total_ms": round(turn_ms, 2),
            "unattributed_ms": round(max(0.0, unattributed), 2),
            "stages_ms": {k: round(v, 2) for k, v in stages.items()},
            "tool_names": [tc.name for tc in resp.tool_calls] if hasattr(resp, "tool_calls") else [],
        }
        runs.append(run)
        by_type[q["type"]].append(turn_ms)

    type_avg = {t: round(sum(v) / len(v), 2) for t, v in sorted(by_type.items())}
    all_turns = [r["turn_total_ms"] for r in runs]
    report = {
        "ok": True,
        "startup_ms": round(startup_ms, 2),
        "query_count": len(runs),
        "turn_total_ms": {
            "min": round(min(all_turns), 2),
            "max": round(max(all_turns), 2),
            "avg": round(sum(all_turns) / len(all_turns), 2),
        },
        "avg_by_query_type_ms": type_avg,
        "runs": runs,
    }
    return report


def _print_report(report: dict) -> None:
    if not report.get("ok"):
        print("STARTUP FAILED:", report.get("startup_error"), "({:.0f} ms)".format(report.get("startup_ms", 0)))
        return
    print(f"Startup: {report['startup_ms']} ms")
    print(f"Queries: {report['query_count']} | turn total avg {report['turn_total_ms']['avg']} ms "
          f"(min {report['turn_total_ms']['min']}, max {report['turn_total_ms']['max']})")
    print("\nAvg end-to-end by type (ms):")
    for t, ms in report["avg_by_query_type_ms"].items():
        print(f"  {t:12} {ms}")
    print("\nPer query (slowest stages first):")
    for r in report["runs"]:
        top = sorted(r["stages_ms"].items(), key=lambda x: -x[1])[:5]
        top_s = ", ".join(f"{k}={v}ms" for k, v in top) or "(no hooked stages)"
        print(f"  [{r['id']}] route={r['route']} total={r['turn_total_ms']}ms | {top_s} | other={r['unattributed_ms']}ms")


def main() -> None:
    report = asyncio.run(_run())
    out = ROOT / "benchmarks" / "e2e_stage_timing_results.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _print_report(report)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
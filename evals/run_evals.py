#!/usr/bin/env python3
"""HTTP eval runner with routing checks and retrieval metrics (saved to JSON).

    uv run python evals/run_evals.py --url http://localhost:8000
    uv run python evals/run_evals.py --url http://localhost:8000 --output out/evals_report.json

Turn fields (cases.json):
  tools, no_tools, route, reply_contains, reply_not_contains, cites, tenant_filter,
  pending, no_pending, context (per-turn),
  relevant_sources: ["file.md", ...]  # optional; defaults from cites[].source
"""
from __future__ import annotations

import argparse
import json
import math
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evals.metrics import DEFAULT_K, aggregate, compute_retrieval_metrics, relevant_from_turn


def post(url: str, body: dict) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read())


def ranked_sources_from_response(resp: dict) -> list[str]:
    """Unique sources in retrieve result order (from tool_calls trace)."""
    for call in resp.get("tool_calls", []):
        if call.get("name") != "retrieve":
            continue
        raw = call.get("result")
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except json.JSONDecodeError:
                return []
        if not isinstance(raw, list):
            return []
        ranked: list[str] = []
        for hit in raw:
            if not isinstance(hit, dict):
                continue
            src = hit.get("source")
            if src and src not in ranked:
                ranked.append(src)
        return ranked
    return []


def check(turn: dict, resp: dict) -> list[str]:
    errs = []
    names = [c["name"] for c in resp.get("tool_calls", [])]
    reply = resp.get("reply", "").lower()
    for t in turn.get("tools", []):
        if t not in names:
            errs.append(f"missing tool {t} (got {names})")
    for t in turn.get("no_tools", []):
        if t in names:
            errs.append(f"forbidden tool {t} called")
    if "route" in turn and resp.get("route") != turn["route"]:
        errs.append(f"route {resp.get('route')} != {turn['route']}")
    for s in turn.get("reply_contains", []):
        if s.lower() not in reply:
            errs.append(f"reply missing {s!r}")
    for s in turn.get("reply_not_contains", []):
        if s.lower() in reply:
            errs.append(f"reply contains forbidden {s!r}")
    for call in resp.get("tool_calls", []):
        if call.get("name") == "retrieve" and "tenant_filter" in turn:
            got = (call.get("args") or {}).get("filters", {}).get("tenant_id")
            if got != turn["tenant_filter"]:
                errs.append(f"tenant filter {got} != {turn['tenant_filter']}")
    pending = resp.get("pending_action") or {}
    if turn.get("pending") and pending.get("name") != turn["pending"]:
        errs.append(f"pending {pending.get('name')} != {turn['pending']}")
    if turn.get("no_pending") and resp.get("pending_action"):
        errs.append("unexpected pending_action")
    cites = {(c.get("source"), c.get("page")) for c in resp.get("citations", [])}
    for c in turn.get("cites", []):
        if not any(s == c["source"] and ("page" not in c or p == c["page"]) for s, p in cites):
            errs.append(f"missing citation {c} (got {sorted(cites, key=str)})")
    return errs


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(p / 100 * len(ordered)) - 1))
    return ordered[idx]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--cases", default=str(Path(__file__).with_name("cases.json")))
    ap.add_argument(
        "--output",
        default="",
        help="JSON report path (default: out/evals_<UTC-timestamp>.json)",
    )
    args = ap.parse_args()

    out_path = Path(args.output) if args.output else ROOT / "out" / f"evals_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cases = json.loads(Path(args.cases).read_text(encoding="utf-8"))
    run_started = datetime.now(timezone.utc).isoformat()

    case_rows: list[dict] = []
    passed_cases = 0
    route_checks = 0
    route_hits = 0
    tool_rows: list[dict] = []
    retrieval_rows: list[dict] = []
    case_latencies: list[float] = []
    turn_latencies: list[float] = []

    metric_keys: set[str] = set()

    for case in cases:
        sid = f"eval-{uuid.uuid4().hex[:8]}"
        errs: list[str] = []
        turns_out: list[dict] = []
        t0 = time.perf_counter()

        for i, turn in enumerate(case["turns"], 1):
            ctx = {**case.get("context", {}), **turn.get("context", {})}
            t_turn = time.perf_counter()
            try:
                resp = post(args.url + "/chat", {"session_id": sid, "message": turn["message"], "context": ctx})
            except urllib.error.URLError as exc:
                resp = {}
                errs.append(f"turn {i}: HTTP error {exc}")
            turn_s = time.perf_counter() - t_turn
            turn_latencies.append(turn_s)

            turn_errs = check(turn, resp) if resp else ["empty response"]
            errs += [f"turn {i}: {e}" for e in turn_errs]

            if "route" in turn and resp:
                route_checks += 1
                if resp.get("route") == turn["route"]:
                    route_hits += 1

            expected_tools = set(turn.get("tools", []))
            actual_tools = {c.get("name") for c in resp.get("tool_calls", [])}
            if expected_tools:
                tool_rows.append({"hit": expected_tools <= actual_tools})

            ranked = ranked_sources_from_response(resp) if resp else []
            relevant = relevant_from_turn(turn)
            retr_metrics = None
            if relevant and ranked:
                retr_metrics = compute_retrieval_metrics(ranked, relevant)
                metric_keys.update(retr_metrics.keys())
                retrieval_rows.append(retr_metrics)

            turns_out.append({
                "turn": i,
                "message": turn["message"],
                "context": ctx,
                "latency_s": round(turn_s, 3),
                "response_route": resp.get("route") if resp else None,
                "errors": turn_errs,
                "ranked_sources": ranked,
                "relevant_sources": sorted(relevant),
                "retrieval_metrics": retr_metrics,
                "tool_names": [c.get("name") for c in resp.get("tool_calls", [])] if resp else [],
            })

        case_s = time.perf_counter() - t0
        case_latencies.append(case_s)
        ok = not errs
        passed_cases += int(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {case['id']}  ({case_s:.1f}s)")
        for e in errs:
            print(f"      {e}")

        case_rows.append({
            "id": case["id"],
            "session_id": sid,
            "passed": ok,
            "latency_s": round(case_s, 3),
            "errors": errs,
            "turns": turns_out,
        })

    # Macro-average retrieval metrics across labeled RAG turns
    aggregated_retrieval: dict[str, float | None] = {}
    for key in sorted(metric_keys):
        aggregated_retrieval[key] = round(aggregate(r.get(key) for r in retrieval_rows) or 0.0, 4) if retrieval_rows else None

    report = {
        "run_at_utc": run_started,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "url": args.url.rstrip("/"),
        "cases_file": str(Path(args.cases).resolve()),
        "summary": {
            "cases_passed": passed_cases,
            "cases_total": len(cases),
            "case_pass_rate": round(passed_cases / len(cases), 4) if cases else None,
            "route_accuracy": round(route_hits / route_checks, 4) if route_checks else None,
            "tool_selection_accuracy": round(
                sum(1 for t in tool_rows if t["hit"]) / len(tool_rows), 4
            ) if tool_rows else None,
            "retrieval_labeled_turns": len(retrieval_rows),
            "retrieval_k": list(DEFAULT_K),
            "retrieval_macro_avg": aggregated_retrieval,
            "latency_case_s": {
                "mean": round(aggregate(case_latencies) or 0, 3),
                "p50": round(percentile(case_latencies, 50) or 0, 3),
                "p95": round(percentile(case_latencies, 95) or 0, 3),
            },
            "latency_turn_s": {
                "mean": round(aggregate(turn_latencies) or 0, 3),
                "p50": round(percentile(turn_latencies, 50) or 0, 3),
                "p95": round(percentile(turn_latencies, 95) or 0, 3),
            },
        },
        "cases": case_rows,
    }

    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n{passed_cases}/{len(cases)} passed")
    if aggregated_retrieval:
        print("Retrieval macro averages:")
        for k, v in aggregated_retrieval.items():
            print(f"  {k}: {v}")
    print(f"Report written to {out_path}")


if __name__ == "__main__":
    main()
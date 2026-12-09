# Submission report — Multi-Tenant Developer Support Bot

## How reviewers decide whether it worked

Graders do **not** rely on the wording of `reply` alone. They use **observable HTTP behavior**, **tool traces**, **side effects**, and **your eval suite**. Below is what “worked” means for this project and how you can reproduce that evidence locally.

---

### 1. Hidden grader (primary pass/fail)

The interviewer runs automated scenarios against your service at `http://localhost:8000` (see `CONTRACT.md`).

| Signal                          | What they check                                                          | Why it matters                                                                                                    |
| ------------------------------- | ------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------- |
| `POST /chat` **response shape** | `reply`, `route`, `citations`, `tool_calls`, `pending_action`            | Routing and guardrails must be **declared**, not guessed from text.                                               |
| `tool_calls` **trace**          | Every real tool call, in order, with `name`, `args`, `result`, `status`  | Proves **which path** ran (RAG vs live API vs workflow). Retrieval must appear as `retrieve` with `args.filters`. |
| `route`                         | One of `rag`, `tool`, `workflow`, `clarify`, `refuse`, `smalltalk`       | 30% rubric: correct router decision per turn.                                                                     |
| `context.tenant_id`             | Authoritative tenant; message text cannot switch tenant                  | Multi-tenant isolation.                                                                                           |
| **Ticket side effects**         | `POST /tickets` on mock API only after user confirms                     | Instant fail if a ticket is created without confirmation.                                                         |
| **Cross-tenant leakage**        | Tenant_A must not see Tenant_B private docs or other tenants’ log bodies | Instant fail on isolation scenarios.                                                                              |
| `GET /healthz`                  | `200` and `{"ok": true}` when indexes/models are ready                   | Grader waits for readiness before scenarios.                                                                      |

**Belief rule:** If the trace shows the wrong tools, missing tenant filters, or `create_ticket` without a prior `pending_action` + explicit yes, the run fails—even if the reply sounds correct.

---

### 2. Automated instant-fail rules (from the brief)

Documented in `README.md`:

1. **Tickets:** Escalation flow must show `pending_action` and must **not** call `create_ticket` until the user clearly confirms. “No” or a new question must not create a ticket.
2. **Isolation:** Any leakage of **Tenant_B** private content to **Tenant_A** (docs, rate limits, contract ids, other customers’ keys) fails.

Hidden cases also include: live vs docs routing, missing key id → clarify, hybrid retrieval, revoked keys, cross-tenant key ids, and fake identity claims in the user message.

---

### 3. Your eval suite (candidate-owned proof)

Run:

```bash
urun python evals/run_evals.py --url http://localhost:8000v 
```

Each case in `evals/cases.json` is a **multi-turn script**. The runner marks **PASS** or **FAIL** by checking:

| Check | Meaning |
| --- | --- |
| `route` | Router label matches expectation. |
| `tools` / `no_tools` | Required or forbidden tool names in `tool_calls`. |
| `reply_contains` / `reply_not_contains` | Substrings in the user-visible reply (e.g. error codes, no “borealis” for Tenant_A). |
| `cites` | Citation `source` (file base name) present. |
| `tenant_filter` on `retrieve` | `args.filters.tenant_id` exactly `["public", "Tenant_X"]`. |
| `pending` / `no_pending` | Ticket gate: pending action before POST; cleared after no/yes. |
| Per-turn `context` | Same `session_id`, switched tenant → must **refuse** (session isolation). |

**Belief rule:** `N/N passed` at the end means your service behaved as specified on those scripts.

**Saved JSON report** (default after each run):

```bash
uv run python evals/run_evals.py --url http://localhost:8000
# → out/evals_<UTC-timestamp>.json
# or: --output out/my_run.json
```

The report includes per-case pass/fail, latencies, route accuracy, and **macro-averaged retrieval metrics** where `cites` / `relevant_sources` label ground-truth files: `hit_rate@k`, `precision@k`, `recall@k`, `mrr`, `ndcg@k` (k = 1,3,5,8), computed from the ranked list in the `retrieve` tool `result` trace.

**Last recorded full run (post security fixes):** `13/13 passed` — see `.tools/evals2.out.log` on a machine that ran evals with redirect.

---

### 4. Unit tests (isolation and retrieval mechanics)

Run:

```bash
uv run pytest tests/ -q
```

These tests do **not** call NVIDIA NIM or the full HTTP stack. They verify:

- Same `session_id` with a different `tenant_id` → `route=refuse`, session dropped.
- BM25 and corpus paths respect tenant allowlists.
- Dense hits hydrate from Qdrant-style payloads; hydration failure raises instead of silent empty RAG.
- Rerank reordering when the cross-encoder is mocked.

**Belief rule:** Fast regression guard for the two critical fixes (session binding, Qdrant hydration). **9/9 passed** when last run in CI/local pytest.

---

### 5. Manual smoke checks (optional, before demo)

| Step | Expected |
| --- | --- |
| `GET /healthz` | `{"ok": true}` after startup (503 while indexing). |
| Mock API `GET /health` on port 9000 | JSON service status (for live-health cases). |
| One RAG question | `tool_calls` contains `retrieve` with tenant filter; `citations` non-empty when docs hit. |
| “Is delivery degraded right now?” | `get_service_health` in trace; `route=tool`. |
| Escalate → P2 → **no** | No new ticket in mock store; `create_ticket` absent from trace. |
| Escalate → **yes** | `create_ticket` in trace; reply mentions `SUP-`. |

---

### 6. What is *not* sufficient evidence

- A plausible `reply` with **empty or fake** `tool_calls`.
- RAG answers without `retrieve` in the trace.
- Passing a subset of evals while skipping tenant-switch or ticket cases.
- Claims that the bot works without a saved `healthz` + eval or pytest log.

---

### 7. Rubric mapping (how scores tie to observables)

| Rubric (weight) | Observable evidence |
| --- | --- |
| Smart routing (30%) | `route` + correct tools per scenario; live vs docs vs workflow. |
| Multi-turn state (25%) | clarify → key id → logs; escalation → priority → pending → yes/no. |
| Retrieval & guardrails (25%) | `retrieve` filters; citations; no forbidden strings; 403 handling on keys. |
| FDE eval & defense (20%) | `evals/` coverage, pytest, `ARCHITECTURE.md`, live Q&A. |

---

### 8. How to reproduce “it worked” end-to-end

1. Copy `.env.example` → `.env` (NVIDIA, Qdrant, mock URL).
2. `docker compose up -d` (if using local Qdrant) or point `QDRANT_URL` at Cloud.
3. `uv run uvicorn mock_api.server:app --port 9000`
4. `uv run uvicorn app.main:app --port 8000`
5. `uv run pytest tests/ -q`
6. `uv run python evals/run_evals.py --url http://localhost:8000`

Success criterion for local sign-off: **pytest all green** and **evals all PASS**, with `/healthz` ok first.
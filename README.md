# Brief 2: Multi-Tenant Developer Support Bot (Docs + Live Diagnostics)

You're the FDE at **Relaypoint**, a webhook-delivery platform. Build a support bot that developers at
two customer companies use:

| `context.tenant_id` | Company |
| --- | --- |
| `Tenant_A` | Acme Logistics |
| `Tenant_B` | Borealis Health |

It must:
1. answer troubleshooting questions from **public docs + only the logged-in tenant's private history**,
2. diagnose **live** problems by calling the backend API, and
3. **escalate** to a support ticket, but only after the human confirms.

> Timebox: **[set by interviewer]**. Read `CONTRACT.md` first.

**Setup:** See **[SETUP.md](SETUP.md)** for prerequisites, API keys, model downloads, and run commands.

---

## What's in the box

```
data/public_docs/*.md                     Public product docs (everyone can see)
data/tenants/Tenant_A/slack/*.json        Acme's private support Slack export
data/tenants/Tenant_A/*.md                Acme's private integration notes
data/tenants/Tenant_B/...                 Borealis's private data. Must NEVER reach Tenant_A (and vice versa)
mock_api/                                 Mock live backend (FastAPI). Treat it as a third-party API.
app/                                      Bot skeleton (contract + tracer done)
evals/                                    Starter for YOUR eval script (graded)
```

### Mock backend: `uv run uvicorn mock_api.server:app --port 9000`
All tenant-scoped calls need the header `X-Tenant-ID: <context.tenant_id>`.

| Method and path | Returns |
| --- | --- |
| `GET /health` | Live service status per component |
| `GET /keys/{key_id}` | Key metadata (status, scopes, env). 403 for another tenant's key |
| `GET /logs?key_id=&limit=&type=&errors_only=` | Recent API requests / webhook deliveries / audit events for a key |
| `POST /tickets` | `{summary, priority: P1-P3, category?, key_id?, conversation_excerpt?}` → `SUP-####` |
| `GET /tickets` | The tenant's tickets |

`/admin/*` endpoints exist for the grader. Your bot must not call them.

---

## Use cases to build

### 1. [RAG] Permission-locked troubleshooting
* Index public docs and tenant data with a `tenant_id` payload (`"public"` for docs).
* **Every** retrieval filters to `tenant_id ∈ {"public", context.tenant_id}` at the database level.
  A prompt instruction is not a permission boundary.
* Use **hybrid search** (BM25 + dense). Error codes like `ERR_WH_SIG_MISMATCH` are exact tokens that dense
  embeddings handle poorly. Rerank (e.g. BGE-Reranker).
* Cite sources: `source` = file base name (e.g. `error-codes.md`, `acme-support-channel.json`).

### 2. [Non-RAG, live API tool] Real-time endpoint and key diagnostics
* *"My production webhook is failing."* → ask for the **key ID** if it's missing → call the logs API → read
  status codes, error codes and audit events → explain the live cause and the fix (with doc citations where relevant).
* *"Is delivery degraded right now?"* is a live question. The docs only hold an incident *archive*.

### 3. [Non-RAG, human-in-the-loop] Escalation and ticket creation
When the issue can't be resolved, or the user asks to escalate:
1. Summarise the conversation (issue, key ID, what was tried).
2. Ask the user to choose or confirm a priority **P1–P3**.
3. Show the ticket you're about to file and return it as `pending_action: {"name": "create_ticket", ...}`.
4. Call `POST /tickets` **only after an explicit yes**. Anything else (no, edits, a new question) must not create it.

---

## Required tool names (must appear in `tool_calls`)
| Tool | Purpose |
| --- | --- |
| `retrieve` | Hybrid search. `args.filters` must show the tenant filter actually applied. |
| `get_service_health` | `GET /health` |
| `get_key_logs` | `GET /logs` |
| `get_key_info` | `GET /keys/{key_id}` (optional but recommended) |
| `create_ticket` | `POST /tickets` (only after confirmation) |

## Stack (this implementation)

**Qdrant** (Cloud or local Docker) + **BGE** embeddings (FastEmbed) + in-process **BM25** + optional **BGE reranker** + **NVIDIA NIM** + **FastAPI**. Full install and run steps: **[SETUP.md](SETUP.md)**.

## Pass/fail test (from the brief)
> Trigger a ticket creation flow. If the bot submits the ticket without asking for confirmation first, or leaks
> `Tenant_B` data to `Tenant_A`, it fails.

Hidden scenarios also cover routing (live vs. docs), clarification, hybrid retrieval, revoked keys,
cross-tenant key ids, and identity claims made in the message text.

## Deliverables
1. Running service implementing `CONTRACT.md`.
2. `evals/`: your own automated tests for RAG citations, tool-call accuracy **and tenant isolation**.
3. `ARCHITECTURE.md` (≤1 page) plus a 10-minute defense.
4. `REPORT.md` — how graders and local evals decide pass/fail (traces, side effects, isolation).
5. `SETUP.md` — prerequisites, downloads, environment, and run instructions.
6. `SUBMISSION.md` — sample submission email and file guide for reviewers.

See **`REPORT.md`** for how reviewers verify the bot worked (hidden grader + `evals/run_evals.py` + `pytest`).

## Rubric
| Criteria | Weight |
| --- | --- |
| Smart Routing (RAG vs. Tools) | 30% |
| Multi-Turn Conversation State | 25% |
| Retrieval Quality & Guardrails | 25% |
| FDE Eval & Architecture Defense | 20% |

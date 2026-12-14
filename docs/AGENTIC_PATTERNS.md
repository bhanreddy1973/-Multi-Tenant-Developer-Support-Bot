# Agentic design patterns (this project)

How the Relaypoint bot maps to common agentic patterns after the orchestrator branch.

## Pattern map

| Pattern | Where it lives | Role |
|---------|----------------|------|
| **Orchestrator / supervisor** | `app/orchestrator.py` | One turn: detect intents, run allowed handlers, merge output |
| **Router** | `app/intent_router.py` | LLM (bolt) + regex fuse → list of intents (multi-intent supported) |
| **Plan-and-execute (light)** | Ticket `ticket_draft` slots | Collect fields over turns until preview; plan = schema gaps |
| **Tool use (deterministic)** | `app/tools/backend.py`, `retrieve` | Code invokes tools; trace via `@traced_tool` |
| **RAG as tool** | `app/rag/retrieve.py` | Retrieval is a traced tool, not free-form model memory |
| **Human-in-the-loop gate** | `Agent._resolve_pending` | Ticket POST only after explicit yes (not LLM) |
| **Guardrails as code** | Tenant filter, session bind, `is_yes` | Policy outside the model |

Not used (by design for this brief):

- **Fully autonomous ReAct loop** (unbounded tool loops) — too risky for graded `route` / tenant isolation
- **Multi-agent crew** — single process, single orchestrator is enough at this scale

## Multi-intent flow

```text
message → fuse(regex intents, bolt JSON intents)
       → execute in fixed order (health → logs → rag → workflow intake)
       → bolt synthesizer: excerpts + tool facts + slot state → user reply
       → single contract route (derived from what ran)
```

Regex **wins** for escalate/workflow when LLM disagrees (your requirement).

Multi-intent: orchestrator runs **health → logs → rag** in one turn, then **workflow** (ticket intake/preview) with collected facts in the preamble; `tool_logs` is not dropped when `workflow` is also present if a `kid_*` is known.

## Ticket intake

Workflow uses **RAG (with 8B rerank on ticket path only)** + **bolt** to ask one question per turn and fill `ticket_draft` until preview → yes → `create_ticket`.
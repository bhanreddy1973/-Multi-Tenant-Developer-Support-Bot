# Architecture

One FastAPI process (`app/main.py`) serves the graded chat contract. NVIDIA NIM does the wording. Qdrant Cloud stores 768-d BGE vectors. BM25 runs in process. Nothing in the product path calls Ollama or `/admin/*`.

## Routing

`Agent._classify` picks the route from the message, then code runs the tools. `context.tenant_id` is the only identity. A claim in the message does not change the tenant, the Qdrant filter, or the `X-Tenant-ID` header.

| Situation | Route | Tools |
| --- | --- | --- |
| Docs, error codes, private notes | `rag` | `retrieve` |
| Live platform status | `tool` | `get_service_health` |
| Key or webhook failure, key id missing | `clarify` | none, then logs on the next turn |
| Key or webhook failure, key id known | `tool` | `get_key_info`, `get_key_logs`, then `retrieve` for the fix |
| User asks to escalate | `workflow` | `create_ticket` only after an explicit yes |
| Unknown tenant | `refuse` | none |

Session state is an in-memory dict keyed by `session_id`, **bound to the opening `context.tenant_id`** (and optional `customer_id`). Reusing the same `session_id` with another tenant returns `route=refuse` and drops the session so history and `pending_action` cannot cross accounts.

## Tenant filter

Every dense query uses a Qdrant payload filter, `tenant_id` in `{public, context.tenant_id}`, built in `tenant_filter`. BM25 scores only rows with those same ids, loaded from the corpus written at ingest. The filter dict is the `filters` argument of `retrieve`, so it shows up in `tool_calls`. A 403 from the mock API is explained as "not on this account" and the other tenant's log body is not copied into the reply.

## Ticket gate

`create_ticket` is called only from `_resolve_pending`, and only when `state["pending_action"]` is already set and `is_yes` matches the whole message. "No", a priority edit, or a new question clears or updates that pending action and does not post. Priority is collected before the pending action exists. The HTTP client will post if invoked; the agent never invokes it on the way into the gate.

## Retrieval

Ingest chunks Markdown by heading and Slack by message, with full `text` in each Qdrant payload. Dense hits hydrate from those payloads (not from a required local file). BM25 rebuilds from `.index/chunks.json` when present, otherwise scrolls authorized payloads from Qdrant. RRF fuses dense and sparse lists; BGE rerank runs when enabled and loads successfully (status is logged).

## Why this shape

The workflows are a handful of state transitions, so a custom router is easier to grade and to defend than a graph framework. Qdrant Cloud is already where the index lives, with the same metadata filter a local container would apply. In-memory sessions match a single-process grader. Hybrid search exists because error codes are exact tokens and paraphrases are not.

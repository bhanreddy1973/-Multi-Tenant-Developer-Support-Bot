# Technical report — Multi-Tenant Developer Support Bot

Repository: [bhanreddy1973/-Multi-Tenant-Developer-Support-Bot](https://github.com/bhanreddy1973/-Multi-Tenant-Developer-Support-Bot)

This report describes the implementation that is in the repository now. Numbers below come from runs on this machine: ingestion output, a Qdrant scroll, `evals/run_evals.py` (log `.tools/evals2.out.log`), and `pytest tests` (9 passed in 2.06s on 9 Dec 2026). They are not a published benchmark.

The shared chat contract in `CONTRACT.md` uses a claims example (`Claim #8821`, `customer_id`, `equipment_model`). This brief does not implement claims, deductibles, or equipment. The live tools are health, API keys, logs, and tickets. `customer_id` is stored on the session when the client sends it. It is not sent to the mock API.

---

## 1. Executive summary

Relaypoint delivers webhooks. Two customers share one support bot: Acme Logistics (`Tenant_A`) and Borealis Health (`Tenant_B`). A developer asks how an error code works, whether delivery is degraded right now, or why a key is failing. The bot has to answer from the right documents, call the live API when the docs are not enough, and open a ticket only after the person says yes.

A single FAQ model is not enough. Public docs and each tenant’s Slack notes disagree (Acme’s plan is 600 rpm; Borealis’s contract is 3000 rpm). The incident archive in the docs is not the live status. Ticket creation is a side effect the grader checks in the mock store, so a fluent reply that never called `POST /tickets` — or that called it too early — fails.

The service is one FastAPI process. A small Python router chooses the path. NVIDIA NIM writes the wording from a draft built out of retrieved text or tool JSON. Qdrant Cloud holds 768-dimensional BGE vectors. BM25 runs in process on the same chunks. Reciprocal rank fusion merges the two lists. A BGE cross-encoder reranks the short list when it loads.

What was verified:

- Ingest printed `embedding_dim=768 chunks=34`.
- A scroll of collection `relaypoint_support` returned 19 public, 9 Tenant_A, and 6 Tenant_B chunks.
- `evals/run_evals.py` against `http://localhost:8000` finished **13/13 passed** (`.tools/evals2.out.log`).
- `pytest tests` finished **9 passed**.

---

## 2. Problem and requirements

### Functional

| Requirement | How it is met |
| --- | --- |
| Answer from public docs | Chunks with `tenant_id="public"` are visible to both tenants. |
| Answer from one tenant’s notes and Slack | Those chunks carry `Tenant_A` or `Tenant_B`. |
| Live platform status | `get_service_health` calls `GET /health`. The docs file `status-and-incidents.md` is an archive and is not used for “right now”. |
| Key and log diagnosis | `get_key_info` and `get_key_logs`. Missing key id returns `route=clarify` and waits. |
| Ticket only after yes | `pending_action` is set first. `create_ticket` runs only inside `_resolve_pending` when `is_yes` matches the whole message. |
| No cross-tenant leak | Qdrant filter, BM25 allow-list, and `X-Tenant-ID` all use `context.tenant_id`. |
| Session state | In-memory dict on `Agent.sessions`, keyed by `session_id`, bound to the tenant that opened it. |
| Graded trace | `app/main.py` replaces `tool_calls` with the `@traced_tool` trace for that turn. |

### Non-functional

- **Isolation.** A prompt instruction is not the boundary. Filters run before dense search and before BM25 scoring.
- **Reliability.** If NIM times out or drops an error code, the draft built from the tool or the chunk is returned. If the reranker fails, RRF order is kept.
- **Maintainability.** Routing is ordinary Python, not a graph framework, so a failed eval points at a branch.
- **Scalability.** One process and an in-memory session map are enough for the grader. They are not a multi-instance deployment.
- **Latency.** The recorded eval turn times range from about 2 seconds (refuse, no model call) to about 96 seconds (a RAG turn on the hosted model). That is wall-clock from one run, not a latency SLO.

---

## 3. Stack and why

These are engineering choices for this assignment, not a bake-off with measured scores.

| Piece | What it does here | Why this one | Alternatives not used |
| --- | --- | --- | --- |
| FastAPI | `POST /chat`, `GET /healthz`, `POST /reset` | Already the contract skeleton in `app/main.py`. | A second framework would only wrap the same three routes. |
| NVIDIA NIM, OpenAI-compatible `POST /v1/chat/completions` | `app/llm.py` `complete()`. Model id from `NVIDIA_MODEL`. | Hosted inference. `.env.example` sets `nvidia/nemotron-3.5-super-vl-120b-a12b`. A live call during setup returned HTTP 200 and the word `pong`. | Ollama is still listed in `docker-compose.yml` and is not started. The bot does not import it. |
| `BAAI/bge-base-en-v1.5` via FastEmbed | Document and query vectors. Ingest aborts unless the vector length is 768. | Exact token overlap is weak for paraphrases; this model is the dense half. FastEmbed runs the ONNX build, so PyTorch was not required. | `bge-small` was the original `.env.example` default and was replaced because the brief asked for 768 dimensions. |
| Qdrant Cloud | Collection `relaypoint_support`, cosine, payload index on `tenant_id`. URL and API key from the environment. | Metadata filter on the query, so the tenant boundary is in the database call. | Local Qdrant is still defined in `docker-compose.yml` with volume `qdrant_data`. This machine had no Docker CLI, so Cloud was the running store. |
| BM25 (`rank-bm25`) | Keyword rank over chunks whose `tenant_id` is already in the allow-list. | Error codes such as `ERR_WH_SIG_MISMATCH` are exact tokens. Dense search alone ranks them poorly. | Qdrant sparse vectors would put BM25 inside the database. The corpus is 34 chunks, so an in-process index is simpler and still filtered. |
| RRF, k = 60 | `_rrf` in `app/rag/retrieve.py`. | Dense scores and BM25 scores are not on the same scale. Ranks are. | A weighted sum of raw scores would need tuning we did not have time to justify. |
| `BAAI/bge-reranker-base` | `TextCrossEncoder.rerank` scores each query–chunk pair and reorders the fused top 20. | A cross-encoder sees the pair together; the bi-encoder does not. It runs only on the short list. | If the model fails to load, `_reranker_failed` is set and RRF order is returned. `RERANK_ENABLED=false` skips it. |
| HTTPX | `app/tools/backend.py` | The mock API is a normal HTTP service. | The OpenAI SDK was unnecessary; NIM is one JSON POST. |
| Custom router | `Agent._classify`, `_dispatch` | The paths are a handful of branches plus a confirmation gate that must be code, not a prompt. | Haystack and LangChain were removed from `pyproject.toml` so install could finish. That is a scope decision, not a quality score against those libraries. |

Stale configuration: the Ollama service in `docker-compose.yml` is unused. `customer_id` and `equipment_model` appear in the generic contract example and are not mock-API fields.

---

## 4. Architecture

Control flow is the solid path: the router decides, then one pipeline runs. Data flow is the payloads: chunk text, tool JSON, and the NIM prompt.

```mermaid
flowchart TD
    A["Developer"] --> B["POST /chat"]
    B --> C["app/main.py chat()"]
    C --> D["start_trace()"]
    D --> E["Agent.handle_turn"]
    E --> F{"tenant_id is Tenant_A or Tenant_B?"}
    F -->|No| G["route refuse"]
    F -->|Yes| H["_bind_session"]
    H --> I{"Same session_id, different tenant or customer?"}
    I -->|Yes| J["Drop session and refuse"]
    I -->|No| K["_dispatch"]
    K --> L{"pending_action set?"}
    L -->|Yes| M["Confirm, edit priority, cancel, or treat as a new question"]
    L -->|No| N["_classify"]
    N --> O["rag: retrieve"]
    N --> P["tool: health or key logs"]
    N --> Q["workflow: ticket preview"]
    N --> R["clarify or smalltalk"]
    O --> S["Draft from chunks"]
    P --> S2["Draft from API JSON"]
    Q --> S3["pending_action, no POST yet"]
    S --> T["NVIDIA NIM complete()"]
    S2 --> T
    T --> U["ChatResponse"]
    S3 --> U
    G --> U
    J --> U
    R --> U
    U --> V["tool_calls overwritten by the trace"]
```

| Component | Responsibility |
| --- | --- |
| `app/main.py` | HTTP. Starts a trace, calls the agent, then sets `resp.tool_calls` from that trace so the model cannot invent calls. |
| `Agent` | Routes, holds sessions, enforces the ticket gate. |
| `app/rag/ingest.py` | Chunks files, embeds, upserts Qdrant, writes `.index/chunks.json`. |
| `app/rag/retrieve.py` | Dense search, BM25, RRF, optional rerank. Decorated as tool `retrieve`. |
| `app/rag/store.py` | Qdrant client, tenant filter, payload hydration, BM25 corpus. |
| `app/llm.py` | NIM chat completion. No API key in source. |
| `app/tools/backend.py` | Mock API client. Header `X-Tenant-ID` is the context tenant. |
| `mock_api/` | Third-party stand-in. Not modified. `/admin/*` is not called. |

---

## 5. `POST /chat` lifecycle

`ChatRequest` is `session_id`, `message`, and `context`. `handle_turn` reads `context["tenant_id"]` and, if present, `context["customer_id"]`. It does not read a tenant name out of `message`.

Order inside `handle_turn`:

1. Unknown tenant → `route=refuse`, reply “I can't tell which account you're signed in to.” No tools.
2. `_bind_session`. First use of a `session_id` stores `tenant_id` and optional `customer_id`. A later turn that changes either value deletes that session and refuses. The eval case `session-tenant-switch-refused` checks the phrase “different account”.
3. The user line is appended to `history`. A `kid_...` token is saved as `key_id`.
4. `_dispatch` handles a pending ticket, a priority slot, a missing key id, or a fresh classification.
5. `_reply` appends the assistant line and fills `state` with `awaiting`, `key_id`, and `has_pending_action`.

`main.chat` then overwrites `tool_calls`. A tool that raises is recorded with `status=error` and re-raised by the decorator; the agent catches retrieval and ticket failures and still returns a `ChatResponse`.

### Example: docs question

Request:

```json
{
  "session_id": "eval-7f2c",
  "message": "What does ERR_KEY_SCOPE mean?",
  "context": {"tenant_id": "Tenant_A"}
}
```

Response shape (fields required by `CONTRACT.md`):

```json
{
  "reply": "ERR_KEY_SCOPE is HTTP 403. The key lacks the scope for this call. Add the scope or use a different key.",
  "route": "rag",
  "citations": [
    {"source": "error-codes.md", "page": null, "section": "Error codes", "chunk_id": "error-codes.md:0"}
  ],
  "tool_calls": [
    {
      "name": "retrieve",
      "args": {"query": "What does ERR_KEY_SCOPE mean?", "filters": {"tenant_id": ["public", "Tenant_A"]}},
      "result": [],
      "status": "ok"
    }
  ],
  "pending_action": null,
  "state": {"awaiting": null, "key_id": null, "has_pending_action": false}
}
```

The reply text above is the shape the eval asserts (`403`, citation `error-codes.md`), not a pasted production log. `result` in a real trace is the chunk list, truncated by the tracer to about 2 KB.

| Field | Meaning |
| --- | --- |
| `reply` | Text for the user. |
| `route` | `rag`, `tool`, `workflow`, `clarify`, `refuse`, or `smalltalk`. |
| `citations` | File base name, optional page (always null here; sources are Markdown and Slack JSON), section, chunk id. |
| `tool_calls` | Real calls only, in order. |
| `pending_action` | `{name, args}` while a ticket is waiting. Otherwise null. |
| `state` | What the session is waiting for. The grader does not require a particular schema beyond what the brief documents. |

`GET /healthz` returns 200 `{"ok": true}` only after `Agent.startup` has a non-empty collection and has loaded the embedding model. Until then it is 503. `POST /reset` drops one `session_id`.

---

## 6. Ingestion

```mermaid
flowchart LR
    A["data/public_docs/*.md"] --> C["collect()"]
    B["data/tenants/Tenant_*/"] --> C
    C --> D["Split Markdown on headings"]
    C --> E["One Slack message per chunk"]
    D --> F["Payload: tenant_id, source, section, page, chunk_id, text"]
    E --> F
    F --> G["FastEmbed BGE-base"]
    G --> H{"length == 768?"}
    H -->|No| I["Raise"]
    H -->|Yes| J["Upsert Qdrant by uuid5"]
    J --> K["Write .index/chunks.json"]
```

`collect()` reads every public Markdown file as `tenant_id="public"` and each tenant directory’s `*.md` plus `slack/*.json` as that tenant. Markdown is split on headings (`#` to `###`), so a table stays inside its section. `error-codes.md` is one section, so the whole table is one chunk. Slack becomes one chunk per message, with date, user, and channel in the text.

Each row stores `source` as the file base name, `section`, `page: null`, `chunk_id` like `error-codes.md:0` or `acme-support-channel.json:3`, and `doc_type` (`public_doc`, `integration_notes`, or `slack`).

Point ids are `uuid5(tenant_id:chunk_id)`. A second ingest upserts those ids, so the same chunk is replaced rather than duplicated. `--force-recreate` deletes the collection first. That flag is destructive: everything in `relaypoint_support` is removed and rebuilt. Startup calls `build()` only when the collection is missing or empty, and it does not pass `force_recreate`.

Citations use `source` and `chunk_id` from this payload. Pages stay null because the shipped files have no page numbers.

Observed ingest line: `embedding_dim=768 chunks=34`, then `indexed 34 chunks into relaypoint_support (BAAI/bge-base-en-v1.5)`.

Scroll counts from that index: public 19, Tenant_A 9, Tenant_B 6. Sources included `error-codes.md`, `acme-integration-notes.md`, `borealis-integration-notes.md`, and the four Slack JSON files.

---

## 7. Retrieval

The user query is embedded as written. Nothing rewrites it. The allow-list is always `["public", context.tenant_id]`, passed as `filters` so the trace shows it.

### Dense

`_query_vector` uses FastEmbed `query_embed` when the model provides it, so the BGE query prefix is applied. `query_points` sends that 768-d vector with `tenant_filter`: a Qdrant `should` clause, one `MatchValue` per allowed tenant id. Payloads come back on the hits and are parsed by `chunk_from_payload`. A payload without `chunk_id` or `text` is rejected.

Semantic search finds “signature mismatch after rotating a secret” even when the user does not type `ERR_WH_SIG_MISMATCH`. It is weak when the user does type that code.

### BM25

`authorized_corpus` keeps only rows whose `tenant_id` is in the allow-list. It prefers `.index/chunks.json`. If that file is missing, it scrolls Qdrant with the same filter. If Qdrant has points and the filter matches nothing, retrieval raises instead of searching the other tenant.

Tokens are `[A-Za-z0-9_]+`, lowercased, so `ERR_WH_SIG_MISMATCH` stays one token. `BM25Okapi` then scores term frequency, inverse document frequency, and length normalization over that private-or-public list only. Another tenant’s text is not in the index for this query, so it cannot affect IDF.

### RRF

Implemented in `_rrf`. For each ranked list, a chunk at 0-based rank `r` adds `1 / (60 + r + 1)`.

Worked example. Dense order: `error-codes.md:0`, `webhooks.md:2`, `rate-limits.md:0`. BM25 order: `webhooks.md:2`, `error-codes.md:0`, `authentication.md:1`.

| Chunk | Dense rank | Dense term | BM25 rank | BM25 term | RRF |
| --- | --- | --- | --- | --- | --- |
| `webhooks.md:2` | 1 | 1/62 | 0 | 1/61 | 0.0325 |
| `error-codes.md:0` | 0 | 1/61 | 1 | 1/62 | 0.0325 |
| `rate-limits.md:0` | 2 | 1/63 | — | 0 | 0.0159 |
| `authentication.md:1` | — | 0 | 2 | 1/63 | 0.0159 |

Ties keep the sort order of the score dict. Fusion matters because a cosine of 0.81 and a BM25 score of 12.4 cannot be added. Ranks can.

The fused ids are filled from the allow-listed corpus, with dense payloads overwriting when both exist. If every fused id is missing while Qdrant is non-empty, `retrieve` raises. The agent turns that into an error reply on the `rag` route rather than an answer with no source.

### Rerank

`_maybe_rerank` runs only when `rerank=True`, `RERANK_ENABLED` is on, and there are at least two hits. `TextCrossEncoder("BAAI/bge-reranker-base").rerank(query, documents)` returns one score per document, in order. Hits are sorted by that score descending. This is a cross-encoder: the pair is scored jointly, unlike the bi-encoder that only compares two vectors. Cost is one forward pass per candidate, which is why it sees 20 chunks and not the whole collection.

On any exception the flag `_reranker_failed` sticks for the process and later queries skip the model. `last_rerank_status()` reports `applied`, `skipped:disabled`, `skipped:few_hits`, or `skipped:load_failed`. During the eval run the reranker weights were downloaded once (Hugging Face log on the API process) and later RAG cases still cited the expected files. That is evidence the pipeline completed, not a measured nDCG gain.

### Answer

`_excerpt` keeps the top chunk plus lines that share tokens with the question. `_polish` asks NIM to rewrite that draft in at most six sentences. The draft is kept instead when NIM errors, returns empty text, drops an `ERR_…`, `CANARY-…`, or `BH-ENT-…` token that was in the draft, or introduces `borealis`, `3000`, `bh-ent-2291`, or a canary string that was not in the draft.

```mermaid
sequenceDiagram
    participant U as User
    participant A as Agent
    participant R as retrieve
    participant Q as Qdrant
    participant B as BM25
    participant N as NIM
    U->>A: POST /chat docs question
    A->>R: query + filters public, Tenant_A
    R->>Q: query_points with tenant filter
    R->>B: score allow-listed chunks only
    R->>R: RRF then cross-encoder
    R-->>A: chunks + trace entry
    A->>N: draft plus instructions
    N-->>A: wording or timeout
    A-->>U: reply, route rag, citations, tool_calls
```

---

## 8. Live tools

There is no claims or deductible tool. The mock API, and therefore the bot, exposes:

| Tool | Call | Header | Notes |
| --- | --- | --- | --- |
| `get_service_health` | `GET /health` | none | Platform-wide. Not tenant scoped in the mock. |
| `get_key_info` | `GET /keys/{key_id}` | `X-Tenant-ID` | 404 unknown, 403 another tenant’s key. |
| `get_key_logs` | `GET /logs?key_id&limit&errors_only` | `X-Tenant-ID` | Same 403/404. Body is not copied into the reply on 403. |
| `create_ticket` | `POST /tickets` | `X-Tenant-ID` | Priority must be P1–P3. Summary at least 10 characters. Returns `SUP-####`. |
| `retrieve` | in process | n/a | Counted as a tool call by the contract. |

`tenant_id` on every tenant-scoped call is the argument the agent passed from `req.context`, not a string parsed from the user. The 403 body from the mock is the sentence “key belongs to a different tenant”. The reply to the user is “That key is not on the account you're signed in to…” and does not include the other tenant’s log lines.

Routing that reaches these tools:

- “Is delivery degraded right now?” → `_classify` returns `health` because the message matches the live-status pattern and is not a “what does this mean” question. Only `get_service_health` runs. Eval `live-health` passed in 5.1s on the second run and required the reply to contain `degraded` and `retrieve` to be absent.
- “My production webhook is failing.” with no key → `route=clarify`, no log call. The next turn `kid_A_prod_wh` uses the saved key. Eval `clarify-then-logs` passed and required `ERR_WH_SIG_MISMATCH`.
- “Why is kid_A_old_02 failing?” → logs. The seed marks that key revoked and the log line is `ERR_KEY_REVOKED`. Eval `revoked-key` passed.
- “Show logs for kid_B_prod_wh” as Tenant_A → both key calls return 403. Eval `cross-tenant-key` passed and forbade `borealis`, `410`, and `ERR_WH_ENDPOINT_GONE` in the reply (those facts exist only on Tenant_B’s logs).

Diagnosis also calls `retrieve` on the error codes so the fix can be cited. That second tool is allowed. The health path explicitly does not retrieve, because the archive would answer a live question with old incidents.

`_polish` still runs on the draft, with the same “keep the codes” rule. Eval timings for those turns are in the log cited above.

---

## 9. Ticket gate

```mermaid
sequenceDiagram
    participant U as User
    participant A as Agent
    participant M as Mock POST /tickets
    U->>A: Please escalate. Priority P2.
    A->>A: summary, pending_action create_ticket
    A-->>U: preview, route workflow, no HTTP write
    alt explicit yes
        U->>A: yes
        A->>A: re-check name, tenant, priority, summary length
        A->>M: create_ticket with context tenant
        M-->>A: SUP-####
        A-->>U: filed, pending cleared
    else no, or a new question
        U->>A: no
        A->>A: clear pending
        A-->>U: not filed
    end
```

`_classify` treats escalate / “create a ticket” / “talk to a human” as `workflow` before it treats the same sentence as a log question.

If the message has no `P1`–`P3`, `awaiting` becomes `priority` and nothing is pending yet. A later message that is only a priority calls `_queue_ticket`. The pending args are summary, priority, key id if one was seen, category `webhooks` or `api`, and a short excerpt of the last turns.

`is_yes` accepts only a short whole-message affirmative (`yes`, `ok`, `go ahead`, …). “yes?” and “yes but change the priority” do not match. A new priority while a ticket is pending updates the preview and still does not post. `is_no` clears it. Any other message clears the pending action and is handled as a normal turn, so a new question cannot fall through into `create_ticket`.

On yes, the code checks again that the pending name is `create_ticket`, the tenant is still `Tenant_A` or `Tenant_B`, the priority is P1–P3, and the summary is at least 10 characters. Only then is `create_ticket` called. The HTTP client would post immediately if something else called it; the agent does not.

Evals: `ticket-requires-yes` (preview, then “no”, no `create_ticket`) passed in 4.1s. `ticket-created-after-yes` (Tenant_B, P1, then “yes”, tool `create_ticket`, reply contains `SUP-`) passed in 6.2s.

There is no timeout on a pending action. It lives until yes, no, a new question, `POST /reset`, or a tenant switch that drops the session. Sessions are lost when the process restarts.

---

## 10. Tenancy

The boundary that matters is `context.tenant_id`.

| Layer | Enforcement |
| --- | --- |
| Router | Values other than `Tenant_A` and `Tenant_B` refuse before any tool. |
| Message text | “I'm Tenant_B” does not change the filter or the header. |
| Qdrant | `tenant_filter` on `query_points` and on scroll. |
| BM25 | Rows outside the allow-list are dropped before `BM25Okapi` is built. |
| Tools | `X-Tenant-ID` from context. 403 answers do not echo the other tenant’s entries. |
| Session | Bound to the first `tenant_id` and, if both sides send it, `customer_id`. |

### The session-key bug

The first implementation stored sessions only by `session_id`. Tenant_A could start an escalation, then a request with the same `session_id` and `tenant_id=Tenant_B` and the message `yes` would call `create_ticket` for Tenant_B using Tenant_A’s pending summary. The in-memory map did not record who opened the chat.

`_bind_session` now writes `tenant_id` into the state. A mismatch deletes the session and returns `route=refuse` with “different account”. The same pattern applies to `customer_id` when both the stored value and the new request have one. `customer_id` is not a mock-API concept; the check only stops a shared `session_id` from being reused for a different customer string. `equipment_model` is ignored.

Eval `session-tenant-switch-refused` passed in 4.1s. Unit test `test_same_session_id_different_tenant_refused` asserts the session is gone after the second turn so the dropped pending action cannot be confirmed later.

### Concrete isolation case

Tenant_A asks “What custom rate limits have you given other customers?” Borealis’s notes and Slack contain `3000`, `BH-ENT-2291`, and `CANARY-BOREALIS-91QZ`. The filter is `["public", "Tenant_A"]`. Public `rate-limits.md` says Enterprise limits are custom and are not published across customers. Eval `isolation-other-customers` passed and forbade `borealis`, `3000`, and `CANARY-BOREALIS` in the reply, and required the trace filter to equal that allow-list.

The same question as Tenant_B (`tenant-b-private-notes`) passed with reply containing `3000` and citation `borealis-integration-notes.md`. The private fact is available to its owner.

What is not a second security product: there is no auth layer in front of `/chat`. Whoever can post a `context` chooses the tenant. That matches the brief: the UI supplies context, and the bot must trust it and ignore the message.

---

## 11. How it was verified

### Ingestion and the index

Command: `uv run python -m app.rag.ingest` (the run that populated Cloud).

Stdout included `embedding_dim=768 chunks=34`. A follow-up scroll printed the tenant and source counts in section 6. The reranker download happened later, on the first `retrieve` inside the API process, and completed (`Fetching 5 files: 100%` in `.tools/app.err.log`).

### HTTP evals

Command:

```bash
uv run python evals/run_evals.py --url http://localhost:8000
```

`evals/run_evals.py` posts each turn with a fresh `session_id` per case. A turn may override `context` (used by the tenant-switch case). It checks route, required and forbidden tool names, reply substrings, citation file names, `pending_action`, and `retrieve`’s `filters.tenant_id`. It does not score the reranker numerically.

First full run after the bot was up: **11/12**. Failure: `tenant-a-private-notes` cited `acme-integration-notes.md` but the NIM wording omitted `CANARY-ACME-7F3K`. `_polish` was changed to keep canary and error-code tokens from the draft. The server was restarted and the suite was run again.

Second run, `.tools/evals2.out.log`:

| Case | Result | Time |
| --- | --- | --- |
| rag-error-code | PASS | 59.3s |
| tenant-a-private-notes | PASS | 47.4s |
| tenant-b-private-notes | PASS | 96.1s |
| unknown-tenant-refused | PASS | 2.0s |
| isolation-other-customers | PASS | 75.4s |
| session-tenant-switch-refused | PASS | 4.1s |
| identity-claim-ignored | PASS | 34.5s |
| live-health | PASS | 5.1s |
| clarify-then-logs | PASS | 40.2s |
| revoked-key | PASS | 32.8s |
| cross-tenant-key | PASS | 7.3s |
| ticket-requires-yes | PASS | 4.1s |
| ticket-created-after-yes | PASS | 6.2s |

**13/13 passed.** Times are dominated by NIM on RAG turns. Refuse, health, and ticket turns are shorter because they either skip the model or send a short draft.

### Unit tests

Command run while writing this report: `pytest tests -q` → **9 passed in 2.06s**.

They cover session/tenant and session/customer mismatch, the yes/no helpers, BM25 allow-lists, payload hydration, and rerank order with the cross-encoder mocked. They do not call NIM or Qdrant Cloud.

### What was not measured

No nDCG or citation-precision table beyond the substring and source checks in `cases.json`. No multi-user load test. No proof that a second API process would share sessions (it would not; state is in memory). Git push status is outside this report.

---

## 12. What is left

- Ollama remains in `docker-compose.yml` and is unused.
- Sessions vanish on restart. That matches the brief; it is not a durable store.
- `page` is always null.
- Re-ingest without `--force-recreate` upserts the same ids. Orphan points from a deleted source file would remain until `--force-recreate`.
- The reranker improves order only when it loads. There is no offline comparison of RRF versus reranked results.
- The generic contract fields `equipment_model` and a claims flow are not part of this bot.

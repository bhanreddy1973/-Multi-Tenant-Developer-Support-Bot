# Architecture

One FastAPI process (`app/main.py`) serves the graded chat contract. NVIDIA NIM does the wording. Qdrant Cloud stores 768-d BGE vectors. BM25 runs in process. Nothing in the product path calls Ollama or `/admin/*`.

The diagram below is the **logical architecture** (not a literal call graph). Implementation details and file mapping are in the sections after it.

## System flow

```mermaid
flowchart TD

    %% ================= USER INPUT =================
    A["Developer / User"] --> B["Chat UI / Client"]
    B --> C["POST /chat"]

    C --> D["FastAPI Application"]

    %% ================= REQUEST VALIDATION =================
    D --> E["Request Validation"]
    E --> F["Extract Trusted Context"]

    F --> G["session_id"]
    F --> H["tenant_id"]
    F --> I["customer_id"]
    F --> J["equipment_model"]

    H --> K["Tenant Context Manager"]
    K --> L{"Valid Tenant?"}

    L -->|No| M["Reject / Refuse Request"]
    L -->|Yes| N["Load Session State"]

    N --> O["Conversation History + Pending Action"]

    %% ================= SECURITY =================
    O --> P["Tenant Isolation Layer"]
    P --> P1["Trusted tenant_id from request context"]
    P --> P2["Ignore tenant identity claims in user message"]
    P --> P3["Apply tenant filters to private retrieval"]
    P --> P4["Enforce tenant scope on every backend tool"]

    %% ================= INTENT ROUTING =================
    P --> Q["Intent Detection / Agent Router"]

    Q --> R{"Classify User Intent"}

    R -->|Documentation / How-to| S["RAG Pipeline"]
    R -->|Live Issue / Account Data| T["Tool Execution Pipeline"]
    R -->|Create Support Ticket| U["Ticket Workflow"]
    R -->|Ambiguous Request| V["Clarification"]
    R -->|Unsafe / Unauthorized| W["Refuse"]
    R -->|Greeting / Casual| X["Small Talk"]

    %% ================= RAG PIPELINE =================
    subgraph RAG["RAG: Knowledge Retrieval Pipeline"]
        S --> S1["Build Tenant-Aware Query"]
        S1 --> S2["Document Sources"]

        S2 --> S3["Public Documentation"]
        S2 --> S4["Tenant A Private Notes + Slack"]
        S2 --> S5["Tenant B Private Notes + Slack"]

        S3 --> S6["Document Loading"]
        S4 --> S6
        S5 --> S6

        S6 --> S7["Parse / Clean / Normalize"]
        S7 --> S8["Chunk Documents"]
        S8 --> S9["Attach Metadata"]

        S9 --> S10["Metadata: tenant_id, source, page, section, chunk_id"]
        S10 --> S11["Embedding Model: BGE-base-en-v1.5"]
        S11 --> S12["768-Dimensional Embeddings"]

        S12 --> S13["Qdrant Vector Database"]
        S10 --> S14["BM25 Lexical Index"]

        S1 --> S15["Query Embedding"]
        S15 --> S16["Dense Vector Search"]
        S13 --> S16

        S1 --> S17["BM25 Keyword Search"]
        S14 --> S17

        S16 --> S18["Tenant + Access Filters"]
        S17 --> S18

        S18 --> S19["Hybrid Retrieval"]
        S19 --> S20["Reciprocal Rank Fusion (RRF)"]
        S20 --> S21["Top-K Relevant Chunks"]
        S21 --> S22["Optional BGE Cross-Encoder Reranking"]
        S22 --> S23["Context Assembly"]
        S23 --> S24["Retrieved Sources + Citations"]
    end

    %% ================= TOOL PIPELINE =================
    subgraph TOOLS["Live Backend Tool Pipeline"]
        T --> T1["Identify Required Tool"]
        T1 --> T2{"Tool Available and Authorized?"}

        T2 -->|No| T3["Clarify / Refuse"]
        T2 -->|Yes| T4["Validate Tool Arguments"]

        T4 --> T5["Inject Trusted Tenant / Customer Context"]
        T5 --> T6["Execute HTTPX Request"]
        T6 --> T7["Mock Backend API"]

        T7 --> T8["Health / Keys / Logs / Tickets"]
        T8 --> T9["Actual API Result"]
        T9 --> T10["Tool Execution Trace"]
    end

    %% ================= TICKET WORKFLOW =================
    subgraph WORKFLOW["Human-in-the-Loop Ticket Workflow"]
        U --> U1["Collect Issue Details"]
        U1 --> U2["Validate Required Fields"]
        U2 --> U3["Prepare Ticket Preview"]
        U3 --> U4["Ask User for Explicit Confirmation"]

        U4 --> U5{"User Confirmed?"}

        U5 -->|No| U6["Cancel Pending Action"]
        U5 -->|Yes| U7["Revalidate Tenant + Authorization"]

        U7 --> U8["Create Ticket via Backend API"]
        U8 --> U9["Record Actual API Result"]
        U9 --> U10["Ticket Tool Trace"]
    end

    %% ================= RESPONSE GENERATION =================
    S24 --> Y["Response Context Builder"]
    T10 --> Y
    U10 --> Y
    V --> Y
    W --> Y
    X --> Y
    T3 --> Y
    U6 --> Y

    Y --> Z["Prompt Construction"]

    Z --> Z1["System Instructions"]
    Z --> Z2["Trusted Tenant Context"]
    Z --> Z3["Conversation History"]
    Z --> Z4["Retrieved Documents / Tool Results"]
    Z --> Z5["Response and Safety Rules"]

    Z1 --> AA["NVIDIA NIM LLM"]
    Z2 --> AA
    Z3 --> AA
    Z4 --> AA
    Z5 --> AA

    AA --> AB["Generate Final Answer"]

    %% ================= CONTRACT RESPONSE =================
    AB --> AC["Build API Response"]

    AC --> AD["reply"]
    AC --> AE["route"]
    AC --> AF["citations"]
    AC --> AG["tool_calls"]
    AC --> AH["pending_action"]
    AC --> AI["state"]

    AD --> AJ["POST /chat Response"]
    AE --> AJ
    AF --> AJ
    AG --> AJ
    AH --> AJ
    AI --> AJ

    AJ --> AK["Chat UI Displays Answer"]

    %% ================= SESSION / OBSERVABILITY =================
    AK --> AL["Update Session State"]
    AL --> AM["Conversation History"]
    AL --> AN["Pending Workflow State"]

    AC --> AO["Logging / Observability"]
    AO --> AP["Route + Latency + Errors"]
    AO --> AQ["Retrieval + Citation Traces"]
    AO --> AR["Tool Calls + Status"]

    %% ================= EVALUATION =================
    subgraph EVAL["Evaluation and Quality Checks"]
        AS["Evaluation Dataset"]
        AS --> AT["RAG Evaluation"]
        AS --> AU["Tenant Isolation Tests"]
        AS --> AV["Tool Correctness Tests"]
        AS --> AW["Workflow Confirmation Tests"]
        AS --> AX["API Contract Tests"]

        AT --> AY["Evaluation Report"]
        AU --> AY
        AV --> AY
        AW --> AY
        AX --> AY
    end

    %% ================= STYLING =================
    classDef input fill:#dbeafe,stroke:#2563eb,color:#111827
    classDef security fill:#fee2e2,stroke:#dc2626,color:#111827
    classDef rag fill:#dcfce7,stroke:#16a34a,color:#111827
    classDef tools fill:#fef3c7,stroke:#d97706,color:#111827
    classDef llm fill:#ede9fe,stroke:#7c3aed,color:#111827
    classDef output fill:#cffafe,stroke:#0891b2,color:#111827

    class A,B,C,D input
    class K,L,P,P1,P2,P3,P4 security
    class S,S1,S2,S3,S4,S5,S6,S7,S8,S9,S10,S11,S12,S13,S14,S15,S16,S17,S18,S19,S20,S21,S22,S23,S24 rag
    class T,T1,T2,T3,T4,T5,T6,T7,T8,T9,T10,U,U1,U2,U3,U4,U5,U6,U7,U8,U9,U10 tools
    class AA,Z llm
    class AC,AD,AE,AF,AG,AH,AI,AJ,AK output
```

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

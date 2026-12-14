# Submission email (copy and edit)

Use your own name, recipient, and deadline. **Do not attach `.env` or API keys.**

---

**Subject:** Brief 2 submission — Multi-Tenant Developer Support Bot (Relaypoint)

**To:** *[interviewer / course contact]*

Dear *[Name]*,

Please find my submission for **Brief 2: Multi-Tenant Developer Support Bot** (Relaypoint).

**Repository:** https://github.com/bhanreddy1973/-Multi-Tenant-Developer-Support-Bot  
**Branch:** `main`  
**Graded API:** `http://localhost:8000` after setup (`CONTRACT.md`)

### How to review (recommended order)

1. **`SETUP.md`** — Prerequisites, API keys, `uv sync`, run mock API (9000) and bot (8000).  
2. **`CONTRACT.md`** — Required `POST /chat` request/response and `tool_calls` trace rules.  
3. **`ARCHITECTURE.md`** — System flow (Mermaid diagram) + routing, tenant filter, ticket gate.  
4. **`REPORT.md`** — How pass/fail is judged (grader traces, isolation, ticket confirmation).  
5. **`TECHNICAL_REPORT.md`** — Implementation detail, ingest, hybrid retrieval, eval results.  
6. **`evals/cases.json`** + **`evals/run_evals.py`** — 13 automated scenarios; JSON report under `out/` after a run.  
7. **`README.md`** — Brief summary and links to the above.

### Quick run (after `.env` from `.env.example`)

```bash
uv sync
uv run uvicorn mock_api.server:app --port 9000
uv run uvicorn app.main:app --port 8000
curl http://localhost:8000/healthz
uv run python evals/run_evals.py --url http://localhost:8000
uv run pytest tests/ -q
```

**Stack:** NVIDIA NIM (chat), Qdrant (vectors — Cloud or local Docker), FastEmbed BGE embeddings, in-process BM25, optional BGE reranker. Secrets are only in local `.env` (gitignored).

I used **Qdrant Cloud** for the vector index; reviewers can switch to local Qdrant per `SETUP.md` if they prefer.

I am happy to walk through routing, tenant isolation, and the ticket confirmation gate in a short defense.

Best regards,  
*[Your full name]*  
*[Program / team / contact email]*  

---

# Important files map (for graders)

| File / folder | Purpose |
|---------------|---------|
| **`SETUP.md`** | Install, downloads, environment, run commands, troubleshooting |
| **`CONTRACT.md`** | Official HTTP contract (`/chat`, `/healthz`, `/reset`) |
| **`ARCHITECTURE.md`** | Architecture + end-to-end Mermaid flowchart |
| **`REPORT.md`** | Verification criteria and eval interpretation |
| **`TECHNICAL_REPORT.md`** | Deep technical write-up and measured eval notes |
| **`README.md`** | Brief context + pointers to setup and deliverables |
| **`.env.example`** | Required variables (copy to `.env`, fill secrets) |
| **`app/main.py`** | FastAPI entry, `/healthz`, `/chat` |
| **`app/agent.py`** | Router, sessions (tenant-bound), ticket confirmation gate |
| **`app/rag/ingest.py`** | Index `data/` into Qdrant |
| **`app/rag/retrieve.py`** | Hybrid search + tenant filters + rerank |
| **`app/tools/backend.py`** | Mock API clients (`X-Tenant-ID` from context) |
| **`mock_api/`** | Standalone mock Relaypoint backend (port 9000) |
| **`data/`** | Public docs + per-tenant private data |
| **`evals/cases.json`** | Multi-turn test scenarios |
| **`evals/run_evals.py`** | HTTP eval runner + metrics JSON to `out/` |
| **`evals/metrics.py`** | recall@k, precision@k, MRR, NDCG helpers |
| **`tests/`** | pytest (session isolation, retrieval unit tests) |
| **`pyproject.toml`** / **`uv.lock`** | Python dependencies |

**Not in repo (by design):** `.env`, `out/`, `.index/`, `.tools/`

---

# Optional: shorter email

**Subject:** Relaypoint support bot — GitHub submission

Hi *[Name]*,

Submitted **Brief 2** here: https://github.com/bhanreddy1973/-Multi-Tenant-Developer-Support-Bot (`main`).

Start with **`SETUP.md`** to run the service, then **`REPORT.md`** + **`evals/run_evals.py`** for automated checks. Architecture and implementation: **`ARCHITECTURE.md`**, **`TECHNICAL_REPORT.md`**.

Thanks,  
*[Name]*
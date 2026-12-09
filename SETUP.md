# Setup and requirements

This project is a **multi-tenant developer support bot** (Brief 2). You run three pieces: **mock Relaypoint API** (port 9000), **chat service** (port 8000), and **Qdrant** (local Docker or Cloud). Wording uses **NVIDIA NIM**; embeddings/reranking use **FastEmbed** (downloads models on first use).

---

## 1. Prerequisites to install

| Requirement | Version / notes | Install |
|-------------|-----------------|--------|
| **Python** | 3.11+ | [python.org](https://www.python.org/downloads/) or via `uv` |
| **uv** | Latest | [docs.astral.sh/uv](https://docs.astral.sh/uv/getting-started/installation/) |
| **Git** | Any recent | Clone this repository |
| **Docker Desktop** (optional) | Only if using **local** Qdrant | [docker.com](https://www.docker.com/products/docker-desktop/) |

You do **not** need Ollama for this implementation. The `ollama` service in `docker-compose.yml` is unused by the bot.

---

## 2. Accounts and API keys (you must obtain)

| Service | Purpose | Where |
|---------|---------|--------|
| **NVIDIA NIM** | Chat completions for polished replies | [build.nvidia.com](https://build.nvidia.com/) → API key → set `NVIDIA_API_KEY` |
| **Qdrant Cloud** (recommended) | Vector index for RAG | [cloud.qdrant.io](https://cloud.qdrant.io/) → cluster URL + API key |

**Alternative:** run Qdrant locally with Docker (no Cloud account):

```bash
docker compose up -d qdrant
```

Then use `QDRANT_URL=http://localhost:6333` and leave `QDRANT_API_KEY` empty.

---

## 3. Models and downloads (automatic)

These are **not** manual downloads in most cases. The first ingest or first RAG query triggers FastEmbed / Hugging Face:

| Component | Env variable | Default model | Size (approx.) |
|-----------|--------------|---------------|----------------|
| Dense embeddings | `EMBED_MODEL` | `BAAI/bge-base-en-v1.5` | ~400 MB (ONNX via FastEmbed) |
| Cross-encoder rerank | `RERANK_MODEL` | `BAAI/bge-reranker-base` | ~1 GB (optional; set `RERANK_ENABLED=false` to skip) |
| Chat LLM | `NVIDIA_MODEL` | `nvidia/nemotron-3.5-super-vl-120b-a12b` | Hosted on NVIDIA (no local weights) |

**Requirements:** Disk space ~2 GB for embedding + rerank caches; network on first run.

Disable rerank to save time/disk:

```env
RERANK_ENABLED=false
```

---

## 4. Python dependencies

From the repository root:

```bash
uv sync
```

This installs FastAPI, Uvicorn, Qdrant client, FastEmbed, BM25, httpx, etc. (see `pyproject.toml`).

**Dev tests:**

```bash
uv sync --group dev
```

---

## 5. Environment file

```bash
cp .env.example .env
```

Edit `.env` (never commit it):

```env
NVIDIA_API_KEY=<your-nvidia-api-key>
NVIDIA_MODEL=nvidia/nemotron-3.5-super-vl-120b-a12b
NVIDIA_BASE_URL=https://integrate.api.nvidia.com/v1

# Qdrant Cloud example:
QDRANT_URL=https://<cluster-id>.<region>.aws.cloud.qdrant.io
QDRANT_API_KEY=<your-qdrant-api-key>

# Or local:
# QDRANT_URL=http://localhost:6333
# QDRANT_API_KEY=

MOCK_API_URL=http://localhost:9000

EMBED_MODEL=BAAI/bge-base-en-v1.5
RERANK_MODEL=BAAI/bge-reranker-base
RERANK_ENABLED=true
```

Optional: `QDRANT_COLLECTION=relaypoint_support` (default collection name).

---

## 6. Index documents in Qdrant

**One-time or after data changes:**

```bash
uv run python -m app.rag.ingest
```

Safe to re-run: upserts points with deterministic IDs (does not delete the collection unless you pass `--force-recreate`).

**On bot startup:** if the Qdrant collection is missing or empty, the app runs ingest automatically (can take several minutes the first time).

Local BM25 cache (optional): `.index/chunks.json` is written at ingest and is gitignored.

---

## 7. Run the application

Use **two terminals** (or background processes).

### Terminal A — mock backend (port 9000)

```bash
uv run uvicorn mock_api.server:app --port 9000
```

Check:

```bash
curl http://localhost:9000/health
```

**Windows:** If you see `error 10048` (port in use), something is already on 9000 — use that instance or stop the old process with `netstat -ano | findstr :9000` and `taskkill /PID <pid> /F`.

### Terminal B — support bot (port 8000)

```bash
uv run uvicorn app.main:app --port 8000
```

Wait for startup (embeddings + Qdrant). Then:

```bash
curl http://localhost:8000/healthz
```

Expect `{"ok":true}`. If `ok` is `false`, check logs (Qdrant URL/key, ingest errors).

### Try the API

- Swagger UI: [http://localhost:8000/docs](http://localhost:8000/docs)
- Contract: `POST /chat`, `GET /healthz`, `POST /reset` — see `CONTRACT.md`

Example `POST /chat` body:

```json
{
  "session_id": "demo-1",
  "message": "What does ERR_KEY_SCOPE mean?",
  "context": { "tenant_id": "Tenant_A" }
}
```

---

## 8. Verify with tests

**Unit tests** (no running server required for most):

```bash
uv run pytest tests/ -q
```

**HTTP eval suite** (mock + bot must be up):

```bash
uv run python evals/run_evals.py --url http://localhost:8000
```

Writes a JSON report to `out/evals_<UTC-timestamp>.json` (gitignored). See `REPORT.md` for what PASS/FAIL means.

---

## 9. Port summary

| Service | Port | URL |
|---------|------|-----|
| Chat bot (graded) | 8000 | http://localhost:8000 |
| Mock Relaypoint API | 9000 | http://localhost:9000 |
| Qdrant (local Docker) | 6333 | http://localhost:6333 |

---

## 10. Troubleshooting

| Symptom | Likely cause | Fix |
|---------|--------------|-----|
| `/healthz` → `ok: false` | Qdrant unreachable or empty index | Check `QDRANT_URL` / API key; run ingest |
| RAG very slow first query | Downloading BGE / reranker | Wait; or `RERANK_ENABLED=false` |
| `403` / errors from NVIDIA | Bad or missing `NVIDIA_API_KEY` | Regenerate key on build.nvidia.com |
| Eval `live-health` fails | Mock API not running | Start port 9000 |
| Port already in use | Old uvicorn still running | Kill process or change port + update `.env` |

---

## 11. Related docs

| File | Contents |
|------|----------|
| `CONTRACT.md` | Graded HTTP API |
| `ARCHITECTURE.md` | Design + system flow diagram |
| `REPORT.md` | How pass/fail is judged |
| `TECHNICAL_REPORT.md` | Implementation deep dive |
"""Environment. Secrets stay in .env, which is gitignored."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "")
NVIDIA_MODEL = os.getenv("NVIDIA_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b")
NVIDIA_BASE_URL = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1").rstrip("/")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY") or None
MOCK_API_URL = os.getenv("MOCK_API_URL", "http://localhost:9000")
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-base-en-v1.5")
COLLECTION = os.getenv("QDRANT_COLLECTION", "relaypoint_support")
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-base")
RERANK_ENABLED = os.getenv("RERANK_ENABLED", "true").lower() in {"1", "true", "yes", "on"}
# nvidia = hosted Nemotron rerank API; local = FastEmbed cross-encoder on disk
RERANK_BACKEND = os.getenv("RERANK_BACKEND", "nvidia").lower()
NVIDIA_RERANK_MODEL = os.getenv("NVIDIA_RERANK_MODEL", "nvidia/nemotron-3.5-rerank-1b")
NVIDIA_TICKET_RERANK_MODEL = os.getenv("NVIDIA_TICKET_RERANK_MODEL", "nvidia/nemotron-3.5-rerank-8b")

NVIDIA_ROUTER_MODEL = os.getenv("NVIDIA_ROUTER_MODEL", "nvidia/nemotron-3.5-bolt-e4b")
USE_ORCHESTRATOR = os.getenv("USE_ORCHESTRATOR", "true").lower() in {"1", "true", "yes", "on"}
USE_LLM_ROUTER = os.getenv("USE_LLM_ROUTER", "false").lower() in {"1", "true", "yes", "on"}
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_DECISIONS_URL = os.getenv(
    "OPENROUTER_DECISIONS_URL", "https://openrouter.ai/api/alpha/decisions"
)
JEV_MODEL = os.getenv("JEV_MODEL", "typesafe/jev-1.14")
USE_JEV_ROUTER = os.getenv("USE_JEV_ROUTER", "true").lower() in {"1", "true", "yes", "on"}
ROUTER_REGEX_FALLBACK = os.getenv("ROUTER_REGEX_FALLBACK", "true").lower() in {"1", "true", "yes", "on"}
TICKET_RERANK_ENABLED = os.getenv("TICKET_RERANK_ENABLED", "true").lower() in {"1", "true", "yes", "on"}
# Skip RAG + intake LLM when draft already has priority, key (if webhooks), and problem text
TICKET_FAST_ESCALATE = os.getenv("TICKET_FAST_ESCALATE", "true").lower() in {"1", "true", "yes", "on"}


def nvidia_rerank_url_for(model: str) -> str:
    slug = model.rsplit("/", 1)[-1]
    return f"https://ai.api.nvidia.com/v1/retrieval/nvidia/{slug}/reranking"


def _default_nvidia_rerank_url() -> str:
    return nvidia_rerank_url_for(NVIDIA_RERANK_MODEL)


NVIDIA_RERANK_URL = os.getenv("NVIDIA_RERANK_URL") or _default_nvidia_rerank_url()

DATA = ROOT / "data"
CORPUS_PATH = ROOT / ".index" / "chunks.json"

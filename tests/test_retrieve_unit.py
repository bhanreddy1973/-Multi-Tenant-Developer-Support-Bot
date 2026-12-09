"""Retrieval hydration, BM25 tenant filter, and rerank behavior (mocked Qdrant)."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from app.rag import retrieve as retrieve_mod
from app.rag.retrieve import _maybe_rerank, _sparse, retrieve


def _row(chunk_id: str, tenant: str, text: str) -> dict:
    return {
        "chunk_id": chunk_id,
        "tenant_id": tenant,
        "source": f"{chunk_id}.md",
        "text": text,
        "section": "",
        "page": None,
        "doc_type": "public_doc",
        "date": "",
    }


def test_sparse_excludes_other_tenant():
    rows = [
        _row("a:0", "Tenant_A", "acme secret CANARY-ACME"),
        _row("b:0", "Tenant_B", "borealis contract 3000 rpm"),
    ]
    with patch("app.rag.retrieve.authorized_corpus", return_value=rows):
        ids = _sparse("borealis contract", ["public", "Tenant_A"], 5)
    assert "b:0" not in ids
    assert "a:0" in ids or len(ids) == 0


def test_dense_hydrates_from_qdrant_payload():
    payload = _row("err:0", "public", "ERR_KEY_SCOPE returns 403")
    point = SimpleNamespace(payload=payload)
    query_resp = SimpleNamespace(points=[point])

    with patch("app.rag.retrieve.client") as mock_client:
        mock_client.return_value.query_points.return_value = query_resp
        with patch("app.rag.retrieve._query_vector", return_value=[0.0] * 8):
            with patch("app.rag.retrieve._sparse", return_value=[]):
                with patch("app.rag.retrieve.authorized_corpus", return_value=[]):
                    with patch("app.rag.retrieve.collection_ready", return_value=True):
                        with patch("app.rag.retrieve._maybe_rerank", side_effect=lambda q, h, r: h):
                            hits = retrieve("ERR_KEY_SCOPE", {"tenant_id": ["public", "Tenant_A"]}, rerank=False)
    assert len(hits) == 1
    assert hits[0]["text"].startswith("ERR_KEY_SCOPE")
    assert hits[0]["tenant_id"] == "public"


def test_hydration_failure_raises_when_rrf_has_missing_payload():
    with patch("app.rag.retrieve._dense", return_value=(["missing:1"], {})):
        with patch("app.rag.retrieve._sparse", return_value=["missing:1"]):
            with patch("app.rag.retrieve.authorized_corpus", return_value=[]):
                with patch("app.rag.retrieve.collection_ready", return_value=True):
                    with pytest.raises(RuntimeError, match="hydrate"):
                        retrieve("query", {"tenant_id": ["public", "Tenant_A"]}, rerank=False)


def test_rerank_reorders_deterministically():
    retrieve_mod._reranker_failed = False

    class FakeEncoder:
        def rerank(self, query, docs):
            return [0.1, 0.95]

    retrieve_mod._reranker = FakeEncoder()
    hits = [
        _row("1", "public", "unrelated text about webhooks"),
        _row("2", "public", "ERR_WH_SIG_MISMATCH signature verification failure"),
    ]
    with patch("app.rag.retrieve.RERANK_ENABLED", True):
        ordered = _maybe_rerank("ERR_WH_SIG_MISMATCH fix", hits, rerank=True)
    assert ordered[0]["chunk_id"] == "2"
    assert retrieve_mod.last_rerank_status() == "applied"
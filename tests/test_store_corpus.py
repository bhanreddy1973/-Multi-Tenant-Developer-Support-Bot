"""Corpus fallback from Qdrant when local .index is missing."""
from __future__ import annotations

from unittest.mock import patch

from app.rag.store import authorized_corpus, chunk_from_payload


def test_chunk_from_payload_requires_text():
    row = chunk_from_payload(
        {"chunk_id": "x:0", "tenant_id": "public", "source": "a.md", "text": "hello"}
    )
    assert row["chunk_id"] == "x:0"


def test_authorized_corpus_scrolls_when_local_missing():
    remote = [
        {"chunk_id": "d:0", "tenant_id": "public", "source": "d.md", "text": "doc", "section": "", "page": None},
    ]
    with patch("app.rag.store.load_corpus", return_value=[]):
        with patch("app.rag.store.scroll_authorized_chunks", return_value=remote):
            rows = authorized_corpus(["public", "Tenant_A"])
    assert rows == remote
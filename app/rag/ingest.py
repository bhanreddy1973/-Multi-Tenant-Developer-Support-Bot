"""Build the hybrid index.   uv run python -m app.rag.ingest

TODO:
  * public_docs/*.md → tenant_id="public"; chunk by heading; keep tables intact.
  * tenants/<T>/slack/*.json → tenant_id=<T>; chunk per message or thread, carry date/user/channel.
  * tenants/<T>/*.md → tenant_id=<T>.
  * Dense embeddings + sparse/BM25 vectors (Qdrant sparse vectors or Weaviate hybrid).
  * Payload: tenant_id, source (file base name), doc_type, section, date.
"""
from __future__ import annotations

from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data"


def main() -> None:
    print("public:", len(list((DATA / "public_docs").glob("*.md"))))
    for t in sorted((DATA / "tenants").iterdir()):
        print(t.name, len(list(t.rglob("*.*"))))
    raise NotImplementedError


if __name__ == "__main__":
    main()

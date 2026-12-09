"""Index public docs and per-tenant files into Qdrant.  uv run python -m app.rag.ingest"""
from __future__ import annotations

import json
import re
import uuid
from pathlib import Path

from qdrant_client.models import Distance, PayloadSchemaType, PointStruct, VectorParams

from app.rag.store import COLLECTION, client, save_corpus
from app.settings import DATA, EMBED_MODEL

_HEADING = re.compile(r"(?=^#{1,3} )", re.M)


def _chunks_md(path: Path, tenant_id: str, doc_type: str) -> list[dict]:
    raw = path.read_text(encoding="utf-8")
    parts = [p.strip() for p in _HEADING.split(raw) if p.strip()]
    rows = []
    for i, part in enumerate(parts):
        first = part.splitlines()[0].lstrip("# ").strip()
        rows.append({
            "chunk_id": f"{path.name}:{i}",
            "tenant_id": tenant_id,
            "source": path.name,
            "doc_type": doc_type,
            "section": first[:180],
            "date": "",
            "text": part,
        })
    return rows


def _chunks_slack(path: Path, tenant_id: str) -> list[dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    channel = payload.get("channel") or path.stem
    rows = []
    for i, msg in enumerate(payload.get("messages") or []):
        text = f"[{msg.get('date', '')}] {msg.get('user', '')} in #{channel}: {msg.get('text', '')}"
        rows.append({
            "chunk_id": f"{path.name}:{i}",
            "tenant_id": tenant_id,
            "source": path.name,
            "doc_type": "slack",
            "section": channel,
            "date": msg.get("date") or "",
            "text": text,
        })
    return rows


def collect() -> list[dict]:
    rows: list[dict] = []
    for path in sorted((DATA / "public_docs").glob("*.md")):
        rows.extend(_chunks_md(path, "public", "public_doc"))
    tenants = DATA / "tenants"
    for tenant_dir in sorted(p for p in tenants.iterdir() if p.is_dir()):
        tenant_id = tenant_dir.name
        for path in sorted(tenant_dir.glob("*.md")):
            rows.extend(_chunks_md(path, tenant_id, "integration_notes"))
        for path in sorted((tenant_dir / "slack").glob("*.json")):
            rows.extend(_chunks_slack(path, tenant_id))
    return rows


def _embed(texts: list[str]):
    from fastembed import TextEmbedding

    model = TextEmbedding(EMBED_MODEL)
    return list(model.embed(texts))


def build() -> int:
    rows = collect()
    if not rows:
        raise RuntimeError(f"no documents under {DATA}")
    vectors = _embed([row["text"] for row in rows])
    dim = len(vectors[0])
    c = client()
    if c.collection_exists(COLLECTION):
        c.delete_collection(COLLECTION)
    c.create_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )
    c.create_payload_index(COLLECTION, "tenant_id", field_schema=PayloadSchemaType.KEYWORD)
    points = []
    for row, vector in zip(rows, vectors):
        points.append(PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{row['tenant_id']}:{row['chunk_id']}")),
            vector=[float(x) for x in vector],
            payload=row,
        ))
    c.upsert(COLLECTION, points=points)
    save_corpus(rows)
    return len(rows)


def main() -> None:
    count = build()
    print(f"indexed {count} chunks into {COLLECTION} ({EMBED_MODEL})")


if __name__ == "__main__":
    main()

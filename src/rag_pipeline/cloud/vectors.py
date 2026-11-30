"""Pinecone vectors; one shared index, namespace = user_id for isolation."""

from __future__ import annotations

from typing import Any

import numpy as np
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer

from rag_pipeline.cloud.config import (
    EMBEDDING_DIM,
    pinecone_api_key,
    pinecone_cloud,
    pinecone_index_name,
    pinecone_region,
)
from rag_pipeline.store.index import EMBEDDING_MODEL

_model: SentenceTransformer | None = None
_index = None


def _embedder() -> SentenceTransformer:
    global _model
    if _model is None:
        from rag_pipeline.runtime import configure_process, low_memory_mode

        configure_process()
        _model = SentenceTransformer(EMBEDDING_MODEL)
        if low_memory_mode():
            _model = _model.to("cpu")
    return _model


def embed_texts(texts: list[str]) -> np.ndarray:
    from rag_pipeline.runtime import low_memory_mode

    batch = 8 if low_memory_mode() else 64
    vectors = _embedder().encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False,
        batch_size=batch,
    )
    return np.asarray(vectors, dtype=np.float32)


def embed_query(text: str) -> list[float]:
    return embed_texts([text])[0].tolist()


def _pc() -> Pinecone:
    return Pinecone(api_key=pinecone_api_key())


def ensure_index() -> Any:
    """Create serverless index if missing (cosine, 384-dim MiniLM)."""
    global _index
    if _index is not None:
        return _index
    pc = _pc()
    name = pinecone_index_name()
    existing = {item["name"] for item in pc.list_indexes()}
    if name not in existing:
        pc.create_index(
            name=name,
            dimension=EMBEDDING_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud=pinecone_cloud(), region=pinecone_region()),
        )
    _index = pc.Index(name)
    return _index


def upsert_chunks(
    user_id: str,
    rows: list[dict[str, Any]],
) -> None:
    """rows: id, values, metadata (user_id, document_id, file_name, page, kind, tags)."""
    if not rows:
        return
    index = ensure_index()
    vectors = [
        {
            "id": row["id"],
            "values": row["values"],
            "metadata": row["metadata"],
        }
        for row in rows
    ]
    # Pinecone caps request size; batch.
    batch = 100
    for i in range(0, len(vectors), batch):
        index.upsert(vectors=vectors[i : i + batch], namespace=user_id)


def delete_document_vectors(user_id: str, document_id: str) -> None:
    """Remove vectors for one doc. No-op if the user namespace does not exist yet."""
    index = ensure_index()
    try:
        index.delete(filter={"document_id": {"$eq": document_id}}, namespace=user_id)
    except Exception as exc:
        # Re-upload after a failed first ingest: Postgres has a row, Pinecone never
        # created the namespace → 404 "Namespace not found". Safe to ignore.
        message = str(exc).lower()
        if "namespace not found" in message or "404" in message:
            return
        raise


def query_user(
    user_id: str,
    vector: list[float],
    top_k: int = 5,
    tags: list[str] | None = None,
) -> list[dict[str, Any]]:
    index = ensure_index()
    filt: dict[str, Any] | None = None
    if tags:
        # Match any selected tag (metadata tags stored as string list).
        filt = {"tags": {"$in": tags}}
    response = index.query(
        vector=vector,
        top_k=top_k,
        namespace=user_id,
        filter=filt,
        include_metadata=True,
    )
    out: list[dict[str, Any]] = []
    for match in response.matches or []:
        out.append(
            {
                "id": match.id,
                "score": float(match.score or 0.0),
                "metadata": dict(match.metadata or {}),
            }
        )
    return out

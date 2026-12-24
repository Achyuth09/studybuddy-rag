"""Pinecone vectors; one shared index, namespace = user_id for isolation."""

from __future__ import annotations

from typing import Any

import numpy as np
from pinecone import Pinecone, ServerlessSpec

from rag_pipeline.cloud.config import (
    EMBEDDING_DIM,
    pinecone_api_key,
    pinecone_cloud,
    pinecone_index_name,
    pinecone_region,
)

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

_st_model = None
_onnx_model = None
_index = None


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return (vectors / norms).astype(np.float32)


def _embed_onnx(texts: list[str]) -> np.ndarray:
    """all-MiniLM-L6-v2 via ONNX (no torch) — fits Render free 512MB."""
    global _onnx_model
    from rag_pipeline.runtime import configure_process

    configure_process()
    if _onnx_model is None:
        from fastembed import TextEmbedding

        _onnx_model = TextEmbedding(model_name=EMBEDDING_MODEL, threads=1)
    vectors = np.asarray(list(_onnx_model.embed(texts, batch_size=8)), dtype=np.float32)
    return _l2_normalize(vectors)


def _embed_torch(texts: list[str]) -> np.ndarray:
    global _st_model
    from rag_pipeline.runtime import configure_process

    configure_process()
    if _st_model is None:
        from sentence_transformers import SentenceTransformer

        _st_model = SentenceTransformer(EMBEDDING_MODEL)
    vectors = _st_model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False,
        batch_size=64,
    )
    return np.asarray(vectors, dtype=np.float32)


def embed_texts(texts: list[str]) -> np.ndarray:
    from rag_pipeline.runtime import low_memory_mode

    if not texts:
        return np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
    if low_memory_mode():
        return _embed_onnx(texts)
    return _embed_torch(texts)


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

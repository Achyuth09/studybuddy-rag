"""Hybrid retrieve then cross-encoder re-rank.

Flow:
1) FAISS dense + BM25 → fused top CANDIDATE_K (cheap, high recall)
2) Cross-encoder re-rank → final top FINAL_TOP_K (slower, higher precision)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from rag_pipeline.retrieve.lexical import (
    CANDIDATE_K,
    DENSE_CANDIDATES,
    fuse_hybrid,
)
from rag_pipeline.retrieve.rerank import FINAL_TOP_K, rerank_hits
from rag_pipeline.store.index import EMBEDDING_MODEL, dense_search, load_chunks
from rag_pipeline.tags import tags_match
from rag_pipeline.types import Hit

_embedder: SentenceTransformer | None = None


def _query_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBEDDING_MODEL)
    return _embedder


def hybrid_search(
    index_dir: Path,
    question: str,
    tags: list[str] | None = None,
) -> list[Hit]:
    """Return top chunks after hybrid retrieval and cross-encoder re-ranking.

    If ``tags`` is set, only chunks whose tags intersect that set are candidates.
    """
    question = question.strip()
    if not question:
        raise ValueError("question is empty")

    all_chunks = load_chunks(index_dir)
    required = tuple(tags or ())
    if required:
        chunks = [c for c in all_chunks if tags_match(c.tags, required)]
        if not chunks:
            return []
        dense_all = _dense_scores(index_dir, question, len(all_chunks))
        id_to_dense = {c.id: float(dense_all[i]) for i, c in enumerate(all_chunks)}
        dense_scores = np.asarray(
            [id_to_dense.get(c.id, 0.0) for c in chunks], dtype=np.float32
        )
    else:
        chunks = all_chunks
        dense_scores = _dense_scores(index_dir, question, len(chunks))

    candidates = fuse_hybrid(chunks, dense_scores, question, candidate_k=CANDIDATE_K)
    return rerank_hits(question, candidates, top_k=FINAL_TOP_K)


def _dense_scores(index_dir: Path, question: str, chunk_count: int) -> np.ndarray:
    """Embed the question once, then ANN-search both local FAISS shards."""
    query = _query_embedder().encode([question], normalize_embeddings=True)
    query_vec = np.asarray(query, dtype=np.float32)[0]
    top_k = min(DENSE_CANDIDATES, max(chunk_count, 1))
    return dense_search(index_dir, query_vec, chunk_count=chunk_count, top_k=top_k)

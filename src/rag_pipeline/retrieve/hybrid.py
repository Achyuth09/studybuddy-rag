"""Hybrid retrieve then cross-encoder re-rank.

Flow:
1) FAISS dense + BM25 → fused top CANDIDATE_K (cheap, high recall)
2) Cross-encoder re-rank → final top FINAL_TOP_K (slower, higher precision)
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from rag_pipeline.retrieve.rerank import FINAL_TOP_K, rerank_hits
from rag_pipeline.store.index import EMBEDDING_MODEL, dense_search, load_chunks
from rag_pipeline.tags import tags_match
from rag_pipeline.types import Hit

CANDIDATE_K = 50
DENSE_CANDIDATES = 50
DENSE_WEIGHT = 0.6
SPARSE_WEIGHT = 0.4

_TOKEN_RE = re.compile(r"[a-z0-9]+")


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
        # Dense ANN is over the full index; map scores back via chunk id.
        dense_all = _dense_scores(index_dir, question, len(all_chunks))
        id_to_dense = {c.id: float(dense_all[i]) for i, c in enumerate(all_chunks)}
        dense_scores = np.asarray(
            [id_to_dense.get(c.id, 0.0) for c in chunks], dtype=np.float32
        )
    else:
        chunks = all_chunks
        dense_scores = _dense_scores(index_dir, question, len(chunks))

    sparse_scores = _bm25_scores(question, [chunk.text for chunk in chunks])
    fused = DENSE_WEIGHT * dense_scores + SPARSE_WEIGHT * sparse_scores

    candidate_n = min(CANDIDATE_K, len(chunks))
    ranked = np.argsort(fused)[::-1][:candidate_n]
    candidates: list[Hit] = []
    for rank in ranked:
        candidates.append(
            Hit(
                chunk=chunks[int(rank)],
                score=float(fused[rank]),
                dense_score=float(dense_scores[rank]),
                sparse_score=float(sparse_scores[rank]),
            )
        )
    # Trade-off: re-rank improves final top-5 quality, adds latency vs returning fused scores as-is.
    return rerank_hits(question, candidates, top_k=FINAL_TOP_K)


def _dense_scores(index_dir: Path, question: str, chunk_count: int) -> np.ndarray:
    """Embed the question once, then ANN-search both local FAISS shards."""
    model = SentenceTransformer(EMBEDDING_MODEL)
    query = model.encode([question], normalize_embeddings=True)
    query_vec = np.asarray(query, dtype=np.float32)[0]
    top_k = min(DENSE_CANDIDATES, max(chunk_count, 1))
    return dense_search(index_dir, query_vec, chunk_count=chunk_count, top_k=top_k)


def _bm25_scores(question: str, texts: list[str]) -> np.ndarray:
    """Lexical scores with BM25Okapi; normalize to [0, 1] for fusion with dense."""
    if not texts:
        return np.zeros(0, dtype=np.float32)

    corpus = [_tokenize(text) for text in texts]
    corpus = [tokens or [" "] for tokens in corpus]
    bm25 = BM25Okapi(corpus)
    scores = np.asarray(bm25.get_scores(_tokenize(question)), dtype=np.float32)
    # Note: classic BM25 IDF is ~0 when corpus is tiny (e.g. N=2, df=1).
    peak = float(scores.max()) if scores.size else 0.0
    if peak > 0:
        scores = scores / peak
    return scores


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())

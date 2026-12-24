"""BM25 + score fusion shared by local FAISS and cloud Pinecone paths.

No torch/FAISS imports — safe on Render free tier.
"""

from __future__ import annotations

import re

import numpy as np

from rag_pipeline.types import Chunk, Hit

CANDIDATE_K = 50
DENSE_CANDIDATES = 50
DENSE_WEIGHT = 0.6
SPARSE_WEIGHT = 0.4

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def bm25_scores(question: str, texts: list[str]) -> np.ndarray:
    """Lexical scores with BM25Okapi; normalize to [0, 1] for fusion with dense."""
    from rank_bm25 import BM25Okapi

    if not texts:
        return np.zeros(0, dtype=np.float32)

    corpus = [tokenize(text) for text in texts]
    corpus = [tokens or [" "] for tokens in corpus]
    bm25 = BM25Okapi(corpus)
    scores = np.asarray(bm25.get_scores(tokenize(question)), dtype=np.float32)
    peak = float(scores.max()) if scores.size else 0.0
    if peak > 0:
        scores = scores / peak
    return scores


def fuse_hybrid(
    chunks: list[Chunk],
    dense_scores: np.ndarray,
    question: str,
    *,
    candidate_k: int = CANDIDATE_K,
) -> list[Hit]:
    """Weighted dense+BM25 fusion; returns the candidate pool for reranking."""
    if not chunks:
        return []
    sparse_scores = bm25_scores(question, [chunk.text for chunk in chunks])
    fused = DENSE_WEIGHT * dense_scores + SPARSE_WEIGHT * sparse_scores
    candidate_n = min(candidate_k, len(chunks))
    ranked = np.argsort(fused)[::-1][:candidate_n]
    hits: list[Hit] = []
    for rank in ranked:
        hits.append(
            Hit(
                chunk=chunks[int(rank)],
                score=float(fused[rank]),
                dense_score=float(dense_scores[rank]),
                sparse_score=float(sparse_scores[rank]),
            )
        )
    return hits

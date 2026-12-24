"""Cross-encoder re-ranking: precise, but only over a short candidate list.

Why this stage exists: bi-encoder + BM25 are fast and get good recall into a
top-50 pool; a cross-encoder reads (question, chunk) together and usually
improves precision of the final top-5, at ~100–300ms extra latency.
"""

from __future__ import annotations

from typing import Any

from rag_pipeline.types import Hit

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
FINAL_TOP_K = 5

_reranker: Any = None


def rerank_hits(question: str, hits: list[Hit], top_k: int = FINAL_TOP_K) -> list[Hit]:
    """Score each candidate pair and keep the best top_k chunks."""
    if not hits:
        return []
    from rag_pipeline.runtime import low_memory_mode

    # CrossEncoder is a second MiniLM — skip on 512MB hosts; keep dense order.
    if low_memory_mode():
        return hits[:top_k]
    if len(hits) == 1:
        score = float(_model().predict([(question, hits[0].chunk.text)])[0])
        return [
            Hit(
                chunk=hits[0].chunk,
                score=score,
                dense_score=hits[0].dense_score,
                sparse_score=hits[0].sparse_score,
                rerank_score=score,
            )
        ]

    pairs = [(question, hit.chunk.text) for hit in hits]
    scores = _model().predict(pairs)
    ranked = sorted(
        zip(hits, scores),
        key=lambda item: float(item[1]),
        reverse=True,
    )[:top_k]

    return [
        Hit(
            chunk=hit.chunk,
            score=float(rerank_score),
            dense_score=hit.dense_score,
            sparse_score=hit.sparse_score,
            rerank_score=float(rerank_score),
        )
        for hit, rerank_score in ranked
    ]


def _model() -> Any:
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder

        _reranker = CrossEncoder(RERANKER_MODEL)
    return _reranker

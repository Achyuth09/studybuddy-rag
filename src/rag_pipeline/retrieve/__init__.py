"""Hybrid search over the stored index (with cross-encoder re-rank)."""

__all__ = ["hybrid_search", "rerank_hits"]


def __getattr__(name: str):
    if name == "hybrid_search":
        from rag_pipeline.retrieve.hybrid import hybrid_search

        return hybrid_search
    if name == "rerank_hits":
        from rag_pipeline.retrieve.rerank import rerank_hits

        return rerank_hits
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

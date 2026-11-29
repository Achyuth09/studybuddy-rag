"""Hybrid search over the stored index (with cross-encoder re-rank)."""

from rag_pipeline.retrieve.hybrid import hybrid_search
from rag_pipeline.retrieve.rerank import rerank_hits

__all__ = ["hybrid_search", "rerank_hits"]

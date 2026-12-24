"""RAG pipeline: extract, chunk, store, hybrid search, answer, evals."""

__all__ = ["run_ingest", "run_query"]


def __getattr__(name: str):
    if name in {"run_ingest", "run_query"}:
        from rag_pipeline.pipeline import run_ingest, run_query

        return {"run_ingest": run_ingest, "run_query": run_query}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

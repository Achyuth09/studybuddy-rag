"""Order the stages. Each stage owns its own work."""

from dataclasses import replace
from pathlib import Path

from rag_pipeline.answer import generate_answer
from rag_pipeline.cache import SemanticCache
from rag_pipeline.chunk import split_documents
from rag_pipeline.citations import format_citation
from rag_pipeline.extract import extract_documents
from rag_pipeline.retrieve import hybrid_search
from rag_pipeline.store import load_chunks, store_chunks
from rag_pipeline.tags import auto_tag
from rag_pipeline.types import Answer, Chunk, Document

__all__ = ["run_ingest", "run_query", "format_citation"]

DEFAULT_CACHE_PATH = Path("data/cache.db")


def run_ingest(
    source: Path,
    index_dir: Path,
    images_dir: Path | None = None,
    cache_path: Path | None = None,
    *,
    incremental: bool = False,
) -> list[Chunk]:
    """Extract → auto-tag → chunk → store.

    incremental=True (typical for single-file upload):
      - only parse ``source``
      - keep existing chunks for other files
      - replace chunks for the same file_name / document_id
      - rebuild FAISS from the merged chunk list (cheap vs re-OCR)
    """
    images_dir = images_dir or Path("data/images")
    documents: list[Document] = extract_documents(source, images_dir=images_dir)
    documents = [
        replace(doc, tags=auto_tag(doc.file_name, doc.text[:4000]))
        for doc in documents
    ]
    new_chunks: list[Chunk] = split_documents(documents)

    if incremental and (index_dir / "chunks.json").exists():
        existing = load_chunks(index_dir)
        drop_names = {doc.file_name for doc in documents}
        drop_ids = {doc.id for doc in documents}
        kept = [
            chunk
            for chunk in existing
            if chunk.file_name not in drop_names and chunk.document_id not in drop_ids
        ]
        merged = kept + new_chunks
        store_chunks(index_dir, merged)
        SemanticCache(cache_path or DEFAULT_CACHE_PATH).clear()
        return merged

    store_chunks(index_dir, new_chunks)
    SemanticCache(cache_path or DEFAULT_CACHE_PATH).clear()
    return new_chunks


def run_query(
    index_dir: Path,
    question: str,
    cache_path: Path | None = None,
    tags: list[str] | None = None,
) -> Answer:
    """Semantic-cache lookup, else hybrid-search + answer, then cache the result."""
    from rag_pipeline.obs import StageTimer, log_stage

    cache = SemanticCache(cache_path or DEFAULT_CACHE_PATH)
    if not tags:
        with StageTimer("cache_lookup"):
            cached = cache.lookup(question)
        if cached is not None:
            log_stage("cache_hit")
            return cached
        log_stage("cache_miss")

    with StageTimer("hybrid_search"):
        hits = hybrid_search(index_dir, question, tags=tags)
    with StageTimer("generate", hits=len(hits)):
        answer = generate_answer(question, hits)
    answer = Answer(
        question=answer.question,
        text=answer.text,
        hits=answer.hits,
        source="rag",
    )
    if not tags:
        with StageTimer("cache_store"):
            cache.store(question, answer)
    return answer

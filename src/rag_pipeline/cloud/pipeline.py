"""Cloud ingest/ask: S3 + Postgres + Pinecone (per-user namespace)."""

from __future__ import annotations

import json
import mimetypes
import tempfile
import uuid
from dataclasses import replace
from pathlib import Path

from rag_pipeline.answer import generate_answer
from rag_pipeline.chunk import split_documents
from rag_pipeline.cloud import objects as objstore
from rag_pipeline.cloud.db import (
    ChunkRow,
    DocumentRow,
    get_session,
    init_db,
    fail_processing_documents,
    list_documents,
    list_ready_chunks,
    upsert_user,
)
from rag_pipeline.cloud.vectors import (
    delete_document_vectors,
    embed_query,
    embed_texts,
    query_user,
    upsert_chunks,
)
from rag_pipeline.extract import extract_documents
from rag_pipeline.tags import auto_tag
from rag_pipeline.types import Answer, Chunk, Hit


_STAGING_PREFIX = ".ingesting."


def _staging_name(document_id: str, file_name: str) -> str:
    return f"{_STAGING_PREFIX}{document_id}.{file_name}"[:512]


def is_staging_name(file_name: str) -> bool:
    return file_name.startswith(_STAGING_PREFIX)


def display_file_name(file_name: str) -> str:
    """Show the original upload name while a staging row is still processing/failed."""
    if not is_staging_name(file_name):
        return file_name
    rest = file_name[len(_STAGING_PREFIX) :]
    # document_id is a 36-char UUID, then '.' then the original file name.
    if len(rest) >= 37 and rest[36] == ".":
        original = rest[37:].strip()
        if original:
            return original
    return rest or file_name


def _purge_document_storage(user_id: str, document_id: str) -> None:
    delete_document_vectors(user_id, document_id)
    objstore.delete_prefix(f"users/{user_id}/raw/{document_id}/")
    objstore.delete_prefix(f"users/{user_id}/images/{document_id}/")


def _purge_document(user_id: str, document_id: str) -> None:
    _purge_document_storage(user_id, document_id)
    with get_session() as session:
        row = session.get(DocumentRow, document_id)
        if row is not None:
            session.delete(row)
            session.commit()


def fail_interrupted_ingests(user_id: str | None = None) -> int:
    """Crash/OOM leaves status=processing. Call on process start."""
    init_db()
    with get_session() as session:
        marked = fail_processing_documents(session, user_id=user_id)
    for uid, document_id in marked:
        try:
            _purge_document_storage(uid, document_id)
        except Exception:
            pass
    return len(marked)


def cloud_ingest_bytes(
    *,
    user_id: str,
    file_name: str,
    data: bytes,
    email: str = "",
    name: str = "",
) -> tuple[DocumentRow, int]:
    """Upload bytes → S3 → extract/chunk → Postgres + Pinecone.

    Replacement keeps the previous ready document until the new one is ready.
    """
    init_db()
    content_type = mimetypes.guess_type(file_name)[0] or "application/octet-stream"
    document_id = str(uuid.uuid4())
    staging_name = _staging_name(document_id, file_name)

    with get_session() as session:
        upsert_user(session, user_id, email=email, name=name)
        storage_key = objstore.raw_key(user_id, document_id, file_name)
        objstore.put_bytes(storage_key, data, content_type=content_type)
        doc = DocumentRow(
            id=document_id,
            user_id=user_id,
            file_name=staging_name,
            storage_key=storage_key,
            content_type=content_type,
            status="processing",
            tags=[],
        )
        session.add(doc)
        session.commit()

    try:
        return _finish_ingest(
            user_id=user_id,
            document_id=document_id,
            file_name=file_name,
            data=data,
        )
    except Exception as exc:
        try:
            with get_session() as session:
                row = session.get(DocumentRow, document_id)
                if row is not None:
                    row.status = "failed"
                    row.error = str(exc)[:500]
                    session.commit()
        except Exception:
            pass
        try:
            # Keep the failed row so the library can show status=failed.
            _purge_document_storage(user_id, document_id)
        except Exception:
            pass
        raise


def _finish_ingest(
    *,
    user_id: str,
    document_id: str,
    file_name: str,
    data: bytes,
) -> tuple[DocumentRow, int]:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        raw_path = tmp_path / file_name
        raw_path.write_bytes(data)
        images_dir = tmp_path / "images"
        images_dir.mkdir()
        documents = extract_documents(raw_path, images_dir=images_dir)
        documents = [
            replace(d, tags=auto_tag(d.file_name, d.text[:4000]), id=document_id)
            for d in documents
        ]
        documents = [
            replace(d, file_name=file_name, id=document_id) for d in documents
        ]
        chunks = split_documents(documents)
        tags = list(documents[0].tags) if documents else ["document"]
        del documents

        for img in images_dir.rglob("*"):
            if img.is_file():
                key = objstore.image_key(user_id, document_id, img.name)
                objstore.put_bytes(
                    key,
                    img.read_bytes(),
                    content_type=mimetypes.guess_type(img.name)[0] or "image/png",
                )

        if not chunks:
            raise ValueError("no extractable content")

        import gc

        db_chunks: list[ChunkRow] = []
        embed_batch = 16
        for start in range(0, len(chunks), embed_batch):
            batch = chunks[start : start + embed_batch]
            vectors = embed_texts([c.text for c in batch])
            pinecone_rows = []
            for i, chunk in enumerate(batch):
                cid = f"{document_id}:{chunk.index}"
                meta_tags = list(chunk.tags or tags)
                db_chunks.append(
                    ChunkRow(
                        id=cid,
                        user_id=user_id,
                        document_id=document_id,
                        file_name=file_name,
                        page=chunk.page,
                        kind=chunk.kind,
                        text=chunk.text,
                        tags=meta_tags,
                        chunk_index=chunk.index,
                    )
                )
                pinecone_rows.append(
                    {
                        "id": cid,
                        "values": vectors[i].tolist(),
                        "metadata": {
                            "user_id": user_id,
                            "document_id": document_id,
                            "file_name": file_name,
                            "page": int(chunk.page),
                            "kind": chunk.kind,
                            "tags": meta_tags,
                        },
                    }
                )
            upsert_chunks(user_id, pinecone_rows)
            del vectors
            gc.collect()

        with get_session() as session:
            row = session.get(DocumentRow, document_id)
            if row is None:
                raise RuntimeError("document row missing after upload")
            for ch in db_chunks:
                session.add(ch)
            row.status = "ready"
            row.tags = tags
            row.chunk_count = len(db_chunks)
            row.error = None
            session.commit()

        # New version is queryable; now drop the previous ready copy.
        with get_session() as session:
            old_docs = [
                doc
                for doc in list_documents(session, user_id)
                if doc.file_name == file_name and doc.id != document_id
            ]
        for old in old_docs:
            _purge_document(user_id, old.id)

        with get_session() as session:
            row = session.get(DocumentRow, document_id)
            if row is None:
                raise RuntimeError("document row missing after swap")
            row.file_name = file_name
            session.commit()
            session.refresh(row)
            session.expunge(row)
        from rag_pipeline.cloud.cache import invalidate_user_cache

        invalidate_user_cache(user_id)
        return row, len(db_chunks)


def _chunk_from_row(row: ChunkRow) -> Chunk:
    return Chunk(
        id=row.id,
        document_id=row.document_id,
        file_name=row.file_name,
        page=row.page,
        text=row.text,
        index=row.chunk_index,
        kind=row.kind,
        tags=tuple(row.tags or ()),
    )


def cloud_query(
    *,
    user_id: str,
    question: str,
    tags: list[str] | None = None,
    top_k: int = 5,
) -> Answer:
    init_db()
    question = question.strip()
    if not question:
        raise ValueError("question is empty")

    from rag_pipeline.cloud.cache import lookup_cache, store_cache
    from rag_pipeline.obs import StageTimer, log_stage
    from rag_pipeline.retrieve.lexical import DENSE_CANDIDATES, fuse_hybrid
    from rag_pipeline.tags import tags_match

    with StageTimer("cache_lookup", user_id=user_id):
        cached = lookup_cache(user_id, question, tags)
    if cached is not None:
        log_stage("cache_hit", user_id=user_id)
        return cached
    log_stage("cache_miss", user_id=user_id)

    with StageTimer("embed_query"):
        vector = embed_query(question)
    with StageTimer("pinecone_query", user_id=user_id):
        matches = query_user(
            user_id, vector, top_k=max(DENSE_CANDIDATES, top_k * 10), tags=tags
        )
    dense_by_id = {m["id"]: float(m["score"]) for m in matches}

    with StageTimer("load_chunks", user_id=user_id):
        with get_session() as session:
            rows = list_ready_chunks(session, user_id)

    required = tuple(tags or ())
    chunks: list[Chunk] = []
    dense_scores: list[float] = []
    for row in rows:
        if is_staging_name(row.file_name):
            continue
        chunk = _chunk_from_row(row)
        if required and not tags_match(chunk.tags, required):
            continue
        chunks.append(chunk)
        dense_scores.append(dense_by_id.get(chunk.id, 0.0))

    if not chunks:
        log_stage("retrieve_empty", user_id=user_id)
        return Answer(
            question=question,
            text="I don't know based on your documents.",
            hits=[],
            source="rag",
        )

    import numpy as np

    with StageTimer("hybrid_fuse", chunks=len(chunks)):
        candidates = fuse_hybrid(
            chunks,
            np.asarray(dense_scores, dtype=np.float32),
            question,
        )
    from rag_pipeline.retrieve.rerank import rerank_hits

    with StageTimer("rerank", candidates=len(candidates)):
        hits = rerank_hits(question, candidates, top_k=top_k)
    with StageTimer("generate", hits=len(hits)):
        answer = generate_answer(question, hits)
    result = Answer(
        question=answer.question,
        text=answer.text,
        hits=answer.hits,
        source="rag",
    )
    with StageTimer("cache_store", user_id=user_id):
        store_cache(user_id, question, result, tags)
    return result


def cloud_library(user_id: str) -> list[dict]:
    init_db()
    with get_session() as session:
        docs = list_documents(session, user_id)
        return [
            {
                "file_name": display_file_name(doc.file_name),
                "tags": list(doc.tags or []),
                "status": doc.status,
                "chunk_count": doc.chunk_count,
                "document_id": doc.id,
            }
            for doc in docs
        ]

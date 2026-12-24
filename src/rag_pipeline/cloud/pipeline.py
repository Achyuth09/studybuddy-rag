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
    get_chunks_by_ids,
    get_session,
    init_db,
    list_documents,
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


def cloud_ingest_bytes(
    *,
    user_id: str,
    file_name: str,
    data: bytes,
    email: str = "",
    name: str = "",
) -> tuple[DocumentRow, int]:
    """Upload bytes → S3 → extract/chunk → Postgres + Pinecone. Replaces same file_name."""
    init_db()
    suffix = Path(file_name).suffix.lower() or ".bin"
    content_type = mimetypes.guess_type(file_name)[0] or "application/octet-stream"

    with get_session() as session:
        upsert_user(session, user_id, email=email, name=name)

        # Replace existing doc with same name for this user.
        existing = [
            doc
            for doc in list_documents(session, user_id)
            if doc.file_name == file_name
        ]
        for doc in existing:
            delete_document_vectors(user_id, doc.id)
            objstore.delete_prefix(f"users/{user_id}/raw/{doc.id}/")
            objstore.delete_prefix(f"users/{user_id}/images/{doc.id}/")
            session.delete(doc)
        session.commit()

        document_id = str(uuid.uuid4())
        storage_key = objstore.raw_key(user_id, document_id, file_name)
        objstore.put_bytes(storage_key, data, content_type=content_type)

        doc = DocumentRow(
            id=document_id,
            user_id=user_id,
            file_name=file_name,
            storage_key=storage_key,
            content_type=content_type,
            status="processing",
            tags=[],
        )
        session.add(doc)
        session.commit()

    # Extract on a temp file (PyMuPDF needs a path).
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
        # Keep original file_name on document.
        documents = [
            replace(d, file_name=file_name, id=document_id) for d in documents
        ]
        chunks = split_documents(documents)
        tags = list(documents[0].tags) if documents else ["document"]

        # Upload extracted images if any.
        for img in images_dir.rglob("*"):
            if img.is_file():
                key = objstore.image_key(user_id, document_id, img.name)
                objstore.put_bytes(
                    key,
                    img.read_bytes(),
                    content_type=mimetypes.guess_type(img.name)[0] or "image/png",
                )

        if not chunks:
            with get_session() as session:
                row = session.get(DocumentRow, document_id)
                if row:
                    row.status = "failed"
                    row.error = "no extractable content"
                    session.commit()
            raise ValueError("no extractable content")

        import gc

        vectors = embed_texts([c.text for c in chunks])
        gc.collect()
        pinecone_rows = []
        db_chunks: list[ChunkRow] = []
        for i, chunk in enumerate(chunks):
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
            session.refresh(row)
            return row, len(db_chunks)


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

    vector = embed_query(question)
    # Over-fetch then rerank (same idea as local hybrid candidate pool).
    matches = query_user(user_id, vector, top_k=max(top_k * 10, 20), tags=tags)
    if not matches:
        return Answer(
            question=question,
            text="I don't know based on your documents.",
            hits=[],
            source="rag",
        )

    chunk_ids = [m["id"] for m in matches]
    with get_session() as session:
        rows = get_chunks_by_ids(session, user_id, chunk_ids)

    by_id = {row.id: row for row in rows}
    candidates: list[Hit] = []
    for match in matches:
        row = by_id.get(match["id"])
        if row is None:
            continue
        chunk = Chunk(
            id=row.id,
            document_id=row.document_id,
            file_name=row.file_name,
            page=row.page,
            text=row.text,
            index=row.chunk_index,
            kind=row.kind,
            tags=tuple(row.tags or ()),
        )
        candidates.append(
            Hit(chunk=chunk, score=float(match["score"]), dense_score=float(match["score"]))
        )

    if not candidates:
        return Answer(
            question=question,
            text="I don't know based on your documents.",
            hits=[],
            source="rag",
        )

    from rag_pipeline.retrieve.rerank import rerank_hits

    hits = rerank_hits(question, candidates, top_k=top_k)
    answer = generate_answer(question, hits)
    return Answer(
        question=answer.question,
        text=answer.text,
        hits=answer.hits,
        source="rag",
    )


def cloud_library(user_id: str) -> list[dict]:
    init_db()
    with get_session() as session:
        docs = list_documents(session, user_id)
        return [
            {
                "file_name": doc.file_name,
                "tags": list(doc.tags or []),
                "status": doc.status,
                "chunk_count": doc.chunk_count,
                "document_id": doc.id,
            }
            for doc in docs
            if doc.status == "ready"
        ]

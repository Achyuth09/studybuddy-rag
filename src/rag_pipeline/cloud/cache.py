"""Per-user semantic cache in Postgres. Invalidated when the library changes."""

from __future__ import annotations

import numpy as np

from rag_pipeline.cache.semantic import (
    SIMILARITY_THRESHOLD,
    _hits_from_json,
    _hits_to_json,
    _is_abstain,
    _length_compatible,
)
from rag_pipeline.cloud.db import AnswerCacheRow, get_session, library_fingerprint
from rag_pipeline.cloud.vectors import embed_query
from rag_pipeline.types import Answer
from sqlalchemy import select


def lookup_cache(
    user_id: str,
    question: str,
    tags: list[str] | None,
) -> Answer | None:
    if tags:
        return None
    question = question.strip()
    if not question:
        return None
    query_vec = np.asarray(embed_query(question), dtype=np.float32)
    with get_session() as session:
        fingerprint = library_fingerprint(session, user_id)
        rows = list(
            session.scalars(
                select(AnswerCacheRow).where(AnswerCacheRow.user_id == user_id)
            )
        )
    best: tuple[float, AnswerCacheRow] | None = None
    for row in rows:
        payload = row.hits_json or {}
        if not isinstance(payload, dict):
            continue
        if payload.get("fingerprint") != fingerprint:
            continue
        cached_q = str(row.question)
        if not _length_compatible(question, cached_q):
            continue
        cached_vec = np.asarray(payload.get("embedding") or [], dtype=np.float32)
        if cached_vec.size != query_vec.size:
            continue
        score = float(np.dot(query_vec, cached_vec))
        if best is None or score > best[0]:
            best = (score, row)
    if best is None or best[0] < SIMILARITY_THRESHOLD:
        return None
    payload = best[1].hits_json or {}
    hits = _hits_from_json_payload(payload.get("hits") or [])
    return Answer(
        question=question,
        text=best[1].answer_text,
        hits=hits,
        source="cache",
    )


def store_cache(
    user_id: str,
    question: str,
    answer: Answer,
    tags: list[str] | None,
) -> None:
    if tags:
        return
    question = question.strip()
    if not question or not answer.text.strip():
        return
    if answer.text.startswith("LLM unavailable"):
        return
    if _is_abstain(answer.text):
        return
    embedding = embed_query(question)
    with get_session() as session:
        fingerprint = library_fingerprint(session, user_id)
        existing = session.scalars(
            select(AnswerCacheRow).where(
                AnswerCacheRow.user_id == user_id,
                AnswerCacheRow.question == question,
            )
        ).first()
        payload = {
            "fingerprint": fingerprint,
            "embedding": embedding,
            "hits": _hits_payload(answer),
        }
        if existing is None:
            session.add(
                AnswerCacheRow(
                    user_id=user_id,
                    question=question,
                    answer_text=answer.text,
                    hits_json=payload,
                )
            )
        else:
            existing.answer_text = answer.text
            existing.hits_json = payload
        session.commit()


def invalidate_user_cache(user_id: str) -> None:
    from rag_pipeline.cloud.db import clear_user_cache

    with get_session() as session:
        clear_user_cache(session, user_id)


def _hits_payload(answer: Answer) -> list[dict]:
    import json

    return json.loads(_hits_to_json(answer.hits))


def _hits_from_json_payload(payload: list) -> list:
    import json

    return _hits_from_json(json.dumps(payload))

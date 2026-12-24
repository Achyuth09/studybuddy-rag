"""SQLite semantic cache: reuse answers when a new question is nearly the same.

Why this exists: retrieve + re-rank + LLM is expensive. If someone asks almost
the same thing again, cosine-match the question embedding and return the stored
answer (source=cache) instead of burning another full RAG pass.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

import numpy as np

from rag_pipeline.types import Answer, Chunk, Hit

# Keep this local so cloud cache helpers can import this module on Render
# without pulling sentence-transformers/torch into the 512MB process.
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Stricter than 0.90 so "same topic + new ask" (e.g. append "summarize this") misses.
SIMILARITY_THRESHOLD = 0.97
# Reject when the new question is much longer/shorter than the cached one.
MAX_LEN_DELTA = 32
MIN_LEN_RATIO = 0.85


class SemanticCache:
    """Persist question embeddings and answers in SQLite."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._model: Any = None
        self._init_db()

    def lookup(self, question: str) -> Answer | None:
        """Return a cached answer only for near-duplicate questions."""
        question = question.strip()
        if not question:
            return None

        query_vec = self._embed(question)
        rows = self._fetch_all()
        if not rows:
            return None

        best: tuple[float, sqlite3.Row] | None = None
        for row in rows:
            cached_q = str(row["question"])
            if not _length_compatible(question, cached_q):
                continue
            cached_vec = np.frombuffer(row["embedding"], dtype=np.float32)
            score = float(np.dot(query_vec, cached_vec))
            if best is None or score > best[0]:
                best = (score, row)

        if best is None or best[0] < SIMILARITY_THRESHOLD:
            return None

        row = best[1]
        hits = _hits_from_json(row["hits_json"])
        return Answer(
            question=question,
            text=row["answer_text"],
            hits=hits,
            source="cache",
        )

    def store(self, question: str, answer: Answer) -> None:
        """Save a fresh RAG answer for later semantic reuse."""
        question = question.strip()
        if not question or not answer.text.strip():
            return
        # Don't poison the cache with provider outage dumps.
        if answer.text.startswith("LLM unavailable"):
            return
        # Abstains must not stick after the user adds better documents.
        if _is_abstain(answer.text):
            return

        embedding = self._embed(question)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO semantic_cache (question, embedding, answer_text, hits_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    question,
                    embedding.astype(np.float32).tobytes(),
                    answer.text,
                    _hits_to_json(answer.hits),
                    time.time(),
                ),
            )
            conn.commit()

    def clear(self) -> None:
        """Drop all cached answers (call after the document library changes)."""
        with self._connect() as conn:
            conn.execute("DELETE FROM semantic_cache")
            conn.commit()

    def _embed(self, text: str) -> np.ndarray:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(EMBEDDING_MODEL)
        vec = self._model.encode([text], normalize_embeddings=True)
        return np.asarray(vec, dtype=np.float32)[0]

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS semantic_cache (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    question TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    answer_text TEXT NOT NULL,
                    hits_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.commit()

    def _fetch_all(self) -> list[sqlite3.Row]:
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            return list(
                conn.execute(
                    "SELECT question, embedding, answer_text, hits_json FROM semantic_cache"
                )
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)


def _is_abstain(text: str) -> bool:
    lowered = text.strip().lower()
    return lowered.startswith("i don't know") or lowered.startswith("i dont know")


def _length_compatible(a: str, b: str) -> bool:
    """Block cache hits when the user clearly added/removed a whole extra ask."""
    la, lb = len(a.strip()), len(b.strip())
    if la == 0 or lb == 0:
        return False
    if abs(la - lb) > MAX_LEN_DELTA:
        return False
    # Short questions: rely on similarity. Long ones also need similar length.
    if max(la, lb) < 64:
        return True
    return (min(la, lb) / max(la, lb)) >= MIN_LEN_RATIO


def _hits_to_json(hits: list[Hit]) -> str:
    payload = [
        {
            "score": hit.score,
            "dense_score": hit.dense_score,
            "sparse_score": hit.sparse_score,
            "rerank_score": hit.rerank_score,
            "chunk": {
                "id": hit.chunk.id,
                "document_id": hit.chunk.document_id,
                "file_name": hit.chunk.file_name,
                "page": hit.chunk.page,
                "text": hit.chunk.text,
                "index": hit.chunk.index,
                "kind": hit.chunk.kind,
                "tags": list(hit.chunk.tags),
            },
        }
        for hit in hits
    ]
    return json.dumps(payload, ensure_ascii=False)


def _hits_from_json(raw: str) -> list[Hit]:
    payload = json.loads(raw)
    hits: list[Hit] = []
    for item in payload:
        chunk = item["chunk"]
        hits.append(
            Hit(
                chunk=Chunk(
                    id=chunk["id"],
                    document_id=chunk["document_id"],
                    file_name=chunk["file_name"],
                    page=chunk["page"],
                    text=chunk["text"],
                    index=chunk["index"],
                    kind=chunk.get("kind", "text"),
                    tags=tuple(chunk.get("tags") or ()),
                ),
                score=float(item.get("score", 0.0)),
                dense_score=item.get("dense_score"),
                sparse_score=item.get("sparse_score"),
                rerank_score=item.get("rerank_score"),
            )
        )
    return hits

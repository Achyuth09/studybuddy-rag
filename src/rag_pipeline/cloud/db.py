"""Postgres: users, documents, chunks (text + metadata). Vectors live in Pinecone."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    select,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker

from rag_pipeline.cloud.config import database_url

_engine = None
_SessionLocal = None


class Base(DeclarativeBase):
    pass


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class UserRow(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    email: Mapped[str] = mapped_column(String(320), default="")
    name: Mapped[str] = mapped_column(String(320), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    documents: Mapped[list["DocumentRow"]] = relationship(back_populates="user")


class DocumentRow(Base):
    __tablename__ = "documents"
    __table_args__ = (UniqueConstraint("user_id", "file_name", name="uq_user_file"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    file_name: Mapped[str] = mapped_column(String(512))
    storage_key: Mapped[str] = mapped_column(String(1024))
    content_type: Mapped[str] = mapped_column(String(128), default="application/pdf")
    status: Mapped[str] = mapped_column(String(32), default="processing")  # processing|ready|failed
    tags: Mapped[list] = mapped_column(ARRAY(String), default=list)
    chunk_count: Mapped[int] = mapped_column(Integer, default=0)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)

    user: Mapped[UserRow] = relationship(back_populates="documents")
    chunks: Mapped[list["ChunkRow"]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )


class ChunkRow(Base):
    __tablename__ = "chunks"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    document_id: Mapped[str] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), index=True
    )
    file_name: Mapped[str] = mapped_column(String(512))
    page: Mapped[int] = mapped_column(Integer)
    kind: Mapped[str] = mapped_column(String(32), default="text")
    text: Mapped[str] = mapped_column(Text)
    tags: Mapped[list] = mapped_column(ARRAY(String), default=list)
    chunk_index: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    document: Mapped[DocumentRow] = relationship(back_populates="chunks")


class AnswerCacheRow(Base):
    """Optional semantic-ish cache: exact question string per user."""

    __tablename__ = "answer_cache"
    __table_args__ = (UniqueConstraint("user_id", "question", name="uq_user_question"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id: Mapped[str] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    question: Mapped[str] = mapped_column(Text)
    answer_text: Mapped[str] = mapped_column(Text)
    hits_json: Mapped[dict] = mapped_column(JSONB, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


def get_engine():
    global _engine, _SessionLocal
    if _engine is None:
        url = database_url()
        if not url:
            raise RuntimeError("DATABASE_URL is not set")
        _engine = create_engine(url, pool_pre_ping=True)
        _SessionLocal = sessionmaker(bind=_engine, autoflush=False, autocommit=False)
    return _engine


def get_session() -> Session:
    get_engine()
    assert _SessionLocal is not None
    return _SessionLocal()


def init_db() -> None:
    engine = get_engine()
    Base.metadata.create_all(engine)


def upsert_user(session: Session, user_id: str, email: str = "", name: str = "") -> UserRow:
    row = session.get(UserRow, user_id)
    if row is None:
        row = UserRow(id=user_id, email=email, name=name)
        session.add(row)
    else:
        if email:
            row.email = email
        if name:
            row.name = name
    session.commit()
    return row


def fail_processing_documents(
    session: Session,
    *,
    user_id: str | None = None,
    error: str = "ingest interrupted",
) -> list[tuple[str, str]]:
    """Mark in-flight ingest rows failed. Returns (user_id, document_id) pairs."""
    stmt = select(DocumentRow).where(DocumentRow.status == "processing")
    if user_id:
        stmt = stmt.where(DocumentRow.user_id == user_id)
    rows = list(session.scalars(stmt))
    marked: list[tuple[str, str]] = []
    for row in rows:
        row.status = "failed"
        row.error = error[:500]
        marked.append((row.user_id, row.id))
    if marked:
        session.commit()
    return marked


def list_documents(session: Session, user_id: str) -> list[DocumentRow]:
    return list(
        session.scalars(
            select(DocumentRow)
            .where(DocumentRow.user_id == user_id)
            .order_by(DocumentRow.created_at.desc())
        )
    )


def list_ready_chunks(session: Session, user_id: str) -> list[ChunkRow]:
    """Chunks belonging to ready documents for one user (excludes staging rows)."""
    return list(
        session.scalars(
            select(ChunkRow)
            .join(DocumentRow, ChunkRow.document_id == DocumentRow.id)
            .where(
                ChunkRow.user_id == user_id,
                DocumentRow.status == "ready",
            )
            .order_by(ChunkRow.file_name, ChunkRow.chunk_index)
        )
    )


def library_fingerprint(session: Session, user_id: str) -> str:
    docs = [
        doc
        for doc in list_documents(session, user_id)
        if doc.status == "ready" and not str(doc.file_name).startswith(".ingesting.")
    ]
    parts = [f"{doc.id}:{doc.chunk_count}:{doc.file_name}" for doc in docs]
    return "|".join(sorted(parts))


def clear_user_cache(session: Session, user_id: str) -> None:
    rows = list(
        session.scalars(select(AnswerCacheRow).where(AnswerCacheRow.user_id == user_id))
    )
    for row in rows:
        session.delete(row)
    session.commit()


# AnswerCacheRow is declared above; keep lookup helpers near other query helpers.


def get_chunks_by_ids(session: Session, user_id: str, chunk_ids: list[str]) -> list[ChunkRow]:
    if not chunk_ids:
        return []
    rows = list(
        session.scalars(
            select(ChunkRow).where(
                ChunkRow.user_id == user_id,
                ChunkRow.id.in_(chunk_ids),
            )
        )
    )
    by_id = {row.id: row for row in rows}
    return [by_id[cid] for cid in chunk_ids if cid in by_id]

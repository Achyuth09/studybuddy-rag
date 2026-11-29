"""Env for deploy (no local FAISS/SQLite as source of truth)."""

from __future__ import annotations

import os

from rag_pipeline.env import load_env

EMBEDDING_DIM = 384  # all-MiniLM-L6-v2


def cloud_enabled() -> bool:
    load_env()
    mode = os.getenv("STUDYBUDDY_STORAGE", "").strip().lower()
    if mode == "local":
        return False
    if mode == "cloud":
        return True
    # Auto: cloud if core credentials exist.
    return bool(
        os.getenv("DATABASE_URL", "").strip()
        and os.getenv("PINECONE_API_KEY", "").strip()
        and os.getenv("PINECONE_INDEX", "").strip()
        and os.getenv("S3_BUCKET", "").strip()
    )


def require_cloud_config() -> None:
    load_env()
    missing = [
        name
        for name in (
            "DATABASE_URL",
            "PINECONE_API_KEY",
            "PINECONE_INDEX",
            "S3_BUCKET",
            "S3_ACCESS_KEY",
            "S3_SECRET_KEY",
        )
        if not os.getenv(name, "").strip()
    ]
    if missing:
        raise RuntimeError(
            "Cloud storage required but missing env: "
            + ", ".join(missing)
            + ". Set STUDYBUDDY_STORAGE=cloud and fill .env (see .env.example)."
        )


def database_url() -> str:
    load_env()
    return os.getenv("DATABASE_URL", "").strip()


def pinecone_api_key() -> str:
    load_env()
    return os.getenv("PINECONE_API_KEY", "").strip()


def pinecone_index_name() -> str:
    load_env()
    return os.getenv("PINECONE_INDEX", "").strip()


def pinecone_cloud() -> str:
    load_env()
    return os.getenv("PINECONE_CLOUD", "aws").strip() or "aws"


def pinecone_region() -> str:
    load_env()
    return os.getenv("PINECONE_REGION", "us-east-1").strip() or "us-east-1"


def s3_bucket() -> str:
    load_env()
    return os.getenv("S3_BUCKET", "").strip()


def s3_endpoint_url() -> str | None:
    load_env()
    value = os.getenv("S3_ENDPOINT_URL", "").strip()
    return value or None


def s3_region() -> str:
    load_env()
    return os.getenv("S3_REGION", "auto").strip() or "auto"


def s3_access_key() -> str:
    load_env()
    return os.getenv("S3_ACCESS_KEY", "").strip()


def s3_secret_key() -> str:
    load_env()
    return os.getenv("S3_SECRET_KEY", "").strip()

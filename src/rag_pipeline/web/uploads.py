"""Bounded upload reads and content checks (extension is not enough)."""

from __future__ import annotations

from pathlib import Path

from fastapi import HTTPException, UploadFile

ALLOWED_SUFFIXES = {".pdf", ".txt", ".md"}
MAX_UPLOAD_BYTES = 12 * 1024 * 1024
_READ_CHUNK = 1024 * 1024


async def read_upload_limited(file: UploadFile, limit: int = MAX_UPLOAD_BYTES) -> bytes:
    """Read at most ``limit`` bytes so a huge body cannot fill RAM."""
    chunks: list[bytes] = []
    total = 0
    while True:
        piece = await file.read(_READ_CHUNK)
        if not piece:
            break
        total += len(piece)
        if total > limit:
            raise HTTPException(
                status_code=413,
                detail=f"file too large; max {limit // (1024 * 1024)} MB",
            )
        chunks.append(piece)
    data = b"".join(chunks)
    if not data:
        raise HTTPException(status_code=400, detail="empty file")
    return data


def validate_upload_bytes(file_name: str, data: bytes) -> None:
    """Reject mismatched magic bytes / binary text files."""
    suffix = Path(file_name).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(
            status_code=400,
            detail=f"unsupported type {suffix or '(none)'}; use PDF, TXT, or MD",
        )
    if suffix == ".pdf":
        if not data.startswith(b"%PDF"):
            raise HTTPException(status_code=400, detail="file is not a valid PDF")
        return
    sample = data[:4096]
    if b"\x00" in sample:
        raise HTTPException(status_code=400, detail="file is not text")
    try:
        data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=400, detail="text file must be UTF-8") from exc

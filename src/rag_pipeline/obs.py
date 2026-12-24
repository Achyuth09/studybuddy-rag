"""Request IDs and stage timing logs. Never log secrets or document text."""

from __future__ import annotations

import logging
import re
import time
import uuid
from contextvars import ContextVar
from typing import Any

_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")

_request_id: ContextVar[str] = ContextVar("request_id", default="-")
_log = logging.getLogger("studybuddy")


def configure_logging() -> None:
    if _log.handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s request_id=%(request_id)s %(message)s")
    )
    _log.addHandler(handler)
    _log.setLevel(logging.INFO)
    _log.propagate = False


class _RequestFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = _request_id.get()
        return True


def set_request_id(value: str | None = None) -> str:
    rid = (value or "").strip()
    if not _REQUEST_ID_RE.fullmatch(rid):
        rid = uuid.uuid4().hex[:12]
    _request_id.set(rid)
    return rid


def get_request_id() -> str:
    return _request_id.get()


def log_stage(stage: str, **fields: Any) -> None:
    configure_logging()
    if not any(isinstance(f, _RequestFilter) for f in _log.filters):
        _log.addFilter(_RequestFilter())
    safe = " ".join(f"{key}={value}" for key, value in fields.items() if value is not None)
    _log.info("stage=%s %s", stage, safe)


class StageTimer:
    def __init__(self, stage: str, **fields: Any) -> None:
        self.stage = stage
        self.fields = fields
        self.started = 0.0

    def __enter__(self) -> "StageTimer":
        self.started = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        elapsed_ms = (time.perf_counter() - self.started) * 1000.0
        status = "error" if exc_type else "ok"
        log_stage(self.stage, ms=f"{elapsed_ms:.0f}", status=status, **self.fields)

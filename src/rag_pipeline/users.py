"""Per-user data directories under data/users/<user_id>/."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

USERS_ROOT = Path("data/users")
GUEST_USER_ID = "guest_anonymous"


@dataclass(frozen=True)
class UserPaths:
    user_id: str
    root: Path
    uploads: Path
    index: Path
    images: Path
    cache: Path

    def ensure(self) -> None:
        self.uploads.mkdir(parents=True, exist_ok=True)
        self.index.mkdir(parents=True, exist_ok=True)
        self.images.mkdir(parents=True, exist_ok=True)


def paths_for(user_id: str, root: Path | None = None) -> UserPaths:
    safe = _safe_user_id(user_id)
    base = (root or USERS_ROOT) / safe
    return UserPaths(
        user_id=safe,
        root=base,
        uploads=base / "uploads",
        index=base / "index",
        images=base / "images",
        cache=base / "cache.db",
    )


def _safe_user_id(user_id: str) -> str:
    text = (user_id or GUEST_USER_ID).strip() or GUEST_USER_ID
    cleaned = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in text)
    return cleaned[:128] or GUEST_USER_ID

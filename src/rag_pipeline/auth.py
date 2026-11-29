"""Google Sign-In (ID token) + signed session cookie."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer

from rag_pipeline.env import load_env

COOKIE_NAME = "studybuddy_session"
SESSION_MAX_AGE_SEC = 60 * 60 * 24 * 14  # 14 days


@dataclass(frozen=True)
class SessionUser:
    user_id: str
    email: str
    name: str


def google_client_id() -> str:
    load_env()
    return os.getenv("GOOGLE_CLIENT_ID", "").strip()


def session_secret() -> str:
    load_env()
    return os.getenv("SESSION_SECRET", "").strip() or "dev-only-change-me"


def auth_configured() -> bool:
    return bool(google_client_id())


def serialize_session(user: SessionUser) -> str:
    s = URLSafeTimedSerializer(session_secret(), salt="studybuddy-session")
    return s.dumps(
        {"user_id": user.user_id, "email": user.email, "name": user.name, "ts": time.time()}
    )


def deserialize_session(token: str) -> SessionUser | None:
    s = URLSafeTimedSerializer(session_secret(), salt="studybuddy-session")
    try:
        data = s.loads(token, max_age=SESSION_MAX_AGE_SEC)
    except (BadSignature, SignatureExpired):
        return None
    user_id = str(data.get("user_id") or "").strip()
    if not user_id:
        return None
    return SessionUser(
        user_id=user_id,
        email=str(data.get("email") or ""),
        name=str(data.get("name") or ""),
    )


def verify_google_id_token(credential: str) -> SessionUser:
    """Verify GIS ID token and return the Google user."""
    client_id = google_client_id()
    if not client_id:
        raise RuntimeError("GOOGLE_CLIENT_ID is not set in .env")

    from google.oauth2 import id_token
    from google.auth.transport import requests as google_requests

    info = id_token.verify_oauth2_token(
        credential,
        google_requests.Request(),
        client_id,
    )
    sub = str(info.get("sub") or "").strip()
    if not sub:
        raise ValueError("Google token missing sub")
    return SessionUser(
        user_id=f"google_{sub}",
        email=str(info.get("email") or ""),
        name=str(info.get("name") or info.get("email") or "User"),
    )


def guest_user() -> SessionUser:
    return SessionUser(user_id="guest", email="", name="Guest")

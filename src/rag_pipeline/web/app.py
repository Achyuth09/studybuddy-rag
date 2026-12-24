"""FastAPI: Google/guest auth; local FAISS or cloud (Postgres+S3+Pinecone)."""

from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rag_pipeline.auth import (
    COOKIE_NAME,
    SessionUser,
    auth_configured,
    cookie_secure,
    deserialize_session,
    google_client_id,
    guest_user,
    is_guest_id,
    require_session_secret,
    serialize_session,
    verify_google_id_token,
)
from rag_pipeline.citations import format_citation
from rag_pipeline.cloud.config import cloud_enabled, require_cloud_config
from rag_pipeline.env import load_env
from rag_pipeline.tags import auto_tag
from rag_pipeline.users import UserPaths, paths_for
from rag_pipeline.web.uploads import (
    ALLOWED_SUFFIXES,
    read_upload_limited,
    validate_upload_bytes,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    tags: list[str] = Field(default_factory=list)


class SourceOut(BaseModel):
    citation: str
    page: int
    kind: str
    preview: str
    tags: list[str] = Field(default_factory=list)


class AskResponse(BaseModel):
    answer: str
    source: str
    sources: list[SourceOut]


class LibraryItem(BaseModel):
    file_name: str
    tags: list[str]
    status: str = "ready"


class UploadResponse(BaseModel):
    file_name: str
    tags: list[str]
    chunks: int
    added_chunks: int
    incremental: bool
    library: list[LibraryItem]
    storage: str = "local"


class LibraryResponse(BaseModel):
    files: list[LibraryItem]
    all_tags: list[str]
    indexed: bool
    storage: str = "local"


class GoogleAuthRequest(BaseModel):
    credential: str = Field(min_length=10)


class AuthConfigResponse(BaseModel):
    google_client_id: str
    google_enabled: bool
    storage: str


class MeResponse(BaseModel):
    authenticated: bool
    user_id: str | None = None
    email: str | None = None
    name: str | None = None
    google_enabled: bool
    storage: str = "local"


def create_app(users_root: Path | None = None) -> FastAPI:
    load_env()
    require_session_secret()
    from rag_pipeline.runtime import configure_process

    configure_process()
    use_cloud = cloud_enabled()
    if use_cloud:
        require_cloud_config()
        from rag_pipeline.cloud.db import init_db

        init_db()
        from rag_pipeline.cloud.pipeline import fail_interrupted_ingests

        fail_interrupted_ingests()

    app = FastAPI(title="StudyBuddy RAG", version="0.3.0")
    root_override = users_root
    storage_label = "cloud" if use_cloud else "local"

    from rag_pipeline.obs import StageTimer, configure_logging, set_request_id

    configure_logging()

    @app.middleware("http")
    async def add_request_id(request: Request, call_next):
        rid = set_request_id(request.headers.get("x-request-id"))
        with StageTimer("http", method=request.method, path=request.url.path):
            response = await call_next(request)
        response.headers["X-Request-ID"] = rid
        return response

    def current_user(request: Request) -> SessionUser:
        token = request.cookies.get(COOKIE_NAME)
        if token:
            user = deserialize_session(token)
            if user is not None:
                return user
        raise HTTPException(status_code=401, detail="Sign in required")

    def user_paths(user: SessionUser = Depends(current_user)) -> UserPaths:
        paths = paths_for(user.user_id, root=root_override)
        paths.ensure()
        return paths

    @app.get("/api/auth/config", response_model=AuthConfigResponse)
    def auth_config() -> AuthConfigResponse:
        cid = google_client_id()
        return AuthConfigResponse(
            google_client_id=cid,
            google_enabled=bool(cid),
            storage=storage_label,
        )

    @app.get("/api/me", response_model=MeResponse)
    def me(request: Request) -> MeResponse:
        token = request.cookies.get(COOKIE_NAME)
        user = deserialize_session(token) if token else None
        if user is None:
            return MeResponse(
                authenticated=False,
                google_enabled=auth_configured(),
                storage=storage_label,
            )
        return MeResponse(
            authenticated=True,
            user_id=user.user_id,
            email=user.email,
            name=user.name,
            google_enabled=auth_configured(),
            storage=storage_label,
        )

    @app.post("/api/auth/google", response_model=MeResponse)
    def auth_google(body: GoogleAuthRequest, response: Response) -> MeResponse:
        try:
            user = verify_google_id_token(body.credential)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=401, detail="Google sign-in failed") from exc
        _set_session(response, user)
        if use_cloud:
            from rag_pipeline.cloud.db import get_session, upsert_user

            with get_session() as session:
                upsert_user(session, user.user_id, email=user.email, name=user.name)
        else:
            paths_for(user.user_id, root=root_override).ensure()
        return MeResponse(
            authenticated=True,
            user_id=user.user_id,
            email=user.email,
            name=user.name,
            google_enabled=True,
            storage=storage_label,
        )

    @app.post("/api/auth/guest", response_model=MeResponse)
    def auth_guest(request: Request, response: Response) -> MeResponse:
        token = request.cookies.get(COOKIE_NAME)
        existing = deserialize_session(token) if token else None
        if existing is not None and is_guest_id(existing.user_id):
            user = existing
        else:
            user = guest_user()
        _set_session(response, user)
        if use_cloud:
            from rag_pipeline.cloud.db import get_session, upsert_user

            with get_session() as session:
                upsert_user(session, user.user_id, name=user.name)
        else:
            paths_for(user.user_id, root=root_override).ensure()
        return MeResponse(
            authenticated=True,
            user_id=user.user_id,
            email=user.email,
            name=user.name,
            google_enabled=auth_configured(),
            storage=storage_label,
        )

    @app.post("/api/auth/logout", response_model=MeResponse)
    def auth_logout(response: Response) -> MeResponse:
        response.delete_cookie(
            COOKIE_NAME,
            httponly=True,
            samesite="lax",
            secure=cookie_secure(),
        )
        return MeResponse(
            authenticated=False,
            google_enabled=auth_configured(),
            storage=storage_label,
        )

    @app.get("/api/library", response_model=LibraryResponse)
    def library(user: SessionUser = Depends(current_user)) -> LibraryResponse:
        if use_cloud:
            from rag_pipeline.cloud.pipeline import cloud_library

            try:
                raw = cloud_library(user.user_id)
            except Exception as exc:  # noqa: BLE001
                raise HTTPException(status_code=500, detail="library unavailable") from exc
            items = [
                LibraryItem(
                    file_name=r["file_name"],
                    tags=r["tags"],
                    status=str(r.get("status") or "ready"),
                )
                for r in raw
            ]
            ready = [item for item in items if item.status == "ready"]
            tags = sorted({t for item in ready for t in item.tags})
            return LibraryResponse(
                files=items,
                all_tags=tags,
                indexed=bool(ready),
                storage="cloud",
            )

        paths = paths_for(user.user_id, root=root_override)
        paths.ensure()
        items = _library_items(paths)
        tags = sorted({t for item in items for t in item.tags})
        return LibraryResponse(
            files=items,
            all_tags=tags,
            indexed=(paths.index / "meta.json").exists(),
            storage="local",
        )

    @app.post("/api/upload", response_model=UploadResponse)
    async def upload(
        file: UploadFile = File(...),
        user: SessionUser = Depends(current_user),
    ) -> UploadResponse:
        name = Path(file.filename or "").name
        if not name:
            raise HTTPException(status_code=400, detail="missing file name")
        suffix = Path(name).suffix.lower()
        if suffix not in ALLOWED_SUFFIXES:
            raise HTTPException(
                status_code=400,
                detail=f"unsupported type {suffix or '(none)'}; use PDF, TXT, or MD",
            )
        data = await read_upload_limited(file)
        validate_upload_bytes(name, data)

        if use_cloud:
            from rag_pipeline.cloud.pipeline import cloud_ingest_bytes, cloud_library

            try:
                doc, n_chunks = await asyncio.to_thread(
                    cloud_ingest_bytes,
                    user_id=user.user_id,
                    file_name=name,
                    data=data,
                    email=user.email,
                    name=user.name,
                )
            except Exception as exc:  # noqa: BLE001
                raise HTTPException(status_code=500, detail="ingest failed") from exc
            raw = cloud_library(user.user_id)
            items = [
                LibraryItem(
                    file_name=r["file_name"],
                    tags=r["tags"],
                    status=str(r.get("status") or "ready"),
                )
                for r in raw
            ]
            return UploadResponse(
                file_name=name,
                tags=list(doc.tags or []),
                chunks=n_chunks,
                added_chunks=n_chunks,
                incremental=True,
                library=items,
                storage="cloud",
            )

        from rag_pipeline.pipeline import run_ingest
        from rag_pipeline.store import load_chunks

        paths = paths_for(user.user_id, root=root_override)
        paths.ensure()
        dest = paths.uploads / name
        dest.write_bytes(data)
        before = 0
        if (paths.index / "chunks.json").exists():
            try:
                before = len(load_chunks(paths.index))
            except FileNotFoundError:
                before = 0
        try:
            chunks = await asyncio.to_thread(
                run_ingest,
                dest,
                paths.index,
                images_dir=paths.images,
                cache_path=paths.cache,
                incremental=True,
            )
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=500, detail="ingest failed") from exc
        items = _library_items(paths)
        file_tags = next((i.tags for i in items if i.file_name == name), [])
        return UploadResponse(
            file_name=name,
            tags=file_tags,
            chunks=len(chunks),
            added_chunks=max(0, len(chunks) - before),
            incremental=True,
            library=items,
            storage="local",
        )

    @app.post("/api/ask", response_model=AskResponse)
    def ask(body: AskRequest, user: SessionUser = Depends(current_user)) -> AskResponse:
        question = body.question.strip()
        if not question:
            raise HTTPException(status_code=400, detail="question is empty")
        tag_filter = [t.strip() for t in body.tags if t.strip()]

        if use_cloud:
            from rag_pipeline.cloud.pipeline import cloud_query

            try:
                answer = cloud_query(
                    user_id=user.user_id,
                    question=question,
                    tags=tag_filter or None,
                )
            except Exception as exc:  # noqa: BLE001
                raise HTTPException(status_code=500, detail="ask failed") from exc
        else:
            from rag_pipeline.pipeline import run_query

            paths = paths_for(user.user_id, root=root_override)
            if not (paths.index / "meta.json").exists():
                raise HTTPException(
                    status_code=400,
                    detail="No index yet. Upload a PDF first.",
                )
            try:
                answer = run_query(
                    paths.index,
                    question,
                    cache_path=paths.cache,
                    tags=tag_filter or None,
                )
            except Exception as exc:  # noqa: BLE001
                raise HTTPException(status_code=500, detail="ask failed") from exc

        sources = [
            SourceOut(
                citation=format_citation(
                    hit.chunk.file_name, hit.chunk.page, hit.chunk.kind
                ),
                page=hit.chunk.page,
                kind=hit.chunk.kind,
                preview=hit.chunk.text[:220].replace("\n", " "),
                tags=list(hit.chunk.tags),
            )
            for hit in answer.hits
        ]
        return AskResponse(answer=answer.text, source=answer.source, sources=sources)

    @app.get("/")
    def home() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    return app


def _set_session(response: Response, user: SessionUser) -> None:
    response.set_cookie(
        key=COOKIE_NAME,
        value=serialize_session(user),
        httponly=True,
        samesite="lax",
        secure=cookie_secure(),
        max_age=60 * 60 * 24 * 14,
    )


def _library_items(paths: UserPaths) -> list[LibraryItem]:
    files = _list_upload_names(paths.uploads)
    tag_map: dict[str, list[str]] = {}
    if (paths.index / "chunks.json").exists():
        try:
            from rag_pipeline.store import load_chunks

            for chunk in load_chunks(paths.index):
                if chunk.file_name not in tag_map:
                    tag_map[chunk.file_name] = list(chunk.tags)
        except FileNotFoundError:
            pass
    items: list[LibraryItem] = []
    for name in files:
        tags = tag_map.get(name)
        if tags is None:
            tags = list(auto_tag(name, ""))
        items.append(LibraryItem(file_name=name, tags=tags, status="ready"))
    return items


def _list_upload_names(uploads: Path) -> list[str]:
    if not uploads.exists():
        return []
    return sorted(
        p.name
        for p in uploads.iterdir()
        if p.is_file() and p.suffix.lower() in ALLOWED_SUFFIXES
    )

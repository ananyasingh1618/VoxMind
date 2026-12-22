"""Serverless entrypoint (Vercel).

With CLOUD_MODE=true (the default on Vercel, see apps/api/index.py) every
router is served and the heavy local models are replaced by Groq and Gemini
APIs. Without it, only the model-free routers are served (lite mode).

Lite mode:

Serves only the routers that need no ML models: auth, users, conversations,
analytics, insights, models, memory, evaluation and health. The audio, voice,
emotion, NLP, knowledge/RAG and incongruence routers need Whisper, wav2vec2,
sentence-transformers and friends (several GB of PyTorch), so they are left
out here and only run in the full Docker stack. See docs/vercel_lite.md.
"""

from __future__ import annotations

import os as _os
import re as _re


def _normalise_database_url() -> None:
    """Accept the URL as Vercel/Neon hands it out (postgres://...?sslmode=require)."""
    url = (
        _os.environ.get("DATABASE_URL")
        or _os.environ.get("POSTGRES_URL")
        or _os.environ.get("POSTGRES_PRISMA_URL")
        or ""
    )
    if not url:
        return
    url = _re.sub(r"^postgres(ql)?://", "postgresql+asyncpg://", url)
    url = url.replace("sslmode=require", "ssl=require")
    url = _re.sub(r"[&?]channel_binding=[^&]*", "", url)
    url = _re.sub(r"[&?]supa=[^&]*", "", url)
    if "?" not in url and "&" in url:
        url = url.replace("&", "?", 1)
    _os.environ["DATABASE_URL"] = url


_normalise_database_url()

import asyncio
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import APIRouter, Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from voxmind.api.v1.endpoints import (
    analytics,
    auth,
    conversations,
    evaluation,
    health,
    insights,
    memory,
    models,
    users,
)
from voxmind.core.config import get_settings
from voxmind.core.exceptions import register_exception_handlers
from voxmind.core.logging import configure_logging
from voxmind.core.middleware import RequestContextMiddleware
from voxmind.core.rate_limit import rate_limit_by_user


def _migrate() -> None:
    from alembic import command
    from alembic.config import Config

    root = Path(__file__).resolve().parent.parent
    cfg = Config(str(root / "alembic.ini"))
    cfg.set_main_option("script_location", str(root / "alembic"))
    command.upgrade(cfg, "head")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Serverless has no shell: create/upgrade tables on first start (idempotent).
    if os.environ.get("RUN_MIGRATIONS", "true").lower() == "true":
        await asyncio.to_thread(_migrate)
    yield


def _unavailable_router() -> APIRouter:
    """Placeholders so the UI shows clean empty states for ML-only panels."""
    r = APIRouter(prefix="/conversations/{conversation_id}")
    msg = "This feature needs the speech/ML models and runs in the full Docker version of VoxMind."

    @r.get("/audio")
    @r.get("/documents")
    @r.get("/messages/{message_id}/emotion")
    @r.get("/messages/{message_id}/incongruence")
    async def _empty_list(conversation_id: str, message_id: str | None = None) -> list:
        return []

    @r.get("/messages/{message_id}/nlp")
    async def _no_nlp(conversation_id: str, message_id: str) -> None:
        return None

    for path in ("/voice-turns", "/audio", "/documents", "/ask"):
        async def _na(conversation_id: str) -> None:
            raise HTTPException(status_code=501, detail=msg)
        r.add_api_route(path, _na, methods=["POST"])
    return r


def create_lite_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings)
    app = FastAPI(title=f"{settings.APP_NAME} (lite)", version="0.1.0", lifespan=lifespan)
    app.add_middleware(RequestContextMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ALLOWED_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID"],
    )
    register_exception_handlers(app)

    if settings.CLOUD_MODE:
        # Every feature, backed by hosted APIs instead of local models.
        from voxmind.api.v1.router import api_router

        app.include_router(api_router, prefix=settings.API_V1_PREFIX)
        return app

    limit = Depends(rate_limit_by_user("default", "RATE_LIMIT_DEFAULT_PER_WINDOW"))
    router = APIRouter()
    router.include_router(health.router)
    router.include_router(auth.router)
    for r in (users, conversations, models, memory, analytics, insights, evaluation):
        router.include_router(r.router, dependencies=[limit])
    router.include_router(_unavailable_router(), dependencies=[limit])
    app.include_router(router, prefix=settings.API_V1_PREFIX)
    return app


app = create_lite_app()

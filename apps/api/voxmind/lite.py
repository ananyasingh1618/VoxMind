"""Lite entrypoint for serverless hosting (Vercel).

Serves only the routers that need no ML models: auth, users, conversations,
analytics, insights, models, memory, evaluation and health. The audio, voice,
emotion, NLP, knowledge/RAG and incongruence routers need Whisper, wav2vec2,
sentence-transformers and friends (several GB of PyTorch), so they are left
out here and only run in the full Docker stack. See docs/vercel_lite.md.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, FastAPI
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


def create_lite_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings)
    app = FastAPI(title=f"{settings.APP_NAME} (lite)", version="0.1.0")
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

    limit = Depends(rate_limit_by_user("default", "RATE_LIMIT_DEFAULT_PER_WINDOW"))
    router = APIRouter()
    router.include_router(health.router)
    router.include_router(auth.router)
    for r in (users, conversations, models, memory, analytics, insights, evaluation):
        router.include_router(r.router, dependencies=[limit])
    app.include_router(router, prefix=settings.API_V1_PREFIX)
    return app


app = create_lite_app()

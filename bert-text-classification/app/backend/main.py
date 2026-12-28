"""FastAPI application entrypoint with lifespan model caching and CORS."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.backend.api import router as v1_router
from app.backend.config import BackendSettings, get_backend_settings
from app.backend.services import CachedBertSentimentService


def create_app(
    settings: BackendSettings | None = None,
    service: CachedBertSentimentService | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application.

    Args:
        settings: Optional backend settings override.
        service: Optional pre-built service instance (primarily for testing).
    """
    cfg = settings or get_backend_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        svc = service or CachedBertSentimentService(cfg)
        if not svc.model_loaded:
            svc.startup()
        app.state.sentiment_service = svc
        try:
            yield
        finally:
            if service is None:
                svc.shutdown()

    app = FastAPI(
        title=cfg.app_title,
        version=cfg.app_version,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Accept"],
    )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Internal server error while processing request."},
        )

    app.include_router(v1_router, prefix=cfg.api_prefix)
    return app


app = create_app()

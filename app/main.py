"""FastAPI entry point."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api import documents, health, openai_compat, rag
from app.config import get_settings
from app.middleware.error_handler import register_error_handlers
from app.middleware.logger import RequestLoggerMiddleware
from app.middleware.rate_limiter import RateLimiterMiddleware


def _configure_logging() -> None:
    settings = get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    if not settings.use_in_memory_vectorstore:
        try:
            from app.db.postgres import init_db

            init_db()
        except Exception as exc:  # pragma: no cover - startup soft-fail
            logging.getLogger("app").warning("DB init skipped: %s", exc)
    yield


def create_app() -> FastAPI:
    _configure_logging()
    app = FastAPI(
        title="RAG Refusonline",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.add_middleware(RequestLoggerMiddleware)
    app.add_middleware(RateLimiterMiddleware)
    register_error_handlers(app)

    app.include_router(health.router)
    app.include_router(rag.router)
    app.include_router(openai_compat.router)
    app.include_router(documents.router)
    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=False,
    )

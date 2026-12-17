"""Health check."""

from __future__ import annotations

from fastapi import APIRouter

from app.config import get_settings

router = APIRouter(tags=["health"])


@router.get("/health")
def health() -> dict[str, str]:
    settings = get_settings()
    return {
        "status": "ok",
        "vectorstore": (
            "memory" if settings.use_in_memory_vectorstore else "pgvector"
        ),
    }

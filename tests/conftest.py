"""Shared pytest fixtures — always use in-memory vector store."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

# Force offline / in-memory before app imports settings cache
os.environ["USE_IN_MEMORY_VECTORSTORE"] = "true"
os.environ["LLM_API_KEY"] = ""

from app.config.settings import get_settings
from app.main import create_app
from app.vectorstore import InMemoryVectorStore, set_vector_store


@pytest.fixture(autouse=True)
def _reset_settings_cache():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setenv("CORPUS_DIR", str(tmp_path / "corpus"))
    monkeypatch.setenv("HELP_JSON_DIR", str(Path(__file__).resolve().parents[1] / "data/help"))
    set_vector_store(InMemoryVectorStore())
    try:
        with TestClient(create_app()) as test_client:
            yield test_client
    finally:
        set_vector_store(None)

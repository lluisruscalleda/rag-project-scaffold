"""Shared pytest fixtures — always use in-memory vector store."""

from __future__ import annotations

import os

import pytest

# Force offline / in-memory before app imports settings cache
os.environ["USE_IN_MEMORY_VECTORSTORE"] = "true"
os.environ["LLM_API_KEY"] = ""
os.environ["REFUSONLINE_API_KEY"] = "test-read-only"
os.environ.setdefault("DATABASE_URL", "postgresql+psycopg://rag:rag@localhost:5432/rag")

from app.config.settings import get_settings
from app.embeddings import Embedder
from app.ingestion.chunker import chunk_text
from app.main import create_app
from app.rag.generator import Generator
from app.rag.pipeline import RAGPipeline
from app.rag.retriever import Retriever
from app.tools.refusonline_api import RefusonlineClient
from app.vectorstore import InMemoryVectorStore, set_vector_store


@pytest.fixture(autouse=True)
def _reset_settings_cache():
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def embedder() -> Embedder:
    return Embedder(api_key="", dimensions=64)


@pytest.fixture
def store(embedder: Embedder) -> InMemoryVectorStore:
    vs = InMemoryVectorStore(embedder=embedder)
    set_vector_store(vs)
    # Seed tariff + help chunks
    tariff_text = (
        "Tarifes 2026 Refugi Gerdar\n"
        "Mitja pensió adult Normal 72,00 €\n"
        "Pensió completa adult Normal 85,00 €\n"
        "Pernocta adult 45,00 €\n"
    )
    help_text = (
        "Cancel·lacions\n\n"
        "Si cancel·leu amb més de 15 dies d'antelació es retorna el dipòsit. "
        "Amb menys de 7 dies o no-show es pot perdre el dipòsit. "
        "Route: /ajuda/cancelacions"
    )
    privacy_text = (
        "Privacitat i RGPD\n\n"
        "Tractem dades personals per gestionar reserves. "
        "Route: /ajuda/privacitat"
    )
    jm_blanc_tariff = (
        "JM BLANC 2026\n"
        "Pernoctar (inclou esmorzar) 44,00 €\n"
        "Mitja pensió adult Normal 72,00 €\n"
        "Pícnic 18,00 €\n"
    )
    docs = [
        {
            "source_path": "fixture://tarifes-gerdar.txt",
            "title": "Tarifes Gerdar 2026",
            "doc_type": "tariff",
            "locale": "ca",
            "meta": {"doc_type": "tariff", "agency": "refusonline", "year": 2026},
            "chunks": chunk_text(
                tariff_text,
                meta={
                    "doc_type": "tariff",
                    "locale": "ca",
                    "title": "Tarifes Gerdar 2026",
                    "refuge": ["gerdar"],
                },
            ),
        },
        {
            "source_path": "fixture://tarifes-jm-blanc.txt",
            "title": "Tarifes JM Blanc 2026",
            "doc_type": "tariff",
            "locale": "ca",
            "meta": {"doc_type": "tariff", "agency": "refusonline", "year": 2026},
            "chunks": chunk_text(
                jm_blanc_tariff,
                meta={
                    "doc_type": "tariff",
                    "locale": "ca",
                    "title": "Tarifes JM Blanc 2026",
                    "refuge": ["jm-blanc"],
                },
            ),
        },
        {
            "source_path": "fixture://help-cancel.json",
            "title": "Cancel·lacions",
            "doc_type": "help",
            "locale": "ca",
            "meta": {
                "doc_type": "help",
                "section": "reserva",
                "route": "/ajuda/cancelacions",
            },
            "chunks": chunk_text(
                help_text,
                meta={
                    "doc_type": "help",
                    "locale": "ca",
                    "section": "reserva",
                    "route": "/ajuda/cancelacions",
                    "title": "Cancel·lacions",
                },
            ),
        },
        {
            "source_path": "fixture://privacy.txt",
            "title": "Privacitat",
            "doc_type": "privacy",
            "locale": "ca",
            "meta": {"doc_type": "privacy", "route": "/ajuda/privacitat"},
            "chunks": chunk_text(
                privacy_text,
                meta={
                    "doc_type": "privacy",
                    "locale": "ca",
                    "route": "/ajuda/privacitat",
                    "title": "Privacitat",
                },
            ),
        },
    ]
    vs.upsert_documents(docs)
    yield vs
    set_vector_store(None)


@pytest.fixture
def mock_api_client() -> RefusonlineClient:
    """httpx mock transport wired client."""
    import httpx

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/products"):
            if "jm-blanc" in request.url.path:
                return httpx.Response(
                    200,
                    json={
                        "products": [
                            {
                                "name": "Pernoctar",
                                "price": 44.0,
                                "membership": "Normal",
                                "age_range": "adults",
                            },
                        ]
                    },
                )
            return httpx.Response(
                200,
                json={
                    "products": [
                        {
                            "name": "Mitja Pensió",
                            "price": 72.0,
                            "membership": "Normal",
                            "age_range": "adults",
                        },
                        {
                            "name": "Pensió Completa",
                            "price": 85.0,
                            "membership": "Normal",
                            "age_range": "adults",
                        },
                    ]
                },
            )
        if "availability" in request.url.path:
            return httpx.Response(200, json={"places": 12})
        return httpx.Response(404, json={"detail": "not found"})

    transport = httpx.MockTransport(handler)
    client = httpx.Client(transport=transport, base_url="https://api.test")
    return RefusonlineClient(client=client, base_url="https://api.test")


@pytest.fixture
def pipeline(store, mock_api_client, embedder) -> RAGPipeline:
    return RAGPipeline(
        retriever=Retriever(store=store),
        generator=Generator(api_key=""),
        api_client=mock_api_client,
    )


@pytest.fixture
def client(pipeline):
    from fastapi.testclient import TestClient

    from app.api import rag as rag_api

    app = create_app()
    rag_api.set_pipeline(pipeline)
    with TestClient(app) as c:
        yield c
    rag_api.set_pipeline(None)

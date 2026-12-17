"""API endpoint tests."""

from __future__ import annotations


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_ask_policy(client):
    r = client.post(
        "/rag/ask",
        json={
            "question": "Quina és la política de privacitat RGPD?",
            "locale": "ca",
            "channel": "customer",
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["locale"] == "ca"
    assert body["channel"] == "customer"
    assert body["intent"] == "policy_faq"
    assert isinstance(body["sources"], list)
    assert body["answer"]


def test_ask_price_with_live(client):
    r = client.post(
        "/rag/ask",
        json={
            "question": "Preu mitja pensió Gerdar",
            "locale": "ca",
            "channel": "crm",
            "context": {"refuge_slug": "gerdar"},
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["intent"] == "price_avail"
    assert body["price_check"]["status"] == "match"
    assert body["live"]["type"] == "products"
    assert body["live"]["refuge"] == "gerdar"


def test_ask_availability(client):
    r = client.post(
        "/rag/ask",
        json={
            "question": "Hi ha places al Gerdar?",
            "locale": "ca",
            "channel": "customer",
            "context": {
                "refuge_slug": "gerdar",
                "from": "2026-07-01",
                "to": "2026-07-03",
                "guests": 2,
            },
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["live"] is not None
    assert body["live"]["type"] == "availability"
    assert "12" in body["answer"] or "12" in body["live"]["summary"]


def test_ask_requires_question(client):
    r = client.post("/rag/ask", json={"question": "  ", "locale": "ca"})
    assert r.status_code == 400


def test_ask_mismatch_warning(client, pipeline):
    """Swap API client to return a mismatched price."""
    import httpx

    from app.api import rag as rag_api
    from app.rag.generator import Generator
    from app.rag.pipeline import RAGPipeline
    from app.rag.retriever import Retriever
    from app.tools.refusonline_api import RefusonlineClient
    from app.vectorstore import get_vector_store

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/products"):
            return httpx.Response(
                200,
                json={
                    "products": [
                        {"name": "Mitja Pensió", "price": 70.0, "membership": "Normal"}
                    ]
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    http = httpx.Client(transport=transport, base_url="https://api.test")
    mismatched = RAGPipeline(
        retriever=Retriever(store=get_vector_store()),
        generator=Generator(api_key=""),
        api_client=RefusonlineClient(client=http, base_url="https://api.test"),
    )
    rag_api.set_pipeline(mismatched)
    try:
        r = client.post(
            "/rag/ask",
            json={
                "question": "Preu mitja pensió Gerdar",
                "locale": "ca",
                "channel": "customer",
                "context": {"refuge_slug": "gerdar"},
            },
        )
        assert r.status_code == 200
        body = r.json()
        assert body["price_check"]["status"] == "mismatch"
        assert body["price_check"]["warning"]
        assert body["price_check"]["doc_price"] == 72.0
        assert body["price_check"]["api_price"] == 70.0
    finally:
        rag_api.set_pipeline(pipeline)

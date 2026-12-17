"""OpenAI-compatible /v1/chat/completions tests."""

from __future__ import annotations

from app.api.openai_compat import parse_rag_model


def test_parse_rag_model_defaults():
    assert parse_rag_model("rag-customer-ca") == ("customer", "ca")
    assert parse_rag_model("rag-crm-es") == ("crm", "es")
    assert parse_rag_model("unknown") == ("customer", "ca")


def test_chat_completions_stream(client):
    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "model": "rag-customer-ca",
            "messages": [
                {
                    "role": "user",
                    "content": "Què és la pila?",
                }
            ],
            "stream": True,
        },
    ) as r:
        assert r.status_code == 200
        assert "text/event-stream" in r.headers.get("content-type", "")
        body = "".join(r.iter_text())
    assert "data: [DONE]" in body
    assert "chat.completion.chunk" in body


def test_list_models(client):
    r = client.get("/v1/models")
    assert r.status_code == 200
    ids = {m["id"] for m in r.json()["data"]}
    assert "rag-customer-ca" in ids
    assert "rag-crm-es" in ids

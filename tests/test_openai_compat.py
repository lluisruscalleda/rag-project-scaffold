"""OpenAI-compatible /v1/chat/completions tests."""

from __future__ import annotations

import json

import httpx
import pytest

from app.api.openai_compat import (
    ChatMessage,
    context_from_messages,
    format_chat_content,
    parse_rag_model,
)
from app.rag.live_context import resolve_follow_up
from app.rag.schemas import AskResponse, PriceCheck, SourceRef
from app.tools.refusonline_api import RefusonlineClient


def test_parse_rag_model_defaults():
    assert parse_rag_model("rag-customer-ca") == ("customer", "ca")
    assert parse_rag_model("rag-crm-es") == ("crm", "es")
    assert parse_rag_model("unknown") == ("customer", "ca")


def test_context_from_system_json():
    msgs = [
        ChatMessage(role="system", content='{"refuge_slug":"gerdar","guests":2}'),
        ChatMessage(role="user", content="Hola"),
    ]
    ctx = context_from_messages(msgs)
    assert ctx is not None
    assert ctx.refuge_slug == "gerdar"
    assert ctx.guests == 2


def test_format_chat_content_includes_sources():
    text = format_chat_content(
        AskResponse(
            answer="Resposta",
            locale="ca",
            channel="customer",
            intent="policy_faq",
            sources=[SourceRef(title="Privacitat", route="/ajuda/privacitat")],
            price_check=PriceCheck(status="match", warning="Atenció preu"),
        )
    )
    assert "Resposta" in text
    assert "Privacitat" in text
    assert "Atenció preu" in text


def test_chat_completions_policy(client):
    r = client.post(
        "/v1/chat/completions",
        json={
            "model": "rag-customer-ca",
            "messages": [
                {
                    "role": "user",
                    "content": "Quina és la política de privacitat RGPD?",
                }
            ],
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "chat.completion"
    content = body["choices"][0]["message"]["content"]
    assert content


def test_chat_completions_price_with_context(client):
    r = client.post(
        "/v1/chat/completions",
        json={
            "model": "rag-crm-ca",
            "messages": [
                {"role": "system", "content": '{"refuge_slug":"gerdar"}'},
                {"role": "user", "content": "Preu mitja pensió Gerdar"},
            ],
        },
    )
    assert r.status_code == 200
    content = r.json()["choices"][0]["message"]["content"]
    assert content


def test_chat_completions_stream(client):
    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "model": "rag-customer-ca",
            "messages": [
                {
                    "role": "user",
                    "content": "Quina és la política de privacitat RGPD?",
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


@pytest.mark.parametrize("stream", [False, True])
def test_live_card_without_tariff_pdf(client, pipeline, monkeypatch, stream):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/products"):
            return httpx.Response(200, json={"Normal": {"Adults": [
                {"product_id": 80, "name": "MP", "price": 72},
            ]}})
        return httpx.Response(200, json=[{
            "site": {"slug": "ventosa", "name": "Ventosa i Calvell"},
            "dates": [
                {"date": "2027-07-01", "status": "closed", "total": 65, "current": 0},
                {"date": "2027-07-02", "status": "closed", "total": 65, "current": 0},
            ],
        }])

    def no_llm(**kwargs):
        pytest.fail("A live-only query must not depend on chat generation")

    monkeypatch.setattr(pipeline.generator, "generate", no_llm)
    question = (
        "Preu MP adult normal i disponibilitat a Ventosa, Carros de Foc, "
        "del 2027-07-01 al 2027-07-03 per 2 persones?"
    )
    with httpx.Client(transport=httpx.MockTransport(handler), base_url="https://api.test") as http:
        pipeline.api_client = RefusonlineClient(client=http)
        response = client.post("/v1/chat/completions", json={
            "model": "rag-customer-ca", "stream": stream,
            "messages": [{"role": "user", "content": question}],
        })
    assert response.status_code == 200
    if stream:
        content = "".join(
            json.loads(line[6:])["choices"][0]["delta"].get("content", "")
            for line in response.text.splitlines() if line.startswith("data: {")
        )
    else:
        content = response.json()["choices"][0]["message"]["content"]
    assert "**Refugi Ventosa i Calvell — Carros de Foc**" in content
    assert "2 nits · 2 adults" in content
    assert "01/07/2027: 🔴 Tancat" in content
    assert "02/07/2027: 🔴 Tancat" in content
    assert "03/07/2027:" not in content
    assert "no es pot reservar" in content
    assert "**Mitja pensió**" in content
    assert "**72,00 €** per persona i nit" in content
    assert content.count("⚠️") == 1
    assert "PDF de tarifes de 2027" in content
    assert content.count("API de productes") == content.count("API de disponibilitat") == 1
    assert "/ajuda/" not in content


def test_live_missing_context_asks_for_details_without_sources(client):
    result = client.post("/rag/ask", json={"question": "Preu MP adult normal i disponibilitat?"}).json()
    assert "refugi" in result["answer"]
    assert "dates" in result["answer"]
    assert not result["sources"]
    assert not result["price_check"]["warning"]


def test_availability_failure_keeps_product_and_pdf_sources(client, pipeline):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/products"):
            return httpx.Response(200, json={"Normal": {"Adults": [
                {"product_id": 80, "name": "MP", "price": 70},
            ]}})
        return httpx.Response(503)

    with httpx.Client(transport=httpx.MockTransport(handler), base_url="https://api.test") as http:
        pipeline.api_client = RefusonlineClient(client=http)
        response = client.post("/v1/chat/completions", json={
            "model": "rag-customer-ca",
            "messages": [{"role": "user", "content": "Preu MP Gerdar i places 2026-07-01 a 2026-07-02"}],
        })
    content = response.json()["choices"][0]["message"]["content"]
    assert "No he pogut confirmar les places" in content
    assert "Tarifa del PDF: **72,00 €**" in content
    assert "Preu de catàleg: **70,00 €**" in content
    assert "Preval la tarifa del PDF" in content
    assert "API de productes" in content and "📄 Tarifes Gerdar" in content
    assert "API de disponibilitat" not in content


VENTOSA = (
    "Preu MP adult normal i disponibilitat a Ventosa, Carros de Foc, "
    "del 2027-07-01 al 2027-07-03 per 2 persones?"
)


def test_refuge_follow_up_fetches_fresh_results(client, pipeline):
    paths = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        assert request.url.params["agency"] == "carrosdefoc"
        assert request.url.params["from"] == "2027-07-01"
        assert request.url.params["to"] == "2027-07-03"
        if request.url.path.endswith("/products"):
            return httpx.Response(200, json={
                "Normal": {
                    "Adults": [{"product_id": 80, "price": 68, "name": "MP"}],
                    "Infantil": [{"product_id": 80, "price": 45, "name": "MP"}],
                },
                "Soci CEC": {"Adults": [{"product_id": 80, "price": 52, "name": "MP"}]},
            })
        assert request.url.params["guests"] == "2"
        return httpx.Response(200, json=[{
            "site": {"slug": "amitges", "name": "Refugi d'Amitges"},
            "dates": [
                {"date": f"2027-07-0{day}", "status": "open", "active": True, "total": 74, "current": day}
                for day in (1, 2)
            ],
        }])

    with httpx.Client(transport=httpx.MockTransport(handler), base_url="https://api.test") as http:
        pipeline.api_client = RefusonlineClient(client=http)
        response = client.post("/v1/chat/completions", json={
            "model": "rag-customer-ca",
            "messages": [
                {"role": "user", "content": VENTOSA},
                {"role": "assistant", "content": "Ventosa: 72,00 € · 🔴 Tancat"},
                {"role": "user", "content": "i pel refugi amitges?"},
            ],
        })
    assert paths == ["/sites/amitges/products", "/sites/amitges/availability"]
    content = response.json()["choices"][0]["message"]["content"]
    assert "Refugi d'Amitges — Carros de Foc" in content
    assert "2 nits · 2 adults" in content
    assert "Mitja pensió" in content and "68,00 €" in content
    assert "73 llits lliures" in content and "72 llits lliures" in content
    assert "Ventosa" not in content and "72,00 €" not in content


def test_chained_follow_ups_only_override_explicit_fields():
    question, ctx = resolve_follow_up([
        VENTOSA, "i a Amitges?", "i per 4 persones?", "i del 2027-08-03 al 2027-08-05?",
    ], None)
    assert ctx.refuge_slug == "amitges" and ctx.guests == 4
    assert (ctx.date_from, ctx.date_to) == ("2027-08-03", "2027-08-05")
    assert "mp adult normal" in question and "ventosa" not in question


def test_follow_up_does_not_cross_topics_or_chats():
    faq = "Quina és la política de cancel·lacions a Amitges?"
    assert resolve_follow_up([VENTOSA, faq], None) == (faq, None)
    assert resolve_follow_up([VENTOSA, faq, "i a Colomers?"], None) == ("i a Colomers?", None)
    assert resolve_follow_up(["i a Amitges?"], None) == ("i a Amitges?", None)
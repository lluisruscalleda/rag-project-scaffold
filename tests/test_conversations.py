from datetime import datetime, timedelta, timezone
from uuid import uuid4

import httpx
import pytest

from app.db import conversations
from app.rag import stay_edits
from app.rag.stay_edits import StayEdit
from app.tools.refusonline_api import RefusonlineClient

FIRST = (
    "Preu MP adult normal i disponibilitat a Amitges, Carros de Foc, "
    "del 2027-07-01 al 2027-07-03 per 2 persones?"
)


def ask(client, text, conversation_id=None):
    response = client.post("/rag/ask", json={"question": text, "conversation_id": conversation_id})
    assert response.status_code == 200
    assert response.headers["X-Conversation-Id"] == response.json()["conversation_id"]
    return response.json()


@pytest.fixture
def calls(pipeline):
    requests = []

    def handler(request):
        requests.append(request.url)
        if request.url.path.endswith("/products"):
            return httpx.Response(200, json={"Normal": {
                "Adults": [
                    {"product_id": 80, "price": 72, "name": "MP"},
                    {"product_id": 81, "price": 88, "name": "MP + Pícnic"},
                ],
                "de 4 a 13 anys": [{"product_id": 81, "price": 65, "name": "MP + Pícnic"}],
            }})

        def site(slug, beds, status="open"):
            start = datetime.fromisoformat(request.url.params["from"])
            return {"site": {"slug": slug}, "dates": [
                {"date": (start + timedelta(days=n)).date().isoformat(),
                 "active": True, "status": status if n else "open",
                 "total": 20 if not n else beds, "current": 0}
                for n in range(2)
            ]}

        if request.url.path == "/sites/availability":
            return httpx.Response(200, json=[
                site("amitges", 10), site("ventosa", 3), site("colomers", 10, "contact"),
                site("restanca", 4),
            ])
        return httpx.Response(200, json=[site(request.url.path.split("/")[2], 12)])

    with httpx.Client(transport=httpx.MockTransport(handler), base_url="https://api.test") as http:
        pipeline.api_client = RefusonlineClient(client=http)
        yield requests


def test_structured_session_with_edits_and_alternatives(client, calls, monkeypatch):
    # A model must not be able to alter unrelated fields.
    def propose(text):
        return StayEdit(regime="pc", add_children=[8, 8], alternatives=True, next_weekend=True)

    monkeypatch.setattr(stay_edits, "_llm_edit", propose)
    first = ask(client, FIRST)
    cid = first["conversation_id"]
    assert first["price_check"]["api_price"] == 72
    board = ask(client, "canvia'm a pensió completa", cid)
    assert board["price_check"]["api_price"] == 88
    assert board["context"]["guests"] == 2
    assert not board["context"]["alternatives"]

    group = ask(client, "afegeix dos nens de 8 anys", cid)
    assert group["context"]["children_ages"] == [8, 8]
    assert calls[-1].params["guests"] == "4"
    assert "2 adults + 2 infants" in group["answer"]
    assert "88,00 €" in group["answer"] and "65,00 €" in group["answer"]

    alternatives = ask(client, "busca'm alternatives pel cap de setmana següent", cid)
    query = calls[-1]
    assert query.path == "/sites/availability"
    assert query.params["agency"] == "carrosdefoc"
    assert query.params["from"] == "2027-07-09"
    assert query.params["to"] == "2027-07-11"
    assert query.params["guests"] == "4"
    assert [site["site"]["slug"] for site in alternatives["live"]["raw"]["availability"]["items"]] == ["restanca"]
    assert "Restanca" in alternatives["answer"] and "Ventosa" not in alternatives["answer"]
    chosen = ask(client, "i a Restanca?", cid)
    assert not chosen["context"]["alternatives"]
    assert chosen["context"]["from"] == "2027-07-09"
    assert chosen["context"]["guests"] == 4 and chosen["price_check"]["api_price"] == 88


def test_llm_understands_unlabelled_meal_plan(client, calls, monkeypatch):
    cid = ask(client, FIRST)["conversation_id"]
    monkeypatch.setattr(stay_edits, "_llm_edit", lambda _: StayEdit(regime="pc"))
    result = ask(client, "Canvia al règim que inclou també el dinar", cid)
    assert "Pensió completa" in result["answer"]
    assert result["price_check"]["api_price"] == 88
    monkeypatch.setattr(stay_edits, "_llm_edit", lambda _: StayEdit(regime="mp"))
    assert stay_edits.interpret_edit("Ara vull esmorzar, dinar i sopar").regime == "pc"
    assert stay_edits.interpret_edit("Vull sopar i esmorzar").regime == "mp"


def test_no_model_clarification_and_separate_conversations(client, calls):
    a = ask(client, FIRST)["conversation_id"]
    b = ask(client, FIRST.replace("Amitges", "Ventosa"))["conversation_id"]
    assert a != b
    before = len(calls)
    incomplete = ask(client, "afegeix dos nens", a)
    assert "quina edat" in incomplete["answer"]
    assert len(calls) == before
    edited = ask(client, "afegeix dos nens de 8 anys", a)
    assert edited["context"]["guests"] == 4
    other = ask(client, "canvia'm a pensió completa", b)
    assert other["context"]["refuge_slug"] == "ventosa"
    assert other["context"]["guests"] == 2


def test_chat_retries_refresh_live_data_without_adding_children_twice(client, calls):
    headers = {"X-OpenWebUI-Chat-Id": str(uuid4()), "X-OpenWebUI-User-Id": "alice"}
    messages = [{"role": "user", "content": FIRST}, {"role": "user", "content": "afegeix dos nens de 8 anys"}]
    for _ in range(2):
        response = client.post("/v1/chat/completions", headers=headers, json={"messages": messages})
        assert response.headers["X-Conversation-Id"] == headers["X-OpenWebUI-Chat-Id"]
        assert "2 adults + 2 infants" in response.json()["choices"][0]["message"]["content"]
    assert [url.params["guests"] for url in calls if url.path.endswith("/availability")] == ["4", "4"]
    response = client.post("/v1/chat/completions", headers=headers, json={
        "messages": [{"role": "user", "content": "canvia'm a pensió completa"}],
    })
    assert "Pensió completa" in response.json()["choices"][0]["message"]["content"]
    assert calls[-1].params["guests"] == "4"
    before = len(calls)
    client.post("/v1/chat/completions", headers={**headers, "X-OpenWebUI-User-Id": "bob"}, json={
        "messages": [{"role": "user", "content": "canvia'm a pensió completa"}],
    })
    assert len(calls) == before


def test_expiry_and_conflicting_writes():
    key = uuid4().hex
    conversations.save(key, {"guests": 2}, None)
    first = conversations.load(key)
    conversations.save(key, {"guests": 4}, first)
    with pytest.raises(conversations.StaleConversation):
        conversations.save(key, {"guests": 6}, first)
    conversations.load(key).expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
    assert conversations.load(key) is None


def test_webui_background_tasks_do_not_change_ventosa_to_amitges_turn(client, calls, monkeypatch):
    headers = {"X-OpenWebUI-Chat-Id": str(uuid4())}

    def send(text, **extra):
        return client.post("/v1/chat/completions", headers=headers, json={
            "messages": [{"role": "user", "content": text}], **extra,
        })

    first = FIRST.replace("Amitges", "Ventosa")
    assert send(first).status_code == 200
    assert len(calls) == 2

    def no_session(*args):
        pytest.fail("An auxiliary prompt must not read or update the stay")

    with monkeypatch.context() as patch:
        patch.setattr(conversations, "load", no_session)
        patch.setattr(conversations, "save", no_session)
        history = f"<chat_history>USER: {first}\nASSISTANT: API de productes · Refusonline</chat_history>"
        for task in ("Suggest 3-5 relevant follow-up questions", "Generate a concise title", "Generate 1-3 broad tags"):
            response = send(f"### Task:\n{task}\n{history}")
            assert response.status_code == 200
            assert "X-Conversation-Id" not in response.headers
        assert send(history, metadata={"task": "follow_up_generation"}).status_code == 200
        assert len(calls) == 2

    result = send("doncs per amitges")
    assert result.status_code == 200
    content = result.json()["choices"][0]["message"]["content"]
    assert "Amitges — Carros de Foc" in content and "Mitja pensió" in content
    assert [u.path for u in calls[2:]] == ["/sites/amitges/products", "/sites/amitges/availability"]
    assert calls[-1].params["agency"] == "carrosdefoc"
    assert calls[-1].params["guests"] == "2"
    assert calls[-1].params["from"] == "2027-07-01"
    assert calls[-1].params["to"] == "2027-07-03"

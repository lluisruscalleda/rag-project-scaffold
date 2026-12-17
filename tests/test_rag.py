"""RAG pipeline and price reconciliation tests."""

from __future__ import annotations

from app.rag.price_reconcile import extract_doc_prices, reconcile_prices
from app.rag.router import route_intent
from app.rag.schemas import AskContext, AskRequest
from app.vectorstore import RetrievedChunk


def test_intent_policy():
    assert route_intent("Quina és la política de cancel·lacions?") == "policy_faq"


def test_intent_price():
    assert route_intent("Quin és el preu de mitja pensió al Gerdar?") == "price_avail"


def test_intent_hybrid():
    assert (
        route_intent("Vull el preu de MP i també la política de cancel·lació")
        == "hybrid"
    )


def test_intent_availability_with_dates():
    assert (
        route_intent("Hi ha places?", has_dates=True, has_refuge=True) == "price_avail"
    )


def test_price_match():
    chunks = [
        RetrievedChunk(
            id="1",
            content="Mitja pensió adult Normal 72,00 €",
            score=0.9,
            title="Tarifes",
            doc_type="tariff",
        )
    ]
    products = {
        "products": [
            {"name": "Mitja Pensió", "price": 72.0, "membership": "Normal"}
        ]
    }
    check = reconcile_prices(
        question="preu mitja pensió Gerdar",
        chunks=chunks,
        products_payload=products,
        channel="customer",
    )
    assert check is not None
    assert check.status == "match"
    assert check.doc_price == 72.0
    assert check.api_price == 72.0
    assert check.warning is None


def test_price_mismatch():
    chunks = [
        RetrievedChunk(
            id="1",
            content="Mitja pensió adult 72,00 €",
            score=0.9,
            title="Tarifes",
            doc_type="tariff",
        )
    ]
    products = {
        "products": [{"name": "Mitja Pensió", "price": 70.0, "membership": "Normal"}]
    }
    check = reconcile_prices(
        question="preu mitja pensió",
        chunks=chunks,
        products_payload=products,
        channel="customer",
    )
    assert check is not None
    assert check.status == "mismatch"
    assert check.doc_price == 72.0
    assert check.api_price == 70.0
    assert check.warning
    assert "document" in check.warning.lower() or "document" in (check.warning or "")


def test_price_uncertain_ambiguous_membership():
    chunks = [
        RetrievedChunk(
            id="1",
            content="Mitja pensió 72,00 €",
            score=0.9,
            title="Tarifes",
            doc_type="tariff",
        )
    ]
    products = {
        "products": [
            {"name": "Mitja Pensió", "price": 72.0, "membership": "Normal"},
            {"name": "Mitja Pensió", "price": 65.0, "membership": "FEEC"},
        ]
    }
    check = reconcile_prices(
        question="preu mitja pensió",
        chunks=chunks,
        products_payload=products,
        channel="crm",
    )
    assert check is not None
    assert check.status == "uncertain"
    assert check.warning


def test_price_api_unavailable():
    chunks = [
        RetrievedChunk(
            id="1",
            content="Mitja pensió 72,00 €",
            score=0.9,
            title="Tarifes",
            doc_type="tariff",
        )
    ]
    check = reconcile_prices(
        question="preu mitja pensió",
        chunks=chunks,
        products_payload=None,
        api_error="connection refused",
        channel="customer",
    )
    assert check is not None
    assert check.status == "api_unavailable"
    assert check.doc_price == 72.0


def test_extract_doc_prices():
    chunks = [
        RetrievedChunk(
            id="1",
            content="Pensió completa 85,00 € i picnic 12 €",
            score=1.0,
            title="t",
            doc_type="tariff",
        )
    ]
    prices = extract_doc_prices(chunks)
    assert len(prices) >= 2


def test_pipeline_policy(pipeline):
    resp = pipeline.ask(
        AskRequest(question="Com funcionen les cancel·lacions?", locale="ca", channel="customer")
    )
    assert resp.intent == "policy_faq"
    assert resp.sources
    assert "cancel" in resp.answer.lower() or "dipòsit" in resp.answer.lower() or "7" in resp.answer
    assert resp.price_check is None or resp.price_check.status is None


def test_pipeline_jm_blanc_pernocta(pipeline):
    """Help articles mention pernocta; tariff PDF chunks must still win for price queries."""
    resp = pipeline.ask(
        AskRequest(
            question="Podeu me dir el preu d'una nit al refugi JM Blanc?",
            locale="ca",
            channel="customer",
        )
    )
    assert resp.intent == "price_avail"
    assert resp.price_check is not None
    assert resp.price_check.doc_price == 44.0
    assert any(s.doc_type == "tariff" for s in resp.sources)
    assert "44" in resp.answer


def test_pipeline_price_match(pipeline):
    resp = pipeline.ask(
        AskRequest(
            question="Quin és el preu de mitja pensió al Gerdar?",
            locale="ca",
            channel="customer",
            context=AskContext(refuge_slug="gerdar"),
        )
    )
    assert resp.intent == "price_avail"
    assert resp.price_check is not None
    assert resp.price_check.status == "match"
    assert resp.live is not None
    assert "72" in resp.answer


def test_pipeline_customer_vs_crm_tone(pipeline):
    customer = pipeline.ask(
        AskRequest(
            question="Política de cancel·lacions",
            locale="ca",
            channel="customer",
        )
    )
    crm = pipeline.ask(
        AskRequest(
            question="Política de cancel·lacions",
            locale="ca",
            channel="crm",
        )
    )
    assert customer.channel == "customer"
    assert crm.channel == "crm"
    assert "Checklist" in crm.answer or "checklist" in crm.answer.lower()

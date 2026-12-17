import httpx
import pytest
from pydantic import ValidationError

from app.ingestion.chunker import chunk_text
from app.ingestion.loader import load_path
from app.rag.schemas import AskContext, AskRequest
from app.tools.refusonline_api import RefusonlineAPIError, RefusonlineClient


def test_live_chat_uses_channel_dates_and_profile(pipeline, store, tmp_path):
    path = tmp_path / "tarifes_carrosdefoc.txt"
    path.write_text(
        "AMITGES 2026\nNORMAL TARIFES\nMP 65 €\n"
        "VENTOSA 2026\nNORMAL TARIFES\nMP 72 €\nMP Infantil 57.50 €\n"
        "SOCI ENTITAT CEC TARIFES\nMP 59 €\n"
    )
    store.upsert_documents(load_path(path))
    paths = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        assert request.headers["REFUSONLINE-API-KEY"] == "test-read-only"
        assert "Authorization" not in request.headers
        assert request.url.params["agency"] == "carrosdefoc"
        assert request.url.params["from"] == "2026-07-01"
        assert request.url.params["to"] == "2026-07-03"
        assert request.url.params["lang"] == "ca"
        if request.url.path.endswith("/products"):
            return httpx.Response(200, json={
                "Normal": {
                    "Infantil": [{"product_id": 80, "price": 57.50, "name": "MP"}],
                    "Adults": [
                        {"product_id": 81, "price": 88, "name": "MP + Pícnic"},
                        {"product_id": 80, "price": 72, "name": "MP", "deposit": 25},
                    ],
                },
                "Soci Entitat CEC": {"Adults": [{"product_id": 80, "price": 59, "name": "MP"}]},
            })
        assert request.url.params["guests"] == "2"
        return httpx.Response(200, json=[{
            "site": {"slug": "ventosa"},
            "dates": [
                {"date": "2026-07-01", "status": "open", "active": True, "total": 12, "current": 9},
                {"date": "2026-07-02", "status": "contact", "active": True, "total": 12, "current": 11},
            ],
        }])

    with httpx.Client(transport=httpx.MockTransport(handler), base_url="https://api.test") as http:
        pipeline.api_client = RefusonlineClient(client=http)
        result = pipeline.ask(AskRequest(
            question="Preu MP adult normal i places per 2 persones a Ventosa, Carros de Foc, 2026-07-01 a 2026-07-03?"
        ))
    assert paths == ["/sites/ventosa/products", "/sites/ventosa/availability"]
    assert result.price_check.status == "match"
    assert result.price_check.api_price == result.price_check.doc_price == 72
    assert "3 llits lliures" in result.live.summary
    assert "cal contactar" in result.live.summary


def test_route_wide_availability_does_not_reuse_other_tariffs(pipeline):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/sites/channels":
            return httpx.Response(200, json=[{"central_id": "5", "route_id": "4", "agency": "passaran"}])
        assert request.url.path == "/sites/availability"
        assert request.url.params["central_id"] == "5"
        assert request.url.params["route_id"] == "4"
        assert request.url.params["guests"] == "1"
        return httpx.Response(200, json=[{
            "site": {"slug": "montgarri"},
            "dates": [{"date": "2026-08-01", "status": "restricted", "total": 40, "current": 1}],
        }])

    with httpx.Client(transport=httpx.MockTransport(handler), base_url="https://api.test") as http:
        pipeline.api_client = RefusonlineClient(client=http)
        result = pipeline.ask(AskRequest(
            question="Disponibilitat?",
            context=AskContext(central_id=5, route_id=4, date_from="2026-08-01", date_to="2026-08-02"),
        ))
    assert "montgarri" in result.live.summary
    assert "restringit" in result.live.summary
    assert "39" not in result.live.summary
    assert not any(s.doc_type == "tariff" for s in result.sources)


def test_no_key_no_network(pipeline):
    def fail(request):
        pytest.fail("Offline mode must not contact Refusonline")

    with httpx.Client(transport=httpx.MockTransport(fail), base_url="https://api.test") as http:
        pipeline.api_client = RefusonlineClient(client=http, api_key="")
        result = pipeline.ask(AskRequest(question="Preu MP Gerdar"))
    assert result.live is None
    assert result.price_check.status == "doc_only"


@pytest.mark.parametrize("payload", [
    {"from": "2026-02-30"}, {"guests": 0}, {"refuge_slug": "../invalid"},
    {"from": "2026-06-01", "to": "2026-06-01"}, {"from": "2026-06-01", "to": "2026-08-01"},
])
def test_invalid_context(payload):
    with pytest.raises(ValidationError):
        AskContext.model_validate(payload)


def test_missing_night_is_not_availability():
    transport = httpx.MockTransport(lambda _: httpx.Response(
        200, json=[{"site": {"slug": "gerdar"}, "dates": [{"date": "2026-07-01", "status": "open"}]}],
    ))
    with httpx.Client(transport=transport, base_url="https://api.test") as http:
        with pytest.raises(RefusonlineAPIError, match="Incomplete stay"):
            RefusonlineClient(client=http).get_availability(
                refuge_slug="gerdar", date_from="2026-07-01", date_to="2026-07-03",
            )


def test_chunk_boundaries_keep_all_tariff_rows():
    rows = [f"Tarifa {n:03}: 42.00 €" for n in range(40)]
    chunks = chunk_text("\n".join(rows), chunk_size=95, chunk_overlap=10)
    assert all(any(row in chunk["content"] for chunk in chunks) for row in rows)

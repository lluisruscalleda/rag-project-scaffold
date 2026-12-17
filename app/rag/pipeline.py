"""Orchestrate intent → retrieve/tools → reconcile → generate."""

from __future__ import annotations

from typing import Any

from app.rag.generator import Generator
from app.rag.live_answer import StaySummary
from app.rag.live_context import relevant_tariffs, resolve_context
from app.rag.price_reconcile import reconcile_prices
from app.rag.retriever import Retriever
from app.rag.router import asks_availability, asks_price, route_intent
from app.rag.schemas import (
    AskContext,
    AskRequest,
    AskResponse,
    LiveRef,
    SourceRef,
)
from app.tools.refusonline_api import (
    RefusonlineAPIError,
    RefusonlineClient,
    available_alternatives,
    summarize_availability,
    summarize_products,
)
from app.vectorstore import RetrievedChunk


class RAGPipeline:
    def __init__(
        self,
        *,
        retriever: Retriever | None = None,
        generator: Generator | None = None,
        api_client: RefusonlineClient | None = None,
    ) -> None:
        self.retriever = retriever or Retriever()
        self.generator = generator or Generator()
        self.api_client = api_client

    def ask(self, request: AskRequest) -> AskResponse:
        ctx = resolve_context(request)
        if ctx.alternatives:
            request = request.model_copy(update={"question": "disponibilitat"})
        refuge_slug = ctx.refuge_slug

        intent = route_intent(
            request.question,
            has_dates=bool(ctx.date_from and ctx.date_to),
            has_refuge=bool(refuge_slug),
        )

        chunks = []
        if intent != "price_avail" or (asks_price(request.question) and refuge_slug):
            chunks = self.retriever.retrieve_for_ask(
                request.question,
                locale=request.locale,
                intent=intent,
                refuge_slug=refuge_slug,
            )

        parts: list[str] = []
        sources: list[SourceRef] = []
        live: LiveRef | None = None
        price_check = None
        escalate = False

        if intent in ("price_avail", "hybrid"):
            live, products_payload, api_error, ctx = self._run_tools(
                request.question, ctx, request.locale
            )
            tariffs = relevant_tariffs([c for c in chunks if c.doc_type == "tariff"], ctx)
            price_check = reconcile_prices(
                question=request.question,
                chunks=tariffs,
                products_payload=products_payload,
                api_error=api_error,
                channel=request.channel,
            )
            stay = StaySummary(request, ctx, live)
            if price_check:
                price_check.warning = stay.price_warning(price_check)
                if request.channel == "customer":
                    price_check.detail = None
                escalate = price_check.status in ("uncertain", "mismatch", "api_unavailable")
            parts.append(stay.render(price_check))
            sources.extend(stay.sources())
            sources.extend(_to_source(c) for c in tariffs)
            escalate |= stay.has_dates and stay.availability is None

        if intent in ("policy_faq", "hybrid"):
            documents = [c for c in chunks if c.doc_type != "tariff"]
            question = request.question
            if intent == "hybrid":
                question += "\nRespon només la part documental, sense repetir preus ni disponibilitat."
            answer, needs_help = self.generator.generate(
                question=question, locale=request.locale, channel=request.channel,
                chunks=documents, live_summary=None, price_check=None,
            )
            parts.append(answer)
            sources.extend(_to_source(c) for c in documents)
            escalate |= needs_help or not documents

        return AskResponse(
            answer="\n\n".join(parts),
            locale=request.locale,
            channel=request.channel,
            intent=intent,
            sources=sources,
            live=live,
            price_check=price_check,
            escalate=escalate,
        )

    def _run_tools(
        self, question: str, ctx: AskContext, lang: str
    ) -> tuple[LiveRef | None, dict[str, Any] | None, str | None, AskContext]:
        client = self.api_client or RefusonlineClient()
        owns = self.api_client is None
        products_payload: dict[str, Any] | None = None
        api_error: str | None = None
        summaries: list[str] = []
        live: LiveRef | None = None

        try:
            want_products = asks_price(question)
            want_avail = asks_availability(question) or bool(ctx.date_from and ctx.date_to)
            if not client.api_key:
                return None, None, None, ctx

            channel = ctx.model_dump(include={"agency", "central_id", "route_id"}, exclude_none=True)
            if not ctx.agency:
                try:
                    rows = client.get_channels()["items"]
                    agencies = {
                        row["agency"] for row in rows
                        if all(str(row[key]) == str(value) for key, value in channel.items())
                    }
                    if len(agencies) == 1:
                        ctx = ctx.model_copy(update={"agency": agencies.pop()})
                except RefusonlineAPIError:
                    pass
            if want_products and ctx.refuge_slug:
                try:
                    products_payload = client.get_products(
                        ctx.refuge_slug, date_from=ctx.date_from, date_to=ctx.date_to,
                        channel=channel, lang=lang,
                    )
                    summary = summarize_products(
                        products_payload, refuge=ctx.refuge_slug
                    )
                    summary = f"{ctx.agency or channel}, {ctx.date_from or 'avui'}: {summary}"
                    summaries.append(summary)
                    live = LiveRef(
                        type="products",
                        refuge=ctx.refuge_slug,
                        summary=summary,
                        raw={"products": products_payload},
                    )
                except RefusonlineAPIError as exc:
                    api_error = str(exc)
                    summaries.append("No s'ha pogut validar la tarifa amb el catàleg.")

            if want_avail and ctx.date_from and ctx.date_to:
                try:
                    site = None if ctx.alternatives else ctx.refuge_slug
                    avail = client.get_availability(
                        refuge_slug=site,
                        date_from=ctx.date_from,
                        date_to=ctx.date_to,
                        guests=ctx.guests,
                        channel=channel,
                        lang=lang,
                    )
                    if ctx.alternatives:
                        avail = available_alternatives(avail, exclude=ctx.refuge_slug, guests=ctx.guests or 1)
                    summary = (
                        f"{ctx.agency or channel}, {ctx.guests or 1} persona/es: "
                        + summarize_availability(avail, refuge=site)
                    )
                    summaries.append(summary)
                    live = LiveRef(
                        type="availability",
                        refuge=site,
                        summary="\n".join(summaries),
                        raw={"availability": avail, "products": products_payload},
                    )
                except RefusonlineAPIError:
                    if live:
                        live.summary += "\nDisponibilitat sense confirmar."
        finally:
            if owns:
                client.close()

        return live, products_payload, api_error, ctx


def _to_source(chunk: RetrievedChunk) -> SourceRef:
    return SourceRef(
        id=chunk.id,
        title=chunk.title,
        doc_type=chunk.doc_type,
        section=chunk.section,
        route=chunk.route,
        score=chunk.score,
    )


def get_pipeline() -> RAGPipeline:
    return RAGPipeline()

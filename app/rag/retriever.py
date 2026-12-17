"""Retrieve relevant chunks from the vector store."""

from __future__ import annotations

from app.config import get_settings
from app.rag.price_reconcile import _looks_like_price_question
from app.rag.router import Intent
from app.vectorstore import RetrievedChunk, get_vector_store
from app.vectorstore.vector_db import merge_chunks, score_chunks_for_price


class Retriever:
    def __init__(self, store=None) -> None:
        self.store = store or get_vector_store()

    def retrieve(
        self,
        query: str,
        *,
        locale: str | None = None,
        top_k: int | None = None,
        doc_types: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        settings = get_settings()
        k = top_k or settings.retrieve_top_k
        return self.store.similarity_search(
            query, top_k=k, locale=locale, doc_types=doc_types
        )

    def retrieve_for_ask(
        self,
        query: str,
        *,
        locale: str | None,
        intent: Intent,
        refuge_slug: str | None = None,
    ) -> list[RetrievedChunk]:
        settings = get_settings()
        k = settings.retrieve_top_k
        doc_types = _doc_types_for_intent(intent, query)

        if intent == "price_avail" or (
            intent == "hybrid" and _looks_like_price_question(query)
        ):
            return self._retrieve_price_aware(
                query, locale=locale, top_k=k, refuge_slug=refuge_slug
            )

        return self.retrieve(query, locale=locale, top_k=k, doc_types=doc_types)


    def _retrieve_price_aware(
        self,
        query: str,
        *,
        locale: str | None,
        top_k: int,
        refuge_slug: str | None,
    ) -> list[RetrievedChunk]:
        tariff_slots = min(top_k, max(3, top_k // 2))
        tariff_candidates = self.store.similarity_search(
            f"{refuge_slug.replace('-', ' ')} {query}" if refuge_slug else query,
            top_k=max(tariff_slots * 4, 32 if refuge_slug else 8),
            locale=locale,
            doc_types=["tariff"],
        )
        tariffs = score_chunks_for_price(
            query, tariff_candidates, refuge_slug=refuge_slug
        )[:tariff_slots]

        help_k = top_k - len(tariffs)
        help_chunks: list[RetrievedChunk] = []
        if help_k > 0:
            help_chunks = self.store.similarity_search(
                query,
                top_k=help_k,
                locale=locale,
                doc_types=["help"],
            )

        return merge_chunks(tariffs, help_chunks, top_k=top_k)


def _doc_types_for_intent(intent: str, question: str) -> list[str] | None:
    q = question.lower()
    if intent == "policy_faq":
        if "privac" in q or "rgpd" in q or "gdpr" in q:
            return ["privacy", "help", "terms"]
        if "cancel" in q or "term" in q:
            return ["terms", "help", "privacy"]
        return ["help", "terms", "privacy"]
    if intent == "price_avail":
        return ["tariff", "help"]
    return None
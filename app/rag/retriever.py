"""Retrieve relevant chunks from the vector store."""

from __future__ import annotations

from app.config import get_settings
from app.vectorstore import RetrievedChunk, get_vector_store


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

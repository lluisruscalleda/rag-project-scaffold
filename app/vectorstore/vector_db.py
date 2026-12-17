"""Vector store: Postgres+pgvector and in-memory backend for tests."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Protocol

from sqlalchemy import delete, select

from app.config import get_settings
from app.db.models import Chunk, Document
from app.db.postgres import get_session_factory, init_db
from app.embeddings import Embedder


@dataclass
class RetrievedChunk:
    id: str
    content: str
    score: float
    title: str
    doc_type: str | None = None
    section: str | None = None
    locale: str | None = None
    route: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)


class VectorStore(Protocol):
    def upsert_documents(self, documents: list[dict[str, Any]]) -> int: ...

    def similarity_search(
        self,
        query: str,
        *,
        top_k: int = 6,
        locale: str | None = None,
        doc_types: list[str] | None = None,
    ) -> list[RetrievedChunk]: ...

    def clear(self) -> None: ...


class PgVectorStore:
    def __init__(self, embedder: Embedder | None = None) -> None:
        self.embedder = embedder or Embedder()
        init_db()

    def upsert_documents(self, documents: list[dict[str, Any]]) -> int:
        session = get_session_factory()()
        stored = 0
        try:
            for doc in documents:
                source_path = doc["source_path"]
                existing = session.scalar(
                    select(Document).where(Document.source_path == source_path)
                )
                if existing:
                    session.delete(existing)
                    session.flush()

                record = Document(
                    source_path=source_path,
                    title=doc.get("title") or "",
                    doc_type=doc.get("doc_type") or "unknown",
                    locale=doc.get("locale"),
                    meta=doc.get("meta") or {},
                )
                session.add(record)
                session.flush()

                chunk_payloads = doc.get("chunks") or []
                texts = [c["content"] for c in chunk_payloads]
                embeddings = self.embedder.embed_texts(texts)
                for chunk, emb in zip(chunk_payloads, embeddings, strict=True):
                    session.add(
                        Chunk(
                            document_id=record.id,
                            chunk_index=chunk.get("chunk_index", 0),
                            content=chunk["content"],
                            meta=chunk.get("meta") or {},
                            embedding=emb,
                        )
                    )
                    stored += 1
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()
        return stored

    def similarity_search(
        self,
        query: str,
        *,
        top_k: int = 6,
        locale: str | None = None,
        doc_types: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        query_vec = self.embedder.embed_query(query)
        session = get_session_factory()()
        try:
            # Cosine distance via pgvector <=> operator
            distance = Chunk.embedding.cosine_distance(query_vec)
            stmt = (
                select(Chunk, Document, distance.label("distance"))
                .join(Document, Chunk.document_id == Document.id)
                .order_by(distance)
                .limit(top_k * 3 if locale else top_k)
            )
            if doc_types:
                stmt = stmt.where(Document.doc_type.in_(doc_types))

            rows = session.execute(stmt).all()
            results = [_row_to_retrieved(chunk, document, dist) for chunk, document, dist in rows]
            results = _rerank_with_lexical(query, results)
            return _prefer_locale(results, locale, top_k)
        finally:
            session.close()

    def clear(self) -> None:
        session = get_session_factory()()
        try:
            session.execute(delete(Chunk))
            session.execute(delete(Document))
            session.commit()
        finally:
            session.close()


@dataclass
class _MemChunk:
    id: str
    content: str
    embedding: list[float]
    title: str
    doc_type: str | None
    locale: str | None
    meta: dict[str, Any]


class InMemoryVectorStore:
    def __init__(self, embedder: Embedder | None = None) -> None:
        self.embedder = embedder or Embedder()
        self._chunks: list[_MemChunk] = []
        self._next_id = 1

    def upsert_documents(self, documents: list[dict[str, Any]]) -> int:
        # Replace by source_path
        sources = {d["source_path"] for d in documents}
        self._chunks = [
            c for c in self._chunks if c.meta.get("source_path") not in sources
        ]
        stored = 0
        for doc in documents:
            texts = [c["content"] for c in doc.get("chunks") or []]
            embeddings = self.embedder.embed_texts(texts)
            for chunk, emb in zip(doc.get("chunks") or [], embeddings, strict=True):
                meta = {
                    **(chunk.get("meta") or {}),
                    "source_path": doc["source_path"],
                    "title": doc.get("title"),
                    "doc_type": doc.get("doc_type"),
                    "locale": doc.get("locale") or (chunk.get("meta") or {}).get("locale"),
                }
                self._chunks.append(
                    _MemChunk(
                        id=str(self._next_id),
                        content=chunk["content"],
                        embedding=emb,
                        title=doc.get("title") or "",
                        doc_type=doc.get("doc_type"),
                        locale=meta.get("locale"),
                        meta=meta,
                    )
                )
                self._next_id += 1
                stored += 1
        return stored

    def similarity_search(
        self,
        query: str,
        *,
        top_k: int = 6,
        locale: str | None = None,
        doc_types: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        q = self.embedder.embed_query(query)
        scored: list[RetrievedChunk] = []
        for chunk in self._chunks:
            if doc_types and chunk.doc_type not in doc_types:
                continue
            # Blend vector score with lexical overlap so offline/hash embeddings still retrieve.
            vector_score = _cosine_similarity(q, chunk.embedding)
            lexical = _lexical_overlap(query, f"{chunk.title} {chunk.content}")
            score = 0.35 * vector_score + 0.65 * lexical
            scored.append(
                RetrievedChunk(
                    id=chunk.id,
                    content=chunk.content,
                    score=score,
                    title=chunk.title,
                    doc_type=chunk.doc_type,
                    section=(chunk.meta or {}).get("section"),
                    locale=chunk.locale,
                    route=(chunk.meta or {}).get("route"),
                    meta=chunk.meta,
                )
            )
        scored.sort(key=lambda r: r.score, reverse=True)
        return _prefer_locale(scored, locale, top_k)

    def clear(self) -> None:
        self._chunks.clear()


_STORE: VectorStore | None = None


def get_vector_store() -> VectorStore:
    global _STORE
    if _STORE is None:
        settings = get_settings()
        if settings.use_in_memory_vectorstore:
            _STORE = InMemoryVectorStore()
        else:
            _STORE = PgVectorStore()
    return _STORE


def set_vector_store(store: VectorStore | None) -> None:
    global _STORE
    _STORE = store


def _row_to_retrieved(chunk: Chunk, document: Document, distance: float) -> RetrievedChunk:
    # cosine distance -> similarity
    score = 1.0 - float(distance)
    meta = dict(chunk.meta or {})
    return RetrievedChunk(
        id=str(chunk.id),
        content=chunk.content,
        score=score,
        title=document.title,
        doc_type=document.doc_type,
        section=meta.get("section"),
        locale=document.locale or meta.get("locale"),
        route=meta.get("route"),
        meta=meta,
    )


def _prefer_locale(
    results: list[RetrievedChunk], locale: str | None, top_k: int
) -> list[RetrievedChunk]:
    if not locale:
        return results[:top_k]
    fallbacks = ["ca", "es"]
    preferred = [r for r in results if r.locale == locale]
    if len(preferred) >= top_k:
        return preferred[:top_k]
    rest = [r for r in results if r not in preferred]
    # Prefer fallback locales next
    ordered_rest: list[RetrievedChunk] = []
    for fb in fallbacks:
        if fb == locale:
            continue
        ordered_rest.extend([r for r in rest if r.locale == fb])
    ordered_rest.extend([r for r in rest if r not in ordered_rest])
    return (preferred + ordered_rest)[:top_k]


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    dot = sum(a[i] * b[i] for i in range(n))
    na = math.sqrt(sum(a[i] * a[i] for i in range(n))) or 1.0
    nb = math.sqrt(sum(b[i] * b[i] for i in range(n))) or 1.0
    return dot / (na * nb)


def _lexical_overlap(query: str, text: str) -> float:
    import re

    q_tokens = set(re.findall(r"[a-zà-ü0-9]{3,}", query.lower()))
    if not q_tokens:
        return 0.0
    t_tokens = set(re.findall(r"[a-zà-ü0-9]{3,}", text.lower()))
    if not t_tokens:
        return 0.0
    return len(q_tokens & t_tokens) / len(q_tokens)


def _rerank_with_lexical(query: str, results: list[RetrievedChunk]) -> list[RetrievedChunk]:
    if not results:
        return results
    reranked: list[RetrievedChunk] = []
    for chunk in results:
        lexical = _lexical_overlap(query, f"{chunk.title} {chunk.content}")
        score = 0.35 * chunk.score + 0.65 * lexical
        reranked.append(
            RetrievedChunk(
                id=chunk.id,
                content=chunk.content,
                score=score,
                title=chunk.title,
                doc_type=chunk.doc_type,
                section=chunk.section,
                locale=chunk.locale,
                route=chunk.route,
                meta=chunk.meta,
            )
        )
    reranked.sort(key=lambda r: r.score, reverse=True)
    return reranked


def score_chunks_for_price(
    query: str,
    chunks: list[RetrievedChunk],
    *,
    refuge_slug: str | None = None,
) -> list[RetrievedChunk]:
    """Boost tariff chunks, € amounts, and refuge name matches for price queries."""
    if not chunks:
        return chunks
    refuge_terms: list[str] = []
    if refuge_slug:
        refuge_terms = [refuge_slug.replace("-", " "), refuge_slug]

    scored: list[RetrievedChunk] = []
    for chunk in chunks:
        lexical = _lexical_overlap(query, f"{chunk.title} {chunk.content}")
        score = 0.35 * chunk.score + 0.65 * lexical
        if chunk.doc_type == "tariff":
            score += 0.2
        if "€" in chunk.content:
            score += 0.12
        content_lower = chunk.content.lower()
        for term in refuge_terms:
            if term in content_lower:
                score += 0.3
                break
        meta_refuge = chunk.meta.get("refuge")
        if refuge_slug and isinstance(meta_refuge, list) and refuge_slug in meta_refuge:
            score += 0.2
        scored.append(
            RetrievedChunk(
                id=chunk.id,
                content=chunk.content,
                score=score,
                title=chunk.title,
                doc_type=chunk.doc_type,
                section=chunk.section,
                locale=chunk.locale,
                route=chunk.route,
                meta=chunk.meta,
            )
        )
    scored.sort(key=lambda r: r.score, reverse=True)
    return scored


def merge_chunks(
    *groups: list[RetrievedChunk],
    top_k: int,
) -> list[RetrievedChunk]:
    seen: set[str] = set()
    merged: list[RetrievedChunk] = []
    for group in groups:
        for chunk in group:
            if chunk.id in seen:
                continue
            seen.add(chunk.id)
            merged.append(chunk)
            if len(merged) >= top_k:
                return merged
    return merged

"""Load PDF, help.json, and text files into chunkable records."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable

from app.config import get_settings
from app.ingestion.chunker import chunk_text
from app.ingestion.parser import extract_refuge_hints, parse_help_json, parse_pdf, parse_text_file


def load_path(path: Path, *, doc_type_hint: str | None = None) -> list[dict[str, Any]]:
    """
    Load a file into one or more document records.

    Each record: {source_path, title, doc_type, locale, meta, chunks: [...]}.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    suffix = path.suffix.lower()
    if suffix == ".pdf":
        text, meta = parse_pdf(path)
        if doc_type_hint:
            meta["doc_type"] = doc_type_hint
        return [_document_record(path, text, meta)]

    if suffix == ".json":
        articles = parse_help_json(path)
        docs: list[dict[str, Any]] = []
        for i, article in enumerate(articles):
            meta = article["meta"]
            if doc_type_hint:
                meta["doc_type"] = doc_type_hint
            source = f"{path}#{i}:{meta.get('title', 'help')}"
            docs.append(_document_record(Path(source), article["text"], meta))
        return docs

    text, meta = parse_text_file(path)
    if doc_type_hint:
        meta["doc_type"] = doc_type_hint
    return [_document_record(path, text, meta)]


def load_corpus(
    paths: Iterable[Path] | None = None,
    *,
    include_help: bool = True,
    include_pdfs: bool = True,
) -> list[dict[str, Any]]:
    settings = get_settings()
    collected: list[dict[str, Any]] = []

    if paths is not None:
        for p in paths:
            collected.extend(load_path(Path(p)))
        return collected

    if include_pdfs:
        corpus_dir = Path(settings.corpus_dir)
        if corpus_dir.exists():
            for pdf in sorted(corpus_dir.glob("**/*.pdf")):
                collected.extend(load_path(pdf))
            for txt in sorted(corpus_dir.glob("**/*.txt")):
                if not txt.stem.endswith("-sample"):
                    collected.extend(load_path(txt))

    if include_help:
        help_dir = Path(settings.help_json_dir)
        if help_dir.exists():
            for jf in sorted(help_dir.glob("**/*.json")):
                collected.extend(load_path(jf))

    return collected


def _document_record(path: Path, text: str, meta: dict[str, Any]) -> dict[str, Any]:
    settings = get_settings()
    sections = [text]
    if meta.get("doc_type") == "tariff":
        # Preserve table rows, but drop the large PDF column padding.
        text = re.sub(r"[ \t]+", " ", text)
        sections = re.split(r"(?m)(?=^[^\n€\d]{2,60} 20\d{2} *$)", text)
    chunks = []
    for section in sections:
        if not section.strip():
            continue
        section_meta = meta
        if meta.get("doc_type") == "tariff":
            refuges = extract_refuge_hints(section.strip().splitlines()[0])
            if refuges:
                section_meta = {**meta, "refuge": refuges}
        for chunk in chunk_text(
            section, meta=section_meta, chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        ):
            chunk["chunk_index"] = len(chunks)
            chunks.append(chunk)
    return {
        "source_path": str(path),
        "title": meta.get("title") or path.stem,
        "doc_type": meta.get("doc_type") or "unknown",
        "locale": meta.get("locale"),
        "meta": meta,
        "chunks": chunks,
    }

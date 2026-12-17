"""Split documents into overlapping chunks with metadata."""

from __future__ import annotations

from typing import Any


def chunk_text(
    text: str,
    *,
    meta: dict[str, Any] | None = None,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list[dict[str, Any]]:
    """
    Character-based chunking with overlap.

    Returns list of {content, meta, chunk_index}.
    """
    cleaned = (text or "").strip()
    base_meta = dict(meta or {})
    if not cleaned:
        return []

    if len(cleaned) <= chunk_size:
        return [{"content": cleaned, "meta": base_meta, "chunk_index": 0}]

    chunks: list[dict[str, Any]] = []
    start = 0
    index = 0
    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))
        # Prefer breaking on paragraph / sentence boundaries
        if end < len(cleaned):
            window = cleaned[start:end]
            break_at = max(window.rfind("\n\n"), window.rfind(". "), window.rfind("\n"))
            if break_at > chunk_size // 3:
                end = start + break_at + 1
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(
                {
                    "content": piece,
                    "meta": {**base_meta, "chunk_index": index},
                    "chunk_index": index,
                }
            )
            index += 1
        if end >= len(cleaned):
            break
        start = max(end - chunk_overlap, start + 1)
    return chunks

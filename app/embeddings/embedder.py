"""Embedding generation (OpenAI-compatible) with deterministic local fallback."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Sequence

from app.config import get_settings


class Embedder:
    def __init__(
        self,
        *,
        model: str | None = None,
        dimensions: int | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        settings = get_settings()
        self.model = model or settings.embedding_model
        self.dimensions = dimensions or settings.embedding_dimensions
        self.api_key = api_key if api_key is not None else settings.llm_api_key
        self.base_url = base_url or settings.llm_base_url
        self._client = None

    @property
    def use_remote(self) -> bool:
        return bool(self.api_key)

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        if self.use_remote:
            return self._embed_remote(list(texts))
        return [self._embed_local(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]

    def _embed_remote(self, texts: list[str]) -> list[list[float]]:
        from openai import OpenAI

        if self._client is None:
            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        response = self._client.embeddings.create(model=self.model, input=texts)
        # API may return out of order; sort by index
        data = sorted(response.data, key=lambda d: d.index)
        vectors = [list(d.embedding) for d in data]
        return [self._fit_dims(v) for v in vectors]

    def _embed_local(self, text: str) -> list[float]:
        """Hash-bag embedding for tests / offline mode (not semantic)."""
        tokens = re.findall(r"[a-zà-ü0-9]+", text.lower())
        vec = [0.0] * self.dimensions
        if not tokens:
            tokens = ["empty"]
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            # Mix several buckets per token
            for i in range(0, 16, 4):
                idx = int.from_bytes(digest[i : i + 4], "big") % self.dimensions
                sign = 1.0 if digest[i] % 2 == 0 else -1.0
                vec[idx] += sign
        return _l2_normalize(vec)

    def _fit_dims(self, vector: list[float]) -> list[float]:
        if len(vector) == self.dimensions:
            return vector
        if len(vector) > self.dimensions:
            return vector[: self.dimensions]
        return vector + [0.0] * (self.dimensions - len(vector))


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]

"""LLM answer generation with offline fallback."""

from __future__ import annotations

from typing import Any

from app.config import get_settings
from app.rag.prompt_builder import build_messages, fallback_answer
from app.rag.schemas import PriceCheck
from app.vectorstore import RetrievedChunk


class Generator:
    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
    ) -> None:
        settings = get_settings()
        self.api_key = api_key if api_key is not None else settings.llm_api_key
        self.model = model or settings.llm_model
        self.base_url = base_url or settings.llm_base_url
        self._client = None

    @property
    def use_remote(self) -> bool:
        return bool(self.api_key)

    def generate(
        self,
        *,
        question: str,
        locale: str,
        channel: str,
        chunks: list[RetrievedChunk],
        live_summary: str | None = None,
        price_check: PriceCheck | None = None,
    ) -> tuple[str, bool]:
        if not self.use_remote:
            return fallback_answer(
                question=question,
                locale=locale,
                channel=channel,
                chunks=chunks,
                live_summary=live_summary,
                price_check=price_check,
            )

        messages = build_messages(
            question=question,
            locale=locale,
            channel=channel,
            chunks=chunks,
            live_summary=live_summary,
            price_check=price_check,
        )
        try:
            text = self._chat(messages)
            escalate = _should_escalate(text, chunks, price_check)
            return text, escalate
        except Exception:
            return fallback_answer(
                question=question,
                locale=locale,
                channel=channel,
                chunks=chunks,
                live_summary=live_summary,
                price_check=price_check,
            )

    def generate_ui_task(self, prompt: str) -> str:
        """Open WebUI's title, tag and suggestion prompts are not booking turns."""
        if not self.use_remote:
            return "{}"
        try:
            return self._chat([{"role": "user", "content": prompt}], max_tokens=256)
        except Exception:
            return "{}"

    def _chat(self, messages: list[dict[str, str]], *, max_tokens: int | None = None) -> str:
        from openai import OpenAI

        if self._client is None:
            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        response = self._client.chat.completions.create(
            model=self.model,
            messages=messages,  # type: ignore[arg-type]
            temperature=0.2,
            max_tokens=max_tokens,
        )
        content = response.choices[0].message.content or ""
        return content.strip()


def _should_escalate(
    answer: str,
    chunks: list[RetrievedChunk],
    price_check: PriceCheck | None,
) -> bool:
    if not chunks and (price_check is None or price_check.doc_price is None):
        return True
    if price_check and price_check.status in ("uncertain", "mismatch"):
        lower = answer.lower()
        if price_check.warning and price_check.warning.split()[0].lower() not in lower:
            # Still OK if answer mentions mismatch / document
            if "document" not in lower and "pdf" not in lower and "tarif" not in lower:
                return True
    return False

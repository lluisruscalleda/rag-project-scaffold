"""LLM answer generation with offline fallback."""

from __future__ import annotations

from app.config import get_settings
from app.rag.prompt_builder import build_messages, fallback_answer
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
        previous_topic: str | None = None,
    ) -> tuple[str, bool]:
        if self.use_remote and chunks:
            messages = build_messages(question, locale, channel, chunks, previous_topic)
            try:
                answer = self._chat(messages)
                if answer:
                    return answer, False
            except Exception:
                pass
        return fallback_answer(locale, chunks)

    def generate_ui_task(self, prompt: str) -> str:
        """Open WebUI's title, tag and suggestion prompts are not conversation turns."""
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

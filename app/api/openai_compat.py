"""OpenAI-compatible chat API for Open WebUI and other clients."""

from __future__ import annotations

import json
import re
import time
import uuid
from collections.abc import Iterator
from typing import Literal

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, ValidationError

from app.api.rag import run_turn
from app.rag.generator import Generator
from app.rag.schemas import AskContext, AskRequest, AskResponse, Channel, Locale

router = APIRouter(prefix="/v1", tags=["openai"])

_LOCALES: tuple[Locale, ...] = ("ca", "es", "en", "fr")
_CHANNEL_LOCALE_RE = re.compile(
    r"^rag-(?P<channel>customer|crm)(?:-(?P<locale>ca|es|en|fr))?$",
    re.IGNORECASE,
)

_MODEL_IDS = [
    f"rag-{channel}-{locale}"
    for channel in ("customer", "crm")
    for locale in _LOCALES
]


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None


class ChatCompletionRequest(BaseModel):
    model: str = "rag-customer-ca"
    messages: list[ChatMessage] = Field(default_factory=list)
    stream: bool = False
    conversation_id: uuid.UUID | None = None
    metadata: dict[str, object] | None = None
    task: str | None = None


class ChatCompletionMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str


class ChatCompletionChoice(BaseModel):
    index: int = 0
    message: ChatCompletionMessage
    finish_reason: Literal["stop"] = "stop"


class ChatCompletionResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[ChatCompletionChoice]


class ModelCard(BaseModel):
    id: str
    object: Literal["model"] = "model"
    created: int
    owned_by: str = "rag-refusonline"


class ModelListResponse(BaseModel):
    object: Literal["list"] = "list"
    data: list[ModelCard]


def parse_rag_model(model: str) -> tuple[Channel, Locale]:
    name = (model or "rag-customer-ca").strip()
    match = _CHANNEL_LOCALE_RE.match(name)
    if not match:
        return "customer", "ca"
    channel = match.group("channel").lower()  # type: ignore[union-attr]
    locale_raw = match.group("locale")
    locale: Locale = (locale_raw.lower() if locale_raw else "ca")  # type: ignore[assignment]
    return channel, locale  # type: ignore[return-value]


def _try_context_from_text(text: str) -> AskContext | None:
    text = text.strip()
    if not text.startswith("{"):
        return None
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    if not any(k in payload for k in ("refuge_slug", "from", "to", "guests", "agency", "central_id", "route_id")):
        return None
    try:
        return AskContext.model_validate(payload)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail="Invalid Refusonline context") from exc


def context_from_messages(messages: list[ChatMessage]) -> AskContext | None:
    for msg in messages:
        if msg.role != "system" or not msg.content:
            continue
        ctx = _try_context_from_text(msg.content)
        if ctx is not None:
            return ctx
    return None


def format_chat_content(response: AskResponse) -> str:
    parts: list[str] = [response.answer]
    warning = response.price_check.warning if response.price_check else None
    if warning and warning not in response.answer:
        parts.append(f"\n⚠️ {warning}")
    if response.sources:
        heading = {"ca": "Fonts", "es": "Fuentes", "en": "Sources", "fr": "Sources"}[response.locale]
        parts.append(f"\n---\n**{heading}:**")
        seen = set()
        for src in response.sources:
            key = (src.title, src.route, src.section)
            if key in seen:
                continue
            seen.add(key)
            icon = {"api": "🟢 ", "tariff": "📄 "}.get(src.doc_type, "")
            line = icon + src.title
            if src.route:
                line += f" ({src.route})"
            elif src.section:
                line += f" [{src.section}]"
            parts.append(f"- {line}")
            if len(seen) == 8:
                break
    return "\n".join(parts)


def _ui_task_prompt(body: ChatCompletionRequest) -> str | None:
    # Some Open WebUI versions strip task metadata before calling the provider.
    task = body.task or (body.metadata or {}).get("task")
    prompt = next((m.content.strip() for m in reversed(body.messages) if m.role == "user" and m.content), "")
    if task in ("title_generation", "tags_generation", "follow_up_generation", "query_generation"):
        return prompt
    if re.match(r"^###\s*Task\s*:", prompt, re.I) and re.search(
        r"<chat_history>|###\s*Chat History|follow[- ]?up questions|generate .{0,80}(?:title|tags|queries)",
        prompt, re.I,
    ):
        return prompt
    return None


def _run_rag(body: ChatCompletionRequest, request: Request) -> AskResponse:
    questions = [
        msg.content.strip() for msg in body.messages
        if msg.role == "user" and msg.content and msg.content.strip()
    ]
    if not questions:
        raise HTTPException(status_code=400, detail="messages must include a user question")
    channel, locale = parse_rag_model(body.model)
    metadata = body.metadata or {}
    identifier = (
        body.conversation_id or request.headers.get("X-OpenWebUI-Chat-Id")
        or metadata.get("chat_id") or metadata.get("conversation_id")
    )
    try:
        conversation_id = uuid.UUID(str(identifier)) if identifier else None
    except ValueError:
        # Temporary Open WebUI chats may have a shared non-UUID placeholder.
        conversation_id = None
    query = AskRequest(
        question=questions[-1], locale=locale, channel=channel,
        context=context_from_messages(body.messages), conversation_id=conversation_id,
    )
    return run_turn(query, request, questions)


def _sse_chat_chunks(
    *,
    completion_id: str,
    model: str,
    created: int,
    content: str,
    chunk_size: int = 48,
) -> Iterator[str]:
    role_chunk = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [
            {"index": 0, "delta": {"role": "assistant"}, "finish_reason": None},
        ],
    }
    yield f"data: {json.dumps(role_chunk, ensure_ascii=False)}\n\n"

    if content:
        for offset in range(0, len(content), chunk_size):
            piece = content[offset : offset + chunk_size]
            data_chunk = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [
                    {"index": 0, "delta": {"content": piece}, "finish_reason": None},
                ],
            }
            yield f"data: {json.dumps(data_chunk, ensure_ascii=False)}\n\n"

    stop_chunk = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }
    yield f"data: {json.dumps(stop_chunk)}\n\n"
    yield "data: [DONE]\n\n"


@router.get("/models", response_model=ModelListResponse)
def list_models() -> ModelListResponse:
    created = int(time.time())
    return ModelListResponse(
        data=[ModelCard(id=mid, created=created) for mid in _MODEL_IDS],
    )


@router.post("/chat/completions", response_model=None)
def chat_completions(
    body: ChatCompletionRequest,
    request: Request,
    response: Response,
) -> ChatCompletionResponse | StreamingResponse:
    completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())

    prompt = _ui_task_prompt(body)
    if prompt is not None:
        content = Generator().generate_ui_task(prompt)
        headers = {}
    else:
        result = _run_rag(body, request)
        content = format_chat_content(result)
        headers = {"X-Conversation-Id": str(result.conversation_id)}
    if body.stream:
        return StreamingResponse(
            _sse_chat_chunks(
                completion_id=completion_id,
                model=body.model,
                created=created,
                content=content,
            ),
            media_type="text/event-stream",
            headers={
                **headers,
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    response.headers.update(headers)
    return ChatCompletionResponse(
        id=completion_id,
        created=created,
        model=body.model,
        choices=[ChatCompletionChoice(message=ChatCompletionMessage(content=content))],
    )
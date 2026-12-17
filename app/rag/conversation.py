"""Keep the last relevant document title, not the chat transcript."""

import hashlib
from uuid import uuid4

from app.db import conversations
from app.rag.pipeline import RAGPipeline
from app.rag.schemas import AskRequest, AskResponse


def answer_turn(
    pipeline: RAGPipeline,
    request: AskRequest,
    *,
    owner: str = "",
    history: list[str] | None = None,
) -> AskResponse:
    conversation_id = request.conversation_id or uuid4()
    key = hashlib.sha256(f"{owner}:{request.channel}:{conversation_id}".encode()).hexdigest()
    row = conversations.load(key)
    topic = row.state.get("topic") if row else None
    if not topic and history and len(history) > 1:
        topic = history[-2]

    result = pipeline.ask(request, previous_topic=topic)
    if result.sources and not result.escalate:
        conversations.save(key, {"topic": result.sources[0].title}, row)
    return result.model_copy(update={"conversation_id": conversation_id})

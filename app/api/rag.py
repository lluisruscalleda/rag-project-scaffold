"""RAG HTTP endpoints."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, HTTPException, Request, Response

from app.db.conversations import StaleConversation
from app.rag.conversation import answer_turn
from app.rag.pipeline import RAGPipeline, get_pipeline
from app.rag.schemas import AskRequest, AskResponse

router = APIRouter(prefix="/rag", tags=["rag"])

_pipeline: RAGPipeline | None = None


def set_pipeline(pipeline: RAGPipeline | None) -> None:
    global _pipeline
    _pipeline = pipeline


def _resolve_pipeline() -> RAGPipeline:
    return _pipeline or get_pipeline()


def run_turn(body: AskRequest, request: Request, history: list[str] | None = None) -> AskResponse:
    if body.conversation_id is None and "X-Conversation-Id" in request.headers:
        try:
            body = body.model_copy(update={"conversation_id": UUID(request.headers["X-Conversation-Id"])})
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="Expected a conversation UUID") from exc
    try:
        return answer_turn(
            _resolve_pipeline(), body, history=history,
            owner=request.headers.get("X-OpenWebUI-User-Id", ""),
        )
    except StaleConversation as exc:
        raise HTTPException(status_code=409, detail="Conversation changed; retry the turn.") from exc


@router.post("/ask", response_model=AskResponse)
def ask(body: AskRequest, request: Request, response: Response) -> AskResponse:
    if not body.question or not body.question.strip():
        raise HTTPException(status_code=400, detail="question is required")
    result = run_turn(body, request)
    response.headers["X-Conversation-Id"] = str(result.conversation_id)
    return result

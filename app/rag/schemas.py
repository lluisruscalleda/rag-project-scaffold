"""Request / response contracts for POST /rag/ask."""

from __future__ import annotations

from typing import Literal, Optional
from uuid import UUID

from pydantic import BaseModel, Field, model_validator

Locale = Literal["ca", "es", "en", "fr"]
Channel = Literal["customer", "crm"]


class AskRequest(BaseModel):
    question: str
    locale: Locale = "ca"
    channel: Channel = "customer"
    conversation_id: UUID | None = None


class SourceRef(BaseModel):
    id: Optional[str] = None
    title: str
    doc_type: Optional[str] = None
    section: Optional[str] = None
    route: Optional[str] = None
    score: Optional[float] = None


class AskResponse(BaseModel):
    answer: str
    locale: Locale
    channel: Channel
    sources: list[SourceRef] = Field(default_factory=list)
    escalate: bool = False
    conversation_id: UUID | None = None

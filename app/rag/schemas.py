"""Request / response contracts for POST /rag/ask."""

from __future__ import annotations

from datetime import date
from typing import Annotated, Any, Literal, Optional, Self
from uuid import UUID

from pydantic import BaseModel, Field, model_validator

Locale = Literal["ca", "es", "en", "fr"]
Channel = Literal["customer", "crm"]
Intent = Literal["policy_faq", "price_avail", "hybrid"]
PriceStatus = Literal[
    "match", "mismatch", "uncertain", "api_unavailable", "doc_only"
]
ChildAge = Annotated[int, Field(strict=True, ge=0, le=17)]


class AskContext(BaseModel):
    date_from: Optional[str] = Field(default=None, alias="from")
    date_to: Optional[str] = Field(default=None, alias="to")
    guests: Optional[int] = Field(default=None, gt=0)
    children_ages: list[ChildAge] = Field(default_factory=list, max_length=50)
    alternatives: bool = False
    refuge_slug: Optional[str] = Field(default=None, pattern=r"^[a-z0-9][a-z0-9_-]*$")
    agency: Optional[str] = Field(default=None, pattern=r"^[a-z0-9][a-z0-9_-]*$")
    central_id: int | None = Field(default=None, gt=0)
    route_id: int | None = Field(default=None, gt=0)

    model_config = {"populate_by_name": True}

    @model_validator(mode="after")
    def validate_stay(self) -> Self:
        if self.children_ages and (not self.guests or self.guests <= len(self.children_ages)):
            raise ValueError("Guests must include at least one adult plus all children")
        for value in (self.date_from, self.date_to):
            if value is not None and date.fromisoformat(value).isoformat() != value:
                raise ValueError("Dates must use YYYY-MM-DD")
        if self.date_from and self.date_to:
            nights = (date.fromisoformat(self.date_to) - date.fromisoformat(self.date_from)).days
            if not 1 <= nights <= 31:
                raise ValueError("Expected a stay of 1 to 31 nights")
        return self


class AskRequest(BaseModel):
    question: str
    locale: Locale = "ca"
    channel: Channel = "customer"
    context: Optional[AskContext] = None
    conversation_id: UUID | None = None


class SourceRef(BaseModel):
    id: Optional[str] = None
    title: str
    doc_type: Optional[str] = None
    section: Optional[str] = None
    route: Optional[str] = None
    score: Optional[float] = None


class LiveRef(BaseModel):
    type: str
    refuge: Optional[str] = None
    summary: str
    raw: Optional[dict[str, Any]] = None


class PriceCheck(BaseModel):
    status: Optional[PriceStatus] = None
    doc_price: Optional[float] = None
    api_price: Optional[float] = None
    warning: Optional[str] = None
    detail: Optional[str] = None


class AskResponse(BaseModel):
    answer: str
    locale: Locale
    channel: Channel
    intent: Intent
    sources: list[SourceRef] = Field(default_factory=list)
    live: Optional[LiveRef] = None
    price_check: Optional[PriceCheck] = None
    escalate: bool = False
    conversation_id: UUID | None = None
    context: AskContext | None = None

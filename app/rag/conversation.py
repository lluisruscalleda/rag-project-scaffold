"""Resolve a thread into a current stay before running the read-only tools."""

import hashlib
import json
import re
from datetime import date, timedelta
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field, ValidationError

from app.db import conversations
from app.ingestion.parser import extract_refuge_hints
from app.rag.live_context import resolve_context, resolve_follow_up
from app.rag.pipeline import RAGPipeline
from app.rag.price_reconcile import detect_regime
from app.rag.router import asks_availability, asks_price, route_intent
from app.rag.schemas import AskContext, AskRequest, AskResponse
from app.rag.stay_edits import MissingDetails, Regime, StayEdit, interpret_edit

_PRODUCT = {"mp": "MP", "pc": "PC", "bb": "dormir i esmorzar", "overnight": "pernocta", "picnic": "pícnic"}
_MEMBERSHIPS = ("normal", "soci", "cec", "feec", "feder", "llic")


class StayState(BaseModel):
    context: AskContext
    price: bool
    availability: bool
    regime: Regime | None = None
    profile: Literal["adult", "infantil", ""] = ""
    memberships: list[str] = Field(default_factory=list)

    @classmethod
    def from_request(cls, request: AskRequest, ctx: AskContext) -> "StayState":
        q = request.question.lower()
        profile = ""
        if re.search(r"\badult[oes]*\b", q):
            profile = "adult"
        elif re.search(r"\binfantil|menor|\bnens?\b|niñ|child", q):
            profile = "infantil"
        return cls(
            context=ctx, price=asks_price(q),
            availability=asks_availability(q) or bool(ctx.date_from and ctx.date_to),
            regime=detect_regime(q), profile=profile,
            memberships=[word for word in _MEMBERSHIPS if word in q],
        )

    def question(self) -> str:
        if self.context.alternatives:
            return "disponibilitat"
        terms = []
        if self.price:
            terms.extend(["preu", _PRODUCT.get(self.regime, ""), self.profile, *self.memberships])
        if self.availability:
            terms.append("disponibilitat")
        return " ".join(filter(None, terms))

    def apply(self, edit: StayEdit) -> "StayState":
        ctx = self.context
        fields = ctx.model_dump()
        if edit.add_children:
            if not ctx.guests:
                raise MissingDetails("adults")
            fields["guests"] += len(edit.add_children)
            fields["children_ages"] = [*ctx.children_ages, *edit.add_children]
        if edit.next_weekend:
            if not ctx.date_to:
                raise MissingDetails("dates")
            departure = date.fromisoformat(ctx.date_to)
            friday = departure + timedelta(days=(4 - departure.weekday()) % 7)
            fields.update(date_from=friday.isoformat(), date_to=(friday + timedelta(days=2)).isoformat())
        if edit.alternatives:
            if not ctx.date_from or not ctx.date_to:
                raise MissingDetails("dates")
            fields["alternatives"] = True
        return self.model_copy(update={
            "context": AskContext.model_validate(fields),
            "regime": edit.regime or self.regime,
            "price": self.price or bool(edit.regime),
            "availability": self.availability or edit.alternatives or edit.next_weekend,
            "profile": "adult" if edit.add_children else self.profile,
        })


class Snapshot(BaseModel):
    stay: StayState | None = None
    history_hash: str | None = None


def _resolve_turn(request: AskRequest, previous: StayState | None) -> tuple[AskRequest, StayState | None]:
    text = request.question
    if previous:
        _, updated = resolve_follow_up([previous.question(), text], previous.context)
        if updated is not previous.context:
            if extract_refuge_hints(text):
                updated = updated.model_copy(update={"alternatives": False})
            state = previous.model_copy(update={"context": updated})
            return request.model_copy(update={"question": state.question(), "context": updated}), state

        # Do not reinterpret an independent question about a new trip or policy as a delta.
        if not extract_refuge_hints(text) and not re.search(r"\d{4}-\d{2}-\d{2}", text) and not re.search(
            r"cancel|pol[ií]tica|privac|pagament|payment|condicions", text, re.I
        ):
            edit = interpret_edit(text)
            if edit:
                state = previous.apply(edit)
                return request.model_copy(update={"question": state.question(), "context": state.context}), state

    ctx = resolve_context(request)
    if route_intent(text, has_dates=bool(ctx.date_from and ctx.date_to)) == "policy_faq":
        return request, None
    return request, StayState.from_request(request, ctx)


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


_CLARIFY = {
    "children": ("Quants infants vols afegir i quina edat té cadascun?", "¿Cuántos niños quieres añadir y qué edades tienen?",
                 "How many children should I add, and how old is each one?", "Combien d’enfants faut-il ajouter et quels sont leurs âges ?"),
    "adults": ("Quants adults sou?", "¿Cuántos adultos sois?", "How many adults are there?", "Combien d’adultes êtes-vous ?"),
    "dates": ("Quines són les dates d’entrada i sortida?", "¿Qué fechas de entrada y salida?",
              "What are the arrival and departure dates?", "Quelles sont vos dates d’arrivée et de départ ?"),
    "board": ("Quin règim de pensió vols?", "¿Qué régimen quieres?", "Which meal plan?", "Quel régime souhaitez-vous ?"),
}


def answer_turn(
    pipeline: RAGPipeline, request: AskRequest, *, owner: str = "", history: list[str] | None = None,
) -> AskResponse:
    conversation_id = request.conversation_id or uuid4()
    key = _digest([owner, request.channel, str(conversation_id)])
    row = conversations.load(key)
    snapshot = Snapshot.model_validate(row.state) if row else Snapshot()
    state = snapshot.stay
    turns = history or [request.question]
    system = request.context.model_dump() if request.context else None
    fingerprint = _digest([system, turns]) if history else None
    pending = turns[-1:]
    if history and len(turns) > 1:
        if snapshot.history_hash == fingerprint and state:
            pending = []
        elif snapshot.history_hash != _digest([system, turns[:-1]]):
            # A branch, an expired session or a client without a stable conversation ID.
            pending = turns
            state = None

    resolved = request
    if not pending and state:
        resolved = request.model_copy(update={"question": state.question(), "context": state.context})
    for index, text in enumerate(pending):
        try:
            resolved, state = _resolve_turn(request.model_copy(update={"question": text}), state)
        except (MissingDetails, ValidationError) as exc:
            if index < len(pending) - 1:
                continue
            reason = str(exc) if isinstance(exc, MissingDetails) else "children"
            return AskResponse(
                answer=_CLARIFY[reason][("ca", "es", "en", "fr").index(request.locale)],
                locale=request.locale, channel=request.channel, intent="price_avail",
                conversation_id=conversation_id, context=state.context if state else None,
            )

    result = pipeline.ask(resolved)
    if state or row:
        updated = Snapshot(stay=state, history_hash=fingerprint)
        conversations.save(key, updated.model_dump(mode="json"), row)
    return result.model_copy(update={"conversation_id": conversation_id, "context": state.context if state else None})

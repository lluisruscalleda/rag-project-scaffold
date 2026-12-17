"""Resolve explicit chat context before querying the public catalog."""

import re

from pydantic import ValidationError

from app.ingestion.parser import extract_refuge_hints, refuge_mentions
from app.rag.router import asks_availability, route_intent
from app.rag.schemas import AskContext, AskRequest
from app.vectorstore import RetrievedChunk

_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_GUESTS = re.compile(r"\b([1-9]\d{0,3})\s+(?:persones|personas|personnes|guests|people|places|plazas|adults?|adultos?)\b")
_AGENCY = re.compile(r"\b(?:carros\s*de\s*foc|pass['’ ]?aran|entrepyr|refusonline)\b")
_CONNECTORS = re.compile(
    r"\b(?:doncs|llavors|aleshores|pues|then|alors|i|y|and|et|what|about|for|at|in|the|to|from|hut|refugi|refugio|refuge|"
    r"a|al|als|pel|pels|per|por|para|el|la|del|de|en|d|l|le|au|du|pour|à|amb|con|with|avec)\b"
)


def resolve_context(request: AskRequest) -> AskContext:
    ctx = request.context or AskContext()
    text = request.question.lower()
    values = ctx.model_dump()
    if not ctx.refuge_slug:
        hints = extract_refuge_hints(text)
        if len(hints) == 1:
            values["refuge_slug"] = hints[0]
    if not (ctx.agency or ctx.central_id or ctx.route_id):
        agency = _AGENCY.search(text)
        values["agency"] = re.sub(r"[\s'’]", "", agency.group()) if agency else "refusonline"
    if ctx.agency == "carros":
        values["agency"] = "carrosdefoc"
    guests = _GUESTS.search(text)
    if guests and not ctx.guests:
        values["guests"] = int(guests.group(1))
    dates = _DATE.findall(text)
    if len(dates) == 2 and not (ctx.date_from or ctx.date_to):
        try:
            return AskContext(**{**values, "date_from": dates[0], "date_to": dates[1]})
        except ValidationError:
            pass
    return AskContext(**values)


def _without_stay_details(text: str) -> str:
    text = _DATE.sub(" ", _GUESTS.sub(" ", _AGENCY.sub(" ", text.lower()))).replace("-", " ")
    for name in refuge_mentions(text):
        text = text.replace(name, " ")
    return text


def resolve_follow_up(questions: list[str], context: AskContext | None) -> tuple[str, AskContext | None]:
    """Replay only adjacent user refinements. No assistant text or cross-chat state."""
    latest = questions[-1]
    if len(questions) == 1:
        return latest, context
    changes = []
    for question in reversed(questions):
        remaining = _without_stay_details(question)
        if re.search(r"\w", _CONNECTORS.sub(" ", remaining)):
            break
        text = question.lower()
        if len(extract_refuge_hints(text)) > 1:
            return latest, context
        delta = resolve_context(AskRequest(question=question)).model_dump(exclude_none=True)
        if not _AGENCY.search(text):
            delta.pop("agency", None)
        if not delta or (_DATE.search(text) and "date_from" not in delta):
            return latest, context
        changes.append(delta)
    if not changes or len(changes) == len(questions):
        return latest, context

    anchor = questions[-len(changes) - 1]
    base = resolve_context(AskRequest(question=anchor, context=context))
    if route_intent(anchor, has_dates=bool(base.date_from and base.date_to)) != "price_avail":
        return latest, context
    fields = base.model_dump()
    for change in reversed(changes):
        if "agency" in change:
            fields.update(central_id=None, route_id=None)
        fields.update(change)
    updated = AskContext.model_validate(fields)
    # Keep the requested product/profile, never the old destination or the quoted price.
    intent = re.sub(r"\b(?:a|al|del|per|pel|refugi)\b|[,;?¿]", " ", _without_stay_details(anchor))
    if re.search(r"\b\d+\s+adults?\b", anchor, re.I):
        intent += " adult"
    if asks_availability(anchor) and not asks_availability(intent):
        intent += " disponibilitat"
    return " ".join(f"{intent} {updated.refuge_slug or ''}".split()), updated


def relevant_tariffs(chunks: list[RetrievedChunk], ctx: AskContext) -> list[RetrievedChunk]:
    """Only compare a tariff for the requested route, refuge and season."""
    result = []
    for chunk in chunks:
        if chunk.doc_type != "tariff":
            result.append(chunk)
            continue
        agency = chunk.meta.get("agency")
        if agency == "carros":
            agency = "carrosdefoc"
        if not ctx.refuge_slug or (agency and agency != ctx.agency) or "sample" in chunk.title.lower():
            continue
        year = chunk.meta.get("year")
        if ctx.date_from and year and str(year) != ctx.date_from[:4]:
            continue
        sites = chunk.meta.get("refuge") or extract_refuge_hints(chunk.title)
        if sites == [ctx.refuge_slug]:
            result.append(chunk)
    return result

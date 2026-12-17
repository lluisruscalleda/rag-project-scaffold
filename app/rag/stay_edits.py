"""Interpret a single user turn as a bounded change, never as an API operation."""

import re
from typing import Literal

from openai import OpenAI, OpenAIError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.config import get_settings
from app.rag.price_reconcile import detect_regime
from app.rag.schemas import ChildAge

Regime = Literal["bb", "overnight", "mp", "pc", "picnic"]


class StayEdit(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    regime: Regime | None = None
    add_children: list[ChildAge] = Field(default_factory=list, max_length=50)
    next_weekend: bool = False
    alternatives: bool = False


_PROMPT = """Extract only changes explicitly requested in the latest message about a hut stay.
Return JSON: regime (pc = pensió completa/full board, mp = mitja pensió/half board,
bb = bed and breakfast, overnight = bed only, picnic, or null for no change);
add_children (array with one integer age per NEW child, [] if ages are missing);
next_weekend (true only for the following weekend);
alternatives (true only to look for other huts).
Use null for regime unless the user explicitly changes meals. Use [] unless the user
explicitly adds children. Do not guess ages, dates, prices or missing facts.
mp: dinner (sopar, cena) and breakfast (esmorzar, desayuno), no lunch.
pc: breakfast plus lunch (dinar, comida or pícnic) and dinner."""

_CHILD = re.compile(r"\b(?:nens?|nenes?|infants?|criatures?|fills?|niñ[oa]s?|children|child|kids?|enfants?)\b")
_ADD = re.compile(r"\b(?:afegeix\w*|afegir\w*|suma\w*|apunta\w*|añad\w*|agrega\w*|add|ajoute\w*|vindran|vindrà|venen)\b")
_WEEKEND = re.compile(r"cap de setmana|weekend|fin de semana|week-end")
_NEXT = re.compile(r"següent|seguent|vinent|proper|pr[oòó]xim|siguiente|next|suivant|prochain")
_ALTERNATIVES = re.compile(r"alternativ|altres refugis|altre refugi|otros refugios|other huts?|autres refuges")
_COUNTS = {"un": 1, "una": 1, "dos": 2, "dues": 2, "tres": 3, "quatre": 4, "two": 2, "deux": 2}


def _llm_edit(text: str) -> StayEdit | None:
    settings = get_settings()
    if not settings.llm_api_key:
        return None
    try:
        with OpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url,
                    max_retries=0, timeout=15) as client:
            response = client.chat.completions.create(
                model=settings.llm_model, temperature=0, max_tokens=160,
                messages=[{"role": "system", "content": _PROMPT}, {"role": "user", "content": text}],
                response_format={"type": "json_schema", "json_schema": {
                    "name": "stay_edit", "schema": StayEdit.model_json_schema(),
                }},
            )
        return StayEdit.model_validate_json(response.choices[0].message.content or "")
    except (OpenAIError, ValidationError, IndexError):
        return None


class MissingDetails(ValueError):
    pass


def interpret_edit(text: str) -> StayEdit | None:
    """Use the LLM for phrasing, then check quantities and intent against the message."""
    text = text.lower()
    children = _CHILD.search(text)
    adding = bool(children and _ADD.search(text))
    alternatives = bool(_ALTERNATIVES.search(text))
    weekend = bool(_WEEKEND.search(text) and _NEXT.search(text))
    regime = detect_regime(text)
    breakfast = re.search(r"\b(esmorzar|desayuno|breakfast|petit.déjeuner)\b", text)
    lunch = re.search(r"\b(dinar|comida|lunch|p[ií]cnic)\b", text)
    dinner = re.search(r"\b(sopar|cena|dinner|dîner)\b", text)
    board = bool(regime or breakfast or dinner or lunch or re.search(r"pensi|règim|regimen|board|àpats", text))
    other_options = re.search(r"opcions|opciones|options|on més|where else|ailleurs", text)
    if not (adding or alternatives or weekend or board or other_options) or re.search(r"\b(no|not|don't|sense|sin)\b", text):
        return None
    proposal = _llm_edit(text) or StayEdit()
    if breakfast and dinner:
        regime = "pc" if lunch else "mp"
    elif board and not regime:
        regime = proposal.regime
        if not regime:
            raise MissingDetails("board")
    alternatives |= bool(other_options and proposal.alternatives)
    ages: list[int] = []
    if adding and children:
        before, after = text[:children.start()], text[children.end():]
        count = re.search(r"(\d+|\w+)\s*$", before)
        word = count.group(1) if count else ""
        number = int(word) if word.isdecimal() and len(word) <= 2 else _COUNTS.get(word)
        age_words = {"un": 1, "dos": 2, "tres": 3, "quatre": 4, "cinc": 5, "sis": 6,
                     "set": 7, "vuit": 8, "nou": 9, "deu": 10, "onze": 11, "dotze": 12}
        age_text = re.sub(r"\d{4}-\d{2}-\d{2}", "", after)
        stated = [int(n) if n.isdecimal() else age_words[n] for n in re.findall(r"\b\w+\b", age_text)
                  if (n.isdecimal() and len(n) <= 2) or n in age_words]
        if number is None and children.group() in ("nens", "nenes", "infants", "children", "kids") and len(stated) == 1:
            raise MissingDetails("children")
        if number and len(stated) == 1 and number <= 50:
            stated *= number
        if not stated or len(stated) > 50 or (number is not None and number != len(stated)) or any(n >= 18 for n in stated):
            raise MissingDetails("children")
        ages = proposal.add_children if sorted(proposal.add_children) == sorted(stated) else stated
    if not (regime or ages or weekend or alternatives):
        return None
    return StayEdit(
        regime=regime,
        add_children=ages, next_weekend=weekend, alternatives=alternatives,
    )

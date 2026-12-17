"""Heuristic intent router: policy_faq | price_avail | hybrid."""

from __future__ import annotations

import re
from typing import Literal

Intent = Literal["policy_faq", "price_avail", "hybrid"]

_PRICE = re.compile(
    r"\b("
    r"preus?|precios?|prices?|prix|tarifs?|tarifes|tarifas?|rates?|quant costa|cuánto cuesta|"
    r"mitja\s*pensi[oó]|media\s*pensi[oó]n|half[\s-]?board|"
    r"pensi[oó]n?\s*completa|full[\s-]?board|"
    r"pernoctar?|overnight|p[ií]cnic|mp|pc|només dormir|dormir i esmorzar|"
    r"feec|cec|afilia|membership|€|eur"
    r")\b",
    re.I,
)

_AVAIL = re.compile(
    r"\b("
    r"disponib\w*|places?|plazas?|availability|available|"
    r"lliures?|libres?|free\s+beds?|ocupaci[oó]n?"
    r")\b",
    re.I,
)

_POLICY = re.compile(
    r"\b("
    r"cancel|cancel·l|cancelac|política|politica|policy|"
    r"privac|rgpd|gdpr|termes|términos|terms|"
    r"reservar|reserva|booking|pagament|pago|payment|redsys|"
    r"dip[oò]sit|deposit|no[\s-]?show|"
    r"com\s+es\s+fa|cómo\s+se|how\s+to|ajuda|ayuda|help|"
    r"contacte|contacto|contact"
    r")\b",
    re.I,
)


def asks_price(question: str) -> bool:
    return bool(_PRICE.search(question)) or "€" in question


def asks_availability(question: str) -> bool:
    return bool(_AVAIL.search(question))


def route_intent(question: str, *, has_dates: bool = False, has_refuge: bool = False) -> Intent:
    q = question or ""
    price = asks_price(q)
    avail = asks_availability(q) or has_dates
    policy = bool(_POLICY.search(q))

    # Dates + refuge without clear policy wording → live tools path
    if has_dates and has_refuge and not policy:
        avail = True

    live = price or avail
    if live and policy:
        return "hybrid"
    if live:
        return "price_avail"
    if policy:
        return "policy_faq"
    # Default: retrieve corpus (FAQ-ish)
    return "policy_faq"

"""Reconcile tariff PDF prices with live API product prices."""

from __future__ import annotations

import re
from typing import Any, Literal, Optional

from app.rag.router import asks_price
from app.rag.schemas import PriceCheck
from app.tools.refusonline_api import flatten_product_prices
from app.vectorstore import RetrievedChunk

PriceStatus = Literal[
    "match", "mismatch", "uncertain", "api_unavailable", "doc_only"
]

_PRICE_RE = re.compile(
    r"(?<![\d.,])(?P<amount>\d{1,3}(?:[.,]\d{1,2})?)\s*€",
    re.I,
)

_REGIME_HINTS = (
    ("dormir i esmorzar", "bb"),
    ("bed & breakfast", "bb"),
    ("mitja pensio", "mp"),
    ("mitja pensió", "mp"),
    ("media pension", "mp"),
    ("media pensión", "mp"),
    ("half board", "mp"),
    ("pensio completa", "pc"),
    ("pensió completa", "pc"),
    ("pension completa", "pc"),
    ("pensión completa", "pc"),
    ("full board", "pc"),
    ("pernocta", "overnight"),
    ("només dormir", "overnight"),
    ("solo dormir", "overnight"),
    ("picnic", "picnic"),
    ("pícnic", "picnic"),
)

_GROUP_HEADER = re.compile(
    r"(?im)^[ \t*]*(?:normal|soci|amb llic|resta |(?:altres )?convenis|residen|ag[eè]ncies)[^\n€]*$"
)


def extract_doc_prices(chunks: list[RetrievedChunk]) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for chunk in chunks:
        if chunk.doc_type and chunk.doc_type not in ("tariff", "unknown"):
            # Still scan unknown; skip pure help/privacy unless numbers look tariff-like
            if chunk.doc_type in ("help", "privacy", "terms"):
                continue
        for match in _PRICE_RE.finditer(chunk.content):
            raw_amount = match.group("amount").replace(",", ".")
            try:
                amount = float(raw_amount)
            except ValueError:
                continue
            label = chunk.content[chunk.content.rfind("\n", 0, match.start()) + 1:match.start()].lower()
            groups = _GROUP_HEADER.findall(chunk.content[:match.start()])
            context = chunk.content[
                max(0, match.start() - 60) : match.end() + 60
            ].lower()
            found.append(
                {
                    "price": amount,
                    "label": label,
                    "membership": groups[-1].lower() if groups else label,
                    "regime": detect_regime(label),
                    "chunk_id": chunk.id,
                    "context": context,
                }
            )
    return found


def reconcile_prices(
    *,
    question: str,
    chunks: list[RetrievedChunk],
    products_payload: dict[str, Any] | None,
    api_error: str | None = None,
    channel: str = "customer",
) -> Optional[PriceCheck]:
    """
    Compare document prices with API products when the question is price-related.

    Document wins. Non-match statuses carry an explicit warning.
    """
    if not _looks_like_price_question(question):
        return None

    doc_prices = extract_doc_prices(chunks)
    if not doc_prices and products_payload is None and not api_error:
        return PriceCheck(
            status=None,
            warning="No he trobat un import al corpus per aquesta pregunta.",
        )

    if api_error:
        doc_price = _pick_doc_price(doc_prices, question)
        return PriceCheck(
            status="api_unavailable",
            doc_price=doc_price,
            api_price=None,
            warning=_warning("api_unavailable", channel),
            detail=api_error,
        )

    if products_payload is None:
        doc_price = _pick_doc_price(doc_prices, question)
        if doc_price is None:
            return PriceCheck(
                status="uncertain",
                warning=_warning("uncertain", channel),
                detail="No document price and no API products.",
            )
        return PriceCheck(
            status="doc_only",
            doc_price=doc_price,
            warning=_warning("doc_only", channel),
        )

    api_prices = flatten_product_prices(products_payload)
    doc_price = _pick_doc_price(doc_prices, question)
    api_price, mapping_confidence = _pick_api_price(api_prices, question)

    if doc_price is None and api_price is None:
        return PriceCheck(
            status="uncertain",
            warning=_warning("uncertain", channel),
            detail="Could not map a clear price from document or API.",
        )

    if doc_price is None:
        return PriceCheck(
            status="uncertain",
            api_price=api_price,
            warning="No hi ha una tarifa documental inequívoca per confirmar aquest import.",
            detail="API price present but no grounded document price; do not assert API-only.",
        )

    if api_price is None or mapping_confidence == "low":
        return PriceCheck(
            status="uncertain",
            doc_price=doc_price,
            api_price=api_price,
            warning=_warning("uncertain", channel),
            detail="Ambiguous product↔PDF mapping (membership/age/season).",
        )

    status: PriceStatus = "match" if abs(doc_price - api_price) < 0.05 else "mismatch"
    return PriceCheck(
        status=status,
        doc_price=doc_price,
        api_price=api_price,
        warning=None if status == "match" else _warning(status, channel),
        detail=(
            f"PDF={doc_price:.2f} API={api_price:.2f}"
            if channel == "crm"
            else None
        ),
    )


def _looks_like_price_question(question: str) -> bool:
    return asks_price(question)


def detect_regime(text: str) -> str | None:
    lower = text.lower()
    if re.search(r"pernoctar\s*\+\s*esmo", lower):
        return "bb"
    if re.search(r"\bpc\b|\bmp\s*\+\s*p[ií]cnic", lower):
        return "pc"
    if re.search(r"\bmp\b", lower):
        return "mp"
    for needle, code in _REGIME_HINTS:
        if needle in lower:
            return code
    if re.search(r"\b(nit|noche|night)\b", lower):
        return "overnight"
    return None


def _pick_doc_price(doc_prices: list[dict[str, Any]], question: str) -> float | None:
    if not doc_prices:
        return None
    regime = detect_regime(question)
    matched = [d for d in doc_prices if not regime or d.get("regime") == regime]
    for word in ("normal", "feec", "cec", "feder", "soci", "llic"):
        if word in question.lower():
            matched = [d for d in matched if word in d["membership"]]
    if re.search(r"\badults?\b", question, re.I):
        matched = [d for d in matched if not re.search("infantil|menor", d["label"] + d["membership"])]
    elif re.search(r"infantil|menor|\bnens?\b|niñ|child", question, re.I):
        matched = [d for d in matched if re.search("infantil|menor|nen|niñ|child", d["label"])]
    amounts = {float(d["price"]) for d in matched}
    return amounts.pop() if len(amounts) == 1 else None


def _pick_api_price(
    api_prices: list[dict[str, Any]],
    question: str,
) -> tuple[float | None, str]:
    if not api_prices:
        return None, "low"

    regime = detect_regime(question)
    q = question.lower()

    candidates = api_prices
    if regime:
        product_ids = {"bb": "75", "overnight": "79", "mp": "80", "pc": "81", "picnic": "28"}
        candidates = [
            p for p in candidates
            if (str(p["product_id"]) == product_ids[regime] if p.get("product_id")
                else _name_matches_regime(str(p["name"]), regime))
        ]
    if re.search(r"\badults?\b", q):
        candidates = [p for p in candidates if re.search(r"adult|general|tots", str(p["age_range"]), re.I)]
    elif re.search(r"infantil|menor|\bnens?\b|niñ|child", q):
        candidates = [p for p in candidates if re.search(r"infantil|menor|child|de \d+ a 1[0-3]", str(p["age_range"]), re.I)]
    for word in ("normal", "feec", "cec", "feder", "soci", "llic"):
        if word in q:
            candidates = [p for p in candidates if word in str(p["membership"]).lower()]
    if len(candidates) != 1:
        return None, "low"
    return float(candidates[0]["price"]), "high"


def child_catalog_price(payload: dict[str, Any], question: str, age: int) -> float | None:
    """Only use unambiguous numeric age bands from this site's public catalog."""
    candidates = []
    for row in flatten_product_prices(payload):
        label = str(row["age_range"]).lower()
        interval = re.search(r"\b(\d+)\s*(?:a|to|à|-)\s*(\d+)\b", label)
        under = re.search(r"(?:menors?|menores|under|moins)(?: de)?\s+(\d+)", label)
        if (interval and int(interval[1]) <= age <= int(interval[2])) or (under and age < int(under[1])):
            candidates.append(row)
    profile = re.sub(r"\badult[oes]*\b", "", question, flags=re.I)
    return _pick_api_price(candidates, profile)[0]


def _name_matches_regime(name: str, regime: str) -> bool:
    n = name.lower()
    if regime == "bb":
        return "esmorzar" in n or "breakfast" in n
    if regime == "mp":
        return "mitja" in n or "media" in n or "half" in n or "mp" == n.strip()
    if regime == "pc":
        return "completa" in n or "full" in n or "mp +" in n
    if regime == "overnight":
        return "dormir" in n or "pernoct" in n or "bed" in n
    if regime == "picnic":
        return "picnic" in n or "pícnic" in n
    return False


def _warning(status: str, channel: str) -> str:
    if channel == "crm":
        mapping = {
            "mismatch": "Mismatch PDF vs API — preval el document de tarifes; revisar mapeig.",
            "uncertain": "Mapeig ambigu membership/edat/temporada — no afirmar equivalència API.",
            "api_unavailable": "API products no disponible; resposta només amb document.",
            "doc_only": "Només preu documental (sense contrast API útil).",
        }
    else:
        mapping = {
            "mismatch": (
                "L'API no coincideix amb la tarifa oficial del document; preval el document."
            ),
            "uncertain": (
                "No puc confirmar el mateix import a l'API amb seguretat; "
                "prioritzo la tarifa del document."
            ),
            "api_unavailable": (
                "No he pogut contrastar el preu amb l'API ara mateix; "
                "em baso en el document de tarifes."
            ),
            "doc_only": "Preu segons el document de tarifes (sense contrast API).",
        }
    return mapping.get(status, "Cal revisar el preu amb el document oficial.")

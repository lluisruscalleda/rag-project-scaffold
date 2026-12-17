"""Build system / user prompts for customer vs CRM channels."""

from __future__ import annotations

from typing import Any

from app.rag.schemas import PriceCheck
from app.vectorstore import RetrievedChunk

_CONTACT = {
    "ca": "Si cal, contacteu amb Refusonline (telèfon / email del Centre d'Ajuda).",
    "es": "Si es necesario, contactad con Refusonline (teléfono / email del Centro de Ayuda).",
    "en": "If needed, contact Refusonline (phone / email from the Help Center).",
    "fr": "Si besoin, contactez Refusonline (téléphone / e-mail du Centre d'aide).",
}


def build_messages(
    *,
    question: str,
    locale: str,
    channel: str,
    chunks: list[RetrievedChunk],
    live_summary: str | None = None,
    price_check: PriceCheck | None = None,
) -> list[dict[str, str]]:
    system = _system_prompt(locale=locale, channel=channel)
    if live_summary:
        system += (
            "\n- El catàleg valida imports per persona de la primera nit. MP = mitja pensió; "
            "MP + pícnic = pensió completa. No confonguis tarifes d'adult i infant ni de diferents col·lectius."
            "\n- Sense tarifa documental inequívoca, no confirmis cap import. Demana el perfil o les dates que faltin."
            "\n- La sortida no és una nit. Només confirma places si totes les nits tenen prou llits lliures. "
            "Un dia restringit, sense dades o de contacte no és reservable en línia. No prometis reserves."
        )
    user = _user_prompt(
        question=question,
        locale=locale,
        channel=channel,
        chunks=chunks,
        live_summary=live_summary,
        price_check=price_check,
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _system_prompt(*, locale: str, channel: str) -> str:
    lang = {
        "ca": "Respon sempre en català.",
        "es": "Responde siempre en español.",
        "en": "Always answer in English.",
        "fr": "Réponds toujours en français.",
    }.get(locale, "Respon en català.")

    if channel == "crm":
        return (
            "Ets un assistent intern per agents CRM de Refusonline.\n"
            f"{lang}\n"
            "Regles:\n"
            "- Grounding: basa't NOMÉS en el context documental i dades live proporcionades.\n"
            "- Preus: el PDF de tarifes és la font autoritativa; l'API només valida.\n"
            "- Si price_check no és match, avisa explícitament (PDF vs API).\n"
            "- Disponibilitat: només de l'API; no inventis places.\n"
            "- No inventis reserves ni PII d'usuaris.\n"
            "- Estil: excerpts més complets, checklist operacional, cites de secció/doc_type.\n"
            "- Si falta evidència: digues-ho i proposa escalat.\n"
        )

    return (
        "Ets l'assistent del Centre d'Ajuda de Refusonline per clients.\n"
        f"{lang}\n"
        "Regles:\n"
        "- To curt i clar; cita rutes d'ajuda (/ajuda/...) quan surtin al context.\n"
        "- Grounding: només context documental + dades live; no inventis.\n"
        "- Preus: preval el document de tarifes; si hi ha avís de discrepància, digues-ho.\n"
        "- Places: només si hi ha dades live d'availability.\n"
        "- Sense dades internes ni PII.\n"
        "- Si no ho saps: digues-ho i ofereix handoff humà / contacte.\n"
        f"- Contacte: {_CONTACT.get(locale, _CONTACT['ca'])}\n"
    )


def _user_prompt(
    *,
    question: str,
    locale: str,
    channel: str,
    chunks: list[RetrievedChunk],
    live_summary: str | None,
    price_check: PriceCheck | None,
) -> str:
    parts: list[str] = [f"Pregunta ({locale}/{channel}): {question}", "", "### Context documental"]
    if not chunks:
        parts.append("(cap fragment recuperat)")
    else:
        for i, chunk in enumerate(chunks, 1):
            header = (
                f"[{i}] id={chunk.id} title={chunk.title} "
                f"doc_type={chunk.doc_type} section={chunk.section} route={chunk.route}"
            )
            parts.append(header)
            parts.append(chunk.content)
            parts.append("")

    if live_summary:
        parts.append("### Dades en viu (API)")
        parts.append(live_summary)
        parts.append("")

    if price_check and price_check.status is not None:
        parts.append("### Reconciliació de preus")
        parts.append(
            f"status={price_check.status} doc_price={price_check.doc_price} "
            f"api_price={price_check.api_price}"
        )
        if price_check.warning:
            parts.append(f"WARNING: {price_check.warning}")
        if price_check.detail and channel == "crm":
            parts.append(f"detail: {price_check.detail}")
        parts.append("Prioritza sempre el preu del document quan hi hagi un.")
        parts.append("")

    parts.append(
        "Redacta la resposta grounded. Si no hi ha evidència suficient, abstén-te i escala."
    )
    return "\n".join(parts)


def fallback_answer(
    *,
    question: str,
    locale: str,
    channel: str,
    chunks: list[RetrievedChunk],
    live_summary: str | None,
    price_check: PriceCheck | None,
) -> tuple[str, bool]:
    """Deterministic answer when LLM is unavailable (tests / offline)."""
    escalate = False
    lines: list[str] = []

    if price_check and price_check.doc_price is not None:
        lines.append(_price_line(locale, price_check.doc_price))
        if price_check.warning:
            lines.append(price_check.warning)
            if channel == "crm" and price_check.detail:
                lines.append(price_check.detail)
    elif price_check and price_check.status in ("uncertain",):
        lines.append(_no_price(locale))
        if price_check.warning:
            lines.append(price_check.warning)
        escalate = True

    if live_summary:
        lines.extend(line for line in live_summary.splitlines() if "disponib" in line.lower())

    # Pull short excerpts from chunks
    useful = [c for c in chunks if c.content.strip()]
    if useful:
        excerpt = useful[0].content.strip()
        if len(excerpt) > 500:
            excerpt = excerpt[:500].rstrip() + "…"
        lines.append(excerpt)
        route = useful[0].route
        if channel == "customer" and route:
            lines.append(f"Més info: {route}")
    elif not lines:
        lines.append(_abstain(locale))
        lines.append(_CONTACT.get(locale, _CONTACT["ca"]))
        escalate = True

    if channel == "crm" and useful:
        lines.append(
            "Checklist: verificar document (doc_type/section), contrast API si aplica, "
            "no modificar reserva des d'aquest canal."
        )

    # Keep question grounding mention for empty-ish answers
    _ = question
    return "\n\n".join(lines), escalate


def _price_line(locale: str, price: float) -> str:
    mapping = {
        "ca": f"Segons el document de tarifes, l'import és {price:.2f} €.",
        "es": f"Según el documento de tarifas, el importe es {price:.2f} €.",
        "en": f"According to the tariff document, the amount is {price:.2f} €.",
        "fr": f"Selon le document tarifaire, le montant est de {price:.2f} €.",
    }
    return mapping.get(locale, mapping["ca"])


def _no_price(locale: str) -> str:
    mapping = {
        "ca": "No puc afirmar un import concret amb l'evidència actual.",
        "es": "No puedo afirmar un importe concreto con la evidencia actual.",
        "en": "I cannot assert a concrete amount with the current evidence.",
        "fr": "Je ne peux pas affirmer un montant précis avec les éléments actuels.",
    }
    return mapping.get(locale, mapping["ca"])


def _abstain(locale: str) -> str:
    mapping = {
        "ca": "No ho tinc al corpus indexat ara mateix.",
        "es": "No lo tengo en el corpus indexado ahora mismo.",
        "en": "I don't have that in the indexed corpus right now.",
        "fr": "Je n'ai pas cette information dans le corpus indexé pour le moment.",
    }
    return mapping.get(locale, mapping["ca"])

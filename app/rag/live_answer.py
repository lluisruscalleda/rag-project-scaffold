"""Render verified stay data as Markdown without asking the LLM to repeat it."""

from __future__ import annotations

import re
from collections import Counter
from datetime import date
from typing import Any

from app.rag.price_reconcile import child_catalog_price, detect_regime
from app.rag.router import asks_availability
from app.rag.schemas import AskContext, AskRequest, LiveRef, PriceCheck, SourceRef
from app.tools.refusonline_api import night_status


_AGENCIES = {"refusonline": "Refusonline", "carrosdefoc": "Carros de Foc", "passaran": "Pass'Aran"}
_REGIMES = {
    "mp": ("Mitja pensió", "Media pensión", "Half board", "Demi-pension"),
    "pc": ("Pensió completa", "Pensión completa", "Full board", "Pension complète"),
    "bb": ("Dormir i esmorzar", "Alojamiento y desayuno", "Bed & breakfast", "Nuit et petit-déjeuner"),
    "overnight": ("Pernocta", "Pernocta", "Overnight stay", "Nuitée"),
    "picnic": ("Pícnic", "Pícnic", "Picnic", "Pique-nique"),
}
_STATUS = {
    "closed": ("🔴 Tancat", "🔴 Cerrado", "🔴 Closed", "🔴 Fermé"),
    "full": ("🔴 Places insuficients", "🔴 Plazas insuficientes", "🔴 Not enough beds", "🔴 Places insuffisantes"),
    "restricted": ("🟠 Accés restringit", "🟠 Acceso restringido", "🟠 Restricted", "🟠 Accès restreint"),
    "contact": ("🟠 Cal contactar amb el refugi", "🟠 Contacta con el refugio", "🟠 Contact the hut", "🟠 Contacter le refuge"),
    "not_guarded": ("🟠 No guardat", "🟠 No guardado", "🟠 Unstaffed", "🟠 Non gardé"),
    "middle": ("🟠 Disponibilitat parcial", "🟠 Disponibilidad parcial", "🟠 Partly available", "🟠 Disponibilité partielle"),
    "unknown": ("⚪ Sense confirmar", "⚪ Sin confirmar", "⚪ Unconfirmed", "⚪ Non confirmé"),
}


def _day(value: str) -> str:
    return date.fromisoformat(value).strftime("%d/%m/%Y")


class StaySummary:
    def __init__(self, request: AskRequest, ctx: AskContext, live: LiveRef | None):
        self.ctx = ctx
        self.question = request.question
        self.locale = request.locale
        self.lang = ("ca", "es", "en", "fr").index(request.locale)
        self.guests = ctx.guests or 1
        raw = live.raw if live and live.raw else {}
        self.products = raw.get("products") or {}
        self.availability = raw.get("availability")
        self.sites = (self.availability or {}).get("items", [])
        self.has_products = bool(live and (live.type == "products" or raw.get("products") is not None))
        self.has_dates = bool(ctx.date_from and ctx.date_to)

    def t(self, ca: str, es: str, en: str, fr: str) -> str:
        return (ca, es, en, fr)[self.lang]

    def sources(self) -> list[SourceRef]:
        sources = []
        if self.has_products:
            sources.append(SourceRef(id="refusonline:products", doc_type="api", title=self.t(
                "API de productes", "API de productos", "Products API", "API des produits"
            ) + " · Refusonline"))
        if self.availability is not None:
            sources.append(SourceRef(id="refusonline:availability", doc_type="api", title=self.t(
                "API de disponibilitat", "API de disponibilidad", "Availability API", "API des disponibilités"
            ) + " · Refusonline"))
        return sources

    def _site_name(self, site: dict[str, Any]) -> str:
        slug = site.get("slug") or self.ctx.refuge_slug or ""
        name = site.get("name") or slug.replace("-", " ").title()
        if not name or re.match(r"^(refugi|refugio|refuge|hostal|hotel|alberg)\b", name, re.I):
            return name
        return self.t(f"Refugi {name}", f"Refugio {name}", f"{name} hut", f"Refuge {name}")

    def _header(self) -> str:
        ctx = self.ctx
        agency = _AGENCIES.get(ctx.agency, ctx.agency or "")
        title = agency
        if ctx.alternatives:
            title = self.t("Refugis alternatius", "Refugios alternativos", "Alternative huts", "Refuges alternatifs") + f" — {agency}"
        elif ctx.refuge_slug:
            site = self.sites[0]["site"] if self.sites else {}
            title = " — ".join(filter(None, (self._site_name(site), agency)))
        parts = [f"**{title}**"] if title else []
        if ctx.date_from and ctx.date_to:
            nights = (date.fromisoformat(ctx.date_to) - date.fromisoformat(ctx.date_from)).days
            unit = self.t("nit", "noche", "night", "nuit") if nights == 1 else self.t("nits", "noches", "nights", "nuits")
            people = self.t("persona", "persona", "guest", "personne") if self.guests == 1 else self.t("persones", "personas", "guests", "personnes")
            if re.search(r"\badult[oes]*\b", self.question, re.I) and not re.search(
                r"infantil|menor|\bnen|niñ|child|enfant", self.question, re.I
            ):
                people = self.t("adult", "adulto", "adult", "adulte") if self.guests == 1 else self.t(
                    "adults", "adultos", "adults", "adultes"
                )
            party = f"{self.guests} {people}"
            if ctx.children_ages:
                adults = self.guests - len(ctx.children_ages)
                adult = self.t("adult", "adulto", "adult", "adulte") if adults == 1 else self.t("adults", "adultos", "adults", "adultes")
                child = self.t("infant", "niño", "child", "enfant") if len(ctx.children_ages) == 1 else self.t("infants", "niños", "children", "enfants")
                ages = ", ".join(map(str, ctx.children_ages))
                party = f"{adults} {adult} + {len(ctx.children_ages)} {child} ({ages} {self.t('anys', 'años', 'years', 'ans')})"
            parts.append(f"📅 {_day(ctx.date_from)} → {_day(ctx.date_to)} · {nights} {unit} · {party}")
        return "\n\n".join(parts)

    def _calendar(self) -> str:
        heading = self.t("Disponibilitat", "Disponibilidad", "Availability", "Disponibilité")
        lines = [f"**{heading}**"]
        if not self.has_dates:
            lines.append(self.t("Quines són les dates d’entrada i sortida?", "¿Cuáles son las fechas de entrada y salida?",
                                "What are your arrival and departure dates?", "Quelles sont vos dates d’arrivée et de départ ?"))
        elif self.availability and "places" in self.availability:
            lines.append(f"{self.availability['places']} " + self.t("places", "plazas", "beds", "places"))
        elif self.ctx.alternatives and self.availability is not None and not self.sites:
            lines.append(self.t(
                "No hi ha altres refugis amb prou llits confirmats per a totes les nits.",
                "No hay otros refugios con suficientes camas confirmadas para todas las noches.",
                "No other huts have enough confirmed beds for every night.",
                "Aucun autre refuge n’a assez de lits confirmés pour toutes les nuits.",
            ))
        elif not self.sites:
            lines.append(self.t("No he pogut confirmar les places.", "No he podido confirmar las plazas.",
                                "I couldn't confirm availability.", "Je n’ai pas pu confirmer les places."))
        for item in self.sites:
            if not self.ctx.refuge_slug or self.ctx.alternatives:
                lines.append(f"\n**{self._site_name(item['site'])}**")
            blocked = False
            for day in item["dates"]:
                status, free = night_status(day)
                if free is not None and free < self.guests:
                    status = "full"
                if status == "open":
                    beds = self.t("llit lliure", "cama libre", "bed available", "lit libre") if free == 1 else self.t(
                        "llits lliures", "camas libres", "beds available", "lits libres"
                    )
                    label = f"🟢 {free} {beds}"
                else:
                    label = _STATUS.get(status, _STATUS["unknown"])[self.lang]
                blocked |= status in ("closed", "full", "restricted")
                lines.append(f"- {_day(day['date'])}: {label}")
            if blocked and self.ctx.refuge_slug and not self.ctx.alternatives:
                lines.append("\n" + self.t(
                    "Segons el calendari actual, no es pot reservar tota l’estada en línia.",
                    "Según el calendario actual, no se puede reservar toda la estancia en línea.",
                    "The full stay cannot currently be booked online.",
                    "Le séjour complet ne peut pas être réservé en ligne pour le moment.",
                ))
        return "\n".join(lines)

    def price_warning(self, check: PriceCheck) -> str | None:
        if not self.ctx.refuge_slug:
            return None
        if check.api_price is not None and check.doc_price is None:
            year = (self.ctx.date_from or date.today().isoformat())[:4]
            return self.t(
                f"Preu orientatiu: no l’he pogut confirmar amb el PDF de tarifes de {year}.",
                f"Precio orientativo: no he podido confirmarlo con el PDF de tarifas de {year}.",
                f"Indicative price: not verified against the {year} tariff PDF.",
                f"Prix indicatif : non confirmé par le PDF des tarifs de {year}.",
            )
        if check.status == "mismatch":
            return self.t("Els imports no coincideixen. Preval la tarifa del PDF.",
                          "Los importes no coinciden. Prevalece la tarifa del PDF.",
                          "The prices differ. The PDF rate takes precedence.",
                          "Les prix diffèrent. Le tarif du PDF prévaut.")
        if check.doc_price is not None and check.status != "match":
            return self.t("No he pogut verificar aquesta tarifa al catàleg.",
                          "No he podido verificar esta tarifa en el catálogo.",
                          "I couldn't verify this rate in the catalog.",
                          "Je n’ai pas pu vérifier ce tarif dans le catalogue.")
        return None

    def _price(self, check: PriceCheck) -> str:
        regime = detect_regime(self.question)
        heading = _REGIMES[regime][self.lang] if regime else self.t("Preu", "Precio", "Price", "Prix")
        if self.ctx.children_ages:
            heading += " · " + self.t("Adults", "Adultos", "Adults", "Adultes")
        lines = [f"**{heading}**"]
        if not self.ctx.refuge_slug:
            lines.append(self.t("De quin refugi vols saber el preu?", "¿De qué refugio quieres saber el precio?",
                                "Which hut would you like a price for?", "Pour quel refuge souhaitez-vous le prix ?"))
        elif check.doc_price is None and check.api_price is None:
            if not self.has_products:
                lines.append(self.t("No he pogut confirmar el preu.", "No he podido confirmar el precio.",
                                    "I couldn't confirm the price.", "Je n’ai pas pu confirmer le prix."))
            else:
                lines.append(self.t("No hi ha una tarifa única. Quin règim, edats i col·lectiu vols consultar?",
                                    "No hay una tarifa única. ¿Qué régimen, edades y colectivo quieres consultar?",
                                    "There is no unique rate. Which meal plan, ages and membership apply?",
                                    "Aucun tarif unique. Quels régime, âges et catégorie s’appliquent ?"))
        else:
            unit = self.t("per persona i nit", "por persona y noche", "per person per night", "par personne et par nuit")
            if regime == "picnic":
                unit = self.t("per pícnic", "por pícnic", "per picnic", "par pique-nique")
            prices = []
            if check.doc_price is not None and check.status != "match":
                prices.append((self.t("Tarifa del PDF", "Tarifa del PDF", "PDF rate", "Tarif du PDF"), check.doc_price))
            if check.api_price is not None:
                prices.append((self.t("Preu de catàleg", "Precio de catálogo", "Catalog price", "Prix du catalogue"), check.api_price))
            for label, amount in prices:
                number = f"{amount:.2f}"
                if self.locale != "en":
                    number = number.replace(".", ",")
                lines.append(f"- {label}: **{number} €** {unit}")
            if check.api_price is not None and regime != "picnic":
                first = _day(self.ctx.date_from or date.today().isoformat())
                lines.append("- " + self.t(f"Nit consultada: {first}", f"Noche consultada: {first}",
                                           f"Night checked: {first}", f"Nuit consultée : {first}"))
            if check.warning:
                lines.append(f"\n⚠️ {check.warning}")
        if self.ctx.children_ages and self.ctx.refuge_slug:
            lines.append("\n**" + self.t("Infants · catàleg orientatiu", "Niños · catálogo orientativo",
                                         "Children · indicative rates", "Enfants · tarifs indicatifs") + "**")
            for age, count in sorted(Counter(self.ctx.children_ages).items()):
                price = child_catalog_price(self.products, self.question, age)
                rate = self.t("Tarifa sense confirmar", "Tarifa sin confirmar", "Rate unconfirmed", "Tarif non confirmé")
                if price is not None:
                    amount = f"{price:.2f}" if self.locale == "en" else f"{price:.2f}".replace(".", ",")
                    rate = f"**{amount} €** " + self.t("per infant, primera nit", "por niño, primera noche",
                                                       "per child, first night", "par enfant, première nuit")
                lines.append(f"- {count} × {age} {self.t('anys', 'años', 'years', 'ans')}: {rate}")
        return "\n".join(lines)

    def render(self, check: PriceCheck | None) -> str:
        if check and not self.ctx.refuge_slug and not self.has_dates and asks_availability(self.question):
            return self.t(
                "A quin **refugi** voleu anar? Indica’m les **dates d’entrada i sortida** i **quantes persones** sou.",
                "¿A qué **refugio** queréis ir? Indicad las **fechas de entrada y salida** y **cuántas personas** sois.",
                "Which **hut** would you like? Please include **arrival and departure dates** and the **number of guests**.",
                "Quel **refuge** souhaitez-vous ? Indiquez les **dates d’arrivée et de départ** et le **nombre de personnes**.",
            )
        parts = [self._header()]
        if self.has_dates or asks_availability(self.question):
            parts.append(self._calendar())
        if check:
            parts.append(self._price(check))
        return "\n\n".join(filter(None, parts))

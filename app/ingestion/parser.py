"""Parse raw files into text + metadata."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from pypdf import PdfReader


def infer_doc_type(path: Path, hint: str | None = None) -> str:
    if hint:
        return hint
    name = path.name.lower()
    if "privac" in name:
        return "privacy"
    if "term" in name or "condic" in name or "legal" in name:
        return "terms"
    if "tarif" in name or "preu" in name or "carros" in name:
        return "tariff"
    if path.suffix.lower() == ".json" or "help" in name:
        return "help"
    return "unknown"


def infer_agency(path: Path, text: str = "") -> str | None:
    blob = f"{path.name} {text[:2000]}".lower()
    if "passaran" in blob or "pass'aran" in blob:
        return "passaran"
    if "carros" in blob:
        return "carros"
    if "refus" in blob or "refugi" in blob:
        return "refusonline"
    return None


def infer_year(text: str, path: Path | None = None) -> int | None:
    candidates = re.findall(r"20[2-3]\d", f"{path.name if path else ''} {text[:3000]}")
    return int(candidates[0]) if candidates else None


def refuge_mentions(text: str) -> dict[str, str]:
    """Recognised names and their canonical slugs, including spelling variants."""
    known = {
        "ventosa i calvell": "ventosa",
        "ernest mallafré": "ernest-mallafre",
        "ernest mallafre": "ernest-mallafre",
        "gerdar": "gerdar",
        "ventosa": "ventosa",
        "amitges": "amitges",
        "colomers": "colomers",
        "restanca": "restanca",
        "colomina": "colomina",
        "mallafre": "ernest-mallafre",
        "mallafré": "ernest-mallafre",
        "jm blanc": "jm-blanc",
        "comes de rubió": "comes-de-rubio",
        "comes de rubio": "comes-de-rubio",
        "montgarri": "montgarri",
        "artiga de lin": "artiga-de-lin",
        "aran hostel": "aran-hostel",
        "era honeria": "era-honeria",
        "conangles": "conangles",
        "saboredo": "saboredo",
        "estany llong": "estany-llong",
        "pla de la font": "pla-de-la-font",
        "estagnous": "estagnous",
        "valier": "valier",
        "eylie": "eylie",
        "araing": "araing",
        "araïng": "araing",
    }
    lower = text.lower().replace("-", " ")
    return {needle: slug for needle, slug in known.items() if needle in lower}


def extract_refuge_hints(text: str) -> list[str]:
    """Best-effort refuge names/slugs mentioned in tariff text."""
    return list(dict.fromkeys(refuge_mentions(text).values()))


def parse_pdf(path: Path) -> tuple[str, dict[str, Any]]:
    reader = PdfReader(str(path))
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    text = "\n\n".join(pages).strip()
    doc_type = infer_doc_type(path)
    meta: dict[str, Any] = {
        "doc_type": doc_type,
        "agency": infer_agency(path, text),
        "year": infer_year(text, path),
        "refuge": extract_refuge_hints(text) or None,
        "source": str(path),
        "title": path.stem.replace("_", " ").replace("-", " ").title(),
        "page_count": len(reader.pages),
    }
    return text, meta


def parse_help_json(path: Path) -> list[dict[str, Any]]:
    """
    Flatten help.json into article-like records.

    Accepted shapes:
    - list of {title, body/content, section, route, locale?}
    - dict keyed by locale -> list/dict of articles
    - dict with locales ca/es/en/fr as keys
    """
    raw = json.loads(path.read_text(encoding="utf-8"))
    locale_from_name = _locale_from_filename(path)
    articles: list[dict[str, Any]] = []

    if isinstance(raw, list):
        for item in raw:
            articles.append(_normalize_help_item(item, locale_from_name, path))
        return articles

    if isinstance(raw, dict):
        locale_keys = {"ca", "es", "en", "fr"}
        if locale_keys & set(raw.keys()):
            for loc, payload in raw.items():
                if loc not in locale_keys:
                    continue
                articles.extend(_flatten_help_payload(payload, loc, path))
            return articles
        # Single-locale object with sections
        articles.extend(_flatten_help_payload(raw, locale_from_name or "ca", path))
        return articles

    raise ValueError(f"Unsupported help.json shape: {path}")


def _locale_from_filename(path: Path) -> str | None:
    stem = path.stem.lower()
    for loc in ("ca", "es", "en", "fr"):
        if stem.endswith(f".{loc}") or stem.endswith(f"_{loc}") or stem == f"help.{loc}":
            return loc
        if f".{loc}." in path.name.lower():
            return loc
    m = re.search(r"(?:^|[._-])(ca|es|en|fr)(?:[._-]|$)", stem)
    return m.group(1) if m else None


def _flatten_help_payload(
    payload: Any, locale: str, path: Path
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if isinstance(payload, list):
        for item in payload:
            out.append(_normalize_help_item(item, locale, path))
        return out
    if isinstance(payload, dict):
        # section -> articles or nested content
        for key, value in payload.items():
            if isinstance(value, list):
                for item in value:
                    article = _normalize_help_item(item, locale, path)
                    article["meta"]["section"] = article["meta"].get("section") or key
                    out.append(article)
            elif isinstance(value, dict):
                article = _normalize_help_item(
                    {"title": value.get("title", key), **value}, locale, path
                )
                article["meta"]["section"] = article["meta"].get("section") or key
                out.append(article)
            elif isinstance(value, str):
                out.append(
                    _normalize_help_item(
                        {"title": key, "body": value, "section": key},
                        locale,
                        path,
                    )
                )
    return out


def _normalize_help_item(
    item: dict[str, Any], locale: str | None, path: Path
) -> dict[str, Any]:
    title = str(item.get("title") or item.get("name") or "Help")
    body = str(
        item.get("body")
        or item.get("content")
        or item.get("text")
        or item.get("html")
        or ""
    )
    section = item.get("section") or item.get("category")
    route = item.get("route") or item.get("path") or item.get("slug")
    loc = item.get("locale") or locale or "ca"
    return {
        "text": f"{title}\n\n{body}".strip(),
        "meta": {
            "doc_type": "help",
            "locale": loc,
            "section": section,
            "route": route,
            "title": title,
            "source": str(path),
            "agency": "refusonline",
        },
    }


def parse_text_file(path: Path) -> tuple[str, dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    return text, {
        "doc_type": infer_doc_type(path),
        "agency": infer_agency(path, text),
        "year": infer_year(text, path),
        "title": path.stem,
        "source": str(path),
    }

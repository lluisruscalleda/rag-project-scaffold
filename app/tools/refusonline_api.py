"""Read-only HTTP client for Refusonline public catalog / availability."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import httpx

from app.config import get_settings


class RefusonlineAPIError(RuntimeError):
    pass


class RefusonlineClient:
    def __init__(
        self,
        *,
        base_url: str | None = None,
        timeout: float | None = None,
        api_key: str | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        settings = get_settings()
        self.base_url = (base_url or settings.refusonline_api_base_url).rstrip("/")
        self.timeout = timeout or settings.refusonline_api_timeout_seconds
        self.api_key = (
            api_key if api_key is not None else settings.refusonline_api_key
        ).strip()
        self._client = client
        self._owns_client = client is None

    def _http(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(
                base_url=self.base_url,
                timeout=self.timeout,
            )
        return self._client

    def close(self) -> None:
        if self._owns_client and self._client is not None:
            self._client.close()
            self._client = None

    def get_channels(self) -> dict[str, Any]:
        payload = self._get("/sites/channels")
        rows = payload.get("items")
        if not isinstance(rows, list) or not all(
            isinstance(row, dict) and {"central_id", "route_id", "agency"} <= row.keys()
            for row in rows
        ):
            raise RefusonlineAPIError("Invalid channel directory")
        return payload

    def get_products(
        self,
        refuge_slug: str,
        *,
        date_from: str | None = None,
        date_to: str | None = None,
        lang: str = "ca",
        channel: dict[str, str | int] | None = None,
    ) -> dict[str, Any]:
        start = date.fromisoformat(date_from) if date_from else date.today()
        params = {
            **(channel or {}),
            "from": start.isoformat(),
            "to": date_to or (start + timedelta(days=1)).isoformat(),
            "lang": lang,
        }
        return self._get(f"/sites/{refuge_slug}/products", params)

    def get_availability(
        self,
        *,
        refuge_slug: str | None = None,
        date_from: str,
        date_to: str,
        guests: int | None = None,
        lang: str = "ca",
        channel: dict[str, str | int] | None = None,
    ) -> dict[str, Any]:
        params = {
            **(channel or {}),
            "from": date_from, "to": date_to, "guests": guests or 1, "lang": lang,
        }
        if refuge_slug:
            path = f"/sites/{refuge_slug}/availability"
        else:
            path = "/sites/availability"
        payload = self._get(path, params=params)
        if type(payload.get("places")) is int:
            return payload
        items = payload.get("items")
        if not isinstance(items, list):
            raise RefusonlineAPIError("Invalid availability")
        start, end = date.fromisoformat(date_from), date.fromisoformat(date_to)
        expected = [(start + timedelta(days=n)).isoformat() for n in range((end - start).days)]
        for item in items:
            if not isinstance(item, dict) or not isinstance(item.get("site"), dict):
                raise RefusonlineAPIError("Invalid site")
            days = item.get("dates")
            if not isinstance(days, list) or len(days) != len(expected) or any(
                not isinstance(day, dict) or day.get("date") != night
                for day, night in zip(days, expected)
            ):
                raise RefusonlineAPIError("Incomplete stay")
        return payload

    def _get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if not self.api_key:
            raise RefusonlineAPIError("Live API disabled")
        try:
            response = self._http().get(
                path, params=params,
                headers={"REFUSONLINE-API-KEY": self.api_key, "Accept": "application/json"},
                follow_redirects=False,
            )
            response.raise_for_status()
            data = response.json()
            if isinstance(data, list):
                return {"items": data}
            if isinstance(data, dict) and not ("error" in data or "errors" in data):
                return data
            raise RefusonlineAPIError("Invalid API response")
        except httpx.HTTPStatusError as exc:
            raise RefusonlineAPIError(f"HTTP {exc.response.status_code}") from exc
        except (httpx.HTTPError, ValueError) as exc:
            raise RefusonlineAPIError("API unavailable or invalid JSON") from exc


def summarize_products(payload: dict[str, Any], *, refuge: str) -> str:
    items = flatten_product_prices(payload)
    if not items:
        return f"Sense productes publicats per a {refuge}."
    lines = [f"Productes de {refuge} (només primera nit, per persona):"]
    for item in items:
        lines.append(
            f"- {item['name']} ({item['membership']}, {item['age_range']}): {item['price']:.2f} €"
        )
    return "\n".join(lines)


def night_status(day: dict[str, Any]) -> tuple[str, int | None]:
    """Capacity only describes online beds on an active, unrestricted open night."""
    if day.get("restricted"):
        return "restricted", None
    status = day.get("status")
    if status != "open":
        return status or "unknown", None
    if not day.get("active") or not all(str(day.get(k)).isdigit() for k in ("total", "current")):
        return "unknown", None
    return "open", max(0, int(day["total"]) - int(day["current"]))


def available_alternatives(
    payload: dict[str, Any], *, exclude: str | None, guests: int,
) -> dict[str, Any]:
    return {"items": [
        site for site in payload.get("items", [])
        if site["site"].get("slug") and site["site"]["slug"] != exclude
        and site["dates"] and all((night_status(day)[1] or 0) >= guests for day in site["dates"])
    ]}


def summarize_availability(payload: dict[str, Any], *, refuge: str | None) -> str:
    if type(payload.get("places")) is int:
        return f"Disponibilitat {refuge or ''}: {payload['places']} places."
    labels = {
        "open": "obert", "full": "places insuficients", "closed": "tancat",
        "restricted": "restringit", "contact": "cal contactar amb el refugi",
        "not_guarded": "no guardat", "middle": "disponibilitat parcial",
    }
    lines = []
    for item in payload.get("items", []):
        site = item.get("site") or {}
        name = site.get("slug") or site.get("name") or refuge
        nights = []
        for day in item.get("dates", []):
            status, free = night_status(day)
            label = labels.get(status, "sense confirmar")
            if free is not None:
                label = f"{free} llits lliures"
            nights.append(f"{day['date']}: {label}")
        if nights:
            lines.append(f"Disponibilitat {name}: " + "; ".join(nights))
    return "\n".join(lines) or "Disponibilitat sense confirmar."


def _product_items(payload: dict[str, Any]) -> list[dict[str, Any]]:
    for key in ("items", "products", "data"):
        value = payload.get(key)
        if isinstance(value, list):
            return [v for v in value if isinstance(v, dict)]
    # The public catalog is keyed by membership → age range → product rows.
    rows = []
    for membership, groups in payload.items():
        if not isinstance(groups, dict):
            continue
        for age, products in groups.items():
            if isinstance(products, list):
                rows.extend(
                    {"membership": membership, "age_range": age, **p}
                    for p in products if isinstance(p, dict)
                )
    return rows


def _extract_price(item: dict[str, Any]) -> float | None:
    for key in ("price", "preu", "amount", "import"):
        if key in item and item[key] is not None:
            try:
                return float(item[key])
            except (TypeError, ValueError):
                continue
    return None


def flatten_product_prices(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalize products to {name, price, membership, age_range, product_id}."""
    out: list[dict[str, Any]] = []
    for item in _product_items(payload):
        price = _extract_price(item)
        if price is None:
            continue
        out.append(
            {
                "name": item.get("name")
                or item.get("nombre")
                or item.get("product")
                or "",
                "price": price,
                "membership": item.get("membershipName") or item.get("membership") or item.get("membership_name"),
                "age_range": item.get("ageRangeName") or item.get("age_range") or item.get("age_range_name"),
                "product_id": item.get("product_id") or item.get("id"),
                "raw": item,
            }
        )
    return out

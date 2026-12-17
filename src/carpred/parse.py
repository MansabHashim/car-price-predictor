"""Parse a PakWheels used-car *search results* page into structured listings.

Each listing on a search page is rendered in an ``li.classified-listing`` card
that carries everything we need without visiting the detail page:

* ``data-price``        -> exact asking price in PKR (integer)
* ``data-ad-id``        -> PakWheels ad id
* ``data-ga4-event``    -> JSON with make / model / variant / city
* ``ul.search-vehicle-info``   -> city
* ``ul.search-vehicle-info-2`` -> year, mileage, fuel, engine cc, transmission
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any, Iterable

from selectolax.lexbor import LexborHTMLParser

BASE = "https://www.pakwheels.com"

_FUELS = ["Petrol & CNG", "Petrol & LPG", "Hybrid", "Petrol", "Diesel", "Electric", "CNG", "LPG"]
_TRANSMISSIONS = ["Automatic", "Manual"]

_AD_ID_FROM_SLUG = re.compile(r"-(\d{6,})$")
_YEAR_RE = re.compile(r"\b(19[89]\d|20[0-3]\d)\b")
_KM_RE = re.compile(r"([\d,]+)\s*km", re.I)
_CC_RE = re.compile(r"([\d,]+)\s*cc", re.I)


def _clean(text: str | None) -> str | None:
    if text is None:
        return None
    text = re.sub(r"\s+", " ", text).strip()
    return text or None


def _to_int(text: str | None) -> int | None:
    if not text:
        return None
    digits = re.sub(r"[^\d]", "", text)
    return int(digits) if digits else None


def _parse_price(card) -> int | None:
    """Exact numeric price. ``data-price`` is primary; text is the fallback."""
    for el in card.css("[data-price]"):
        v = _to_int(el.attributes.get("data-price"))
        if v:
            return v
    # Fallback: "PKR 77 lacs" / "PKR 7,700,000"
    el = card.css_first(".price-details") or card.css_first(".generic-white")
    if el:
        t = el.text(strip=True).lower()
        num = _to_int(t)
        if num:
            if "lac" in t:
                return num * 100_000
            if "crore" in t:
                return num * 10_000_000
            return num
    return None


def _parse_ga4(card) -> dict[str, Any]:
    el = card.css_first("[data-ga4-event]")
    if not el:
        return {}
    raw = el.attributes.get("data-ga4-event") or ""
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return {}


def _make_model_from_slug(url: str) -> tuple[str | None, str | None, int | None, str | None]:
    """Fallback extraction of (make, model, year, city) from the URL slug.

    Example slug: ``/used-cars/honda-city-2014-for-sale-in-islamabad-12036156``
    """
    slug = url.rstrip("/").split("/")[-1]
    ad_id = _AD_ID_FROM_SLUG.search(slug)
    if ad_id:
        slug = slug[: ad_id.start()]
    city = None
    if "-for-sale-in-" in slug:
        slug, city = slug.split("-for-sale-in-", 1)
    year_m = _YEAR_RE.search(slug)
    year = int(year_m.group(1)) if year_m else None
    if year_m:
        slug = slug[: year_m.start()]
    parts = slug.split("-")
    make = parts[0] if parts else None
    model = "-".join(parts[1:]) if len(parts) > 1 else None
    city = city.replace("-", " ").title() if city else None
    return make, model, year, city


def parse_listing_card(card) -> dict[str, Any] | None:
    a = card.css_first("a.ad-detail-path")
    if a is None:
        return None
    href = a.attributes.get("href") or ""
    url = href if href.startswith("http") else BASE + href

    slug_make, slug_model, slug_year, slug_city = _make_model_from_slug(href)

    price = _parse_price(card)
    ga4 = _parse_ga4(card)

    make = ga4.get("item_category2") or slug_make
    model = ga4.get("item_category3") or slug_model
    variant = ga4.get("item_category4")

    # Ad id: prefer the structured attribute; fall back to the slug tail.
    ad_id = None
    for el in card.css("[data-ad-id]"):
        ad_id = _to_int(el.attributes.get("data-ad-id"))
        if ad_id:
            break
    if not ad_id:
        m = _AD_ID_FROM_SLUG.search(href.rstrip("/"))
        ad_id = int(m.group(1)) if m else None

    # Vehicle info lists.
    info = [_clean(li.text()) for li in card.css("ul.search-vehicle-info > li")]
    specs = [_clean(li.text()) for li in card.css("ul.search-vehicle-info-2 > li")]
    info = [x for x in info if x]
    specs = [x for x in specs if x]

    city = ga4.get("city") or (info[0] if info else None) or slug_city

    year = mileage_km = engine_cc = None
    fuel = transmission = None
    for token in specs:
        t_low = token.lower()
        if year is None and (m := _YEAR_RE.fullmatch(token.strip())):
            year = int(m.group(1))
        elif mileage_km is None and (m := _KM_RE.search(token)):
            mileage_km = _to_int(m.group(1))
        elif engine_cc is None and (m := _CC_RE.search(token)):
            engine_cc = _to_int(m.group(1))
        elif fuel is None and any(f.lower() == t_low for f in _FUELS):
            fuel = token
        elif transmission is None and any(t.lower() == t_low for t in _TRANSMISSIONS):
            transmission = token
    if year is None:
        year = slug_year
    # Anything unrecognised but present (e.g. additional spec tokens)
    extras = [
        t for t in specs
        if not (_YEAR_RE.fullmatch(t) or _KM_RE.search(t) or _CC_RE.search(t)
                or t.lower() in {f.lower() for f in _FUELS}
                or t.lower() in {x.lower() for x in _TRANSMISSIONS})
    ]

    return {
        "ad_id": ad_id,
        "url": url,
        "title": _clean(a.text()),
        "make": _clean(make),
        "model": _clean(model),
        "variant": _clean(variant),
        "city": _clean(city),
        "year": year,
        "mileage_km": mileage_km,
        "fuel": _clean(fuel),
        "engine_cc": engine_cc,
        "transmission": _clean(transmission),
        "price": price,
        "featured": card.css_first(".featured-ribbon") is not None,
        "spec_extras": "|".join(extras) if extras else None,
        "raw_specs": " | ".join(specs),
    }


def parse_search_page(html: str) -> list[dict[str, Any]]:
    """Return all listings found on one search-results page."""
    tree = LexborHTMLParser(html)
    cards = tree.css("li.classified-listing")
    out: list[dict[str, Any]] = []
    seen: set[int] = set()
    for card in cards:
        rec = parse_listing_card(card)
        if not rec or not rec.get("ad_id"):
            continue
        if rec["ad_id"] in seen:
            continue
        seen.add(rec["ad_id"])
        out.append(rec)
    return out


def parse_many(pages: Iterable[str]) -> list[dict[str, Any]]:
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows: list[dict[str, Any]] = []
    for html in pages:
        for rec in parse_search_page(html):
            rec["scraped_at"] = now
            rows.append(rec)
    return rows

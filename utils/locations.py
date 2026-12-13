"""
utils/locations.py - countries Adzuna serves, and their default currency.

Adzuna's search URL is country-scoped: /v1/api/jobs/{country}/search/{page}.
So before searching we must map a location to one of these codes.
(The list will be re-confirmed with a live call in task T04.)
"""

from __future__ import annotations

# code -> (country name, default currency)
SUPPORTED_COUNTRIES: dict[str, tuple[str, str]] = {
    "at": ("Austria", "EUR"),
    "au": ("Australia", "AUD"),
    "be": ("Belgium", "EUR"),
    "br": ("Brazil", "BRL"),
    "ca": ("Canada", "CAD"),
    "ch": ("Switzerland", "CHF"),
    "de": ("Germany", "EUR"),
    "es": ("Spain", "EUR"),
    "fr": ("France", "EUR"),
    "gb": ("United Kingdom", "GBP"),
    "in": ("India", "INR"),
    "it": ("Italy", "EUR"),
    "mx": ("Mexico", "MXN"),
    "nl": ("Netherlands", "EUR"),
    "nz": ("New Zealand", "NZD"),
    "pl": ("Poland", "PLN"),
    "sg": ("Singapore", "SGD"),
    "us": ("United States", "USD"),
    "za": ("South Africa", "ZAR"),
}

# Common aliases people type that are not ISO codes
_ALIASES = {"uk": "gb", "usa": "us", "america": "us", "england": "gb", "britain": "gb"}


def normalize_country_code(code: str | None) -> str | None:
    """Return a supported lowercase country code, or None if unsupported/unknown."""
    if not code:
        return None
    c = code.strip().lower()
    c = _ALIASES.get(c, c)
    return c if c in SUPPORTED_COUNTRIES else None


def default_currency(country_code: str | None) -> str | None:
    if country_code and country_code in SUPPORTED_COUNTRIES:
        return SUPPORTED_COUNTRIES[country_code][1]
    return None


def country_name(country_code: str | None) -> str | None:
    if country_code and country_code in SUPPORTED_COUNTRIES:
        return SUPPORTED_COUNTRIES[country_code][0]
    return None


def supported_countries_text() -> str:
    """Compact list for prompts, e.g. 'in=India, us=United States, ...'."""
    return ", ".join(f"{code}={name}" for code, (name, _) in SUPPORTED_COUNTRIES.items())

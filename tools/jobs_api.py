"""
tools/jobs_api.py - Adzuna Jobs API client + the LangChain tool the model calls.

Layers (each testable on its own):
  1. AdzunaClient._request   : one HTTP GET with timeout, retries + backoff
  2. AdzunaClient.search     : pagination + normalisation for ONE title
  3. normalize_posting       : raw Adzuna JSON -> our flat posting dict
  4. search_jobs (@tool)     : what Gemini sees and calls

Facts from Adzuna's docs (developer.adzuna.com):
  - URL: https://api.adzuna.com/v1/api/jobs/{country}/search/{page}
  - Auth: app_id + app_key as query parameters
  - results[] fields: id, title, description (snippet only), created, redirect_url,
    company.display_name, location.display_name/area, salary_min, salary_max,
    salary_is_predicted, contract_type, contract_time, category.label/tag
  - The response has NO currency and NO pay-period field. Currency is taken from the
    country (documented assumption); the period is left as None for the salary step.

Run `python -m tools.jobs_api "data analyst" Bangalore in` to see real field names.
"""

from __future__ import annotations

import html
import json
import logging
import random
import re
import time
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import requests
from langchain_core.tools import tool

from config import get_settings
from utils.locations import SUPPORTED_COUNTRIES, default_currency, normalize_country_code

logger = logging.getLogger(__name__)

BASE_URL = "https://api.adzuna.com/v1/api/jobs"
RESULTS_PER_PAGE = 50          # we request 50 per page (commonly documented maximum)
MAX_RESULTS_PER_CALL = 200     # cap for one tool call (protects the free quota)
MAX_API_CALLS_PER_RUN = 25     # hard cap of HTTP calls per agent run


# --------------------------------------------------------------------------
# Errors: "permanent" errors must never be retried
# --------------------------------------------------------------------------
class AdzunaError(Exception):
    """Base error. permanent=True means retrying cannot help."""

    permanent = False
    kind = "error"


class AdzunaAuthError(AdzunaError):
    permanent = True
    kind = "auth"


class AdzunaBadRequestError(AdzunaError):
    permanent = True
    kind = "bad_request"


class AdzunaRateLimitError(AdzunaError):
    kind = "rate_limit"


class AdzunaUnavailableError(AdzunaError):
    kind = "unavailable"


class AdzunaQuotaGuardError(AdzunaError):
    permanent = True
    kind = "call_cap"


# --------------------------------------------------------------------------
# Normalisation
# --------------------------------------------------------------------------
_TAG_RE = re.compile(r"<[^>]+>")


def _clean_text(value: Any) -> str:
    """Adzuna titles/snippets can contain HTML like <strong>; strip it."""
    if not value:
        return ""
    return re.sub(r"\s+", " ", html.unescape(_TAG_RE.sub("", str(value)))).strip()


def _to_salary(value: Any) -> float | None:
    """Missing, non-numeric or non-positive salary -> None (NEVER 0)."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def normalize_posting(raw: dict[str, Any], country_code: str, search_title: str) -> dict[str, Any] | None:
    """Convert one raw Adzuna result into our flat posting. Returns None if unusable."""
    if not isinstance(raw, dict):
        return None
    title = _clean_text(raw.get("title"))
    if not title:
        return None  # a posting without a title is useless for analysis

    company = _clean_text((raw.get("company") or {}).get("display_name"))
    location = raw.get("location") or {}
    category = raw.get("category") or {}
    salary_min = _to_salary(raw.get("salary_min"))
    salary_max = _to_salary(raw.get("salary_max"))
    if salary_min and salary_max and salary_min > salary_max:
        salary_min, salary_max = salary_max, salary_min  # defensive: swapped values

    return {
        "job_id": str(raw["id"]) if raw.get("id") is not None else None,
        "title": title,
        "company": company or "Unknown employer",
        "company_missing": not company,
        "location": _clean_text(location.get("display_name")) or None,
        "location_area": location.get("area") or [],
        "description": _clean_text(raw.get("description")),
        "salary_min": salary_min,
        "salary_max": salary_max,
        "salary_currency": default_currency(country_code) if (salary_min or salary_max) else None,
        "salary_period": None,  # Adzuna does not return a period; decided in the salary step
        "salary_is_predicted": str(raw.get("salary_is_predicted", "0")) == "1",
        "contract_type": raw.get("contract_type"),
        "contract_time": raw.get("contract_time"),
        "category": category.get("label"),
        "created": raw.get("created"),
        "redirect_url": raw.get("redirect_url"),
        "country_code": country_code,
        "search_title": search_title,
        "source": "adzuna",
    }


# --------------------------------------------------------------------------
# Argument validation (we never send unchecked model-generated arguments)
# --------------------------------------------------------------------------
def validate_search_args(job_title: str, country_code: str, location: str | None,
                         max_results: int, max_days_old: int | None) -> tuple[str, str, str | None, int, int | None]:
    title = (job_title or "").strip()
    if not title or len(title) > 100:
        raise ValueError("job_title must be 1-100 characters")
    code = normalize_country_code(country_code)
    if code is None:
        raise ValueError(f"country_code '{country_code}' is not supported. Use one of: {', '.join(SUPPORTED_COUNTRIES)}")
    loc = (location or "").strip() or None
    if loc and len(loc) > 100:
        raise ValueError("location is too long")
    max_results = max(1, min(int(max_results), MAX_RESULTS_PER_CALL))
    if max_days_old is not None:
        max_days_old = max(1, min(int(max_days_old), 365))
    return title, code, loc, max_results, max_days_old


# --------------------------------------------------------------------------
# HTTP client
# --------------------------------------------------------------------------
@dataclass
class SearchResult:
    postings: list[dict[str, Any]] = field(default_factory=list)
    total_available: int | None = None   # Adzuna's "count" for the query
    pages_fetched: int = 0
    api_calls: int = 0
    error: str | None = None
    error_kind: str | None = None


class AdzunaClient:
    def __init__(self, app_id: str, app_key: str, timeout: float = 20, max_retries: int = 3,
                 backoff_base: float = 1.0, session: requests.Session | None = None, sleep=time.sleep):
        self.app_id = app_id
        self.app_key = app_key
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.session = session or requests.Session()
        self.sleep = sleep            # injectable so tests don't really wait
        self.calls_made = 0           # counts HTTP calls (quota awareness)

    def start_run(self) -> None:
        """Reset the per-run call counter (called once at the start of each agent run)."""
        self.calls_made = 0

    def _backoff(self, attempt: int, retry_after: str | None = None) -> float:
        if retry_after and retry_after.isdigit():
            return min(float(retry_after), 30.0)
        return self.backoff_base * (2 ** attempt) + random.uniform(0, 0.3)  # 1s, 2s, 4s + jitter

    def _request(self, url: str, params: dict[str, Any]) -> dict[str, Any]:
        """One GET with retries. Retries: timeouts, connection errors, 429, 5xx. Never: 400/401/403."""
        safe_params = {k: v for k, v in params.items() if k not in ("app_id", "app_key")}
        last_error: AdzunaError | None = None

        for attempt in range(self.max_retries + 1):
            if self.calls_made >= MAX_API_CALLS_PER_RUN:
                raise AdzunaQuotaGuardError(f"Stopped: reached the cap of {MAX_API_CALLS_PER_RUN} API calls for this run")
            self.calls_made += 1
            try:
                resp = self.session.get(
                    url,
                    params={**params, "app_id": self.app_id, "app_key": self.app_key},
                    headers={"Accept": "application/json"},
                    timeout=self.timeout,
                )
            except (requests.Timeout, requests.ConnectionError) as exc:
                last_error = AdzunaUnavailableError(f"Network error/timeout: {type(exc).__name__}")
                logger.warning("Adzuna %s (attempt %d) params=%s", last_error, attempt + 1, safe_params)
                if attempt < self.max_retries:
                    self.sleep(self._backoff(attempt))
                continue

            status = resp.status_code
            if status == 200:
                try:
                    data = resp.json()
                except ValueError as exc:
                    raise AdzunaError("Adzuna returned invalid JSON") from exc
                if not isinstance(data, dict) or not isinstance(data.get("results", []), list):
                    raise AdzunaError("Unexpected Adzuna response shape (no 'results' list)")
                return data
            if status in (401, 403):
                raise AdzunaAuthError(f"HTTP {status}: invalid Adzuna credentials (check ADZUNA_APP_ID / ADZUNA_APP_KEY)")
            if status == 429:
                last_error = AdzunaRateLimitError("HTTP 429: Adzuna rate limit reached")
            elif status >= 500:
                last_error = AdzunaUnavailableError(f"HTTP {status}: Adzuna server error")
            else:
                raise AdzunaBadRequestError(f"HTTP {status}: request rejected ({resp.text[:200]})")

            logger.warning("Adzuna %s (attempt %d) params=%s", last_error, attempt + 1, safe_params)
            if attempt < self.max_retries:
                self.sleep(self._backoff(attempt, resp.headers.get("Retry-After")))

        raise last_error or AdzunaError("Unknown Adzuna failure")

    def search(self, job_title: str, country_code: str, location: str | None = None,
               max_results: int = 50, max_days_old: int | None = None) -> SearchResult:
        """Fetch up to max_results postings for one title, page by page."""
        result = SearchResult()
        start_calls = self.calls_made
        page = 1
        while len(result.postings) < max_results:
            params: dict[str, Any] = {
                "what": job_title,
                "results_per_page": min(RESULTS_PER_PAGE, max_results - len(result.postings)),
                "sort_by": "date",
            }
            if location:
                params["where"] = location
            if max_days_old:
                params["max_days_old"] = max_days_old
            try:
                data = self._request(f"{BASE_URL}/{country_code}/search/{page}", params)
            except AdzunaError as exc:
                result.error, result.error_kind = str(exc), exc.kind
                break  # keep whatever pages we already have

            result.pages_fetched += 1
            if result.total_available is None and isinstance(data.get("count"), int):
                result.total_available = data["count"]
            raw_results = data.get("results", [])
            for raw in raw_results:
                posting = normalize_posting(raw, country_code, job_title)
                if posting:
                    result.postings.append(posting)
            # Stop when the API has no more pages
            if len(raw_results) < params["results_per_page"]:
                break
            if result.total_available is not None and page * RESULTS_PER_PAGE >= result.total_available:
                break
            page += 1

        result.postings = result.postings[:max_results]
        result.api_calls = self.calls_made - start_calls
        return result


@lru_cache(maxsize=1)
def get_client() -> AdzunaClient:
    settings = get_settings()
    settings.require_adzuna()
    return AdzunaClient(settings.adzuna_app_id, settings.adzuna_app_key, timeout=settings.http_timeout_seconds)


# --------------------------------------------------------------------------
# The LangChain tool
# --------------------------------------------------------------------------
@tool(response_format="content_and_artifact")
def search_jobs(job_title: str, country_code: str, location: str = "",
                max_results: int = 50, max_days_old: int = 30) -> tuple[str, dict]:
    """Search REAL job postings on Adzuna for ONE job title in one location.

    Call this once per job title variant in the search plan.

    Args:
        job_title: One job title to search, e.g. "Data Analyst". One title per call.
        country_code: Two-letter lowercase country code, e.g. "in" for India, "us" for USA.
        location: City or region inside that country, e.g. "Bangalore". Empty = whole country.
        max_results: How many postings to fetch for this title (1-200).
        max_days_old: Only postings from the last N days (1-365).
    """
    # content (str) goes back to the LLM: short summary only.
    # artifact (dict) stays in Python: full postings for the graph state.
    try:
        title, code, loc, max_results, max_days_old = validate_search_args(
            job_title, country_code, location, max_results, max_days_old)
    except ValueError as exc:
        return json.dumps({"error": f"invalid arguments: {exc}"}), {
            "postings": [], "meta": {"error": str(exc), "error_kind": "invalid_args"}}

    try:
        res = get_client().search(title, code, loc, max_results, max_days_old)
    except Exception as exc:  # noqa: BLE001 - config errors etc. must not crash the graph
        return json.dumps({"error": str(exc)}), {"postings": [], "meta": {"error": str(exc), "error_kind": "error"}}

    meta = {
        "job_title": title, "country_code": code, "location": loc, "max_days_old": max_days_old,
        "returned": len(res.postings), "total_available": res.total_available,
        "pages_fetched": res.pages_fetched, "api_calls": res.api_calls,
        "error": res.error, "error_kind": res.error_kind,
    }
    summary = {
        "job_title": title, "location": loc or "(whole country)", "returned": len(res.postings),
        "total_available": res.total_available,
        "sample_titles": [p["title"] for p in res.postings[:5]],
        "error": res.error,
    }
    return json.dumps(summary), {"postings": res.postings, "meta": meta}


# --------------------------------------------------------------------------
# Live check:  python -m tools.jobs_api "data analyst" Bangalore in
# --------------------------------------------------------------------------
def _live_check() -> int:
    import argparse

    from config import setup_logging

    setup_logging()
    p = argparse.ArgumentParser(description="Live Adzuna check (uses 1-2 API calls)")
    p.add_argument("what", nargs="?", default="data analyst")
    p.add_argument("where", nargs="?", default="Bangalore")
    p.add_argument("country", nargs="?", default="in")
    a = p.parse_args()

    try:
        client = get_client()
        raw = client._request(f"{BASE_URL}/{a.country}/search/1",
                              {"what": a.what, "where": a.where, "results_per_page": 5})
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] {type(exc).__name__}: {exc}")
        return 1
    print(f"Top-level keys : {sorted(raw.keys())}")
    print(f"count          : {raw.get('count')}")
    if raw.get("results"):
        print(f"Result keys    : {sorted(raw['results'][0].keys())}")
    print("\n--- via the @tool (what the agent will use) ---")
    content, artifact = search_jobs.func(a.what, a.country, a.where, 5, 30)
    print("Content for LLM:", content)
    for post in artifact["postings"][:3]:
        print(json.dumps({k: post[k] for k in ("job_id", "title", "company", "location", "salary_min",
                                                 "salary_max", "salary_is_predicted", "created", "redirect_url")}, indent=2))
    print(f"\nHTTP calls used: {client.calls_made}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_live_check())

"""
Adzuna client tests - offline. A FakeSession plays back scripted HTTP responses,
so we can test timeouts, 401, 429 and 5xx without touching the real API.
"""

import json

import pytest
import requests

import tools.jobs_api as jobs_api
from tools.jobs_api import (
    AdzunaAuthError,
    AdzunaClient,
    normalize_posting,
    search_jobs,
    validate_search_args,
)


class FakeResponse:
    def __init__(self, status=200, payload=None, headers=None):
        self.status_code = status
        self._payload = payload if payload is not None else {}
        self.headers = headers or {}
        self.text = json.dumps(self._payload)

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self, script):
        self.script = list(script)  # FakeResponse or Exception instances
        self.calls = []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append({"url": url, "params": params})
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def raw_job(i, **kw):
    job = {
        "id": str(i), "title": f"<strong>Data</strong> Analyst {i}", "description": "Python &amp; SQL",
        "created": "2026-12-01T10:00:00Z", "redirect_url": f"https://adzuna.example/{i}",
        "company": {"display_name": "Acme"}, "location": {"display_name": "Bangalore", "area": ["India", "Karnataka"]},
        "salary_min": 600000, "salary_max": 900000, "salary_is_predicted": "0",
        "category": {"label": "IT Jobs", "tag": "it-jobs"},
    }
    job.update(kw)
    return job


def page(n_results, start=0, count=None):
    return FakeResponse(200, {"count": count if count is not None else n_results,
                              "results": [raw_job(start + i) for i in range(n_results)]})


def client(script):
    sleeps = []
    c = AdzunaClient("id", "key", session=FakeSession(script), sleep=sleeps.append)
    return c, sleeps


# ---------------- normalisation ----------------
def test_normalize_cleans_html_and_keeps_fields():
    p = normalize_posting(raw_job(1), "in", "data analyst")
    assert p["title"] == "Data Analyst 1"
    assert p["description"] == "Python & SQL"
    assert p["salary_currency"] == "INR"
    assert p["salary_is_predicted"] is False
    assert p["redirect_url"] == "https://adzuna.example/1"
    assert p["search_title"] == "data analyst"


def test_normalize_missing_salary_and_company():
    p = normalize_posting(raw_job(2, salary_min=None, salary_max=0, company={}), "in", "x")
    assert p["salary_min"] is None and p["salary_max"] is None  # never 0
    assert p["salary_currency"] is None
    assert p["company"] == "Unknown employer" and p["company_missing"] is True


def test_normalize_rejects_untitled():
    assert normalize_posting(raw_job(3, title=""), "in", "x") is None


# ---------------- validation ----------------
def test_validate_rejects_unsupported_country():
    with pytest.raises(ValueError):
        validate_search_args("Data Analyst", "jp", None, 50, 30)


def test_validate_clamps_values():
    _, code, loc, max_results, days = validate_search_args(" Data Analyst ", "IN", " ", 9999, 0)
    assert code == "in" and loc is None and max_results == 200 and days == 1


# ---------------- client behaviour ----------------
def test_pagination_collects_multiple_pages():
    c, _ = client([page(50, 0, count=60), page(10, 50, count=60)])
    res = c.search("data analyst", "in", "Bangalore", max_results=100)
    assert len(res.postings) == 60
    assert res.pages_fetched == 2 and res.api_calls == 2
    assert res.total_available == 60
    assert c.session.calls[1]["url"].endswith("/in/search/2")


def test_auth_error_is_not_retried():
    c, sleeps = client([FakeResponse(401)])
    with pytest.raises(AdzunaAuthError):
        c._request("u", {})
    assert len(c.session.calls) == 1 and sleeps == []


def test_rate_limit_is_retried_with_backoff():
    c, sleeps = client([FakeResponse(429, headers={"Retry-After": "2"}), page(5)])
    res = c.search("data analyst", "in", max_results=5)
    assert len(res.postings) == 5
    assert sleeps == [2.0]


def test_timeouts_exhaust_retries_then_fail_gracefully():
    c, sleeps = client([requests.Timeout()] * 4)
    res = c.search("data analyst", "in", max_results=5)
    assert res.postings == [] and res.error_kind == "unavailable"
    assert len(c.session.calls) == 4 and len(sleeps) == 3


def test_bad_request_is_not_retried():
    c, _ = client([FakeResponse(400, {"error": "bad"})])
    res = c.search("data analyst", "in")
    assert res.error_kind == "bad_request" and len(c.session.calls) == 1


def test_call_cap_stops_runaway_usage(monkeypatch):
    monkeypatch.setattr(jobs_api, "MAX_API_CALLS_PER_RUN", 1)
    c, _ = client([page(50, count=500), page(50, 50, count=500)])
    res = c.search("data analyst", "in", max_results=100)
    assert len(res.postings) == 50 and res.error_kind == "call_cap"


def test_credentials_never_in_logs(caplog):
    caplog.set_level("DEBUG")
    c = AdzunaClient("MYAPPID999", "SECRETKEY123", session=FakeSession([FakeResponse(503), page(1)]),
                     sleep=lambda s: None)
    c.search("data analyst", "in", max_results=1)
    assert "Adzuna" in caplog.text            # the retry warning WAS logged...
    assert "SECRETKEY123" not in caplog.text  # ...but without the key
    assert "MYAPPID999" not in caplog.text


# ---------------- the @tool ----------------
def test_tool_rejects_invalid_args_without_http(monkeypatch):
    monkeypatch.setattr(jobs_api, "get_client", lambda: pytest.fail("must not call the API"))
    content, artifact = search_jobs.func("Data Analyst", "jp")
    assert "invalid arguments" in content
    assert artifact["postings"] == [] and artifact["meta"]["error_kind"] == "invalid_args"


def test_tool_returns_summary_for_llm_and_postings_as_artifact(monkeypatch):
    c, _ = client([page(3)])
    monkeypatch.setattr(jobs_api, "get_client", lambda: c)
    msg = search_jobs.invoke({"name": "search_jobs", "id": "call1", "type": "tool_call",
                              "args": {"job_title": "Data Analyst", "country_code": "in", "location": "Bangalore"}})
    summary = json.loads(msg.content)
    assert summary["returned"] == 3 and len(summary["sample_titles"]) == 3
    assert "description" not in msg.content           # LLM gets the summary only
    assert len(msg.artifact["postings"]) == 3          # full data stays in Python
    assert msg.tool_call_id == "call1"

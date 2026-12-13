import operator
from typing import get_type_hints

from state import AgentState, initial_state
from utils.locations import default_currency, normalize_country_code


def test_initial_state_defaults():
    s = initial_state("r1", "Data Analyst in Bangalore", role="Data Analyst", location="")
    assert s["request_id"] == "r1"
    assert s["role"] == "Data Analyst"
    assert s["location"] is None  # empty string becomes None
    assert s["clarification_rounds"] == 0
    assert s["search_retry_count"] == 0


def test_append_only_fields_use_add_reducer():
    hints = get_type_hints(AgentState, include_extras=True)
    for field in ("clarification_history", "assumptions", "raw_postings", "api_calls",
                  "broaden_reasons", "progress", "warnings", "errors"):
        assert hints[field].__metadata__[0] is operator.add, field


def test_country_helpers():
    assert normalize_country_code("IN") == "in"
    assert normalize_country_code("uk") == "gb"
    assert normalize_country_code("jp") is None
    assert normalize_country_code(None) is None
    assert default_currency("in") == "INR"
    assert default_currency("us") == "USD"

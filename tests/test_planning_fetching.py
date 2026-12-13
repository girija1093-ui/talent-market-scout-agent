"""
Planning + tool-calling fetch tests (offline: FakeLLM + fake Adzuna session).
"""

from langchain_core.exceptions import ModelRateLimitError

import tools.jobs_api as jobs_api
from graph import build_graph
from nodes.fetching import fetch_jobs_node, validate_tool_call
from nodes.planning import search_planning_node
from schemas.plan import SearchPlanDraft
from state import initial_state
from tests.fakes import FakeLLM, tool_call_message
from tests.test_graph import cfg, clear_analysis
from tests.test_jobs_api import FakeSession, page
from tools.jobs_api import AdzunaClient


def fake_client(monkeypatch, script):
    c = AdzunaClient("id", "key", session=FakeSession(script), sleep=lambda s: None)
    monkeypatch.setattr(jobs_api, "get_client", lambda: c)
    return c


CLEAR_STATE = {"role": "Data Analyst", "location": "Bangalore", "country_code": "in",
               "seniority": "entry", "work_mode": "onsite", "assumptions": []}


def plan_for(titles, location="Bangalore"):
    return {"title_variants": titles, "country_code": "in", "location": location,
            "max_days_old": 30, "per_title_limit": 50}


# ---------------- planning ----------------
def test_planning_cleans_titles_and_fixes_location():
    draft = SearchPlanDraft(title_variants=["data analyst", "Junior Data Analyst", "Junior Data Analyst",
                                            "Associate Data Analyst", "BI Analyst", "Analytics Associate", "Extra"],
                            max_days_old=500, target_postings=5)
    out = search_planning_node(dict(CLEAR_STATE), FakeLLM([draft]))
    plan = out["search_plan"]
    assert plan["title_variants"][0] == "Data Analyst"           # original role first
    assert len(plan["title_variants"]) == 5                      # capped, duplicates removed
    assert plan["location"] == "Bangalore" and plan["country_code"] == "in"  # from state, not LLM
    assert plan["max_days_old"] == 90 and plan["target_postings"] == 30      # clamped
    assert plan["source"] == "llm"
    assert any("Work mode" in n for n in plan["notes"])


def test_planning_falls_back_when_llm_fails():
    out = search_planning_node(dict(CLEAR_STATE), FakeLLM([ModelRateLimitError("429")]))
    plan = out["search_plan"]
    assert plan["source"] == "fallback"
    assert plan["title_variants"] == ["Data Analyst", "Junior Data Analyst"]
    assert out["errors"]


def test_location_equal_to_country_means_whole_country():
    state = dict(CLEAR_STATE, location="India")
    plan = search_planning_node(state, FakeLLM([SearchPlanDraft(title_variants=["Data Analyst"])]))["search_plan"]
    assert plan["location"] is None


# ---------------- tool-call validation ----------------
def test_validate_tool_call_rules():
    plan = plan_for(["Data Analyst"])
    ok = {"name": "search_jobs", "args": {"job_title": "data analyst", "country_code": "in", "location": "Bangalore"}}
    assert validate_tool_call(ok, plan) is None
    bad_title = {"name": "search_jobs", "args": {**ok["args"], "job_title": "Plumber"}}
    assert "not in the plan" in validate_tool_call(bad_title, plan)
    bad_country = {"name": "search_jobs", "args": {**ok["args"], "country_code": "us"}}
    assert "country" in validate_tool_call(bad_country, plan)
    bad_tool = {"name": "delete_everything", "args": {}}
    assert "unknown tool" in validate_tool_call(bad_tool, plan)


# ---------------- fetching ----------------
def test_fetch_executes_model_tool_calls(monkeypatch):
    fake_client(monkeypatch, [page(3), page(2, start=100)])
    llm = FakeLLM([tool_call_message(
        {"job_title": "Data Analyst", "country_code": "in", "location": "Bangalore", "max_results": 50},
        {"job_title": "Junior Data Analyst", "country_code": "in", "location": "Bangalore", "max_results": 999},
    )])
    out = fetch_jobs_node({"search_plan": plan_for(["Data Analyst", "Junior Data Analyst"])}, llm)
    assert len(out["raw_postings"]) == 5
    assert [c["decided_by"] for c in out["api_calls"]] == ["model", "model"]
    assert out["api_calls"][1]["max_results"] == 50   # model's 999 clamped to the plan limit
    assert out["warnings"] == []


def test_fetch_rejects_invalid_calls_and_falls_back_to_plan(monkeypatch):
    fake_client(monkeypatch, [page(4)])
    llm = FakeLLM([tool_call_message({"job_title": "Plumber", "country_code": "in", "location": "Bangalore"})])
    out = fetch_jobs_node({"search_plan": plan_for(["Data Analyst"])}, llm)
    assert any("Rejected" in w for w in out["warnings"])
    assert any("no valid tool calls" in w for w in out["warnings"])
    assert out["api_calls"][0]["job_title"] == "Data Analyst"
    assert out["api_calls"][0]["decided_by"] == "plan fallback"
    assert len(out["raw_postings"]) == 4


def test_fetch_stops_after_auth_error(monkeypatch):
    from tests.test_jobs_api import FakeResponse
    fake_client(monkeypatch, [FakeResponse(401)])
    llm = FakeLLM([tool_call_message(
        {"job_title": "Data Analyst", "country_code": "in", "location": "Bangalore"},
        {"job_title": "Junior Data Analyst", "country_code": "in", "location": "Bangalore"},
    )])
    out = fetch_jobs_node({"search_plan": plan_for(["Data Analyst", "Junior Data Analyst"])}, llm)
    assert len(out["api_calls"]) == 1          # second search never attempted
    assert any("Stopping further searches" in e for e in out["errors"])


def test_fetch_skips_searches_already_done(monkeypatch):
    fake_client(monkeypatch, [page(2)])
    # earlier search got 50 of 50 requested -> same request again is skipped
    done = [{"job_title": "Data Analyst", "location": "Bangalore", "max_days_old": 30, "error": None,
             "returned": 50, "max_results": 50}]
    llm = FakeLLM([tool_call_message(
        {"job_title": "Data Analyst", "country_code": "in", "location": "Bangalore"},
        {"job_title": "BI Analyst", "country_code": "in", "location": "Bangalore"},
    )])
    out = fetch_jobs_node({"search_plan": plan_for(["Data Analyst", "BI Analyst"]), "api_calls": done,
                           "search_retry_count": 1}, llm)
    assert [c["job_title"] for c in out["api_calls"]] == ["BI Analyst"]


def test_fetch_without_api_keys_fails_gracefully():
    # conftest blocks the real client -> start_run raises
    out = fetch_jobs_node({"search_plan": plan_for(["Data Analyst"])}, FakeLLM([]))
    assert out["raw_postings"] == [] and any("not available" in e for e in out["errors"])


# ---------------- full graph: request -> plan -> tool calls -> postings ----------------
def test_full_graph_clear_request_fetches_postings(monkeypatch):
    fake_client(monkeypatch, [page(5), page(3, start=50)])
    llm = FakeLLM([
        clear_analysis(),
        SearchPlanDraft(title_variants=["Data Analyst", "Business Data Analyst"]),
        tool_call_message(
            {"job_title": "Data Analyst", "country_code": "in", "location": "Bangalore"},
            {"job_title": "Business Data Analyst", "country_code": "in", "location": "Bangalore"},
        ),
    ])
    graph = build_graph(llm=llm)
    result = graph.invoke(initial_state("g1", "Data Analyst, Bangalore"), cfg("g1"))
    assert len(result["raw_postings"]) == 8
    first_round = [c for c in result["api_calls"] if c["retry_round"] == 0]
    assert len(first_round) == 2 and all(c["decided_by"] == "model" for c in first_round)
    assert result["search_plan"]["source"] == "llm"
    # 8 < 30 relevant postings -> the graph broadened (max 2) and then stopped
    assert result["search_retry_count"] == 2
    assert graph.get_state(cfg("g1")).next == ()


def test_already_covered_rules():
    from nodes.fetching import already_covered
    args = {"job_title": "Data Analyst", "location": "Bangalore", "max_days_old": 30, "max_results": 100}
    prev = {"job_title": "data analyst", "location": "Bangalore", "max_days_old": 30, "error": None}
    assert already_covered(args, [{**prev, "returned": 3, "max_results": 25}])       # exhausted
    assert not already_covered(args, [{**prev, "returned": 25, "max_results": 25}])  # deeper fetch allowed
    assert already_covered(args, [{**prev, "returned": 100, "max_results": 100}])    # same depth
    assert not already_covered({**args, "max_days_old": 60}, [{**prev, "returned": 3, "max_results": 25}])  # new dates

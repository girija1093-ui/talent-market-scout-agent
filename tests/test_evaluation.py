"""Cleaning node, decision #2 and the broadening loop (offline)."""

import tools.jobs_api as jobs_api
from graph import build_graph, route_after_evaluate
from nodes.cleaning import deduplicate_node
from nodes.evaluation import broaden_search_node, evaluate_results_node
from schemas.plan import SearchPlanDraft
from schemas.relevance import RelevanceJudgement
from state import MIN_RELEVANT_POSTINGS, initial_state
from tests.fakes import FakeLLM, tool_call_message
from tests.test_graph import cfg, clear_analysis
from tests.test_jobs_api import FakeSession, page
from tools.jobs_api import AdzunaClient


def p(job_id, title, area=None):
    return {"job_id": job_id, "title": title, "company": f"Co{job_id}", "location": "Bangalore",
            "company_missing": False, "location_area": area or ["India", "Karnataka", "Bangalore"]}


PLAN = {"title_variants": ["Data Analyst"], "country_code": "in", "location": "Bangalore",
        "max_days_old": 30, "per_title_limit": 50}


# ---------------- cleaning node ----------------
def test_cleaning_dedupes_filters_and_uses_llm_for_borderline():
    raw = [p("1", "Data Analyst"), p("1", "Data Analyst"), p("2", "Market Analyst"),
           p("3", "Software Engineer"), p("4", "Data Insights Analyst")]
    llm = FakeLLM([RelevanceJudgement(relevant_titles=["Data Insights Analyst"])])
    out = deduplicate_node({"raw_postings": raw, "role": "Data Analyst", "search_plan": PLAN}, llm)
    titles = [x["title"] for x in out["unique_postings"]]
    assert titles == ["Data Analyst", "Data Insights Analyst"]
    s = out["relevance_summary"]
    assert s["duplicates_removed"] == 1 and s["irrelevant_removed"] == 2 and s["relevant"] == 2
    assert out["title_relevance"]["Market Analyst"] == {"relevant": False, "method": "llm"}
    assert out["title_relevance"]["Software Engineer"]["method"] == "rule"
    assert llm.calls == 1  # one batched call for both borderline titles


def test_cleaning_uses_cache_on_second_pass():
    cache = {"Market Analyst": {"relevant": False, "method": "llm"}, "Data Analyst": {"relevant": True, "method": "rule"}}
    llm = FakeLLM([])  # any LLM call would fail
    out = deduplicate_node({"raw_postings": [p("1", "Data Analyst"), p("2", "Market Analyst")],
                            "role": "Data Analyst", "search_plan": PLAN, "title_relevance": cache}, llm)
    assert llm.calls == 0 and len(out["unique_postings"]) == 1


def test_cleaning_llm_failure_excludes_borderline_with_warning():
    out = deduplicate_node({"raw_postings": [p("1", "Market Analyst")], "role": "Data Analyst",
                            "search_plan": PLAN}, FakeLLM([RuntimeError("down")]))
    assert out["unique_postings"] == [] and out["warnings"]
    assert out["title_relevance"]["Market Analyst"]["method"] == "llm_failed"


# ---------------- decision #2 ----------------
def test_route_after_evaluate():
    assert route_after_evaluate({"enough_postings": True}) == "analyse"
    assert route_after_evaluate({"enough_postings": False, "search_retry_count": 0}) == "broaden"
    assert route_after_evaluate({"enough_postings": False, "search_retry_count": 2}) == "analyse"
    assert route_after_evaluate({"enough_postings": False, "search_blocked": True}) == "analyse"


def test_evaluate_flags_small_sample_after_retries():
    out = evaluate_results_node({"unique_postings": [{}] * 5, "search_retry_count": 2})
    assert out["enough_postings"] is False and "small sample" in out["warnings"][0]


def test_evaluate_detects_permanent_api_error():
    out = evaluate_results_node({"unique_postings": [], "api_calls": [{"error_kind": "auth"}]})
    assert out["search_blocked"] is True


# ---------------- broadening ladder ----------------
def test_broaden_retry1_extends_dates_retry2_widens_to_region():
    state = {"search_plan": dict(PLAN), "search_retry_count": 0, "unique_postings": [{}] * 5,
             "raw_postings": [p("1", "x"), p("2", "y")]}  # some postings, none cut off
    out1 = broaden_search_node(state)
    assert out1["search_plan"]["max_days_old"] == 60 and out1["search_retry_count"] == 1
    state2 = {**state, "search_plan": out1["search_plan"], "search_retry_count": 1}
    out2 = broaden_search_node(state2)
    assert out2["search_plan"]["location"] == "Karnataka" and out2["search_retry_count"] == 2
    assert "Retry 2" in out2["broaden_reasons"][0]
    assert state["search_plan"]["max_days_old"] == 30  # original state not mutated


def test_broaden_without_postings_goes_to_whole_country():
    plan = dict(PLAN, max_days_old=90)  # dates already at max -> location step used
    out = broaden_search_node({"search_plan": plan, "search_retry_count": 0, "unique_postings": [], "raw_postings": []})
    assert out["search_plan"]["location"] is None
    assert "whole country" in out["broaden_reasons"][0]


# ---------------- full loop: too few postings -> broaden twice -> stop ----------------
def test_graph_broadens_at_most_twice_then_continues(monkeypatch):
    # every search returns only 3 postings (fake ids differ per page)
    session = FakeSession([page(3, start=0), page(3, start=10), page(3, start=20)])
    client = AdzunaClient("id", "key", session=session, sleep=lambda s: None)
    monkeypatch.setattr(jobs_api, "get_client", lambda: client)
    call = {"job_title": "Data Analyst", "country_code": "in", "location": "Bangalore"}
    llm = FakeLLM([
        clear_analysis(),
        SearchPlanDraft(title_variants=["Data Analyst"]),
        tool_call_message(call),                                   # first fetch
        tool_call_message(call),                                   # retry 1 (60 days)
        tool_call_message({**call, "location": ""}),               # retry 2: model follows the new plan
    ])
    graph = build_graph(llm=llm)
    result = graph.invoke(initial_state("e1", "Data Analyst, Bangalore"), cfg("e1"))
    assert result["search_retry_count"] == 2
    assert len(result["broaden_reasons"]) == 2
    assert len(result["unique_postings"]) == 9 < MIN_RELEVANT_POSTINGS
    assert result["enough_postings"] is False
    assert any("small sample" in w for w in result["warnings"])
    assert len(result["api_calls"]) == 3              # 1 + 1 per retry, then STOP
    assert graph.get_state(cfg("e1")).next == ()


# ---------------- smarter ladder (from live runs 12-12) ----------------
def test_deepen_first_when_searches_were_cut_off():
    # Bangalore live case: 25 fetched of 212 available
    calls = [{"job_title": "Data Analyst", "location": "Bangalore", "max_days_old": 30, "returned": 25,
              "max_results": 25, "total_available": 212, "error": None}]
    plan = dict(PLAN, per_title_limit=25)
    out = broaden_search_node({"search_plan": plan, "search_retry_count": 0, "unique_postings": [{}] * 21,
                               "api_calls": calls, "raw_postings": []})
    assert out["search_plan"]["per_title_limit"] == 100
    assert out["search_plan"]["max_days_old"] == 30
    assert "fetched deeper" in out["broaden_reasons"][0]


def test_zero_results_widens_location_first_using_intake_region():
    # Pune live case: 0 postings -> go to Maharashtra (from intake), not "60 days in Pune"
    out = broaden_search_node({"search_plan": dict(PLAN, location="Pune"), "search_retry_count": 0,
                               "unique_postings": [], "raw_postings": [], "location_region": "Maharashtra"})
    assert out["search_plan"]["location"] == "Maharashtra"
    assert out["search_plan"]["max_days_old"] == 30


def test_dates_capped_at_60_before_location_then_90_last():
    state = {"search_plan": dict(PLAN, max_days_old=60), "search_retry_count": 1, "unique_postings": [{}] * 5,
             "raw_postings": [], "location_region": "Karnataka"}
    out = broaden_search_node(state)
    assert out["search_plan"]["location"] == "Karnataka" and out["search_plan"]["max_days_old"] == 60
    wide = dict(PLAN, max_days_old=60, location=None)
    out2 = broaden_search_node({**state, "search_plan": wide})
    assert out2["search_plan"]["max_days_old"] == 90

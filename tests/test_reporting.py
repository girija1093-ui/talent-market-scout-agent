"""Report schema, confidence, outlook, brief generation + validation + files (offline, synthetic data)."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from graph import route_after_validate
from nodes.analysis import batch_analysis_node, merge_analysis_node
from nodes.reporting import (
    check_brief,
    generate_brief_node,
    unsupported_numbers,
    validate_output_node,
)
from schemas.report import BriefDraft, HiringOutlook, InsightDraft, SalaryBand, count_sentences
from tests.fakes import FakeLLM
from utils.confidence import compensation_confidence, from_sample, skills_confidence
from utils.facts import build_facts
from utils.outlook import hiring_outlook


# ---------------------------------------------------------------- helpers
def postings(n=40, stated=25, predicted=0):
    out = []
    for i in range(n):
        p = {"job_id": str(i), "title": "Data Analyst" if i % 3 else "Senior Data Analyst",
             "company": f"Co{i % 8}", "company_missing": False, "location": "Bangalore",
             "description": "SQL and Python, Excel dashboards" if i % 2 else "SQL, Tableau",
             "created": "2026-12-10T10:00:00Z", "redirect_url": f"https://example.org/{i}",
             "salary_min": None, "salary_max": None, "salary_currency": None, "salary_is_predicted": False}
        if i < stated:
            p.update(salary_min=800_000 + i * 20_000, salary_max=1_000_000 + i * 20_000, salary_currency="INR")
        elif i < stated + predicted:
            p.update(salary_min=900_000, salary_max=900_000, salary_currency="INR", salary_is_predicted=True)
        out.append(p)
    return out


def make_state(n=40, stated=25, predicted=0, available=212):
    ups = postings(n, stated, predicted)
    batched = batch_analysis_node({"unique_postings": ups, "role": "Data Analyst"}, FakeLLM([]))
    merged = merge_analysis_node({"unique_postings": ups, "batch_results": batched["batch_results"],
                                  "currency": "INR"})["merged_analysis"]
    return {
        "request_id": "test123", "original_request": "Data Analyst in Bangalore", "role": "Data Analyst",
        "location": "Bangalore", "country_code": "in", "seniority": "any", "work_mode": "any", "currency": "INR",
        "search_plan": {"location": "Bangalore", "country_code": "in", "max_days_old": 30,
                        "title_variants": ["Data Analyst"]},
        "unique_postings": ups, "raw_postings": ups + ups[:5], "duplicates_removed": 5,
        "relevance_summary": {"irrelevant_removed": 3},
        "api_calls": [{"job_title": "Data Analyst", "location": "Bangalore", "max_days_old": 30, "retry_round": 0,
                       "returned": n, "total_available": available, "decided_by": "model", "error": None}],
        "merged_analysis": merged, "assumptions": ["Any seniority."], "warnings": [], "errors": [],
        "clarification_history": [], "search_retry_count": 0, "broaden_reasons": [],
    }


def good_draft(state):
    facts = build_facts(state)
    by_id = {f["fact_id"]: f for f in facts}
    return BriefDraft(
        summary="The Bangalore market for Data Analysts is active. Demand is broad across employers.",
        insights=[InsightDraft(fact_id=fid, finding=by_id[fid]["statement"]) for fid in ("F_VOLUME", "F_SKILL_1", "F_SALARY")],
        recommendation_explanation="The band follows observed salaries and the skills are the most requested.",
    )


def run_report(state, llm):
    """generate -> validate -> (retry) loop, like the graph does."""
    for _ in range(3):
        state.update(generate_brief_node(state, llm))
        state.update(validate_output_node(state))
        if route_after_validate(state) == "done":
            return state
    raise AssertionError("did not finish")


# ---------------------------------------------------------------- confidence rules
def test_confidence_thresholds():
    assert [from_sample(n) for n in (30, 29, 10, 9)] == ["High", "Medium", "Medium", "Low"]
    assert skills_confidence(500) == "Medium"   # capped: snippets only


def test_compensation_confidence_rules():
    stated = {"headline_basis": "employer_stated", "stated_stats": {"n": 30}, "disclosure_pct": 60}
    assert compensation_confidence(stated) == "High"
    assert compensation_confidence({**stated, "disclosure_pct": 10}) == "Medium"   # low disclosure
    predicted = {"headline_basis": "adzuna_predicted", "predicted_stats": {"n": 30}, "disclosure_pct": 0}
    assert compensation_confidence(predicted) == "Medium"                          # estimates
    assert compensation_confidence({"headline_basis": None}) == "Low"


# ---------------------------------------------------------------- outlook
def test_outlook_rules():
    assert hiring_outlook(make_state(n=5, stated=0)["merged_analysis"], [], "Data Analyst")["rating"] == "Hard to fill"
    s = make_state(available=212)
    assert hiring_outlook(s["merged_analysis"], s["api_calls"], "Data Analyst")["rating"] == "Competitive"
    s2 = make_state(n=15, stated=0, available=40)
    s2["merged_analysis"]["demand"]["recency"] = {"15-30 days": 15}
    assert hiring_outlook(s2["merged_analysis"], s2["api_calls"], "Data Analyst")["rating"] == "Favourable"


# ---------------------------------------------------------------- schema
def test_schema_rejects_bad_values():
    with pytest.raises(ValidationError):
        HiringOutlook(rating="Great", reason="x", signals={}, assumptions=[])
    with pytest.raises(ValidationError):
        SalaryBand(low=10, high=5, currency="INR", basis="x")
    assert count_sentences("One. Two 1,200 INR. Three!") == 3


# ---------------------------------------------------------------- facts
def test_facts_carry_numbers_evidence_and_confidence():
    facts = {f["fact_id"]: f for f in build_facts(make_state())}
    assert facts["F_VOLUME"]["supporting_postings"] == 40 and facts["F_VOLUME"]["confidence"] == "High"
    assert facts["F_SKILL_1"]["confidence"] == "Medium"              # skills capped
    assert facts["F_SALARY"]["evidence_job_ids"]                      # traceable
    assert "n=25" in facts["F_SALARY"]["statement"]


# ---------------------------------------------------------------- happy path + files
def test_llm_brief_valid_and_files_consistent():
    state = make_state()
    state = run_report(state, FakeLLM([good_draft(state)]))
    brief = state["final_brief"]
    assert brief["run_notes"]["brief_source"] == "llm" and state["brief_attempts"] == 1
    assert brief["hiring_outlook"]["rating"] == "Competitive"
    salary_insight = next(i for i in brief["insights"] if i["fact_id"] == "F_SALARY")
    assert salary_insight["supporting_postings"] == 25                # from code, not the LLM
    assert salary_insight["evidence"][0]["url"].startswith("https://example.org/")

    paths = state["output_paths"]
    data = json.loads(Path(paths["json"]).read_text(encoding="utf-8"))
    md = Path(paths["markdown"]).read_text(encoding="utf-8")
    assert data == json.loads(json.dumps(brief))                      # file == state
    assert f"{data['compensation']['median']:,}" in md                # md built from the same object
    assert "Run notes" in Path(paths["run_notes"]).read_text(encoding="utf-8")


# ---------------------------------------------------------------- validation + retry + fallback
def test_invented_number_is_rejected_then_fixed_on_retry():
    state = make_state()
    bad = good_draft(state).model_copy(update={"summary": "Salaries average 15 lakh. There are 9,999 jobs."})
    llm = FakeLLM([bad, good_draft(state)])
    state = run_report(state, llm)
    assert state["brief_attempts"] == 2 and llm.calls == 2
    assert state["final_brief"]["run_notes"]["brief_source"] == "llm"


def test_two_bad_drafts_fall_back_to_deterministic():
    state = make_state()
    bad = good_draft(state).model_copy(update={"summary": "Only one sentence here"})
    state = run_report(state, FakeLLM([bad, bad]))
    assert state["final_brief"]["run_notes"]["brief_source"] == "deterministic_fallback"
    assert any("validation failed" in w for w in state["warnings"])
    assert Path(state["output_paths"]["markdown"]).exists()


def test_unknown_fact_id_and_wrong_insight_count_are_problems():
    state = make_state()
    gen = generate_brief_node(state, FakeLLM([good_draft(state)]))
    draft = dict(gen["brief_draft"], insights=[{"fact_id": "F_MADE_UP", "finding": "Something nice here", "caveat": None}])
    _, problems = check_brief(gen["final_brief"], draft, gen["facts"])
    assert any("unknown fact_ids" in p for p in problems)
    assert any("3 to 5 insights" in p for p in problems)


def test_llm_failure_goes_straight_to_valid_fallback():
    state = run_report(make_state(), FakeLLM([RuntimeError("quota")]))
    assert state["final_brief"]["run_notes"]["brief_source"] == "deterministic_fallback"
    assert state["brief_attempts"] == 1


def test_zero_postings_still_produces_valid_brief():
    state = make_state(n=0, stated=0)
    state = run_report(state, FakeLLM([RuntimeError("x")]))
    assert state["final_brief"]["demand"]["unique_relevant_postings"] == 0
    assert state["final_brief"]["hiring_outlook"]["rating"] == "Hard to fill"
    assert state["final_brief"]["compensation"]["median"] is None


def test_unsupported_numbers_tolerates_rounding_only():
    allowed = {169050.0, 41.7}
    assert unsupported_numbers("median 169,050 and 42%", allowed) == []
    assert unsupported_numbers("about 170,000", allowed) == [170000.0]


# ---------------------------------------------------------------- fixes from live run 12-12 16:40
def test_recommended_title_matches_requested_seniority():
    from nodes.reporting import recommend_title
    titles = ["Senior Data Analyst"] * 5 + ["Data Analyst"] * 3 + ["Junior Data Analyst"] * 2
    ups = [{"job_id": str(i), "title": t} for i, t in enumerate(titles)]
    assert recommend_title({"role": "Data Analyst", "seniority": "any", "unique_postings": ups}) == "Data Analyst"
    assert recommend_title({"role": "Data Analyst", "seniority": "senior", "unique_postings": ups}) == "Senior Data Analyst"
    assert recommend_title({"role": "Data Analyst", "seniority": "entry", "unique_postings": ups}) == "Junior Data Analyst"


def test_no_seniority_fact_for_unspecified_titles():
    facts = {f["fact_id"] for f in build_facts(make_state())}   # titles: Data Analyst / Senior Data Analyst (~33%)
    assert "F_SENIORITY" in facts
    s = make_state()
    for p in s["unique_postings"]:
        p["title"] = "Data Analyst"
    batched = batch_analysis_node({"unique_postings": s["unique_postings"], "role": "Data Analyst"}, FakeLLM([]))
    s["merged_analysis"] = merge_analysis_node({"unique_postings": s["unique_postings"],
                                                "batch_results": batched["batch_results"]})["merged_analysis"]
    assert "F_SENIORITY" not in {f["fact_id"] for f in build_facts(s)}


def test_outlook_scales_adzuna_count_by_relevance_rate():
    # Bangalore live: 212 Adzuna matches but only ~29% relevant -> ~61, not "212 = high demand"
    s = make_state(available=212)
    s["merged_analysis"]["demand"]["recency"] = {"15-30 days": 40}   # not "mostly recent"
    out = hiring_outlook(s["merged_analysis"], s["api_calls"], "Data Analyst", {"relevant": 39, "unique": 136})
    assert out["signals"]["estimated_relevant_market_postings"] == 61
    assert out["rating"] == "Favourable"
    big = hiring_outlook(s["merged_analysis"], s["api_calls"] and [{**s["api_calls"][0], "total_available": 1055}],
                         "Data Analyst", {"relevant": 67, "unique": 94})
    assert big["rating"] == "Competitive" and "estimated from 1,055 Adzuna matches" in big["reason"]

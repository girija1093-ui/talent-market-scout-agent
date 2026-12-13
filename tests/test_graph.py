"""
Graph tests: routing, interrupt/resume on the same thread, loop guard, failure fallback.
All offline - FakeLLM replaces Gemini.
"""

from langchain_core.exceptions import OutputParserException, ModelRateLimitError
from langgraph.types import Command

from graph import build_graph, route_after_intake
from schemas.intake import IntakeAnalysis
from state import initial_state
from tests.fakes import FakeLLM


def clear_analysis(**kw):
    base = dict(role="Data Analyst", role_is_ambiguous=False, location="Bangalore",
                location_scope="city", location_is_ambiguous=False, country_code="in")
    base.update(kw)
    return IntakeAnalysis(**base)


def ambiguous_analysis(**kw):
    base = dict(role="Engineer", role_is_ambiguous=True, location="Texas",
                location_scope="region", location_is_ambiguous=True, country_code="us",
                clarification_questions=["Which engineering specialisation?",
                                         "Whole state of Texas or a specific city?"])
    base.update(kw)
    return IntakeAnalysis(**base)


def cfg(tid):
    return {"configurable": {"thread_id": tid}}


# ---------------- routing unit tests ----------------
def test_route_after_intake():
    assert route_after_intake({"request_is_clear": True}) == "search_planning"
    assert route_after_intake({"request_is_clear": False}) == "clarify"
    assert route_after_intake({"request_is_clear": False, "stop_reason": "x"}) == "end"


# ---------------- clear request: no pause ----------------
def test_clear_request_skips_pause():
    llm = FakeLLM([clear_analysis()])
    graph = build_graph(llm=llm)
    result = graph.invoke(initial_state("t1", "Data Analyst, Bangalore"), cfg("t1"))
    assert "__interrupt__" not in result
    assert result["request_is_clear"] is True
    assert result["currency"] == "INR"  # defaulted from country
    assert graph.get_state(cfg("t1")).next == ()  # finished
    assert any("search_planning" in p for p in result["progress"])


# ---------------- ambiguous request: pause, then resume same thread ----------------
def test_ambiguous_request_pauses_and_resumes():
    llm = FakeLLM([
        ambiguous_analysis(),
        clear_analysis(role="Software Engineer", location="Texas", location_scope="region",
                       country_code="us"),
    ])
    graph = build_graph(llm=llm)
    result = graph.invoke(initial_state("t2", "Engineer, Texas"), cfg("t2"))

    # Paused at clarify with the questions as payload
    assert "__interrupt__" in result
    payload = result["__interrupt__"][0].value
    assert payload["questions"][0] == "Which engineering specialisation?"
    assert graph.get_state(cfg("t2")).next == ("clarify",)

    # Resume the SAME thread
    result = graph.invoke(Command(resume={"answers": ["Software Engineer", "Whole state"]}), cfg("t2"))
    assert "__interrupt__" not in result
    assert result["role"] == "Software Engineer"
    assert result["original_request"] == "Engineer, Texas"  # input not lost
    assert result["clarification_rounds"] == 1
    assert result["clarification_history"][0]["answer"] == "Software Engineer"
    intake_runs = [p for p in result["progress"] if p.startswith("intake:")]
    assert len(intake_runs) == 2  # intake ran twice (before + after answers), not restarted from scratch


# ---------------- region rule: "Texas" must trigger a location question ----------------
def test_region_triggers_location_question_even_if_llm_misses_it():
    # LLM flags only the role (what happened in the user's live run)
    llm = FakeLLM([ambiguous_analysis(location_is_ambiguous=False,
                                      clarification_questions=["What type of engineer?"])])
    graph = build_graph(llm=llm)
    result = graph.invoke(initial_state("t7", "Engineer jobs in Texas"), cfg("t7"))
    questions = result["__interrupt__"][0].value["questions"]
    assert len(questions) == 2
    assert "Texas" in questions[1]
    assert "location (ambiguous)" in result["missing_fields"]


def test_region_confirmed_after_answer_is_clear():
    llm = FakeLLM([
        ambiguous_analysis(),
        clear_analysis(role="Software Engineer", location="Texas", location_scope="region", country_code="us"),
    ])
    graph = build_graph(llm=llm)
    graph.invoke(initial_state("t8", "Engineer, Texas"), cfg("t8"))
    result = graph.invoke(Command(resume={"answers": ["Software Engineer", "Whole state"]}), cfg("t8"))
    assert result["request_is_clear"] is True
    assert result["location"] == "Texas"


# ---------------- vague answers: loop guard ----------------
def test_vague_answers_stop_after_max_rounds():
    llm = FakeLLM([ambiguous_analysis(), ambiguous_analysis(), ambiguous_analysis()])
    graph = build_graph(llm=llm)
    graph.invoke(initial_state("t3", "Engineer, Texas"), cfg("t3"))
    graph.invoke(Command(resume={"answers": ["idk", ""]}), cfg("t3"))  # round 1
    result = graph.invoke(Command(resume="not sure"), cfg("t3"))      # round 2 -> proceed
    assert "__interrupt__" not in result
    assert result["request_is_clear"] is True
    assert result["clarification_rounds"] == 2
    assert any("Proceeded after 2" in a for a in result["assumptions"])


def test_no_role_after_max_rounds_ends_cleanly():
    no_role = IntakeAnalysis(role=None, role_is_ambiguous=False, location="Pune",
                             location_scope="city", location_is_ambiguous=False, country_code="in")
    llm = FakeLLM([no_role, no_role, no_role])
    graph = build_graph(llm=llm)
    graph.invoke(initial_state("t4", "jobs in Pune"), cfg("t4"))
    graph.invoke(Command(resume=""), cfg("t4"))
    result = graph.invoke(Command(resume=""), cfg("t4"))
    assert result["stop_reason"]
    assert result["request_is_clear"] is False
    assert graph.get_state(cfg("t4")).next == ()


# ---------------- LLM failures ----------------
def test_malformed_output_is_retried_once():
    llm = FakeLLM([OutputParserException("bad json"), clear_analysis()])
    result = build_graph(llm=llm).invoke(initial_state("t5", "Data Analyst, Bangalore"), cfg("t5"))
    assert result["request_is_clear"] is True
    assert not any("Intake LLM call failed" in e for e in result.get("errors", []))
    assert llm.calls >= 2  # 1 malformed + 1 good intake call (later nodes may add more)


def test_quota_error_falls_back_to_form_fields():
    llm = FakeLLM([ModelRateLimitError("429 quota")])
    state = initial_state("t6", "Data Analyst in Bangalore", role="Data Analyst", location="Bangalore")
    result = build_graph(llm=llm).invoke(state, cfg("t6"))
    assert result["request_is_clear"] is True
    assert result["errors"] and "failed" in result["errors"][0]
    assert result["warnings"]


# ---------------- live bug 12-12: Gemini 503 in round 2 must not reset the country ----------------
def test_llm_failure_after_clarification_keeps_known_country_and_applies_answer():
    region_only = ambiguous_analysis(role="Software Engineer", role_is_ambiguous=False,
                                     clarification_questions=["Whole state of Texas or a specific city?"])
    llm = FakeLLM([region_only, ModelRateLimitError("503 UNAVAILABLE high demand")])
    graph = build_graph(llm=llm)
    graph.invoke(initial_state("t9", "Software Engineer in Texas"), cfg("t9"))
    result = graph.invoke(Command(resume={"answers": ["Austin"]}), cfg("t9"))
    assert result["country_code"] == "us"            # NOT the default 'in'
    assert result["currency"] == "USD"
    assert result["location"] == "Austin"            # single missing field + single answer -> applied
    assert any("Applied the answer 'Austin'" in w for w in result["warnings"])
    assert result["request_is_clear"] is True


def test_llm_failure_whole_state_answer_keeps_region():
    region_only = ambiguous_analysis(role="Software Engineer", role_is_ambiguous=False,
                                     clarification_questions=["Whole state of Texas or a specific city?"])
    graph = build_graph(llm=FakeLLM([region_only, ModelRateLimitError("503")]))
    graph.invoke(initial_state("t10", "Software Engineer in Texas"), cfg("t10"))
    result = graph.invoke(Command(resume="the whole state"), cfg("t10"))
    assert result["location"] == "Texas" and result["country_code"] == "us"

"""
Streamlit UI tests (headless, offline) with streamlit.testing.v1.AppTest.
The real app.py runs; Gemini and Adzuna are replaced by fakes.
"""

from pathlib import Path

import streamlit as st
from streamlit.testing.v1 import AppTest

import graph as graph_module
import tools.jobs_api as jobs_api
from schemas.plan import SearchPlanDraft
from tests.fakes import FakeLLM, tool_call_message
from tests.test_graph import ambiguous_analysis, clear_analysis
from tests.test_jobs_api import FakeSession, page
from tools.jobs_api import AdzunaClient

REAL_BUILD = graph_module.build_graph
APP = str(Path(__file__).resolve().parent.parent / "app.py")


def install_fakes(monkeypatch, llm_outputs, pages):
    client = AdzunaClient("id", "key", session=FakeSession(pages), sleep=lambda s: None)
    monkeypatch.setattr(jobs_api, "get_client", lambda: client)
    llm = FakeLLM(llm_outputs)  # when it runs out, nodes fall back (skills, brief) - also tested
    monkeypatch.setattr(graph_module, "build_graph", lambda: REAL_BUILD(llm=llm))
    st.cache_resource.clear()  # app caches the compiled graph; start fresh per test
    return llm


def submit_request(at, role, location):
    at.text_input[0].input(role)
    at.text_input[1].input(location)
    at.button[0].click().run()   # "Generate Market Brief" (form submit)
    return at


def test_clear_request_runs_to_brief(monkeypatch):
    call = {"job_title": "Data Analyst", "country_code": "in", "location": "Bangalore"}
    install_fakes(monkeypatch,
                  [clear_analysis(), SearchPlanDraft(title_variants=["Data Analyst"]), tool_call_message(call)],
                  [page(40, count=40)])
    at = submit_request(AppTest.from_file(APP, default_timeout=30).run(), "Data Analyst", "Bangalore")
    assert not at.exception
    assert at.session_state.phase == "done"
    labels = [m.label for m in at.metric]
    assert "Relevant postings analysed" in labels
    assert any("Hiring outlook" in i.value for i in at.info)
    assert at.session_state["result"]["final_brief"]["demand"]["unique_relevant_postings"] == 40
    assert len(at.tabs) == 6


def test_ambiguous_request_pauses_then_resumes_same_thread(monkeypatch):
    call = {"job_title": "Software Engineer", "country_code": "us", "location": "Austin"}
    install_fakes(monkeypatch,
                  [ambiguous_analysis(),
                   clear_analysis(role="Software Engineer", location="Austin", country_code="us"),
                   SearchPlanDraft(title_variants=["Software Engineer"]), tool_call_message(call)],
                  [page(35, count=35)])
    at = submit_request(AppTest.from_file(APP, default_timeout=30).run(), "Engineer", "Texas")
    assert at.session_state.phase == "paused"
    thread = at.session_state.thread_id
    assert any("paused" in i.value for i in at.info)

    # answer the two questions and resume
    at.text_input[3].input("Software Engineer")
    at.text_input[4].input("Austin")
    next(b for b in at.button if b.label == "Resume Agent").click().run()
    assert not at.exception
    assert at.session_state.phase == "done"
    assert at.session_state.thread_id == thread          # same run, not restarted
    v = at.session_state["result"]
    assert v["clarification_history"][0]["answer"] == "Software Engineer"
    assert v["final_brief"]["run_notes"]["clarification_answers"]


def test_rerun_does_not_start_a_second_run(monkeypatch):
    call = {"job_title": "Data Analyst", "country_code": "in", "location": "Bangalore"}
    install_fakes(monkeypatch,
                  [clear_analysis(), SearchPlanDraft(title_variants=["Data Analyst"]), tool_call_message(call)],
                  [page(40, count=40)])
    at = submit_request(AppTest.from_file(APP, default_timeout=30).run(), "Data Analyst", "Bangalore")
    calls_before = len(at.session_state["result"]["api_calls"])
    at.run()            # a plain rerun (like clicking a tab) - must not call the graph again
    at.run()
    assert at.session_state.phase == "done"
    assert len(at.session_state["result"]["api_calls"]) == calls_before


def test_empty_form_shows_warning_and_runs_nothing(monkeypatch):
    install_fakes(monkeypatch, [], [])
    at = AppTest.from_file(APP, default_timeout=30).run()
    at.button[0].click().run()
    assert at.session_state.phase == "idle"
    assert any("at least a role" in w.value for w in at.warning)


def test_password_gate_blocks_until_correct_password(monkeypatch):
    install_fakes(monkeypatch, [], [])
    monkeypatch.setenv("APP_PASSWORD", "s3cret")
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert len(at.text_input) == 1                     # only the password box; the agent form is hidden
    at.text_input[0].input("wrong")
    at.button[0].click().run()
    assert any("Wrong password" in e.value for e in at.error)
    at.text_input[0].input("s3cret")
    at.button[0].click().run()
    assert at.session_state.authenticated is True
    assert any(b.label == "Generate Market Brief" for b in at.button)

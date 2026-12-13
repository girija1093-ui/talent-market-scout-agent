"""
graph.py - wires the nodes into a LangGraph StateGraph.

Current graph (T12) - complete:

    START -> intake --(clear?)--> search_planning -> fetch_jobs -> deduplicate -> evaluate
                                                         ^                          |
                                                         |      (enough? no, <2 retries)
                                                         +---- broaden_search <-----+
                                                                                    |
                (enough / retries used up / API blocked) -> batch_analysis -> merge_analysis
                                                                               |
                         generate_brief <-(rejected, once)- validate_output <--+ (via generate_brief)
                                                                 |
                                                         (valid / fallback) -> END
               ^         |
               |         +--(not clear)--> clarify [PAUSE: interrupt()]
               |                               |
               +-------------------------------+   (resume with Command(resume=...))
                         |
                         +--(stop_reason)--> END

Three explicit decisions: request clear? / enough postings? / brief valid?
"""

from __future__ import annotations

from functools import partial
from typing import Literal

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from nodes.analysis import batch_analysis_node, merge_analysis_node
from nodes.cleaning import deduplicate_node
from nodes.clarification import clarify_node
from nodes.evaluation import broaden_search_node, evaluate_results_node
from nodes.fetching import fetch_jobs_node
from nodes.intake import intake_node
from nodes.planning import search_planning_node
from nodes.reporting import generate_brief_node, validate_output_node
from state import MAX_SEARCH_RETRIES, AgentState


# --------------------------------------------------------------------------
# Routing functions: read state, return the NAME of the next step.
# They must not change state. Keeping them tiny makes them easy to unit-test.
# --------------------------------------------------------------------------
def route_after_intake(state: AgentState) -> Literal["clarify", "search_planning", "end"]:
    """Decision #1: is the hiring request clear?"""
    if state.get("stop_reason"):
        return "end"
    if state.get("request_is_clear"):
        return "search_planning"
    return "clarify"


def route_after_evaluate(state: AgentState) -> Literal["broaden", "analyse"]:
    """Decision #2: are there enough relevant postings? Broaden at most MAX_SEARCH_RETRIES times."""
    if state.get("enough_postings") or state.get("search_blocked"):
        return "analyse"
    if state.get("search_retry_count", 0) >= MAX_SEARCH_RETRIES:
        return "analyse"  # continue with what we have; the brief discloses it
    return "broaden"


def route_after_validate(state: AgentState) -> Literal["retry", "done"]:
    """Decision #3: was the brief rejected? Retry the LLM once with the errors (then fallback)."""
    return "retry" if state.get("validation_errors") else "done"


def build_graph(llm=None, checkpointer=None):
    """
    Build and compile the agent graph.

    llm: a LangChain chat model. Tests pass a fake one; normally we build Gemini.
    checkpointer: where paused runs are saved. InMemorySaver keeps them in RAM,
      which is enough for one process (CLI or one Streamlit server).
    """
    if llm is None:
        from config import build_llm

        llm = build_llm()

    builder = StateGraph(AgentState)

    # partial() "pre-fills" the llm argument, so LangGraph can call node(state).
    builder.add_node("intake", partial(intake_node, llm=llm))
    builder.add_node("clarify", clarify_node)
    builder.add_node("search_planning", partial(search_planning_node, llm=llm))
    builder.add_node("fetch_jobs", partial(fetch_jobs_node, llm=llm))
    builder.add_node("deduplicate", partial(deduplicate_node, llm=llm))
    builder.add_node("evaluate_results", evaluate_results_node)
    builder.add_node("broaden_search", broaden_search_node)
    builder.add_node("batch_analysis", partial(batch_analysis_node, llm=llm))
    builder.add_node("merge_analysis", merge_analysis_node)
    builder.add_node("generate_brief", partial(generate_brief_node, llm=llm))
    builder.add_node("validate_output", validate_output_node)

    builder.add_edge(START, "intake")
    builder.add_conditional_edges(
        "intake",
        route_after_intake,
        {"clarify": "clarify", "search_planning": "search_planning", "end": END},
    )
    builder.add_edge("clarify", "intake")  # re-check the request with the new answers
    builder.add_edge("search_planning", "fetch_jobs")
    builder.add_edge("fetch_jobs", "deduplicate")
    builder.add_edge("deduplicate", "evaluate_results")
    builder.add_conditional_edges(
        "evaluate_results",
        route_after_evaluate,
        {"broaden": "broaden_search", "analyse": "batch_analysis"},
    )
    builder.add_edge("broaden_search", "fetch_jobs")  # fetch again with the wider plan
    builder.add_edge("batch_analysis", "merge_analysis")
    builder.add_edge("merge_analysis", "generate_brief")
    builder.add_edge("generate_brief", "validate_output")
    builder.add_conditional_edges("validate_output", route_after_validate,
                                  {"retry": "generate_brief", "done": END})

    return builder.compile(checkpointer=checkpointer or InMemorySaver())

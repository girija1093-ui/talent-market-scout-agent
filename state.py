"""
state.py - the shared "notebook" every graph node reads from and writes to.

How LangGraph uses this:
- Each node receives the current state and returns ONLY the keys it changed.
- For a plain field, the returned value REPLACES the old one.
- For a field wrapped in Annotated[list, operator.add] (a "reducer"), the returned
  list is APPENDED to the old one. So nodes must return only the NEW items.

Design rules:
- Only JSON-friendly types (str, int, bool, list, dict). Pydantic models are
  converted with .model_dump() before they go into state. That keeps checkpoints,
  Streamlit display and brief.json simple.
- total=False: a field may be absent until the node that owns it runs.
- Things that can be derived (e.g. counts) are not stored twice.
- Use a NEW thread_id per request, otherwise the append-only lists keep growing.

Comment format: what it holds | writer -> readers
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

MAX_CLARIFICATION_ROUNDS = 2  # stop asking after this many pauses (prevents infinite loops)
MAX_SEARCH_RETRIES = 2        # broaden the search at most this many times (prevents endless loops)
MIN_RELEVANT_POSTINGS = 30    # "enough postings" threshold; also the High-confidence sample size later


class AgentState(TypedDict, total=False):
    # ---------------- Request ----------------
    request_id: str                 # unique id, also used as thread_id | caller -> all, outputs folder
    original_request: str           # the user's words, kept verbatim | caller -> intake, run notes
    role: str | None                # job title to search, e.g. "Software Engineer" | caller/intake -> planning
    location: str | None            # city/region as the user means it, e.g. "Pune" | caller/intake -> planning
    country_code: str | None        # Adzuna country, e.g. "in" | intake -> fetching (URL path)
    location_region: str | None     # state/region containing the city, e.g. "Maharashtra" | intake -> broaden (widen city -> region)
    seniority: str | None           # entry/mid/senior/executive/any | caller/intake -> planning, analysis
    work_mode: str | None           # onsite/remote/hybrid/any | caller/intake -> planning
    currency: str | None            # e.g. "INR"; default from country | caller/intake -> salary analysis

    # ---------------- Clarification (human-in-the-loop) ----------------
    request_is_clear: bool          # decision #1 input | intake -> route_after_intake
    missing_fields: list[str]       # what blocks the search, e.g. ["role"] | intake -> clarify, run notes
    clarification_questions: list[str]  # 1-3 questions for this round | intake -> clarify (interrupt payload)
    clarification_history: Annotated[list[dict[str, str]], operator.add]  # [{question, answer}] | clarify -> intake, run notes
    clarification_rounds: int       # pauses so far, capped by MAX_CLARIFICATION_ROUNDS | clarify -> intake
    assumptions: Annotated[list[str], operator.add]  # every assumption we made | any node -> brief, run notes

    # ---------------- Search plan ----------------
    search_plan: dict[str, Any] | None  # SearchPlan.model_dump(): titles, location, dates, target | planning -> fetch, broaden, UI

    # ---------------- Fetching ----------------
    raw_postings: Annotated[list[dict[str, Any]], operator.add]  # every normalised posting fetched, all attempts | fetch -> dedupe
    api_calls: Annotated[list[dict[str, Any]], operator.add]     # log of each tool call (args, count, error) | fetch -> run notes, UI
    unique_postings: list[dict[str, Any]]   # deduplicated + relevant postings | dedupe -> evaluate, analysis
    duplicates_removed: int         # how many duplicates were dropped | dedupe -> run notes
    title_relevance: dict[str, dict[str, Any]]  # title -> {relevant, method: rule/llm/llm_failed}; cache | dedupe -> dedupe (next pass)
    relevance_summary: dict[str, Any]  # fetched/duplicates/off-target/relevant counts + examples | dedupe -> run notes, UI
    search_retry_count: int         # broadening attempts so far (max MAX_SEARCH_RETRIES) | broaden -> route_after_evaluate
    search_blocked: bool            # a permanent API problem (bad keys, call cap): broadening is pointless | fetch/evaluate -> routing
    enough_postings: bool           # decision #2 input | evaluate -> route_after_evaluate
    broaden_reasons: Annotated[list[str], operator.add]  # why each broadening happened | broaden -> run notes, UI

    # ---------------- Analysis ----------------
    batch_results: list[dict[str, Any]]  # one result per batch (>200 postings => several) | batch_analysis -> merge
    merged_analysis: dict[str, Any]      # demand, salary and skills numbers (computed in Python) | merge -> generate_brief

    # ---------------- Output ----------------
    facts: list[dict[str, Any]]     # candidate findings with numbers, evidence, confidence (Python) | generate -> validate
    brief_draft: dict[str, Any]     # the LLM's words only (BriefDraft) | generate -> validate (number/fact checks)
    brief_attempts: int             # LLM brief attempts so far (max 2, then deterministic) | generate -> validate
    validation_errors: list[str]    # why the last draft was rejected; fed back to the LLM | validate -> generate, routing
    final_brief: dict[str, Any]     # MarketBrief.model_dump(), validated by Pydantic | generate/validate -> files, UI
    brief_markdown: str             # Markdown rendered FROM final_brief (so both match) | validate -> files, UI
    output_paths: dict[str, str]    # brief.json / brief.md / run_notes.md paths | validate -> UI, CLI

    # ---------------- Diagnostics ----------------
    progress: Annotated[list[str], operator.add]  # human-readable step log | every node -> UI progress, run notes
    warnings: Annotated[list[str], operator.add]  # non-fatal problems | any node -> UI, run notes
    errors: Annotated[list[str], operator.add]    # failures (API, LLM, validation) | any node -> UI, run notes
    stop_reason: str | None         # set when the run must end early (e.g. no role after max rounds) | intake -> routing


def initial_state(
    request_id: str,
    original_request: str,
    role: str | None = None,
    location: str | None = None,
    seniority: str | None = None,
    work_mode: str | None = None,
    currency: str | None = None,
) -> AgentState:
    """Build the input for a NEW run. Counters start at 0; lists start empty."""
    return AgentState(
        request_id=request_id,
        original_request=original_request,
        role=role or None,
        location=location or None,
        seniority=seniority or None,
        work_mode=work_mode or None,
        currency=currency or None,
        country_code=None,
        clarification_rounds=0,
        search_retry_count=0,
        search_blocked=False,
        stop_reason=None,
    )

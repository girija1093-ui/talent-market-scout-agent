"""
nodes/planning.py - build the search plan.

The LLM proposes title variants etc. (SearchPlanDraft); Python validates them and
fixes the location/country from state (SearchPlan). If the LLM fails, a simple
rule-based plan is used so the run continues.
"""

from __future__ import annotations

import logging
import math

from langchain_core.exceptions import OutputParserException
from pydantic import ValidationError

from prompts.prompts import PLANNING_PROMPT
from schemas.plan import SearchPlan, SearchPlanDraft
from state import AgentState
from utils.locations import country_name

logger = logging.getLogger(__name__)

MAX_TITLES = 5
DEFAULT_DAYS = 30
DEFAULT_TARGET = 100

SENIORITY_PREFIX = {"entry": "Junior", "senior": "Senior", "executive": "Head of"}


def _clean_titles(role: str, proposed: list[str]) -> list[str]:
    """Original role first, then unique variants (case-insensitive), max 5, sane length."""
    titles, seen = [], set()
    for t in [role, *proposed]:
        t = " ".join((t or "").split())
        if not t or len(t) > 80 or t.lower() in seen:
            continue
        seen.add(t.lower())
        titles.append(t)
    return titles[:MAX_TITLES]


def _search_location(state: AgentState) -> str | None:
    """Where to search. If the location IS the country (e.g. 'India'), search the whole country."""
    loc = state.get("location")
    if not loc:
        return None
    name = country_name(state.get("country_code")) or ""
    return None if loc.strip().lower() in (name.lower(), (state.get("country_code") or "").lower()) else loc


def _fallback_draft(state: AgentState) -> SearchPlanDraft:
    role = state.get("role") or ""
    variants = [role]
    prefix = SENIORITY_PREFIX.get(state.get("seniority") or "")
    if prefix:
        variants.append(f"{prefix} {role}")
    return SearchPlanDraft(
        title_variants=variants,
        broadening_strategy=["add broader titles", "search the whole country", "extend the date range to 60 days"],
        rationale="Rule-based fallback plan (LLM unavailable).",
    )


def search_planning_node(state: AgentState, llm) -> dict:
    out: dict = {"progress": [], "warnings": [], "errors": []}
    role = state.get("role") or ""
    source = "llm"

    try:
        chain = PLANNING_PROMPT | llm.with_structured_output(SearchPlanDraft)
        draft = chain.invoke({
            "role": role,
            "location": state.get("location") or "(whole country)",
            "country": country_name(state.get("country_code")),
            "seniority": state.get("seniority") or "any",
            "work_mode": state.get("work_mode") or "any",
            "assumptions": "; ".join(state.get("assumptions", [])) or "none",
        })
        if not isinstance(draft, SearchPlanDraft):
            raise OutputParserException("planning LLM returned no structured result")
    except (OutputParserException, ValidationError) as exc:
        out["warnings"].append(f"Planning LLM output was malformed; used a rule-based plan ({exc}).")
        draft, source = _fallback_draft(state), "fallback"
    except Exception as exc:  # noqa: BLE001 - quota/network: continue with a simple plan
        out["errors"].append(f"Planning LLM call failed: {type(exc).__name__}: {exc}")
        draft, source = _fallback_draft(state), "fallback"

    titles = _clean_titles(role, draft.title_variants)
    target = min(max(int(draft.target_postings or DEFAULT_TARGET), 30), 300)
    days = min(max(int(draft.max_days_old or DEFAULT_DAYS), 7), 90)
    notes = []
    if (state.get("work_mode") or "any") != "any":
        notes.append("Work mode is not an Adzuna search filter; it is checked in the posting text during analysis.")

    plan = SearchPlan(
        original_role=role,
        title_variants=titles,
        location=_search_location(state),
        country_code=state.get("country_code") or "",
        seniority=state.get("seniority") or "any",
        work_mode=state.get("work_mode") or "any",
        max_days_old=days,
        target_postings=target,
        per_title_limit=min(100, max(20, math.ceil(target / len(titles)))),
        broadening_strategy=draft.broadening_strategy[:3] or ["add broader titles", "widen location", "extend dates"],
        rationale=draft.rationale,
        source=source,
        notes=notes,
    )
    out["search_plan"] = plan.model_dump()
    out["progress"].append(
        f"search_planning ({source}): titles={titles}, location={plan.location or 'whole country'} "
        f"({plan.country_code}), last {days} days, target {target} postings"
    )
    return out

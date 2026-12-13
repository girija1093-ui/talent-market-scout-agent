"""
nodes/evaluation.py - decision #2 ("enough postings?") and the broadening step.

evaluate_results_node : counts relevant unique postings and records the facts.
route_after_evaluate  : (in graph.py) enough / blocked / retries used up -> analyse,
                        otherwise -> broaden.
broaden_search_node   : changes the plan, then the graph fetches again.
                        At most MAX_SEARCH_RETRIES times.

Broadening picks the FIRST step that applies, in this priority (learned from live runs):
  1. location  - if NOTHING relevant was found here, widening dates is pointless:
                 city -> its state/region -> whole country
  2. deepen    - if a search was cut off by our per-title limit while Adzuna had more
                 (e.g. 25 fetched of 212 available), fetch more per title (up to 100)
  3. dates     - widen the date range to 60 days
  4. location  - as in 1
  5. dates     - last resort: 90 days
The region comes from intake (the LLM knows Pune is in Maharashtra) or, if missing,
from the postings' Adzuna location hierarchy (["India", "Karnataka", "Bangalore"]).
The LLM's own broadening ideas stay in the plan for transparency; this code decides.
"""

from __future__ import annotations

from collections import Counter

from state import MAX_SEARCH_RETRIES, MIN_RELEVANT_POSTINGS, AgentState

PERMANENT_ERROR_KINDS = {"auth", "call_cap", "bad_request"}
MAX_DAYS = 90
MAX_PER_TITLE = 100


def evaluate_results_node(state: AgentState) -> dict:
    n = len(state.get("unique_postings", []))
    retries = state.get("search_retry_count", 0)
    blocked = bool(state.get("search_blocked")) or any(
        c.get("error_kind") in PERMANENT_ERROR_KINDS for c in state.get("api_calls", [])
    )
    enough = n >= MIN_RELEVANT_POSTINGS
    out: dict = {"enough_postings": enough, "search_blocked": blocked, "progress": [], "warnings": []}

    if enough:
        out["progress"].append(f"evaluate: {n} relevant postings >= {MIN_RELEVANT_POSTINGS} -> enough, continue to analysis")
    elif blocked:
        out["progress"].append(f"evaluate: only {n} postings and the jobs API is blocked -> continue with what we have")
        out["warnings"].append(f"Only {n} relevant postings; searching stopped because of a permanent API error.")
    elif retries >= MAX_SEARCH_RETRIES:
        out["progress"].append(f"evaluate: only {n} postings after {retries} broadening attempts -> continue with what we have")
        out["warnings"].append(
            f"Only {n} relevant postings found after {retries} broadening attempts "
            f"(target {MIN_RELEVANT_POSTINGS}); findings are based on a small sample."
        )
    else:
        out["progress"].append(f"evaluate: only {n} relevant postings < {MIN_RELEVANT_POSTINGS} -> broaden the search")
    return out


# --------------------------------------------------------------------------
# Broadening steps: each changes the plan copy and returns a description, or None
# --------------------------------------------------------------------------
def _region(state: AgentState) -> str | None:
    if state.get("location_region"):
        return state["location_region"]
    regions = [p["location_area"][1] for p in state.get("raw_postings", [])
               if isinstance(p.get("location_area"), list) and len(p["location_area"]) >= 2]
    return Counter(regions).most_common(1)[0][0] if regions else None


def _widen_location(plan: dict, state: AgentState) -> str | None:
    current = plan.get("location")
    if not current:
        return None  # already the whole country
    region = _region(state)
    if region and region.strip().lower() != current.strip().lower():
        plan["location"] = region
        return f"widened the location from '{current}' to the region '{region}'"
    plan["location"] = None
    return f"widened the location from '{current}' to the whole country ({plan['country_code']})"


def _truncated_searches(plan: dict, state: AgentState) -> list[str]:
    """Titles whose latest search hit our limit while Adzuna reported more postings."""
    titles = []
    for c in state.get("api_calls", []):
        if c.get("error") or (c.get("location") or None) != (plan.get("location") or None):
            continue
        if c.get("max_days_old") != plan.get("max_days_old"):
            continue
        if c.get("returned", 0) >= c.get("max_results", 0) and (c.get("total_available") or 0) > c.get("returned", 0):
            titles.append(c["job_title"])
    return titles


def _deepen(plan: dict, state: AgentState) -> str | None:
    cut_off = _truncated_searches(plan, state)
    if not cut_off or plan["per_title_limit"] >= MAX_PER_TITLE:
        return None
    old = plan["per_title_limit"]
    plan["per_title_limit"] = MAX_PER_TITLE
    return (f"fetched deeper: {len(cut_off)} search(es) were cut off at {old} results while more were "
            f"available, so the per-title limit was raised to {MAX_PER_TITLE}")


def _widen_dates_to(limit: int):
    """Step factory: extend the date range up to `limit` days."""
    def step(plan: dict, state: AgentState) -> str | None:
        if plan["max_days_old"] >= limit:
            return None
        old = plan["max_days_old"]
        plan["max_days_old"] = limit
        return f"extended the date range from {old} to {limit} days"
    return step


def broaden_search_node(state: AgentState) -> dict:
    retry = state.get("search_retry_count", 0) + 1
    plan = dict(state["search_plan"])  # copy: never mutate state in place
    n = len(state.get("unique_postings", []))

    steps = [_deepen, _widen_dates_to(60), _widen_location, _widen_dates_to(MAX_DAYS)]
    if n == 0:
        steps = [_widen_location, _widen_dates_to(60), _widen_dates_to(MAX_DAYS)]  # nothing here: go wider first

    change = None
    for step in steps:
        change = step(plan, state)
        if change:
            break

    if change:
        reason = f"Retry {retry}: only {n} relevant postings (< {MIN_RELEVANT_POSTINGS}), so {change}."
    else:
        reason = (f"Retry {retry}: only {n} relevant postings, but the search is already at its widest "
                  f"(whole country, {MAX_DAYS} days, {MAX_PER_TITLE} per title).")

    plan["broadening_history"] = [*plan.get("broadening_history", []), reason]
    return {
        "search_plan": plan,
        "search_retry_count": retry,
        "broaden_reasons": [reason],
        "progress": [f"broaden_search: {reason}"],
    }

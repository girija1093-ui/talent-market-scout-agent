"""
nodes/fetching.py - Gemini decides the tool calls; Python validates and runs them.

Steps:
  1. Bind the search_jobs tool to the model: llm.bind_tools([search_jobs]).
  2. Give it the plan; it answers with tool_calls (one per title) instead of text.
  3. Validate every tool call against the plan (title, country, location, limits).
     Rejected calls are logged as warnings - never executed.
  4. Execute the approved calls with search_jobs.invoke(tool_call) -> ToolMessage.
     ToolMessage.artifact holds the full postings; they go into raw_postings.

Single-step tool calling: the model makes all calls in one response. The feedback
loop ("not enough postings -> broaden") is a graph decision (T07), not a chat loop,
so it stays explicit, bounded and visible in the graph.

If the model makes no valid tool calls, we build the calls from the plan directly
and SAY so in warnings/progress (honest fallback, never hidden).
"""

from __future__ import annotations

import logging
from typing import Any

import tools.jobs_api as jobs_api
from prompts.prompts import FETCH_PROMPT
from state import AgentState
from tools.jobs_api import search_jobs

logger = logging.getLogger(__name__)

PERMANENT_ERROR_KINDS = {"auth", "call_cap", "bad_request"}


def _call_key(args: dict[str, Any]) -> tuple:
    """Identity of a search, used to skip duplicates (e.g. on broadened re-fetches)."""
    return (
        str(args.get("job_title", "")).strip().lower(),
        str(args.get("location") or "").strip().lower(),
        int(args.get("max_days_old") or 0),
    )


def already_covered(args: dict[str, Any], previous_calls: list[dict[str, Any]]) -> bool:
    """
    Skip a search if an earlier successful search with the same title/location/days
      - already got everything Adzuna had (returned < its max_results), or
      - already asked for at least as many results.
    A bigger max_results after "deepen" broadening is NOT skipped.
    """
    key = _call_key(args)
    wanted = int(args.get("max_results") or 0)
    for prev in previous_calls:  # log entries hold args flat
        if prev.get("error") or _call_key(prev) != key:
            continue
        if prev.get("returned", 0) < int(prev.get("max_results") or 0):
            return True  # exhausted: asking again can't find more
        if int(prev.get("max_results") or 0) >= wanted:
            return True
    return False


def validate_tool_call(call: dict[str, Any], plan: dict[str, Any]) -> str | None:
    """Return a rejection reason, or None if the call matches the plan."""
    if call.get("name") != "search_jobs":
        return f"unknown tool '{call.get('name')}'"
    args = call.get("args") or {}
    allowed_titles = {t.lower() for t in plan["title_variants"]}
    if str(args.get("job_title", "")).strip().lower() not in allowed_titles:
        return f"title '{args.get('job_title')}' is not in the plan"
    if str(args.get("country_code", "")).strip().lower() != plan["country_code"]:
        return f"country '{args.get('country_code')}' differs from the plan ({plan['country_code']})"
    if (str(args.get("location") or "").strip().lower() or None) != ((plan["location"] or "").lower() or None):
        return f"location '{args.get('location')}' differs from the plan ({plan['location']})"
    return None


def _planned_calls(plan: dict[str, Any]) -> list[dict[str, Any]]:
    """Fallback: tool calls built directly from the plan."""
    return [
        {
            "name": "search_jobs",
            "id": f"plan_call_{i}",
            "type": "tool_call",
            "args": {
                "job_title": title,
                "country_code": plan["country_code"],
                "location": plan["location"] or "",
                "max_results": plan["per_title_limit"],
                "max_days_old": plan["max_days_old"],
            },
        }
        for i, title in enumerate(plan["title_variants"])
    ]


def fetch_jobs_node(state: AgentState, llm) -> dict:
    out: dict = {"progress": [], "warnings": [], "errors": [], "raw_postings": [], "api_calls": []}
    plan = state.get("search_plan")
    if not plan or not plan.get("title_variants"):
        out["errors"].append("fetch_jobs: no search plan - nothing to fetch.")
        return out

    # New run (not a broadening retry): reset the per-run API call counter.
    if state.get("search_retry_count", 0) == 0 and not state.get("api_calls"):
        try:
            jobs_api.get_client().start_run()
        except Exception as exc:  # noqa: BLE001 - e.g. missing Adzuna keys
            out["errors"].append(f"Jobs API not available: {exc}")
            out["progress"].append("fetch_jobs: stopped - jobs API not configured")
            out["search_blocked"] = True
            return out

    # ---- 1-2. Let the model decide the tool calls ----
    decided_by = "model"
    try:
        llm_with_tools = llm.bind_tools([search_jobs])
        ai_msg = llm_with_tools.invoke(FETCH_PROMPT.format_messages(
            titles=", ".join(plan["title_variants"]),
            country_code=plan["country_code"],
            location=plan["location"] or "(empty = whole country)",
            max_days_old=plan["max_days_old"],
            per_title_limit=plan["per_title_limit"],
        ))
        proposed = list(getattr(ai_msg, "tool_calls", None) or [])
    except Exception as exc:  # noqa: BLE001
        out["errors"].append(f"Tool-calling LLM failed: {type(exc).__name__}: {exc}")
        proposed = []

    # ---- 3. Validate ----
    approved = []
    for call in proposed:
        reason = validate_tool_call(call, plan)
        if reason:
            out["warnings"].append(f"Rejected model tool call {call.get('args')}: {reason}")
        else:
            # Enforce limits from the plan even if the model chose others
            call["args"]["max_results"] = min(int(call["args"].get("max_results") or plan["per_title_limit"]),
                                              plan["per_title_limit"])
            call["args"]["max_days_old"] = plan["max_days_old"]
            approved.append(call)

    if not approved:
        decided_by = "plan fallback"
        out["warnings"].append("The model made no valid tool calls; searched every planned title directly.")
        approved = _planned_calls(plan)

    # Skip searches already done in this run (relevant after broadening)
    unique_calls = [c for c in approved if not already_covered(c["args"], state.get("api_calls", []))]
    # also drop duplicates inside this batch
    seen: set = set()
    unique_calls = [c for c in unique_calls if not (_call_key(c["args"]) in seen or seen.add(_call_key(c["args"])))]

    # ---- 4. Execute ----
    for call in unique_calls:
        tool_msg = search_jobs.invoke(call)          # returns a ToolMessage
        artifact = tool_msg.artifact or {}
        postings = artifact.get("postings", [])
        meta = artifact.get("meta", {})
        out["raw_postings"].extend(postings)
        out["api_calls"].append({
            **call["args"],
            "decided_by": decided_by,
            "returned": len(postings),
            "total_available": meta.get("total_available"),
            "http_calls": meta.get("api_calls"),
            "error": meta.get("error"),
            "error_kind": meta.get("error_kind"),
            "retry_round": state.get("search_retry_count", 0),
        })
        if meta.get("error"):
            out["warnings"].append(f"search_jobs('{call['args']['job_title']}') error: {meta['error']}")
        if meta.get("error_kind") in PERMANENT_ERROR_KINDS:
            out["errors"].append(f"Stopping further searches: {meta.get('error')}")
            out["search_blocked"] = True
            break

    out["progress"].append(
        f"fetch_jobs ({decided_by}): {len(unique_calls)} search(es), {len(out['raw_postings'])} postings fetched"
        + (f", {len(approved) - len(unique_calls)} already-done search(es) skipped" if len(approved) != len(unique_calls) else "")
    )
    return out

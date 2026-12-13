"""
nodes/cleaning.py - deduplicate + keep only relevant postings.

Runs after every fetch (including broadened re-fetches). It always rebuilds
unique_postings from ALL raw_postings, so nothing is ever counted twice.

Relevance decisions are cached per title in state["title_relevance"], so a
broadened re-fetch doesn't pay for the same LLM judgement again.
"""

from __future__ import annotations

import logging

from prompts.prompts import RELEVANCE_PROMPT
from schemas.relevance import RelevanceJudgement
from state import AgentState
from utils.deduplication import deduplicate
from utils.relevance import classify_title

logger = logging.getLogger(__name__)

LLM_CHUNK = 60  # titles per LLM relevance call


def _judge_borderline(titles: list[str], state: AgentState, llm) -> tuple[dict[str, dict], list[str]]:
    """Ask the LLM about borderline titles. On failure, exclude them (conservative) and warn."""
    decisions: dict[str, dict] = {}
    warnings: list[str] = []
    plan = state.get("search_plan") or {}
    for i in range(0, len(titles), LLM_CHUNK):
        chunk = titles[i:i + LLM_CHUNK]
        try:
            chain = RELEVANCE_PROMPT | llm.with_structured_output(RelevanceJudgement)
            result = chain.invoke({
                "role": state.get("role"),
                "variants": ", ".join(plan.get("title_variants", [])),
                "titles": "\n".join(f"- {t}" for t in chunk),
            })
            if not isinstance(result, RelevanceJudgement):
                raise ValueError("no structured result")
            kept = {t.strip().lower() for t in result.relevant_titles}
            for t in chunk:
                decisions[t] = {"relevant": t.lower() in kept, "method": "llm"}
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"Relevance LLM failed ({type(exc).__name__}); excluded {len(chunk)} borderline title(s).")
            for t in chunk:
                decisions[t] = {"relevant": False, "method": "llm_failed"}
    return decisions, warnings


def deduplicate_node(state: AgentState, llm) -> dict:
    out: dict = {"progress": [], "warnings": []}
    raw = state.get("raw_postings", [])
    unique, duplicates = deduplicate(raw)

    role = state.get("role") or ""
    variants = (state.get("search_plan") or {}).get("title_variants", [])
    cache: dict[str, dict] = dict(state.get("title_relevance", {}))

    borderline = []
    for title in dict.fromkeys(p["title"] for p in unique):  # unique titles, stable order
        if title in cache:
            continue
        label = classify_title(title, role, variants)
        if label == "borderline":
            borderline.append(title)
        else:
            cache[title] = {"relevant": label == "relevant", "method": "rule"}

    if borderline:
        decisions, warns = _judge_borderline(borderline, state, llm)
        cache.update(decisions)
        out["warnings"].extend(warns)

    relevant = [p for p in unique if cache[p["title"]]["relevant"]]
    excluded = [p for p in unique if not cache[p["title"]]["relevant"]]
    methods = [cache[t]["method"] for t in dict.fromkeys(p["title"] for p in unique)]

    out.update(
        unique_postings=relevant,
        duplicates_removed=duplicates,
        title_relevance=cache,
        relevance_summary={
            "fetched": len(raw),
            "duplicates_removed": duplicates,
            "unique": len(unique),
            "irrelevant_removed": len(excluded),
            "relevant": len(relevant),
            "titles_decided_by_rule": methods.count("rule"),
            "titles_decided_by_llm": methods.count("llm"),
            "titles_llm_failed": methods.count("llm_failed"),
            "excluded_title_examples": list(dict.fromkeys(p["title"] for p in excluded))[:10],
        },
    )
    out["progress"].append(
        f"deduplicate: {len(raw)} fetched -> {duplicates} duplicates removed -> "
        f"{len(excluded)} off-target removed -> {len(relevant)} relevant unique postings"
        + (f" ({len(borderline)} borderline title(s) judged by LLM)" if borderline else "")
    )
    return out

"""
nodes/analysis.py - batch analysis + merge.

batch_analysis_node
  - <= 200 postings: one batch. > 200: batches of 100 (sequential, reliable).
  - Per batch: deterministic skill + demand counts (Python), and ONE LLM call that
    suggests extra skills our dictionary doesn't know.
  - Every LLM-suggested skill is then COUNTED BY TEXT MATCH in the batch. If it doesn't
    appear in at least 2 postings, it is dropped. So the LLM can propose, but only text
    evidence counts -> no invented skills.
  - Only trimmed snippets go to the LLM (token budget).

merge_analysis_node
  - Sums the per-batch counters. Each posting is in exactly one batch -> no double counting.
  - Percentages are recomputed on the merged total.
  - Salary statistics are computed ONCE on the full set: medians/percentiles of batches
    cannot be averaged correctly.
"""

from __future__ import annotations

import logging
from collections import Counter
from datetime import datetime, timezone
from typing import Any

from prompts.prompts import SKILLS_PROMPT
from schemas.analysis import BatchSkillSuggestions
from state import AgentState
from utils.demand import demand_counts
from utils.salary import analyse_salaries
from utils.skills import SKILL_ALIASES, count_skills, extract_skills, skill_pattern

logger = logging.getLogger(__name__)

BATCH_THRESHOLD = 200   # analyse in batches when there are more than 200 postings
BATCH_SIZE = 100
SNIPPET_CHARS = 300     # per posting sent to the LLM
MIN_LLM_SKILL_POSTINGS = 2
TOP_N = 10


def make_batches(postings: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    if len(postings) <= BATCH_THRESHOLD:
        return [postings]
    return [postings[i:i + BATCH_SIZE] for i in range(0, len(postings), BATCH_SIZE)]


def _suggest_skills(batch: list[dict[str, Any]], role: str, llm) -> tuple[dict[str, list[str]], list[str]]:
    """LLM proposes skills; Python verifies each by text match. Returns ({skill: ids}, warnings)."""
    with_text = [p for p in batch if p.get("description")]
    if not with_text:
        return {}, []
    snippets = "\n".join(f"{p['job_id']}: {p['title']}. {p['description'][:SNIPPET_CHARS]}" for p in with_text)
    try:
        chain = SKILLS_PROMPT | llm.with_structured_output(BatchSkillSuggestions)
        result = chain.invoke({"role": role, "known_skills": ", ".join(SKILL_ALIASES), "snippets": snippets})
        if not isinstance(result, BatchSkillSuggestions):
            raise ValueError("no structured result")
    except Exception as exc:  # noqa: BLE001
        return {}, [f"Skill-suggestion LLM failed ({type(exc).__name__}); dictionary skills only for this batch."]

    verified: dict[str, list[str]] = {}
    known_lower = {k.lower() for k in SKILL_ALIASES}
    for suggestion in result.skills[:10]:
        name = " ".join(suggestion.skill.split())[:60]
        if not name or name.lower() in known_lower or extract_skills(name):
            continue  # already covered by the dictionary
        pattern = skill_pattern(name)
        ids = [p["job_id"] for p in batch if pattern.search(f"{p.get('title', '')} {p.get('description', '')}")]
        if len(ids) >= MIN_LLM_SKILL_POSTINGS:
            verified[name] = ids
    return verified, []


def batch_analysis_node(state: AgentState, llm) -> dict:
    postings = state.get("unique_postings", [])
    batches = make_batches(postings)
    as_of = datetime.now(timezone.utc).isoformat()
    out: dict = {"batch_results": [], "progress": [], "warnings": []}

    for i, batch in enumerate(batches, start=1):
        skills = count_skills(batch)
        llm_skills, warns = _suggest_skills(batch, state.get("role") or "", llm) if batch else ({}, [])
        out["warnings"].extend(warns)
        out["batch_results"].append({
            "batch": i,
            "n": len(batch),
            "job_ids": [p.get("job_id") for p in batch],
            "with_description": skills["with_description"],
            "skill_ids": skills["skill_ids"],
            "llm_skill_ids": llm_skills,
            "demand": demand_counts(batch, datetime.fromisoformat(as_of)),
            "as_of": as_of,
        })
    out["progress"].append(
        f"batch_analysis: {len(postings)} postings in {len(batches)} batch(es)"
        + (f" of up to {BATCH_SIZE}" if len(batches) > 1 else "")
    )
    return out


# --------------------------------------------------------------------------
def _merge_ids(results: list[dict], key: str) -> dict[str, list[str]]:
    merged: dict[str, list[str]] = {}
    for r in results:
        for skill, ids in r[key].items():
            merged.setdefault(skill, []).extend(ids)
    return {k: list(dict.fromkeys(v)) for k, v in merged.items()}  # de-dupe ids defensively


def _skill_table(skill_ids: dict[str, list[str]], n: int, method: str) -> list[dict[str, Any]]:
    rows = [{"skill": s, "count": len(ids), "pct": round(100 * len(ids) / n, 1) if n else 0.0,
             "method": method, "evidence_job_ids": ids[:10]} for s, ids in skill_ids.items()]
    return sorted(rows, key=lambda r: (-r["count"], r["skill"]))


def _sum_counters(results: list[dict], field: str) -> Counter:
    total = Counter()
    for r in results:
        total.update(r["demand"][field])
    return total


def merge_analysis_node(state: AgentState) -> dict:
    results = state.get("batch_results", [])
    postings = state.get("unique_postings", [])
    n = sum(r["n"] for r in results)
    with_desc = sum(r["with_description"] for r in results)

    employers = _sum_counters(results, "employers")
    titles = _sum_counters(results, "titles")
    demand = {
        "unique_relevant_postings": n,
        "recency": dict(_sum_counters(results, "recency")),
        "postings_by_week": dict(sorted(_sum_counters(results, "weeks").items())),
        "top_employers": [{"employer": e, "postings": c} for e, c in employers.most_common(TOP_N)],
        "distinct_employers": len(employers),
        "unknown_employer_postings": sum(r["demand"]["unknown_employer"] for r in results),
        "top_titles": [{"title": t, "postings": c} for t, c in titles.most_common(TOP_N)],
        "work_modes": dict(_sum_counters(results, "work_modes")),
        "seniority_in_titles": dict(_sum_counters(results, "seniority")),
    }

    dictionary_skills = _skill_table(_merge_ids(results, "skill_ids"), n, "dictionary match")
    llm_skills = _skill_table(_merge_ids(results, "llm_skill_ids"), n, "LLM-suggested, verified by text match")

    notes = ["Adzuna returns only a description snippet, so skill counts are a lower bound."]
    if n and with_desc < n:
        notes.append(f"{n - with_desc} of {n} postings had no description; only their titles were searched for skills.")
    requested_mode = state.get("work_mode") or "any"
    if n and requested_mode != "any":
        share = round(100 * demand["work_modes"].get(requested_mode, 0) / n, 1)
        notes.append(f"{share}% of postings explicitly mention '{requested_mode}' work "
                     f"({demand['work_modes'].get('not stated', 0)} don't state a work mode).")

    merged = {
        "n_postings": n,
        "n_batches": len(results),
        "as_of": results[0]["as_of"] if results else None,
        "demand": demand,
        "skills": {"n_postings": n, "with_description": with_desc,
                   "dictionary": dictionary_skills[:20], "llm_suggested": llm_skills[:10]},
        "salary": analyse_salaries(postings, state.get("currency")),   # once, on the full set
        "data_notes": notes,
    }
    top = ", ".join(f"{s['skill']} {s['pct']}%" for s in dictionary_skills[:3]) or "none"
    return {
        "merged_analysis": merged,
        "progress": [f"merge_analysis: {n} postings from {len(results)} batch(es); "
                     f"{len(employers)} employers; top skills: {top}"],
    }

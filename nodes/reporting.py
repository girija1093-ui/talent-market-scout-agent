"""
nodes/reporting.py - write, validate and save the market brief.

generate_brief_node
  1. Python computes facts (utils/facts.py), the hiring outlook (utils/outlook.py)
     and the recommendations (title, salary band, skills).
  2. The LLM writes ONLY words: summary, insight sentences (each citing a fact_id),
     and the recommendation explanation  -> BriefDraft (structured output).
  3. Python assembles the MarketBrief dict: numbers, confidence and evidence come
     from the facts, never from the LLM.

validate_output_node  (decision #3 in the graph)
  - Pydantic validation of the full MarketBrief
  - every insight must cite an existing fact_id
  - every number in the LLM's text must exist in the facts/recommendations/outlook
    (catches invented or converted numbers)
  - on failure: retry generate once WITH the error messages; then a deterministic
    fallback brief (always valid). Never crash, never ship an invalid brief.
  - on success: render brief.md FROM the validated object, write brief.json,
    brief.md and run_notes.md to outputs/<request_id>/.
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from prompts.prompts import BRIEF_PROMPT
from schemas.report import BriefDraft, MarketBrief
from state import AgentState
from utils.demand import title_seniority
from utils.relevance import core_tokens
from utils.confidence import CONFIDENCE_RULES, compensation_confidence, from_sample, skills_confidence
from utils.facts import build_facts
from utils.outlook import hiring_outlook
from utils.render import render_markdown, render_run_notes

logger = logging.getLogger(__name__)

MAX_BRIEF_ATTEMPTS = 2   # LLM attempts before the deterministic fallback
INSIGHT_PRIORITY = ["F_VOLUME", "F_SALARY", "F_SKILL_1", "F_EMPLOYERS", "F_DISCLOSURE",
                    "F_SKILL_2", "F_WORK_MODE", "F_SALARY_GAP", "F_SKILL_3", "F_SENIORITY",
                    "F_SKILL_EXTRA", "F_NO_DATA"]
_NUM_RE = re.compile(r"(?<![A-Za-z_])\d[\d,]*(?:\.\d+)?")


def output_root() -> Path:
    return Path(os.getenv("OUTPUT_DIR", "outputs"))


# --------------------------------------------------------------------------
# Deterministic building blocks
# --------------------------------------------------------------------------
SENIORITY_TO_TITLE_LEVEL = {"entry": "entry", "mid": "mid / unspecified", "senior": "senior",
                            "executive": "leadership", "any": "mid / unspecified"}


def recommend_title(state: AgentState) -> str:
    """
    Most common title among postings at the REQUESTED seniority, grouped by core words.
    Live 12-12: "Senior Data Analyst" was recommended for a request with no seniority.
    """
    role = state.get("role") or ""
    level = SENIORITY_TO_TITLE_LEVEL.get(state.get("seniority") or "any", "mid / unspecified")
    titles = Counter(p["title"] for p in state.get("unique_postings", []) if title_seniority(p["title"]) == level)
    if not titles:
        return role
    groups: dict[str, Counter] = {}
    for t, c in titles.items():
        groups.setdefault(" ".join(core_tokens(t)), Counter())[t] += c
    top_core, top_group = max(groups.items(), key=lambda kv: sum(kv[1].values()))
    if top_core == " ".join(core_tokens(role)) and level == "mid / unspecified":
        return role                                  # the plain role name is clearest
    best, count = top_group.most_common(1)[0]
    return best if sum(top_group.values()) >= 2 else role


def build_recommendations(state: AgentState) -> dict[str, Any]:
    merged = state["merged_analysis"]
    sal, skills = merged["salary"], merged["skills"]
    title = recommend_title(state)

    band = None
    basis = sal.get("headline_basis")
    if basis:
        st = sal["stated_stats"] if basis == "employer_stated" else sal["predicted_stats"]
        band = {"low": st["p25"], "high": st["p75"], "currency": sal["currency"],
                "basis": "middle 50% of employer-stated salaries" if basis == "employer_stated"
                else "middle 50% of Adzuna-predicted salaries (estimate)"}

    picks = [r["skill"] for r in skills["dictionary"] if r["count"] >= 2][:5]
    picks += [r["skill"] for r in skills["llm_suggested"] if r["count"] >= 3][:1]
    return {"job_title": title, "salary_band": band, "skills_to_emphasize": picks}


def _numbers(text: str) -> list[float]:
    out = []
    for m in _NUM_RE.findall(text or ""):
        try:
            out.append(float(m.replace(",", "")))
        except ValueError:
            pass
    return out


def allowed_numbers(facts, outlook, recs) -> set[float]:
    text = " ".join(f["statement"] + " " + (f["caveat"] or "") for f in facts)
    text += " " + outlook["reason"] + " " + json.dumps(recs)
    allowed = set(_numbers(text))
    allowed.update({14, 25, 30, 50, 60, 75, 90, 100, datetime.now(timezone.utc).year})
    return allowed


def unsupported_numbers(text: str, allowed: set[float]) -> list[float]:
    """Numbers > 10 that don't match any allowed number (small rounding tolerated)."""
    return [x for x in _numbers(text)
            if x > 10 and not any(abs(x - a) <= max(0.5, 0.005 * a) for a in allowed)]


def _evidence(job_ids: list[str], by_id: dict[str, dict]) -> list[dict]:
    refs = []
    for jid in job_ids[:5]:
        p = by_id.get(jid)
        if p:
            refs.append({"job_id": jid, "title": p.get("title", ""), "company": p.get("company", ""),
                         "url": p.get("redirect_url"), "posted": p.get("created")})
    return refs


def _fallback_texts(state: AgentState, facts, outlook, recs) -> dict[str, Any]:
    merged = state["merged_analysis"]
    n = merged["n_postings"]
    plan = state.get("search_plan") or {}
    where = plan.get("location") or state.get("location") or "the searched area"
    role = state.get("role") or "this role"
    days = plan.get("max_days_old", 30)
    sal = merged["salary"]
    if n == 0:
        summary = (f"No relevant {role} postings were found in {where} in the last {days} days. "
                   f"No demand, salary or skills statistics can be given from this search.")
    else:
        s1 = (f"We found {n} unique relevant {role} postings in {where} from "
              f"{merged['demand']['distinct_employers']} employers in the last {days} days.")
        f_sal = next((f for f in facts if f["fact_id"] == "F_SALARY"), None)
        s2 = f_sal["statement"] if f_sal else f"Only {sal['disclosure_pct']}% of postings state a salary."
        summary = f"{s1} {s2} The hiring outlook is {outlook['rating']}."
    by_id = {f["fact_id"]: f for f in facts}
    chosen = [by_id[fid] for fid in INSIGHT_PRIORITY if fid in by_id][:5]
    return {
        "summary": summary,
        "insights": [{"fact_id": f["fact_id"], "finding": f["statement"], "caveat": f["caveat"]} for f in chosen],
        "recommendation_explanation": (
            f"The title is the most common one in the matching postings, the band reflects the middle 50% of "
            f"observed salaries, and the skills are those mentioned most often."
            if recs["salary_band"] else
            "The title is the most common one in the matching postings and the skills are those mentioned most "
            "often; there were too few salaries to recommend a band."),
    }


def _run_notes(state: AgentState, source: str, extra_assumptions: list[str], outlook) -> dict[str, Any]:
    merged = state["merged_analysis"]
    rs = state.get("relevance_summary") or {}
    calls = state.get("api_calls", [])
    hist = state.get("clarification_history", [])
    sal = merged["salary"]
    limitations = list(dict.fromkeys(merged["data_notes"] + sal["notes"] + [
        "Job postings show employer demand; they do not measure the number of available candidates.",
        "Adzuna does not provide salary currency or pay period; currency follows the country.",
    ] + [w for w in state.get("warnings", []) if "small sample" in w]))
    return {
        "request_id": state.get("request_id", ""),
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "original_request": state.get("original_request", ""),
        "clarification_questions": [h["question"] for h in hist],
        "clarification_answers": [{"question": h["question"], "answer": h["answer"]} for h in hist],
        "search_titles": list(dict.fromkeys(c["job_title"] for c in calls)),
        "search_locations": list(dict.fromkeys(c.get("location") or "whole country" for c in calls)),
        "api_searches": len(calls),
        "api_results_fetched": len(state.get("raw_postings", [])),
        "duplicates_removed": state.get("duplicates_removed", 0),
        "off_target_removed": rs.get("irrelevant_removed", 0),
        "unique_postings_analysed": merged["n_postings"],
        "batches": merged["n_batches"],
        "broadening_retries": state.get("search_retry_count", 0),
        "broadening_reasons": state.get("broaden_reasons", []),
        "assumptions": list(dict.fromkeys(state.get("assumptions", []) + sal["assumptions"]
                                          + outlook["assumptions"] + extra_assumptions)),
        "confidence_rules": CONFIDENCE_RULES,
        "data_limitations": limitations,
        "errors": list(dict.fromkeys(e for e in state.get("errors", []) if e)),
        "warnings": list(dict.fromkeys(w for w in state.get("warnings", []) if w)),
        "brief_source": source,
    }


def assemble_brief(state: AgentState, facts, outlook, recs, texts: dict, source: str) -> dict[str, Any]:
    merged = state["merged_analysis"]
    d, sk, sal = merged["demand"], merged["skills"], merged["salary"]
    by_fact = {f["fact_id"]: f for f in facts}
    by_id = {p.get("job_id"): p for p in state.get("unique_postings", [])}
    basis = sal.get("headline_basis")
    st = (sal["stated_stats"] if basis == "employer_stated" else sal["predicted_stats"]) if basis else None

    insights = []
    for draft in texts["insights"]:
        fact = by_fact.get(draft["fact_id"])
        if not fact:
            continue  # unknown ids are reported by the validator
        insights.append({"fact_id": fact["fact_id"], "finding": draft["finding"],
                         "confidence": fact["confidence"],                       # from code, not the LLM
                         "supporting_postings": fact["supporting_postings"],     # from code
                         "evidence": _evidence(fact["evidence_job_ids"], by_id),  # from code
                         "caveat": draft.get("caveat") or fact["caveat"]})

    loc = (state.get("search_plan") or {}).get("location") or state.get("location") or ""
    return {
        "role": state.get("role") or "",
        "location": loc or (state.get("country_code") or "").upper(),
        "country_code": state.get("country_code") or "",
        "seniority": state.get("seniority") or "any",
        "work_mode": state.get("work_mode") or "any",
        "summary": texts["summary"],
        "demand": {
            "unique_relevant_postings": d["unique_relevant_postings"], "recency": d["recency"],
            "postings_by_week": d["postings_by_week"], "top_employers": d["top_employers"],
            "distinct_employers": d["distinct_employers"], "top_titles": d["top_titles"],
            "work_modes": d["work_modes"], "confidence": from_sample(d["unique_relevant_postings"]),
        },
        "compensation": {
            "basis": basis, "currency": sal["currency"], "pay_period": "annual",
            "median": st["median"] if st else None, "p25": st["p25"] if st else None,
            "p75": st["p75"] if st else None, "lowest_midpoint": st["min"] if st else None,
            "highest_midpoint": st["max"] if st else None,
            "salary_records_used": st["n"] if st else 0,
            "employer_stated_records": sal["employer_stated"], "predicted_records": sal["predicted"],
            "disclosure_pct": sal["disclosure_pct"], "confidence": compensation_confidence(sal),
            "notes": sal["notes"],
        },
        "skills": {
            "postings_analysed": sk["n_postings"], "postings_with_description": sk["with_description"],
            "top_skills": sk["dictionary"][:12], "model_suggested_skills": sk["llm_suggested"][:5],
            "confidence": skills_confidence(sk["with_description"]),
        },
        "insights": insights,
        "recommendations": {**recs, "explanation": texts["recommendation_explanation"]},
        "hiring_outlook": outlook,
        "run_notes": _run_notes(state, source, [], outlook),
    }


# --------------------------------------------------------------------------
# Nodes
# --------------------------------------------------------------------------
def generate_brief_node(state: AgentState, llm) -> dict:
    attempt = state.get("brief_attempts", 0) + 1
    facts = build_facts(state)
    outlook = hiring_outlook(state["merged_analysis"], state.get("api_calls", []), state.get("role") or "",
                             state.get("relevance_summary"))
    recs = build_recommendations(state)
    out: dict = {"facts": facts, "brief_attempts": attempt, "progress": [], "warnings": []}

    n_insights = "3 to 5" if len(facts) >= 3 else f"all {len(facts)}"
    feedback = ""
    if state.get("validation_errors"):
        feedback = ("Your previous answer was rejected for these reasons; fix them:\n- "
                    + "\n- ".join(state["validation_errors"]))
    try:
        chain = BRIEF_PROMPT | llm.with_structured_output(BriefDraft)
        draft = chain.invoke({
            "n_insights": n_insights,
            "role": state.get("role"),
            "location": (state.get("search_plan") or {}).get("location") or state.get("location"),
            "facts": "\n".join(f"{f['fact_id']}: {f['statement']} | {f['caveat'] or '-'}" for f in facts),
            "outlook": f"{outlook['rating']} - {outlook['reason']}",
            "rec_title": recs["job_title"],
            "rec_band": (f"{recs['salary_band']['low']:,} to {recs['salary_band']['high']:,} "
                         f"{recs['salary_band']['currency']}" if recs["salary_band"] else "none (too few salaries)"),
            "rec_skills": ", ".join(recs["skills_to_emphasize"]) or "none",
            "feedback": feedback,
        })
        if not isinstance(draft, BriefDraft):
            raise ValueError("no structured result")
        texts = draft.model_dump()
        source = "llm"
    except Exception as exc:  # noqa: BLE001
        out["warnings"].append(f"Brief LLM failed ({type(exc).__name__}: {exc}); using the deterministic brief.")
        texts, source = _fallback_texts(state, facts, outlook, recs), "deterministic_fallback"

    out["brief_draft"] = texts
    out["final_brief"] = assemble_brief(state, facts, outlook, recs, texts, source)
    out["progress"].append(f"generate_brief: attempt {attempt}, text by {source}, outlook {outlook['rating']}")
    return out


def check_brief(brief: dict, draft: dict, facts: list[dict]) -> tuple[MarketBrief | None, list[str]]:
    """Return (validated brief, list of problems)."""
    problems: list[str] = []
    fact_ids = {f["fact_id"] for f in facts}
    unknown = [i["fact_id"] for i in draft.get("insights", []) if i["fact_id"] not in fact_ids]
    if unknown:
        problems.append(f"Insights cite unknown fact_ids {unknown}; use only the listed fact_ids.")
    if len(facts) >= 3 and not 3 <= len(draft.get("insights", [])) <= 5:
        problems.append(f"Give 3 to 5 insights (got {len(draft.get('insights', []))}).")

    outlook, recs = brief["hiring_outlook"], brief["recommendations"]
    allowed = allowed_numbers(facts, outlook, {k: v for k, v in recs.items() if k != "explanation"})
    texts = [draft.get("summary", ""), draft.get("recommendation_explanation", "")]
    texts += [i["finding"] + " " + (i.get("caveat") or "") for i in draft.get("insights", [])]
    bad = sorted({x for t in texts for x in unsupported_numbers(t, allowed)})
    if bad:
        problems.append(f"These numbers are not in the facts: {[f'{x:,.0f}' for x in bad]}. "
                        "Use the facts' numbers exactly; don't convert units or currencies.")

    validated = None
    try:
        validated = MarketBrief.model_validate(brief)
    except ValidationError as exc:
        problems += [f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()[:5]]
    return (validated if not problems else None), problems


def save_outputs(brief: MarketBrief, api_calls: list[dict]) -> dict[str, str]:
    folder = output_root() / (brief.run_notes.request_id or "run")
    folder.mkdir(parents=True, exist_ok=True)
    paths = {"json": folder / "brief.json", "markdown": folder / "brief.md", "run_notes": folder / "run_notes.md"}
    paths["json"].write_text(brief.model_dump_json(indent=2), encoding="utf-8")
    paths["markdown"].write_text(render_markdown(brief), encoding="utf-8")
    paths["run_notes"].write_text(render_run_notes(brief, api_calls), encoding="utf-8")
    return {k: str(v) for k, v in paths.items()}


def validate_output_node(state: AgentState) -> dict:
    facts = state.get("facts", [])
    validated, problems = check_brief(state["final_brief"], state.get("brief_draft", {}), facts)
    attempt = state.get("brief_attempts", 1)
    out: dict = {"progress": [], "warnings": [], "errors": []}

    if validated is None and attempt < MAX_BRIEF_ATTEMPTS and state["final_brief"]["run_notes"]["brief_source"] == "llm":
        out["validation_errors"] = problems
        out["progress"].append(f"validate_output: attempt {attempt} rejected ({len(problems)} problem(s)) -> retry")
        return out

    if validated is None:
        out["warnings"].append(f"Brief validation failed after {attempt} attempt(s): {problems[:3]}. "
                               "Used the deterministic brief instead.")
        outlook = hiring_outlook(state["merged_analysis"], state.get("api_calls", []), state.get("role") or "",
                             state.get("relevance_summary"))
        recs = build_recommendations(state)
        texts = _fallback_texts(state, facts, outlook, recs)
        fallback = assemble_brief(state, facts, outlook, recs, texts, "deterministic_fallback")
        fallback["run_notes"]["warnings"] += out["warnings"]
        validated = MarketBrief.model_validate(fallback)  # the fallback is built to always pass

    paths = save_outputs(validated, state.get("api_calls", []))
    out.update(final_brief=validated.model_dump(), brief_markdown=render_markdown(validated),
               output_paths=paths, validation_errors=[])
    out["progress"].append(f"validate_output: brief valid (text by {validated.run_notes.brief_source}); "
                           f"saved to {Path(paths['json']).parent}")
    return out

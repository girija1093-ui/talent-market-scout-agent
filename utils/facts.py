"""
utils/facts.py - candidate findings, computed in Python BEFORE the LLM writes anything.

Each fact has: fact_id, statement (with exact numbers), supporting_postings, confidence
(from utils/confidence.py), evidence_job_ids and an optional caveat.

The LLM later picks 3-5 facts and rewrites them as readable insights, citing the
fact_id. Python then copies supporting_postings / confidence / evidence from the fact,
so the LLM can't change the numbers behind an insight or its confidence.
"""

from __future__ import annotations

from typing import Any

from utils.deduplication import clean_company_name
from utils.demand import title_seniority

from utils.confidence import (
    compensation_confidence,
    from_sample,
    skills_confidence,
    work_mode_confidence,
)


def _fmt(x: float | int) -> str:
    return f"{x:,.0f}" if isinstance(x, (int, float)) and abs(x) >= 1000 else f"{x:g}"


def _recent_ids(postings: list[dict[str, Any]], k: int = 5) -> list[str]:
    dated = sorted((p for p in postings if p.get("created")), key=lambda p: p["created"], reverse=True)
    return [p["job_id"] for p in dated[:k] if p.get("job_id")]


def build_facts(state: dict[str, Any]) -> list[dict[str, Any]]:
    merged = state["merged_analysis"]
    postings = state.get("unique_postings", [])
    d, sk, sal = merged["demand"], merged["skills"], merged["salary"]
    n = d["unique_relevant_postings"]
    plan = state.get("search_plan") or {}
    days = plan.get("max_days_old", 30)
    where = plan.get("location") or plan.get("country_code", "").upper() or "the searched area"
    facts: list[dict[str, Any]] = []

    def add(fact_id, statement, support, confidence, evidence, caveat=None):
        facts.append({"fact_id": fact_id, "statement": statement, "supporting_postings": int(support),
                      "confidence": confidence, "evidence_job_ids": [e for e in evidence if e][:10],
                      "caveat": caveat})

    if n == 0:
        add("F_NO_DATA", f"No relevant postings were found in {where} in the last {days} days.", 0, "Low", [],
            "No analysis is possible without postings.")
        return facts

    # ---- demand ----
    recent = d["recency"].get("last 14 days", 0)
    add("F_VOLUME", f"{n} unique relevant postings were found in {where} in the last {days} days; "
        f"{recent} of them ({_fmt(round(100 * recent / n, 1))}%) were posted in the last 14 days.",
        n, from_sample(n), _recent_ids(postings),
        "Posting counts reflect employer demand, not candidate supply." if n >= 10 else
        "Small sample: treat as indicative only.")

    top3 = d["top_employers"][:3]
    if top3:
        top3_n = sum(e["postings"] for e in top3)
        names = ", ".join(f"{e['employer']} ({e['postings']})" for e in top3)
        top_names = {e["employer"] for e in top3}
        ids = [p["job_id"] for p in postings if clean_company_name(p.get("company")) in top_names]
        add("F_EMPLOYERS", f"{d['distinct_employers']} distinct employers are hiring; the top 3 ({names}) account for "
            f"{top3_n} of {n} postings ({_fmt(round(100 * top3_n / n, 1))}%).", n, from_sample(n), ids,
            f"{d['unknown_employer_postings']} postings had no employer name." if d["unknown_employer_postings"] else None)

    # Only a SPECIFIC level that is a real share is worth a finding ("mid / unspecified" is not).
    specific = {k: v for k, v in d.get("seniority_in_titles", {}).items() if k != "mid / unspecified"}
    if specific:
        label, count = max(specific.items(), key=lambda kv: kv[1])
        if count / n >= 0.25:
            ids = [p["job_id"] for p in postings if title_seniority(p.get("title", "")) == label]
            add("F_SENIORITY", f"{count} of {n} postings ({_fmt(round(100 * count / n, 1))}%) are "
                f"{label}-level by job title.", count, from_sample(n), ids,
                "Seniority is inferred from title words only.")

    modes = d.get("work_modes", {})
    not_stated = modes.get("not stated", 0)
    stated_modes = {m: c for m, c in modes.items() if m != "not stated"}
    if stated_modes:
        mode, count = max(stated_modes.items(), key=lambda kv: kv[1])
        add("F_WORK_MODE", f"'{mode}' is the most mentioned work mode ({count} of {n} postings); "
            f"{not_stated} postings don't state a work mode.", count, work_mode_confidence(n, not_stated), [],
            "Work mode is detected from posting text, which is often silent on it.")

    # ---- skills ----
    for i, row in enumerate(sk["dictionary"][:3], start=1):
        add(f"F_SKILL_{i}", f"{row['skill']} is mentioned in {row['count']} of {sk['n_postings']} postings "
            f"({_fmt(row['pct'])}%).", row["count"], skills_confidence(sk["with_description"]),
            row["evidence_job_ids"], "Counts are a lower bound: only description snippets are available.")
    if sk["llm_suggested"]:
        row = sk["llm_suggested"][0]
        add("F_SKILL_EXTRA", f"{row['skill']} (suggested by the model and verified in the text) appears in "
            f"{row['count']} of {sk['n_postings']} postings ({_fmt(row['pct'])}%).", row["count"],
            "Low" if row["count"] < 10 else "Medium", row["evidence_job_ids"],
            "Model-suggested skill, counted by exact text match.")

    # ---- compensation ----
    comp_conf = compensation_confidence(sal)
    add("F_DISCLOSURE", f"{sal['employer_stated']} of {n} postings ({_fmt(sal['disclosure_pct'])}%) state a salary; "
        f"{sal['predicted']} more carry an Adzuna-predicted salary.", n, from_sample(n), sal["evidence_job_ids"][:5],
        "Postings that publish pay may not be representative of all postings."
        if sal["disclosure_pct"] < 20 else None)

    basis = sal.get("headline_basis")
    if basis:
        st = sal["stated_stats"] if basis == "employer_stated" else sal["predicted_stats"]
        label = "employer-stated" if basis == "employer_stated" else "Adzuna-predicted (estimated)"
        add("F_SALARY", f"The median {label} salary is {_fmt(st['median'])} {sal['currency']} per year, with the "
            f"middle 50% between {_fmt(st['p25'])} and {_fmt(st['p75'])} {sal['currency']} (n={st['n']}).",
            st["n"], comp_conf, sal["evidence_job_ids"],
            "Based on Adzuna estimates, not employer offers." if basis == "adzuna_predicted" else
            ("Few postings disclose pay." if sal["disclosure_pct"] < 20 else None))
    if sal.get("stated_stats") and sal.get("predicted_stats") and sal["stated_stats"]["n"] >= 5 \
            and sal["predicted_stats"]["n"] >= 5:
        s, p = sal["stated_stats"]["median"], sal["predicted_stats"]["median"]
        add("F_SALARY_GAP", f"Employer-stated salaries (median {_fmt(s)}) differ from Adzuna-predicted ones "
            f"(median {_fmt(p)}) by {_fmt(abs(s - p))} {sal['currency']}.",
            sal["stated_stats"]["n"] + sal["predicted_stats"]["n"],
            from_sample(min(sal["stated_stats"]["n"], sal["predicted_stats"]["n"])), [],
            "Predicted salaries are model estimates.")
    return facts

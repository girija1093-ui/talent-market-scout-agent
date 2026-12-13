"""
utils/render.py - Markdown rendered FROM a validated MarketBrief (so md == json, always).
"""

from __future__ import annotations

from schemas.report import MarketBrief

BADGE = {"High": "🟢 High", "Medium": "🟡 Medium", "Low": "🔴 Low"}


def _n(x) -> str:
    return "-" if x is None else f"{x:,}"


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {i}" for i in items) if items else "- none"


def render_markdown(b: MarketBrief) -> str:
    d, c, s, r, o = b.demand, b.compensation, b.skills, b.recommendations, b.hiring_outlook
    rn = b.run_notes
    lines = [
        f"# Talent Market Brief: {b.role} — {b.location}",
        "",
        f"*Generated {rn.generated_at} · request `{rn.request_id}` · seniority: {b.seniority} · "
        f"work mode: {b.work_mode} · source: Adzuna job postings*",
        "",
        "## Summary",
        "",
        b.summary,
        "",
        f"## Hiring outlook: **{o.rating}**",
        "",
        o.reason,
        "",
        _bullets(o.assumptions),
        "",
        f"## Demand and volume ({BADGE[d.confidence]} confidence)",
        "",
        f"- **Unique relevant postings:** {d.unique_relevant_postings}",
        f"- **Distinct employers:** {d.distinct_employers}",
        "- **Recency:** " + (", ".join(f"{k}: {v}" for k, v in d.recency.items()) or "-"),
        "- **Work mode mentioned:** " + (", ".join(f"{k}: {v}" for k, v in d.work_modes.items()) or "-"),
        "",
        "| Top employers | Postings |",
        "|---|---|",
        *[f"| {e.employer} | {e.postings} |" for e in d.top_employers[:10]],
        "",
        f"## Compensation ({BADGE[c.confidence]} confidence)",
        "",
    ]
    if c.basis:
        basis = "employer-stated salaries" if c.basis == "employer_stated" else "Adzuna-PREDICTED salaries (estimates)"
        lines += [
            f"- **Basis:** {basis}, {c.salary_records_used} records, {c.currency} per year",
            f"- **Median:** {_n(c.median)} {c.currency}",
            f"- **Middle 50%:** {_n(c.p25)} – {_n(c.p75)} {c.currency}",
            f"- **Lowest / highest posting midpoint:** {_n(c.lowest_midpoint)} / {_n(c.highest_midpoint)} {c.currency}",
        ]
    else:
        lines.append("- **No reliable salary statistics** could be computed.")
    lines += [
        f"- **Salary disclosure:** {c.disclosure_pct}% of postings state a salary "
        f"({c.employer_stated_records} employer-stated, {c.predicted_records} Adzuna-predicted)",
        *[f"- *Note:* {note}" for note in c.notes],
        "",
        f"## Skills ({BADGE[s.confidence]} confidence)",
        "",
        f"Based on {s.postings_analysed} postings ({s.postings_with_description} with a description snippet). "
        "Each skill is counted once per posting.",
        "",
        "| Skill | Postings | % of postings | Method |",
        "|---|---|---|---|",
        *[f"| {k.skill} | {k.count} | {k.pct}% | {k.method} |" for k in s.top_skills[:12]],
        *[f"| {k.skill} | {k.count} | {k.pct}% | {k.method} |" for k in s.model_suggested_skills[:5]],
        "",
        "## Insights",
        "",
    ]
    for i, ins in enumerate(b.insights, start=1):
        lines += [f"{i}. **{ins.finding}**",
                  f"   - Confidence: {BADGE[ins.confidence]} · supported by {ins.supporting_postings} postings"]
        if ins.caveat:
            lines.append(f"   - Caveat: {ins.caveat}")
        if ins.evidence:
            refs = "; ".join(f"[{e.title} – {e.company}]({e.url})" if e.url else f"{e.title} – {e.company}"
                             for e in ins.evidence[:3])
            lines.append(f"   - Evidence: {refs}")
    band = (f"{r.salary_band.low:,} – {r.salary_band.high:,} {r.salary_band.currency} ({r.salary_band.basis})"
            if r.salary_band else "not enough salary data for a band")
    lines += [
        "",
        "## Recommendations",
        "",
        f"- **Job title:** {r.job_title}",
        f"- **Salary band:** {band}",
        f"- **Skills to emphasise:** {', '.join(r.skills_to_emphasize) or '-'}",
        f"- {r.explanation}",
        "",
        "## Run notes (short)",
        "",
        f"- API searches: {rn.api_searches} · results fetched: {rn.api_results_fetched} · duplicates removed: "
        f"{rn.duplicates_removed} · off-target removed: {rn.off_target_removed} · analysed: {rn.unique_postings_analysed}",
        f"- Broadening retries: {rn.broadening_retries} · batches: {rn.batches} · brief written by: {rn.brief_source}",
        "- Full details: `run_notes.md`",
        "",
    ]
    return "\n".join(lines)


def render_run_notes(b: MarketBrief, api_calls: list[dict]) -> str:
    rn = b.run_notes
    qa = [f"- **Q:** {a['question']}  \n  **A:** {a['answer'] or '(no answer)'}" for a in rn.clarification_answers]
    calls = [f"| {c.get('retry_round', 0)} | {c.get('job_title')} | {c.get('location') or 'whole country'} | "
             f"{c.get('max_days_old')} | {c.get('decided_by')} | {c.get('returned')} | {c.get('total_available')} | "
             f"{c.get('error_kind') or ''} |" for c in api_calls]
    return "\n".join([
        f"# Run notes — request `{rn.request_id}`",
        "",
        f"*Generated {rn.generated_at}*",
        "",
        "## Original request", "", f"> {rn.original_request}", "",
        "## Clarification", "", "\n".join(qa) if qa else "No clarification was needed.", "",
        "## Search", "",
        f"- Titles searched: {', '.join(rn.search_titles)}",
        f"- Locations searched: {', '.join(rn.search_locations)}",
        f"- Broadening retries: {rn.broadening_retries}",
        _bullets(rn.broadening_reasons), "",
        "| Round | Title | Location | Days | Decided by | Returned | Available | Error |",
        "|---|---|---|---|---|---|---|---|",
        *calls, "",
        "## Funnel", "",
        f"{rn.api_results_fetched} fetched → {rn.duplicates_removed} duplicates removed → "
        f"{rn.off_target_removed} off-target removed → **{rn.unique_postings_analysed} analysed** "
        f"({rn.batches} batch(es))", "",
        "## Assumptions", "", _bullets(rn.assumptions), "",
        "## Confidence rules", "", _bullets(rn.confidence_rules), "",
        "## Data limitations", "", _bullets(rn.data_limitations), "",
        "## Warnings", "", _bullets(rn.warnings), "",
        "## Errors", "", _bullets(rn.errors), "",
        f"*Brief text written by: {rn.brief_source}*", "",
    ])

"""
main.py - run the agent from the terminal (no UI needed).

Examples:
    python main.py "Data Analyst in Bangalore"
    python main.py "Engineer jobs in Texas" --answers "Software Engineer" --answers "Austin"
    python main.py "Data Analyst in Bangalore" --sample-dir samples/clear_request
    python main.py "Engineer jobs in Texas"
    python main.py --role "Data Scientist" --location "Pune" --seniority entry --work-mode onsite --currency INR

When the agent pauses, you type answers; the SAME run resumes on the same thread_id.
"""

from __future__ import annotations

import argparse
import shutil
import uuid
from pathlib import Path

from langgraph.types import Command

from config import setup_logging
from graph import build_graph
from state import initial_state


def ask_user(payload: dict, scripted: list[str]) -> dict:
    """Show the interrupt payload and collect one answer per question.
    Answers given with --answers are used first (in order), then the user is asked."""
    print(f"\n=== Agent paused: clarification round {payload['round']}/{payload['max_rounds']} ===")
    answers = []
    for i, question in enumerate(payload["questions"], start=1):
        if scripted:
            answer = scripted.pop(0)
            print(f"Q{i}. {question}\n> {answer}   (from --answers)")
        else:
            answer = input(f"Q{i}. {question}\n> ").strip()
        answers.append(answer)
    return {"answers": answers}


def print_analysis(a: dict) -> None:
    d, sk, sal = a["demand"], a["skills"], a["salary"]
    print(f"\n=== Analysis ({a['n_postings']} postings, {a['n_batches']} batch(es)) ===")
    print(f"Recency      : {d['recency']}")
    print(f"Employers    : {d['distinct_employers']} distinct; top: "
          + ", ".join(f"{e['employer']} ({e['postings']})" for e in d["top_employers"][:5]))
    print(f"Work modes   : {d['work_modes']}")
    print(f"Seniority    : {d['seniority_in_titles']}")
    print(f"Skills (n={sk['n_postings']}, {sk['with_description']} with description):")
    for row in sk["dictionary"][:8]:
        print(f"  {row['skill']:<22} {row['count']:>3} postings  {row['pct']:>5}%")
    for row in sk["llm_suggested"][:5]:
        print(f"  {row['skill']:<22} {row['count']:>3} postings  {row['pct']:>5}%   [LLM-suggested, text-verified]")
    print(f"Salary       : {sal['employer_stated']} employer-stated + {sal['predicted']} Adzuna-predicted "
          f"of {sal['postings_total']} -> disclosure {sal['disclosure_pct']}%  (headline: {sal['headline_basis']})")
    for label, key in (("employer-stated", "stated_stats"), ("Adzuna-predicted", "predicted_stats")):
        st = sal[key]
        if st:
            print(f"  {label:16} n={st['n']:<3} median {st['median']:,} | middle 50% {st['p25']:,}-{st['p75']:,} "
                  f"| midpoints {st['min']:,}-{st['max']:,} {sal['currency']}/year")
    for line in a["data_notes"] + sal["notes"]:
        print(f"  note: {line}")


def print_summary(state: dict) -> None:
    print("\n=== Run finished ===")
    for key in ("role", "location", "country_code", "seniority", "work_mode", "currency", "request_is_clear"):
        print(f"{key:18}: {state.get(key)}")
    if state.get("clarification_history"):
        print("\nClarification history:")
        for h in state["clarification_history"]:
            print(f"  Q: {h['question']}\n  A: {h['answer'] or '(blank)'}")
    plan = state.get("search_plan")
    if plan:
        print(f"\nSearch plan ({plan['source']}):")
        print(f"  titles      : {plan['title_variants']}")
        print(f"  location    : {plan['location'] or 'whole country'} ({plan['country_code']}), "
              f"last {plan['max_days_old']} days, {plan['per_title_limit']} per title")
        print(f"  broadening  : {plan['broadening_strategy']}")
        print(f"  rationale   : {plan['rationale']}")

    calls = state.get("api_calls") or []
    if calls:
        print("\nTool calls executed:")
        for c in calls:
            status = (f"ERROR ({c['error_kind']}): {str(c['error'])[:70]}" if c.get("error")
                      else f"{c['returned']} postings (available: {c['total_available']})")
            print(f"  - [round {c['retry_round']}] search_jobs('{c['job_title']}', {c['location'] or 'whole country'}, "
                  f"{c['max_days_old']}d) [decided by {c['decided_by']}] -> {status}")
        rs = state.get("relevance_summary") or {}
        if rs:
            print(f"\nFunnel: {rs['fetched']} fetched -> {rs['duplicates_removed']} duplicates removed -> "
                  f"{rs['irrelevant_removed']} off-target removed -> {rs['relevant']} relevant unique postings")
            print(f"  titles judged by rule: {rs['titles_decided_by_rule']}, by LLM: {rs['titles_decided_by_llm']}"
                  + (f", LLM failed: {rs['titles_llm_failed']}" if rs.get("titles_llm_failed") else ""))
            if rs["excluded_title_examples"]:
                print(f"  excluded examples: {rs['excluded_title_examples'][:6]}")
        for reason in state.get("broaden_reasons") or []:
            print(f"  broadened -> {reason}")
        print(f"  enough postings: {state.get('enough_postings')}  (retries used: {state.get('search_retry_count', 0)})")

        unique = state.get("unique_postings") or []

        analysis = state.get("merged_analysis")
        if analysis:
            print_analysis(analysis)

        print(f"\nSample of relevant postings ({len(unique)} total):")
        for p in unique[:5]:
            pay = (f"{p['salary_min']:,.0f}-{(p['salary_max'] or p['salary_min']):,.0f} {p['salary_currency']}"
                   + (" (predicted)" if p["salary_is_predicted"] else "")) if p["salary_min"] else "no salary"
            print(f"  * {p['title']} | {p['company']} | {p['location']} | {pay}\n    {p['redirect_url']}")

    brief = state.get("final_brief")
    if brief and state.get("output_paths"):
        o = brief["hiring_outlook"]
        print("\n=== Market brief ===")
        print(f"Summary : {brief['summary']}")
        print(f"Outlook : {o['rating']} - {o['reason']}")
        print("Insights:")
        for ins in brief["insights"]:
            print(f"  [{ins['confidence']:<6}] ({ins['supporting_postings']} postings) {ins['finding']}")
        r = brief["recommendations"]
        band = (f"{r['salary_band']['low']:,}-{r['salary_band']['high']:,} {r['salary_band']['currency']}"
                if r["salary_band"] else "n/a")
        print(f"Recommend: '{r['job_title']}', band {band}, skills {r['skills_to_emphasize']}")
        print(f"Text by : {brief['run_notes']['brief_source']}")
        print("Files   :")
        for kind, path in state["output_paths"].items():
            print(f"  {kind:10} {path}")

    for title in ("assumptions", "progress", "warnings", "errors"):
        items = state.get(title) or []
        if items:
            print(f"\n{title.capitalize()}:")
            for item in items:
                print(f"  - {item}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent (CLI)")
    parser.add_argument("request", nargs="?", default="", help="Free-text hiring request")
    parser.add_argument("--role")
    parser.add_argument("--location")
    parser.add_argument("--seniority", choices=["entry", "mid", "senior", "executive", "any"])
    parser.add_argument("--work-mode", choices=["onsite", "remote", "hybrid", "any"])
    parser.add_argument("--currency")
    parser.add_argument("--answers", action="append", default=[],
                        help="Clarification answer(s) to use in order (repeat the flag); otherwise you are asked")
    parser.add_argument("--sample-dir", help="Also copy brief.json, brief.md and run_notes.md into this folder")
    args = parser.parse_args()

    setup_logging()

    original = args.request or f"{args.role or ''} in {args.location or ''}".strip()
    request_id = uuid.uuid4().hex[:12]
    config = {"configurable": {"thread_id": request_id}}  # same id = same paused run

    graph = build_graph()
    print(f"Request : {original}\nThread  : {request_id}")

    result = graph.invoke(
        initial_state(
            request_id=request_id,
            original_request=original,
            role=args.role,
            location=args.location,
            seniority=args.seniority,
            work_mode=args.work_mode,
            currency=args.currency,
        ),
        config,
    )

    # Keep resuming while the graph is paused.
    while "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        print(f"(paused at node: {graph.get_state(config).next})")
        answers = ask_user(payload, args.answers)
        result = graph.invoke(Command(resume=answers), config)  # same thread_id -> resumes

    final = graph.get_state(config).values
    print_summary(final)

    if args.sample_dir and final.get("output_paths"):
        target = Path(args.sample_dir)
        target.mkdir(parents=True, exist_ok=True)
        for path in final["output_paths"].values():
            shutil.copy2(path, target / Path(path).name)
        print(f"\nSample saved to {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""
app.py - Streamlit UI for the Joveo Talent Market Scout Agent.

Run:  streamlit run app.py

How the human-in-the-loop pause works in a web UI:
  - Each request gets a NEW thread_id, kept in st.session_state (survives reruns).
  - The graph runs with graph.stream(...). If it stops at interrupt(), the checkpointer
    has saved the state; we show the questions and a "Resume agent" button.
  - "Resume agent" calls graph.stream(Command(resume=answers), same thread_id), so the
    SAME run continues from the clarify node - nothing is restarted.

Streamlit reruns the whole script on every click. The graph only runs inside the
branch of a form that was just submitted (form_submit_button returns True exactly once),
so a rerun never starts a second API run. The compiled graph + checkpointer live in
st.cache_resource, so paused runs survive reruns.
"""

from __future__ import annotations

import json
import uuid

import altair as alt
import pandas as pd
import streamlit as st
from langgraph.types import Command

from config import setup_logging
from state import initial_state

st.set_page_config(page_title="Joveo Talent Market Scout Agent", page_icon="📊", layout="wide")
setup_logging()

# Chart tokens (dataviz reference palette): one series -> one hue. Axis/grid colours are left
# to Streamlit's theme so the charts read well in BOTH light and dark mode.
SERIES = "#257de0"
BADGE = {"High": "🟢 High", "Medium": "🟡 Medium", "Low": "🔴 Low"}
OUTLOOK_ICON = {"Favourable": "✅", "Competitive": "⚔️", "Hard to fill": "🧩"}
CURRENCIES = ["Auto (from country)", "INR", "USD", "GBP", "EUR", "AUD", "CAD", "SGD", "NZD", "ZAR"]


# --------------------------------------------------------------------------
# Graph (built once per server process; holds the in-memory checkpointer)
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_graph():
    from graph import build_graph

    return build_graph()


def init_session() -> None:
    defaults = {"phase": "idle", "thread_id": None, "payload": None, "result": None,  # NOT "values": that is a session_state method
                "error": None, "log": [], "request_text": ""}
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def run_graph(graph_input, label: str) -> None:
    """Stream the graph, showing each node's progress line live, then record the outcome."""
    ss = st.session_state
    config = {"configurable": {"thread_id": ss.thread_id}}
    try:
        graph = get_graph()
    except Exception as exc:  # noqa: BLE001 - e.g. missing GOOGLE_API_KEY
        ss.phase, ss.error = "error", f"Setup problem: {exc}"
        return

    with st.status(label, expanded=True) as status:
        try:
            for chunk in graph.stream(graph_input, config, stream_mode="updates"):
                for node, update in chunk.items():
                    if node == "__interrupt__" or not isinstance(update, dict):
                        continue
                    for line in update.get("progress") or []:
                        ss.log.append(line)
                        status.write(f"✓ {line}")
        except Exception as exc:  # noqa: BLE001 - never show a raw traceback to the user
            ss.phase, ss.error = "error", f"{type(exc).__name__}: {exc}"
            status.update(label="The agent stopped with an error", state="error")
            return

        snapshot = graph.get_state(config)
        if snapshot.next and snapshot.interrupts:
            ss.phase, ss.payload = "paused", snapshot.interrupts[0].value
            status.update(label="Paused - the agent needs your input", state="complete", expanded=False)
        else:
            ss.phase, ss.result, ss.payload = "done", snapshot.values, None
            status.update(label="Market brief ready", state="complete", expanded=False)


# --------------------------------------------------------------------------
# Small view helpers
# --------------------------------------------------------------------------
def hbar(df: pd.DataFrame, category: str, value: str, value_title: str, tooltip: list) -> alt.Chart:
    """Horizontal bar chart: one hue, thin bars with rounded data-ends, hover tooltip."""
    return (
        alt.Chart(df)
        .mark_bar(color=SERIES, cornerRadiusEnd=4, size=14)
        .encode(
            x=alt.X(f"{value}:Q", title=value_title, axis=alt.Axis(tickCount=5)),
            y=alt.Y(f"{category}:N", sort="-x", title=None,
                    axis=alt.Axis(labelLimit=260, ticks=False, domain=False)),
            tooltip=tooltip,
        )
        .properties(height=max(120, 28 * len(df)))
    )


def vbar(df: pd.DataFrame, category: str, value: str, value_title: str, tooltip: list) -> alt.Chart:
    return (
        alt.Chart(df)
        .mark_bar(color=SERIES, cornerRadiusEnd=4, size=18)
        .encode(
            x=alt.X(f"{category}:N", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y(f"{value}:Q", title=value_title, axis=alt.Axis(tickMinStep=1)),
            tooltip=tooltip,
        )
        .properties(height=220)
    )


def money(x) -> str:
    return "–" if x is None else f"{x:,.0f}"


def password_gate() -> None:
    """
    Optional access control for a public deployment: if APP_PASSWORD is set (in .env locally,
    or in Streamlit Cloud's Secrets), visitors must enter it before the agent can use YOUR
    Gemini/Adzuna quota. Not set -> no gate (local development).
    """
    import hmac
    import os

    expected = os.getenv("APP_PASSWORD", "")
    if not expected or st.session_state.get("authenticated"):
        return
    st.title("Joveo Talent Market Scout Agent")
    with st.form("login"):
        entered = st.text_input("Access password", type="password")
        ok = st.form_submit_button("Enter")
    if ok and hmac.compare_digest(entered, expected):
        st.session_state.authenticated = True
        st.rerun()
    if ok:
        st.error("Wrong password.")
    st.stop()


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------
password_gate()
init_session()
ss = st.session_state

st.title("Joveo Talent Market Scout Agent")
st.caption(
    "Describe a hiring need. The agent asks if something is unclear, searches real job postings (Adzuna), "
    "analyses demand, pay and skills in Python, and writes an evidence-backed brief. "
    "Built with LangGraph, LangChain and Gemini."
)

# ---------------- request form ----------------
with st.form("request_form"):
    c1, c2 = st.columns(2)
    role = c1.text_input("Role", placeholder="e.g. Data Scientist")
    location = c2.text_input("Location", placeholder="e.g. Pune, India")
    c3, c4, c5 = st.columns(3)
    seniority = c3.selectbox("Seniority", ["any", "entry", "mid", "senior", "executive"])
    work_mode = c4.selectbox("Work mode", ["any", "onsite", "hybrid", "remote"])
    currency = c5.selectbox("Currency", CURRENCIES)
    extra = st.text_input("Anything else? (optional free text)",
                          placeholder="e.g. Focus on entry-level candidates and onsite roles")
    submitted = st.form_submit_button("Generate Market Brief", type="primary", width="stretch")

if submitted:
    if not (role.strip() or extra.strip()):
        st.warning("Please enter at least a role (or describe the request in the free-text box).")
    else:
        parts = [f"Find the talent market for {role.strip() or 'the role described'}"]
        if location.strip():
            parts.append(f"in {location.strip()}")
        text = " ".join(parts) + "."
        if seniority != "any":
            text += f" Focus on {seniority}-level candidates."
        if work_mode != "any":
            text += f" {work_mode.capitalize()} roles."
        if not currency.startswith("Auto"):
            text += f" Salaries in {currency}."
        if extra.strip():
            text += f" {extra.strip()}"

        # NEW request -> NEW thread_id (never mix runs in one checkpoint thread)
        ss.thread_id = uuid.uuid4().hex[:12]
        ss.phase, ss.result, ss.payload, ss.error, ss.log, ss.request_text = "running", None, None, None, [], text
        run_graph(
            initial_state(
                request_id=ss.thread_id, original_request=text, role=role.strip() or None,
                location=location.strip() or None,
                seniority=None if seniority == "any" else seniority,
                work_mode=None if work_mode == "any" else work_mode,
                currency=None if currency.startswith("Auto") else currency,
            ),
            "Running the agent…",
        )

if ss.thread_id:
    st.caption(f"Request: *{ss.request_text}* · thread `{ss.thread_id}`")

# ---------------- paused: clarification ----------------
if ss.phase == "paused" and ss.payload:
    p = ss.payload
    st.info(f"**The agent paused to ask you {len(p['questions'])} question(s)** "
            f"(round {p['round']} of {p['max_rounds']}). The run is saved; answering resumes the same run.",
            icon="⏸️")
    with st.form(f"clarify_{ss.thread_id}_{p['round']}"):
        answers = [st.text_input(q, key=f"answer_{ss.thread_id}_{p['round']}_{i}") for i, q in enumerate(p["questions"])]
        resume = st.form_submit_button("Resume Agent", type="primary")
    if resume:
        ss.phase = "running"
        run_graph(Command(resume={"answers": answers}), "Resuming the same run…")
        st.rerun()  # redraw the page for the new phase (no graph work happens on this rerun)

# ---------------- error ----------------
if ss.phase == "error":
    st.error(f"Something went wrong: {ss.error}")
    st.caption("Check your API keys in .env, your internet connection, and the free-tier limits, then try again.")

# ---------------- results ----------------
if ss.phase == "done" and ss.result:
    v = ss.result
    if v.get("stop_reason") and not v.get("final_brief"):
        st.error(f"The agent stopped: {v['stop_reason']}")
    brief = v.get("final_brief")
    if brief:
        rn, o = brief["run_notes"], brief["hiring_outlook"]

        for w in rn["warnings"]:
            st.warning(w, icon="⚠️")
        for e in rn["errors"]:
            st.error(e, icon="🛑")

        st.info(f"### {OUTLOOK_ICON[o['rating']]} Hiring outlook: {o['rating']}\n{o['reason']}")
        m = st.columns(5)
        m[0].metric("API results fetched", rn["api_results_fetched"])
        m[1].metric("Duplicates removed", rn["duplicates_removed"])
        m[2].metric("Off-target removed", rn["off_target_removed"])
        m[3].metric("Relevant postings analysed", rn["unique_postings_analysed"])
        m[4].metric("Broadening retries", rn["broadening_retries"])

        d1, d2, d3 = st.columns(3)
        d1.download_button("⬇️ Download brief.json", json.dumps(brief, indent=2, ensure_ascii=False),
                           file_name="brief.json", mime="application/json", width="stretch")
        d2.download_button("⬇️ Download brief.md", v.get("brief_markdown", ""), file_name="brief.md",
                           mime="text/markdown", width="stretch")
        paths = v.get("output_paths") or {}
        notes_text = ""
        if paths.get("run_notes"):
            try:
                with open(paths["run_notes"], encoding="utf-8") as fh:
                    notes_text = fh.read()
            except OSError:
                notes_text = ""
        d3.download_button("⬇️ Download run_notes.md", notes_text, file_name="run_notes.md",
                           mime="text/markdown", width="stretch", disabled=not notes_text)

        tabs = st.tabs(["📄 Brief", "📈 Demand", "💰 Compensation", "🧠 Skills", "🔎 Evidence", "🧭 Search & run notes"])

        with tabs[0]:
            st.markdown(v.get("brief_markdown", ""))

        with tabs[1]:
            dem = brief["demand"]
            st.markdown(f"**{dem['unique_relevant_postings']} relevant postings** from "
                        f"**{dem['distinct_employers']} employers** · confidence {BADGE[dem['confidence']]}")
            left, right = st.columns(2)
            emp = pd.DataFrame(dem["top_employers"])
            if not emp.empty:
                left.markdown("**Top hiring employers**")
                left.altair_chart(hbar(emp, "employer", "postings", "Postings",
                                       [alt.Tooltip("employer:N", title="Employer"),
                                        alt.Tooltip("postings:Q", title="Postings")]), width="stretch")
                left.dataframe(emp, hide_index=True, width="stretch")
            weeks = pd.DataFrame([{"week of": k, "postings": c} for k, c in dem["postings_by_week"].items()])
            if not weeks.empty:
                right.markdown("**Postings by week (week starting)**")
                right.altair_chart(vbar(weeks, "week of", "postings", "Postings",
                                        [alt.Tooltip("week of:N"), alt.Tooltip("postings:Q", title="Postings")]),
                                   width="stretch")
            right.markdown("**Recency**")
            right.dataframe(pd.DataFrame([{"posted": k, "postings": c} for k, c in dem["recency"].items()]),
                            hide_index=True, width="stretch")
            right.markdown("**Work mode mentioned in the posting**")
            right.dataframe(pd.DataFrame([{"work mode": k, "postings": c} for k, c in dem["work_modes"].items()]),
                            hide_index=True, width="stretch")
            st.markdown("**Most common job titles**")
            st.dataframe(pd.DataFrame(dem["top_titles"]), hide_index=True, width="stretch")

        with tabs[2]:
            comp = brief["compensation"]
            st.markdown(f"Confidence {BADGE[comp['confidence']]} · disclosure **{comp['disclosure_pct']}%** "
                        f"({comp['employer_stated_records']} employer-stated, {comp['predicted_records']} Adzuna-predicted)")
            if comp["basis"]:
                label = "employer-stated" if comp["basis"] == "employer_stated" else "Adzuna-PREDICTED (estimates)"
                c = st.columns(4)
                c[0].metric(f"Median ({comp['currency']}/year)", money(comp["median"]))
                c[1].metric("Middle 50% from", money(comp["p25"]))
                c[2].metric("Middle 50% to", money(comp["p75"]))
                c[3].metric("Salary records used", comp["salary_records_used"])
                st.caption(f"Basis: {label}. Lowest / highest posting midpoint: "
                           f"{money(comp['lowest_midpoint'])} / {money(comp['highest_midpoint'])} {comp['currency']}.")
            else:
                st.warning("Not enough salary data for reliable statistics.")
            sal = v.get("merged_analysis", {}).get("salary", {})
            rows = [{"basis": lbl, **sal[key]} for lbl, key in (("employer-stated", "stated_stats"),
                                                                ("Adzuna-predicted", "predicted_stats")) if sal.get(key)]
            if rows:
                st.markdown("**Employer-stated vs Adzuna-predicted** (never mixed)")
                table = pd.DataFrame(rows).rename(columns={"min": "lowest midpoint", "max": "highest midpoint"})
                st.dataframe(table, hide_index=True, width="stretch",
                             column_config={c: st.column_config.NumberColumn(c, format="localized")
                                            for c in ["median", "p25", "p75", "lowest midpoint", "highest midpoint"]})
            for note in comp["notes"]:
                st.caption(f"Note: {note}")

        with tabs[3]:
            sk = brief["skills"]
            st.markdown(f"Based on **{sk['postings_analysed']} postings** ({sk['postings_with_description']} with a "
                        f"description snippet) · confidence {BADGE[sk['confidence']]} · each skill counted once per posting")
            top = pd.DataFrame(sk["top_skills"])
            if not top.empty:
                st.altair_chart(hbar(top, "skill", "pct", "% of postings mentioning the skill",
                                     [alt.Tooltip("skill:N", title="Skill"),
                                      alt.Tooltip("count:Q", title="Postings"),
                                      alt.Tooltip("pct:Q", title="% of postings", format=".1f")]), width="stretch")
                st.dataframe(top[["skill", "count", "pct", "method"]], hide_index=True, width="stretch")
            else:
                st.info("No dictionary skills were found in the description snippets.")
            if sk["model_suggested_skills"]:
                st.markdown("**Model-suggested skills** (proposed by the LLM, counted by exact text match)")
                st.dataframe(pd.DataFrame(sk["model_suggested_skills"])[["skill", "count", "pct", "method"]],
                             hide_index=True, width="stretch")

        with tabs[4]:
            st.markdown("#### Insights")
            for ins in brief["insights"]:
                with st.container(border=True):
                    st.markdown(f"**{ins['finding']}**")
                    st.caption(f"Confidence {BADGE[ins['confidence']]} · supported by {ins['supporting_postings']} postings"
                               + (f" · Caveat: {ins['caveat']}" if ins.get("caveat") else ""))
                    for ev in ins["evidence"][:3]:
                        st.markdown(f"- [{ev['title']} – {ev['company']}]({ev['url']})" if ev.get("url")
                                    else f"- {ev['title']} – {ev['company']}")
            st.markdown("#### All relevant postings")
            rows = [{"title": p["title"], "company": p["company"], "location": p.get("location"),
                     "salary": (f"{money(p['salary_min'])}–{money(p.get('salary_max') or p['salary_min'])} "
                                f"{p.get('salary_currency') or ''}" if p.get("salary_min") else ""),
                     "predicted salary": bool(p.get("salary_is_predicted")),
                     "posted": (p.get("created") or "")[:10], "link": p.get("redirect_url"), "job id": p.get("job_id")}
                    for p in v.get("unique_postings", [])]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                         column_config={"link": st.column_config.LinkColumn("link", display_text="open")})

        with tabs[5]:
            plan = v.get("search_plan") or {}
            st.markdown("#### Search plan")
            st.markdown(f"- **Titles:** {', '.join(plan.get('title_variants', []))}\n"
                        f"- **Location:** {plan.get('location') or 'whole country'} ({plan.get('country_code')}) · "
                        f"last {plan.get('max_days_old')} days · up to {plan.get('per_title_limit')} per title\n"
                        f"- **Planned by:** {plan.get('source')} · *{plan.get('rationale', '')}*")
            if rn["broadening_reasons"]:
                st.markdown("#### Why the search was broadened")
                for r in rn["broadening_reasons"]:
                    st.markdown(f"- {r}")
            st.markdown("#### Tool calls (decided by the model, validated by code)")
            calls = pd.DataFrame(v.get("api_calls", []))
            if not calls.empty:
                cols = [c for c in ["retry_round", "job_title", "location", "max_days_old", "max_results",
                                    "decided_by", "returned", "total_available", "error_kind"] if c in calls]
                st.dataframe(calls[cols], hide_index=True, width="stretch")
            if rn["clarification_answers"]:
                st.markdown("#### Clarification")
                for qa in rn["clarification_answers"]:
                    st.markdown(f"- **Q:** {qa['question']}  \n  **A:** {qa['answer'] or '(no answer)'}")
            st.markdown("#### Assumptions")
            for a in rn["assumptions"]:
                st.markdown(f"- {a}")
            st.markdown("#### Confidence rules")
            for r in rn["confidence_rules"]:
                st.markdown(f"- {r}")
            st.markdown("#### Data limitations")
            for lim in rn["data_limitations"]:
                st.markdown(f"- {lim}")
            with st.expander("Step-by-step progress log"):
                for line in v.get("progress", []):
                    st.markdown(f"- {line}")

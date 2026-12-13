# Architecture and Design Notes

## Architecture

A single LangGraph `StateGraph` with 11 nodes and a typed, documented `AgentState`
(`TypedDict`; append-only lists use `operator.add` reducers). Three conditional edges carry
the agent's decisions: **request clear?** (clarify / plan / stop), **enough relevant
postings?** (broaden, at most 2 times / analyse) and **brief valid?** (retry the LLM once /
done). Each decision is a small pure function over state, so it is unit-tested.

The core principle is **the LLM interprets, code decides**. Gemini is used where language
matters: extracting the request, proposing job-title variants, choosing tool calls, judging
borderline titles, suggesting unknown skills and wording the brief. Everything that must be
correct and reproducible is Python: routing, deduplication, salary statistics (pandas),
skill counting, confidence levels, the hiring outlook, recommendations and the final
validation. All LLM outputs are Pydantic models (structured output), never parsed free text.

The jobs API is a LangChain `@tool` bound to the model. The model decides the calls (one per
title variant); each call is validated against the plan (allowed title, same country and
location, limits) before any HTTP request. The tool returns a compact summary to the model
and the full postings as an artifact, which keeps token use low. The brief is assembled from
pre-computed **facts** (numbers + evidence ids + confidence); the LLM only picks and words
them, and a validator rejects any number that is not in the facts.

## Human-in-the-loop

`intake` decides whether the request is specific enough (a specific role; a usable location;
a state or region always triggers "whole area or a city?"). If not, `clarify` calls
`interrupt()` with 1–3 questions. The `InMemorySaver` checkpointer stores the state under the
request's `thread_id`; the CLI or the Streamlit app shows the questions and resumes with
`Command(resume={"answers": [...]})` on the same thread, so the run continues and nothing
already collected is lost. The flow loops `clarify → intake`, so vague or contradictory answers
are re-checked; after 2 rounds the agent proceeds with stated assumptions (or stops cleanly
if there is still no role). In Streamlit, the thread id lives in `st.session_state` and the
graph only runs inside a just-submitted form, so reruns never repeat API calls.

## Failure modes and how they are handled

| Failure | Handling |
|---|---|
| Ambiguous / incomplete request or answers | Clarification loop, max 2 rounds, then stated assumptions |
| Few or no postings (niche role, small city) | Broaden (fetch deeper → dates → city→state→country), max 2; then continue and disclose the small sample |
| Keyword noise and duplicates | Dedupe by id / normalised fingerprint; relevance rules + one LLM call for borderline titles |
| Missing, estimated or unit-less salaries | Excluded (never 0); stated vs predicted kept apart; period inferred and disclosed; no FX conversion |
| Adzuna timeout / 429 / 5xx | Exponential backoff with `Retry-After`; per-run call cap |
| Invalid credentials | No retry; searching stops; reported |
| Gemini 503 / quota | Library retries → fallback model → rule-based fallback that **keeps known context** |
| Malformed LLM output / invalid brief | Pydantic validation → one retry with the errors → deterministic fallback brief (always valid) |

Live testing found and fixed real issues, each with a regression test: a Gemini 503 in round 2
made the fallback reset the country (it searched "Texas" in India); a per-title limit, not the
market, capped results (added "fetch deeper"); widening dates on zero results wasted a retry;
a loose title variant let "Associate Director (ALM Actuarial)" in as an Actuarial Analyst;
generic aliases inflated skills; and raw Adzuna counts overstated demand (now scaled by the
relevance rate).

**Honest limitations:** description snippets make skill counts a lower bound; posting counts
measure demand, not candidate supply, so the outlook is directional; the in-memory checkpointer
loses paused runs on restart; there is one data source.

## What's next

Persistent checkpointer (SQLite/Postgres); full descriptions where licensing allows; a second
jobs source plus supply-side data for a real supply/demand ratio; parallel batch analysis with
LangGraph `Send`; a plan-approval pause; dated FX conversion; and trends across repeated runs.

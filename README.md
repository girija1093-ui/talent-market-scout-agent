<div align="center">

# 🔎 Talent Market Scout Agent

**An AI agent that researches a hiring market from real job postings and writes an evidence-backed brief, asking you questions when your request is unclear.**

[![Live demo](https://img.shields.io/badge/Live_demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://talent-market-scout-agent7.streamlit.app/)
[![tests](https://github.com/girija1093-ui/talent-market-scout-agent/actions/workflows/tests.yml/badge.svg)](https://github.com/girija1093-ui/talent-market-scout-agent/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-agent-1f4e8c)
![LangChain](https://img.shields.io/badge/LangChain-tools-2e7d32)
![Gemini](https://img.shields.io/badge/Google_Gemini-LLM-4285F4?logo=google&logoColor=white)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**[Try the live app →](https://talent-market-scout-agent7.streamlit.app/)** · Password
: Password@1234)

</div>

<!-- SCREENSHOT: save a screenshot of the app as docs/demo.png, then delete this comment line and the two below -->
<!--
![Talent Market Scout Agent: brief with confidence-tagged insights](docs/demo.png)
-->

---

## In 30 seconds

You type: **"Engineer jobs in Texas"**

1. 🤔 The agent notices the request is ambiguous and **pauses to ask**: *Which kind of engineer? The whole state or one city?*
2. ⏯️ You answer *"Software Engineer"* and *"Austin"*; it **resumes the same run** (LangGraph `interrupt()` + checkpointer).
3. 🔍 Gemini **decides which job searches to run** through a LangChain tool that calls the Adzuna Jobs API.
4. 🧹 It **removes duplicates and off-target postings**, and **broadens the search** (at most twice) if there aren't enough.
5. 📊 It computes **demand, salary ranges and in-demand skills in Python**, never in the LLM.
6. 📝 It writes a brief in which **every insight has a confidence level and links to the real postings** behind it, and a validator rejects any number the AI didn't get from the data.

### What a real run looks like (live data, December 2026)

| Request | Postings fetched → relevant | Highlights from the brief |
|---|---|---|
| Data Analyst, Bangalore | 226 → **39** (90 duplicates, 97 off-target removed) | Broadened once ("fetched deeper"); only 10% of postings disclose pay, so the brief **declines to invent a salary band** |
| Software Engineer, Austin (after the clarification pause) | 87 → **44** | Median employer-stated salary **$153,000** (n=17), kept separate from Adzuna's *estimated* salaries (median $138,061) |
| Actuarial Analyst, Pune | 0 in Pune → widened to Maharashtra | Honest small-sample warning instead of overconfident claims |

Full sample outputs (`brief.json`, `brief.md`, `run_notes.md`) are in [`samples/`](samples/).

---

## Engineering highlights

| | |
|---|---|
| **Agent design** | 11-node LangGraph `StateGraph` with a typed state and **3 explicit decisions**: request clear? · enough postings? · brief valid? |
| **Human-in-the-loop** | `interrupt()` + `InMemorySaver` + a `thread_id` per request; works in both the CLI and the Streamlit UI, without re-running work on page reloads |
| **Real tool calling** | The jobs API is a LangChain `@tool` bound to Gemini; **every model-proposed call is validated** before an HTTP request is made |
| **Trustworthy output** | All statistics are computed in pandas; Pydantic-validated report; any number in the LLM's text that isn't in the data is **rejected → retried → deterministic fallback** |
| **Resilience** | Exponential backoff + `Retry-After` for 429/5xx, no retries on bad credentials, a per-run API call cap, automatic **fallback LLM** when Gemini is overloaded |
| **Tested** | **104 offline tests** (fake LLM, fake HTTP, headless Streamlit `AppTest`) run on every push by **GitHub Actions** |
| **Found in live testing, fixed with regression tests** | A model outage that reset the search country; a page-size cap mistaken for "no jobs"; loose title matching; inflated demand counts |

**Stack:** Python · LangGraph · LangChain · Google Gemini · Adzuna Jobs API · Pydantic · pandas · Streamlit · Altair · pytest · GitHub Actions

---

## Problem

Recruiters need a quick, honest read of a talent market before they open a role:
how much demand there is, what employers pay and which skills they ask for.
Job boards hold that data, but it is noisy (duplicates, off-target matches,
missing or estimated salaries), and a plain LLM summary would invent numbers.

This agent:
- **asks** when a request is ambiguous ("Engineer in Texas": which engineering? whole state or a city?),
  **pauses**, and **resumes the same run** with the answers;
- **searches real postings** through a LangChain tool the model calls itself;
- **cleans** the data (deduplication, relevance filtering) and **broadens** the search when there are too few results (at most 2 times);
- computes every number **in Python** (pandas), never in the LLM;
- lets the LLM **write words only**, then validates the brief so it can't contain a number that isn't in the data;
- tags every insight with **confidence** from written rules, and links it to the **postings that support it**.

---

## Architecture

The graph below is generated from the compiled LangGraph (`graph.get_graph().draw_mermaid()`).

```mermaid
graph TD;
    __start__([start]) --> intake
    intake -. clear .-> search_planning
    intake -. unclear .-> clarify
    intake -. cannot continue .-> __end__([end])
    clarify -- "interrupt() ... Command(resume=answers)" --> intake
    search_planning --> fetch_jobs
    fetch_jobs --> deduplicate
    deduplicate --> evaluate_results
    evaluate_results -. "not enough (max 2)" .-> broaden_search
    broaden_search --> fetch_jobs
    evaluate_results -. "enough / retries used / API blocked" .-> batch_analysis
    batch_analysis --> merge_analysis
    merge_analysis --> generate_brief
    generate_brief --> validate_output
    validate_output -. "rejected (once)" .-> generate_brief
    validate_output -. valid .-> __end__
```

**Three explicit decisions** (conditional edges):

| # | Decision | Routing function | Outcomes |
|---|---|---|---|
| 1 | Is the request clear? | `route_after_intake` | clarify (pause) / plan / end |
| 2 | Are there enough relevant postings (≥ 30)? | `route_after_evaluate` | broaden (max 2) / analyse |
| 3 | Is the brief valid? | `route_after_validate` | retry LLM once / done (or deterministic fallback) |

### Nodes

| Node | What it does | LLM? |
|---|---|---|
| `intake` | Extracts role, location, country, seniority, work mode, currency (Pydantic structured output). Python decides if it is clear; a state/region always gets a location question; max 2 clarification rounds | yes |
| `clarify` | `interrupt()` with 1–3 questions; resumes with `Command(resume=...)` on the same `thread_id` | – |
| `search_planning` | LLM proposes title variants + date range (`SearchPlanDraft`); Python validates and fixes location/country | yes |
| `fetch_jobs` | Model bound to the `search_jobs` **@tool** decides the calls; every call is validated against the plan before any HTTP request | yes (tool calling) |
| `deduplicate` | Dedupe by job id / normalised title+company+location; relevance filter (rules + one batched LLM call for borderline titles) | borderline only |
| `evaluate_results` | Enough postings? Records why not | – |
| `broaden_search` | Fixed ladder: fetch deeper → 60 days → city→state→country → 90 days | – |
| `batch_analysis` | > 200 postings → batches of 100; skills, demand counts; LLM suggests extra skills that are then verified by text match | yes (suggestions) |
| `merge_analysis` | Sums batch counts; salary statistics once on the full set | – |
| `generate_brief` | Python builds facts, outlook and recommendations; LLM writes summary + insight wording citing fact ids | yes (words only) |
| `validate_output` | Pydantic + fact-id check + "no number outside the facts" check → retry once → deterministic fallback; writes the files | – |

### Key design choices

- **LLM interprets, code decides.** Clarity, routing, confidence, outlook, numbers and recommendations are computed by tested Python. The LLM handles language: understanding requests, naming job titles, judging borderline titles, wording the brief.
- **Typed state** (`state.py`): a documented `TypedDict`; append-only fields use `operator.add` reducers.
- **Human-in-the-loop**: `interrupt()` + `InMemorySaver` checkpointer + a new `thread_id` per request. Resuming re-enters the paused node; nothing before `interrupt()` has side effects.
- **Tool calling**: `@tool(response_format="content_and_artifact")`. The model sees a short summary (few tokens); the full postings go to state through `ToolMessage.artifact`. The run log records `decided_by: model` or `plan fallback` for every call.
- **Evidence traceability**: every insight carries the job ids, titles, employers, dates and URLs behind it.
- **Resilience**: Adzuna retries with exponential backoff (429/5xx/timeouts, `Retry-After`), never on 401/403; a per-run API call cap; Gemini retries, then the same call runs on a fallback model; every LLM step has a rule-based fallback that keeps already-known context.

---

## Technology stack

| Purpose | Tool |
|---|---|
| Agent graph | LangGraph 1.3 (`StateGraph`, conditional edges, `interrupt`, `Command`, `InMemorySaver`) |
| LLM framework | LangChain 1.6 (`ChatPromptTemplate`, `@tool`, `bind_tools`, `with_structured_output`, `with_fallbacks`) |
| LLM | Google Gemini via `langchain-google-genai` 4.6: `gemini-3.5-flash-lite`, fallback `gemini-3.1-flash-lite` (free tier) |
| Jobs data | Adzuna Jobs API (free developer access) |
| Validation | Pydantic 2 |
| Analysis | pandas, NumPy |
| UI | Streamlit 1.68 + Altair charts |
| Tests | pytest (offline: fake LLM, fake HTTP session, Streamlit `AppTest`) |

---

## Installation (Windows, VS Code)

Requires **Python 3.11+** (3.12 recommended).

```powershell
git clone https://github.com/girija1093-ui/talent-market-scout-agent.git
cd talent-market-scout-agent
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env      # then fill in your keys
python check_setup.py            # verifies Gemini: plain call, structured output, tool calling
```

macOS/Linux: `python3 -m venv .venv && source .venv/bin/activate`, `cp .env.example .env`.

## Environment variables

| Variable | Required | Description |
|---|---|---|
| `GOOGLE_API_KEY` | yes | Gemini key from https://aistudio.google.com/apikey |
| `GEMINI_MODEL` | no | default `gemini-3.5-flash-lite` |
| `GEMINI_FALLBACK_MODEL` | no | default `gemini-3.1-flash-lite` (used when the primary fails) |
| `LLM_TEMPERATURE` | no | leave blank (newer Gemini models use fixed sampling) |
| `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` | yes | from https://developer.adzuna.com/ |
| `ADZUNA_DEFAULT_COUNTRY` | no | default `in` |
| `HTTP_TIMEOUT_SECONDS`, `LOG_LEVEL`, `OUTPUT_DIR` | no | defaults `20`, `INFO`, `outputs` |

Secrets live only in `.env`, which is git-ignored. Keys are never printed in full or logged.

---

## Running

**Web app**

```powershell
streamlit run app.py
```

Enter a role and location → **Generate Market Brief**. If the request is ambiguous the agent pauses
with questions; answer them and click **Resume Agent**. The same run continues on the same thread.

**Command line**

```powershell
python main.py "Data Analyst in Bangalore"
python main.py "Engineer jobs in Texas"                        # answer the questions when asked
python main.py "Engineer jobs in Texas" --answers "Software Engineer" --answers "Austin"
python main.py --role "Data Scientist" --location "Pune" --seniority entry --work-mode onsite --currency INR
```

Every run writes `outputs/<request_id>/brief.json`, `brief.md` and `run_notes.md`.
`brief.md` is rendered **from** the validated JSON object, so the two always match.

**Tests** (offline: no API calls, no quota used; also run automatically by GitHub Actions)

```powershell
pytest
```

---

## Deploying (Streamlit Community Cloud, free)

The live demo runs this way: **https://talent-market-scout-agent7.streamlit.app/**


1. Push the repo to GitHub (public).
2. Go to https://share.streamlit.io → **Create app** → pick the repo, branch `main` and the file `app.py`.
3. **Advanced settings** → Python **3.12** → paste the secrets (TOML):
   ```toml
   GOOGLE_API_KEY = "..."
   ADZUNA_APP_ID = "..."
   ADZUNA_APP_KEY = "..."
   APP_PASSWORD = "choose-one"
   ```
   Root-level secrets reach the app as environment variables, so `config.py` works unchanged.
4. **Deploy**. Share the `*.streamlit.app` link **and** the password with reviewers.

`APP_PASSWORD` stops strangers from using up your free Gemini/Adzuna quota. Paused runs live in memory,
so they are lost if the app restarts or sleeps.

---

## Example runs

See [`samples/`](samples/):

| Folder | Request | What it shows |
|---|---|---|
| `samples/clear_request/` | Data Analyst, Bangalore | No pause; "fetched deeper" broadening; low salary disclosure reported honestly |
| `samples/ambiguous_request/` | Engineer, Texas → answers | Clarification pause → resume on the same thread → US postings |

Reproduce them:

```powershell
python main.py "Find the talent market for Data Analysts in Bangalore, India" --sample-dir samples/clear_request
python main.py "Find Engineer jobs in Texas" --answers "Software Engineer" --answers "Austin" --sample-dir samples/ambiguous_request
```

Live results change daily because the postings are real.

---

## How the brief stays honest

| Rule | Where |
|---|---|
| Missing salary is excluded, never 0; disclosure % and `n` are always shown | `utils/salary.py` |
| Employer-stated and Adzuna-predicted salaries are never mixed | `utils/salary.py` |
| Adzuna gives no pay period: annual if plausible, else hourly ×2080 / monthly ×12, each conversion stated | `utils/salary.py` |
| No currency conversion (no FX data) | `utils/salary.py` |
| Each skill counted once per posting; LLM-suggested skills only count if found in the text | `utils/skills.py`, `nodes/analysis.py` |
| Confidence: High ≥ 30 supporting postings, Medium 10–29, Low < 10; salary −1 level if predicted or < 20% disclosure; skills capped at Medium | `utils/confidence.py` |
| Hiring outlook is directional: posting counts measure employer **demand**, not candidate supply | `utils/outlook.py` |
| Any number in the LLM's text that isn't in the computed facts → rejected | `nodes/reporting.py` |

---

## Project structure

```
app.py              Streamlit UI
main.py             CLI runner (pause/resume in the terminal, --answers, --sample-dir)
graph.py            StateGraph, routing functions, build_graph()
state.py            AgentState (typed, documented), limits
config.py           settings from .env, build_llm() with fallback model, logging
check_setup.py      environment + Gemini capability check
nodes/              intake, clarification, planning, fetching, cleaning, evaluation, analysis, reporting
tools/jobs_api.py   Adzuna client + search_jobs @tool
schemas/            Pydantic models: intake, plan, relevance, analysis, report (MarketBrief)
prompts/prompts.py  all prompt templates
utils/              locations, deduplication, relevance, salary, skills, demand, confidence, outlook, facts, render
tests/              104 offline tests (graph, HITL, tools, analysis, reporting, UI)
docs/               ARCHITECTURE.md: design notes, failure modes, live-testing fixes
.github/workflows/  CI: runs the full test suite on every push and pull request
samples/            two sample runs
```

---

## Limitations

- **Snippets only.** Adzuna returns a short description snippet, so skill counts are a lower bound.
- **Demand, not supply.** Posting counts can't measure how many qualified candidates exist; the outlook is directional.
- **Salary data is sparse in some markets** (often < 15% disclosure in Indian postings) and has no pay period field.
- **One data source.** Adzuna coverage varies by country and city; 19 countries are supported.
- **Title-based relevance** can miss oddly named roles or word forms ("Actuary" vs "Actuarial Analyst").
- **In-memory checkpointer.** A paused run is lost if the server restarts.
- **Free tiers.** Gemini can return "503 high demand"; retries, a fallback model and deterministic fallbacks keep runs correct but sometimes less rich.

## Future improvements

- Persistent checkpointer (`SqliteSaver`/`PostgresSaver`) so paused runs survive restarts
- Fetch full job descriptions (where permitted) for complete skill extraction
- A second jobs source and supply-side data (e.g. candidate profiles) for a real supply/demand ratio
- Parallel batch analysis with LangGraph `Send`
- Approval step for the search plan (a second human-in-the-loop pause)
- Currency conversion with a dated FX source; salary trends over time

---

*Data: Adzuna Jobs API. Job postings remain the property of their publishers; links point to the original ads.*

## License

MIT - see [LICENSE](LICENSE). Design notes: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).<img width="1862" height="782" alt="image" src="https://github.com/user-attachments/assets/49c69c85-b4de-4c83-be9b-782bd5fce6c7" />

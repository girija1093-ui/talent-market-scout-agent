"""
nodes/intake.py - understand the hiring request and decide if it is clear enough.

Flow:
  1. Ask Gemini to fill an IntakeAnalysis (structured output, Pydantic).
  2. Apply deterministic checks in Python (role present? country supported?).
     The LLM gives an opinion; the final decision is made by code we can test.
  3. Return either "clear" (go to planning) or questions (go to the clarify pause).

This node runs again after every clarification round, now with the user's answers
in clarification_history. After MAX_CLARIFICATION_ROUNDS it stops asking and
proceeds with stated assumptions, so the loop can never be infinite.
"""

from __future__ import annotations

import logging
import re

from langchain_core.exceptions import OutputParserException
from pydantic import ValidationError

from config import get_settings
from prompts.prompts import INTAKE_PROMPT
from schemas.intake import IntakeAnalysis
from state import MAX_CLARIFICATION_ROUNDS, AgentState
from utils.locations import (
    country_name,
    default_currency,
    normalize_country_code,
    supported_countries_text,
)

logger = logging.getLogger(__name__)

PARSE_ATTEMPTS = 2  # retry once if the model returns malformed structured output


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _format_history(history: list[dict[str, str]]) -> str:
    if not history:
        return "(none yet)"
    return "\n".join(f"- Q: {h['question']}\n  A: {h['answer'] or '(no answer)'}" for h in history)


def _run_llm(state: AgentState, llm) -> tuple[IntakeAnalysis | None, str | None]:
    """Call Gemini for an IntakeAnalysis. Returns (analysis, error_message)."""
    chain = INTAKE_PROMPT | llm.with_structured_output(IntakeAnalysis)
    inputs = {
        "supported_countries": supported_countries_text(),
        "original_request": state.get("original_request") or "(empty)",
        "role": state.get("role") or "(empty)",
        "location": state.get("location") or "(empty)",
        "seniority": state.get("seniority") or "(empty)",
        "work_mode": state.get("work_mode") or "(empty)",
        "currency": state.get("currency") or "(empty)",
        "clarification_history": _format_history(state.get("clarification_history", [])),
    }
    last_error = None
    for attempt in range(1, PARSE_ATTEMPTS + 1):
        try:
            result = chain.invoke(inputs)
            if isinstance(result, IntakeAnalysis):
                return result, None
            last_error = f"Intake LLM returned no structured result (attempt {attempt})"
        except (OutputParserException, ValidationError) as exc:
            # Malformed output: worth one more try.
            last_error = f"Intake LLM output was malformed (attempt {attempt}): {exc}"
        except Exception as exc:  # noqa: BLE001 - quota/auth/network: retrying won't help here
            return None, f"Intake LLM call failed: {type(exc).__name__}: {exc}"
        logger.warning(last_error)
    return None, last_error


_WHOLE_AREA = re.compile(r"\b(whole|entire|all|any|anywhere|state|statewide|region|everywhere)\b", re.IGNORECASE)


def _apply_last_answer(state: AgentState, role: str | None, location: str | None) -> tuple[str | None, str | None, str | None]:
    """
    LLM unavailable after a clarification round: apply the answer only when it is
    unambiguous - exactly ONE field was missing and ONE answer was given.
    Returns (role, location, note).
    """
    missing = state.get("missing_fields") or []
    history = state.get("clarification_history") or []
    if not history or len(missing) != 1:
        return role, location, ("Clarification answers could not be interpreted without the LLM; "
                                "continued with the details already known." if history else None)
    answer = (history[-1].get("answer") or "").strip()
    if not answer or len(answer) > 60:
        return role, location, "The clarification answer was empty or too long to apply without the LLM."
    field = missing[0]
    if field.startswith("role"):
        return answer, location, f"Applied the answer '{answer}' as the role (LLM unavailable)."
    if field.startswith("location"):
        if _WHOLE_AREA.search(answer):
            return role, location, f"Answer '{answer}' read as 'search the whole of {location}' (LLM unavailable)."
        return role, answer, f"Applied the answer '{answer}' as the location (LLM unavailable)."
    return role, location, None


def _fallback_analysis(state: AgentState) -> tuple[IntakeAnalysis, str | None]:
    """
    No LLM available: keep everything already known (an earlier intake round may have
    set country_code, role, location) and only fill gaps from the form / defaults.
    Live bug 12-12: the old version replaced the known country 'us' with the default 'in'
    and searched "Texas" in India.
    """
    role, location, note = _apply_last_answer(state, state.get("role"), state.get("location"))
    known_country = normalize_country_code(state.get("country_code"))
    return IntakeAnalysis(
        role=role,
        role_is_ambiguous=False,
        location=location,
        location_scope="unknown",
        location_is_ambiguous=not location,
        country_code=known_country or get_settings().adzuna_default_country,
        seniority=state.get("seniority") or "any",
        work_mode=state.get("work_mode") or "any",
        currency=state.get("currency"),
    ), note


def _default_questions(missing: list[str], role: str | None, location: str | None) -> list[str]:
    """Used only if the LLM flagged a problem but gave no questions."""
    questions = []
    for item in missing:
        if item == "role":
            questions.append("Which job role are you hiring for?")
        elif item == "role (ambiguous)":
            questions.append(f"'{role}' covers several kinds of jobs. Which specialisation do you mean?")
        elif item == "location":
            questions.append("Which city or country should I search in?")
        elif item == "location (ambiguous)":
            questions.append(
                f"For '{location}', should I search the whole area or a specific city? If a city, which one?"
            )
        elif item == "country (no jobs data)":
            questions.append(
                f"I don't have job data for '{location}'. Which location in a supported country should I use?"
            )
    return questions[:3]


# --------------------------------------------------------------------------
# The node
# --------------------------------------------------------------------------
def intake_node(state: AgentState, llm) -> dict:
    rounds = state.get("clarification_rounds", 0)
    out: dict = {"progress": [], "warnings": [], "errors": [], "assumptions": []}

    analysis, llm_error = _run_llm(state, llm)
    if analysis is None:
        out["errors"].append(llm_error)
        analysis, note = _fallback_analysis(state)
        known = "kept the details already known" if state.get("country_code") else "used the form fields"
        out["warnings"].append(f"Intake LLM unavailable - {known} without interpretation.")
        if note:
            out["warnings"].append(note)
        if not state.get("country_code") and analysis.location:
            out["assumptions"].append(
                f"Country could not be interpreted without the LLM; assumed {country_name(analysis.country_code)}.")

    # The LLM sees the form fields AND the clarification answers, so its values win;
    # form fields are the fallback.
    role = analysis.role or state.get("role")
    location = analysis.location or state.get("location")
    country = normalize_country_code(analysis.country_code)

    # ---- Deterministic checks: what blocks the search? ----
    missing: list[str] = []
    if not role:
        missing.append("role")
    elif analysis.role_is_ambiguous:
        missing.append("role (ambiguous)")
    # Code rule: a state/region the user has never been asked about is always ambiguous
    # ("Texas" = whole state or one city?). The LLM may miss this; the rule cannot.
    region_unconfirmed = (
        bool(location)
        and analysis.location_scope == "region"
        and not state.get("clarification_history")
    )
    if not location:
        missing.append("location")
    elif analysis.location_is_ambiguous or region_unconfirmed:
        missing.append("location (ambiguous)")
    if location and country is None:
        missing.append("country (no jobs data)")

    questions = [q.strip() for q in analysis.clarification_questions if q and q.strip()][:3]
    if missing and not questions:
        questions = _default_questions(missing, role, location)
    elif region_unconfirmed and not analysis.location_is_ambiguous and len(questions) < 3:
        # LLM asked other things but not about the region: add our location question.
        questions += _default_questions(["location (ambiguous)"], role, location)

    request_is_clear = not missing
    stop_reason = None

    # ---- Loop guard: stop asking after MAX rounds ----
    if not request_is_clear and rounds >= MAX_CLARIFICATION_ROUNDS:
        if not role:
            stop_reason = "No job role was provided after the maximum clarification rounds."
        elif country is None and location:
            stop_reason = f"'{location}' is outside the countries the jobs API covers."
        else:
            if country is None:  # no location at all -> default country
                country = get_settings().adzuna_default_country
                location = country_name(country)
                out["assumptions"].append(f"No location given; searched the whole of {location}.")
            if "location (ambiguous)" in missing and analysis.location_scope == "region":
                out["assumptions"].append(
                    f"No specific city confirmed; searching the whole of {location}."
                )
            out["assumptions"].append(
                f"Proceeded after {rounds} clarification round(s) with role '{role}' and location "
                f"'{location}' because the answers did not fully resolve: {', '.join(missing)}."
            )
            request_is_clear = True

    seniority = analysis.seniority if analysis.seniority != "any" else (state.get("seniority") or "any")
    work_mode = analysis.work_mode if analysis.work_mode != "any" else (state.get("work_mode") or "any")
    currency = (analysis.currency or state.get("currency") or default_currency(country) or "").upper() or None

    if request_is_clear and not stop_reason:
        # Record the LLM's assumptions only once, when the request is final.
        out["assumptions"].extend(analysis.assumptions)
        if not (analysis.currency or state.get("currency")) and currency:
            out["assumptions"].append(f"Currency not specified; using {currency} for {country_name(country)}.")
        out["progress"].append(
            f"intake: request is clear -> role='{role}', location='{location}' ({country}), "
            f"seniority={seniority}, work_mode={work_mode}, currency={currency}"
        )
    elif stop_reason:
        out["errors"].append(stop_reason)
        out["progress"].append(f"intake: stopping - {stop_reason}")
    else:
        out["progress"].append(
            f"intake: needs clarification (round {rounds + 1}/{MAX_CLARIFICATION_ROUNDS}) - {', '.join(missing)}"
        )

    out.update(
        role=role,
        location=location,
        country_code=country,
        location_region=analysis.region if analysis.location_scope == "city" else None,
        seniority=seniority,
        work_mode=work_mode,
        currency=currency,
        request_is_clear=request_is_clear and not stop_reason,
        missing_fields=missing if not request_is_clear else [],
        clarification_questions=questions if not request_is_clear else [],
        stop_reason=stop_reason,
    )
    return out

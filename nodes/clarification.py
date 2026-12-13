"""
nodes/clarification.py - the human-in-the-loop pause.

interrupt(payload):
  - FIRST time this node runs: interrupt() stops the graph, the checkpointer saves
    the state, and invoke() returns with result["__interrupt__"] = [Interrupt(payload)].
  - When the caller sends graph.invoke(Command(resume=answers), same thread_id):
    LangGraph restarts THIS node from its first line, and this time interrupt()
    returns `answers` instead of pausing.

Because the node restarts from the top on resume, everything before interrupt()
runs twice. So nothing before interrupt() may have side effects (no API calls,
no file writes). Here we only read state before pausing - safe.
"""

from __future__ import annotations

from typing import Any

from langgraph.types import interrupt

from state import MAX_CLARIFICATION_ROUNDS, AgentState


def _normalize_answers(response: Any, questions: list[str]) -> list[dict[str, str]]:
    """
    Accept the shapes a UI/CLI might send and turn them into [{question, answer}]:
      {"answers": ["...", "..."]}   -> one answer per question (preferred)
      ["...", "..."]                -> same, as a bare list
      "Software Engineer"           -> one free-text answer covering all questions
    """
    if isinstance(response, dict):
        response = response.get("answers", response.get("answer", ""))

    if isinstance(response, (list, tuple)):
        answers = [str(a).strip() if a is not None else "" for a in response]
        answers += [""] * (len(questions) - len(answers))  # pad missing answers
        return [{"question": q, "answer": a} for q, a in zip(questions, answers)]

    text = str(response or "").strip()
    return [{"question": " | ".join(questions), "answer": text}]


def clarify_node(state: AgentState) -> dict:
    questions = state.get("clarification_questions") or ["Could you describe the role and location in more detail?"]
    round_no = state.get("clarification_rounds", 0) + 1

    # ---- PAUSE HERE. The payload is what the UI shows to the user. ----
    response = interrupt(
        {
            "type": "clarification",
            "questions": questions,
            "round": round_no,
            "max_rounds": MAX_CLARIFICATION_ROUNDS,
            "missing_fields": state.get("missing_fields", []),
        }
    )
    # ---- Execution continues here only after Command(resume=...) ----

    pairs = _normalize_answers(response, questions)
    out: dict = {
        "clarification_history": pairs,          # appended (reducer)
        "clarification_rounds": round_no,        # replaced
        "progress": [f"clarify: round {round_no} answered -> " + "; ".join(p["answer"] or "(blank)" for p in pairs)],
        "warnings": [],
    }
    if all(not p["answer"] for p in pairs):
        out["warnings"].append(f"Clarification round {round_no}: no answer was given.")
    return out

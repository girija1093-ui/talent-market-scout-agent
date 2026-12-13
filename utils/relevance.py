"""
utils/relevance.py - is a posting's title actually the role we're researching?

Adzuna matches keywords anywhere in the posting, so a "data analyst" search also
returns "Market Analyst" or "Software Engineer - Reltio". We classify each UNIQUE TITLE:

  relevant    : the title contains every core word of the role or of a planned variant
                ("Senior Data Analyst II" contains data + analyst)
  borderline  : shares the role's head noun but not all core words
                ("Fullstack Engineer" vs role "Software Engineer") -> the LLM decides
  irrelevant  : doesn't even share the head noun ("Technical Program Manager")

Deterministic rules handle the clear cases (free, testable); the LLM only judges the
grey zone, in one batched call.
"""

from __future__ import annotations

from utils.deduplication import normalize_text

SYNONYMS = {
    "developer": "engineer", "dev": "engineer", "programmer": "engineer", "engg": "engineer",
    "sr": "senior", "jr": "junior", "mgr": "manager",
}
LEVEL_WORDS = {
    "junior", "senior", "lead", "principal", "staff", "associate", "entry", "level", "trainee",
    "intern", "graduate", "i", "ii", "iii", "iv", "1", "2", "3", "4",
}
STOPWORDS = {"of", "and", "the", "in", "for", "with", "a", "an", "to", "at", "on",
             "remote", "hybrid", "onsite", "contract", "full", "time", "part"}
# "full" is a stopword only for things like "full time"; keep it for "full stack":
KEEP_PHRASES = {"full stack": "fullstack", "front end": "frontend", "back end": "backend"}


def _tokens(title: str | None) -> list[str]:
    text = normalize_text(title)
    for phrase, joined in KEEP_PHRASES.items():
        text = text.replace(phrase, joined)
    return [SYNONYMS.get(t, t) for t in text.split() if SYNONYMS.get(t, t) not in STOPWORDS]


def core_tokens(title: str | None) -> list[str]:
    """Meaningful words without seniority/level words, in order."""
    return [t for t in _tokens(title) if t not in LEVEL_WORDS]


def head_noun(role: str) -> str | None:
    """Last core word of the role: 'Data Analyst' -> 'analyst'."""
    core = core_tokens(role)
    return core[-1] if core else None


def classify_title(title: str, role: str, variants: list[str]) -> str:
    """Return 'relevant', 'borderline' or 'irrelevant'."""
    words = set(_tokens(title))
    head = head_noun(role)
    weak_match = False
    for candidate in [role, *variants]:
        core = set(core_tokens(candidate))
        if not core or not core <= words:
            continue
        # A variant whose core lost the role's head noun ("Actuarial Associate" -> {actuarial}
        # for role "Actuarial Analyst") is too loose to accept on its own: let the LLM judge.
        if head and head not in core and len(core) < 2:
            weak_match = True
            continue
        return "relevant"
    if weak_match or (head and head in words):
        return "borderline"
    return "irrelevant"

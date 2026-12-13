"""
utils/confidence.py - transparent, deterministic confidence rules.

The LLM never assigns confidence. Every level is computed here from:
  sample size, data completeness (salary disclosure, snippet-only text) and
  data quality (employer-stated vs Adzuna-predicted salaries).

Rules (also printed in the brief's run notes and the README):
  Base (sample size n of the postings supporting a finding):
    High   : n >= 30
    Medium : 10 <= n < 30
    Low    : n < 10
  Compensation: base on the number of salary records used, then
    - one level down if the headline uses Adzuna-predicted salaries (estimates)
    - one level down if fewer than 20% of postings disclose a salary (selection bias)
    - Low if there is no headline basis at all
  Skills: base on postings with text, capped at Medium (descriptions are snippets)
  Work mode: one level down if more than half the postings don't state a work mode
"""

from __future__ import annotations

from state import MIN_RELEVANT_POSTINGS

HIGH_N = MIN_RELEVANT_POSTINGS  # 30, same number as the "enough postings" rule
MEDIUM_N = 10
LOW_DISCLOSURE_PCT = 20.0
LEVELS = ["Low", "Medium", "High"]

CONFIDENCE_RULES = [
    f"High: supported by at least {HIGH_N} postings; Medium: {MEDIUM_N}-{HIGH_N - 1}; Low: fewer than {MEDIUM_N}.",
    "Compensation: one level lower if based on Adzuna-predicted salaries or if under 20% of postings disclose pay.",
    "Skills: capped at Medium because the jobs API returns only description snippets.",
    "Work mode: one level lower if most postings don't state a work mode.",
    "Confidence is computed by code from these rules; the language model cannot set it.",
]


def from_sample(n: int) -> str:
    if n >= HIGH_N:
        return "High"
    if n >= MEDIUM_N:
        return "Medium"
    return "Low"


def downgrade(level: str, steps: int = 1) -> str:
    return LEVELS[max(0, LEVELS.index(level) - steps)]


def cap(level: str, maximum: str) -> str:
    return LEVELS[min(LEVELS.index(level), LEVELS.index(maximum))]


def compensation_confidence(salary: dict) -> str:
    basis = salary.get("headline_basis")
    if not basis:
        return "Low"
    stats = salary["stated_stats"] if basis == "employer_stated" else salary["predicted_stats"]
    level = from_sample(stats["n"])
    if basis == "adzuna_predicted":
        level = downgrade(level)
    if salary.get("disclosure_pct", 0) < LOW_DISCLOSURE_PCT and basis == "employer_stated":
        level = downgrade(level)
    return level


def skills_confidence(postings_with_text: int) -> str:
    return cap(from_sample(postings_with_text), "Medium")


def work_mode_confidence(n: int, not_stated: int) -> str:
    level = from_sample(n)
    return downgrade(level) if n and not_stated / n > 0.5 else level

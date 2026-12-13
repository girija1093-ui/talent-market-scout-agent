"""
schemas/plan.py - the search plan.

Two models on purpose:
  SearchPlanDraft : what the LLM proposes (title variants, date range, target, broadening ideas).
                    The LLM is good at "what do recruiters call this job?".
  SearchPlan      : the final, validated plan. Location and country are copied from state
                    by Python - the LLM is not allowed to change where we search.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class SearchPlanDraft(BaseModel):
    title_variants: list[str] = Field(
        description="2 to 5 job titles employers actually post for this role. The exact requested "
        "role first, then close synonyms or seniority variants. No different occupations.",
    )
    max_days_old: int = Field(default=30, description="Only postings from the last N days (7-90). Default 30.")
    target_postings: int = Field(default=100, description="How many postings to collect in total (30-300). Default 100.")
    broadening_strategy: list[str] = Field(
        default_factory=list,
        description="Ordered steps to use ONLY if too few postings are found, e.g. "
        "'add broader titles', 'search the whole region/country', 'extend the date range to 60 days'.",
    )
    rationale: str = Field(default="", description="One sentence on why these titles were chosen.")


class SearchPlan(BaseModel):
    original_role: str
    title_variants: list[str]
    location: str | None              # None = whole country
    country_code: str
    seniority: str
    work_mode: str
    max_days_old: int
    target_postings: int
    per_title_limit: int              # max_results for each search_jobs call
    broadening_strategy: list[str]
    rationale: str
    source: Literal["llm", "fallback"]
    notes: list[str] = Field(default_factory=list)

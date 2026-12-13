"""
schemas/report.py - the final market brief, validated by Pydantic.

MarketBrief is the single source of truth: brief.json is MarketBrief.model_dump_json()
and brief.md is RENDERED FROM the same object, so the two can never disagree.

BriefDraft is the small part the LLM writes (summary, insight wording, explanation).
Everything numeric is filled in by Python.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Confidence = Literal["High", "Medium", "Low"]
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9'\"(])")


def count_sentences(text: str) -> int:
    return len([s for s in _SENTENCE_SPLIT.split(text.strip()) if s.strip()])


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------- pieces
class EvidenceRef(Strict):
    job_id: str
    title: str
    company: str
    url: str | None = None
    posted: str | None = None


class EmployerCount(Strict):
    employer: str
    postings: int = Field(ge=0)


class TitleCount(Strict):
    title: str
    postings: int = Field(ge=0)


class SkillStat(Strict):
    skill: str
    count: int = Field(ge=0)
    pct: float = Field(ge=0, le=100)
    method: str
    evidence_job_ids: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------- sections
class DemandSection(Strict):
    unique_relevant_postings: int = Field(ge=0)
    recency: dict[str, int]
    postings_by_week: dict[str, int]
    top_employers: list[EmployerCount]
    distinct_employers: int = Field(ge=0)
    top_titles: list[TitleCount]
    work_modes: dict[str, int]
    confidence: Confidence


class CompensationSection(Strict):
    basis: Literal["employer_stated", "adzuna_predicted"] | None
    currency: str | None
    pay_period: str = "annual"
    median: int | None = None
    p25: int | None = None
    p75: int | None = None
    lowest_midpoint: int | None = None
    highest_midpoint: int | None = None
    salary_records_used: int = Field(ge=0)
    employer_stated_records: int = Field(ge=0)
    predicted_records: int = Field(ge=0)
    disclosure_pct: float = Field(ge=0, le=100)
    confidence: Confidence
    notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _ordered(self):
        if self.median is not None:
            if not (self.p25 <= self.median <= self.p75):
                raise ValueError("salary percentiles must satisfy p25 <= median <= p75")
        return self


class SkillsSection(Strict):
    postings_analysed: int = Field(ge=0)
    postings_with_description: int = Field(ge=0)
    top_skills: list[SkillStat]
    model_suggested_skills: list[SkillStat] = Field(default_factory=list)
    confidence: Confidence


class Insight(Strict):
    fact_id: str
    finding: str = Field(min_length=10)
    confidence: Confidence
    supporting_postings: int = Field(ge=0)
    evidence: list[EvidenceRef] = Field(default_factory=list)
    caveat: str | None = None


class SalaryBand(Strict):
    low: int
    high: int
    currency: str
    basis: str

    @model_validator(mode="after")
    def _low_le_high(self):
        if self.low > self.high:
            raise ValueError("salary band low must be <= high")
        return self


class Recommendations(Strict):
    job_title: str
    salary_band: SalaryBand | None
    skills_to_emphasize: list[str] = Field(max_length=6)
    explanation: str


class HiringOutlook(Strict):
    rating: Literal["Favourable", "Competitive", "Hard to fill"]
    reason: str
    signals: dict[str, float | int | None]
    assumptions: list[str]

    @field_validator("reason")
    @classmethod
    def _one_line(cls, v: str) -> str:
        if "\n" in v or len(v) > 300:
            raise ValueError("outlook reason must be one line (<= 300 chars)")
        return v


class RunNotes(Strict):
    request_id: str
    generated_at: str
    original_request: str
    clarification_questions: list[str]
    clarification_answers: list[dict[str, str]]
    search_titles: list[str]
    search_locations: list[str]
    api_searches: int
    api_results_fetched: int
    duplicates_removed: int
    off_target_removed: int
    unique_postings_analysed: int
    batches: int
    broadening_retries: int
    broadening_reasons: list[str]
    assumptions: list[str]
    confidence_rules: list[str]
    data_limitations: list[str]
    errors: list[str]
    warnings: list[str]
    brief_source: Literal["llm", "deterministic_fallback"]


# ---------------------------------------------------------------- the brief
class MarketBrief(Strict):
    role: str
    location: str
    country_code: str
    seniority: str
    work_mode: str
    summary: str
    demand: DemandSection
    compensation: CompensationSection
    skills: SkillsSection
    insights: list[Insight] = Field(min_length=1, max_length=6)
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes

    @field_validator("summary")
    @classmethod
    def _two_or_three_sentences(cls, v: str) -> str:
        n = count_sentences(v)
        if not 2 <= n <= 3:
            raise ValueError(f"summary must be 2-3 sentences (got {n})")
        return v


# ---------------------------------------------------------------- what the LLM writes
class InsightDraft(BaseModel):
    fact_id: str = Field(description="The fact_id of the fact this insight is based on")
    finding: str = Field(description="One clear sentence for a recruiter, keeping the fact's numbers exactly")
    caveat: str | None = Field(default=None, description="Short caveat if the fact has one or the sample is small")


class BriefDraft(BaseModel):
    summary: str = Field(description="2 to 3 sentences describing the market, using only numbers from the facts")
    insights: list[InsightDraft] = Field(description="3 to 5 insights, each based on one fact")
    recommendation_explanation: str = Field(description="1-2 sentences explaining the recommendations")

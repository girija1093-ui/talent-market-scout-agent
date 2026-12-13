"""schemas/relevance.py - LLM judgement for borderline job titles."""

from __future__ import annotations

from pydantic import BaseModel, Field


class RelevanceJudgement(BaseModel):
    relevant_titles: list[str] = Field(
        default_factory=list,
        description="Copy, exactly as written, every title from the list that is the SAME occupation as "
        "the target role (someone hired for the target role could do this job). Leave out the others.",
    )

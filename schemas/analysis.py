"""schemas/analysis.py - LLM output for a batch: extra skills our dictionary doesn't know."""

from __future__ import annotations

from pydantic import BaseModel, Field


class SuggestedSkill(BaseModel):
    skill: str = Field(description="Short name of a specific skill, tool, certification or method as written in the postings")
    job_ids: list[str] = Field(default_factory=list, description="Ids of postings that mention it")


class BatchSkillSuggestions(BaseModel):
    skills: list[SuggestedSkill] = Field(
        default_factory=list,
        description="Up to 10 recurring, specific skills/tools that are NOT in the known list. Empty if none.",
    )

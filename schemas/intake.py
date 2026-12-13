"""
schemas/intake.py - the structured output the intake LLM must return.

The model fills this Pydantic object instead of writing free text,
so the graph can make its "is the request clear?" decision from typed fields.
Field descriptions are sent to Gemini as part of the JSON schema, so they act
as extra instructions.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class IntakeAnalysis(BaseModel):
    role: str | None = Field(
        default=None,
        description="Job title to search for, as specific as the user made it "
        "(e.g. 'Software Engineer'). Null if no role was given.",
    )
    role_is_ambiguous: bool = Field(
        description="True if the role is a broad family that could mean very different "
        "jobs (e.g. 'Engineer', 'Manager', 'Analyst' alone) and the user has not yet clarified it.",
    )
    location: str | None = Field(
        default=None,
        description="City, region or country exactly as the user means it (e.g. 'Pune', "
        "'Texas'). Null if no location was given.",
    )
    location_scope: Literal["city", "region", "country", "unknown"] = Field(
        description="city = a single city/metro; region = state/province; country = whole country.",
    )
    location_is_ambiguous: bool = Field(
        description="True if the location is missing, could refer to several places, or is a "
        "large region where the user has not yet said whether they want the whole region "
        "or one city. False once the user has confirmed.",
    )
    region: str | None = Field(
        default=None,
        description="If the location is a city: the state/province/region that contains it "
        "(e.g. 'Pune' -> 'Maharashtra', 'Austin' -> 'Texas'). Null otherwise.",
    )
    country_code: str | None = Field(
        default=None,
        description="Two-letter lowercase country code of the location (e.g. 'in', 'us'). Null if unknown.",
    )
    seniority: Literal["entry", "mid", "senior", "executive", "any"] = Field(
        default="any", description="Seniority requested; 'any' if not mentioned."
    )
    work_mode: Literal["onsite", "remote", "hybrid", "any"] = Field(
        default="any", description="Work arrangement requested; 'any' if not mentioned."
    )
    currency: str | None = Field(
        default=None, description="Three-letter currency code if the user asked for one (e.g. 'INR')."
    )
    clarification_questions: list[str] = Field(
        default_factory=list,
        description="1 to 3 short, targeted questions ONLY about what blocks the search "
        "(ambiguous role, ambiguous location). Empty if nothing is ambiguous.",
    )
    assumptions: list[str] = Field(
        default_factory=list,
        description="Reasonable assumptions you made about details the user did not specify.",
    )

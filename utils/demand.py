"""
utils/demand.py - demand & volume counts per posting (all additive, so batches can be summed).

Per posting we derive:
  - posting week (Monday of the posting's week) and recency bucket vs the run date
  - employer (unknown employers counted separately, not as a company)
  - normalised title
  - work mode mentioned in the text (remote / hybrid / onsite / not stated)
  - seniority signalled by the title (entry / mid-or-unspecified / senior / leadership)
"""

from __future__ import annotations

import re
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any

from utils.deduplication import clean_company_name

RECENT_DAYS = 14

_WORK_MODES = [  # checked in this order: hybrid beats remote beats onsite
    ("hybrid", re.compile(r"\bhybrid\b", re.I)),
    ("remote", re.compile(r"\bremote\b|work from home|\bwfh\b", re.I)),
    ("onsite", re.compile(r"\bon-?site\b|\bin[- ]office\b|work from office|\bwfo\b", re.I)),
]
_ENTRY = re.compile(r"\b(junior|jr|entry|graduate|trainee|intern|internship|associate|fresher)\b", re.I)
_SENIOR = re.compile(r"\b(senior|sr|lead|principal|staff|expert)\b", re.I)
_LEADERSHIP = re.compile(r"\b(manager|head|director|vp|chief)\b", re.I)


def parse_date(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def work_mode(posting: dict[str, Any]) -> str:
    text = f"{posting.get('title', '')} {posting.get('description', '')}"
    for mode, pattern in _WORK_MODES:
        if pattern.search(text):
            return mode
    return "not stated"


def title_seniority(title: str) -> str:
    if _LEADERSHIP.search(title or ""):
        return "leadership"
    if _SENIOR.search(title or ""):
        return "senior"
    if _ENTRY.search(title or ""):
        return "entry"
    return "mid / unspecified"


def demand_counts(postings: list[dict[str, Any]], as_of: datetime | None = None) -> dict[str, Any]:
    """Additive counters for one batch (or the whole set)."""
    as_of = as_of or datetime.now(timezone.utc)
    weeks, recency, employers, titles, modes, seniority = (Counter() for _ in range(6))
    unknown_employer = 0
    for p in postings:
        created = parse_date(p.get("created"))
        if created:
            monday = (created - timedelta(days=created.weekday())).date().isoformat()
            weeks[monday] += 1
            age = (as_of - created).days
            recency["last 14 days" if age <= RECENT_DAYS else "15-30 days" if age <= 30 else "older than 30 days"] += 1
        else:
            recency["unknown date"] += 1
        if p.get("company_missing"):
            unknown_employer += 1
        else:
            employers[clean_company_name(p.get("company", ""))] += 1  # "Oracle Corporation" == "Oracle"
        titles[p.get("title", "")] += 1
        modes[work_mode(p)] += 1
        seniority[title_seniority(p.get("title", ""))] += 1
    return {
        "n": len(postings),
        "weeks": dict(weeks), "recency": dict(recency), "employers": dict(employers),
        "unknown_employer": unknown_employer, "titles": dict(titles),
        "work_modes": dict(modes), "seniority": dict(seniority),
    }

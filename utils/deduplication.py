"""
utils/deduplication.py - remove duplicate postings.

The same job often comes back under several title searches ("Data Analyst" and
"Senior Data Analyst"), or is re-posted with a new id.

Rule (first occurrence wins, its original URL is kept):
  1. Same Adzuna job_id                      -> duplicate
  2. Same normalised (title, company, location) -> duplicate
     ...but only when the company is known. Two "Unknown employer" postings with the
     same title could be different jobs, so for those we rely on job_id only.

Known trade-off (documented): one employer posting several identical openings in the
same city counts once. For market research that is the safer error.
"""

from __future__ import annotations

import re
from typing import Any

_GENDER_TAGS = re.compile(r"\((?:m/f/d|f/m/d|m/w/d|w/m/d|h/f|f/h|m/f|f/m)\)", re.IGNORECASE)
_NON_WORD = re.compile(r"[^a-z0-9+#]+")


def normalize_text(value: str | None) -> str:
    """'Sr. Data-Analyst (m/f/d)' -> 'sr data analyst'. Keeps + and # (C++, C#)."""
    text = _GENDER_TAGS.sub(" ", value or "").lower()
    return " ".join(_NON_WORD.sub(" ", text).split())


_COMPANY_SUFFIX = re.compile(
    r"(?:[,\s]+(?:inc\.?|incorporated|corporation|corp\.?|co\.?|company|ltd\.?|limited|llc|l\.l\.c\.|plc|"
    r"pvt\.?|private|gmbh|llp|ag|s\.a\.|sa|bv|pty))+\.?$",
    re.IGNORECASE,
)


def clean_company_name(name: str | None) -> str:
    """'Oracle Corporation' -> 'Oracle'; 'Acme Pvt. Ltd.' -> 'Acme'. Case is preserved for display."""
    cleaned = " ".join((name or "").split())
    previous = None
    while previous != cleaned:  # strip stacked suffixes like "Pvt. Ltd."
        previous = cleaned
        cleaned = _COMPANY_SUFFIX.sub("", cleaned).strip(" ,.")
    return cleaned or (name or "").strip()


def posting_fingerprint(posting: dict[str, Any]) -> tuple[str, str, str] | None:
    if posting.get("company_missing"):
        return None
    return (
        normalize_text(posting.get("title")),
        normalize_text(clean_company_name(posting.get("company"))),
        normalize_text(posting.get("location")),
    )


def deduplicate(postings: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Return (unique postings in original order, number of duplicates removed)."""
    seen_ids: set[str] = set()
    seen_fingerprints: set[tuple] = set()
    unique: list[dict[str, Any]] = []
    removed = 0
    for posting in postings:
        job_id = posting.get("job_id")
        fp = posting_fingerprint(posting)
        if (job_id and job_id in seen_ids) or (fp and fp in seen_fingerprints):
            removed += 1
            continue
        if job_id:
            seen_ids.add(job_id)
        if fp:
            seen_fingerprints.add(fp)
        unique.append(posting)
    return unique, removed

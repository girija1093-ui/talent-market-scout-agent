"""
utils/outlook.py - hiring outlook (exactly one of: Favourable / Competitive / Hard to fill).

IMPORTANT: posting counts measure employer DEMAND, not candidate SUPPLY. We have no
supply-side data, so the outlook is a directional, employer's-eye view with its
assumptions stated:

  Hard to fill : fewer than 10 relevant postings even after broadening. A niche role:
                 few comparable openings usually means a small, specialised talent pool.
  Competitive  : high demand - >= 200 ESTIMATED relevant postings for the main title (Adzuna's
                 count x our relevance rate), OR >= 60% of postings are from the last 14 days
                 with >= 20 distinct employers. Many employers compete for the same people.
  Favourable   : otherwise - moderate demand, less competition for candidates.

Thresholds are heuristics, documented here and in the brief.
"""

from __future__ import annotations

from typing import Any

NICHE_MAX = 10
HIGH_DEMAND_AVAILABLE = 200
ACTIVE_RECENT_SHARE = 0.6
ACTIVE_EMPLOYERS = 20


def market_volume(api_calls: list[dict[str, Any]], role: str) -> int | None:
    """Adzuna's own count for the exact role in the FIRST search round (before broadening)."""
    first = [c for c in api_calls if c.get("retry_round") == 0 and not c.get("error")]
    exact = [c.get("total_available") or 0 for c in first if c.get("job_title", "").lower() == role.lower()]
    values = exact or [c.get("total_available") or 0 for c in first]
    return max(values) if values else None


def hiring_outlook(merged: dict[str, Any], api_calls: list[dict[str, Any]], role: str,
                   relevance_summary: dict[str, Any] | None = None) -> dict[str, Any]:
    demand = merged["demand"]
    n = demand["unique_relevant_postings"]
    recent = demand["recency"].get("last 14 days", 0)
    recent_share = recent / n if n else 0.0
    employers = demand["distinct_employers"]
    raw_volume = market_volume(api_calls, role)

    # Adzuna's count includes keyword matches that our relevance filter would reject
    # (live: only ~29% of Bangalore "data analyst" results were relevant). Scale it.
    rs = relevance_summary or {}
    rate = (rs.get("relevant", 0) / rs["unique"]) if rs.get("unique") else 1.0
    volume = round(raw_volume * rate) if raw_volume else raw_volume

    signals = {"relevant_postings": n, "adzuna_postings_for_role": raw_volume,
               "relevance_rate_pct": round(100 * rate, 1), "estimated_relevant_market_postings": volume,
               "recent_share_pct": round(100 * recent_share, 1), "distinct_employers": employers}

    if n < NICHE_MAX:
        rating = "Hard to fill"
        reason = (f"Only {n} relevant postings were found even after broadening, which points to a niche role "
                  f"with a small specialised talent pool.")
    elif (volume or 0) >= HIGH_DEMAND_AVAILABLE or (recent_share >= ACTIVE_RECENT_SHARE and employers >= ACTIVE_EMPLOYERS):
        rating = "Competitive"
        reason = (f"Demand is high (about {volume:,} relevant postings estimated from {raw_volume:,} Adzuna matches, "
                  f"{employers} employers in the sample), so employers compete for the same candidates."
                  if (volume or 0) >= HIGH_DEMAND_AVAILABLE else
                  f"{signals['recent_share_pct']}% of postings are from the last 14 days across {employers} employers, "
                  f"so employers compete for the same candidates.")
    else:
        rating = "Favourable"
        reason = (f"Demand is moderate ({n} relevant postings, {employers} employers), "
                  f"so competition for candidates should be manageable.")

    return {
        "rating": rating,
        "reason": reason,
        "signals": signals,
        "assumptions": [
            "Job-posting counts measure employer demand, not the number of available candidates.",
            "Adzuna's posting count is scaled by the share of fetched postings that passed the relevance filter.",
            f"Rules: <{NICHE_MAX} relevant postings = Hard to fill; >= {HIGH_DEMAND_AVAILABLE} estimated relevant postings "
            f"for the role or >= {int(ACTIVE_RECENT_SHARE * 100)}% recent postings from >= {ACTIVE_EMPLOYERS} employers = "
            f"Competitive; otherwise Favourable.",
        ],
    }

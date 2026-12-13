"""
utils/salary.py - compensation statistics, computed in Python (pandas), never by the LLM.

Rules (from the design goals + what live Adzuna data showed):
  1. Missing salary is EXCLUDED, never treated as 0.
  2. Employer-stated and Adzuna-PREDICTED salaries are kept apart. Predicted values
     (salary_is_predicted = true, often min == max) are Adzuna's estimate, not an offer.
     The headline uses employer-stated pay; predicted stats are a separate, labelled block.
  3. One posting = one value: the midpoint of min/max (or whichever bound exists).
  4. Adzuna returns no pay period. We treat values as annual when they fall in a
     plausible annual range for the currency; otherwise we test hourly (x 2080 h) and
     monthly (x 12). Every conversion is counted and stated as an assumption.
     Values that fit no period are excluded as implausible (and counted).
  5. Different currencies are never mixed and never converted (no FX data = no invention).
  6. Always report the sample size behind every number.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

HOURS_PER_YEAR = 2080  # 40 h x 52 weeks
MIN_SAMPLE_FOR_STATS = 5

# Plausible ANNUAL salary range per currency (wide on purpose; only catches unit errors)
ANNUAL_RANGE: dict[str, tuple[float, float]] = {
    "USD": (15_000, 1_500_000), "CAD": (20_000, 1_500_000), "AUD": (20_000, 1_500_000),
    "NZD": (20_000, 1_000_000), "SGD": (15_000, 1_500_000), "GBP": (10_000, 1_000_000),
    "EUR": (10_000, 1_000_000), "CHF": (20_000, 1_500_000), "PLN": (20_000, 2_000_000),
    "INR": (100_000, 50_000_000), "ZAR": (40_000, 10_000_000), "BRL": (12_000, 3_000_000),
    "MXN": (50_000, 10_000_000),
}


def posting_value(posting: dict[str, Any]) -> float | None:
    """Midpoint of salary_min/salary_max; None if neither exists."""
    lo, hi = posting.get("salary_min"), posting.get("salary_max")
    if lo and hi:
        return (lo + hi) / 2
    return lo or hi or None


def to_annual(value: float, currency: str | None) -> tuple[float | None, str]:
    """Return (annual value, period_detected). period: annual/hourly/monthly/implausible."""
    rng = ANNUAL_RANGE.get(currency or "")
    if rng is None:
        return value, "annual"  # unknown currency: no basis to convert, keep as given
    lo, hi = rng
    if lo <= value <= hi:
        return value, "annual"
    if value < lo / 100 and lo <= value * HOURS_PER_YEAR <= hi:
        return value * HOURS_PER_YEAR, "hourly"
    if lo <= value * 12 <= hi:
        return value * 12, "monthly"
    return None, "implausible"


def _stats(values: pd.Series) -> dict[str, Any]:
    return {
        "n": int(values.size),
        "median": round(float(values.median())),
        "p25": round(float(values.quantile(0.25))),
        "p75": round(float(values.quantile(0.75))),
        "min": round(float(values.min())),
        "max": round(float(values.max())),
    }


def analyse_salaries(postings: list[dict[str, Any]], requested_currency: str | None = None) -> dict[str, Any]:
    total = len(postings)
    result: dict[str, Any] = {
        "postings_total": total, "with_salary": 0, "employer_stated": 0, "predicted": 0,
        "disclosure_pct": 0.0, "predicted_pct": 0.0, "currency": None, "period": "annual",
        "stated_stats": None, "predicted_stats": None, "headline_basis": None,
        "conversions": {"hourly": 0, "monthly": 0}, "excluded": {"implausible": 0, "other_currency": 0},
        "assumptions": [], "notes": [], "evidence_job_ids": [],
    }
    rows = []
    for p in postings:
        value = posting_value(p)
        if value is None:
            continue
        rows.append({"job_id": p.get("job_id"), "value": value, "currency": p.get("salary_currency"),
                     "predicted": bool(p.get("salary_is_predicted"))})
    if total == 0 or not rows:
        result["notes"].append("No postings disclosed a salary; no compensation statistics can be given.")
        return result

    df = pd.DataFrame(rows)
    result["with_salary"] = len(df)

    # ---- One currency only: the most common one; others excluded (never converted) ----
    main_currency = df["currency"].mode().iat[0]
    other = df["currency"] != main_currency
    result["excluded"]["other_currency"] = int(other.sum())
    df = df[~other].copy()
    result["currency"] = main_currency
    if requested_currency and requested_currency.upper() != main_currency:
        result["notes"].append(
            f"Salaries are reported in {main_currency} (the postings' currency); no conversion to "
            f"{requested_currency.upper()} was made because no exchange-rate data is used."
        )

    # ---- Pay period: annualise where the value clearly isn't annual ----
    converted = df.apply(lambda r: to_annual(r["value"], main_currency), axis=1, result_type="expand")
    df["annual"], df["period"] = converted[0], converted[1]
    for period in ("hourly", "monthly"):
        count = int((df["period"] == period).sum())
        result["conversions"][period] = count
    if result["conversions"]["hourly"]:
        result["assumptions"].append(
            f"{result['conversions']['hourly']} salary value(s) looked hourly and were annualised x {HOURS_PER_YEAR} hours.")
    if result["conversions"]["monthly"]:
        result["assumptions"].append(
            f"{result['conversions']['monthly']} salary value(s) looked monthly and were annualised x 12.")
    result["excluded"]["implausible"] = int((df["period"] == "implausible").sum())
    df = df[df["period"] != "implausible"]
    result["assumptions"].append(
        "Adzuna does not state a pay period; values in a plausible annual range were treated as annual.")
    result["assumptions"].append("Each posting's salary is the midpoint of its stated range.")

    stated = df[~df["predicted"]]
    predicted = df[df["predicted"]]
    result["employer_stated"] = int(len(stated))
    result["predicted"] = int(len(predicted))
    result["disclosure_pct"] = round(100 * len(stated) / total, 1)
    result["predicted_pct"] = round(100 * len(predicted) / total, 1)

    if len(stated) >= 1:
        result["stated_stats"] = _stats(stated["annual"])
    if len(predicted) >= 1:
        result["predicted_stats"] = _stats(predicted["annual"])

    # ---- Headline basis: employer-stated if enough, else predicted (clearly labelled) ----
    if len(stated) >= MIN_SAMPLE_FOR_STATS:
        result["headline_basis"] = "employer_stated"
        result["evidence_job_ids"] = [j for j in stated["job_id"].tolist() if j]
    elif len(predicted) >= MIN_SAMPLE_FOR_STATS:
        result["headline_basis"] = "adzuna_predicted"
        result["evidence_job_ids"] = [j for j in predicted["job_id"].tolist() if j]
        result["notes"].append(
            f"Only {len(stated)} employer-stated salaries; the headline uses Adzuna's predicted salaries "
            f"(n={len(predicted)}), which are estimates, not employer offers.")
    else:
        result["notes"].append(
            f"Too few salaries for reliable statistics (employer-stated n={len(stated)}, "
            f"predicted n={len(predicted)}; minimum {MIN_SAMPLE_FOR_STATS}).")
    return result

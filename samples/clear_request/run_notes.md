# Run notes — request `49dfc98ecc9d`

*Generated 2026-12-12 11:28 UTC*

## Original request

> Find the talent market for Data Analysts in Bangalore, India

## Clarification

No clarification was needed.

## Search

- Titles searched: Data Analyst, Business Data Analyst, Junior Data Analyst, Senior Data Analyst
- Locations searched: Bangalore
- Broadening retries: 1
- Retry 1: only 21 relevant postings (< 30), so fetched deeper: 2 search(es) were cut off at 25 results while more were available, so the per-title limit was raised to 100.

| Round | Title | Location | Days | Decided by | Returned | Available | Error |
|---|---|---|---|---|---|---|---|
| 0 | Data Analyst | Bangalore | 30 | model | 25 | 212 |  |
| 0 | Business Data Analyst | Bangalore | 30 | model | 25 | 58 |  |
| 0 | Junior Data Analyst | Bangalore | 30 | model | 3 | 3 |  |
| 0 | Senior Data Analyst | Bangalore | 30 | model | 18 | 18 |  |
| 1 | Data Analyst | Bangalore | 30 | model | 100 | 212 |  |
| 1 | Business Data Analyst | Bangalore | 30 | model | 58 | 58 |  |

## Funnel

229 fetched → 98 duplicates removed → 93 off-target removed → **38 analysed** (1 batch(es))

## Assumptions

- Seniority is assumed to be 'any' as it was not specified.
- Work mode is assumed to be 'any' as it was not specified.
- Currency not specified; using INR for India.
- Adzuna does not state a pay period; values in a plausible annual range were treated as annual.
- Each posting's salary is the midpoint of its stated range.
- Job-posting counts measure employer demand, not the number of available candidates.
- Adzuna's posting count is scaled by the share of fetched postings that passed the relevance filter.
- Rules: <10 relevant postings = Hard to fill; >= 200 estimated relevant postings for the role or >= 60% recent postings from >= 20 employers = Competitive; otherwise Favourable.

## Confidence rules

- High: supported by at least 30 postings; Medium: 10-29; Low: fewer than 10.
- Compensation: one level lower if based on Adzuna-predicted salaries or if under 20% of postings disclose pay.
- Skills: capped at Medium because the jobs API returns only description snippets.
- Work mode: one level lower if most postings don't state a work mode.
- Confidence is computed by code from these rules; the language model cannot set it.

## Data limitations

- Adzuna returns only a description snippet, so skill counts are a lower bound.
- Too few salaries for reliable statistics (employer-stated n=4, predicted n=0; minimum 5).
- Job postings show employer demand; they do not measure the number of available candidates.
- Adzuna does not provide salary currency or pay period; currency follows the country.

## Warnings

- none

## Errors

- none

*Brief text written by: llm*

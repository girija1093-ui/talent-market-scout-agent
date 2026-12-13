# Run notes — request `aad4a38cf325`

*Generated 2026-12-12 11:28 UTC*

## Original request

> Find Engineer jobs in Texas

## Clarification

- **Q:** What specific type of engineer are you looking for, such as software, mechanical, or civil?  
  **A:** Software Engineer
- **Q:** Do you want to search across all of Texas, or a specific city within Texas?  
  **A:** Austin

## Search

- Titles searched: Software Engineer, Software Developer, Full Stack Engineer, Backend Engineer, Frontend Engineer
- Locations searched: Austin
- Broadening retries: 0
- none

| Round | Title | Location | Days | Decided by | Returned | Available | Error |
|---|---|---|---|---|---|---|---|
| 0 | Software Engineer | Austin | 30 | model | 20 | 1056 |  |
| 0 | Software Developer | Austin | 30 | model | 20 | 966 |  |
| 0 | Full Stack Engineer | Austin | 30 | model | 20 | 83 |  |
| 0 | Backend Engineer | Austin | 30 | model | 20 | 71 |  |
| 0 | Frontend Engineer | Austin | 30 | model | 16 | 16 |  |

## Funnel

96 fetched → 21 duplicates removed → 23 off-target removed → **52 analysed** (1 batch(es))

## Assumptions

- Location scope is Austin, Texas as specified by the user.
- Role is Software Engineer as specified by the user.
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
- Job postings show employer demand; they do not measure the number of available candidates.
- Adzuna does not provide salary currency or pay period; currency follows the country.

## Warnings

- none

## Errors

- none

*Brief text written by: llm*

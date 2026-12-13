from utils.salary import analyse_salaries, posting_value, to_annual


def p(job_id, lo=None, hi=None, currency="USD", predicted=False):
    return {"job_id": job_id, "salary_min": lo, "salary_max": hi,
            "salary_currency": currency if (lo or hi) else None, "salary_is_predicted": predicted}


def test_posting_value_midpoint_and_single_bound():
    assert posting_value(p("1", 100_000, 200_000)) == 150_000
    assert posting_value(p("2", 90_000)) == 90_000
    assert posting_value(p("3")) is None


def test_period_detection():
    assert to_annual(120_000, "USD") == (120_000, "annual")
    assert to_annual(30, "USD") == (30 * 2080, "hourly")
    assert to_annual(50_000, "INR") == (600_000, "monthly")
    assert to_annual(5, "USD") == (None, "implausible")


def test_missing_salaries_are_excluded_not_zero():
    postings = [p(str(i), 100_000 + i * 10_000) for i in range(5)] + [p("x1"), p("x2"), p("x3")]
    r = analyse_salaries(postings)
    assert r["postings_total"] == 8 and r["employer_stated"] == 5
    assert r["disclosure_pct"] == 62.5
    assert r["stated_stats"]["min"] == 100_000          # a zero would have pulled this down
    assert r["stated_stats"]["median"] == 120_000
    assert r["headline_basis"] == "employer_stated"


def test_quartiles_match_pandas_linear_method():
    postings = [p(str(i), v) for i, v in enumerate([50_000, 60_000, 70_000, 80_000, 90_000])]
    s = analyse_salaries(postings)["stated_stats"]
    assert (s["p25"], s["median"], s["p75"]) == (60_000, 70_000, 80_000)
    assert s["n"] == 5


def test_predicted_salaries_kept_separate():
    postings = [p("s1", 150_000, 170_000)] + [p(f"p{i}", 100_000, 100_000, predicted=True) for i in range(6)]
    r = analyse_salaries(postings)
    assert r["employer_stated"] == 1 and r["predicted"] == 6
    assert r["stated_stats"]["n"] == 1 and r["predicted_stats"]["median"] == 100_000
    assert r["headline_basis"] == "adzuna_predicted"
    assert any("estimates" in n for n in r["notes"])


def test_hourly_values_are_annualised_with_assumption():
    postings = [p(str(i), 40, 50) for i in range(5)]  # $45/h midpoint
    r = analyse_salaries(postings)
    assert r["conversions"]["hourly"] == 5
    assert r["stated_stats"]["median"] == 45 * 2080
    assert any("hourly" in a for a in r["assumptions"])


def test_other_currency_excluded_and_never_converted():
    postings = [p(str(i), 1_000_000, currency="INR") for i in range(5)] + [p("u1", 90_000, currency="USD")]
    r = analyse_salaries(postings, requested_currency="USD")
    assert r["currency"] == "INR" and r["excluded"]["other_currency"] == 1
    assert any("no conversion" in n for n in r["notes"])


def test_no_salaries_at_all():
    r = analyse_salaries([p("1"), p("2")])
    assert r["with_salary"] == 0 and r["stated_stats"] is None and r["headline_basis"] is None
    assert r["notes"]


def test_too_few_salaries_gives_no_headline():
    r = analyse_salaries([p("1", 100_000), p("2", 120_000), p("x")])
    assert r["headline_basis"] is None and r["stated_stats"]["n"] == 2

"""Skills, demand, batching and merge (offline). Synthetic postings are TEST DATA ONLY."""

from datetime import datetime, timezone

from nodes.analysis import batch_analysis_node, make_batches, merge_analysis_node
from schemas.analysis import BatchSkillSuggestions, SuggestedSkill
from tests.fakes import FakeLLM
from utils.demand import demand_counts, title_seniority, work_mode
from utils.skills import count_skills, extract_skills

AS_OF = datetime(2026, 12, 12, tzinfo=timezone.utc)


def post(i, title="Data Analyst", desc="", company=None, created="2026-12-10T10:00:00Z", **kw):
    p = {"job_id": str(i), "title": title, "description": desc, "company": company or f"Co{i % 7}",
         "company_missing": company == "Unknown employer", "created": created,
         "salary_min": None, "salary_max": None, "salary_currency": None, "salary_is_predicted": False}
    p.update(kw)
    return p


# ---------------- skills ----------------
def test_skill_counted_once_per_posting():
    assert extract_skills("Python python PYTHON and more Python") == {"Python"}


def test_spelling_variants_merge():
    assert extract_skills("Postgres") == extract_skills("PostgreSQL") == {"PostgreSQL"}
    assert extract_skills("sklearn") == {"scikit-learn"}
    assert extract_skills("PowerBI dashboards") == {"Power BI", "Data Visualization"}


def test_special_characters_and_false_positives():
    assert extract_skills("C++ and C# on .NET") == {"C++", "C#", ".NET"}
    assert "Java" not in extract_skills("JavaScript only")
    assert "Machine Learning" not in extract_skills("HTML and XML")       # 'ml' inside words
    assert "R" in extract_skills("Python or R for analysis")
    assert "R" not in extract_skills("R&D team, our r-value")
    assert "REST APIs" not in extract_skills("the rest of the team")


def test_count_skills_keeps_evidence_ids():
    res = count_skills([post(1, desc="SQL, Python"), post(2, desc="sql"), post(3, desc="")])
    assert res["skill_ids"]["SQL"] == ["1", "2"]
    assert res["with_description"] == 2


# ---------------- demand ----------------
def test_work_mode_and_seniority_detection():
    assert work_mode(post(1, desc="Hybrid role, 3 days remote")) == "hybrid"
    assert work_mode(post(2, desc="Work from home")) == "remote"
    assert work_mode(post(3, desc="Onsite in Pune")) == "onsite"
    assert work_mode(post(4, desc="Great team")) == "not stated"
    assert title_seniority("Junior Data Analyst") == "entry"
    assert title_seniority("Sr. Data Analyst") == "senior"
    assert title_seniority("Analytics Manager") == "leadership"


def test_demand_counts_recency_and_unknown_employer():
    d = demand_counts([post(1), post(2, created="2026-10-01T00:00:00Z"), post(3, company="Unknown employer"),
                       post(4, created=None)], AS_OF)
    assert d["recency"] == {"last 14 days": 2, "older than 30 days": 1, "unknown date": 1}
    assert d["unknown_employer"] == 1 and "Unknown employer" not in d["employers"]


# ---------------- batching ----------------
def test_batches_only_above_200():
    assert len(make_batches([post(i) for i in range(200)])) == 1
    assert [len(b) for b in make_batches([post(i) for i in range(250)])] == [100, 100, 50]


def test_batched_totals_equal_single_pass():
    descs = ["SQL Python", "Excel", "Tableau SQL", "", "Python AWS"]
    postings = [post(i, desc=descs[i % 5], salary_min=500_000 + i * 1_000, salary_currency="INR") for i in range(250)]

    batched = batch_analysis_node({"unique_postings": postings, "role": "Data Analyst"}, FakeLLM([]))
    assert len(batched["batch_results"]) == 3
    merged = merge_analysis_node({"unique_postings": postings, "batch_results": batched["batch_results"],
                                  "currency": "INR"})["merged_analysis"]

    single_skills = count_skills(postings)["skill_ids"]
    for row in merged["skills"]["dictionary"]:
        assert row["count"] == len(single_skills[row["skill"]])     # no double counting
    sql = next(r for r in merged["skills"]["dictionary"] if r["skill"] == "SQL")
    assert sql["count"] == 100 and sql["pct"] == 40.0               # % on the merged total
    assert merged["n_postings"] == 250
    assert sum(e["postings"] for e in merged["demand"]["top_employers"]) == 250  # 7 employers, all in top 10
    assert merged["salary"]["stated_stats"]["n"] == 250             # salary computed once, full set
    assert len(batched["warnings"]) == 3                            # LLM unavailable in each batch -> warned


# ---------------- LLM-suggested skills are verified by text ----------------
def test_llm_skills_must_appear_in_text():
    postings = [post(1, desc="Uses Alteryx daily"), post(2, desc="Alteryx workflows"), post(3, desc="Excel")]
    llm = FakeLLM([BatchSkillSuggestions(skills=[
        SuggestedSkill(skill="Alteryx", job_ids=["1", "2"]),          # real, 2 postings -> kept
        SuggestedSkill(skill="Quantum Basket Weaving", job_ids=["3"]),  # not in text -> dropped
        SuggestedSkill(skill="Excel", job_ids=["3"]),                 # already in dictionary -> skipped
    ])])
    res = batch_analysis_node({"unique_postings": postings, "role": "Data Analyst"}, llm)
    assert res["batch_results"][0]["llm_skill_ids"] == {"Alteryx": ["1", "2"]}


def test_merge_handles_zero_postings():
    batched = batch_analysis_node({"unique_postings": [], "role": "X"}, FakeLLM([]))
    merged = merge_analysis_node({"unique_postings": [], "batch_results": batched["batch_results"]})["merged_analysis"]
    assert merged["n_postings"] == 0 and merged["skills"]["dictionary"] == []
    assert merged["salary"]["headline_basis"] is None


def test_requested_work_mode_note():
    postings = [post(1, desc="onsite"), post(2, desc="remote"), post(3, desc="")]
    batched = batch_analysis_node({"unique_postings": postings, "role": "X"}, FakeLLM([]))
    merged = merge_analysis_node({"unique_postings": postings, "batch_results": batched["batch_results"],
                                  "work_mode": "onsite"})["merged_analysis"]
    assert any("33.3% of postings explicitly mention 'onsite'" in n for n in merged["data_notes"])


def test_employer_variants_counted_together_and_generic_words_not_skills():
    d = demand_counts([post(1, company="Oracle"), post(2, company="Oracle Corporation")], AS_OF)
    assert d["employers"] == {"Oracle": 2}
    assert "Stakeholder Management" not in extract_skills("work with stakeholders")
    assert "Stakeholder Management" in extract_skills("strong stakeholder management")

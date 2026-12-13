from utils.deduplication import deduplicate, normalize_text
from utils.relevance import classify_title, core_tokens, head_noun


def post(job_id, title="Data Analyst", company="Acme", location="Bangalore", missing=False):
    return {"job_id": job_id, "title": title, "company": company, "location": location, "company_missing": missing}


# ---------------- normalisation ----------------
def test_normalize_text():
    assert normalize_text("Sr. Data-Analyst (m/f/d)") == "sr data analyst"
    assert normalize_text("C++ / C# Developer") == "c++ c# developer"
    assert normalize_text(None) == ""


# ---------------- deduplication ----------------
def test_same_id_is_duplicate():
    unique, removed = deduplicate([post("1"), post("1", title="Other")])
    assert len(unique) == 1 and removed == 1


def test_same_title_company_location_with_new_id_is_duplicate():
    unique, removed = deduplicate([post("1"), post("2", title="data analyst", location="bangalore")])
    assert len(unique) == 1 and removed == 1


def test_different_jobs_are_kept_and_first_wins():
    a, b = post("1"), post("2", company="Globex")
    unique, removed = deduplicate([a, b, post("1")])
    assert unique == [a, b] and removed == 1


def test_unknown_employer_uses_id_only():
    p1 = post("1", company="Unknown employer", missing=True)
    p2 = post("2", company="Unknown employer", missing=True)
    unique, removed = deduplicate([p1, p2])
    assert len(unique) == 2 and removed == 0


# ---------------- relevance rules ----------------
def test_core_tokens_and_head():
    assert core_tokens("Senior Data Analyst II") == ["data", "analyst"]
    assert core_tokens("Full-Stack Developer") == ["fullstack", "engineer"]
    assert head_noun("Data Analyst") == "analyst"


def test_classify_titles_from_live_run():
    variants = ["Business Data Analyst", "Junior Data Analyst"]
    assert classify_title("Clinical Data Analyst II", "Data Analyst", variants) == "relevant"
    assert classify_title("Sr. Data Analyst", "Data Analyst", variants) == "relevant"
    assert classify_title("Market Analyst", "Data Analyst", variants) == "borderline"
    assert classify_title("Software Engineer - Reltio Customer Master", "Data Analyst", variants) == "irrelevant"


def test_weak_variant_goes_to_llm_not_auto_accepted():
    # live bug 12-12: "Associate Director (ALM Actuarial)" was accepted via variant "Actuarial Associate"
    variants = ["Actuarial Associate", "Senior Actuarial Analyst"]
    assert classify_title("Associate Director (ALM Actuarial)", "Actuarial Analyst", variants) == "borderline"
    assert classify_title("Actuarial Associate, Strategic Risk Consulting", "Actuarial Analyst", variants) == "borderline"
    assert classify_title("Analyst - Actuarial Pricing", "Actuarial Analyst", variants) == "relevant"


def test_developer_counts_as_engineer():
    variants = ["Software Developer", "Backend Engineer"]
    assert classify_title("Software Developer 2", "Software Engineer", variants) == "relevant"
    assert classify_title("Senior Software Engineer I, Product Partnerships", "Software Engineer", variants) == "relevant"
    assert classify_title("AI Engineer", "Software Engineer", variants) == "borderline"
    assert classify_title("Technical Program Manager III", "Software Engineer", variants) == "irrelevant"


def test_company_names_normalised():
    from utils.deduplication import clean_company_name
    assert clean_company_name("Oracle Corporation") == "Oracle"
    assert clean_company_name("Acme Pvt. Ltd.") == "Acme"
    assert clean_company_name("Visa Inc.") == "Visa"
    assert clean_company_name("Co") == "Co"          # never strip a name to nothing
    unique, removed = deduplicate([post("1", company="Oracle"), post("2", company="Oracle Corporation")])
    assert removed == 1

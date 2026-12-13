"""
utils/skills.py - deterministic skill extraction from job descriptions.

- A dictionary of canonical skills, each with its spelling variants (aliases).
- Matching is case-insensitive with "word boundaries" that also work for C++, C#, .NET.
- Each skill is counted ONCE per posting, however often it is mentioned.
- We keep the job ids behind every skill (evidence).

Limitation (stated in the brief): Adzuna returns only a description SNIPPET, so skills
mentioned later in the full ad are missed -> counts are a lower bound.
"""

from __future__ import annotations

import re
from typing import Any

# canonical name -> aliases (lowercase; the canonical name itself is matched too)
SKILL_ALIASES: dict[str, list[str]] = {
    # data & analytics
    "SQL": ["sql", "t-sql", "pl/sql", "tsql"],
    "Python": ["python"],
    "R": [],  # special case: case-sensitive, see _special_patterns
    "Excel": ["excel", "ms excel", "microsoft excel", "advanced excel"],
    "Power BI": ["power bi", "powerbi"],
    "Tableau": ["tableau"],
    "Looker": ["looker"],
    "Statistics": ["statistics", "statistical analysis", "statistical"],
    "Machine Learning": ["machine learning", "ml"],
    "Deep Learning": ["deep learning"],
    "NLP": ["nlp", "natural language processing"],
    "Computer Vision": ["computer vision"],
    "TensorFlow": ["tensorflow"],
    "PyTorch": ["pytorch"],
    "scikit-learn": ["scikit-learn", "sklearn", "scikit learn"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "Spark": ["spark", "pyspark", "apache spark"],
    "Hadoop": ["hadoop"],
    "Airflow": ["airflow"],
    "dbt": ["dbt"],
    "Snowflake": ["snowflake"],
    "Databricks": ["databricks"],
    "ETL": ["etl", "elt"],
    "Data Visualization": ["data visualization", "data visualisation", "dashboards", "dashboarding"],
    "Data Modeling": ["data modeling", "data modelling"],
    "A/B Testing": ["a/b testing", "ab testing", "experimentation"],
    "Generative AI": ["generative ai", "genai", "gen ai", "llm", "llms", "large language models"],
    # databases
    "PostgreSQL": ["postgresql", "postgres"],
    "MySQL": ["mysql"],
    "MongoDB": ["mongodb", "mongo"],
    "NoSQL": ["nosql"],
    # cloud & devops
    "AWS": ["aws", "amazon web services"],
    "Azure": ["azure", "microsoft azure"],
    "GCP": ["gcp", "google cloud", "google cloud platform"],
    "Docker": ["docker"],
    "Kubernetes": ["kubernetes", "k8s"],
    "Terraform": ["terraform"],
    "CI/CD": ["ci/cd", "cicd", "continuous integration", "continuous delivery"],
    "Git": ["git", "github", "gitlab"],
    "Linux": ["linux", "unix"],
    # software engineering
    "Java": ["java"],
    "JavaScript": ["javascript", "js"],
    "TypeScript": ["typescript"],
    "C++": ["c++"],
    "C#": ["c#"],
    ".NET": [".net", "dotnet", "asp.net"],
    "Go": ["golang"],
    "Rust": ["rust"],
    "Scala": ["scala"],
    "React": ["react", "react.js", "reactjs"],
    "Angular": ["angular"],
    "Node.js": ["node.js", "nodejs"],
    "Django": ["django"],
    "Flask": ["flask"],
    "FastAPI": ["fastapi"],
    "Spring Boot": ["spring boot", "spring framework"],
    "REST APIs": ["rest api", "rest apis", "restful"],  # not bare "rest" ("the rest of")
    "Microservices": ["microservices", "microservice"],
    "System Design": ["system design", "distributed systems"],
    "Agile": ["agile", "scrum", "kanban"],
    # business / general
    "Stakeholder Management": ["stakeholder management"],  # not bare "stakeholders" (too generic)
    "Communication Skills": ["communication skills"],  # not bare "communication"
    "Project Management": ["project management"],
    "SAP": ["sap"],
    "Salesforce": ["salesforce"],
    "Jira": ["jira"],
    # engineering (non-software)
    "AutoCAD": ["autocad"],
    "Civil 3D": ["civil 3d"],
    "MATLAB": ["matlab"],
    "SolidWorks": ["solidworks"],
}


def _alias_pattern(alias: str) -> str:
    # Not preceded/followed by a letter or digit -> works for "c++", ".net", "ci/cd"
    return rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9+#])"


_COMPILED: dict[str, re.Pattern] = {
    skill: re.compile("|".join(_alias_pattern(a) for a in {skill.lower(), *aliases}), re.IGNORECASE)
    for skill, aliases in SKILL_ALIASES.items() if skill != "R"
}
# "R" the language: capital R only, standalone, not "R&D" / "R'" ; case-SENSITIVE
_COMPILED["R"] = re.compile(r"(?<![A-Za-z0-9])R(?![A-Za-z0-9&'+#.])")


def skill_pattern(name: str) -> re.Pattern:
    """Pattern for any skill name (used to verify LLM-suggested skills too)."""
    return _COMPILED.get(name) or re.compile(_alias_pattern(name.lower()), re.IGNORECASE)


def extract_skills(text: str) -> set[str]:
    """Canonical skills mentioned in one text (a set: once per posting)."""
    if not text:
        return set()
    return {skill for skill, pat in _COMPILED.items() if pat.search(text)}


def count_skills(postings: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Returns {"skill_ids": {skill: [job ids]}, "with_description": n}.
    Title + description are searched; postings with an empty description still count
    for title mentions but are tracked separately.
    """
    skill_ids: dict[str, list[str]] = {}
    with_description = 0
    for p in postings:
        text = f"{p.get('title', '')}. {p.get('description', '')}"
        if p.get("description"):
            with_description += 1
        for skill in extract_skills(text):
            skill_ids.setdefault(skill, []).append(p.get("job_id") or "")
    return {"skill_ids": skill_ids, "with_description": with_description}

# src/clarifier.py
from __future__ import annotations


def check_analysis_ambiguities(
    query: str,
    profile: dict,
    is_paired: bool | None = None,
    study_design: str | None = None,
) -> list[str]:
    q = query.lower().strip()
    questions: list[str] = []

    comparison_terms = ("compare", "difference", "higher", "lower", "between", "group", "before", "after")
    if any(term in q for term in comparison_terms) and is_paired is None:
        questions.append(
            "Are the observations paired/repeated measures (e.g., before/after on the same subjects) or independent groups?"
        )

    if study_design is None:
        questions.append(
            "Is this dataset from a controlled/randomized design or observational data (so causal wording should be restricted)?"
        )

    high_missing_cols = [
        col for col, info in profile.get("columns", {}).items() if info.get("missing_pct", 0.0) >= 10.0
    ]
    if high_missing_cols:
        questions.append(
            f"Columns with >=10% missing values detected ({', '.join(high_missing_cols)}). Should rows be dropped per analysis or imputed?"
        )

    return questions
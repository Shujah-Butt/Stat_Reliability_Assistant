# src/reporter.py
from __future__ import annotations
import re


CAUSAL_PATTERNS = [
    r"\bcauses?\b",
    r"\bcausal\b",
    r"\bproves?\b",
    r"\bproof\b",
    r"\bdrives?\b",
    r"\binduces?\b",
    r"\bimpact of\b",
    r"\beffect of\b",
]


def check_causal_language(text: str, study_design: str | None = None) -> list[str]:
    if study_design and study_design.lower() in {"experimental", "rct", "randomized"}:
        return []

    flags: list[str] = []
    for pat in CAUSAL_PATTERNS:
        if re.search(pat, text, flags=re.IGNORECASE):
            flags.append(
                f"Potential causal phrasing matched ({pat}) under non-experimental or unspecified design; use associative language instead."
            )
    return flags


def build_reliability_report(
    query: str,
    profile: dict,
    clarifications: list[str],
    analysis_result: dict | None = None,
    assumptions_result: dict | None = None,
    verification_warnings: list[str] | None = None,
    summary_text: str = "",
    study_design: str | None = None,
    reproducible_code: str = "",
) -> dict:
    causal_flags = check_causal_language(summary_text, study_design=study_design)
    all_warnings: list[str] = []

    if assumptions_result:
        all_warnings.extend(assumptions_result.get("warnings", []))
    if verification_warnings:
        all_warnings.extend(verification_warnings)
    all_warnings.extend(causal_flags)

    return {
        "query": query,
        "status": "needs_clarification" if clarifications else "completed",
        "clarifications_needed": clarifications,
        "dataset_overview": {
            "n_rows": profile.get("n_rows"),
            "n_cols": profile.get("n_cols"),
            "duplicate_rows": profile.get("duplicate_rows"),
        },
        "analysis": analysis_result,
        "assumptions": assumptions_result,
        "causal_language_flags": causal_flags,
        "all_warnings": all_warnings,
        "summary": summary_text,
        "reproducible_code": reproducible_code,
    }
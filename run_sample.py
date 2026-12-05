# run_sample.py
from __future__ import annotations
import pandas as pd
from src.pipeline import run_statistical_pipeline


def main() -> None:
    df = pd.read_csv("sample_data/sample_tabular_data.csv")

    ind_report = run_statistical_pipeline(
        df=df,
        query="Compare score between Control and Treatment groups",
        analysis_type="independent_ttest",
        params={"value_col": "score", "group_col": "group"},
        is_paired=False,
        study_design="observational",
        summary_text="Treatment group has a higher average score than Control.",
    )
    print("=== Independent Comparison ===")
    print("Status:", ind_report["status"])
    print("Analysis:", ind_report["analysis"])
    print("Warnings:", ind_report["all_warnings"])

    paired_report = run_statistical_pipeline(
        df=df,
        query="Compare pre_score and post_score",
        analysis_type="paired",
        params={"col_before": "pre_score", "col_after": "post_score"},
        is_paired=True,
        study_design="experimental",
        summary_text="Post-test scores rose after the intervention.",
    )
    print("\n=== Paired Comparison ===")
    print("Analysis:", paired_report["analysis"])
    print("Causal flags:", paired_report["causal_language_flags"])

    chi_report = run_statistical_pipeline(
        df=df,
        query="Check association between segment and outcome",
        analysis_type="chi_square",
        params={"col_a": "segment", "col_b": "outcome"},
        is_paired=False,
        study_design="observational",
        summary_text="Outcome rates differ across segments.",
    )
    print("\n=== Chi-Square Test ===")
    print("Analysis:", chi_report["analysis"])
    print("Warnings:", chi_report["all_warnings"])


if __name__ == "__main__":
    main()
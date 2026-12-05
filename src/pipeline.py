# src/pipeline.py
from __future__ import annotations
import pandas as pd

from src.profiler import profile_dataframe
from src.clarifier import check_analysis_ambiguities
from src.assumptions import check_two_sample_assumptions
from src.stats_engine import (
    independent_two_sample_ttest,
    paired_comparison,
    chi_square_independence,
)
from src.verifier import validate_code_ast, execute_analysis_code, verify_numeric_outputs
from src.reporter import build_reliability_report


def run_statistical_pipeline(
    df: pd.DataFrame,
    query: str,
    analysis_type: str | None = None,
    params: dict | None = None,
    is_paired: bool | None = None,
    study_design: str | None = None,
    summary_text: str = "",
    alpha: float = 0.05,
) -> dict:
    params = params or {}
    profile = profile_dataframe(df)
    clarifications = check_analysis_ambiguities(
        query=query,
        profile=profile,
        is_paired=is_paired,
        study_design=study_design,
    )

    analysis_result: dict | None = None
    assumptions_result: dict | None = None
    verification_warnings: list[str] = []
    reproducible_code = ""

    if analysis_type == "independent_ttest":
        value_col = params["value_col"]
        group_col = params["group_col"]
        analysis_result = independent_two_sample_ttest(
            df, value_col=value_col, group_col=group_col, alpha=alpha
        )
        groups = df[group_col].dropna().unique()
        if len(groups) == 2:
            g1 = df.loc[df[group_col] == groups[0], value_col].dropna().to_numpy(dtype=float)
            g2 = df.loc[df[group_col] == groups[1], value_col].dropna().to_numpy(dtype=float)
            assumptions_result = check_two_sample_assumptions(g1, g2, alpha=alpha)

        reproducible_code = (
            f"sub = df[['{value_col}', '{group_col}']].dropna()\n"
            f"grps = sub['{group_col}'].unique()\n"
            f"g1 = sub.loc[sub['{group_col}'] == grps[0], '{value_col}'].astype(float)\n"
            f"g2 = sub.loc[sub['{group_col}'] == grps[1], '{value_col}'].astype(float)\n"
            f"t_stat, p_val = stats.ttest_ind(g1, g2, equal_var=False)\n"
            f"result = {{'t_stat': float(t_stat), 'p_value': float(p_val)}}\n"
        )

    elif analysis_type == "paired":
        col_before = params["col_before"]
        col_after = params["col_after"]
        analysis_result = paired_comparison(
            df, col_before=col_before, col_after=col_after, alpha=alpha
        )
        reproducible_code = (
            f"sub = df[['{col_before}', '{col_after}']].dropna()\n"
            f"t_stat, p_val = stats.ttest_rel(sub['{col_after}'].astype(float), sub['{col_before}'].astype(float))\n"
            f"result = {{'t_stat': float(t_stat), 'p_value': float(p_val)}}\n"
        )

    elif analysis_type == "chi_square":
        col_a = params["col_a"]
        col_b = params["col_b"]
        analysis_result = chi_square_independence(df, col_a=col_a, col_b=col_b)
        verification_warnings.extend(analysis_result.get("warnings", []))
        reproducible_code = (
            f"tbl = pd.crosstab(df['{col_a}'], df['{col_b}'])\n"
            f"chi2, p_val, dof, _ = stats.chi2_contingency(tbl)\n"
            f"result = {{'chi2': float(chi2), 'p_value': float(p_val), 'dof': int(dof)}}\n"
        )

    if reproducible_code:
        is_safe, ast_issues = validate_code_ast(reproducible_code)
        if not is_safe:
            verification_warnings.extend(ast_issues)
        else:
            exec_res = execute_analysis_code(reproducible_code, df)
            if not exec_res["executed"]:
                verification_warnings.append(
                    exec_res.get("runtime_error") or "Generated code failed execution."
                )

    if analysis_result:
        verification_warnings.extend(verify_numeric_outputs(analysis_result))

    return build_reliability_report(
        query=query,
        profile=profile,
        clarifications=clarifications,
        analysis_result=analysis_result,
        assumptions_result=assumptions_result,
        verification_warnings=verification_warnings,
        summary_text=summary_text,
        study_design=study_design,
        reproducible_code=reproducible_code,
    )


if __name__ == "__main__":
    import numpy as np

    rng = np.random.default_rng(42)
    sample_df = pd.DataFrame(
        {
            "group": ["A"] * 15 + ["B"] * 15,
            "score": np.concatenate(
                [
                    rng.normal(loc=50.0, scale=5.0, size=15),
                    rng.normal(loc=54.5, scale=5.0, size=15),
                ]
            ),
        }
    )

    demo_report = run_statistical_pipeline(
        df=sample_df,
        query="Compare score between groups A and B",
        analysis_type="independent_ttest",
        params={"value_col": "score", "group_col": "group"},
        is_paired=False,
        study_design="observational",
        summary_text="Group B shows a higher mean score than Group A in this sample.",
    )

    print("Status:", demo_report["status"])
    print("Analysis:", demo_report["analysis"])
    print("Warnings:", demo_report["all_warnings"])
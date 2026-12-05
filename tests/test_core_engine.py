from __future__ import annotations
import numpy as np
import pandas as pd

from src.profiler import profile_dataframe
from src.clarifier import check_analysis_ambiguities
from src.assumptions import check_two_sample_assumptions
from src.stats_engine import independent_two_sample_ttest
from src.verifier import validate_code_ast, execute_analysis_code, verify_numeric_outputs
from src.reporter import check_causal_language, build_reliability_report
from src.stats_engine import paired_comparison, chi_square_independence
from src.pipeline import run_statistical_pipeline


def test_run_statistical_pipeline_end_to_end() -> None:
    rng = np.random.default_rng(2026)
    n = 40
    before = rng.normal(loc=55.0, scale=5.0, size=n)
    after = before + rng.normal(loc=4.0, scale=3.0, size=n)

    df_pipe = pd.DataFrame(
        {
            "group": ["grp_a"] * (n // 2) + ["grp_b"] * (n // 2),
            "score": np.concatenate(
                [
                    rng.normal(loc=48.0, scale=4.0, size=n // 2),
                    rng.normal(loc=54.0, scale=4.0, size=n // 2),
                ]
            ),
            "before": before,
            "after": after,
            "seg": ["s1", "s2"] * (n // 2),
            "outcome": ["pass", "fail"] * (n // 2),
        }
    )

    # 1. Independent t-test with observational causal warning
    res_ind = run_statistical_pipeline(
        df=df_pipe,
        query="Compare score between groups",
        analysis_type="independent_ttest",
        params={"value_col": "score", "group_col": "group"},
        is_paired=False,
        study_design="observational",
        summary_text="Group B causes higher scores than Group A.",
    )
    assert res_ind["status"] == "completed"
    assert res_ind["analysis"] is not None
    assert res_ind["assumptions"] is not None
    assert len(res_ind["causal_language_flags"]) >= 1
    assert "ttest_ind" in res_ind["reproducible_code"]

    # 2. Paired comparison
    res_paired = run_statistical_pipeline(
        df=df_pipe,
        query="Compare before and after scores",
        analysis_type="paired",
        params={"col_before": "before", "col_after": "after"},
        is_paired=True,
        study_design="experimental",
        summary_text="Post-test scores increased after the intervention.",
    )
    assert res_paired["status"] == "completed"
    assert res_paired["analysis"]["n_pairs"] == n
    assert res_paired["causal_language_flags"] == []

    # 3. Chi-square test of independence
    res_chi = run_statistical_pipeline(
        df=df_pipe,
        query="Check association between seg and outcome",
        analysis_type="chi_square",
        params={"col_a": "seg", "col_b": "outcome"},
        is_paired=False,
        study_design="observational",
        summary_text="Segment and outcome are associated.",
    )
    assert res_chi["status"] == "completed"
    assert res_chi["analysis"]["n"] == n
    assert "chi2_contingency" in res_chi["reproducible_code"]


def test_paired_comparison_and_chi_square() -> None:
    rng = np.random.default_rng(99)
    n = 35
    before = rng.normal(loc=60.0, scale=6.0, size=n)
    after = before + rng.normal(loc=3.5, scale=4.0, size=n)

    df_paired = pd.DataFrame({
        "before": before,
        "after": after,
        "cat_a": ["yes", "no", "yes", "maybe"] * (n // 4) + ["yes"] * (n % 4),
        "cat_b": ["low", "high", "medium", "low"] * (n // 4) + ["high"] * (n % 4),
    })

    paired_res = paired_comparison(df_paired, col_before="before", col_after="after")
    assert paired_res["n_pairs"] == n
    assert paired_res["p_value"] < 0.05

    chi_res = chi_square_independence(df_paired, col_a="cat_a", col_b="cat_b")
    assert chi_res["n"] == n
    assert chi_res["dof"] > 0


def _make_sample_df() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 40
    df = pd.DataFrame(
        {
            "group": ["A"] * (n // 2) + ["B"] * (n // 2),
            "score": np.concatenate(
                [
                    rng.normal(loc=50.0, scale=5.0, size=n // 2),
                    rng.normal(loc=55.0, scale=5.0, size=n // 2),
                ]
            ),
            "missing_col": [1.0 if i % 5 != 0 else np.nan for i in range(n)],
            "category": ["x", "y"] * (n // 2),
        }
    )
    # Inject a clear outlier in group A
    df.loc[0, "score"] = 120.0
    return df


def test_profiler_detects_schema_missingness_and_outliers() -> None:
    df = _make_sample_df()
    prof = profile_dataframe(df)

    assert prof["n_rows"] == 40
    assert prof["n_cols"] == 4
    assert prof["columns"]["score"]["role"] == "numeric"
    assert prof["columns"]["missing_col"]["missing_count"] == 8
    assert prof["columns"]["missing_col"]["missing_pct"] == 20.0
    assert prof["columns"]["score"]["outlier_count_iqr"] >= 1


def test_clarifier_flags_missing_design_and_high_missingness() -> None:
    df = _make_sample_df()
    prof = profile_dataframe(df)

    questions = check_analysis_ambiguities(
        query="Compare score between groups",
        profile=prof,
        is_paired=None,
        study_design=None,
    )
    assert len(questions) == 3

    questions_specified = check_analysis_ambiguities(
        query="Compare score between groups",
        profile=prof,
        is_paired=False,
        study_design="observational",
    )
    # Only high-missingness question remains
    assert len(questions_specified) == 1
    assert "missing_col" in questions_specified[0]


def test_assumptions_and_two_sample_ttest() -> None:
    rng = np.random.default_rng(123)
    g1 = rng.normal(loc=10.0, scale=2.0, size=30)
    g2 = rng.normal(loc=12.5, scale=2.0, size=30)

    assump = check_two_sample_assumptions(g1, g2)
    assert assump["equal_variance_assumed"] is True

    df_clean = pd.DataFrame(
        {
            "grp": ["ctrl"] * 30 + ["trt"] * 30,
            "val": np.concatenate([g1, g2]),
        }
    )
    res = independent_two_sample_ttest(df_clean, value_col="val", group_col="grp")
    assert res["n"] == [30, 30]
    assert res["ci_95"][0] < res["mean_diff"] < res["ci_95"][1]
    assert res["p_value"] < 0.01

    num_warnings = verify_numeric_outputs(res)
    assert num_warnings == []


def test_verifier_blocks_unsafe_code_and_executes_safe_code() -> None:
    df = _make_sample_df()

    unsafe_ok, unsafe_issues = validate_code_ast("import os\nos.system('echo hi')")
    assert unsafe_ok is False
    assert any("system" in issue for issue in unsafe_issues)

    safe_code = "result = float(df['score'].mean())"
    exec_out = execute_analysis_code(safe_code, df)
    assert exec_out["executed"] is True
    assert isinstance(exec_out["namespace"]["result"], float)


def test_reporter_flags_causal_claims_on_observational_data() -> None:
    df = _make_sample_df()
    prof = profile_dataframe(df)
    summary = "Group B causes higher scores than Group A."

    causal_flags = check_causal_language(summary, study_design="observational")
    assert len(causal_flags) >= 1

    report = build_reliability_report(
        query="Compare score between groups",
        profile=prof,
        clarifications=[],
        summary_text=summary,
        study_design="observational",
    )
    assert report["status"] == "completed"
    assert len(report["causal_language_flags"]) >= 1
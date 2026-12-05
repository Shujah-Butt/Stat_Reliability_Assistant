# src/stats_engine.py
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import stats


def independent_two_sample_ttest(
    df: pd.DataFrame,
    value_col: str,
    group_col: str,
    alpha: float = 0.05,
) -> dict:
    sub = df[[value_col, group_col]].dropna()
    groups = sub[group_col].unique()
    if len(groups) != 2:
        raise ValueError(f"Expected exactly 2 groups in '{group_col}', found {len(groups)}.")

    g1 = sub.loc[sub[group_col] == groups[0], value_col].astype(float).to_numpy()
    g2 = sub.loc[sub[group_col] == groups[1], value_col].astype(float).to_numpy()

    # Assumption checks: Shapiro-Wilk (for moderate samples) & Levene variance test
    norm_g1 = stats.shapiro(g1).pvalue if 3 <= len(g1) <= 5000 else np.nan
    norm_g2 = stats.shapiro(g2).pvalue if 3 <= len(g2) <= 5000 else np.nan
    levene_p = stats.levene(g1, g2).pvalue if (len(g1) >= 2 and len(g2) >= 2) else np.nan

    equal_var = bool(not np.isnan(levene_p) and levene_p > alpha)
    t_stat, p_val = stats.ttest_ind(g1, g2, equal_var=equal_var)

    # Mean difference & 95% CI
    mean_diff = float(np.mean(g1) - np.mean(g2))
    n1, n2 = len(g1), len(g2)
    s1, s2 = np.std(g1, ddof=1), np.std(g2, ddof=1)

    if equal_var:
        df_deg = n1 + n2 - 2
        sp_pooled = np.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / df_deg)
        se = sp_pooled * np.sqrt(1 / n1 + 1 / n2)
    else:
        se = np.sqrt(s1**2 / n1 + s2**2 / n2)
        num = (s1**2 / n1 + s2**2 / n2) ** 2
        den = ((s1**2 / n1) ** 2) / (n1 - 1) + ((s2**2 / n2) ** 2) / (n2 - 1)
        df_deg = num / den

    t_crit = stats.t.ppf(1 - alpha / 2, df=df_deg)
    ci_low, ci_high = float(mean_diff - t_crit * se), float(mean_diff + t_crit * se)

    # Hedges' g (bias-corrected effect size)
    s_pooled_eff = np.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2))
    d = (np.mean(g1) - np.mean(g2)) / s_pooled_eff if s_pooled_eff > 0 else np.nan
    correction = 1 - (3 / (4 * (n1 + n2) - 9)) if (n1 + n2) > 3 else 1.0
    hedges_g = float(d * correction) if not np.isnan(d) else np.nan

    return {
        "test": "Welch's t-test" if not equal_var else "Student's two-sample t-test",
        "groups": [str(groups[0]), str(groups[1])],
        "n": [int(n1), int(n2)],
        "means": [float(np.mean(g1)), float(np.mean(g2))],
        "mean_diff": mean_diff,
        "ci_95": [ci_low, ci_high],
        "hedges_g": hedges_g,
        "t_stat": float(t_stat),
        "p_value": float(p_val),
        "assumptions": {
            "shapiro_p_group1": None if np.isnan(norm_g1) else float(norm_g1),
            "shapiro_p_group2": None if np.isnan(norm_g2) else float(norm_g2),
            "levene_p": None if np.isnan(levene_p) else float(levene_p),
            "equal_variance_assumed": equal_var,
        },
    }
def paired_comparison(
    df: pd.DataFrame,
    col_before: str,
    col_after: str,
    alpha: float = 0.05,
) -> dict:
    sub = df[[col_before, col_after]].dropna()
    before = sub[col_before].astype(float).to_numpy()
    after = sub[col_after].astype(float).to_numpy()
    diffs = after - before
    n = len(diffs)

    norm_p = float(stats.shapiro(diffs).pvalue) if 3 <= n <= 5000 else None
    use_parametric = norm_p is None or norm_p >= alpha

    mean_diff = float(np.mean(diffs))
    sd_diff = float(np.std(diffs, ddof=1)) if n > 1 else np.nan
    se_diff = sd_diff / np.sqrt(n) if n > 1 else np.nan

    if use_parametric and n > 1 and se_diff > 0:
        t_stat, p_val = stats.ttest_rel(after, before)
        t_crit = stats.t.ppf(1 - alpha / 2, df=n - 1)
        ci_low, ci_high = float(mean_diff - t_crit * se_diff), float(mean_diff + t_crit * se_diff)
        dz = float(mean_diff / sd_diff) if sd_diff > 0 else np.nan
        method = "Paired t-test"
        stat_val = float(t_stat)
        effect_size = {"cohens_dz": dz}
    else:
        w_stat, p_val = stats.wilcoxon(diffs)
        ci_low, ci_high = None, None
        method = "Wilcoxon signed-rank test"
        stat_val = float(w_stat)
        effect_size = {"median_diff": float(np.median(diffs))}

    return {
        "test": method,
        "n_pairs": int(n),
        "mean_diff": mean_diff,
        "ci_95": [ci_low, ci_high] if ci_low is not None else None,
        "statistic": stat_val,
        "p_value": float(p_val),
        "effect_size": effect_size,
        "assumptions": {
            "shapiro_p_diffs": norm_p,
            "parametric_assumed": use_parametric,
        },
    }


def chi_square_independence(
    df: pd.DataFrame,
    col_a: str,
    col_b: str,
) -> dict:
    sub = df[[col_a, col_b]].dropna()
    table = pd.crosstab(sub[col_a], sub[col_b])
    chi2, p_val, dof, expected = stats.chi2_contingency(table)

    min_expected = float(np.min(expected))
    low_expected_cells = int(np.sum(expected < 5.0))
    n_total = int(table.to_numpy().sum())
    min_dim = min(table.shape[0] - 1, table.shape[1] - 1)
    cramers_v = float(np.sqrt(chi2 / (n_total * min_dim))) if (n_total > 0 and min_dim > 0) else np.nan

    warnings: list[str] = []
    if min_expected < 5.0:
        warnings.append(
            f"Expected cell count below 5 detected ({low_expected_cells} cells; min expected = {min_expected:.2f}); chi-square approximation may be unreliable."
        )

    return {
        "test": "Pearson chi-square test of independence",
        "n": n_total,
        "dof": int(dof),
        "chi2_stat": float(chi2),
        "p_value": float(p_val),
        "cramers_v": cramers_v,
        "min_expected_count": min_expected,
        "low_expected_cells": low_expected_cells,
        "warnings": warnings,
    }
# src/assumptions.py
from __future__ import annotations
import numpy as np
from scipy import stats


def check_two_sample_assumptions(
    g1: np.ndarray,
    g2: np.ndarray,
    alpha: float = 0.05,
) -> dict:
    g1 = np.asarray(g1, dtype=float)
    g2 = np.asarray(g2, dtype=float)
    g1 = g1[~np.isnan(g1)]
    g2 = g2[~np.isnan(g2)]

    warnings: list[str] = []
    recommendations: list[str] = []

    norm_p1 = float(stats.shapiro(g1).pvalue) if 3 <= len(g1) <= 5000 else None
    norm_p2 = float(stats.shapiro(g2).pvalue) if 3 <= len(g2) <= 5000 else None
    levene_p = float(stats.levene(g1, g2).pvalue) if (len(g1) >= 2 and len(g2) >= 2) else None

    if (norm_p1 is not None and norm_p1 < alpha) or (norm_p2 is not None and norm_p2 < alpha):
        warnings.append("Normality assumption violated in at least one group (Shapiro-Wilk p < alpha).")
        recommendations.append("Consider Mann-Whitney U test or inspect skewness/outliers and sample size.")

    equal_var = True
    if levene_p is not None and levene_p < alpha:
        equal_var = False
        warnings.append("Equal-variance assumption violated (Levene's test p < alpha).")
        recommendations.append("Use Welch's two-sample t-test (equal_var=False) rather than pooled Student's t-test.")

    return {
        "shapiro_p_group1": norm_p1,
        "shapiro_p_group2": norm_p2,
        "levene_p": levene_p,
        "equal_variance_assumed": equal_var,
        "warnings": warnings,
        "recommendations": recommendations,
    }
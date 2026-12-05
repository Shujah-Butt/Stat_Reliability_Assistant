# src/profiler.py
from __future__ import annotations
import pandas as pd
import numpy as np


def profile_dataframe(df: pd.DataFrame) -> dict:
    n_rows, n_cols = df.shape
    columns_info = {}

    for col in df.columns:
        s = df[col]
        missing_count = int(s.isna().sum())
        missing_pct = float(missing_count / n_rows * 100) if n_rows > 0 else 0.0
        n_unique = int(s.nunique(dropna=True))

        if pd.api.types.is_bool_dtype(s):
            role = "boolean"
        elif pd.api.types.is_numeric_dtype(s):
            role = "numeric"
        elif pd.api.types.is_datetime64_any_dtype(s):
            role = "datetime"
        else:
            role = "categorical"

        col_summary = {
            "role": role,
            "dtype": str(s.dtype),
            "missing_count": missing_count,
            "missing_pct": round(missing_pct, 2),
            "n_unique": n_unique,
        }

        if role == "numeric":
            clean = s.dropna().astype(float)
            if len(clean) >= 4:
                q1, q3 = np.percentile(clean, [25, 75])
                iqr = q3 - q1
                outliers = clean[(clean < q1 - 1.5 * iqr) | (clean > q3 + 1.5 * iqr)]
                col_summary["outlier_count_iqr"] = int(len(outliers))
            else:
                col_summary["outlier_count_iqr"] = 0

        columns_info[col] = col_summary

    return {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "duplicate_rows": int(df.duplicated().sum()),
        "columns": columns_info,
    }

from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd


def main() -> None:
    rng = np.random.default_rng(2026)
    n = 60

    df = pd.DataFrame(
        {
            "group": ["Control"] * (n // 2) + ["Treatment"] * (n // 2),
            "score": np.concatenate(
                [
                    rng.normal(loc=52.0, scale=6.0, size=n // 2),
                    rng.normal(loc=56.5, scale=6.0, size=n // 2),
                ]
            ),
            "pre_score": rng.normal(loc=60.0, scale=5.0, size=n),
            "segment": ["Region_A", "Region_B", "Region_C"] * (n // 3),
            "outcome": ["Pass", "Fail"] * (n // 2),
            "notes_missing": [10.0 if i % 6 != 0 else np.nan for i in range(n)],
        }
    )
    df["post_score"] = df["pre_score"] + rng.normal(loc=3.0, scale=3.5, size=n)
    df.loc[0, "score"] = 115.0  # Intentional outlier for IQR profiling

    out_path = Path("sample_data/sample_tabular_data.csv")
    df.to_csv(out_path, index=False)
    print(f"Saved {out_path} ({len(df)} rows, {len(df.columns)} cols)")


if __name__ == "__main__":
    main()


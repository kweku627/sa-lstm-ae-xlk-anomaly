"""Comparison table generator for Phase 3 evaluation."""

from pathlib import Path

import pandas as pd

import config


EXPECTED_COLUMNS = [
    "Model",
    "AUC_PR",
    "AUC_ROC",
    "Macro_F1",
    "Precision",
    "Recall",
    "Training_Time_s",
    "Model_Size_MB",
    "Wilcoxon_p",
    "Effect_Size_Delta",
    "Significant",
]


def build_comparison_table(results: list, wilcoxon_result: dict = None) -> pd.DataFrame:
    """Build comparison table from a list of metric dictionaries."""
    df = pd.DataFrame(results).copy()
    if df.empty:
        return pd.DataFrame(columns=EXPECTED_COLUMNS)

    if "model" in df.columns and "Model" not in df.columns:
        df["Model"] = df["model"]

    if wilcoxon_result and "Model" in df.columns:
        mask = df["Model"] == "SA-LSTM-AE"
        df.loc[mask, "Wilcoxon_p"] = wilcoxon_result.get("p_value")
        df.loc[mask, "Effect_Size_Delta"] = wilcoxon_result.get("effect_size_delta")
        df.loc[mask, "Significant"] = wilcoxon_result.get("significant")

    for column in EXPECTED_COLUMNS:
        if column not in df.columns:
            df[column] = pd.NA

    if "AUC_PR" in df.columns:
        df["_AUC_PR_sort"] = pd.to_numeric(df["AUC_PR"], errors="coerce")
        df = df.sort_values("_AUC_PR_sort", ascending=False, na_position="last")
        df = df.drop(columns=["_AUC_PR_sort"])

    return df[EXPECTED_COLUMNS].reset_index(drop=True)


def save_comparison_table(df: pd.DataFrame, path: str = None) -> None:
    """Save the comparison table to CSV."""
    output_path = Path(path or config.COMPARISON_TABLE_PATH)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

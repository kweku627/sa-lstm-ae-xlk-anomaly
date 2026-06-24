"""Evaluation metrics for SA-LSTM-AE vs baselines."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

import config


def compute_metrics(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    threshold: float = None,
    model_name: str = "model",
) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_scores = np.asarray(y_scores, dtype=float)
    if threshold is None:
        threshold = float(np.percentile(y_scores, 95))
    y_pred = (y_scores >= threshold).astype(int)

    try:
        auc_pr = average_precision_score(y_true, y_scores)
    except ValueError:
        auc_pr = float("nan")
    try:
        auc_roc = roc_auc_score(y_true, y_scores)
    except ValueError:
        auc_roc = float("nan")

    return {
        "model": model_name,
        "AUC_PR": round(float(auc_pr), 4) if np.isfinite(auc_pr) else np.nan,
        "AUC_ROC": round(float(auc_roc), 4) if np.isfinite(auc_roc) else np.nan,
        "Macro_F1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "Precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "Threshold": round(float(threshold), 6),
    }


def wilcoxon_test(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    model_a: str = "SA-LSTM-AE",
    model_b: str = "LSTM-AE-Baseline",
) -> dict:
    scores_a = np.asarray(scores_a, dtype=float)
    scores_b = np.asarray(scores_b, dtype=float)
    if scores_a.shape != scores_b.shape or scores_a.size == 0:
        return {
            "test": "Wilcoxon signed-rank",
            "model_a": model_a,
            "model_b": model_b,
            "statistic": np.nan,
            "p_value": np.nan,
            "significant": False,
            "effect_size_delta": np.nan,
            "alpha": 0.05,
        }

    stat, p_value = wilcoxon(scores_a, scores_b, alternative="two-sided")
    n = len(scores_a)
    delta = 1 - (2 * stat) / (n * (n + 1) / 2)
    return {
        "test": "Wilcoxon signed-rank",
        "model_a": model_a,
        "model_b": model_b,
        "statistic": round(float(stat), 4),
        "p_value": round(float(p_value), 6),
        "significant": bool(p_value < 0.05),
        "effect_size_delta": round(float(delta), 4),
        "alpha": 0.05,
    }


def save_baseline_metrics(metrics: dict, path: str = None):
    output_path = Path(path or config.BASELINE_METRICS_PATH)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        return
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

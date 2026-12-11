"""Official ING Hubs Türkiye Datathon evaluation metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

SCORE_WEIGHTS: dict[str, float] = {
    "gini": 0.40,
    "recall_at_10perc": 0.30,
    "lift_at_10perc": 0.30,
}

BASELINE_SCORES: dict[str, float] = {
    "roc_auc": 0.6925726757936908,
    "recall_at_10perc": 0.18469015795868773,
    "lift_at_10perc": 1.847159286784029,
}


def recall_at_k(y_true: Any, y_prob: Any, k: float = 0.1) -> float:
    """Compute recall when labeling the top-k fraction of predicted probabilities positive."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    n = len(y_true_arr)
    if n == 0:
        return 0.0
    m = max(1, int(np.round(k * n)))
    order = np.argsort(-y_prob_arr, kind="mergesort")
    top = order[:m]

    tp_at_k = float(y_true_arr[top].sum())
    positives = float(y_true_arr.sum())
    return float(tp_at_k / positives) if positives > 0 else 0.0


def lift_at_k(y_true: Any, y_prob: Any, k: float = 0.1) -> float:
    """Compute lift (precision@k / prevalence) for the top-k predicted probabilities."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    n = len(y_true_arr)
    if n == 0:
        return 0.0
    m = max(1, int(np.round(k * n)))
    order = np.argsort(-y_prob_arr, kind="mergesort")
    top = order[:m]

    tp_at_k = float(y_true_arr[top].sum())
    precision_at_k = tp_at_k / m
    prevalence = float(y_true_arr.mean())
    return float(precision_at_k / prevalence) if prevalence > 0 else 0.0


def convert_auc_to_gini(auc: float) -> float:
    """Convert ROC AUC to Normalized Gini coefficient (2 * AUC - 1)."""
    return float(2.0 * auc - 1.0)


def evaluate_predictions(y_true: Any, y_prob: Any, k: float = 0.1) -> dict[str, float]:
    """Return ROC AUC, Gini, Recall@10%, Lift@10%, and the official composite score."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_prob_arr = np.asarray(y_prob, dtype=float)

    roc_auc = float(roc_auc_score(y_true_arr, y_prob_arr))
    gini = convert_auc_to_gini(roc_auc)
    recall = recall_at_k(y_true_arr, y_prob_arr, k=k)
    lift = lift_at_k(y_true_arr, y_prob_arr, k=k)

    baseline_gini = convert_auc_to_gini(BASELINE_SCORES["roc_auc"])
    composite = (
        SCORE_WEIGHTS["gini"] * (gini / baseline_gini)
        + SCORE_WEIGHTS["recall_at_10perc"] * (recall / BASELINE_SCORES["recall_at_10perc"])
        + SCORE_WEIGHTS["lift_at_10perc"] * (lift / BASELINE_SCORES["lift_at_10perc"])
    )

    return {
        "roc_auc": roc_auc,
        "gini": gini,
        "recall_at_10": recall,
        "lift_at_10": lift,
        "composite_score": float(composite),
    }


def ing_hubs_datathon_metric(y_true: Any, y_prob: Any) -> float:
    """Compute the official weighted composite competition metric."""
    return evaluate_predictions(y_true, y_prob, k=0.1)["composite_score"]

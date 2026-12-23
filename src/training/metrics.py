"""Cost-sensitive metrics and validation-only threshold selection."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def expected_cost(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    fn_cost: float = 10.0,
    fp_cost: float = 1.0,
) -> float:
    """Compute total asymmetric misclassification cost.

    A missed failure (FN) is costlier than a false alarm (FP).
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float(fn * fn_cost + fp * fp_cost)


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    fn_cost: float = 10.0,
    fp_cost: float = 1.0,
) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    total_cost = float(fn * fn_cost + fp * fp_cost)
    cost_per_sample = total_cost / max(len(y_true), 1)

    metrics: dict[str, Any] = {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0,
        "pr_auc": float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "total_cost": total_cost,
        "cost_per_sample": float(cost_per_sample),
    }
    return metrics


def find_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    fn_cost: float = 10.0,
    fp_cost: float = 1.0,
    min_recall: float = 0.85,
) -> tuple[float, dict[str, Any]]:
    """Select decision threshold on validation data to minimize expected cost.

    Prefers thresholds achieving recall >= min_recall; falls back to global
    minimum cost if no threshold meets min_recall.
    """
    candidates = np.linspace(0.05, 0.95, 181)
    best_meeting = None
    best_any = None

    for th in candidates:
        m = compute_binary_metrics(y_true, y_prob, threshold=float(th), fn_cost=fn_cost, fp_cost=fp_cost)
        if best_any is None or m["total_cost"] < best_any[1]["total_cost"]:
            best_any = (float(th), m)
        if m["recall"] >= min_recall:
            if best_meeting is None or m["total_cost"] < best_meeting[1]["total_cost"]:
                best_meeting = (float(th), m)

    return best_meeting if best_meeting is not None else best_any

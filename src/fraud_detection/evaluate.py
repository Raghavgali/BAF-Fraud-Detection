"""Evaluation metrics and the promotion gate.

Operates on probability scores (not the model), so it is decoupled from how the
model was built. The operating point is chosen by FPR budget — the fraud-detection
metric that matters — exactly as validated in notebooks/02_base.ipynb.
"""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)


def choose_threshold(
    y_true: np.ndarray, y_scores: np.ndarray, target_fpr: float
) -> float:
    """Return the decision threshold whose FPR is closest to ``target_fpr``."""
    fpr, _, thresholds = roc_curve(y_true, y_scores)
    idx = int(np.argmin(np.abs(fpr - target_fpr)))
    return float(thresholds[idx])


def evaluate_at_threshold(
    y_true: np.ndarray, y_scores: np.ndarray, threshold: float
) -> dict[str, float]:
    """Compute recall/precision/FPR at a threshold, plus threshold-free AUCs."""
    y_pred = (y_scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "threshold": round(float(threshold), 4),
        "recall": round(tp / (tp + fn), 4) if (tp + fn) else 0.0,
        "precision": round(tp / (tp + fp), 4) if (tp + fp) else 0.0,
        "fpr": round(fp / (fp + tn), 4) if (fp + tn) else 0.0,
        "roc_auc": round(float(roc_auc_score(y_true, y_scores)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_scores)), 4),
    }


def evaluate_at_fpr(
    y_true: np.ndarray, y_scores: np.ndarray, target_fpr: float = 0.05
) -> dict[str, float]:
    """Pick the threshold at the target FPR and report metrics there."""
    threshold = choose_threshold(y_true, y_scores, target_fpr)
    return evaluate_at_threshold(y_true, y_scores, threshold)


def passes_gate(metrics: dict[str, float], min_recall: float, max_fpr: float) -> bool:
    """Promotion gate: a model is only fit to be champion if it clears both bars.

    Guards against shipping a broken run — e.g. a training bug that tanks recall,
    or a threshold that blows past the FPR budget.
    """
    return metrics["recall"] >= min_recall and metrics["fpr"] <= max_fpr

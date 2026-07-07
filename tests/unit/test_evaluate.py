"""Unit tests for evaluate.py — the metrics + promotion gate.

These pin the *decisions* that control whether a model ships: the FPR-budget
threshold choice and the pass/fail gate boundaries. Pure logic, no model, no I/O.
"""

import numpy as np

from fraud_detection.evaluate import (
    evaluate_at_fpr,
    evaluate_at_threshold,
    passes_gate,
)


def test_perfect_separation_gives_ideal_metrics():
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_scores = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])
    m = evaluate_at_threshold(y_true, y_scores, threshold=0.5)
    assert m["recall"] == 1.0
    assert m["precision"] == 1.0
    assert m["fpr"] == 0.0
    assert m["roc_auc"] == 1.0


def test_evaluate_at_fpr_respects_budget_and_reports_all_metrics():
    rng = np.random.default_rng(0)
    n = 4000
    y_true = rng.integers(0, 2, n)
    # Scores correlated with the label so the ROC has a usable operating point.
    y_scores = np.clip(0.5 * y_true + rng.normal(0, 0.3, n), 0, 1)

    m = evaluate_at_fpr(y_true, y_scores, target_fpr=0.05)

    assert abs(m["fpr"] - 0.05) < 0.03  # chosen operating point near the budget
    assert 0.0 < m["recall"] <= 1.0
    assert {
        "threshold",
        "recall",
        "precision",
        "fpr",
        "roc_auc",
        "pr_auc",
    } <= set(m.keys())


def test_gate_passes_when_both_bars_cleared():
    assert passes_gate({"recall": 0.60, "fpr": 0.04}, min_recall=0.45, max_fpr=0.06)


def test_gate_fails_on_low_recall():
    assert not passes_gate({"recall": 0.40, "fpr": 0.04}, min_recall=0.45, max_fpr=0.06)


def test_gate_fails_on_high_fpr():
    assert not passes_gate({"recall": 0.60, "fpr": 0.08}, min_recall=0.45, max_fpr=0.06)


def test_gate_boundary_is_inclusive():
    # recall == min and fpr == max must still pass (>= and <=).
    assert passes_gate({"recall": 0.45, "fpr": 0.06}, min_recall=0.45, max_fpr=0.06)

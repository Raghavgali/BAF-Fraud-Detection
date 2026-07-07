"""Unit tests for fraud_detection.monitoring.drift.

Covers the drift job's real logic: frame loading/alignment, the Evidently
data-drift run on synthetic clean-vs-shifted frames, and the JSON summary
sidecar. Uses small BAF-shaped frames (drift needs no trained model), so these
stay fast.
"""

from __future__ import annotations

import json

import pytest

from fraud_detection.monitoring import drift
from fraud_detection.serving.schemas import TransactionPayload

# The 27 model-input columns, straight from the request contract.
FEATURE_COLS = list(
    drift.build_column_mapping(TransactionPayload).numerical_features
) + list(drift.build_column_mapping(TransactionPayload).categorical_features)

# Continuous columns to shift hard when manufacturing drift (well over the 0.3
# share threshold once moved outside the reference range).
_SHIFT_COLS = [
    "income",
    "name_email_similarity",
    "customer_age",
    "session_length_in_minutes",
    "days_since_request",
    "intended_balcon_amount",
    "velocity_6h",
    "velocity_24h",
    "velocity_4w",
    "proposed_credit_limit",
    "credit_risk_score",
    "zip_count_4w",
]


def _write(frame, path):
    frame.to_parquet(path)
    return path


# ── _read_frame ──────────────────────────────────────────────────────────


def test_read_frame_subsets_to_feature_columns(make_baf, tmp_path):
    path = _write(make_baf(n=50), tmp_path / "ref.parquet")
    out = drift._read_frame(path, FEATURE_COLS)
    # Exactly the model inputs, in order; the target/EDA columns are dropped.
    assert list(out.columns) == FEATURE_COLS
    assert "fraud_bool" not in out.columns


def test_read_frame_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        drift._read_frame(tmp_path / "nope.parquet", FEATURE_COLS)


def test_read_frame_missing_columns_raises(make_baf, tmp_path):
    frame = make_baf(n=20).drop(columns=["income"])
    path = _write(frame, tmp_path / "bad.parquet")
    with pytest.raises(ValueError, match="missing model-input columns"):
        drift._read_frame(path, FEATURE_COLS)


# ── run_drift ────────────────────────────────────────────────────────────


def test_run_drift_clean_does_not_trigger(make_baf, tmp_path):
    ref = _write(make_baf(n=800, seed=1), tmp_path / "ref.parquet")
    cur = _write(make_baf(n=800, seed=2), tmp_path / "cur.parquet")

    summary = drift.run_drift(ref, cur, tmp_path / "reports")

    assert summary["n_features"] == len(FEATURE_COLS)
    assert summary["triggered"] is False
    assert summary["drift_share"] < summary["threshold"]
    # The HTML artifact is actually written.
    from pathlib import Path

    assert Path(summary["report_html"]).exists()


def test_run_drift_shifted_triggers(make_baf, tmp_path):
    ref = _write(make_baf(n=800, seed=1), tmp_path / "ref.parquet")
    shifted = make_baf(n=800, seed=1).copy()
    for col in _SHIFT_COLS:
        shifted[col] = shifted[col] * 5 + 10_000  # far outside reference range
    cur = _write(shifted, tmp_path / "cur.parquet")

    summary = drift.run_drift(ref, cur, tmp_path / "reports")

    assert summary["triggered"] is True
    # share >= threshold already implies a large drifted-column count; assert the
    # bulk of the shifted columns registered without pinning an exact number
    # (Evidently's per-column test can leave one borderline column just under).
    assert summary["drift_share"] >= summary["threshold"]
    assert summary["n_drifted"] >= len(_SHIFT_COLS) - 2


# ── emit_metrics ─────────────────────────────────────────────────────────


def test_emit_metrics_writes_json_sidecar(tmp_path, monkeypatch):
    # No pushgateway configured -> pure file write, no network.
    monkeypatch.setattr(drift, "PUSHGATEWAY_URL", None)
    summary = {
        "timestamp": "20260702T000000Z",
        "n_features": 27,
        "n_drifted": 3,
        "drift_share": 0.1,
        "dataset_drift": False,
        "threshold": 0.3,
        "triggered": False,
        "report_html": "x.html",
    }

    drift.emit_metrics(summary, tmp_path)

    written = json.loads((tmp_path / "latest_drift.json").read_text())
    assert written == summary

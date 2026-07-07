"""Data-drift detection for the fraud serving model.

Compares a frozen **reference** snapshot (the data the champion was validated on)
against recent **current** traffic (the raw payloads logged by ``/predict``) using
Evidently, then:

  1. saves a rich HTML report (the artifact you screenshot for the portfolio),
  2. writes a machine-readable drift summary (``latest_drift.json``) and, if a
     Prometheus pushgateway is configured, pushes a drift gauge, and
  3. returns a summary the orchestrator (Airflow ``drift_dag``) reads to decide
     whether to trigger the retrain DAG.

This module lives inside the installed ``fraud_detection`` package so the Airflow
worker can ``from fraud_detection.monitoring.drift import run_drift`` with no path
hacks. ``monitoring/evidently/run_drift.py`` is a thin CLI wrapper over it.

Scope — DATA DRIFT only. This is the label-free *leading* signal that drives
retraining (see the monitoring discussion: data drift triggers retrain, the
evaluation gate in train.py decides whether the retrain is allowed to ship).
Two siblings arrive in Phase 9 with the simulator, because each needs a data
source that does not exist yet:
  * Prediction drift  — needs the logged prediction/score column.
  * Performance drift  — needs delayed ground-truth labels fed via ``/feedback``.

NOTE: ``data/reference.parquet`` must be produced first (a frozen sample of the
training data). Until the ``/predict`` request log (Phase 9) exists, point
``DRIFT_CURRENT_PATH`` at any recent batch of raw transactions to exercise this.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import get_args

import pandas as pd
from evidently import ColumnMapping
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report
from loguru import logger
from pydantic import BaseModel

from fraud_detection.serving.schemas import TransactionPayload

# ── Config (env-overridable; sensible local defaults) ──
REFERENCE_PATH = Path(os.getenv("DRIFT_REFERENCE_PATH", "data/reference.parquet"))
CURRENT_PATH = Path(os.getenv("DRIFT_CURRENT_PATH", "data/current.parquet"))
OUTPUT_DIR = Path(os.getenv("DRIFT_OUTPUT_DIR", "monitoring/evidently/reports"))
# Share of columns that must drift for the dataset to count as drifted (the
# retrain trigger). 0.3 = "a third of the model's inputs moved".
DRIFT_SHARE_THRESHOLD = float(os.getenv("DRIFT_SHARE_THRESHOLD", "0.3"))
PUSHGATEWAY_URL = os.getenv("PROMETHEUS_PUSHGATEWAY_URL")  # optional


def build_column_mapping(model: type[BaseModel]) -> ColumnMapping:
    """Derive Evidently's numeric/categorical split from the request schema.

    Using the pydantic contract as the source of truth keeps the drift columns
    in lock-step with what the model actually consumes — no hand-maintained list
    that can silently fall out of sync with ``features.py``.

    NOTE: the binary 0/1 flags are typed ``int`` in the schema, so they land in
    ``numerical_features`` — which matches how the model treats them (passthrough
    numerics, not one-hot). Evidently auto-selects an appropriate test per column.
    """
    mapping = ColumnMapping()
    mapping.target = None  # data-drift only: no target/prediction columns
    mapping.prediction = None

    numerical: list[str] = []
    categorical: list[str] = []
    for name, field in model.model_fields.items():
        annotation = field.annotation
        # Unwrap Optional[...] / "X | None" if a field is ever made nullable.
        union_args = get_args(annotation)
        if union_args:
            annotation = next(
                (a for a in union_args if a is not type(None)), annotation
            )
        if annotation in (int, float):
            numerical.append(name)
        else:  # str / bool / anything else → categorical
            categorical.append(name)

    mapping.numerical_features = numerical
    mapping.categorical_features = categorical
    return mapping


def _read_frame(path: Path, feature_cols: list[str]) -> pd.DataFrame:
    """Load a parquet/csv frame and align it to the model-input columns only.

    Reference data (full BAF) carries the target + dropped columns; current data
    (logged payloads) carries only the 28 inputs. Subsetting both to the schema's
    feature set makes them directly comparable and ignores anything irrelevant.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Produce a reference snapshot (frozen sample of "
            f"training data) and/or point DRIFT_CURRENT_PATH at recent traffic."
        )
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing model-input columns: {missing}")
    return df.loc[:, feature_cols]


def run_drift(
    reference_path: Path = REFERENCE_PATH,
    current_path: Path = CURRENT_PATH,
    output_dir: Path = OUTPUT_DIR,
) -> dict:
    """Run the Evidently data-drift report and return a summary dict."""
    mapping = build_column_mapping(TransactionPayload)
    feature_cols = list(mapping.numerical_features) + list(mapping.categorical_features)

    reference = _read_frame(reference_path, feature_cols)
    current = _read_frame(current_path, feature_cols)
    logger.info(
        "Drift check: reference={} rows, current={} rows, {} features",
        len(reference),
        len(current),
        len(feature_cols),
    )

    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference, current_data=current, column_mapping=mapping)

    output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    html_path = output_dir / f"drift_report_{ts}.html"
    report.save_html(str(html_path))

    # DataDriftPreset's first metric is the dataset-level DatasetDriftMetric.
    drift = report.as_dict()["metrics"][0]["result"]
    summary = {
        "timestamp": ts,
        "n_features": int(drift["number_of_columns"]),
        "n_drifted": int(drift["number_of_drifted_columns"]),
        "drift_share": float(drift["share_of_drifted_columns"]),
        "dataset_drift": bool(drift["dataset_drift"]),
        "threshold": DRIFT_SHARE_THRESHOLD,
        "triggered": float(drift["share_of_drifted_columns"]) >= DRIFT_SHARE_THRESHOLD,
        "report_html": str(html_path),
    }
    return summary


def emit_metrics(summary: dict, output_dir: Path = OUTPUT_DIR) -> None:
    """Persist the summary as JSON and, if configured, push to a pushgateway.

    The JSON sidecar is what the Airflow drift_dag reads to branch on. The
    pushgateway push (opt-in via env) is the production-correct way to surface
    a *batch* job's metric to Prometheus, since the job isn't long-lived enough
    to be scraped.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "latest_drift.json").write_text(json.dumps(summary, indent=2))

    if not PUSHGATEWAY_URL:
        return
    from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

    registry = CollectorRegistry()
    Gauge(
        "fraud_data_drift_share",
        "Share of model-input columns that drifted vs reference",
        registry=registry,
    ).set(summary["drift_share"])
    Gauge(
        "fraud_data_drift_detected",
        "1 if dataset-level data drift was detected",
        registry=registry,
    ).set(int(summary["dataset_drift"]))
    push_to_gateway(PUSHGATEWAY_URL, job="fraud_drift", registry=registry)
    logger.info("Pushed drift metrics to {}", PUSHGATEWAY_URL)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fraud model data-drift check")
    parser.add_argument("--reference", type=Path, default=REFERENCE_PATH)
    parser.add_argument("--current", type=Path, default=CURRENT_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    summary = run_drift(args.reference, args.current, args.output_dir)
    emit_metrics(summary, args.output_dir)

    level = "warning" if summary["triggered"] else "success"
    logger.log(
        level.upper(),
        "{} — {}/{} cols drifted (share={:.2f}, threshold={:.2f}). Report: {}",
        "DRIFT DETECTED" if summary["triggered"] else "No significant drift",
        summary["n_drifted"],
        summary["n_features"],
        summary["drift_share"],
        summary["threshold"],
        summary["report_html"],
    )


if __name__ == "__main__":
    main()

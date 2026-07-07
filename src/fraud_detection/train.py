"""Reproducible training pipeline: fit → evaluate gate → log signed model → register.

Run with ``python -m fraud_detection.train`` (or ``make train``). Fits the validated
SMOTE + XGBoost recipe, logs a *signed* model to MLflow, and promotes it to the
``@champion`` alias only if it clears the evaluation gate.
"""

import os
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from loguru import logger
from mlflow.models import infer_signature
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.preprocessing import FunctionTransformer
from xgboost import XGBClassifier

from fraud_detection.data import load_data, split_data
from fraud_detection.evaluate import evaluate_at_fpr, passes_gate
from fraud_detection.features import build_feature_transformer, prepare_X

# ── Validated config (the Optuna result from notebooks/02_base.ipynb) ──
# Frozen on purpose: training is reproducible "fit with known-good params", not a
# hyperparameter search. Tuning lives in the notebook, not here.
PARAMS = {
    "data_path": os.getenv("TRAIN_DATA_PATH", "notebooks/data/Base.csv"),
    "smote_sampling_strategy": 0.1,
    "xgb_hyperparameters": {
        "n_estimators": 350,
        "max_depth": 3,
        "learning_rate": 0.123,
        "subsample": 0.674,
        "colsample_bytree": 0.817,
        "min_child_weight": 4,
        "gamma": 4.72,
        "reg_lambda": 1.32,
        "eval_metric": "logloss",
        "tree_method": "hist",
        "random_state": 42,
    },
}
RANDOM_STATE = 42

# Operating point + promotion gate
TARGET_FPR = 0.05
GATE_MAX_FPR = 0.06  # a little slack around the 5% budget
GATE_MIN_RECALL = 0.45  # floor below the validated ~0.56 — catches a broken run

MODEL_NAME = "fraud_xgb"

# Drift reference: a frozen sample of the training distribution that monitoring
# (monitoring/evidently/run_drift.py) compares live traffic against.
REFERENCE_PATH = Path(os.getenv("REFERENCE_DATA_PATH", "data/reference.parquet"))
REFERENCE_SAMPLE_ROWS = 10_000


def _save_reference_snapshot(features: pd.DataFrame) -> Path:
    """Freeze a sample of the training features as the drift reference.

    A few thousand rows is plenty for the per-column distribution tests, and
    keeps the committed/loaded artifact small. The frame carries the raw input
    columns; the drift job subsets to the model-input schema on its side.
    """
    REFERENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    n = min(REFERENCE_SAMPLE_ROWS, len(features))
    sample = features.sample(n=n, random_state=RANDOM_STATE)
    sample.to_parquet(REFERENCE_PATH)
    logger.info("Saved drift reference: {} rows -> {}", n, REFERENCE_PATH)
    return REFERENCE_PATH


def build_pipeline(params: dict) -> Pipeline:
    """The imblearn training pipeline.

    imblearn's ``Pipeline`` (not sklearn's) is required so the SMOTE step is a
    valid pipeline step that fires *only* at ``fit`` and is skipped at predict.
    Step 1 drops the EDA columns *inside* the pipeline so the transform is
    self-contained and identical at train and serve time.
    """
    smote_ratio = params.get("smote_sampling_strategy", 0.1)
    xgb_params = params.get("xgb_hyperparameters", {})
    return Pipeline(
        steps=[
            ("column_dropper", FunctionTransformer(prepare_X)),
            ("feature_processing", build_feature_transformer()),
            (
                "sampler",
                SMOTE(sampling_strategy=smote_ratio, random_state=RANDOM_STATE),
            ),
            ("classifier", XGBClassifier(**xgb_params)),
        ]
    )


def _build_inference_model(fitted: Pipeline) -> SklearnPipeline:
    """Strip the SMOTE step → a plain sklearn pipeline for serving.

    SMOTE only resamples at fit time and is a no-op at predict, so the served
    model never needs it. Logging a *sklearn* (not imblearn) pipeline keeps
    imbalanced-learn — a train-only dependency — out of the serving image, while
    reusing the already-fitted preprocessor and classifier (no refitting).
    """
    return SklearnPipeline(
        steps=[
            ("column_dropper", fitted.named_steps["column_dropper"]),
            ("feature_processing", fitted.named_steps["feature_processing"]),
            ("classifier", fitted.named_steps["classifier"]),
        ]
    )


def train_and_log(
    params: dict = PARAMS,
    experiment_name: str = "fraud_xgb_smote",
) -> str:
    """Run the full training pipeline and log a signed, registered model.

    Returns:
        The MLflow run id.
    """
    data_path = params.get("data_path")
    if not data_path:
        raise ValueError("params['data_path'] is required")

    if tracking_uri := os.getenv("MLFLOW_TRACKING_URI"):
        mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    logger.info("Loading data from {}", data_path)
    df = load_data(data_path)
    X_train, X_test, y_train, y_test = split_data(df)  # noqa: N806 (X = feature matrix)
    logger.info(
        "Temporal split — train {} (months {}-{}) / "
        "test {} (months {}-{}, fraud {:.3%})",
        X_train.shape,
        int(X_train["month"].min()),
        int(X_train["month"].max()),
        X_test.shape,
        int(X_test["month"].min()),
        int(X_test["month"].max()),
        y_test.mean(),
    )

    reference_path = _save_reference_snapshot(X_train)
    pipeline = build_pipeline(params)

    with mlflow.start_run() as run:
        run_id = run.info.run_id
        logger.info("MLflow run {}", run_id)

        pipeline.fit(X_train, y_train)
        inference_model = _build_inference_model(pipeline)

        # Score on the untouched, realistically-imbalanced test set
        y_scores = inference_model.predict_proba(X_test)[:, 1]
        metrics = evaluate_at_fpr(y_test, y_scores, target_fpr=TARGET_FPR)
        threshold = metrics["threshold"]
        logger.info("Test metrics: {}", metrics)

        # Params, metrics, and the chosen decision threshold (no more magic 0.17)
        mlflow.log_params(params["xgb_hyperparameters"])
        mlflow.log_param("smote_sampling_strategy", params["smote_sampling_strategy"])
        mlflow.log_param("target_fpr", TARGET_FPR)
        mlflow.log_param("decision_threshold", threshold)
        mlflow.log_metrics({k: v for k, v in metrics.items() if k != "threshold"})

        # Signed model: the signature describes the RAW input the API sends,
        # which kills the train/serve skew the old expected_columns.json patched.
        signature = infer_signature(X_test, inference_model.predict(X_test))
        mlflow.sklearn.log_model(
            sk_model=inference_model,
            artifact_path="model",
            signature=signature,
            input_example=X_test.head(5),
        )
        # Log the drift reference alongside the model for lineage.
        mlflow.log_artifact(str(reference_path), artifact_path="reference")

        _register_and_gate(run_id, threshold, metrics)

    return run_id


def _register_and_gate(run_id: str, threshold: float, metrics: dict) -> None:
    """Register the model and set @champion only if the gate passes.

    The registry needs a database-backed MLflow server (Phase 2). When running
    standalone against the local ./mlruns file store, registration is skipped so
    the fit + log path can still be smoke-tested.
    """
    if not os.getenv("MLFLOW_TRACKING_URI"):
        logger.warning(
            "No MLFLOW_TRACKING_URI — skipping registry (needs Phase 2 server)"
        )
        return

    client = mlflow.MlflowClient()
    version = mlflow.register_model(f"runs:/{run_id}/model", MODEL_NAME).version
    client.set_model_version_tag(
        MODEL_NAME, version, "decision_threshold", str(threshold)
    )

    recall, fpr = metrics["recall"], metrics["fpr"]
    if passes_gate(metrics, GATE_MIN_RECALL, GATE_MAX_FPR):
        client.set_registered_model_alias(MODEL_NAME, "champion", version)
        logger.success(
            "v{} PROMOTED to @champion (recall={}, fpr={})", version, recall, fpr
        )
    else:
        logger.warning(
            "v{} failed the gate (recall={}, fpr={}); unchanged", version, recall, fpr
        )


if __name__ == "__main__":
    train_and_log()

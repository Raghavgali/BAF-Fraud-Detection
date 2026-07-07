"""Shared pytest fixtures.

The integration tests need a real, loadable model — but without a registry, an
MLflow server, or the 1M-row dataset (option a). So we synthesise a small
BAF-shaped frame, train a tiny XGBoost through the *real* training pipeline,
save it with ``mlflow.sklearn``, and point ``MODEL_URI`` at the local path. That
exercises the genuine load + predict_proba path the API uses in production.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

# Valid coded categories (subset of the BAF datasheet sets used in data.py).
_CATEGORIES = {
    "payment_type": ["AA", "AB", "AC", "AD", "AE"],
    "employment_status": ["CA", "CB", "CC", "CD", "CE", "CF", "CG"],
    "housing_status": ["BA", "BB", "BC", "BD", "BE", "BF", "BG"],
    "source": ["INTERNET", "TELEAPP"],
    "device_os": ["linux", "macintosh", "other", "windows", "x11"],
}


def make_synthetic_baf(
    n: int = 1500, fraud_rate: float = 0.05, seed: int = 42
) -> pd.DataFrame:
    """Build a schema-valid, BAF-shaped frame (all 32 columns).

    Fraud rate is kept low (~5%) so SMOTE's ``sampling_strategy=0.1`` stays
    feasible (it can only oversample) while leaving enough minority rows for the
    default k-neighbours.
    """
    rng = np.random.default_rng(seed)
    n_fraud = max(int(n * fraud_rate), 10)
    fraud = np.zeros(n, dtype=int)
    fraud[:n_fraud] = 1
    rng.shuffle(fraud)

    def rint(lo: int, hi: int) -> np.ndarray:
        return rng.integers(lo, hi, n)

    return pd.DataFrame(
        {
            "fraud_bool": fraud,
            "income": rng.uniform(0, 1, n),
            "name_email_similarity": rng.uniform(0, 1, n),
            "customer_age": rint(18, 90),
            "prev_address_months_count": rng.integers(-1, 400, n),
            "current_address_months_count": rng.integers(-1, 400, n),
            "bank_months_count": rng.integers(-1, 60, n),
            "session_length_in_minutes": rng.uniform(-1, 60, n),
            "device_distinct_emails_8w": rng.integers(-1, 5, n),
            "days_since_request": rng.uniform(0, 30, n),
            "intended_balcon_amount": rng.uniform(-20, 100, n),
            "zip_count_4w": rint(0, 5000),
            "velocity_6h": rng.uniform(0, 15000, n),
            "velocity_24h": rng.uniform(0, 15000, n),
            "velocity_4w": rng.uniform(0, 15000, n),
            "bank_branch_count_8w": rint(0, 2500),
            "date_of_birth_distinct_emails_4w": rint(0, 40),
            "credit_risk_score": rint(-200, 400),
            "proposed_credit_limit": rng.uniform(0, 2000, n),
            "device_fraud_count": np.zeros(n, dtype=int),
            "month": rint(0, 8),
            "email_is_free": rint(0, 2),
            "phone_home_valid": rint(0, 2),
            "phone_mobile_valid": rint(0, 2),
            "has_other_cards": rint(0, 2),
            "foreign_request": rint(0, 2),
            "keep_alive_session": rint(0, 2),
            "payment_type": rng.choice(_CATEGORIES["payment_type"], n),
            "employment_status": rng.choice(_CATEGORIES["employment_status"], n),
            "housing_status": rng.choice(_CATEGORIES["housing_status"], n),
            "source": rng.choice(_CATEGORIES["source"], n),
            "device_os": rng.choice(_CATEGORIES["device_os"], n),
        }
    )


@pytest.fixture
def make_baf():
    """Expose the synthetic-data factory to tests needing custom frames."""
    return make_synthetic_baf


@pytest.fixture(scope="session")
def synthetic_df() -> pd.DataFrame:
    """One shared synthetic frame (treat as read-only — copy before mutating)."""
    return make_synthetic_baf()


@pytest.fixture(scope="session")
def tiny_model_uri(tmp_path_factory, synthetic_df) -> str:
    """Train a tiny model through the real pipeline and return its local path."""
    import mlflow.sklearn

    from fraud_detection.data import split_data
    from fraud_detection.train import _build_inference_model, build_pipeline

    params = {
        "smote_sampling_strategy": 0.1,
        "xgb_hyperparameters": {
            "n_estimators": 20,  # tiny + fast; we test plumbing, not accuracy
            "max_depth": 3,
            "tree_method": "hist",
            "eval_metric": "logloss",
            "random_state": 42,
        },
    }
    X_train, _, y_train, _ = split_data(synthetic_df)  # noqa: N806
    fitted = build_pipeline(params).fit(X_train, y_train)
    inference_model = _build_inference_model(fitted)

    path = tmp_path_factory.mktemp("model") / "tiny"
    mlflow.sklearn.save_model(inference_model, str(path))
    return str(path)


@pytest.fixture(scope="session")
def _model_env(tiny_model_uri):
    """Point config at the local tiny model before the API is imported.

    Setting MODEL_URI to a local path makes app.load_champion take the offline
    branch (no registry call). Real env vars beat any local .env in pydantic.
    """
    os.environ["MODEL_URI"] = tiny_model_uri
    from fraud_detection.config import get_settings

    get_settings.cache_clear()
    return tiny_model_uri


@pytest.fixture
def client(_model_env, tmp_path):
    """A TestClient with the tiny model loaded via the lifespan hook."""
    from fastapi.testclient import TestClient

    from fraud_detection.monitoring import traffic
    from fraud_detection.serving import app as appmod

    # Redirect traffic capture to a tmp file so /predict calls in tests don't
    # write into the repo's data/ directory.
    traffic.CURRENT_PATH = tmp_path / "current.parquet"

    with TestClient(appmod.app) as test_client:
        yield test_client

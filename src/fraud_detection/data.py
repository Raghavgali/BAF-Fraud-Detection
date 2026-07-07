"""Data loading, schema validation, and the leakage-safe train/test split.

Single responsibility: get raw BAF data in, validate it against the input contract,
and split it on the *real* ~1%-fraud distribution. Resampling (SMOTE) is deliberately
NOT here — it belongs in the training pipeline (``train.py``) so it only ever fires on
the training fold at fit time and never leaks into the test set or serving.
"""

from pathlib import Path

import pandas as pd
import pandera as pa
from pandera.typing import Series

from fraud_detection.features import TARGET

# Temporal split: fit on the earlier months, hold out the latest as the test set.
# BAF's `month` (0–7) is a real time index and fraud prevalence rises across it, so a
# time-based split mirrors production (train on the past, score the future) and drops
# the random split's optimism from mixing future-month rows into training. On Base,
# months 0–5 vs 6–7 lands at ~80/20 — the same holdout fraction as the old split.
TEST_MONTH_CUTOFF: int = 6  # rows with month >= cutoff form the held-out test set

# Documented category sets from the BAF datasheet (used for schema validation).
_PAYMENT_TYPES = ["AA", "AB", "AC", "AD", "AE"]
_EMPLOYMENT_STATUSES = ["CA", "CB", "CC", "CD", "CE", "CF", "CG"]
_HOUSING_STATUSES = ["BA", "BB", "BC", "BD", "BE", "BF", "BG"]
_SOURCES = ["INTERNET", "TELEAPP"]
_DEVICE_OS = ["linux", "macintosh", "other", "windows", "x11"]


class InputSchema(pa.DataFrameModel):
    """Validation contract for the raw BAF training frame (all 32 columns).

    Catches schema drift (missing/renamed columns, wrong dtypes) and data-quality
    issues (non-binary target, unexpected categories) before they reach training.
    Sentinel columns allow ``-1`` (BAF encodes "missing" as ``-1``, not NaN).
    """

    # Target
    fraud_bool: Series[int] = pa.Field(isin=[0, 1])

    # Normalised / bounded numerics
    income: Series[float] = pa.Field(ge=0.0, le=1.0)
    name_email_similarity: Series[float] = pa.Field(ge=0.0, le=1.0)
    customer_age: Series[int] = pa.Field(ge=0)

    # Sentinel-bearing numerics (-1 = missing)
    prev_address_months_count: Series[int] = pa.Field(ge=-1)
    current_address_months_count: Series[int] = pa.Field(ge=-1)
    bank_months_count: Series[int] = pa.Field(ge=-1)
    session_length_in_minutes: Series[float] = pa.Field(ge=-1)
    device_distinct_emails_8w: Series[int] = pa.Field(ge=-1)

    # Unbounded / loosely-checked numerics
    days_since_request: Series[float] = pa.Field(ge=0)
    intended_balcon_amount: Series[float]
    zip_count_4w: Series[int] = pa.Field(ge=0)
    velocity_6h: Series[float]
    velocity_24h: Series[float]
    velocity_4w: Series[float]
    bank_branch_count_8w: Series[int] = pa.Field(ge=0)
    date_of_birth_distinct_emails_4w: Series[int] = pa.Field(ge=0)
    credit_risk_score: Series[int]
    proposed_credit_limit: Series[float] = pa.Field(ge=0)
    device_fraud_count: Series[int] = pa.Field(ge=0)
    month: Series[int] = pa.Field(ge=0)

    # Binary flags
    email_is_free: Series[int] = pa.Field(isin=[0, 1])
    phone_home_valid: Series[int] = pa.Field(isin=[0, 1])
    phone_mobile_valid: Series[int] = pa.Field(isin=[0, 1])
    has_other_cards: Series[int] = pa.Field(isin=[0, 1])
    foreign_request: Series[int] = pa.Field(isin=[0, 1])
    keep_alive_session: Series[int] = pa.Field(isin=[0, 1])

    # Categoricals (documented coded categories)
    payment_type: Series[str] = pa.Field(isin=_PAYMENT_TYPES)
    employment_status: Series[str] = pa.Field(isin=_EMPLOYMENT_STATUSES)
    housing_status: Series[str] = pa.Field(isin=_HOUSING_STATUSES)
    source: Series[str] = pa.Field(isin=_SOURCES)
    device_os: Series[str] = pa.Field(isin=_DEVICE_OS)

    class Config:
        coerce = True  # coerce dtypes on validation (e.g. read_csv int/float quirks)
        strict = True  # reject unexpected/missing columns — enforces the exact contract


def load_data(path: str | Path) -> pd.DataFrame:
    """Load the BAF dataset and validate it against :class:`InputSchema`.

    Args:
        path: Path to a ``.csv`` or ``.parquet`` file.

    Returns:
        A schema-validated (and dtype-coerced) DataFrame.

    Raises:
        pandera.errors.SchemaError: if the data violates the input contract.
        ValueError: if the file extension is unsupported.
    """
    path = Path(path)
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    elif path.suffix == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError(
            f"Unsupported file type: {path.suffix} (expected .csv or .parquet)"
        )
    return InputSchema.validate(df)


def split_data(
    df: pd.DataFrame,
    month_cutoff: int = TEST_MONTH_CUTOFF,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split temporally on ``month``: earlier months train, latest months test.

    Rows with ``month >= month_cutoff`` form the held-out test set; everything
    earlier is training. This is a time-based split — no shuffling, no
    stratification — so it mirrors production (fit on the past, score the future)
    and guarantees no future-month row ever leaks into training, which a random
    split does not. The test set keeps the real per-month fraud prevalence and is
    never touched by SMOTE. Feature-column dropping is left to
    ``features.prepare_X`` downstream — this function only separates the target
    and splits.

    Args:
        df: Validated input frame (see :func:`load_data`).
        month_cutoff: First month assigned to the test set (default 6 → months 6, 7).

    Returns:
        ``(X_train, X_test, y_train, y_test)`` — X frames still include all feature
        columns (the EDA-dropped columns are removed later by ``prepare_X``).
    """
    X = df.drop(columns=[TARGET])  # noqa: N806 (X = feature matrix)
    y = df[TARGET]
    is_test = X["month"] >= month_cutoff
    return X[~is_test], X[is_test], y[~is_test], y[is_test]

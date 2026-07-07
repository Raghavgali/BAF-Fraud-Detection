"""Feature contract: the single source of truth for transforms, shared by train & serve.

Every transformation that must behave identically at training and serving time
lives here. The principle that kills train/serve skew: anything that "looks at the
data to pick a value" (imputation modes, encoder categories) is learned at ``fit``
on the training split and frozen, never recomputed per request.
``build_feature_transformer()`` returns an *unfitted* ``ColumnTransformer``; fitting
happens inside the training pipeline in ``train.py``.
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

# ── Feature contract ────────────────────────────────────────────────────────
# These constants define exactly how the 32 raw BAF columns map into model inputs.
# Decisions made during EDA (what to drop) are baked in here as constants; the
# transforms that must run at both train and serve time are built below.

TARGET: str = "fraud_bool"

# Dropped before the transformer ever sees the data (see notebooks/02_base.ipynb):
#   - device_fraud_count       → constant column (zero variance)
#   - prev_address_months_count→ >70% missing (-1 sentinel)
#   - intended_balcon_amount   → >70% missing (negative sentinel)
#   - month                    → raw calendar index; not a generalizing feature
#     (all test months lie beyond the training range) and it doubles as the
#     temporal split / drift key, so it stays out of the model's inputs.
DROP_COLS: list[str] = [
    "device_fraud_count",
    "prev_address_months_count",
    "intended_balcon_amount",
    "month",
]

# Columns whose missingness is encoded as the sentinel -1; imputed with the
# training-set mode (learned at fit, frozen at transform).
IMPUTE_COLS: list[str] = [
    "current_address_months_count",
    "bank_months_count",
    "session_length_in_minutes",
    "device_distinct_emails_8w",
]

# Categorical columns → one-hot encoded; unseen categories at serve time are
# handled natively (zero-filled) so a single live request never breaks alignment.
CATEGORICAL_COLS: list[str] = [
    "payment_type",
    "employment_status",
    "housing_status",
    "source",
    "device_os",
]

# The BAF dataset encodes "missing" as -1 in the IMPUTE_COLS (no real NaNs).
MISSING_SENTINEL: int = -1


def prepare_X(df: pd.DataFrame) -> pd.DataFrame:  # noqa: N802 (X = feature matrix)
    """Return the feature frame: drop the target and the EDA-decided drop columns.

    Safe to call at serve time, where ``TARGET`` is absent — ``errors="ignore"``
    means missing columns are skipped rather than raising. Does not mutate input.

    Args:
        df: Raw input frame (training rows, or a batch of live requests).

    Returns:
        A new DataFrame containing only the feature columns the transformer expects.
    """
    return df.drop(columns=[TARGET, *DROP_COLS], errors="ignore")


def build_feature_transformer() -> ColumnTransformer:
    """Build the (unfitted) feature transformer shared by training and serving.

    Three branches over the feature columns produced by :func:`prepare_X`:

    =============  =====  =======================================================
    Branch         Cols   Transform
    =============  =====  =======================================================
    impute          4     SimpleImputer(missing_values=-1, strategy="most_frequent")
    encode          5     OneHotEncoder(handle_unknown="ignore")
    passthrough    19     unchanged (clean numerics, via remainder)
    =============  =====  =======================================================

    The returned object is **unfitted** on purpose: it is fitted inside the
    training pipeline (``train.py``) so the learned modes and encoder categories
    come from the training split only. That same fitted object is logged to
    MLflow, so serving reproduces the transform exactly.

    Returns:
        An unfitted ``ColumnTransformer`` to slot into an sklearn/imblearn Pipeline.
    """
    return ColumnTransformer(
        transformers=[
            (
                "impute",
                SimpleImputer(
                    missing_values=MISSING_SENTINEL, strategy="most_frequent"
                ),
                IMPUTE_COLS,
            ),
            (
                "encode",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_COLS,
            ),
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,  # clean output names for the MLflow signature
    )

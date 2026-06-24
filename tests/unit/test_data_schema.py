"""Unit tests for data.py — the pandera input contract and the split.

The *rejections* matter most: this schema is the guardrail that stops malformed
data from reaching training or serving, so we assert it raises on each class of
bad input, not just that good input passes.
"""

import pandera as pa
import pytest

from fraud_detection.data import InputSchema, split_data


def test_valid_frame_passes(synthetic_df):
    validated = InputSchema.validate(synthetic_df)
    assert len(validated) == len(synthetic_df)


def test_rejects_out_of_range_income(synthetic_df):
    bad = synthetic_df.copy()
    bad.loc[bad.index[0], "income"] = 5.0  # bounded to [0, 1]
    with pytest.raises(pa.errors.SchemaError):
        InputSchema.validate(bad)


def test_rejects_unknown_category(synthetic_df):
    bad = synthetic_df.copy()
    bad.loc[bad.index[0], "device_os"] = "plan9"  # not a coded category
    with pytest.raises(pa.errors.SchemaError):
        InputSchema.validate(bad)


def test_rejects_non_binary_target(synthetic_df):
    bad = synthetic_df.copy()
    bad.loc[bad.index[0], "fraud_bool"] = 2  # must be 0/1
    with pytest.raises(pa.errors.SchemaError):
        InputSchema.validate(bad)


def test_rejects_extra_column(synthetic_df):
    bad = synthetic_df.copy()
    bad["surprise_column"] = 1  # strict=True forbids unexpected columns
    with pytest.raises(pa.errors.SchemaError):
        InputSchema.validate(bad)


def test_split_preserves_size_and_fraud_rate(synthetic_df):
    X_train, X_test, y_train, y_test = split_data(  # noqa: N806
        synthetic_df, test_size=0.2, random_state=0
    )
    assert len(X_train) + len(X_test) == len(synthetic_df)
    assert len(X_test) == pytest.approx(0.2 * len(synthetic_df), abs=1)
    # stratification keeps both folds at (nearly) the same fraud rate
    assert abs(y_train.mean() - y_test.mean()) < 0.02
    # target column is separated out of the feature matrices
    assert "fraud_bool" not in X_train.columns

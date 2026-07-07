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


def test_temporal_split_holds_out_latest_months(synthetic_df):
    X_train, X_test, _, _ = split_data(synthetic_df, month_cutoff=6)  # noqa: N806
    # Every row is accounted for and the target is separated out.
    assert len(X_train) + len(X_test) == len(synthetic_df)
    assert "fraud_bool" not in X_train.columns
    # The defining invariant of a *time* split: no future month leaks into
    # training, and the test set is exactly the months at/after the cutoff.
    assert X_train["month"].max() < 6
    assert X_test["month"].min() >= 6
    assert set(X_test["month"].unique()) <= {6, 7}

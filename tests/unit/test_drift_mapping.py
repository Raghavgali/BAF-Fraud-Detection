"""Unit test for run_drift.build_column_mapping.

monitoring/ is a scripts dir (not an installed package), so load the module by
file path. Verifies the Evidently column mapping derived from the request schema
covers exactly the model inputs and splits numeric vs categorical correctly.
"""

import importlib.util
from pathlib import Path

from fraud_detection.features import CATEGORICAL_COLS
from fraud_detection.serving.schemas import TransactionPayload

_RUN_DRIFT = (
    Path(__file__).resolve().parents[2] / "monitoring" / "evidently" / "run_drift.py"
)
_spec = importlib.util.spec_from_file_location("run_drift", _RUN_DRIFT)
run_drift = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_drift)


def test_column_mapping_covers_all_model_inputs():
    mapping = run_drift.build_column_mapping(TransactionPayload)
    mapped = set(mapping.numerical_features) | set(mapping.categorical_features)
    assert mapped == set(TransactionPayload.model_fields)  # all 28 inputs covered
    assert mapping.target is None
    assert mapping.prediction is None


def test_categoricals_are_classified_as_categorical():
    mapping = run_drift.build_column_mapping(TransactionPayload)
    assert set(CATEGORICAL_COLS) <= set(mapping.categorical_features)
    # the str categoricals must not leak into the numeric branch
    assert not (set(CATEGORICAL_COLS) & set(mapping.numerical_features))

"""Unit test for the drift module's build_column_mapping.

The drift logic now lives in the installed package, so it imports normally.
Verifies the Evidently column mapping derived from the request schema covers
exactly the model inputs and splits numeric vs categorical correctly.
"""

from fraud_detection.features import CATEGORICAL_COLS
from fraud_detection.monitoring import drift
from fraud_detection.serving.schemas import TransactionPayload


def test_column_mapping_covers_all_model_inputs():
    mapping = drift.build_column_mapping(TransactionPayload)
    mapped = set(mapping.numerical_features) | set(mapping.categorical_features)
    assert mapped == set(TransactionPayload.model_fields)  # all 27 inputs covered
    assert mapping.target is None
    assert mapping.prediction is None


def test_categoricals_are_classified_as_categorical():
    mapping = drift.build_column_mapping(TransactionPayload)
    assert set(CATEGORICAL_COLS) <= set(mapping.categorical_features)
    # the str categoricals must not leak into the numeric branch
    assert not (set(CATEGORICAL_COLS) & set(mapping.numerical_features))

"""Unit tests for features.py — the shared train/serve feature contract."""

from fraud_detection.features import (
    DROP_COLS,
    IMPUTE_COLS,
    TARGET,
    build_feature_transformer,
    prepare_X,
)


def test_prepare_x_drops_target_and_eda_columns(synthetic_df):
    out = prepare_X(synthetic_df)
    assert TARGET not in out.columns
    for col in DROP_COLS:
        assert col not in out.columns
    assert len(out.columns) == 27  # 32 raw - target - 4 dropped
    # input frame is not mutated
    assert TARGET in synthetic_df.columns


def test_prepare_x_is_safe_without_target(make_baf):
    # Serve time: incoming payloads have no fraud_bool — must not raise.
    serve_frame = make_baf(n=10).drop(columns=[TARGET])
    out = prepare_X(serve_frame)
    assert len(out.columns) == 27


def test_transformer_handles_unseen_category(synthetic_df):
    transformer = build_feature_transformer()
    features = prepare_X(synthetic_df)
    transformer.fit(features)

    batch = features.head(5).copy()
    batch["device_os"] = "NOT_A_REAL_OS"  # never seen at fit
    out = transformer.transform(batch)
    assert out.shape[0] == 5  # handle_unknown="ignore" → no crash


def test_imputer_replaces_missing_sentinel(make_baf):
    features = prepare_X(make_baf(n=300, seed=1))
    transformer = build_feature_transformer()
    transformer.fit(features)

    row = features.head(1).copy()
    row["bank_months_count"] = -1  # the BAF "missing" sentinel
    out = transformer.transform(row)

    names = list(transformer.get_feature_names_out())
    impute_positions = [i for i, name in enumerate(names) if name in IMPUTE_COLS]
    assert impute_positions  # the imputed columns survive into the output
    assert all(out[0, i] != -1 for i in impute_positions)  # sentinel replaced

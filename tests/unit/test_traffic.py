"""Unit tests for fraud_detection.monitoring.traffic — the current-traffic store.

Covers the real behaviour the drift loop depends on: records buffer and flush to
parquet, the on-disk window is bounded (retention), and the captured frame keeps
the payload columns the drift job will subset to.
"""

from __future__ import annotations

from collections import deque

import pandas as pd
import pytest

from fraud_detection.monitoring import traffic

_PAYLOAD = {"income": 0.3, "customer_age": 40, "device_os": "windows"}


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    """Point the store at a tmp file and start every test with a clean buffer."""
    monkeypatch.setattr(traffic, "CURRENT_PATH", tmp_path / "current.parquet")
    monkeypatch.setattr(traffic, "_buffer", deque(maxlen=traffic.MAX_ROWS))
    monkeypatch.setattr(traffic, "_since_flush", 0)


def test_record_flushes_after_threshold(tmp_path, monkeypatch):
    monkeypatch.setattr(traffic, "FLUSH_EVERY", 5)
    # Four records: buffered, nothing on disk yet.
    for _ in range(4):
        traffic.record(dict(_PAYLOAD))
    assert not (tmp_path / "current.parquet").exists()
    # The fifth crosses the threshold and triggers the flush.
    traffic.record(dict(_PAYLOAD))

    out = pd.read_parquet(tmp_path / "current.parquet")
    assert len(out) == 5
    # Payload columns are preserved; the capture timestamp is added.
    assert set(_PAYLOAD).issubset(out.columns)
    assert traffic._TS_COLUMN in out.columns


def test_explicit_flush_writes_buffered_rows(tmp_path):
    traffic.record(dict(_PAYLOAD))
    traffic.record(dict(_PAYLOAD))
    traffic.flush()  # e.g. the shutdown flush, below the FLUSH_EVERY threshold

    out = pd.read_parquet(tmp_path / "current.parquet")
    assert len(out) == 2


def test_flush_with_empty_buffer_is_a_noop(tmp_path):
    traffic.flush()
    assert not (tmp_path / "current.parquet").exists()


def test_window_is_bounded_to_maxlen(tmp_path, monkeypatch):
    # Tiny window + flush-every-record so we can watch retention evict old rows.
    monkeypatch.setattr(traffic, "_buffer", deque(maxlen=3))
    monkeypatch.setattr(traffic, "FLUSH_EVERY", 1)
    for age in range(10):
        traffic.record({**_PAYLOAD, "customer_age": age})

    out = pd.read_parquet(tmp_path / "current.parquet")
    # Only the last 3 records survive the rolling window.
    assert len(out) == 3
    assert sorted(out["customer_age"]) == [7, 8, 9]

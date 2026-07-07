"""Current-traffic capture: append live ``/predict`` payloads to a rolling parquet.

This is the *write* side of the drift loop; ``drift.py`` is the read side. The
serving app calls :func:`record` for every scored request and :func:`flush` on
shutdown. The captured file (``DRIFT_CURRENT_PATH``, shared with ``drift.py`` by
contract) becomes the "current" distribution the drift job compares against the
frozen training reference — without it, ``current.parquet`` never exists and the
whole drift → retrain loop is dead.

Design:
  * Records are buffered in memory in a bounded ``deque`` (the rolling window), so
    retention is automatic and we never read-modify-write parquet per request.
  * A flush writes the *whole* window to parquet atomically (temp file +
    ``os.replace``) so a concurrent drift read never sees a half-written file.
  * A lock guards the buffer: FastAPI runs sync endpoints in a threadpool, so
    ``record`` calls overlap.
  * Capture is best-effort — the serving app wraps these calls in try/except so a
    telemetry failure can never break a prediction.

NOTE (single writer): this assumes one process owns the file. When the API is
scaled to multiple replicas (load testing), switch to per-replica shards in a
directory that ``pd.read_parquet(dir)`` reads as one dataset — a shared single
file would be clobbered.
"""

from __future__ import annotations

import os
import threading
from collections import deque
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pandas as pd
from loguru import logger

# Shared with drift.py via the same env var so producer and consumer always agree
# on where the "current" traffic lives.
CURRENT_PATH = Path(os.getenv("DRIFT_CURRENT_PATH", "data/current.parquet"))

# Rolling window kept in memory and mirrored to disk. A few tens of thousands of
# rows is ample for the per-column drift tests and keeps the artifact small.
MAX_ROWS = int(os.getenv("TRAFFIC_LOG_MAX_ROWS", "50000"))
# Write to disk once this many records accumulate since the last flush.
FLUSH_EVERY = int(os.getenv("TRAFFIC_LOG_FLUSH_EVERY", "100"))

# UTC capture time. The drift job subsets to model-input columns, so this extra
# column is ignored there but is useful for windowing and debugging.
_TS_COLUMN = "_logged_at"

_lock = threading.Lock()
_buffer: deque[dict] = deque(maxlen=MAX_ROWS)
_since_flush = 0


def record(payload: dict) -> None:
    """Buffer one raw request payload; flush every ``FLUSH_EVERY`` records.

    Call once per scored request with ``payload.model_dump()``. Cheap and
    thread-safe — the periodic flush does the actual parquet write.
    """
    global _since_flush
    row = {**payload, _TS_COLUMN: datetime.now(UTC).isoformat()}
    with _lock:
        _buffer.append(row)
        _since_flush += 1
        due = _since_flush >= FLUSH_EVERY
    if due:
        flush()


def flush() -> None:
    """Write the current in-memory window to parquet atomically.

    Snapshots the buffer under the lock, then writes outside it to keep the lock
    hold short. The temp-file + ``os.replace`` swap means a concurrent drift read
    always sees a complete file (the old one or the new one, never a partial). The
    buffer itself is never drained — it *is* the rolling window — so a failed
    write loses nothing; the rows persist and go out on the next flush.
    """
    global _since_flush
    with _lock:
        if not _buffer:
            return
        rows = list(_buffer)
        _since_flush = 0

    frame = pd.DataFrame(rows)
    CURRENT_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = CURRENT_PATH.with_name(f".{CURRENT_PATH.name}.{uuid4().hex}.tmp")
    frame.to_parquet(tmp)
    os.replace(tmp, CURRENT_PATH)
    logger.debug("Flushed {} traffic rows -> {}", len(rows), CURRENT_PATH)

"""Span fingerprint SQL; every call runs on the receiver writer connection."""

from __future__ import annotations

import logging
import sqlite3

log = logging.getLogger(__name__)

# Each row delete seeks the random fingerprint key index, about 1.7k rows/s on a cold multi-GB file. Once at least this
# many fingerprints and at least half of the table have expired, one rebuild keeps the live rows and drops the rest.
REBUILD_MIN_ROWS = 100_000

INSERT = "INSERT INTO span_fingerprints (trace_id, span_id, seen_ns) VALUES (?, ?, ?) ON CONFLICT(trace_id, span_id) DO NOTHING"
# keep, truncate, reinsert; the temporary copy lives only inside the rebuild transaction
_REBUILD = (
    "CREATE TEMP TABLE fingerprint_keep AS SELECT trace_id, span_id, seen_ns FROM span_fingerprints WHERE seen_ns >= ?",
    "DELETE FROM span_fingerprints",
    "INSERT INTO span_fingerprints (trace_id, span_id, seen_ns) SELECT trace_id, span_id, seen_ns FROM temp.fingerprint_keep",
    "DROP TABLE temp.fingerprint_keep",
)


def rebuild_expired(c: sqlite3.Connection, cutoff: int) -> int:
    """Rebuild the table in one transaction when the expired backlog is large and at least half of it.

    Return the expired fingerprints it removed, or 0 when the row path applies or the rebuild failed.
    """
    expired = c.execute("SELECT count(*) FROM (SELECT 1 FROM span_fingerprints WHERE seen_ns < ? LIMIT ?)",
                        (cutoff, REBUILD_MIN_ROWS)).fetchone()[0]
    if expired < REBUILD_MIN_ROWS:
        return 0
    expired = c.execute("SELECT count(*) FROM span_fingerprints WHERE seen_ns < ?", (cutoff,)).fetchone()[0]
    live = c.execute("SELECT count(*) FROM (SELECT 1 FROM span_fingerprints WHERE seen_ns >= ? LIMIT ?)",
                     (cutoff, expired + 1)).fetchone()[0]
    if live > expired:
        return 0
    log.info("telemetry receiver: rebuilding span_fingerprints to drop %d expired rows and keep %d", expired, live)
    try:
        c.execute("BEGIN IMMEDIATE")
        c.execute(_REBUILD[0], (cutoff,))
        for statement in _REBUILD[1:]:
            c.execute(statement)
        c.commit()
    except sqlite3.Error:
        c.rollback()
        log.exception("telemetry fingerprint rebuild failed; deleting expired fingerprints row by row")
        return 0
    except BaseException:
        c.rollback()
        raise
    return expired

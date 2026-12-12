"""Explicit offline reclaim. SQLite owns the atomic rewrite; no live files are swapped or unlinked."""

from __future__ import annotations

import fcntl
import json
import os
import shutil
import sqlite3
import stat
from contextlib import closing
from pathlib import Path

from .capacity import measure_retained_files
from .paths import MAX_BYTES, SQLITE_FILE_SUFFIXES, database_path
from .process import open_receiver_lock
from .store import SCHEMA_VERSION

_RECLAIM_RESERVE = 128 << 20


class _Refused(Exception):
    """The preconditions for an offline rebuild were not met."""


def _check_files(path: Path) -> None:
    # Never follow telemetry-directory or database aliases, or operate on linked SQLite sidecars.
    if not stat.S_ISDIR(path.parent.lstat().st_mode):
        raise _Refused("telemetry directory is not a real directory")
    for suffix in SQLITE_FILE_SUFFIXES:
        file = path.with_name(path.name + suffix)
        try:
            info = file.lstat()
        except FileNotFoundError:
            if not suffix:
                raise _Refused("no telemetry database") from None
            continue
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.getuid():
            raise _Refused(f"{file.name} is not a single-link regular file owned by this user")


def _preflight(directory: Path, size: int) -> None:
    # VACUUM can need twice the existing DB size in free space for its transient copy and journal.
    required = 2 * size + _RECLAIM_RESERVE
    if (free := shutil.disk_usage(directory).free) < required:
        raise _Refused(f"need {required} free bytes on the telemetry volume; have {free}")
    # The SQLite Unix VFS may place its transient copy on a different volume. Check its first
    # writable temporary directory too, without changing process-global SQLite or environment state.
    for candidate in (os.getenv("SQLITE_TMPDIR"), os.getenv("TMPDIR"), "/var/tmp", "/usr/tmp", "/tmp", "."):
        if not candidate or not Path(candidate).is_dir() or not os.access(candidate, os.W_OK | os.X_OK):
            continue
        if (free := shutil.disk_usage(candidate).free) < size + _RECLAIM_RESERVE:
            raise _Refused(f"need {size + _RECLAIM_RESERVE} free bytes in SQLite's temporary directory; have {free}")
        break


def _vacuum(path: Path) -> None:
    # mode=rw cannot create a missing database. Exclusive locking is kept for the entire rewrite;
    # even a serve read transaction that does not take receiver.lock must finish first.
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=rw", uri=True, timeout=0, isolation_level=None)) as db:
        db.execute("PRAGMA locking_mode = EXCLUSIVE")
        try:
            db.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as exc:
            if exc.sqlite_errorcode & 0xff in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                raise _Refused("telemetry database is busy; close telemetry readers and retry") from None
            raise
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if not 1 <= version <= SCHEMA_VERSION or db.execute(
            "SELECT 1 FROM sqlite_schema WHERE type='table' AND name='viewer_meta'"
        ).fetchone() is None:
            raise _Refused("not a supported telemetry database")
        db.execute("COMMIT")
        if db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]:
            raise _Refused("telemetry WAL is busy; close telemetry readers and retry")
        # A legacy database cannot enable incremental vacuum while in WAL mode. SQLite can recover
        # a rollback journal after interruption; the receiver restores WAL mode on startup.
        if db.execute("PRAGMA journal_mode = DELETE").fetchone()[0] != "delete":
            raise _Refused("could not enter rollback-journal mode; close telemetry readers and retry")
        db.execute("PRAGMA synchronous = FULL")
        db.execute("PRAGMA auto_vacuum = INCREMENTAL")
        db.execute("VACUUM")
        if db.execute("PRAGMA journal_mode = WAL").fetchone()[0] != "wal":
            raise RuntimeError("could not restore telemetry WAL mode")


def run_reclaim(home: Path) -> int:
    """Run in a maintenance CLI process, not a receiver worker or product event loop."""
    path = database_path(home.absolute())
    try:
        _check_files(path)
        lock = open_receiver_lock(path.parent)
        try:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise _Refused("stop the receiver or other reclaim process before retrying") from None
            _check_files(path)
            before = measure_retained_files(path, require_db=True)
            _preflight(path.parent, before.used_bytes)
            _vacuum(path)
            after = measure_retained_files(path, require_db=True)
        finally:
            os.close(lock)
    except (FileNotFoundError, _Refused) as exc:
        print(json.dumps({"status": "refused", "error": str(exc)}))
        return 1
    except (OSError, sqlite3.Error, RuntimeError, KeyboardInterrupt) as exc:
        print(json.dumps({"status": "failed", "error": str(exc) or "interrupted"}))
        return 1
    within_cap = after.used_bytes <= MAX_BYTES
    print(json.dumps({
        "status": "reclaimed" if within_cap else "still_over_cap",
        "max_bytes": MAX_BYTES,
        "bytes_before": before.used_bytes,
        "bytes_after": after.used_bytes,
        **after.as_file_dict(),
    }))
    return 0 if within_cap else 1

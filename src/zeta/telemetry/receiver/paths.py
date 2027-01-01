"""Import-free leaf (stdlib only) for receiver paths, retention limits, and the startup progress mark."""

import os
import sqlite3
import time
from pathlib import Path

from ...locking import open_created

RAW_DAYS = 14
ROLLUP_DAYS = 90
MAX_BYTES = 1 << 30
SQLITE_FILE_SUFFIXES = ("", "-wal", "-shm", "-journal")
# Under telemetry/: the starting writer touches it while it migrates and catches up, and removes it when ready.
STARTUP_PROGRESS = "receiver-startup"
PROGRESS_TOUCH_SECONDS = 1.0
PROGRESS_VM_STEPS = 10_000


def database_path(home: Path) -> Path:
    return home / "telemetry" / "telemetry.sqlite3"


def sqlite_file_paths(path: Path) -> tuple[Path, Path, Path, Path]:
    return (
        path,
        path.with_name(path.name + "-wal"),
        path.with_name(path.name + "-shm"),
        path.with_name(path.name + "-journal"),
    )


class StartupProgress:
    """Show the launching supervisor that the writer's startup still moves (autostart.STARTUP_STALL_SECONDS).

    The writer touches ``telemetry/receiver-startup`` at most once per ``PROGRESS_TOUCH_SECONDS``: at
    each startup step, and from a SQLite progress handler, so one long migration statement counts as
    progress while a deadlocked writer thread touches nothing. Removed when startup ends.
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        self._next = 0.0

    def touch(self) -> int:
        now = time.monotonic()
        if now >= self._next:
            self._next = now + PROGRESS_TOUCH_SECONDS
            try:
                descriptor = open_created(self._path, os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
                try:
                    os.utime(descriptor)
                finally:
                    os.close(descriptor)
            except OSError:  # the supervisor then sees no progress and, after its window, ends this start
                pass
        return 0  # SQLite continues the statement

    def watch(self, connection: sqlite3.Connection) -> None:
        connection.set_progress_handler(self.touch, PROGRESS_VM_STEPS)

    def close(self) -> None:
        try:
            self._path.unlink(missing_ok=True)
        except OSError:
            pass


def startup_progress_mark(marker: Path) -> int | None:
    """The mark's mtime; only a change counts as progress, so a missing or foreign file counts from the launch."""
    try:
        return os.stat(marker, follow_symlinks=False).st_mtime_ns
    except OSError:
        return None

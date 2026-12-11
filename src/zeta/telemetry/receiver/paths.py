"""Import-free leaf (stdlib only) for receiver paths, sizes, and retention limits."""

from pathlib import Path
from typing import NamedTuple

RAW_DAYS = 14
ROLLUP_DAYS = 90
MAX_BYTES = 1 << 30


def database_path(home: Path) -> Path:
    return home / "telemetry" / "telemetry.sqlite3"


SQLITE_FILE_SUFFIXES = ("", "-wal", "-shm")


class DatabaseSize(NamedTuple):
    db_bytes: int
    wal_bytes: int
    shm_bytes: int

    @property
    def total(self) -> int:
        return sum(self)


def database_size(path: Path) -> DatabaseSize:
    def size(suffix: str) -> int:
        try:
            return path.with_name(path.name + suffix).stat().st_size
        except FileNotFoundError:  # checkpoint/close can remove a sidecar at any time
            return 0

    return DatabaseSize(*(size(suffix) for suffix in SQLITE_FILE_SUFFIXES))


def used_bytes(home: Path) -> int:
    return database_size(database_path(home)).total

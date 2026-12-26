"""Import-free leaf (stdlib only) for receiver paths and retention limits."""

from pathlib import Path

RAW_DAYS = 14
ROLLUP_DAYS = 90
MAX_BYTES = 1 << 30
SQLITE_FILE_SUFFIXES = ("", "-wal", "-shm", "-journal")
# Under telemetry/: the starting writer touches it while it migrates and catches up, and removes it when ready.
STARTUP_PROGRESS = "receiver-startup"


def database_path(home: Path) -> Path:
    return home / "telemetry" / "telemetry.sqlite3"


def sqlite_file_paths(path: Path) -> tuple[Path, Path, Path, Path]:
    return (
        path,
        path.with_name(path.name + "-wal"),
        path.with_name(path.name + "-shm"),
        path.with_name(path.name + "-journal"),
    )

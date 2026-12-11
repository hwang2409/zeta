"""Import-free leaf (stdlib only) for receiver paths, sizes, and retention limits."""

from pathlib import Path

RAW_DAYS = 14
ROLLUP_DAYS = 90
MAX_BYTES = 1 << 30


def database_path(home: Path) -> Path:
    return home / "telemetry" / "telemetry.sqlite3"


def physical_bytes(path: Path) -> dict[str, int]:
    sizes = {}
    for key, suffix in (("db_bytes", ""), ("wal_bytes", "-wal"), ("shm_bytes", "-shm")):
        try:
            sizes[key] = path.with_name(path.name + suffix).stat().st_size
        except FileNotFoundError:
            sizes[key] = 0
    return sizes


def used_bytes(home: Path) -> int:
    return sum(physical_bytes(database_path(home)).values())

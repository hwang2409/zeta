"""Stable per-home machine identity and display-only hostname."""

from __future__ import annotations

import contextlib
import fcntl
import os
import re
import secrets
import socket
import stat
from pathlib import Path

from ..core.fsio import write_all
from ..locking import open_created

_MACHINE_ID_FILE = ".machine-id"
_MACHINE_ID_LOCK = ".machine-id.lock"
_HEX_32 = re.compile(r"[0-9a-f]{32}\Z")
_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
_FILE_FLAGS = os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0)
_MAX_HOSTNAME_CHARS = 255


class FleetMachineIdError(OSError):
    """Raised when the private per-home machine ID cannot be read or created safely."""


def valid_machine_id(value: object) -> bool:
    return type(value) is str and _HEX_32.match(value) is not None


def display_hostname() -> str | None:
    """Return a bounded display-only hostname, never used as an identity key."""
    try:
        raw = socket.gethostname()
    except OSError:
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    return cleaned[:_MAX_HOSTNAME_CHARS]


def _check_private_regular(
    fd: int, *, label: str, opened_for_read: bool = False
) -> None:
    info = os.fstat(fd)
    links_ok = info.st_nlink in (0, 1) if opened_for_read else info.st_nlink == 1
    if (
        not stat.S_ISREG(info.st_mode)
        or not links_ok
        or info.st_uid != os.geteuid()
        or stat.S_IMODE(info.st_mode) != 0o600
    ):
        raise FleetMachineIdError(f"{label} must be a private regular file")


def _read_machine_id_fd(home_fd: int) -> str | None:
    try:
        fd = os.open(_MACHINE_ID_FILE, os.O_RDONLY | _FILE_FLAGS, dir_fd=home_fd)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise FleetMachineIdError("cannot open machine identity") from exc
    try:
        _check_private_regular(fd, label=_MACHINE_ID_FILE, opened_for_read=True)
        raw = os.read(fd, 65)
    except OSError as exc:
        raise FleetMachineIdError("cannot read machine identity") from exc
    finally:
        os.close(fd)
    try:
        value = raw.decode("ascii").strip()
    except UnicodeDecodeError as exc:
        raise FleetMachineIdError("machine identity is invalid") from exc
    if not valid_machine_id(value):
        raise FleetMachineIdError("machine identity is invalid")
    return value


def ensure_machine_id(home: Path) -> str:
    """Read or atomically create a private 32-hex machine ID under ``home/.machine-id``."""
    resolved = Path(home).expanduser().absolute()
    try:
        resolved.mkdir(parents=True, exist_ok=True, mode=0o700)
        home_fd = os.open(resolved, _DIR_FLAGS)
    except OSError as exc:
        raise FleetMachineIdError("cannot open zeta home for machine identity") from exc
    try:
        existing = _read_machine_id_fd(home_fd)
        if existing is not None:
            return existing
        try:
            lock_fd = open_created(
                _MACHINE_ID_LOCK,
                os.O_RDWR | os.O_CREAT | _FILE_FLAGS,
                0o600,
                dir_fd=home_fd,
            )
        except OSError as exc:
            raise FleetMachineIdError("cannot open machine identity lock") from exc
        try:
            os.fchmod(lock_fd, 0o600)
            _check_private_regular(lock_fd, label=_MACHINE_ID_LOCK)
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            try:
                existing = _read_machine_id_fd(home_fd)
                if existing is not None:
                    return existing
                value = secrets.token_hex(16)
                temp_name = f".machine-id.{secrets.token_hex(8)}.tmp"
                temp_fd = os.open(
                    temp_name,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | _FILE_FLAGS,
                    0o600,
                    dir_fd=home_fd,
                )
                try:
                    os.fchmod(temp_fd, 0o600)
                    _check_private_regular(temp_fd, label=temp_name)
                    write_all(temp_fd, (value + "\n").encode("ascii"))
                    os.fsync(temp_fd)
                except BaseException:
                    os.close(temp_fd)
                    with contextlib.suppress(OSError):
                        os.unlink(temp_name, dir_fd=home_fd)
                    raise
                os.close(temp_fd)
                try:
                    os.replace(temp_name, _MACHINE_ID_FILE, src_dir_fd=home_fd, dst_dir_fd=home_fd)
                    os.fsync(home_fd)
                except BaseException:
                    with contextlib.suppress(OSError):
                        os.unlink(temp_name, dir_fd=home_fd)
                    raise
                return value
            finally:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
        except FleetMachineIdError:
            raise
        except OSError as exc:
            raise FleetMachineIdError("cannot persist machine identity") from exc
        finally:
            os.close(lock_fd)
    finally:
        os.close(home_fd)


__all__ = [
    "FleetMachineIdError",
    "display_hostname",
    "ensure_machine_id",
    "valid_machine_id",
]

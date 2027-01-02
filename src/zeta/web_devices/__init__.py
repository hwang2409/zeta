"""Tailnet devices that opened the hosted web app: ``run/web-devices.json``.

A device is a tailnet node, named by its Tailscale ``Node.StableID``. Serve records
each node it admits; the owner can sign one out (``blocked``) and allow it again.
This Mac is the synthetic ``local`` row: it is never stored and cannot be blocked.
Serve, the CLI, and the TUI share this store. Every write runs under
``run/web-devices.lock``, a leaf flock (no other lock is taken while it is held),
then temp + fsync + rename. A malformed, oversized, or unsafe file is refused, and
a refused file admits no tailnet device. A version-1 file (the retired pairing
tokens) reads as empty and is replaced on the first write. All file access is
blocking; serve calls it off the event loop.
"""

from __future__ import annotations

import contextlib
import errno
import fcntl
import json
import logging
import os
import re
import secrets
import stat
import time
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from ..locking import open_created
from ..storage_format import StorageFeature, feature_enabled, open_writer

DEVICES_FILE, DEVICES_LOCK = "web-devices.json", "web-devices.lock"
VERSION = 2
MAX_DEVICES, MAX_LABEL_BYTES, MAX_LOGIN_BYTES, MAX_FILE_BYTES = 256, 64, 256, 256 * 1024
SEEN_INTERVAL = timedelta(minutes=10)
LOCAL_DEVICE, LOCAL_LABEL = "local", "This Mac"
UPGRADE_FIRST = "update the storage format first"
_LOCK_TIMEOUT = 10.0
_LOGGER = logging.getLogger(__name__)
# Tailscale Node.StableID; ``local`` is reserved for This Mac
DEVICE_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
_DEVICE_KEYS = frozenset({"device_id", "label", "login", "first_seen_at", "last_seen_at", "blocked"})
# wire reasons: below_epoch and file_refused are both web_devices_unavailable on the wire
_MESSAGES = {
    "below_epoch": UPGRADE_FIRST,
    "file_refused": "run/web-devices.json is refused; tailnet devices stay out until it is fixed or removed",
    "busy": "another process is writing run/web-devices.json",
    "invalid_params": "the device id is not a tailnet device id",
    "cannot_revoke_local": "This Mac cannot be signed out",
    "device_limit": f"{MAX_DEVICES} signed-out devices are stored; allow one first",
}


class WebDevicesError(Exception):
    """A refusal with a stable reason; it never carries file content."""

    def __init__(self, reason: str) -> None:
        super().__init__(_MESSAGES[reason])
        self.reason = reason


@dataclass(frozen=True, slots=True)
class TailnetNode:
    """One tailnet node as ``tailscale whois`` names it."""

    device_id: str
    label: str
    login: str


def _now() -> datetime:
    return datetime.now(UTC)


def _stamp(moment: datetime) -> str:
    return moment.astimezone(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _time(value: object) -> datetime | None:
    if type(value) is not str or len(value) > 32:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else None


def valid_device_id(device_id: object) -> bool:
    return type(device_id) is str and DEVICE_ID.fullmatch(device_id) is not None and device_id != LOCAL_DEVICE


def _bounded_text(value: object, limit: int) -> bool:
    return (
        type(value) is str and value.strip() != "" and value.isprintable()
        and len(value.encode("utf-8")) <= limit
    )


def node_label(name: object, device_id: str) -> str:
    """A node name cut to 64 UTF-8 bytes at a character boundary; the device id when unusable."""
    if type(name) is not str or not name.isprintable() or not name.strip():
        return device_id
    label = name.strip().encode("utf-8")[:MAX_LABEL_BYTES].decode("utf-8", "ignore")
    return label or device_id


def valid_node(node: TailnetNode) -> bool:
    return (
        valid_device_id(node.device_id) and _bounded_text(node.label, MAX_LABEL_BYTES)
        and _bounded_text(node.login, MAX_LOGIN_BYTES)
    )


def _empty() -> dict[str, Any]:
    return {"version": VERSION, "devices": []}


def _valid_state(state: object) -> bool:
    if type(state) is not dict or state.keys() != {"version", "devices"}:
        return False
    devices = state["devices"]
    if type(state["version"]) is not int or state["version"] != VERSION or type(devices) is not list or len(devices) > MAX_DEVICES:
        return False
    ids = set()
    for device in devices:
        if (
            type(device) is not dict or device.keys() != _DEVICE_KEYS
            or not valid_device_id(device["device_id"]) or device["device_id"] in ids
            or not _bounded_text(device["label"], MAX_LABEL_BYTES)
            or not _bounded_text(device["login"], MAX_LOGIN_BYTES)
            or _time(device["first_seen_at"]) is None or _time(device["last_seen_at"]) is None
            or type(device["blocked"]) is not bool
        ):
            return False
        ids.add(device["device_id"])
    return True


def _retired(state: object) -> bool:
    """A version-1 file: paired-device token hashes and pairing codes, which nothing reads now."""
    return type(state) is dict and type(state.get("version")) is int and state["version"] == 1


def _find(state: dict[str, Any], device_id: str) -> dict[str, Any] | None:
    return next((item for item in state["devices"] if item["device_id"] == device_id), None)


def local_row() -> dict[str, Any]:
    return {
        "device_id": LOCAL_DEVICE, "label": LOCAL_LABEL, "login": None,
        "first_seen_at": None, "last_seen_at": None, "blocked": False,
    }


# an open that fails for these is the host's state, not the file's: retry, never refuse the file
_TRANSIENT_ERRNOS = frozenset({errno.EMFILE, errno.ENFILE, errno.ENOMEM, errno.EINTR, errno.EAGAIN})


class WebDevices:
    """The tailnet devices that opened the hosted web app from one zeta home."""

    def __init__(self, home: Path) -> None:
        self.home = Path(home)
        self.path = self.home / "run" / DEVICES_FILE
        self._refusal_logged = False

    # reads -----------------------------------------------------------------

    def read(self) -> dict[str, Any]:
        """The validated file content; WebDevicesError below the epoch or for a refused file."""
        with self._parent() as parent_fd:
            return self._load(parent_fd)

    def stamp(self) -> tuple[int, int, int] | None:
        """The file identity a running serve compares to see a change (no content read)."""
        try:
            info = os.stat(self.path, follow_symlinks=False)
        except FileNotFoundError:
            return None
        return info.st_ino, info.st_mtime_ns, info.st_size

    def blocked_ids(self) -> frozenset[str] | None:
        """The signed-out device ids, or None when no tailnet device may stay; a transient OSError propagates."""
        try:
            return frozenset(device["device_id"] for device in self.read()["devices"] if device["blocked"])
        except (WebDevicesError, ValueError):
            return None

    def listing(self) -> list[dict[str, Any]]:
        """This Mac first, then every recorded device, most recently seen first."""
        rows = sorted(self.read()["devices"], key=lambda item: item["last_seen_at"], reverse=True)
        return [local_row(), *({**row} for row in rows)]

    # writes ----------------------------------------------------------------

    def admit(self, node: TailnetNode, now: datetime | None = None) -> bool:
        """Record an admitted node; False when it is signed out. Raises when it cannot be known or recorded.

        ``last_seen_at`` moves at most once per 10 minutes. A known, allowed node stays
        admitted when that touch fails (busy lock, ENOSPC); a new node must be recorded
        first, so every device that got in is on the owner's list.
        """
        if not valid_node(node):
            raise WebDevicesError("invalid_params")
        now = now or _now()
        row = _find(self.read(), node.device_id)
        if row is not None:
            if row["blocked"]:
                return False
            if (row["label"], row["login"]) == (node.label, node.login) and now - _time(row["last_seen_at"]) < SEEN_INTERVAL:
                return True
        try:
            with self._locked() as state:
                current = _find(state, node.device_id)
                if current is None:
                    if len(state["devices"]) >= MAX_DEVICES:
                        _forget_oldest_allowed(state)
                    current = {"device_id": node.device_id, "first_seen_at": _stamp(now), "blocked": False}
                    state["devices"].append(current)
                elif current["blocked"]:
                    return False
                current.update(label=node.label, login=node.login, last_seen_at=_stamp(now))
        except WebDevicesError as exc:
            if row is None or exc.reason != "busy":
                raise
        except OSError:
            if row is None:
                raise
        return True

    def set_blocked(self, device_id: str, blocked: bool) -> bool:
        """Sign a device out (``blocked``) or allow it again; False when no such device is recorded."""
        if device_id == LOCAL_DEVICE:
            if blocked:
                raise WebDevicesError("cannot_revoke_local")
            return False
        if not valid_device_id(device_id):
            raise WebDevicesError("invalid_params")
        with self._locked() as state:
            row = _find(state, device_id)
            if row is None:
                return False
            row["blocked"] = blocked
        return True

    # file access -----------------------------------------------------------

    @contextlib.contextmanager
    def _parent(self) -> Iterator[int]:
        with open_writer(self.home) as lease:
            if not feature_enabled(lease.observed_epoch, StorageFeature.WEB_DEVICES):
                raise WebDevicesError("below_epoch")
        self.path.parent.mkdir(mode=0o700, exist_ok=True)
        parent_fd = os.open(self.path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            os.fchmod(parent_fd, 0o700)  # the same private run/ as serve.ws.json
            yield parent_fd
        finally:
            os.close(parent_fd)

    def _refused(self) -> WebDevicesError:
        if not self._refusal_logged:
            self._refusal_logged = True
            _LOGGER.warning("refusing run/web-devices.json: no tailnet device is admitted until it is fixed or removed")
        return WebDevicesError("file_refused")

    def _load(self, parent_fd: int) -> dict[str, Any]:
        try:
            fd = os.open(DEVICES_FILE, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=parent_fd)
        except FileNotFoundError:
            self._refusal_logged = False
            return _empty()
        except OSError as exc:
            if exc.errno in _TRANSIENT_ERRNOS:
                raise  # out of descriptors or memory: the file is fine, so admitted sockets stay open
            raise self._refused() from None
        with os.fdopen(fd, "rb") as handle:
            info = os.fstat(handle.fileno())
            raw = handle.read(MAX_FILE_BYTES + 1)
        if (
            not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.getuid()
            or info.st_mode & 0o077 or len(raw) > MAX_FILE_BYTES
        ):
            raise self._refused()
        try:
            state = json.loads(raw)
        except ValueError:
            state = None
        if _retired(state):
            state = _empty()
        elif not _valid_state(state):
            raise self._refused()
        self._refusal_logged = False
        return state

    @contextlib.contextmanager
    def _locked(self) -> Iterator[dict[str, Any]]:
        with self._parent() as parent_fd:
            lock_fd = open_created(
                DEVICES_LOCK, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600, dir_fd=parent_fd,
            )
            try:
                info = os.fstat(lock_fd)
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise self._refused()
                deadline = time.monotonic() + _LOCK_TIMEOUT
                while True:
                    try:
                        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        if time.monotonic() >= deadline:
                            raise WebDevicesError("busy") from None
                        time.sleep(0.01)
                state = self._load(parent_fd)
                before = json.dumps(state, sort_keys=True)
                yield state
                if json.dumps(state, sort_keys=True) != before:
                    _publish(parent_fd, state)
                    self._refusal_logged = False
            finally:
                os.close(lock_fd)


def _publish(parent_fd: int, state: dict[str, Any]) -> None:
    """Replace the file with a 0600 temp file: write, fsync, rename, fsync the directory."""
    temporary = f".{DEVICES_FILE}.{secrets.token_hex(16)}.tmp"
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600, dir_fd=parent_fd)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as handle:
            fd = -1
            handle.write(json.dumps(state, separators=(",", ":")).encode())
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, DEVICES_FILE, src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
        os.fsync(parent_fd)
    finally:
        if fd >= 0:
            os.close(fd)
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary, dir_fd=parent_fd)


def _forget_oldest_allowed(state: dict[str, Any]) -> None:
    """Make room: forget the allowed device seen longest ago (it is recorded again on its next visit).

    A signed-out device is never forgotten, since forgetting it would let it back in.
    """
    allowed = [item for item in state["devices"] if not item["blocked"]]
    if not allowed:
        raise WebDevicesError("device_limit")
    oldest = min(allowed, key=lambda item: item["last_seen_at"])
    state["devices"] = [item for item in state["devices"] if item is not oldest]

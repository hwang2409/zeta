"""Web-device pairing: the ``run/web-devices.json`` store shared by serve, the CLI, and the TUI.

The file holds only sha256 hashes of device tokens and pairing codes, never the
clear values. Every write runs under ``run/web-devices.lock``, a leaf flock (no
other lock is taken while it is held), then temp + fsync + rename. A malformed,
oversized, or unsafe file is refused: device auth stays off until ``revoke --all``
resets it. All file access is blocking; serve calls it off the event loop.
"""

from __future__ import annotations

import contextlib
import errno
import fcntl
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import stat
import time
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from ..locking import open_created
from ..storage_format import StorageFeature, feature_enabled, open_writer

DEVICES_FILE, DEVICES_LOCK = "web-devices.json", "web-devices.lock"
MAX_DEVICES, MAX_CODES, MAX_LABEL_BYTES, MAX_FILE_BYTES = 32, 4, 64, 64 * 1024
CODE_TTL = SEEN_INTERVAL = timedelta(minutes=10)
CODE_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"
UPGRADE_FIRST = "update the storage format first"
_LOCK_TIMEOUT = 10.0
_LOGGER = logging.getLogger(__name__)
_HEX64 = re.compile(r"[0-9a-f]{64}")
DEVICE_ID = re.compile(r"[0-9a-f]{16}")
_TOKEN = re.compile(r"[A-Za-z0-9_-]{43}")
_DEVICE_KEYS = frozenset({"device_id", "label", "token_sha256", "created_at", "last_seen_at"})
_CODE_KEYS = frozenset({"code_sha256", "expires_at"})
# wire reasons: below_epoch and file_refused are both web_devices_unavailable on the wire
_MESSAGES = {
    "below_epoch": UPGRADE_FIRST,
    "file_refused": "run/web-devices.json is refused; reset it with `zeta serve devices revoke --all`",
    "busy": "another process is writing run/web-devices.json",
    "invalid_params": "label must be 1-64 bytes of printable text",
    "pairing_code_consumed": "the pairing code was already used or expired",
    "device_limit": f"{MAX_DEVICES} devices are already paired; revoke one first",
    "device_not_found": "no paired device has this id",
}


class WebDevicesError(Exception):
    """A refusal with a stable reason; it never carries a token, a code, or file content."""

    def __init__(self, reason: str) -> None:
        super().__init__(_MESSAGES[reason])
        self.reason = reason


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


def valid_label(label: object) -> bool:
    return (
        type(label) is str and label.strip() != "" and label.isprintable()
        and len(label.encode("utf-8")) <= MAX_LABEL_BYTES
    )


def normalize_code(supplied: object) -> str | None:
    """``XXXX-XXXX`` or ``XXXXXXXX`` in any case, as eight upper-case code characters."""
    if type(supplied) is not str:
        return None
    if len(supplied) == 9 and supplied[4] == "-":
        supplied = supplied[:4] + supplied[5:]
    code = supplied.upper()
    return code if len(code) == 8 and all(char in CODE_ALPHABET for char in code) else None


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("ascii")).hexdigest()


def _empty() -> dict[str, Any]:
    return {"version": 1, "devices": [], "pairing": []}


def _valid_state(state: object) -> bool:
    if type(state) is not dict or state.keys() != {"version", "devices", "pairing"}:
        return False
    devices, pairing = state["devices"], state["pairing"]
    if (
        type(state["version"]) is not int or state["version"] != 1
        or type(devices) is not list or len(devices) > MAX_DEVICES
        or type(pairing) is not list or len(pairing) > MAX_CODES
    ):
        return False
    ids = set()
    for device in devices:
        if (
            type(device) is not dict or device.keys() != _DEVICE_KEYS
            or type(device["device_id"]) is not str or not DEVICE_ID.fullmatch(device["device_id"])
            or device["device_id"] in ids or not valid_label(device["label"])
            or type(device["token_sha256"]) is not str or not _HEX64.fullmatch(device["token_sha256"])
            or _time(device["created_at"]) is None or _time(device["last_seen_at"]) is None
        ):
            return False
        ids.add(device["device_id"])
    return all(
        type(code) is dict and code.keys() == _CODE_KEYS
        and type(code["code_sha256"]) is str and _HEX64.fullmatch(code["code_sha256"]) is not None
        and _time(code["expires_at"]) is not None
        for code in pairing
    )


def _pending(state: dict[str, Any], digest: str, now: datetime) -> dict[str, Any] | None:
    return next((
        code for code in state["pairing"]
        if hmac.compare_digest(code["code_sha256"], digest) and _time(code["expires_at"]) > now
    ), None)


# an open that fails for these is the host's state, not the file's: retry, never refuse the file
_TRANSIENT_ERRNOS = frozenset({errno.EMFILE, errno.ENFILE, errno.ENOMEM, errno.EINTR, errno.EAGAIN})


class WebDevices:
    """The paired devices and pending pairing codes of one zeta home."""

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

    def device_ids(self) -> frozenset[str] | None:
        """The paired device ids, or None while device auth is off; a transient OSError propagates."""
        try:
            return frozenset(device["device_id"] for device in self.read()["devices"])
        except (WebDevicesError, ValueError):
            return None

    def devices(self) -> list[dict[str, str]]:
        return [
            {key: device[key] for key in ("device_id", "label", "created_at", "last_seen_at")}
            for device in self.read()["devices"]
        ]

    def pending_code(self, supplied: object, now: datetime | None = None) -> str | None:
        """The hash of a pending, unexpired code; None for anything else. Never raises."""
        code = normalize_code(supplied)
        if code is None:
            return None
        digest = _sha256(code)
        try:
            return digest if _pending(self.read(), digest, now or _now()) is not None else None
        except (WebDevicesError, OSError, ValueError):
            return None

    def authenticate(self, token: object, now: datetime | None = None) -> str | None:
        """The device id for this token, or None. Touches ``last_seen_at`` at most once per 10 minutes."""
        if type(token) is not str or not _TOKEN.fullmatch(token):
            return None
        digest, now = _sha256(token), now or _now()
        try:
            state = self.read()
            device = next((item for item in state["devices"] if hmac.compare_digest(item["token_sha256"], digest)), None)
        except (WebDevicesError, OSError, ValueError):
            return None
        if device is None or now - _time(device["last_seen_at"]) < SEEN_INTERVAL:
            return None if device is None else device["device_id"]
        # the token matched: a failed last_seen_at write (busy lock, ENOSPC) must not unpair the device
        try:
            with self._locked() as fresh:
                current = next((item for item in fresh["devices"] if item["device_id"] == device["device_id"]), None)
                if current is None:
                    return None  # revoked between the read and the lock
                current["last_seen_at"] = _stamp(now)
        except WebDevicesError as exc:
            if exc.reason != "busy":
                return None  # the file was refused between the read and the lock
        except OSError:
            pass
        return device["device_id"]

    # writes ----------------------------------------------------------------

    def pair_start(self, now: datetime | None = None) -> tuple[str, str]:
        """Mint one code; returns its display form ``XXXX-XXXX`` and ``expires_at``. Shown once."""
        now = now or _now()
        code = "".join(secrets.choice(CODE_ALPHABET) for _ in range(8))
        expires_at = _stamp(now + CODE_TTL)
        with self._locked() as state:
            live = [item for item in state["pairing"] if _time(item["expires_at"]) > now]
            state["pairing"] = [*live[-(MAX_CODES - 1):], {"code_sha256": _sha256(code), "expires_at": expires_at}]
        return f"{code[:4]}-{code[4:]}", expires_at

    def pair_complete(self, code_sha256: str, label: object, now: datetime | None = None) -> tuple[str, str]:
        """Consume the code and pair one device; returns ``(device_id, device_token)``."""
        if not valid_label(label):
            raise WebDevicesError("invalid_params")
        now = now or _now()
        with self._locked() as state:
            code = _pending(state, code_sha256, now)
            if code is None:
                raise WebDevicesError("pairing_code_consumed")
            if len(state["devices"]) >= MAX_DEVICES:
                raise WebDevicesError("device_limit")
            device_id, token = secrets.token_hex(8), secrets.token_urlsafe(32)
            state["pairing"] = [item for item in state["pairing"] if item is not code]
            state["devices"].append({
                "device_id": device_id, "label": label, "token_sha256": _sha256(token),
                "created_at": _stamp(now), "last_seen_at": _stamp(now),
            })
        return device_id, token

    def void_codes(self) -> None:
        """Drop every pending code (the failed-handshake rate limit)."""
        with self._locked() as state:
            state["pairing"] = []

    def revoke(self, device_id: str | None) -> int:
        """Revoke one device, or every device for None; ``None`` also resets a refused file."""
        with self._locked(reset_refused=device_id is None) as state:
            before = len(state["devices"])
            state["devices"] = [item for item in state["devices"] if device_id is not None and item["device_id"] != device_id]
            if device_id is not None and len(state["devices"]) == before:
                raise WebDevicesError("device_not_found")
        return before - len(state["devices"])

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
            _LOGGER.warning("refusing run/web-devices.json: device auth is off until `zeta serve devices revoke --all`")
        return WebDevicesError("file_refused")

    def _load(self, parent_fd: int) -> dict[str, Any]:
        try:
            fd = os.open(DEVICES_FILE, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC, dir_fd=parent_fd)
        except FileNotFoundError:
            self._refusal_logged = False
            return _empty()
        except OSError as exc:
            if exc.errno in _TRANSIENT_ERRNOS:
                raise  # out of descriptors or memory: the file is fine, so paired sockets stay open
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
        if not _valid_state(state):
            raise self._refused()
        self._refusal_logged = False
        return state

    @contextlib.contextmanager
    def _locked(self, *, reset_refused: bool = False) -> Iterator[dict[str, Any]]:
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
                try:
                    state = self._load(parent_fd)
                    reset = False
                except WebDevicesError as exc:
                    if exc.reason != "file_refused" or not reset_refused:
                        raise
                    state, reset = _empty(), True
                before = json.dumps(state, sort_keys=True)
                yield state
                if reset or json.dumps(state, sort_keys=True) != before:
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

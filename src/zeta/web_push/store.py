"""Web Push subscriptions and the VAPID key of the hosted web app: ``run/web-push*``.

``run/web-push-vapid.pem`` holds the P-256 VAPID private key, made on first use;
only its public key leaves this module. ``run/web-push.json`` (version 1) holds
at most 64 subscriptions, each bound to the web device that made it, and the
attention watermark (``created_ns`` of the newest attention item already pushed).
Both files are 0600, refused when linked, shared, or foreign, and written under
``run/web-push.lock`` (a leaf flock) with temp + fsync + rename. Endpoints and
keys never leave through ``listing``: it names the push service host only.
All file access is blocking; serve calls it off the event loop.
"""

from __future__ import annotations

import contextlib
import fcntl
import ipaddress
import json
import os
import re
import secrets
import stat
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    NoEncryption,
    PrivateFormat,
    load_pem_private_key,
)

from ..core.session_files import open_session_file, write_session_file
from ..locking import open_created
from ..web_devices import DEVICE_ID, LOCAL_DEVICE
from .crypto import b64url, load_point, public_point, unb64url

PUSH_FILE, PUSH_LOCK, VAPID_FILE = "web-push.json", "web-push.lock", "web-push-vapid.pem"
VERSION = 1
MAX_SUBSCRIPTIONS, MAX_ENDPOINT, MAX_FILE_BYTES, MAX_KEY_FILE = 64, 2048, 256 * 1024, 4096
# attention: decision and deferred items; fyi: answer and decided notes (opt-in)
KINDS = ("attention", "fyi", "completion", "error", "approval")
SUBSCRIPTION_ID = re.compile(r"[A-Za-z0-9_-]{22}")
_LOCK_TIMEOUT = 10.0
_KEYS = frozenset({
    "subscription_id", "device_id", "endpoint", "p256dh", "auth", "kinds", "created_at", "last_ok_at",
})
_MESSAGES = {
    "file_refused": "run/web-push.json or its key is refused; push stays off until it is fixed or removed",
    "busy": "another process is writing run/web-push.json",
    "invalid_endpoint": "the endpoint is not a public https push service URL",
    "invalid_keys": "the subscription keys are not a P-256 key and a 16-byte auth secret",
    "invalid_kinds": f"kinds must be a non-empty list of {', '.join(KINDS)}",
    "subscription_limit": f"{MAX_SUBSCRIPTIONS} subscriptions are stored; remove one first",
}


class WebPushError(Exception):
    """A refusal with a stable reason; it never carries file content, an endpoint, or a key."""

    def __init__(self, reason: str) -> None:
        super().__init__(_MESSAGES[reason])
        self.reason = reason


@dataclass(frozen=True, slots=True)
class Target:
    """One subscription as the sender needs it. Never logged or sent to a client."""

    subscription_id: str
    device_id: str
    endpoint: str
    p256dh: bytes
    auth: bytes
    kinds: frozenset[str]


def _stamp() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def push_host(endpoint: str) -> str:
    return urlsplit(endpoint).hostname or ""


def valid_endpoint(endpoint: object) -> bool:
    """A public https URL: no credentials, no fragment, no loopback, private, or link-local host."""
    if type(endpoint) is not str or not 0 < len(endpoint) <= MAX_ENDPOINT or not endpoint.isascii():
        return False
    if any(c.isspace() or ord(c) < 0x21 for c in endpoint):
        return False
    try:
        parts = urlsplit(endpoint)
        parts.port  # noqa: B018 - raises for a bad port
    except ValueError:
        return False
    host = (parts.hostname or "").rstrip(".")
    if parts.scheme != "https" or not host or "@" in parts.netloc or parts.fragment:
        return False
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        labels = host.lower().split(".")
        return len(labels) > 1 and labels[-1] not in {"localhost", "local", "internal", "lan", "home", "arpa"}
    return address.is_global


def parse_keys(keys: object) -> tuple[bytes, bytes]:
    """``{p256dh, auth}`` in base64url: a P-256 uncompressed point and a 16-byte secret."""
    if type(keys) is not dict or keys.keys() != {"p256dh", "auth"}:
        raise WebPushError("invalid_keys")
    p256dh, auth = keys["p256dh"], keys["auth"]
    if type(p256dh) is not str or type(auth) is not str or len(p256dh) > 100 or len(auth) > 32:
        raise WebPushError("invalid_keys")
    try:
        point, secret = unb64url(p256dh), unb64url(auth)
        load_point(point)
    except ValueError:
        raise WebPushError("invalid_keys") from None
    if len(secret) != 16:
        raise WebPushError("invalid_keys")
    return point, secret


def parse_kinds(kinds: object) -> list[str]:
    if type(kinds) is not list or not kinds or len(kinds) > len(KINDS) or len(set(map(str, kinds))) != len(kinds):
        raise WebPushError("invalid_kinds")
    if any(type(kind) is not str or kind not in KINDS for kind in kinds):
        raise WebPushError("invalid_kinds")
    return [kind for kind in KINDS if kind in kinds]


def _valid_row(row: object) -> bool:
    if type(row) is not dict or row.keys() != _KEYS:
        return False
    try:
        parse_keys({"p256dh": row["p256dh"], "auth": row["auth"]})
        parse_kinds(row["kinds"])
    except WebPushError:
        return False
    device = row["device_id"]
    return (
        type(row["subscription_id"]) is str and SUBSCRIPTION_ID.fullmatch(row["subscription_id"]) is not None
        and type(device) is str and DEVICE_ID.fullmatch(device) is not None
        and valid_endpoint(row["endpoint"])
        and type(row["created_at"]) is str and len(row["created_at"]) <= 32
        and (row["last_ok_at"] is None or (type(row["last_ok_at"]) is str and len(row["last_ok_at"]) <= 32))
    )


def _valid_state(state: object) -> bool:
    if type(state) is not dict or state.keys() != {"version", "subscriptions", "attention_ns"}:
        return False
    rows, mark = state["subscriptions"], state["attention_ns"]
    if type(state["version"]) is not int or state["version"] != VERSION or type(rows) is not list:
        return False
    if len(rows) > MAX_SUBSCRIPTIONS or not (mark is None or (type(mark) is int and mark >= 0)):
        return False
    ids = [row.get("subscription_id") for row in rows if type(row) is dict]
    endpoints = [row.get("endpoint") for row in rows if type(row) is dict]
    return all(map(_valid_row, rows)) and len(set(ids)) == len(rows) == len(set(endpoints))


def _empty() -> dict[str, Any]:
    return {"version": VERSION, "subscriptions": [], "attention_ns": None}


def _target(row: dict[str, Any]) -> Target:
    point, secret = parse_keys({"p256dh": row["p256dh"], "auth": row["auth"]})
    return Target(row["subscription_id"], row["device_id"], row["endpoint"], point, secret, frozenset(row["kinds"]))


class WebPushStore:
    """The push subscriptions and VAPID key of one zeta home."""

    def __init__(self, home: Path) -> None:
        self.home = Path(home)
        self.run = self.home / "run"

    # reads -----------------------------------------------------------------

    def listing(self) -> list[dict[str, Any]]:
        """Each subscription without its endpoint or keys, newest first."""
        with self._parent() as parent_fd:
            rows = self._load(parent_fd)["subscriptions"]
        return [
            {
                "subscription_id": row["subscription_id"], "device_id": row["device_id"],
                "push_host": push_host(row["endpoint"]), "kinds": list(row["kinds"]),
                "created_at": row["created_at"], "last_ok_at": row["last_ok_at"],
            }
            for row in reversed(rows)
        ]

    def targets(self) -> list[Target]:
        with self._parent() as parent_fd:
            return [_target(row) for row in self._load(parent_fd)["subscriptions"]]

    def target(self, subscription_id: str) -> Target | None:
        return next((item for item in self.targets() if item.subscription_id == subscription_id), None)

    def vapid_key(self) -> ec.EllipticCurvePrivateKey:
        """The VAPID private key, made on first use. Never serialize it outside this module."""
        with self._parent() as parent_fd:
            key = self._read_key(parent_fd)
            if key is not None:
                return key
            with self._lock(parent_fd):
                key = self._read_key(parent_fd)
                if key is None:
                    key = ec.generate_private_key(ec.SECP256R1())
                    pem = key.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption())
                    write_session_file(parent_fd, VAPID_FILE, pem)
                return key

    def public_key(self) -> str:
        return b64url(public_point(self.vapid_key()))

    # writes ----------------------------------------------------------------

    def subscribe(self, device_id: str, endpoint: object, keys: object, kinds: object) -> str:
        """Store one subscription; the same endpoint again replaces its keys, kinds, and device."""
        if type(device_id) is not str or DEVICE_ID.fullmatch(device_id) is None:
            raise ValueError("device id")
        if not valid_endpoint(endpoint):
            raise WebPushError("invalid_endpoint")
        p256dh, auth = parse_keys(keys)
        chosen = parse_kinds(kinds)
        assert isinstance(endpoint, str) and isinstance(keys, dict)
        with self._locked() as state:
            rows = state["subscriptions"]
            row = next((item for item in rows if item["endpoint"] == endpoint), None)
            if row is None:
                if len(rows) >= MAX_SUBSCRIPTIONS:
                    raise WebPushError("subscription_limit")
                row = {"subscription_id": secrets.token_urlsafe(16), "endpoint": endpoint,
                       "created_at": _stamp(), "last_ok_at": None}
                rows.append(row)
            row.update(device_id=device_id, p256dh=b64url(p256dh), auth=b64url(auth), kinds=chosen)
            return row["subscription_id"]

    def unsubscribe(self, subscription_id: str) -> bool:
        with self._locked() as state:
            before = len(state["subscriptions"])
            state["subscriptions"] = [
                row for row in state["subscriptions"] if row["subscription_id"] != subscription_id
            ]
            return len(state["subscriptions"]) != before

    def remove_devices(self, device_ids: Iterable[str]) -> int:
        """Delete every subscription of these devices (a signed-out device gets no push)."""
        gone = set(device_ids) - {LOCAL_DEVICE}
        if not gone:
            return 0
        with self._locked() as state:
            before = len(state["subscriptions"])
            state["subscriptions"] = [row for row in state["subscriptions"] if row["device_id"] not in gone]
            return before - len(state["subscriptions"])

    def record(self, delivered: Iterable[str], expired: Iterable[str]) -> None:
        """After a send: stamp ``last_ok_at`` on delivered ones, delete expired (404/410) ones."""
        delivered, expired = set(delivered), set(expired)
        if not delivered and not expired:
            return
        now = _stamp()
        with self._locked() as state:
            state["subscriptions"] = [row for row in state["subscriptions"] if row["subscription_id"] not in expired]
            for row in state["subscriptions"]:
                if row["subscription_id"] in delivered:
                    row["last_ok_at"] = now

    def claim_attention(self, created: Iterable[tuple[int, Any]], *, start_ns: int | None = None) -> list[Any]:
        """Return the items newer than the watermark and move it past them, under the lock.

        A first call (no watermark) sets it to ``start_ns`` (default now), so an existing
        backlog is never pushed. Two serves on one home never both claim one item, and a
        restart neither repeats nor drops one.
        """
        items = list(created)
        with self._locked() as state:
            mark = state["attention_ns"]
            if mark is None:
                mark = start_ns if start_ns is not None else time.time_ns()
                state["attention_ns"] = mark
            fresh = [(ns, item) for ns, item in items if ns > mark]
            if fresh:
                state["attention_ns"] = max(ns for ns, _ in fresh)
        return [item for _, item in sorted(fresh, key=lambda pair: pair[0])]

    # file access -----------------------------------------------------------

    @contextlib.contextmanager
    def _parent(self) -> Iterator[int]:
        self.run.mkdir(mode=0o700, exist_ok=True)
        parent_fd = os.open(self.run, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            os.fchmod(parent_fd, 0o700)
            yield parent_fd
        finally:
            os.close(parent_fd)

    def _read_private(self, parent_fd: int, name: str, limit: int) -> bytes | None:
        """The bytes of a private file, None when absent; WebPushError when it is unsafe."""
        try:
            fd = open_session_file(parent_fd, name, os.O_RDONLY | os.O_CLOEXEC)
        except FileNotFoundError:
            return None
        except (OSError, ValueError):  # a link, FIFO, or second hard link
            raise WebPushError("file_refused") from None
        with os.fdopen(fd, "rb") as handle:
            info = os.fstat(handle.fileno())
            raw = handle.read(limit + 1)
        if info.st_uid != os.getuid() or info.st_mode & 0o077 or len(raw) > limit:
            raise WebPushError("file_refused")
        return raw

    def _read_key(self, parent_fd: int) -> ec.EllipticCurvePrivateKey | None:
        raw = self._read_private(parent_fd, VAPID_FILE, MAX_KEY_FILE)
        if raw is None:
            return None
        try:
            key = load_pem_private_key(raw, password=None)
        except (ValueError, TypeError):
            raise WebPushError("file_refused") from None
        if not isinstance(key, ec.EllipticCurvePrivateKey) or not isinstance(key.curve, ec.SECP256R1):
            raise WebPushError("file_refused")
        return key

    def _load(self, parent_fd: int) -> dict[str, Any]:
        raw = self._read_private(parent_fd, PUSH_FILE, MAX_FILE_BYTES)
        if raw is None:
            return _empty()
        try:
            state = json.loads(raw)
        except ValueError:
            state = None
        if not _valid_state(state):
            raise WebPushError("file_refused")
        return state

    @contextlib.contextmanager
    def _lock(self, parent_fd: int) -> Iterator[None]:
        lock_fd = open_created(PUSH_LOCK, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600, dir_fd=parent_fd)
        try:
            info = os.fstat(lock_fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise WebPushError("file_refused")
            deadline = time.monotonic() + _LOCK_TIMEOUT
            while True:
                try:
                    fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise WebPushError("busy") from None
                    time.sleep(0.01)
            yield
        finally:
            os.close(lock_fd)

    @contextlib.contextmanager
    def _locked(self) -> Iterator[dict[str, Any]]:
        with self._parent() as parent_fd, self._lock(parent_fd):
            state = self._load(parent_fd)
            before = json.dumps(state, sort_keys=True)
            yield state
            if json.dumps(state, sort_keys=True) != before:
                write_session_file(parent_fd, PUSH_FILE, json.dumps(state, separators=(",", ":")).encode())


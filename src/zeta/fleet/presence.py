"""Per-root fleet presence registration, publication lock seam, and lease-verified listing."""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import re
import sqlite3
import stat
import threading
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..core.session import validate_session_id
from ..core.session_execution import (
    OwnerSurface,
    probe_runtime_execution_lease,
    publish_runtime_lifetime,
)
from ..core.session_files import SessionError
from ..locking import open_created
from ..machine_identity import ensure_machine_id
from ..read_page import InvalidParams, Key, Resume, page_result, resume
from ..session_incarnation import current_owner
from .machine import display_hostname

FLEET_SURFACES = frozenset({"tui", "serve", "headless"})
DEFAULT_ROLE = "root"
DEFAULT_PAGE_LIMIT = 50
MAX_PAGE_LIMIT = 200

_HEX_32 = re.compile(r"[0-9a-f]{32}\Z")
_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
_FILE_FLAGS = os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0)
_INDEX = "active-v1.sqlite3"
_INDEX_CREATE = threading.Lock()
_MAX_ROLE_CHARS = 64
_MAX_NAME_CHARS = 256
_MAX_CWD_CHARS = 4096
_MAX_PROJECT_ID_CHARS = 128

_LIST_ORDER = (Key("machine_id", str), Key("session_id", str))


class FleetPresenceError(RuntimeError):
    """Raised when fleet presence storage or activation fails closed."""

    code = "fleet_presence_error"


@dataclass(frozen=True, slots=True)
class FleetAddress:
    """Exact target identity for one live root activation."""

    machine_id: str
    session_id: str
    activation_id: str
    execution_epoch: str

    def to_wire(self) -> dict[str, str]:
        return {
            "machine_id": self.machine_id,
            "session_id": self.session_id,
            "activation_id": self.activation_id,
            "execution_epoch": self.execution_epoch,
        }


@dataclass(frozen=True, slots=True)
class FleetRootPresence:
    """Validated per-root presence record."""

    machine_id: str
    hostname: str | None
    session_id: str
    session_incarnation: str | None
    activation_id: str
    execution_epoch: str
    project_id: str | None
    role: str
    surface: OwnerSurface
    name: str | None
    cwd: str
    activated_at: str
    @property
    def address(self) -> FleetAddress:
        return FleetAddress(
            machine_id=self.machine_id,
            session_id=self.session_id,
            activation_id=self.activation_id,
            execution_epoch=self.execution_epoch,
        )

    def to_wire(self) -> dict[str, Any]:
        return {
            "machine_id": self.machine_id,
            "hostname": self.hostname,
            "session_id": self.session_id,
            "project_id": self.project_id,
            "role": self.role,
            "surface": self.surface,
            "name": self.name,
            "cwd": self.cwd,
            "activation_id": self.activation_id,
            "execution_epoch": self.execution_epoch,
            "activated_at": self.activated_at,
            "address": self.address.to_wire(),
        }


@dataclass(frozen=True, slots=True)
class FleetListSnapshot:
    """Verified active fleet roots for one home."""

    machine_id: str
    hostname: str | None
    items: tuple[FleetRootPresence, ...]
    next_cursor: str | None = None


@dataclass(frozen=True, slots=True)
class FleetRootLock:
    """Capability token proving the caller holds the per-root fleet publication lock."""

    home: Path
    session_id: str


def _now_utc() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _valid_hex32(value: object) -> bool:
    return type(value) is str and _HEX_32.match(value) is not None


def _valid_session_id(session_id: object) -> str:
    if type(session_id) is not str:
        raise FleetPresenceError("invalid session id")
    try:
        validate_session_id(session_id)
    except SessionError as exc:
        raise FleetPresenceError(str(exc)) from exc
    return session_id


def _normalize_role(role: str | None) -> str:
    if isinstance(role, str) and role.strip():
        return role.strip()[:_MAX_ROLE_CHARS]
    return DEFAULT_ROLE


def _normalize_optional_text(value: str | None, *, limit: int) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    return cleaned[:limit]


def _check_private_file(info: os.stat_result, *, label: str) -> None:
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
            or info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o600):
        raise FleetPresenceError(f"unsafe fleet file: {label}")


@contextmanager
def _open_dir(
    parent_fd: int | None,
    name: str | Path,
    *,
    create: bool = False,
    private: bool = False,
    owned: bool = False,
) -> Iterator[int]:
    if create:
        if parent_fd is None:
            Path(name).mkdir(parents=True, exist_ok=True, mode=0o700)
        else:
            try:
                os.mkdir(name, 0o700, dir_fd=parent_fd)
            except FileExistsError:
                pass
    fd = os.open(name, _DIR_FLAGS, dir_fd=parent_fd)
    try:
        if owned or private:
            info = os.fstat(fd)
            if info.st_uid != os.geteuid() or (private and stat.S_IMODE(info.st_mode) != 0o700):
                raise FleetPresenceError(f"unsafe fleet directory: {name}")
        yield fd
    finally:
        os.close(fd)


@contextmanager
def fleet_root_lock(home: Path, session_id: str) -> Iterator[FleetRootLock]:
    """Serialize activation, graceful deactivation, and future send for one exact root."""
    validated_id = _valid_session_id(session_id)
    resolved = Path(home).expanduser().absolute()
    try:
        with (
            _open_dir(None, resolved, create=True) as home_fd,
            _open_dir(home_fd, "run", create=True, owned=True) as run_fd,
            _open_dir(run_fd, "fleet", create=True, private=True) as fleet_fd,
            _open_dir(fleet_fd, "locks", create=True, private=True) as locks_fd,
        ):
            name = f"{validated_id}.lock"
            lock_fd = open_created(
                name,
                os.O_RDWR | os.O_CREAT | _FILE_FLAGS,
                0o600,
                dir_fd=locks_fd,
            )
            try:
                os.fchmod(lock_fd, 0o600)
                _check_private_file(os.fstat(lock_fd), label=name)
                fcntl.flock(lock_fd, fcntl.LOCK_EX)
                try:
                    yield FleetRootLock(home=resolved, session_id=validated_id)
                finally:
                    fcntl.flock(lock_fd, fcntl.LOCK_UN)
            finally:
                os.close(lock_fd)
    except FleetPresenceError:
        raise
    except OSError as exc:
        raise FleetPresenceError("cannot acquire fleet publication lock") from exc


@contextmanager
def _open_index(home: Path, *, write: bool = False) -> Iterator[sqlite3.Connection | None]:
    """Open the active index in the private fleet directory, without creating it on reads."""
    path = home / "run" / "fleet" / _INDEX
    with contextlib.ExitStack() as stack:
        try:
            home_fd = stack.enter_context(_open_dir(None, home))
            run_fd = stack.enter_context(_open_dir(home_fd, "run", owned=True))
            fleet_fd = stack.enter_context(_open_dir(run_fd, "fleet", private=True))
            # Never open/close an existing database outside SQLite: that
            # would drop POSIX locks held by other local connections.
            with _INDEX_CREATE:
                if write:
                    try:
                        fd = os.open(_INDEX, _FILE_FLAGS | os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                                     0o600, dir_fd=fleet_fd)
                    except FileExistsError:
                        pass
                    else:
                        try:
                            os.fchmod(fd, 0o600)
                        finally:
                            os.close(fd)
                pinned = os.stat(_INDEX, dir_fd=fleet_fd, follow_symlinks=False)
        except FileNotFoundError:
            if write:
                raise FleetPresenceError("fleet directory disappeared") from None
            yield None
            return
        except OSError as exc:
            raise FleetPresenceError("cannot open fleet index") from exc
        try:
            _check_private_file(pinned, label=_INDEX)

            def check_path() -> None:
                named = path.stat(follow_symlinks=False)
                if (named.st_dev, named.st_ino) != (pinned.st_dev, pinned.st_ino):
                    raise FleetPresenceError("fleet index path changed")

            check_path()
            # Allow SQLite to recover a hot journal after a killed writer.
            with closing(sqlite3.connect(f"{path.as_uri()}?mode=rw", uri=True,
                                         isolation_level=None)) as db:
                check_path()
                if not write:
                    db.execute("PRAGMA query_only=ON")
                # A concurrent first writer can have created the file but not the table yet.
                if db.execute("SELECT 1 FROM sqlite_schema WHERE name = 'active'").fetchone() is None:
                    if not write:
                        yield None
                        return
                    db.execute("""CREATE TABLE IF NOT EXISTS active (
                        session_id TEXT PRIMARY KEY, activation_id TEXT NOT NULL,
                        payload TEXT NOT NULL CHECK(length(CAST(payload AS BLOB)) <= 65536)
                    ) STRICT, WITHOUT ROWID""")
                yield db
        except (OSError, sqlite3.Error) as exc:
            raise FleetPresenceError("cannot access fleet index") from exc


def _decode_record(session_id: str, payload: str) -> FleetRootPresence | None:
    try:
        return _parse_record(session_id, json.loads(payload))
    except (ValueError, RecursionError, FleetPresenceError):
        return None


def _parse_record(session_id: str, data: object) -> FleetRootPresence | None:
    if not isinstance(data, dict) or data.get("session_id") != _valid_session_id(session_id):
        return None
    for key in ("machine_id", "execution_epoch", "activation_id", "session_incarnation"):
        value = data.get(key)
        if not (key == "session_incarnation" and value is None) and not _valid_hex32(value):
            return None
    for key, limit, nullable in (
        ("hostname", 255, True), ("project_id", _MAX_PROJECT_ID_CHARS, True),
        ("role", _MAX_ROLE_CHARS, False), ("name", _MAX_NAME_CHARS, True),
        ("cwd", _MAX_CWD_CHARS, False), ("activated_at", 40, False),
    ):
        value = data.get(key)
        if not (nullable and value is None) and (not isinstance(value, str) or len(value) > limit):
            return None
    if data.get("surface") not in ("tui", "serve", "headless"):
        return None
    try:
        return FleetRootPresence(**data)
    except TypeError:
        return None


def _verify_live_root(home: Path, home_fd: int, record: FleetRootPresence) -> bool:
    """Verify incarnation and exact-epoch lifetime without reading transcripts."""
    owner = current_owner(home, record.session_id)
    current_incarnation = owner.source_incarnation_id if owner is not None else None
    if current_incarnation != record.session_incarnation:
        return False
    try:
        with (
            _open_dir(home_fd, "sessions") as sessions_fd,
            _open_dir(sessions_fd, record.session_id) as session_fd,
        ):
            probe = probe_runtime_execution_lease(
                session_fd, expected_epoch=record.execution_epoch
            )
            return probe.live and probe.surface == record.surface
    except (FileNotFoundError, NotADirectoryError, OSError, SessionError):
        return False


def activate_root_presence(
    home: Path,
    session_id: str,
    *,
    execution_epoch: str,
    surface: OwnerSurface,
    project_id: str | None = None,
    role: str | None = None,
    name: str | None = None,
    cwd: str = "",
) -> FleetRootPresence:
    """Register one live writable root under its per-root fleet publication lock."""
    validated_id = _valid_session_id(session_id)
    if not _valid_hex32(execution_epoch):
        raise FleetPresenceError("invalid execution lease epoch")
    if surface not in FLEET_SURFACES:
        raise FleetPresenceError(f"unsupported root surface: {surface!r}")
    resolved = Path(home).expanduser().absolute()
    machine_id = ensure_machine_id(resolved)
    hostname = display_hostname()
    with fleet_root_lock(resolved, validated_id):
        try:
            with (
                _open_dir(None, resolved) as home_fd,
                _open_dir(home_fd, "sessions") as sessions_fd,
                _open_dir(sessions_fd, validated_id) as session_fd,
            ):
                active = publish_runtime_lifetime(session_fd, epoch=execution_epoch, surface=surface)
        except (FileNotFoundError, NotADirectoryError, OSError, SessionError) as exc:
            raise FleetPresenceError("session directory is unavailable") from exc
        if not active:
            raise FleetPresenceError("runtime execution lease is not active")
        owner = current_owner(resolved, validated_id)
        incarnation = owner.source_incarnation_id if owner is not None else None
        record = FleetRootPresence(
            machine_id=machine_id,
            hostname=hostname,
            session_id=validated_id,
            session_incarnation=incarnation,
            activation_id=uuid.uuid4().hex,
            execution_epoch=execution_epoch,
            project_id=_normalize_optional_text(project_id, limit=_MAX_PROJECT_ID_CHARS),
            role=_normalize_role(role),
            surface=surface,
            name=_normalize_optional_text(name, limit=_MAX_NAME_CHARS),
            cwd=str(cwd)[:_MAX_CWD_CHARS],
            activated_at=_now_utc(),
        )
        payload = json.dumps(asdict(record), separators=(",", ":"))
        with _open_index(resolved, write=True) as db:
            assert db is not None
            db.execute("INSERT OR REPLACE INTO active VALUES (?, ?, ?)",
                       (validated_id, record.activation_id, payload))
        return record


def deactivate_root_presence(
    home: Path,
    session_id: str,
    *,
    activation_id: str,
) -> bool:
    """Remove one exact root activation from the index before releasing its lease."""
    if not _valid_hex32(activation_id):
        return False
    with fleet_root_lock(home, session_id) as lock, _open_index(lock.home) as reader:
        if reader is None:
            return False
        with _open_index(lock.home, write=True) as db:
            assert db is not None
            return db.execute("DELETE FROM active WHERE session_id = ? AND activation_id = ?",
                              (lock.session_id, activation_id)).rowcount == 1


def read_verified_presence_locked(
    lock: FleetRootLock,
    *,
    expected_activation_id: str | None = None,
    expected_execution_epoch: str | None = None,
) -> FleetRootPresence | None:
    """Lock-ready seam: verify exact active presence and live lease while holding ``fleet_root_lock``."""
    try:
        record = _active_record(lock.home, lock.session_id)
        if record is None:
            return None
        if expected_activation_id is not None and record.activation_id != expected_activation_id:
            return None
        if expected_execution_epoch is not None and record.execution_epoch != expected_execution_epoch:
            return None
        with _open_dir(None, lock.home) as home_fd:
            return record if _verify_live_root(lock.home, home_fd, record) else None
    except (OSError, FleetPresenceError):
        return None


def _active_record(home: Path, session_id: str) -> FleetRootPresence | None:
    with _open_index(home) as db:
        row = None if db is None else db.execute(
            "SELECT payload FROM active WHERE session_id = ?", (session_id,)
        ).fetchone()
    return None if row is None else _decode_record(session_id, row[0])


def read_root_presence(home: Path, session_id: str) -> FleetRootPresence | None:
    """The root's current live activation as ``fleet.list`` verifies it, or None; read only, no lock.

    Raises ``FleetPresenceError`` when presence storage is unsafe or unreadable.
    """
    home = Path(home).expanduser().absolute()
    machine_id = ensure_machine_id(home)
    record = _active_record(home, session_id)
    if record is None or record.machine_id != machine_id:
        return None
    try:
        with _open_dir(None, home) as home_fd:
            return record if _verify_live_root(home, home_fd, record) else None
    except OSError as exc:
        raise FleetPresenceError("cannot open fleet home") from exc


def _scan_page(
    home: Path, project_id: str | None, role: str | None, limit: int, start: Resume,
) -> tuple[str, str | None, list[FleetRootPresence], bool, tuple[str, str] | None]:
    """Seek once, then inspect at most max(limit, DEFAULT_PAGE_LIMIT) candidates."""
    home = Path(home).expanduser().absolute()
    machine_id = ensure_machine_id(home)
    hostname = display_hostname()
    after = ""
    if start.position is not None:
        cursor_machine, after = start.position
        if cursor_machine != machine_id:
            raise InvalidParams("cursor belongs to a different machine")
    budget = max(limit, DEFAULT_PAGE_LIMIT)
    with _open_index(home) as db:
        rows = [] if db is None else db.execute(
            "SELECT session_id, payload FROM active WHERE session_id > ? ORDER BY session_id LIMIT ?",
            (after, budget + 1),
        ).fetchall()
    items: list[FleetRootPresence] = []
    scanned = 0
    scan_end = None
    if rows:
        with _open_dir(None, home) as home_fd:
            for sid, payload in rows[:budget]:
                scanned += 1
                scan_end = (machine_id, sid)
                record = _decode_record(sid, payload)
                if (record is None or record.machine_id != machine_id
                        or (project_id is not None and record.project_id != project_id)
                        or (role is not None and record.role != role)):
                    continue
                if _verify_live_root(home, home_fd, record):
                    items.append(record)
                    if len(items) == limit:
                        break
    return machine_id, hostname, items, scanned < len(rows), scan_end


def _read_page(
    home: Path, params: Mapping[str, Any], fits: Callable[[dict[str, Any]], bool],
    *, wire: bool,
) -> dict[str, Any]:
    project_id, role, limit, start = _parse_list_params(params)
    machine_id, hostname, items, more, scan_end = _scan_page(home, project_id, role, limit, start)
    return page_result(
        [item.to_wire() for item in items] if wire else items,
        lambda index: (machine_id, items[index].session_id),
        start, more=more, total=None, fits=fits, scan_end=scan_end,
        shape=lambda items, cursor: {
            "machine_id": machine_id, "hostname": hostname, "items": items, "next_cursor": cursor,
        },
    )


def list_active_fleet_roots(
    home: Path, *, project_id: str | None = None, role: str | None = None, cursor: str | None = None,
) -> FleetListSnapshot:
    """Read one bounded page with the same defaults and cursor as fleet.list."""
    page = _read_page(
        home, {"project_id": project_id, "role": role, "cursor": cursor}, lambda _: True, wire=False
    )
    return FleetListSnapshot(page["machine_id"], page["hostname"], tuple(page["items"]), page["next_cursor"])


def _parse_list_params(params: Mapping[str, Any]) -> tuple[str | None, str | None, int, Resume]:
    project_id = params.get("project_id")
    role = params.get("role")
    limit = params.get("limit", DEFAULT_PAGE_LIMIT)
    if type(limit) is not int or not 1 <= limit <= MAX_PAGE_LIMIT:
        raise InvalidParams("limit must be an integer between 1 and 200")
    if project_id is not None and (
        type(project_id) is not str or not project_id or len(project_id) > _MAX_PROJECT_ID_CHARS
    ):
        raise InvalidParams("invalid project_id filter")
    if role is not None and (
        type(role) is not str or not role.strip() or len(role) > _MAX_ROLE_CHARS
    ):
        raise InvalidParams("invalid role filter")
    start = resume(
        params.get("cursor"),
        ("fleet.list", project_id, role),
        (),
        _LIST_ORDER,
    )
    return project_id, role, limit, start


def read_fleet_list_page(
    home: Path,
    params: Mapping[str, Any],
    fits: Callable[[dict[str, Any]], bool],
) -> dict[str, Any]:
    """Return one frame-bounded, keyset-paged ``fleet.list`` payload."""
    return _read_page(home, params, fits, wire=True)

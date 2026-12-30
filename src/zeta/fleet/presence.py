"""Per-root fleet presence registration, publication lock seam, and lease-verified listing."""

from __future__ import annotations

import contextlib
import errno
import fcntl
import json
import os
import re
import stat
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from ..core.fsio import write_all
from ..core.session import validate_session_id
from ..core.session_execution import OwnerSurface, probe_runtime_execution_lease
from ..core.session_files import SessionError
from ..locking import open_created
from ..read_page import InvalidParams, Key, page_result, page_room, resume
from ..session_incarnation import current_owner
from .machine import display_hostname, ensure_machine_id, valid_machine_id

FLEET_PRESENCE_SCHEMA: Literal["zeta.fleet_presence_v1"] = "zeta.fleet_presence_v1"
FLEET_SURFACES = frozenset({"tui", "serve", "headless"})
DEFAULT_ROLE = "root"
DEFAULT_PAGE_LIMIT = 50
MAX_PAGE_LIMIT = 200

_HEX_32 = re.compile(r"[0-9a-f]{32}\Z")
_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0)
_FILE_FLAGS = os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0)
_MAX_RECORD_BYTES = 16 * 1024
_MAX_ROLE_CHARS = 64
_MAX_NAME_CHARS = 256
_MAX_CWD_CHARS = 4096
_MAX_HOSTNAME_CHARS = 255
_MAX_PROJECT_ID_CHARS = 128

_REQUIRED_RECORD_KEYS = frozenset({
    "schema",
    "accepting",
    "machine_id",
    "hostname",
    "session_id",
    "session_incarnation",
    "activation_id",
    "execution_epoch",
    "project_id",
    "role",
    "surface",
    "name",
    "cwd",
    "activated_at",
    "updated_at",
})
_OPTIONAL_RECORD_KEYS = frozenset({"deactivated_at"})
_ALL_RECORD_KEYS = _REQUIRED_RECORD_KEYS | _OPTIONAL_RECORD_KEYS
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
    updated_at: str
    accepting: bool = True
    deactivated_at: str | None = None

    @property
    def address(self) -> FleetAddress:
        return FleetAddress(
            machine_id=self.machine_id,
            session_id=self.session_id,
            activation_id=self.activation_id,
            execution_epoch=self.execution_epoch,
        )

    def to_storage_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema": FLEET_PRESENCE_SCHEMA,
            "accepting": self.accepting,
            "machine_id": self.machine_id,
            "hostname": self.hostname,
            "session_id": self.session_id,
            "session_incarnation": self.session_incarnation,
            "activation_id": self.activation_id,
            "execution_epoch": self.execution_epoch,
            "project_id": self.project_id,
            "role": self.role,
            "surface": self.surface,
            "name": self.name,
            "cwd": self.cwd,
            "activated_at": self.activated_at,
            "updated_at": self.updated_at,
        }
        if self.deactivated_at is not None:
            payload["deactivated_at"] = self.deactivated_at
        return payload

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


def _check_private_dir(fd: int, *, label: str) -> None:
    info = os.fstat(fd)
    if (
        not stat.S_ISDIR(info.st_mode)
        or info.st_uid != os.geteuid()
        or stat.S_IMODE(info.st_mode) != 0o700
    ):
        raise FleetPresenceError(f"unsafe fleet directory: {label}")


def _check_owned_dir(fd: int, *, label: str) -> None:
    info = os.fstat(fd)
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid():
        raise FleetPresenceError(f"unsafe fleet parent directory: {label}")


def _check_private_file(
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
        if private:
            _check_private_dir(fd, label=str(name))
        elif owned:
            _check_owned_dir(fd, label=str(name))
        yield fd
    finally:
        os.close(fd)


def _presence_filename(session_id: str) -> str:
    return f"{_valid_session_id(session_id)}.json"


def _lock_filename(session_id: str) -> str:
    return f"{_valid_session_id(session_id)}.lock"


def fleet_presence_path(home: Path, session_id: str) -> Path:
    """Return the per-root fleet presence file path under private home storage."""
    resolved = Path(home).expanduser().absolute()
    return resolved / "run" / "fleet" / "presence" / _presence_filename(session_id)


def fleet_root_lock_path(home: Path, session_id: str) -> Path:
    """Return the per-root cross-process publication lock path under private home storage."""
    resolved = Path(home).expanduser().absolute()
    return resolved / "run" / "fleet" / "locks" / _lock_filename(session_id)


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
            name = _lock_filename(validated_id)
            lock_fd = open_created(
                name,
                os.O_RDWR | os.O_CREAT | _FILE_FLAGS,
                0o600,
                dir_fd=locks_fd,
            )
            try:
                os.fchmod(lock_fd, 0o600)
                _check_private_file(lock_fd, label=name)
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


def validate_presence_record(
    payload: Mapping[str, Any], *, expected_session_id: str | None = None
) -> FleetRootPresence:
    """Validate one persisted fleet presence JSON object fail-closed."""
    if not isinstance(payload, Mapping):
        raise FleetPresenceError("presence payload must be an object")
    keys = set(payload.keys())
    if not _REQUIRED_RECORD_KEYS <= keys <= _ALL_RECORD_KEYS:
        raise FleetPresenceError("presence payload has invalid keys")
    if payload["schema"] != FLEET_PRESENCE_SCHEMA:
        raise FleetPresenceError("unsupported fleet presence schema")
    accepting = payload["accepting"]
    if type(accepting) is not bool:
        raise FleetPresenceError("invalid accepting flag")
    machine_id = payload["machine_id"]
    if not valid_machine_id(machine_id):
        raise FleetPresenceError("invalid machine_id")
    hostname = payload["hostname"]
    if hostname is not None and (
        type(hostname) is not str or not hostname or len(hostname) > _MAX_HOSTNAME_CHARS
    ):
        raise FleetPresenceError("invalid hostname")
    session_id = _valid_session_id(payload["session_id"])
    if expected_session_id is not None and session_id != expected_session_id:
        raise FleetPresenceError("session_id mismatch")
    incarnation = payload["session_incarnation"]
    if incarnation is not None and not _valid_hex32(incarnation):
        raise FleetPresenceError("invalid session_incarnation")
    activation_id = payload["activation_id"]
    if not _valid_hex32(activation_id):
        raise FleetPresenceError("invalid activation_id")
    execution_epoch = payload["execution_epoch"]
    if not _valid_hex32(execution_epoch):
        raise FleetPresenceError("invalid execution_epoch")
    project_id = payload["project_id"]
    if project_id is not None and (
        type(project_id) is not str or not project_id or len(project_id) > _MAX_PROJECT_ID_CHARS
    ):
        raise FleetPresenceError("invalid project_id")
    role = payload["role"]
    if type(role) is not str or not role.strip() or len(role) > _MAX_ROLE_CHARS:
        raise FleetPresenceError("invalid role")
    surface = payload["surface"]
    if type(surface) is not str or surface not in FLEET_SURFACES:
        raise FleetPresenceError("invalid surface")
    name = payload["name"]
    if name is not None and (type(name) is not str or not name or len(name) > _MAX_NAME_CHARS):
        raise FleetPresenceError("invalid name")
    cwd = payload["cwd"]
    if type(cwd) is not str or len(cwd) > _MAX_CWD_CHARS:
        raise FleetPresenceError("invalid cwd")
    activated_at = payload["activated_at"]
    updated_at = payload["updated_at"]
    deactivated_at = payload.get("deactivated_at")
    for stamp in (activated_at, updated_at):
        if type(stamp) is not str or not stamp:
            raise FleetPresenceError("invalid timestamp")
    if deactivated_at is not None and (type(deactivated_at) is not str or not deactivated_at):
        raise FleetPresenceError("invalid deactivated_at")
    return FleetRootPresence(
        machine_id=machine_id,
        hostname=hostname,
        session_id=session_id,
        session_incarnation=incarnation,
        activation_id=activation_id,
        execution_epoch=execution_epoch,
        project_id=project_id,
        role=role,
        surface=surface,  # type: ignore[arg-type]
        name=name,
        cwd=cwd,
        activated_at=activated_at,
        updated_at=updated_at,
        accepting=accepting,
        deactivated_at=deactivated_at,
    )


def _write_presence_record_locked(home: Path, record: FleetRootPresence) -> Path:
    filename = _presence_filename(record.session_id)
    payload = (
        json.dumps(
            record.to_storage_dict(),
            separators=(",", ":"),
            sort_keys=True,
            ensure_ascii=True,
        )
        + "\n"
    ).encode("ascii")
    if len(payload) > _MAX_RECORD_BYTES:
        raise FleetPresenceError("fleet presence record exceeds size limit")
    with (
        _open_dir(None, home, create=True) as home_fd,
        _open_dir(home_fd, "run", create=True, owned=True) as run_fd,
        _open_dir(run_fd, "fleet", create=True, private=True) as fleet_fd,
        _open_dir(fleet_fd, "presence", create=True, private=True) as presence_fd,
    ):
        temp_name = f".fleet.{record.session_id}.{uuid.uuid4().hex}.tmp"
        fd = os.open(
            temp_name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | _FILE_FLAGS,
            0o600,
            dir_fd=presence_fd,
        )
        try:
            os.fchmod(fd, 0o600)
            _check_private_file(fd, label=temp_name)
            write_all(fd, payload)
            os.fsync(fd)
        except BaseException:
            os.close(fd)
            with contextlib.suppress(OSError):
                os.unlink(temp_name, dir_fd=presence_fd)
            raise
        os.close(fd)
        try:
            os.replace(temp_name, filename, src_dir_fd=presence_fd, dst_dir_fd=presence_fd)
            os.fsync(presence_fd)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(temp_name, dir_fd=presence_fd)
            raise
    return home / "run" / "fleet" / "presence" / filename


def _read_presence_fd(
    presence_fd: int, filename: str, *, expected_session_id: str | None = None
) -> FleetRootPresence | None:
    try:
        fd = os.open(filename, os.O_RDONLY | _FILE_FLAGS, dir_fd=presence_fd)
    except FileNotFoundError:
        return None
    except OSError:
        return None
    try:
        _check_private_file(fd, label=filename, opened_for_read=True)
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, _MAX_RECORD_BYTES + 1 - total)
            if not chunk:
                break
            total += len(chunk)
            if total > _MAX_RECORD_BYTES:
                return None
            chunks.append(chunk)
    except (OSError, FleetPresenceError):
        return None
    finally:
        os.close(fd)
    try:
        parsed = json.loads(b"".join(chunks).decode("utf-8"))
        return validate_presence_record(parsed, expected_session_id=expected_session_id)
    except (UnicodeDecodeError, json.JSONDecodeError, FleetPresenceError):
        return None


def _verify_live_root(home: Path, home_fd: int, record: FleetRootPresence) -> bool:
    """Verify incarnation and actual runtime.lease liveness without reading transcripts."""
    if not record.accepting:
        return False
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
            return probe.live and probe.epoch == record.execution_epoch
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
                probe = probe_runtime_execution_lease(
                    session_fd, expected_epoch=execution_epoch
                )
        except (FileNotFoundError, NotADirectoryError, OSError, SessionError) as exc:
            raise FleetPresenceError("session directory is unavailable") from exc
        if not probe.live:
            raise FleetPresenceError("runtime execution lease is not active")
        owner = current_owner(resolved, validated_id)
        incarnation = owner.source_incarnation_id if owner is not None else None
        now = _now_utc()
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
            activated_at=now,
            updated_at=now,
            accepting=True,
        )
        _write_presence_record_locked(resolved, record)
        return record


def deactivate_root_presence(
    home: Path,
    session_id: str,
    *,
    activation_id: str,
) -> bool:
    """Mark one exact root activation as not accepting under its publication lock."""
    validated_id = _valid_session_id(session_id)
    if not _valid_hex32(activation_id):
        return False
    resolved = Path(home).expanduser().absolute()
    with fleet_root_lock(resolved, validated_id):
        try:
            with (
                _open_dir(None, resolved) as home_fd,
                _open_dir(home_fd, "run", owned=True) as run_fd,
                _open_dir(run_fd, "fleet", private=True) as fleet_fd,
                _open_dir(fleet_fd, "presence", private=True) as presence_fd,
            ):
                current = _read_presence_fd(
                    presence_fd,
                    _presence_filename(validated_id),
                    expected_session_id=validated_id,
                )
        except (FileNotFoundError, NotADirectoryError, OSError, FleetPresenceError):
            return False
        if current is None or current.activation_id != activation_id:
            return False
        if not current.accepting:
            return True
        now = _now_utc()
        closed = FleetRootPresence(
            machine_id=current.machine_id,
            hostname=current.hostname,
            session_id=current.session_id,
            session_incarnation=current.session_incarnation,
            activation_id=current.activation_id,
            execution_epoch=current.execution_epoch,
            project_id=current.project_id,
            role=current.role,
            surface=current.surface,
            name=current.name,
            cwd=current.cwd,
            activated_at=current.activated_at,
            updated_at=now,
            accepting=False,
            deactivated_at=now,
        )
        _write_presence_record_locked(resolved, closed)
        return True


def read_verified_presence_locked(
    lock: FleetRootLock,
    *,
    expected_activation_id: str | None = None,
    expected_execution_epoch: str | None = None,
) -> FleetRootPresence | None:
    """Lock-ready seam: verify exact active presence and live lease while holding ``fleet_root_lock``."""
    resolved = lock.home
    session_id = lock.session_id
    try:
        with (
            _open_dir(None, resolved) as home_fd,
            _open_dir(home_fd, "run", owned=True) as run_fd,
            _open_dir(run_fd, "fleet", private=True) as fleet_fd,
            _open_dir(fleet_fd, "presence", private=True) as presence_fd,
        ):
            record = _read_presence_fd(
                presence_fd,
                _presence_filename(session_id),
                expected_session_id=session_id,
            )
            if record is None or not record.accepting:
                return None
            if expected_activation_id is not None and record.activation_id != expected_activation_id:
                return None
            if expected_execution_epoch is not None and record.execution_epoch != expected_execution_epoch:
                return None
            if not _verify_live_root(resolved, home_fd, record):
                return None
            return record
    except (FileNotFoundError, NotADirectoryError, OSError, FleetPresenceError):
        return None


def list_active_fleet_roots(
    home: Path,
    *,
    project_id: str | None = None,
    role: str | None = None,
) -> FleetListSnapshot:
    """List verified live active root sessions in deterministic ``(machine_id, session_id)`` order."""
    resolved = Path(home).expanduser().absolute()
    machine_id = ensure_machine_id(resolved)
    hostname = display_hostname()
    active: list[FleetRootPresence] = []
    try:
        with _open_dir(None, resolved) as home_fd:
            try:
                with (
                    _open_dir(home_fd, "run", owned=True) as run_fd,
                    _open_dir(run_fd, "fleet", private=True) as fleet_fd,
                    _open_dir(fleet_fd, "presence", private=True) as presence_fd,
                ):
                    names = sorted(os.listdir(presence_fd))
                    for filename in names:
                        if filename.startswith(".") or not filename.endswith(".json"):
                            continue
                        stem = filename[:-5]
                        try:
                            expected_id = _valid_session_id(stem)
                        except FleetPresenceError:
                            continue
                        record = _read_presence_fd(
                            presence_fd, filename, expected_session_id=expected_id
                        )
                        if record is None or not record.accepting:
                            continue
                        if record.machine_id != machine_id:
                            continue
                        if project_id is not None and record.project_id != project_id:
                            continue
                        if role is not None and record.role != role:
                            continue
                        if _verify_live_root(resolved, home_fd, record):
                            active.append(record)
            except FileNotFoundError:
                pass
            except OSError as exc:
                if exc.errno not in (errno.ENOENT, errno.ENOTDIR):
                    raise FleetPresenceError("fleet presence directory is unsafe or unreadable") from exc
    except FileNotFoundError:
        pass
    except FleetPresenceError:
        raise
    except OSError as exc:
        raise FleetPresenceError("cannot read fleet presence") from exc
    active.sort(key=lambda item: (item.machine_id, item.session_id))
    return FleetListSnapshot(
        machine_id=machine_id,
        hostname=hostname,
        items=tuple(active),
    )


def _parse_list_params(params: Mapping[str, Any]) -> tuple[str | None, str | None, int, Any]:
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
    project_id, role, limit, start = _parse_list_params(params)
    snapshot = list_active_fleet_roots(home, project_id=project_id, role=role)
    rows = [item.to_wire() for item in snapshot.items]

    def position(row: Mapping[str, Any]) -> tuple[str, str]:
        return (str(row["machine_id"]), str(row["session_id"]))

    after = [
        row for row in rows if start.position is None or position(row) > start.position
    ]
    room = page_room(start, limit, None)
    return page_result(
        after[:room],
        lambda index: position(after[index]),
        start,
        more=len(after) > room,
        total=None,
        fits=fits,
        shape=lambda items, cursor: {
            "machine_id": snapshot.machine_id,
            "hostname": snapshot.hostname,
            "items": items,
            "next_cursor": cursor,
        },
    )


__all__ = [
    "DEFAULT_PAGE_LIMIT",
    "DEFAULT_ROLE",
    "FLEET_PRESENCE_SCHEMA",
    "FLEET_SURFACES",
    "MAX_PAGE_LIMIT",
    "FleetAddress",
    "FleetListSnapshot",
    "FleetPresenceError",
    "FleetRootLock",
    "FleetRootPresence",
    "activate_root_presence",
    "deactivate_root_presence",
    "fleet_presence_path",
    "fleet_root_lock",
    "fleet_root_lock_path",
    "list_active_fleet_roots",
    "read_fleet_list_page",
    "read_verified_presence_locked",
    "validate_presence_record",
]

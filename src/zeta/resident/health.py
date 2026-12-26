"""Single owner for resident health schema, private atomic I/O, lease/freshness checks, and rendering."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import stat
from collections import deque
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal, get_args
from uuid import uuid4

from ..core.fsio import write_all
from ..core.session_execution import (
    RUNTIME_LEASE_NAME,
    _read_owner_hint,
    execution_owner_state,
)
from ..core.session_files import SessionError, open_session_file
from ..core.session_tree_budget import (
    NO_CEILING,
    RESIDENT_TOKEN_LIMIT,
    ResidentAssignmentSnapshot,
    format_count,
    format_resident_assignment_status,
)
from ..project_schema import PROJECT_ID_PATTERN
from ..relay.address import valid_address

RESIDENT_HEALTH_SCHEMA: Literal["zeta.resident_health_v1"] = "zeta.resident_health_v1"
RESIDENT_HEALTH_HEARTBEAT_SECONDS = 15.0
RESIDENT_HEALTH_STALE_SECONDS = 60.0
_MAX_HEALTH_BYTES = 16_384
_MAX_RELAY_ADDRESS_BYTES = 194

_DIR_FLAGS = (
    os.O_RDONLY
    | getattr(os, "O_DIRECTORY", 0)
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_CLOEXEC", 0)
)
_FILE_FLAGS = (
    getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_NONBLOCK", 0)
    | getattr(os, "O_CLOEXEC", 0)
)

_SESSION_ID_RE = re.compile(r"[0-9a-f]{32}\Z")
_UTC_ISO_RE = re.compile(
    r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?Z\Z"
)
_WINDOW_ID_RE = re.compile(r"\d{4}-\d{2}-\d{2}\Z")
_CLOSED_ERROR_CODE_RE = re.compile(r"[a-z0-9_]{1,64}\Z")

ResidentProcessState = Literal[
    "starting", "ready", "degraded", "stopping", "stopped", "failed", "stale"
]
ResidentRelayState = Literal["off", "joining", "live", "reconnecting", "degraded", "closed"]
ResidentInboxState = Literal["healthy", "degraded", "closed"]
ResidentInboxTurnState = Literal["idle", "scheduled", "running", "stopping"]
ResidentProviderHealthState = Literal["ready", "degraded", "unknown"]
ResidentTokenState = Literal["active", "warning", "exhausted"]
ResidentTurnOutcome = Literal["completed", "refused", "canceled", "interrupted", "failed"]
ResidentHealthReason = Literal[
    "assignment_budget_missing",
    "assignment_budget_unreadable",
    "relay_offline",
    "relay_credentials_unavailable",
    "relay_credentials_invalid",
    "project_inbox_error",
    "provider_credentials_unavailable",
    "provider_auth_failed",
    "provider_offline",
    "budget_exhausted",
    "runtime_error",
]

RESIDENT_PROCESS_STATES = frozenset(get_args(ResidentProcessState))
RESIDENT_LIVE_PROCESS_STATES = frozenset({"starting", "ready", "degraded", "stopping"})
RESIDENT_TERMINAL_PROCESS_STATES = frozenset({"stopped", "failed"})
RESIDENT_RELAY_STATES = frozenset(get_args(ResidentRelayState))
RESIDENT_INBOX_STATES = frozenset(get_args(ResidentInboxState))
RESIDENT_INBOX_TURN_STATES = frozenset(get_args(ResidentInboxTurnState))
RESIDENT_PROVIDER_HEALTH_STATES = frozenset(get_args(ResidentProviderHealthState))
RESIDENT_TOKEN_STATES = frozenset(get_args(ResidentTokenState))
RESIDENT_TURN_OUTCOMES = frozenset(get_args(ResidentTurnOutcome))
RESIDENT_HEALTH_REASONS = frozenset(get_args(ResidentHealthReason))

_TOP_KEYS = frozenset({
    "schema",
    "session_id",
    "project_id",
    "process",
    "relay",
    "inbox",
    "provider",
    "memory",
    "assignments",
    "tokens",
    "last_turn",
})
# Optional: how many trusted assignments the last admission batch deferred for ledger capacity.
_DEFERRED_KEY = "deferred_assignments"
_PROCESS_KEYS = frozenset({"state", "pid", "started_at", "updated_at", "exit_code"})
_RELAY_KEYS = frozenset({"state", "address", "reason"})
_INBOX_KEYS = frozenset({"state", "reason", "turn"})
_PROVIDER_KEYS = frozenset({"state", "reason"})
_MEMORY_KEYS = frozenset({"automatic"})
_TOKENS_KEYS = frozenset({
    "window_id",
    "starts_at",
    "ends_at",
    "limit",
    "used",
    "remaining",
    "in_flight",
    "state",
})
_LAST_TURN_KEYS = frozenset({"started_at", "ended_at", "outcome", "error_code"})


class ResidentHealthError(RuntimeError):
    """Base error for resident health reads and writes."""

    code: str = "corrupt_state"


class ResidentHealthNotFoundError(ResidentHealthError):
    """Raised when no resident health snapshot exists for the requested session."""

    code = "state_unavailable"


class ResidentHealthInvalidError(ResidentHealthError):
    """Raised when the resident health directory, file, or payload fails validation."""

    code = "corrupt_state"


def valid_resident_session_id(value: object) -> bool:
    return type(value) is str and _SESSION_ID_RE.fullmatch(value) is not None


def resident_health_filename(session_id: str) -> str:
    if not valid_resident_session_id(session_id):
        raise ResidentHealthInvalidError("invalid resident session id")
    return f"resident.{session_id}.json"


def resident_health_path(home: Path, session_id: str) -> Path:
    return Path(home).expanduser().absolute() / "run" / resident_health_filename(session_id)


@dataclass(frozen=True, slots=True)
class ResidentHealth:
    """Exact projection matching schema ``zeta.resident_health_v1``."""

    session_id: str
    project_id: str
    process: dict[str, Any]
    relay: dict[str, Any]
    inbox: dict[str, Any]
    provider: dict[str, Any]
    memory: dict[str, bool]
    assignments: dict[str, Any]
    tokens: dict[str, Any]
    last_turn: dict[str, Any]
    schema: Literal["zeta.resident_health_v1"] = RESIDENT_HEALTH_SCHEMA
    deferred_assignments: int = 0

    def to_dict(self) -> dict[str, Any]:
        # Written only when nonzero, so a root that never defers writes the same bytes as before.
        deferred = {_DEFERRED_KEY: self.deferred_assignments} if self.deferred_assignments else {}
        return {
            "schema": self.schema,
            "session_id": self.session_id,
            "project_id": self.project_id,
            "process": dict(self.process),
            "relay": dict(self.relay),
            "inbox": dict(self.inbox),
            "provider": dict(self.provider),
            "memory": dict(self.memory),
            "assignments": dict(self.assignments),
            "tokens": dict(self.tokens),
            "last_turn": dict(self.last_turn),
            **deferred,
        }

    def with_stale_process(self) -> ResidentHealth:
        return ResidentHealth(
            session_id=self.session_id,
            project_id=self.project_id,
            process={**self.process, "state": "stale", "exit_code": None},
            relay=dict(self.relay),
            inbox=dict(self.inbox),
            provider=dict(self.provider),
            memory=dict(self.memory),
            assignments=dict(self.assignments),
            tokens=dict(self.tokens),
            last_turn=dict(self.last_turn),
            schema=self.schema,
            deferred_assignments=self.deferred_assignments,
        )

    @classmethod
    def from_wire(
        cls,
        payload: object,
        *,
        expected_session_id: str | None = None,
    ) -> ResidentHealth:
        return validate_resident_health(payload, expected_session_id=expected_session_id)


def _unique_dict(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ResidentHealthInvalidError("duplicate key in resident health snapshot")
        result[key] = value
    return result


def _parse_utc_iso(value: object, *, label: str) -> datetime:
    if type(value) is not str or _UTC_ISO_RE.fullmatch(value) is None:
        raise ResidentHealthInvalidError(f"invalid {label} timestamp")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ResidentHealthInvalidError(f"invalid {label} timestamp") from exc
    if parsed.tzinfo is None:
        raise ResidentHealthInvalidError(f"invalid {label} timestamp")
    return parsed.astimezone(UTC)


def _validate_reason(value: object, *, label: str) -> ResidentHealthReason | None:
    if value is None:
        return None
    if type(value) is not str or value not in RESIDENT_HEALTH_REASONS:
        raise ResidentHealthInvalidError(f"invalid {label} reason")
    return value  # type: ignore[return-value]


def _validate_window_id(value: object) -> date:
    if type(value) is not str or _WINDOW_ID_RE.fullmatch(value) is None:
        raise ResidentHealthInvalidError("invalid token window_id")
    try:
        day = date.fromisoformat(value)
    except ValueError as exc:
        raise ResidentHealthInvalidError("invalid token window_id") from exc
    if day == date.max or day.isoformat() != value:
        raise ResidentHealthInvalidError("invalid token window_id")
    return day


def validate_resident_health(
    payload: object,
    *,
    expected_session_id: str | None = None,
) -> ResidentHealth:
    """Validate one exact ``zeta.resident_health_v1`` object fail-closed."""
    if type(payload) is not dict or payload.keys() not in (_TOP_KEYS, _TOP_KEYS | {_DEFERRED_KEY}):
        raise ResidentHealthInvalidError("invalid resident health top-level shape")
    deferred = payload.get(_DEFERRED_KEY, 0)
    if type(deferred) is not int or deferred < 0:
        raise ResidentHealthInvalidError("invalid resident health deferred_assignments")

    if payload["schema"] != RESIDENT_HEALTH_SCHEMA:
        raise ResidentHealthInvalidError("unsupported resident health schema")

    session_id = payload["session_id"]
    if not valid_resident_session_id(session_id):
        raise ResidentHealthInvalidError("invalid resident health session_id")
    if expected_session_id is not None and session_id != expected_session_id:
        raise ResidentHealthInvalidError("resident health session_id mismatch")

    project_id = payload["project_id"]
    if type(project_id) is not str or PROJECT_ID_PATTERN.fullmatch(project_id) is None:
        raise ResidentHealthInvalidError("invalid resident health project_id")

    process = payload["process"]
    if type(process) is not dict or process.keys() != _PROCESS_KEYS:
        raise ResidentHealthInvalidError("invalid resident health process section")
    proc_state = process["state"]
    if type(proc_state) is not str or proc_state not in RESIDENT_PROCESS_STATES:
        raise ResidentHealthInvalidError("invalid resident health process state")
    pid = process["pid"]
    if type(pid) is not int or pid <= 0:
        raise ResidentHealthInvalidError("invalid resident health process pid")
    started_dt = _parse_utc_iso(process["started_at"], label="process.started_at")
    updated_dt = _parse_utc_iso(process["updated_at"], label="process.updated_at")
    if updated_dt < started_dt:
        raise ResidentHealthInvalidError("process.updated_at precedes process.started_at")
    exit_code = process["exit_code"]
    if proc_state in RESIDENT_TERMINAL_PROCESS_STATES:
        if type(exit_code) is not int or exit_code < 0:
            raise ResidentHealthInvalidError("terminal resident health requires non-negative exit_code")
    else:
        if exit_code is not None:
            raise ResidentHealthInvalidError("non-terminal resident health must have null exit_code")

    relay = payload["relay"]
    if type(relay) is not dict or relay.keys() != _RELAY_KEYS:
        raise ResidentHealthInvalidError("invalid resident health relay section")
    relay_state = relay["state"]
    if type(relay_state) is not str or relay_state not in RESIDENT_RELAY_STATES:
        raise ResidentHealthInvalidError("invalid resident health relay state")
    relay_address = relay["address"]
    if relay_address is not None and (
        type(relay_address) is not str
        or not relay_address.isascii()
        or len(relay_address) > _MAX_RELAY_ADDRESS_BYTES
        or not valid_address(relay_address)
    ):
        raise ResidentHealthInvalidError("invalid resident health relay address")
    relay_reason = _validate_reason(relay["reason"], label="relay")

    inbox = payload["inbox"]
    if type(inbox) is not dict or inbox.keys() != _INBOX_KEYS:
        raise ResidentHealthInvalidError("invalid resident health inbox section")
    inbox_state = inbox["state"]
    if type(inbox_state) is not str or inbox_state not in RESIDENT_INBOX_STATES:
        raise ResidentHealthInvalidError("invalid resident health inbox state")
    inbox_reason = _validate_reason(inbox["reason"], label="inbox")
    inbox_turn = inbox["turn"]
    if type(inbox_turn) is not str or inbox_turn not in RESIDENT_INBOX_TURN_STATES:
        raise ResidentHealthInvalidError("invalid resident health inbox turn")

    provider = payload["provider"]
    if type(provider) is not dict or provider.keys() != _PROVIDER_KEYS:
        raise ResidentHealthInvalidError("invalid resident health provider section")
    provider_state = provider["state"]
    if type(provider_state) is not str or provider_state not in RESIDENT_PROVIDER_HEALTH_STATES:
        raise ResidentHealthInvalidError("invalid resident health provider state")
    provider_reason = _validate_reason(provider["reason"], label="provider")

    memory = payload["memory"]
    if type(memory) is not dict or memory.keys() != _MEMORY_KEYS or memory["automatic"] is not False:
        raise ResidentHealthInvalidError("invalid resident health memory section")

    try:
        assignments_snap = ResidentAssignmentSnapshot.from_wire(payload["assignments"])
    except ValueError as exc:
        raise ResidentHealthInvalidError(str(exc)) from exc

    tokens = payload["tokens"]
    if type(tokens) is not dict or tokens.keys() != _TOKENS_KEYS:
        raise ResidentHealthInvalidError("invalid resident health tokens section")
    day = _validate_window_id(tokens["window_id"])
    expected_starts = f"{tokens['window_id']}T00:00:00Z"
    expected_ends = f"{(day + timedelta(days=1)).isoformat()}T00:00:00Z"
    token_limit = tokens["limit"]
    token_used = tokens["used"]
    token_remaining = tokens["remaining"]
    token_in_flight = tokens["in_flight"]
    token_state = tokens["state"]
    if (
        tokens["starts_at"] != expected_starts
        or tokens["ends_at"] != expected_ends
        or type(token_limit) is not int
        or token_limit not in (RESIDENT_TOKEN_LIMIT, NO_CEILING)
        or type(token_used) is not int
        or token_used < 0
        or type(token_remaining) is not int
        or token_remaining != max(0, token_limit - token_used)
        or type(token_in_flight) is not int
        or token_in_flight < 0
        or type(token_state) is not str
        or token_state not in RESIDENT_TOKEN_STATES
    ):
        raise ResidentHealthInvalidError("invalid resident health tokens values")

    last_turn = payload["last_turn"]
    if type(last_turn) is not dict or last_turn.keys() != _LAST_TURN_KEYS:
        raise ResidentHealthInvalidError("invalid resident health last_turn section")
    lt_started = last_turn["started_at"]
    lt_ended = last_turn["ended_at"]
    lt_started_dt = _parse_utc_iso(lt_started, label="last_turn.started_at") if lt_started is not None else None
    lt_ended_dt = _parse_utc_iso(lt_ended, label="last_turn.ended_at") if lt_ended is not None else None
    if lt_ended_dt is not None and lt_started_dt is None:
        raise ResidentHealthInvalidError("last_turn.ended_at requires last_turn.started_at")
    if lt_started_dt is not None and lt_ended_dt is not None and lt_ended_dt < lt_started_dt:
        raise ResidentHealthInvalidError("last_turn.ended_at precedes last_turn.started_at")
    lt_outcome = last_turn["outcome"]
    if lt_outcome is not None and (
        type(lt_outcome) is not str or lt_outcome not in RESIDENT_TURN_OUTCOMES
    ):
        raise ResidentHealthInvalidError("invalid resident health last_turn outcome")
    lt_error_code = last_turn["error_code"]
    if lt_error_code is not None and (
        type(lt_error_code) is not str or _CLOSED_ERROR_CODE_RE.fullmatch(lt_error_code) is None
    ):
        raise ResidentHealthInvalidError("invalid resident health last_turn error_code")

    return ResidentHealth(
        session_id=session_id,
        project_id=project_id,
        process={
            "state": proc_state,
            "pid": pid,
            "started_at": process["started_at"],
            "updated_at": process["updated_at"],
            "exit_code": exit_code,
        },
        relay={"state": relay_state, "address": relay_address, "reason": relay_reason},
        inbox={"state": inbox_state, "reason": inbox_reason, "turn": inbox_turn},
        provider={"state": provider_state, "reason": provider_reason},
        memory={"automatic": False},
        assignments=assignments_snap.to_wire(),
        tokens={
            "window_id": tokens["window_id"],
            "starts_at": expected_starts,
            "ends_at": expected_ends,
            "limit": token_limit,
            "used": token_used,
            "remaining": token_remaining,
            "in_flight": token_in_flight,
            "state": token_state,
        },
        last_turn={
            "started_at": lt_started,
            "ended_at": lt_ended,
            "outcome": lt_outcome,
            "error_code": lt_error_code,
        },
        schema=RESIDENT_HEALTH_SCHEMA,
        deferred_assignments=deferred,
    )


def _check_private_dir(fd: int) -> None:
    info = os.fstat(fd)
    if info.st_uid != os.geteuid() or info.st_mode != stat.S_IFDIR | 0o700:
        raise ResidentHealthInvalidError("unsafe resident health run directory")


def _check_private_file(fd: int, *, opened_for_read: bool = False) -> os.stat_result:
    """Require an owner-only regular file with no extra hard links.

    A reader's fd may report ``st_nlink == 0`` when the writer's atomic replace
    unlinked the file after the open: that fd still holds a complete snapshot.
    """
    info = os.fstat(fd)
    links_ok = info.st_nlink in (0, 1) if opened_for_read else info.st_nlink == 1
    if info.st_uid != os.geteuid() or info.st_mode != stat.S_IFREG | 0o600 or not links_ok:
        raise ResidentHealthInvalidError("unsafe resident health file")
    return info


@contextmanager
def _open_dir(parent_fd: int | None, name: Path | str, *, create: bool = False, private: bool = False) -> Iterator[int]:
    if create:
        assert parent_fd is not None and isinstance(name, str)
        with contextlib.suppress(FileExistsError):
            os.mkdir(name, 0o700, dir_fd=parent_fd)
    try:
        fd = os.open(name, _DIR_FLAGS) if parent_fd is None else os.open(name, _DIR_FLAGS, dir_fd=parent_fd)
    except OSError as exc:
        if private:
            raise ResidentHealthInvalidError("unsafe resident health run directory") from exc
        raise
    try:
        if private:
            _check_private_dir(fd)
        yield fd
    finally:
        os.close(fd)


def write_resident_health(home: Path, health: ResidentHealth) -> Path:
    """Atomically publish owner-only resident health at ``$ZETA_HOME/run/resident.<session_id>.json``."""
    validated = validate_resident_health(health.to_dict())
    filename = resident_health_filename(validated.session_id)
    payload = (
        json.dumps(validated.to_dict(), separators=(",", ":"), sort_keys=True, ensure_ascii=True)
        + "\n"
    ).encode("ascii")
    if len(payload) > _MAX_HEALTH_BYTES:
        raise ResidentHealthInvalidError("resident health snapshot exceeds size limit")

    resolved_home = Path(home).expanduser().absolute()
    with (
        _open_dir(None, resolved_home) as home_fd,
        _open_dir(home_fd, "run", create=True, private=True) as run_fd,
    ):
            temp_name = f".resident.{validated.session_id}.{uuid4().hex}.tmp"
            fd = os.open(
                temp_name,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | _FILE_FLAGS,
                0o600,
                dir_fd=run_fd,
            )
            try:
                os.fchmod(fd, 0o600)
                _check_private_file(fd)
                write_all(fd, payload)
                os.fsync(fd)
            except BaseException:
                os.close(fd)
                with contextlib.suppress(OSError):
                    os.unlink(temp_name, dir_fd=run_fd)
                raise
            os.close(fd)
            try:
                os.replace(temp_name, filename, src_dir_fd=run_fd, dst_dir_fd=run_fd)
                os.fsync(run_fd)
            except BaseException:
                with contextlib.suppress(OSError):
                    os.unlink(temp_name, dir_fd=run_fd)
                raise
    return resolved_home / "run" / filename


def _live_resident_lease_matches(home_fd: int, session_id: str, expected_pid: int) -> bool:
    """Verify kernel execution lease liveness and exact headless owner PID identity."""
    try:
        with (
            _open_dir(home_fd, "sessions") as sessions_fd,
            _open_dir(sessions_fd, session_id) as session_fd,
        ):
                owner_state = execution_owner_state(session_fd)
                if owner_state not in {"owned", "external"}:
                    return False
                lease_fd = open_session_file(session_fd, RUNTIME_LEASE_NAME, os.O_RDONLY)
                try:
                    surface, lease_pid, _epoch = _read_owner_hint(lease_fd)
                finally:
                    os.close(lease_fd)
                if surface != "headless" or lease_pid != expected_pid:
                    return False
                return execution_owner_state(session_fd) in {"owned", "external"}
    except (FileNotFoundError, NotADirectoryError, OSError, SessionError):
        return False


def _is_snapshot_stale(
    health: ResidentHealth,
    *,
    home_fd: int,
    now: datetime,
    max_age_seconds: float,
) -> bool:
    state = health.process["state"]
    if state not in RESIDENT_LIVE_PROCESS_STATES:
        return False
    if not _live_resident_lease_matches(home_fd, health.session_id, health.process["pid"]):
        return True
    updated_dt = _parse_utc_iso(health.process["updated_at"], label="process.updated_at")
    return (now - updated_dt).total_seconds() > max_age_seconds


def read_resident_health(
    home: Path,
    session_id: str,
    *,
    now: datetime | None = None,
    max_age_seconds: float = RESIDENT_HEALTH_STALE_SECONDS,
) -> ResidentHealth:
    """Safely read, validate, and evaluate lease/identity/freshness for one resident health file."""
    if not valid_resident_session_id(session_id):
        raise ResidentHealthInvalidError("invalid resident session id")
    filename = resident_health_filename(session_id)
    resolved_home = Path(home).expanduser().absolute()
    try:
        home_fd = os.open(resolved_home, _DIR_FLAGS)
    except FileNotFoundError as exc:
        raise ResidentHealthNotFoundError("resident health not found") from exc
    except OSError as exc:
        raise ResidentHealthInvalidError("resident home is unsafe or unreadable") from exc

    try:
        try:
            run_fd = os.open("run", _DIR_FLAGS, dir_fd=home_fd)
        except FileNotFoundError as exc:
            raise ResidentHealthNotFoundError("resident health not found") from exc
        except OSError as exc:
            raise ResidentHealthInvalidError("resident run directory is unsafe or unreadable") from exc

        try:
            _check_private_dir(run_fd)
            try:
                file_fd = os.open(filename, os.O_RDONLY | _FILE_FLAGS, dir_fd=run_fd)
            except FileNotFoundError as exc:
                raise ResidentHealthNotFoundError("resident health not found") from exc
            except OSError as exc:
                raise ResidentHealthInvalidError("resident health file is unsafe or unreadable") from exc
            try:
                _check_private_file(file_fd, opened_for_read=True)
                chunks: list[bytes] = []
                total = 0
                while True:
                    chunk = os.read(file_fd, _MAX_HEALTH_BYTES + 1 - total)
                    if not chunk:
                        break
                    chunks.append(chunk)
                    total += len(chunk)
                    if total > _MAX_HEALTH_BYTES:
                        raise ResidentHealthInvalidError("resident health file exceeds size limit")
                raw = b"".join(chunks)
            finally:
                os.close(file_fd)
        finally:
            os.close(run_fd)

        if not raw:
            raise ResidentHealthInvalidError("resident health file is empty")
        try:
            parsed = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_dict)
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, OverflowError) as exc:
            raise ResidentHealthInvalidError("resident health file is malformed JSON") from exc

        health = validate_resident_health(parsed, expected_session_id=session_id)
        observed_now = datetime.now(UTC) if now is None else now.astimezone(UTC)
        if _is_snapshot_stale(health, home_fd=home_fd, now=observed_now, max_age_seconds=max_age_seconds):
            return health.with_stale_process()
        return health
    finally:
        os.close(home_fd)


def _display_opt(value: object) -> str:
    return "none" if value is None else str(value)


def format_resident_health(health: ResidentHealth | Mapping[str, Any]) -> str:
    """Shared plain-text renderer for TUI and serve ``/resident-health`` output."""
    snap = health if isinstance(health, ResidentHealth) else validate_resident_health(health)
    proc = snap.process
    relay = snap.relay
    inbox = snap.inbox
    provider = snap.provider
    tokens = snap.tokens
    last_turn = snap.last_turn
    remaining = "" if tokens["limit"] == NO_CEILING else f"remaining {tokens['remaining']}, "
    assignment_lines = format_resident_assignment_status(
        ResidentAssignmentSnapshot.from_wire(snap.assignments),
        header=False,
    ).splitlines()
    lines = [
        f"resident health: {proc['state']} (session {snap.session_id}, project {snap.project_id})",
        (
            f"  process: state={proc['state']} pid={proc['pid']} "
            f"started_at={proc['started_at']} updated_at={proc['updated_at']} "
            f"exit_code={_display_opt(proc['exit_code'])}"
        ),
        (
            f"  relay: state={relay['state']} address={_display_opt(relay['address'])} "
            f"reason={_display_opt(relay['reason'])}"
        ),
        (
            f"  inbox: state={inbox['state']} turn={inbox['turn']} "
            f"reason={_display_opt(inbox['reason'])}"
        ),
        f"  provider: state={provider['state']} reason={_display_opt(provider['reason'])}",
        "  memory: automatic=false",
        *assignment_lines,
        *([f"  deferred: {snap.deferred_assignments} (ledger capacity)"] if snap.deferred_assignments else []),
        (
            f"  tokens ({tokens['window_id']} UTC): {format_count(tokens['used'], tokens['limit'])} "
            f"({remaining}in_flight={tokens['in_flight']}, state={tokens['state']})"
        ),
        (
            f"  last_turn: outcome={_display_opt(last_turn['outcome'])} "
            f"error_code={_display_opt(last_turn['error_code'])} "
            f"started_at={_display_opt(last_turn['started_at'])} "
            f"ended_at={_display_opt(last_turn['ended_at'])}"
        ),
    ]
    return "\n".join(lines)


def run_resident_health_slash(home: Path, args: str) -> str:
    """Shared off-loop handler for TUI and serve ``/resident-health <full-session-id>``."""
    tokens = args.split()
    if len(tokens) != 1 or not valid_resident_session_id(tokens[0]):
        return "usage: /resident-health <full-session-id>"
    session_id = tokens[0]
    try:
        health = read_resident_health(home, session_id)
    except ResidentHealthNotFoundError:
        return f"resident health unavailable: no snapshot for session {session_id}"
    except ResidentHealthInvalidError as exc:
        return f"resident health unavailable: {exc}"
    return format_resident_health(health)


class ResidentHealthPublisher:
    """Serialized, latest-wins off-loop publisher for one resident session's health file."""

    def __init__(self, home: Path) -> None:
        self._home = Path(home).expanduser().absolute()
        self._pending: ResidentHealth | None = None
        self._immediate: deque[tuple[ResidentHealth, asyncio.Future[Exception | None]]] = deque()
        self._drain_task: asyncio.Task[None] | None = None
        self._defer_depth = 0

    @contextmanager
    def defer(self) -> Iterator[None]:
        """Keep only the latest live snapshot until reconciliation reaches its boundary."""
        self._defer_depth += 1
        try:
            yield
        finally:
            self._defer_depth -= 1
            self._start_drain()

    def schedule(self, health: ResidentHealth) -> None:
        """Queue the latest snapshot without waiting for disk I/O."""
        self._pending = health
        self._start_drain()

    def _start_drain(self) -> None:
        if (self._drain_task is None or self._drain_task.done()) and (
            self._immediate or (not self._defer_depth and self._pending is not None)
        ):
            self._drain_task = asyncio.create_task(self._drain())

    async def _drain(self) -> None:
        while True:
            done: asyncio.Future[Exception | None] | None = None
            if self._immediate:
                current, done = self._immediate.popleft()
            elif not self._defer_depth and self._pending is not None:
                current, self._pending = self._pending, None
            else:
                return

            error = None
            try:
                await asyncio.to_thread(write_resident_health, self._home, current)
            except Exception as exc:  # noqa: BLE001 — report errors without stranding later writes
                if done is None and not isinstance(exc, (ResidentHealthError, OSError)):
                    asyncio.get_running_loop().call_exception_handler({
                        "message": "Unexpected resident health write failure", "exception": exc,
                    })
                error = exc
            if done is not None:
                done.set_result(error)

    async def publish_now(self, health: ResidentHealth) -> None:
        """Supersede queued live health, preserving order with in-flight and later writes."""
        self._pending = None
        done = asyncio.get_running_loop().create_future()
        self._immediate.append((health, done))
        self._start_drain()
        # The writer owns the request even if its caller stops waiting.
        error = await asyncio.shield(done)
        if error is not None:
            raise error

    async def flush(self) -> None:
        """Publish the pending snapshot even inside a reconciliation batch."""
        if self._pending is not None:
            with contextlib.suppress(ResidentHealthError, OSError):
                await self.publish_now(self._pending)
        elif self._drain_task is not None:
            await asyncio.shield(self._drain_task)


__all__ = [
    "RESIDENT_HEALTH_HEARTBEAT_SECONDS",
    "RESIDENT_HEALTH_REASONS",
    "RESIDENT_HEALTH_SCHEMA",
    "RESIDENT_HEALTH_STALE_SECONDS",
    "RESIDENT_INBOX_STATES",
    "RESIDENT_INBOX_TURN_STATES",
    "RESIDENT_LIVE_PROCESS_STATES",
    "RESIDENT_PROCESS_STATES",
    "RESIDENT_PROVIDER_HEALTH_STATES",
    "RESIDENT_RELAY_STATES",
    "RESIDENT_TERMINAL_PROCESS_STATES",
    "RESIDENT_TOKEN_STATES",
    "RESIDENT_TURN_OUTCOMES",
    "ResidentHealth",
    "ResidentHealthError",
    "ResidentHealthInvalidError",
    "ResidentHealthNotFoundError",
    "ResidentHealthPublisher",
    "ResidentHealthReason",
    "ResidentInboxState",
    "ResidentInboxTurnState",
    "ResidentProcessState",
    "ResidentProviderHealthState",
    "ResidentRelayState",
    "ResidentTokenState",
    "ResidentTurnOutcome",
    "format_resident_health",
    "read_resident_health",
    "resident_health_filename",
    "resident_health_path",
    "run_resident_health_slash",
    "valid_resident_session_id",
    "validate_resident_health",
    "write_resident_health",
]

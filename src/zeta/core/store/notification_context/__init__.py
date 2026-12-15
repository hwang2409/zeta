"""Durable, session-local host context. Registration does not deliver input."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

from ....protocol import host_context
from ....storage_format import (
    StorageFeature,
    StorageFormatError,
    feature_enabled,
    reject_unknown_keys,
)
from ...checkpoints import ConversationIntegrityError
from ...process.background_catalog import (
    parse_background_task_id,
    read_background_task_records,
)
from ...session_files import descend_directory
from .._async_writes import _StoreMutationCommand
from .._child_runs import (
    child_run_segments,
    parse_child_run_id,
    verify_child_run_directory,
)
from .._rows import MessageFacts

if TYPE_CHECKING:
    from .._store import ConversationStore

_ROW = "notification_context_registered"
_STAMP = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{3}Z")
CAPACITY = 256
_CORRELATION_CAPACITY = 64
DEFAULT_TTL = 604_800
MIN_TTL = 60
MAX_TTL = 2_592_000


class InvalidRegistration(ValueError):
    def __init__(self, reason: str, *, byte_count: int | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.byte_count = byte_count


@dataclass(frozen=True, slots=True)
class WorkIdentity:
    kind: str
    id: str

    @classmethod
    def parse(cls, session_id: str, value: object) -> WorkIdentity:
        if type(value) is not dict or set(value) != {"kind", "id"}:
            raise InvalidRegistration("work")
        kind, identity = value["kind"], value["id"]
        try:
            if kind == "child_run":
                parse_child_run_id(session_id, identity)
            elif kind == "background_task":
                parse_background_task_id(identity)
            else:
                raise ValueError
        except ValueError:
            raise InvalidRegistration("work") from None
        return cls(kind, identity)

    def wire(self) -> dict[str, str]:
        return {"kind": self.kind, "id": self.id}


@dataclass(frozen=True, slots=True)
class _Registration:
    work: WorkIdentity
    correlation_key: str
    # Equality is canonical JSON equality, not Python's True == 1 == 1.0.
    canonical_context: str
    ttl_seconds: int

    @classmethod
    def parse(cls, session_id: str, data: dict[str, Any]) -> _Registration:
        work = WorkIdentity.parse(session_id, data["work"])
        key = data["correlation_key"]
        if type(key) is not str or not key or not key.isprintable() or len(key.encode()) > 256:
            raise InvalidRegistration("correlation_key")
        ttl = data.get("ttl_seconds", DEFAULT_TTL)
        if type(ttl) is not int or not MIN_TTL <= ttl <= MAX_TTL:
            raise InvalidRegistration("ttl")
        try:
            context = host_context.validate(data["context"], bounded=True)
        except host_context.HostContextError as exc:
            reason = exc.reason if exc.reason in {"depth", "count"} else "context"
            raise InvalidRegistration(reason, byte_count=exc.byte_count) from None
        return cls(work, key, json.dumps(context, ensure_ascii=False, separators=(",", ":")), ttl)


@dataclass(frozen=True, slots=True)
class _StoredRegistration:
    request: _Registration
    registered_at: datetime
    expires_at: datetime

    def data(self) -> dict[str, Any]:
        return {
            "version": 1,
            "work": self.request.work.wire(),
            "correlation_key": self.request.correlation_key,
            "context": json.loads(self.request.canonical_context),
            "ttl_seconds": self.request.ttl_seconds,
            "registered_at": _stamp(self.registered_at),
            "expires_at": _stamp(self.expires_at),
        }

    def result(self, session_id: str, *, duplicate: bool) -> dict[str, object]:
        return {
            "accepted": True, "duplicate": duplicate, "session_id": session_id,
            "work": self.request.work.wire(), "correlation_key": self.request.correlation_key,
            "expires_at": _stamp(self.expires_at),
        }


def _stamp(value: datetime) -> str:
    return value.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _parse_stamp(value: object) -> datetime:
    if type(value) is not str or _STAMP.fullmatch(value) is None:
        raise ValueError("invalid registration timestamp")
    return datetime.fromisoformat(value)


def validate_registration(session_id: str, data: dict[str, Any]) -> _StoredRegistration:
    reject_unknown_keys(data, "notification_context_registered")
    if type(data.get("version")) is not int or data["version"] != 1 or "ttl_seconds" not in data:
        raise ValueError("invalid registration version or TTL")
    work, context = data["work"], data["context"]
    if type(work) is not dict or type(context) is not dict:
        raise ValueError("invalid notification context registration")
    reject_unknown_keys(work, "notification_context_work")
    reject_unknown_keys(context, "notification_context_envelope")
    request = _Registration.parse(session_id, data)
    registered_at = _parse_stamp(data["registered_at"])
    expires_at = _parse_stamp(data["expires_at"])
    try:
        expected_expiry = registered_at + timedelta(seconds=request.ttl_seconds)
    except OverflowError:
        raise ValueError("invalid registration expiry") from None
    if expires_at != expected_expiry:
        raise ValueError("invalid registration expiry")
    return _StoredRegistration(request, registered_at, expires_at)


@dataclass(frozen=True, slots=True)
class RegistrationRefusal:
    reason: str


def _now() -> datetime:
    return _parse_stamp(_stamp(datetime.now(UTC)))


def _identity_exists(store: ConversationStore, work: WorkIdentity) -> bool:
    if work.kind == "background_task":
        return any(row["task_id"] == work.id for row in read_background_task_records(store.directory_fd))
    segments = child_run_segments(store.session_id, work.id)
    components = tuple(part for segment in segments for part in ("agents", str(segment)))
    try:
        with descend_directory(store.directory_fd, components) as fd:
            verify_child_run_directory(fd, work.id)
    except (FileNotFoundError, ValueError):
        # A durable start row also proves existence, even on a discarded branch.
        rows = store._resident_rows
        starts = tuple(ref for ref in rows.resident_refs() if ref.type == "child_run_started")
        if any(ref.facts == (work.id,) for ref in starts):
            return True
        # A history index created by an older writer may not have these facts.
        return any(
            entry.data["run_id"] == work.id
            for entry in rows.stream_rows(ref for ref in starts if ref.facts is None)
        )
    return True


@dataclass(frozen=True, slots=True, kw_only=True)
class _RegisterCommand(_StoreMutationCommand):
    request: _Registration

    def apply(self, store: ConversationStore) -> dict[str, object] | RegistrationRefusal:
        return NotificationContextRegistry(store)._commit(self.request)


class NotificationContextRegistry:
    """One root log decides replay, conflict, retirement and capacity.

    No registry state lives outside the transcript. Neither a terminal identity
    nor a missing notification can prove that the producer will not publish.
    """

    def __init__(self, store: ConversationStore) -> None:
        self._store = store

    async def register(self, params: dict[str, Any]) -> dict[str, object] | RegistrationRefusal:
        store = self._store
        request = _Registration.parse(store.session_id, params)
        if not await store._to_thread_store(lambda: _identity_exists(store, request.work)):
            return RegistrationRefusal("work_not_found")
        return await store._commit_storage_command(_RegisterCommand(request=request))

    def _commit(self, request: _Registration) -> dict[str, object] | RegistrationRefusal:
        store = self._store
        if not feature_enabled(store._storage_lease.observed_epoch, StorageFeature.NOTIFICATION_CONTEXT):
            raise StorageFormatError("notification context requires an advanced storage epoch")
        with store._append_lock():
            now = _now()
            prior, retired = self._fold()
            previous = prior.get(request.work)
            if previous is not None and previous.request == request:
                return previous.result(store.session_id, duplicate=True)
            if request.work in retired or previous is not None and now >= previous.expires_at:
                return RegistrationRefusal("work_retired")
            if previous is not None:
                return RegistrationRefusal("conflict")
            active = Counter(
                row.request.correlation_key for work, row in prior.items()
                if now < row.expires_at and work not in retired
            )
            if active.total() >= CAPACITY or active[request.correlation_key] >= _CORRELATION_CAPACITY:
                return RegistrationRefusal("capacity")
            row = _StoredRegistration(request, now, now + timedelta(seconds=request.ttl_seconds))
            store._append_row_unlocked(_ROW, row.data())
            return row.result(store.session_id, duplicate=False)

    def _fold(self) -> tuple[dict[WorkIdentity, _StoredRegistration], set[WorkIdentity]]:
        store = self._store
        rows = store._resident_rows
        prior: dict[WorkIdentity, _StoredRegistration] = {}
        terminal: dict[str, WorkIdentity] = {}
        retired: set[WorkIdentity] = set()
        # Physical order, not the active branch: a fork does not undo staging or ack.
        for ref in rows.rows:
            if ref.type == _ROW:
                row = validate_registration(store.session_id, rows.entry(ref).data)
                if row.request.work in prior:
                    raise ConversationIntegrityError("duplicate notification context registration")
                prior[row.request.work] = row
            elif ref.type == "notification":
                kind, task, child, display_only = ref.facts
                if display_only is not True:
                    if kind == "task_exited" and isinstance(task, str):
                        terminal[ref.id] = WorkIdentity("background_task", task)
                    elif kind == "agent_completion" and isinstance(child, str):
                        terminal[ref.id] = WorkIdentity("child_run", child)
            elif terminal and ref.type == "notification_ack":
                work = terminal.get(rows.entry(ref).data["notification_id"])
                if work is not None:
                    retired.add(work)
            elif isinstance(ref.facts, MessageFacts):
                retired.update(terminal[item] for item in ref.facts.agent_notification_ids if item in terminal)
        return prior, retired

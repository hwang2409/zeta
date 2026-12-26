"""Durable, session-local host context. Registration does not deliver input."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

from ....protocol import host_context
from ....protocol.types import Message, MessageRole, TextContent
from ....storage_format import (
    StorageFeature,
    StorageFormatError,
    feature_enabled,
    reject_unknown_keys,
)
from ...checkpoints import ConversationEntry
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
from .._delivery_fold import staged_notification_ids
from .._rows import MessageFacts

if TYPE_CHECKING:
    from .._store import ConversationStore

STAGED_CONTEXT = "zeta.notification_context_v1"
ASSOCIATED_EVENT = "notification_context_associated"
CLAIMED_EVENT = "notification_context_claimed"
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
    version: int = 1
    terminal_source: str | None = None

    def data(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "work": self.request.work.wire(),
            "correlation_key": self.request.correlation_key,
            "context": json.loads(self.request.canonical_context),
            "ttl_seconds": self.request.ttl_seconds,
            "registered_at": _stamp(self.registered_at),
            "expires_at": _stamp(self.expires_at),
            **({"terminal_source": self.source()} if self.version == 2 else {}),
        }

    def source(self) -> dict[str, str] | None:
        return None if self.terminal_source is None else {"notification_id": self.terminal_source}

    def result(self, session_id: str, *, duplicate: bool, terminal_association: bool) -> dict[str, object]:
        return {
            "accepted": True, "duplicate": duplicate, "session_id": session_id,
            "work": self.request.work.wire(), "correlation_key": self.request.correlation_key,
            "expires_at": _stamp(self.expires_at),
            **({"status": "registered"} if terminal_association and self.terminal_source is None else {}),
            **({"status": "terminal_associated", "source": self.source()}
               if terminal_association and self.terminal_source is not None else {}),
        }


def _stamp(value: datetime) -> str:
    return value.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _parse_stamp(value: object) -> datetime:
    if type(value) is not str or _STAMP.fullmatch(value) is None:
        raise ValueError("invalid registration timestamp")
    return datetime.fromisoformat(value)


def validate_registration(session_id: str, data: dict[str, Any]) -> _StoredRegistration:
    reject_unknown_keys(data, "notification_context_registered")
    version = data.get("version")
    if (type(version) is not int or version not in (1, 2) or "ttl_seconds" not in data
            or ("terminal_source" in data) != (version == 2)):
        raise ValueError("invalid registration version, source or TTL")
    source = data.get("terminal_source")
    if source is not None and (
        type(source) is not dict or set(source) != {"notification_id"}
        or type(source["notification_id"]) is not str or not source["notification_id"]
    ):
        raise ValueError("invalid terminal source")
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
    return _StoredRegistration(request, registered_at, expires_at, version, source and source["notification_id"])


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


@dataclass(frozen=True, slots=True)
class _RegistrationCommit:
    receipt: dict[str, object]
    owner_seq: int | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class _RegisterCommand(_StoreMutationCommand):
    request: _Registration
    terminal_association: bool = False
    publish: Callable[[dict[str, object], int], None] | None = None

    def apply(self, store: ConversationStore) -> _RegistrationCommit | RegistrationRefusal:
        return NotificationContextRegistry(store)._commit(self.request, self.terminal_association)

    def after_persisted(self, result: object) -> None:
        if self.publish is not None and isinstance(result, _RegistrationCommit) and result.owner_seq is not None:
            item = {key: result.receipt[key] for key in ("correlation_key", "work", "source")}
            self.publish({"items": [item]}, result.owner_seq)


class NotificationContextRegistry:
    """The root log owns canonical registration and physical consumption."""

    def __init__(self, store: ConversationStore) -> None:
        self._store = store

    async def register(
        self, params: dict[str, Any], *, terminal_association: bool = False,
        publish: Callable[[dict[str, object], int], None] | None = None,
    ) -> dict[str, object] | RegistrationRefusal:
        store = self._store
        request = _Registration.parse(store.session_id, params)
        if not await store._to_thread_store(lambda: _identity_exists(store, request.work)):
            return RegistrationRefusal("work_not_found")
        result = await store._commit_storage_command(_RegisterCommand(
            request=request, terminal_association=terminal_association, publish=publish,
        ))
        return result.receipt if isinstance(result, _RegistrationCommit) else result

    def _commit(self, request: _Registration, terminal_association: bool) -> _RegistrationCommit | RegistrationRefusal:
        store = self._store
        epoch = store._storage_lease.observed_epoch
        version = 2 if feature_enabled(epoch, StorageFeature.NOTIFICATION_CONTEXT_TERMINAL_ASSOCIATION) else 1
        if not feature_enabled(epoch, StorageFeature.NOTIFICATION_CONTEXT) or terminal_association and version < 2:
            raise StorageFormatError("notification context requires an advanced storage epoch")
        with store._append_lock():
            now = _now()
            fold = self._fold()
            prior = fold.canonical_by_work
            previous = prior.get(request.work)
            if previous is not None and previous[1].request == request:
                return _RegistrationCommit(previous[1].result(
                    store.session_id, duplicate=True, terminal_association=terminal_association,
                ))
            if not terminal_association and (
                request.work in fold.delivered_work or previous is not None and now >= previous[1].expires_at
            ):
                return RegistrationRefusal("work_retired")
            if previous is not None:
                return RegistrationRefusal("conflict")
            source = None
            if terminal_association:
                source = fold.select_source(request.work, (ref.id for ref in store.branch_refs()))
            if source is None:
                active = Counter(
                    row.request.correlation_key for row_id, row in prior.values()
                    if now < row.expires_at and row_id not in fold.consumed_by_registration
                )
                if active.total() >= CAPACITY or active[request.correlation_key] >= _CORRELATION_CAPACITY:
                    return RegistrationRefusal("capacity")
            row = _StoredRegistration(request, now, now + timedelta(seconds=request.ttl_seconds), version, source)
            entry = store._append_row_unlocked(_ROW, row.data())
            return _RegistrationCommit(
                row.result(store.session_id, duplicate=False, terminal_association=terminal_association),
                entry.seq if source is not None else None,
            )

    def _fold(self):
        from .fold import AssociationFold

        rows = self._store._resident_rows
        fold = AssociationFold(self._store.session_id)
        for ref in rows.rows:
            if ref.type == "notification":
                fold.record_notification(ref.id, ref.parent_id, _eligible_work(*ref.facts))
            elif ref.type in {_ROW, "notification_ack"} or (
                isinstance(ref.facts, MessageFacts) and ref.facts.agent_notification_ids
            ):
                fold.feed(ref.id, ref.parent_id, ref.type, rows.entry(ref).data)
            else:
                fold.parents[ref.id] = ref.parent_id
        return fold

    def validate_registration_entry(self, entry: ConversationEntry) -> None:
        self._fold().feed(entry.id, entry.parent_id, entry.type, entry.data)

    def stage_exact(self, pending: Sequence[ConversationEntry]) -> _StageContext:
        """Snapshot eligible registrations under the exact stage append lock."""
        if not feature_enabled(self._store._storage_lease.observed_epoch, StorageFeature.STAGED_NOTIFICATION_CONTEXT):
            return _StageContext({})
        works = {work for entry in pending if (work := _entry_work(entry)) is not None}
        if not works:
            return _StageContext({})
        fold = self._fold()
        now = _now()
        return _StageContext({
            work: ref for work, ref in fold.canonical_by_work.items()
            if work in works and ref[0] not in fold.consumed_by_registration and now < ref[1].expires_at
        })

    def validate_staged(self, entry: ConversationEntry, message: Message) -> None:
        """Check a claim against the physical prefix, even on abandoned branches."""
        matches = validate_matches(self._store.session_id, message.metadata[STAGED_CONTEXT])
        if message.role is not MessageRole.SYSTEM or message.metadata.get("zeta_event") != "agent_notifications":
            raise ValueError("notification context is not on a staged notification")
        if len(message.content) != 1 or not isinstance(message.content[0], TextContent):
            raise ValueError("invalid staged notification text")
        fold = self._fold()
        referenced = {}
        for match in matches:
            work = WorkIdentity.parse(self._store.session_id, match["work"])
            if work in referenced or work not in fold.canonical_by_work:
                raise ValueError("notification context registration unavailable")
            referenced[work] = fold.canonical_by_work[work]
        fold.feed(entry.id, entry.parent_id, entry.type, entry.data)
        notifications = self._linked_notifications(entry, message)
        expected, frame = _StageContext(referenced).projection(notifications)
        if matches != expected or not message.content[0].text.startswith(frame + "[zeta] background update: "):
            raise ValueError("notification context does not match staged delivery")

    def _linked_notifications(self, entry: ConversationEntry, message: Message) -> list[ConversationEntry]:
        rows = self._store._resident_rows
        ids = staged_notification_ids(message.metadata)
        receipt = message.metadata.get("zeta.step_delivery")
        raw_ids = receipt.get("notification_ids") if isinstance(receipt, dict) else None
        if not ids or raw_ids != list(ids):
            raise ValueError("invalid notification selection")
        pending = set(ids)
        entries = {}
        cursor = entry.parent_id
        while cursor is not None and pending:
            ref = rows.row_by_id(cursor)
            if ref is None:
                break
            if ref.type == "notification_ack" and rows.entry(ref).data["notification_id"] in pending:
                raise ValueError("staged notification was already acknowledged")
            if cursor in pending:
                if ref.type != "notification" or ref.facts[-1] is True:
                    raise ValueError("invalid staged notification link")
                pending.remove(cursor)
                entries[cursor] = rows.entry(ref)
            cursor = ref.parent_id
        if pending:
            raise ValueError("staged notification is not on the source branch")
        return [entries[item] for item in ids]


def validate_matches(session_id: str, value: object) -> list[dict[str, Any]]:
    if type(value) is not dict:
        raise ValueError("invalid notification context metadata")
    reject_unknown_keys(value, "zeta.notification_context_v1")
    matches = value.get("matches")
    if (
        type(value.get("version")) is not int or value["version"] != 1
        or type(matches) is not list or not 1 <= len(matches) <= CAPACITY
    ):
        raise ValueError("invalid notification context version or matches")
    for match in matches:
        if type(match) is not dict:
            raise ValueError("invalid notification context match")
        reject_unknown_keys(match, "notification_context_match")
        WorkIdentity.parse(session_id, match.get("work"))
        ids = match.get("notification_ids")
        if (
            type(match.get("registration_row_id")) is not str or not match["registration_row_id"]
            or type(match.get("correlation_key")) is not str or not match["correlation_key"]
            or type(ids) is not list or not ids or any(type(item) is not str or not item for item in ids)
        ):
            raise ValueError("invalid notification context linkage")
    return matches


def _eligible_work(kind: object, task: object, child: object, display_only: object) -> WorkIdentity | None:
    if display_only is not True:
        if kind == "task_exited" and isinstance(task, str):
            return WorkIdentity("background_task", task)
        if kind == "agent_completion" and isinstance(child, str):
            return WorkIdentity("child_run", child)
    return None


def _entry_work(entry: ConversationEntry) -> WorkIdentity | None:
    data = entry.data
    return _eligible_work(data.get("kind"), data.get("task_id"), data.get("child_instance_id"), data.get("display_only"))


@dataclass(frozen=True, slots=True)
class _StageContext:
    active: dict[WorkIdentity, tuple[str, _StoredRegistration]]

    def projection(self, entries: Sequence[ConversationEntry]) -> tuple[list[dict[str, Any]], str]:
        selected: dict[WorkIdentity, list[str]] = {}
        for entry in entries:
            work = _entry_work(entry)
            if work is not None and work in self.active:
                selected.setdefault(work, []).append(entry.id)
        matches, items = [], []
        for work, ids in selected.items():
            row_id, row = self.active[work]
            key = row.request.correlation_key
            matches.append({"registration_row_id": row_id, "work": work.wire(), "correlation_key": key, "notification_ids": ids})
            items.append({"correlation_key": key, "context": json.loads(row.request.canonical_context)})
        return matches, host_context.frame_notifications(items) if items else ""

    def enrich(self, entries: Sequence[ConversationEntry], message: Message) -> Message:
        matches, frame = self.projection(entries)
        if not matches:
            return message
        return replace(
            message, content=[TextContent(frame + message.content[0].text)],
            metadata={**message.metadata, STAGED_CONTEXT: {"version": 1, "matches": matches}},
        )


def association_event(message: Message) -> dict[str, Any] | None:
    """Project the committed stage's public source-bearing items."""
    value = message.metadata.get(STAGED_CONTEXT)
    if value is None:
        return None
    return {"items": [
        {"correlation_key": match["correlation_key"], "work": dict(match["work"]),
         "source": {"notification_id": match["notification_ids"][0]}}
        for match in value["matches"]
    ]}


def claim_projection(association: dict[str, Any]) -> dict[str, Any]:
    return {"items": [
        {"correlation_key": item["correlation_key"], "work": item["work"]}
        for item in association["items"]
    ]}


def claimed_event(message: Message) -> dict[str, Any] | None:
    """Project only public identity from a validated, committed message."""
    value = message.metadata.get(STAGED_CONTEXT)
    if value is None:
        return None
    return {"items": [
        {"correlation_key": match["correlation_key"], "work": dict(match["work"])}
        for match in value["matches"]
    ]}

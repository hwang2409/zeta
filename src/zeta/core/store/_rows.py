"""Resident row index and compact row facts."""

from __future__ import annotations

import hashlib
import json
import os
import re
import weakref
from bisect import bisect_left, bisect_right
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from operator import attrgetter
from pathlib import Path
from typing import Any

from ...agent.receipt import encode_json
from ...protocol.types import Message, is_passive_harness_message
from ...protocol.usage import provider_input_tokens
from ..checkpoints import (
    ConversationEntry,
    ConversationIntegrityError,
    load_session_json,
)
from ..session_files import open_session_file
from ._client_delivery import (
    CLIENT_DELIVERY_METADATA,
    CLIENT_DELIVERY_PAYLOAD_DIGEST_METADATA,
    without_client_delivery_marker,
)
from ._delivery_fold import staged_notification_ids
from .eviction_view import MAX_VIEW_BASE_DEPTH, drop_resolved_view

_REGISTRATION_ROW = "notification_context_registered"
_SENT_STATUS_EVENT = "project_inbox_sent_status"
_MESSAGE_ID = re.compile(r"[0-9a-f]{32}\Z")


@dataclass(frozen=True, slots=True)
class ContextCalibrationRecord:
    ratio: float | None = None
    estimate: int | None = None
    actual: int | None = None


@dataclass(frozen=True, slots=True)
class MessageFacts:
    calibration: ContextCalibrationRecord | None
    receipts: tuple[tuple[str, str], ...]
    approval_request_ids: tuple[str, ...]
    context_exception: bool
    is_user: bool
    is_user_forkpoint: bool
    message_preview: str | None
    projection_digest: str
    identity_digest: str
    agent_notification_ids: tuple[str, ...] = ()
    inbox_done_calls: tuple[str, ...] = ()
    inbox_done_result: tuple[str, str, str] | None = None


@dataclass(frozen=True, slots=True)
class TranscriptRows:
    path: Path
    refs: tuple[RowRef, ...]
    source_identity: tuple[int, int]

    def read(self) -> tuple[ConversationEntry, ...]:
        fd = os.open(self.path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        try:
            stat = os.fstat(fd)
            if (stat.st_dev, stat.st_ino) != self.source_identity:
                from ._history_index import StaleHistorySnapshot

                raise StaleHistorySnapshot("conversation row source changed")
            entries = []
            for ref in self.refs:
                raw = os.pread(fd, ref.length, ref.offset)
                if len(raw) != ref.length:
                    from ._history_index import StaleHistorySnapshot

                    raise StaleHistorySnapshot("conversation row offset is stale")
                entry = ConversationEntry.from_dict(load_session_json(raw))
                if entry.seq != ref.seq or entry.id != ref.id:
                    from ._history_index import StaleHistorySnapshot

                    raise StaleHistorySnapshot("conversation row identity is stale")
                entries.append(entry)
            return tuple(entries)
        finally:
            os.close(fd)


@dataclass(frozen=True, slots=True)
class NotificationHistorySnapshot:
    """The rows one fresh eviction may rebuild notification receipts from.

    A staged receipt joins raw rows on its own branch, except a fleet send: that
    raw row is root-owned and may sit on any branch, and its receipt counts only
    on the lineage that delivered it (``settled_fleet``).
    """

    branch: TranscriptRows
    fleet_ids: frozenset[str]
    settled_fleet: Mapping[str, RowRef]


@dataclass(frozen=True, slots=True)
class RowRef:
    seq: int
    id: str
    parent_id: str | None
    lane: str
    type: str
    offset: int = 0
    length: int = 0
    facts: object | None = None
    marker_facts_verified: bool = False


def sent_message_receipts(entry: ConversationEntry) -> tuple[tuple[str, str], ...]:
    if entry.type != "message":
        return ()
    raw = entry.data.get("message")
    if not isinstance(raw, dict) or not is_passive_harness_message(raw):
        return ()
    try:
        message = Message.from_dict(raw)
    except (KeyError, TypeError, ValueError):
        return ()
    if message.metadata.get("zeta_event") != _SENT_STATUS_EVENT:
        return ()
    statuses = message.metadata.get("sent_statuses")
    if not isinstance(statuses, list):
        return ()
    return tuple(
        (message_id, status)
        for item in statuses
        if isinstance(item, dict)
        for message_id, status in [(item.get("message_id"), item.get("status"))]
        if isinstance(message_id, str)
        and _MESSAGE_ID.fullmatch(message_id)
        and status in {"claimed", "done"}
    )


def context_calibration_record(entry: ConversationEntry) -> ContextCalibrationRecord | None:
    if entry.type != "message":
        return None
    metadata = entry.data.get("message", {}).get("metadata", {})
    if not isinstance(metadata, Mapping):
        return None
    persisted = metadata.get("context_calibration_ratio")
    estimate = metadata.get("context_estimate_tokens")
    if type(estimate) is not int:
        estimate = None
    if type(persisted) in {int, float}:
        return ContextCalibrationRecord(ratio=float(persisted), estimate=estimate)
    usage = metadata.get("provider_usage")
    if not isinstance(usage, Mapping) or estimate is None:
        return None
    actual = provider_input_tokens(usage)
    return (
        ContextCalibrationRecord(estimate=estimate, actual=actual)
        if actual is not None
        else None
    )


class StartupFactsMixin:
    def sent_message_receipts(self) -> tuple[tuple[str, str], ...]:
        return tuple(self._sent_message_receipts)

    def context_calibration_records(self) -> tuple[ContextCalibrationRecord, ...]:
        records: list[ContextCalibrationRecord] = []
        for ref in self._resident_rows.branch_refs():
            facts = ref.facts
            if isinstance(facts, MessageFacts) and facts.calibration is not None:
                records.append(facts.calibration)
        return tuple(records)

    def current_request_estimate(self) -> int | None:
        """Return the context size shown to the user, in whole-request units
        (tool schemas included): the newest stored request estimate minus what
        each newer compaction marker saved. A newer marker without its own
        accounting (a model summary) hides every older request: the newest
        newer eviction's own after-count is then the only number, else None.
        With no stored request, that after-count is also the only number."""
        saved = 0
        newest_after: int | None = None
        for ref in reversed(self._resident_rows.branch_refs()):
            if ref.type == "compaction":
                marker = self._resident_rows.entry(ref)
                marker_saved = compaction_tokens_saved(marker)
                if marker_saved is None:
                    return newest_after
                if newest_after is None:
                    newest_after = marker.data["telemetry"]["tokens_after"]
                saved += marker_saved
                continue
            facts = ref.facts
            if (
                isinstance(facts, MessageFacts)
                and facts.calibration is not None
                and facts.calibration.estimate is not None
            ):
                return max(0, facts.calibration.estimate - saved)
        return newest_after


def compaction_tokens_saved(marker: ConversationEntry) -> int | None:
    """Return the tokens one eviction marker saved, from its own accounting.

    A marker that made the context larger saved 0. A marker without the
    accounting (a model summary) returns None.
    """
    telemetry = marker.data.get("telemetry") or {}
    before, after = telemetry.get("tokens_before"), telemetry.get("tokens_after")
    if type(before) is not int or type(after) is not int:
        return None
    return max(0, before - after)


def _message_identity_digest(message: Mapping[str, object]) -> str:
    return hashlib.sha256(encode_json(message)).hexdigest()


def _message_projection_digest(message: Mapping[str, object]) -> str:
    return hashlib.sha256(encode_json(_delivery_projection(message))).hexdigest()


def _delivery_projection(message: Mapping[str, object]) -> Mapping[str, object]:
    """Return `message` itself when it has no client-delivery marker."""
    metadata = message.get("metadata", {})
    projection: Mapping[str, object] = message
    if isinstance(metadata, Mapping) and CLIENT_DELIVERY_METADATA in metadata:
        projection = dict(message)
        projection_metadata = dict(metadata)
        del projection_metadata[CLIENT_DELIVERY_METADATA]
        projection_metadata.pop(CLIENT_DELIVERY_PAYLOAD_DIGEST_METADATA, None)
        if projection_metadata:
            projection["metadata"] = projection_metadata
        else:
            projection.pop("metadata", None)
    return projection


def _message_facts(
    entry: ConversationEntry, message_json: bytes | None = None
) -> MessageFacts:
    """``message_json``, when given, is ``encode_json`` of the message already."""
    message = entry.data["message"]
    identity_digest = hashlib.sha256(
        encode_json(message) if message_json is None else message_json
    ).hexdigest()
    projection = _delivery_projection(message)
    # Most messages carry no delivery marker: one encode serves both digests.
    projection_digest = (
        identity_digest
        if projection is message
        else hashlib.sha256(encode_json(projection)).hexdigest()
    )
    is_user = message["role"] == "user"
    text = " ".join(
        block["text"].strip()
        for block in message["content"]
        if block["type"] == "text" and block["text"].strip()
    )
    metadata = message.get("metadata", {})
    context_exception = isinstance(metadata, Mapping) and bool(
        metadata.get("turn_failed")
        or metadata.get("zeta.pending_prompt_id")
        or metadata.get("zeta.step_delivery")
    )
    inbox_done_calls = tuple(
        call["id"] for block in message["content"]
        if block["type"] == "tool_use"
        and (call := block["tool_call"])["name"] == "inbox"
        and call["arguments"].get("action") == "done"
    )
    result = message.get("tool_result") or {}
    structured = result.get("structured_content")
    done = structured.get("message") if isinstance(structured, Mapping) else None
    inbox_done_result = (
        (result["tool_call_id"], done["to_project"], done["id"])
        if isinstance(done, Mapping) and not result.get("is_error")
        and all(isinstance(done.get(key), str) and done[key] for key in ("to_project", "id", "done_at"))
        else None
    )
    return MessageFacts(
        context_calibration_record(entry),
        sent_message_receipts(entry),
        tuple(request["request_id"] for request in entry.data.get("approval_requests", ())),
        context_exception,
        is_user,
        is_user and not is_passive_harness_message(message),
        " ".join(text.split())[:80] if text else None,
        projection_digest,
        identity_digest,
        staged_notification_ids(metadata)
        if isinstance(metadata, Mapping) and metadata.get("zeta_event") == "agent_notifications"
        else (),
        inbox_done_calls,
        inbox_done_result,
    )


def row_facts(
    entry: ConversationEntry, message_json: bytes | None = None
) -> object | None:
    if entry.type == "message":
        return _message_facts(entry, message_json)
    if entry.type == "compaction":
        data = entry.data
        replaces = data.get("replaces")
        facts = (
            data.get("source_seq_start"),
            data.get("source_seq_end"),
            tuple(replaces) if isinstance(replaces, list) else replaces,
            data.get("kind"),
        )
        # Only a delta marker has a fifth fact, so older sidecars keep four.
        return (*facts, data["view_base"]) if "view_base" in data else facts
    if entry.type == "checkpoint":
        return (
            entry.data.get("label"),
            entry.data.get("created_at"),
            entry.data.get("todo_dismissed", False),
        )
    if entry.type == "warning":
        return (entry.data.get("kind"),)
    if entry.type == "child_run_started":
        return (entry.data["run_id"],)
    if entry.type == "notification":
        data = entry.data
        return tuple(data.get(key) for key in ("kind", "task_id", "child_instance_id", "display_only"))
    return None


def decode_row_facts(raw: str | bytes) -> object:
    stored = load_session_json(raw.encode() if isinstance(raw, str) else raw)
    if isinstance(stored, list):
        return tuple(
            tuple(value) if isinstance(value, list) else value for value in stored
        )
    if not isinstance(stored, dict):
        raise ConversationIntegrityError("warm row facts are malformed")
    kind = stored.get("kind")
    value = stored.get("value")
    if kind == "NoneType":
        return None
    if kind == "tuple" and isinstance(value, list):
        return tuple(value)
    if kind == "MessageFacts" and isinstance(value, dict):
        calibration = value.get("calibration")
        projection_digest = value.get("projection_digest")
        identity_digest = value.get("identity_digest")
        if not isinstance(projection_digest, str):
            raise ConversationIntegrityError("warm message facts lack projection digest")
        if not isinstance(identity_digest, str):
            raise ConversationIntegrityError("warm message facts lack identity digest")
        return MessageFacts(
            calibration=(
                ContextCalibrationRecord(**calibration)
                if isinstance(calibration, dict)
                else None
            ),
            receipts=tuple(tuple(item) for item in value.get("receipts", ())),
            approval_request_ids=tuple(value.get("approval_request_ids", ())),
            context_exception=bool(value.get("context_exception")),
            is_user=bool(value.get("is_user")),
            is_user_forkpoint=bool(value.get("is_user_forkpoint")),
            message_preview=value.get("message_preview"),
            projection_digest=projection_digest,
            identity_digest=identity_digest,
            agent_notification_ids=tuple(value.get("agent_notification_ids", ())),
            inbox_done_calls=tuple(value.get("inbox_done_calls", ())),
            inbox_done_result=tuple(done) if (done := value.get("inbox_done_result")) is not None else None,
        )
    raise ConversationIntegrityError(f"unsupported warm row facts: {kind}")


@dataclass(frozen=True, slots=True)
class NotificationEvidence:
    notification_id: str
    seq: int
    kind: str
    child_instance_id: str

    @classmethod
    def from_ref(cls, ref: RowRef) -> NotificationEvidence | None:
        if ref.type != "notification" or not isinstance(ref.facts, tuple):
            return None
        kind, _, handle, _ = ref.facts
        if isinstance(handle, str) and handle:
            return cls(ref.id, ref.seq, kind or "agent_completion", handle)
        return None


def store_generation_reader(store: Any) -> Callable[[], int]:
    """Read ``store._reset_generation`` without a strong reference to the store.

    The store owns its resident rows, so a closure over the store would make
    every store a reference cycle that only a full collection frees. Rows of a
    store that is gone read a generation no source has, so they count as stale.
    """

    ref = weakref.ref(store)

    def read() -> int:
        owner = ref()
        return -1 if owner is None else owner._reset_generation

    return read


class ResidentRows:
    """One owner for the row skeleton and its bounded resident payload set."""

    _BULK_TYPES = frozenset({"message", "compaction", "notification"})
    _RECENT_WINDOW = 64

    def __init__(self, entries: Iterable[ConversationEntry] = ()) -> None:
        self.rows: list[RowRef] = []
        # Registration rows among the physical refs, active branch or not.
        # Every ref list owner (append, truncate_to, warm, clone) keeps it.
        self._registration_count = 0
        self._rows_by_id: dict[str, RowRef] = {}
        self._branch_refs: list[RowRef] = []
        self._unresolved_notices: dict[str, NotificationEvidence] = {}
        self._context_refs: list[RowRef] = []
        self._context_required: set[int] = set()
        self._context_source_seqs: set[int] = set()
        self._coverage_end = 0
        self.payloads: dict[int, ConversationEntry] = {}
        # Raw rows a full load decoded for the history-index rebuild that
        # follows it; each is read once, then the store drops the rest.
        self._decoded: dict[int, dict[str, object]] = {}
        self._payload_sizes: dict[int, int] = {}
        self._pinned: set[int] = set()
        self._payload_lru: OrderedDict[int, int] = OrderedDict()
        self._payload_lru_bytes = 0
        self.payload_cache_bytes = int(
            os.environ.get("ZETA_STORE_PAYLOAD_CACHE_BYTES", "0")
        )
        self.resident_payload_bytes = 0
        self._source_dir_fd: int | None = None
        self._source_identity: tuple[int, int] | None = None
        self._source_generation = 0
        self._generation_reader: Callable[[], int] | None = None
        self.extend(entries)
        self._rebuild_branch()
        self._rebalance_resident()

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ResidentRows):
            return False
        semantic = lambda ref: (
            ref.seq,
            ref.id,
            ref.parent_id,
            ref.lane,
            ref.type,
            ref.length,
            ref.facts,
        )
        return (
            tuple(map(semantic, self.rows)),
            tuple(map(semantic, self._branch_refs)),
        ) == (
            tuple(map(semantic, other.rows)),
            tuple(map(semantic, other._branch_refs)),
        )

    def bind_source(
        self,
        directory_fd: int,
        identity: tuple[int, int, int] | None = None,
        generation: int = 0,
        generation_reader: Callable[[], int] | None = None,
    ) -> None:
        self._source_dir_fd = directory_fd
        self._source_identity = None if identity is None else identity[:2]
        self._source_generation = generation
        self._generation_reader = generation_reader

    def append(
        self,
        entry: ConversationEntry,
        *,
        offset: int = 0,
        length: int = 0,
    ) -> None:
        previous, row = self._append_row(entry, offset=offset, length=length)
        linear = (previous is None and row.parent_id is None) or (
            previous is not None and row.parent_id == previous.id
        )
        if linear:
            self._branch_refs.append(row)
            self._index_notification(row)
        else:
            self._rebuild_branch()
        if row.type in {"message", "compaction"}:
            self._context_source_seqs.add(row.seq)
        if row.type == "compaction" or not linear:
            self._rebalance_resident()
        else:
            # A linear non-marker row keeps every marker and its coverage, so only
            # the new row and the row leaving the recent window change state.
            self._context_refs.append(row)
            self._pinned.add(row.seq)
            self._remove_lru(row.seq)
            if len(self.rows) > self._RECENT_WINDOW:
                self._leave_recent_window(self.rows[-self._RECENT_WINDOW - 1])
            self._trim_payload_cache()

    def append_loaded(
        self, entry: ConversationEntry, *, offset: int, length: int,
        message_json: bytes | None, decoded: dict[str, object] | None = None,
    ) -> None:
        self._append_row(
            entry, offset=offset, length=length, message_json=message_json
        )
        if decoded is not None:
            self._decoded[entry.seq] = decoded
        self._trim_payload_cache()

    def drop_decoded(self) -> None:
        self._decoded = {}

    def _append_row(
        self, entry: ConversationEntry, *, offset: int, length: int,
        message_json: bytes | None = None,
    ) -> tuple[RowRef | None, RowRef]:
        previous = self.rows[-1] if self.rows else None
        size = length or len(encode_json(entry.to_dict())) + 1
        row = RowRef(
            entry.seq,
            entry.id,
            entry.parent_id,
            entry.lane,
            entry.type,
            offset,
            size,
            row_facts(entry, message_json),
            # These facts come directly from the in-process payload, not a sidecar.
            marker_facts_verified=entry.type == "compaction",
        )
        self.rows.append(row)
        if row.type == _REGISTRATION_ROW:
            self._registration_count += 1
        self._rows_by_id[row.id] = row
        self._store_payload(row, entry)
        return previous, row

    def extend(
        self,
        entries: Iterable[ConversationEntry],
        *,
        start_offset: int | None = None,
    ) -> None:
        offset = start_offset
        for entry in entries:
            length = len(encode_json(entry.to_dict())) + 1
            self.append(
                entry,
                offset=0 if offset is None else offset,
                length=length,
            )
            if offset is not None:
                offset += length

    def truncate_to(self, length: int) -> None:
        removed = self.rows[length:]
        del self.rows[length:]
        for row in removed:
            if row.type == _REGISTRATION_ROW:
                self._registration_count -= 1
            self._drop_payload(row.seq)
        self._rows_by_id = {row.id: row for row in self.rows}
        self._rebuild_branch()
        self._rebalance_resident()

    @classmethod
    def prepared(cls, entries: Iterable[ConversationEntry]) -> ResidentRows:
        return cls(entries)

    @classmethod
    def warm(
        cls,
        raw_rows: Sequence[tuple[object, ...]],
        payload_entries: Sequence[ConversationEntry],
    ) -> ResidentRows:
        # The only source is HistoryIndex.warm_snapshot, which projects compaction
        # facts from payloads it checked against the log's prefix digest.
        rows = cls()
        for raw in raw_rows:
            seq, entry_id, parent_id, lane, entry_type, offset, length, facts = raw
            rows.rows.append(
                RowRef(
                    seq=int(seq),
                    id=str(entry_id),
                    parent_id=None if parent_id is None else str(parent_id),
                    lane=str(lane),
                    type=str(entry_type),
                    offset=int(offset),
                    length=int(length),
                    facts=decode_row_facts(facts),
                    marker_facts_verified=entry_type == "compaction",
                )
            )
        # The snapshot carries every physical row (count and prefix digest
        # checked against the log stat), so its types count like an ingest.
        rows._registration_count = sum(row.type == _REGISTRATION_ROW for row in rows.rows)
        rows._rows_by_id = {row.id: row for row in rows.rows}
        rows._rebuild_branch()
        for entry in payload_entries:
            ref = rows._rows_by_id[entry.id]
            rows._store_payload(ref, entry)
        rows._rebalance_resident()
        return rows

    def clone(self) -> ResidentRows:
        rows = type(self).__new__(type(self))
        rows.rows = list(self.rows)
        rows._registration_count = self._registration_count
        rows._rows_by_id = dict(self._rows_by_id)
        rows._branch_refs = list(self._branch_refs)
        rows._unresolved_notices = dict(self._unresolved_notices)
        rows._context_refs = list(self._context_refs)
        rows._context_source_seqs = set(self._context_source_seqs)
        rows._coverage_end = self._coverage_end
        rows.payloads = dict(self.payloads)
        rows._decoded = {}
        rows._payload_sizes = dict(self._payload_sizes)
        rows._pinned = set(self._pinned)
        rows._payload_lru = OrderedDict(self._payload_lru)
        rows._payload_lru_bytes = self._payload_lru_bytes
        rows.payload_cache_bytes = self.payload_cache_bytes
        rows.resident_payload_bytes = self.resident_payload_bytes
        rows._source_dir_fd = self._source_dir_fd
        rows._source_identity = self._source_identity
        rows._source_generation = self._source_generation
        rows._generation_reader = self._generation_reader
        return rows

    def replace(self, entries: Iterable[ConversationEntry]) -> None:
        prepared = type(self).prepared(entries)
        prepared.bind_source(
            self._source_dir_fd,
            None if self._source_identity is None else (*self._source_identity, 0),
            self._source_generation,
            self._generation_reader,
        ) if self._source_dir_fd is not None else None
        self.__dict__.update(prepared.__dict__)

    def _rebuild_branch(self) -> None:
        current = self.rows[-1] if self.rows else None
        branch: list[RowRef] = []
        seen: set[str] = set()
        while current is not None:
            if current.id in seen:
                raise ConversationIntegrityError(
                    f"conversation parent cycle at {current.id}"
                )
            seen.add(current.id)
            branch.append(current)
            current = self._rows_by_id.get(current.parent_id) if current.parent_id else None
        self._branch_refs = list(reversed(branch))
        self._unresolved_notices.clear()
        for ref in self._branch_refs:
            self._index_notification(ref)
        self._context_source_seqs = {
            ref.seq
            for ref in self._branch_refs
            if ref.type in {"message", "compaction"}
        }

    def _index_notification(self, ref: RowRef) -> None:
        if (evidence := NotificationEvidence.from_ref(ref)) is not None:
            if evidence.kind in {"child_hold", "child_stall"}:
                self._unresolved_notices[evidence.child_instance_id] = evidence
            else:
                self._unresolved_notices.pop(evidence.child_instance_id, None)

    def unresolved_notices(self) -> tuple[NotificationEvidence, ...]:
        return tuple(self._unresolved_notices.values())

    def branch_refs(self) -> tuple[RowRef, ...]:
        return tuple(self._branch_refs)

    def branch_tip_id(self) -> str | None:
        return self._branch_refs[-1].id if self._branch_refs else None

    def recall_range_refs(self, seq_start: int, seq_end: int) -> tuple[RowRef, ...] | None:
        """Select without reading payloads; None requires a full-scan recall."""
        refs = self.branch_refs()
        seq = attrgetter("seq")
        start = bisect_left(refs, seq_start, key=seq)
        end = bisect_right(refs, seq_end, lo=start, key=seq)
        window = refs[start:end]
        if not self._valid_recall_window(refs, start, end, seq_start, seq_end):
            return None
        markers = tuple(ref for ref in window if ref.type == "compaction")
        if any(not ref.marker_facts_verified for ref in markers):
            return None
        summaries = {ref.seq for ref in markers if self._compaction_values(ref)[3] != "evict"}
        ranges = self._live_marker_ranges(refs) if summaries else ()
        if ranges is None:
            return None
        return tuple(
            ref for ref in window
            if ref.type == "message"
            or (ref.seq in summaries and any(lo <= ref.seq <= hi for lo, hi in ranges))
        )

    def _valid_recall_window(
        self, refs: Sequence[RowRef], start: int, end: int, lo: int, hi: int,
    ) -> bool:
        # Check the whole window, including omitted row types, plus its neighbors.
        # Parent links prove bisect did not skip rows at either cut (even for an empty slice).
        before = refs[start - 1] if start else None
        after = refs[end] if end < len(refs) else None
        if (before is not None and before.seq >= lo) or (after is not None and after.seq <= hi):
            return False
        parent = before.id if before is not None else None
        prev_seq = lo - 1
        for i in range(start, end):
            ref = refs[i]
            if not prev_seq < ref.seq <= hi or ref.parent_id != parent:
                return False
            if ref.type in {"message", "compaction"} and not self._active_source_ref(ref):
                return False
            prev_seq, parent = ref.seq, ref.id
        if after is not None:
            return after.parent_id == parent
        return parent == (self.rows[-1].id if self.rows else None)

    def _active_source_ref(self, ref: RowRef) -> bool:
        return ref.seq in self._context_source_seqs and self._rows_by_id.get(ref.id) is ref

    def _live_marker_ranges(self, refs: Sequence[RowRef]) -> list[tuple[int, int]] | None:
        # Even a superseded marker contributes its replacement ids; only live
        # markers contribute coverage. Either may be outside the recall window.
        markers = []
        parent = None
        for ref in refs:
            if ref.parent_id != parent:
                return None
            parent = ref.id
            if ref.type == "compaction":
                if not ref.marker_facts_verified or not self._active_source_ref(ref):
                    return None
                markers.append((ref.id, self._compaction_values(ref)))
        if parent != (self.rows[-1].id if self.rows else None):
            return None
        replaced = {
            marker_id
            for _, (_, _, replaces, _, _) in markers
            if isinstance(replaces, tuple)
            for marker_id in replaces
        }
        return [
            (lo, hi)
            for marker_id, (lo, hi, _, _, _) in markers
            if marker_id not in replaced and type(lo) is int and type(hi) is int
        ]

    def branch_length(self) -> int:
        return len(self._branch_refs)

    def notification_branch_snapshot(
        self, path: Path, fleet_ids: frozenset[str], settled_fleet_ids: Iterable[str],
    ) -> NotificationHistorySnapshot:
        identity = self._source_identity
        if identity is None and self._branch_refs:
            raise ConversationIntegrityError("notification snapshot lacks transcript identity")
        return NotificationHistorySnapshot(
            TranscriptRows(path, tuple(self._branch_refs), identity or (0, 0)),
            fleet_ids,
            {row_id: self._rows_by_id[row_id] for row_id in settled_fleet_ids},
        )

    def resident_refs(self) -> tuple[RowRef, ...]:
        return tuple(self.rows)

    def last_message_ref(self) -> RowRef | None:
        return next(
            (ref for ref in reversed(self._branch_refs) if ref.type == "message"),
            None,
        )

    def row_by_id(self, entry_id: str) -> RowRef | None:
        return self._rows_by_id.get(entry_id)

    def context_refs(self) -> tuple[RowRef, ...]:
        return tuple(self._context_refs)

    def context_source_seqs(self) -> set[int]:
        return self._context_source_seqs

    @staticmethod
    def _compaction_values(ref: RowRef) -> tuple[object, object, object, object, object]:
        """(start, end, replaces, kind, view_base) of a compaction row."""
        facts = ref.facts
        if not isinstance(facts, tuple) or len(facts) not in (4, 5):
            return (None,) * 5
        return facts if len(facts) == 5 else (*facts, None)

    def pinned_source_seq(self, marker: ConversationEntry) -> int | None:
        # Covered message payloads may not be resident when projecting a marker.
        pinned = marker.data.get("pinned_message")
        if not isinstance(pinned, dict):
            return None
        try:
            projection = without_client_delivery_marker(Message.from_dict(pinned))
        except (KeyError, TypeError, ValueError):
            return None
        stored_seq = projection.metadata.pop("source_seq", None)
        digest = _message_projection_digest(projection.to_dict())
        start, end = marker.data["source_seq_start"], marker.data["source_seq_end"]
        matches = (
            ref.seq
            for ref in self._branch_refs
            if start <= ref.seq <= end
            and isinstance(ref.facts, MessageFacts)
            and ref.facts.projection_digest == digest
        )
        return max(matches, key=lambda seq: (seq == stored_seq, seq), default=None)

    def _required_payloads(self) -> set[int]:
        required: set[int] = set()
        context_required = {ref.seq for ref in self.rows if self._keeps_context(ref)}

        markers = [ref for ref in self._branch_refs if ref.type == "compaction"]
        replaced = {
            marker_id
            for ref in markers
            for marker_id in (
                self._compaction_values(ref)[2]
                if isinstance(self._compaction_values(ref)[2], tuple)
                else ()
            )
        }
        live_markers = [ref for ref in markers if ref.id not in replaced]
        required.update(ref.seq for ref in live_markers)
        required.update(self._view_base_chains(live_markers))
        for marker_id in replaced:
            # A replaced marker keeps no resolved view; only live markers do.
            if (ref := self._rows_by_id.get(marker_id)) is not None and (
                payload := self.payloads.get(ref.seq)
            ) is not None:
                drop_resolved_view(payload)
        coverage_end = max(
            (
                value
                for ref in live_markers
                for value in [self._compaction_values(ref)[1]]
                if type(value) is int
            ),
            default=0,
        )
        self._coverage_end = coverage_end
        context_required.update(ref.seq for ref in self._branch_refs if ref.seq > coverage_end)
        recent = self.rows[-self._RECENT_WINDOW :]
        required.update(
            ref.seq
            for ref in recent
            if ref.type != "compaction" or ref in live_markers
        )
        self._context_required = context_required | required
        return required

    def _view_base_chains(self, live_markers: Sequence[RowRef]) -> set[int]:
        """Seqs of the delta base rows a live marker's view resolves through."""
        chain: set[int] = set()
        for ref in live_markers:
            base_id = self._compaction_values(ref)[4]
            for _ in range(MAX_VIEW_BASE_DEPTH):
                base = self._rows_by_id.get(base_id) if type(base_id) is str else None
                if base is None or base.type != "compaction":
                    break
                chain.add(base.seq)
                base_id = self._compaction_values(base)[4]
        return chain

    def _rebalance_resident(self) -> None:
        required = self._required_payloads()
        self._context_refs = [
            ref for ref in self._branch_refs if ref.seq in self._context_required
        ]
        self._pinned = required
        for seq in tuple(self._payload_lru):
            if seq in required:
                self._remove_lru(seq)
        for seq in tuple(self.payloads):
            if seq not in required and seq not in self._payload_lru:
                size = self._payload_sizes[seq]
                self._payload_lru[seq] = size
                self._payload_lru_bytes += size
        self._trim_payload_cache()

    def _keeps_context(self, ref: RowRef) -> bool:
        return ref.type not in self._BULK_TYPES or (
            isinstance(ref.facts, MessageFacts)
            and bool(ref.facts.approval_request_ids or ref.facts.context_exception)
        )

    def _leave_recent_window(self, ref: RowRef) -> None:
        """Apply what a full rebalance changes for one row leaving the window."""
        # A live marker stays pinned outside the window; a replaced one was never pinned.
        if ref.type == "compaction" or ref.seq not in self._pinned:
            return
        self._pinned.discard(ref.seq)
        if ref.seq in self.payloads:
            self._payload_lru[ref.seq] = self._payload_sizes[ref.seq]
            self._payload_lru_bytes += self._payload_sizes[ref.seq]
        if ref.seq > self._coverage_end or self._keeps_context(ref):
            return
        # Every later context row is in the window, so the row is near the end.
        refs = self._context_refs
        for index in range(len(refs) - 1, max(-1, len(refs) - self._RECENT_WINDOW - 2), -1):
            if refs[index] is ref:
                del refs[index]
                return

    def _remove_lru(self, seq: int) -> None:
        size = self._payload_lru.pop(seq, None)
        if size is not None:
            self._payload_lru_bytes -= size

    def _store_payload(self, ref: RowRef, entry: ConversationEntry) -> None:
        old_size = self._payload_sizes.get(ref.seq, 0)
        self.payloads[ref.seq] = entry
        self._payload_sizes[ref.seq] = ref.length
        self.resident_payload_bytes += ref.length - old_size
        self._remove_lru(ref.seq)
        if ref.seq not in self._pinned:
            self._payload_lru[ref.seq] = ref.length
            self._payload_lru_bytes += ref.length

    def _drop_payload(self, seq: int) -> None:
        if self.payloads.pop(seq, None) is not None:
            self.resident_payload_bytes -= self._payload_sizes.get(seq, 0)
        self._payload_sizes.pop(seq, None)
        self._remove_lru(seq)
        self._pinned.discard(seq)

    def _trim_payload_cache(self) -> None:
        limit = max(0, self.payload_cache_bytes)
        while self._payload_lru_bytes > limit and self._payload_lru:
            seq, size = self._payload_lru.popitem(last=False)
            self._payload_lru_bytes -= size
            if seq not in self._pinned:
                self._drop_payload(seq)

    def _open_source(self) -> int:
        if self._source_dir_fd is None:
            raise KeyError("row source is not bound")
        fd = open_session_file(self._source_dir_fd, "conversation.jsonl", os.O_RDONLY)
        info = os.fstat(fd)
        if self._source_identity is not None and (info.st_dev, info.st_ino) != self._source_identity:
            os.close(fd)
            from ._history_index import StaleHistorySnapshot
            raise StaleHistorySnapshot("conversation row source changed")
        if (
            self._generation_reader is not None
            and self._generation_reader() != self._source_generation
        ):
            os.close(fd)
            from ._history_index import StaleHistorySnapshot
            raise StaleHistorySnapshot("conversation row generation changed")
        return fd

    def _raw(self, fd: int, ref: RowRef) -> bytes:
        raw = os.pread(fd, ref.length, ref.offset)
        if len(raw) != ref.length:
            from ._history_index import StaleHistorySnapshot
            raise StaleHistorySnapshot("conversation row offset is stale")
        return raw

    def _decode(self, fd: int, ref: RowRef) -> ConversationEntry:
        value = load_session_json(self._raw(fd, ref))
        entry = ConversationEntry.from_dict(value)
        if entry.seq != ref.seq or entry.id != ref.id:
            from ._history_index import StaleHistorySnapshot
            raise StaleHistorySnapshot("conversation row identity is stale")
        return entry

    def entry(self, ref: RowRef) -> ConversationEntry:
        entry = self.payloads.get(ref.seq)
        if entry is None:
            fd = self._open_source()
            try:
                entry = self._decode(fd, ref)
            finally:
                os.close(fd)
            self._store_payload(ref, entry)
            self._trim_payload_cache()
        elif ref.seq in self._payload_lru:
            self._payload_lru.move_to_end(ref.seq)
        return entry

    def lazy_branch(
        self, tail: Sequence[ConversationEntry] = (), *, tail_validated: bool = False,
    ) -> _LazyBranch:
        """Pin physical rows and the unpublished tail without decoding the prefix."""
        registration_free = self._registration_count == 0 and (
            not tail or (tail_validated and not any(e.type == _REGISTRATION_ROW for e in tail))
        )
        return _LazyBranch(self, self.rows, len(self.rows), tail, registration_free)

    def stream_rows(
        self, refs: Iterable[RowRef], *, batch: int = 256
    ) -> Iterator[ConversationEntry]:
        if batch <= 0:
            raise ValueError("batch must be positive")
        generation = self._source_generation
        fd: int | None = None
        try:
            for ref in refs:
                entry = self.payloads.get(ref.seq)
                if entry is None:
                    fd = self._open_source() if fd is None else fd
                    entry = self._decode(fd, ref)
                yield entry
            if (
                self._generation_reader is not None
                and self._generation_reader() != generation
            ):
                from ._history_index import StaleHistorySnapshot
                raise StaleHistorySnapshot("conversation row generation changed")
        finally:
            if fd is not None:
                os.close(fd)

    def stream_validated_rows(
        self, refs: Iterable[RowRef]
    ) -> Iterator[object]:
        """Read rows whose payloads were already validated against these refs."""
        generation = self._source_generation
        fd: int | None = None
        try:
            for ref in refs:
                entry = self.payloads.get(ref.seq) or self._decoded.pop(ref.seq, None)
                if entry is None:
                    fd = self._open_source() if fd is None else fd
                    entry = json.loads(self._raw(fd, ref))
                    if (
                        entry.get("seq") != ref.seq
                        or entry.get("id") != ref.id
                        or entry.get("parent_id") != ref.parent_id
                        or entry.get("lane", "main") != ref.lane
                        or entry.get("type") != ref.type
                    ):
                        from ._history_index import StaleHistorySnapshot
                        raise StaleHistorySnapshot("conversation row offset is stale")
                yield entry
            if (
                self._generation_reader is not None
                and self._generation_reader() != generation
            ):
                from ._history_index import StaleHistorySnapshot
                raise StaleHistorySnapshot("conversation row generation changed")
        finally:
            if fd is not None:
                os.close(fd)

    def stream_loaded_entries(
        self, refs: Iterable[RowRef], fd: int
    ) -> Iterator[ConversationEntry]:
        """Read loaded rows from the descriptor that supplied their references."""
        for ref in refs:
            yield self.payloads.get(ref.seq) or self._decode(fd, ref)

    def stream_validated_entries(
        self, refs: Iterable[RowRef]
    ) -> Iterator[ConversationEntry]:
        """Read validated rows as entries without repeating payload validation."""
        for value in self.stream_validated_rows(refs):
            if isinstance(value, ConversationEntry):
                yield value
            else:
                yield ConversationEntry(
                    seq=value["seq"],
                    id=value["id"],
                    parent_id=value.get("parent_id"),
                    lane=value.get("lane", "main"),
                    type=value["type"],
                    data=value["data"],
                )


class _LazyBranch(Sequence[ConversationEntry]):
    def __init__(
        self,
        rows: ResidentRows,
        refs: list[RowRef],
        count: int,
        tail: Sequence[ConversationEntry],
        registration_free: bool,
    ) -> None:
        # ``count`` pins the branch as of creation: a catch-up that runs after
        # the append lock is released must not see rows appended since.
        self._rows, self._refs, self._count, self._tail = rows, refs, count, tail
        self._registration_free = registration_free

    def __len__(self) -> int:
        return self._count + len(self._tail)

    def proves_no_registrations(self) -> bool:
        return self._registration_free and len(self._refs) >= self._count

    def physical_ref(self, seq: int) -> RowRef | None:
        """Look up a pinned physical prefix row without decoding it or reading the tail."""
        if not 1 <= seq <= min(self._count, len(self._refs)):
            return None
        ref = self._refs[seq - 1]
        return ref if ref.seq == seq else None

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(len(self))[index]]
        if index < 0:
            index += len(self)
        if index < self._count:
            return self._rows.entry(self._refs[index])
        return self._tail[index - self._count]

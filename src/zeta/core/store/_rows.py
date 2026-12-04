"""Resident row index and compact row facts."""

from __future__ import annotations

import hashlib
import os
import re
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from zeta.protocol._fast_json import dumps_bytes as _json_dumps_bytes
from zeta.protocol._fast_json import loads as _json_loads

from ...agent.receipt import encode_json
from ...protocol.types import Message, is_passive_harness_message
from ..checkpoints import (
    ConversationEntry,
    ConversationIntegrityError,
    load_session_json,
)
from ._client_delivery import (
    CLIENT_DELIVERY_METADATA,
    CLIENT_DELIVERY_PAYLOAD_DIGEST_METADATA,
    without_client_delivery_marker,
)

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


@dataclass(frozen=True, slots=True)
class TranscriptRows:
    path: Path
    refs: tuple[RowRef, ...]
    source_identity: tuple[int, int]
    relative_offsets: bool

    def read(self) -> tuple[ConversationEntry, ...]:
        fd = os.open(self.path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        try:
            stat = os.fstat(fd)
            if (stat.st_dev, stat.st_ino) != self.source_identity:
                from ._history_index import StaleHistorySnapshot

                raise StaleHistorySnapshot("conversation row source changed")
            header_size = 0
            if self.relative_offsets:
                header = os.pread(fd, 4096, 0)
                header_size = header.find(b"\n") + 1
                if header_size <= 0:
                    from ._history_index import StaleHistorySnapshot

                    raise StaleHistorySnapshot("conversation header is incomplete")
            entries = []
            for ref in self.refs:
                raw = os.pread(fd, ref.length, ref.offset + header_size)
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
class RowRef:
    seq: int
    id: str
    parent_id: str | None
    lane: str
    type: str
    offset: int = 0
    length: int = 0
    facts: object | None = None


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
    if type(persisted) in {int, float}:
        return ContextCalibrationRecord(ratio=float(persisted))
    usage = metadata.get("provider_usage")
    estimate = metadata.get("context_estimate_tokens")
    if not isinstance(usage, Mapping) or type(estimate) is not int:
        return None
    values = [
        usage.get("input_tokens", usage.get("prompt_tokens")),
        usage.get("cache_read_input_tokens"),
        usage.get("cache_creation_input_tokens"),
    ]
    actual_values = [value for value in values if type(value) is int and value >= 0]
    return (
        ContextCalibrationRecord(estimate=estimate, actual=sum(actual_values))
        if actual_values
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


def _message_identity_digest(message: Mapping[str, object]) -> str:
    return hashlib.sha256(_encode_ascii_json_bytes(message)).hexdigest()


def _message_projection_digest(message: Mapping[str, object]) -> str:
    metadata = message.get("metadata")
    projection: Mapping[str, object] = message
    if (
        (type(metadata) is dict or isinstance(metadata, Mapping))
        and CLIENT_DELIVERY_METADATA in metadata
    ):
        projection = dict(message)
        projection_metadata = dict(metadata)
        del projection_metadata[CLIENT_DELIVERY_METADATA]
        projection_metadata.pop(CLIENT_DELIVERY_PAYLOAD_DIGEST_METADATA, None)
        if projection_metadata:
            projection["metadata"] = projection_metadata
        else:
            projection.pop("metadata", None)
    return hashlib.sha256(_encode_ascii_json_bytes(projection)).hexdigest()


def _message_facts(entry: ConversationEntry) -> MessageFacts:
    message = entry.data["message"]
    metadata = message.get("metadata")
    is_meta_mapping = type(metadata) is dict or isinstance(metadata, Mapping)
    identity_digest = _message_identity_digest(message)
    if is_meta_mapping and CLIENT_DELIVERY_METADATA in metadata:
        projection_digest = _message_projection_digest(message)
    else:
        projection_digest = identity_digest
    is_user = message["role"] == "user"
    parts = [
        stripped
        for block in message["content"]
        if block["type"] == "text" and (stripped := block["text"].strip())
    ]
    preview = " ".join(" ".join(parts).split())[:80] if parts else None
    context_exception = is_meta_mapping and bool(
        metadata.get("turn_failed")
        or metadata.get("zeta.pending_prompt_id")
        or metadata.get("zeta.step_delivery")
    )
    approvals = entry.data.get("approval_requests")
    return MessageFacts(
        context_calibration_record(entry),
        sent_message_receipts(entry),
        tuple(request["request_id"] for request in approvals) if approvals else (),
        context_exception,
        is_user,
        is_user and not is_passive_harness_message(message),
        preview,
        projection_digest,
        identity_digest,
    )


def row_facts(entry: ConversationEntry) -> object | None:
    if entry.type == "message":
        return _message_facts(entry)
    if entry.type == "compaction":
        data = entry.data
        replaces = data.get("replaces")
        return (
            data.get("source_seq_start"),
            data.get("source_seq_end"),
            tuple(replaces) if isinstance(replaces, list) else replaces,
            data.get("kind"),
        )
    if entry.type == "checkpoint":
        return (
            entry.data.get("label"),
            entry.data.get("created_at"),
            entry.data.get("todo_dismissed", False),
        )
    if entry.type == "notification":
        data = entry.data
        return tuple(data.get(key) for key in ("kind", "task_id", "child_instance_id", "display_only"))
    return None


def _encode_ascii_json_bytes(value: object) -> bytes:
    encoded = _json_dumps_bytes(value, sort_keys=True)
    if encoded.isascii():
        return encoded
    return encode_json(value)


def warm_facts_dict(facts: MessageFacts) -> dict[str, object]:
    return {
        "kind": "MessageFacts",
        "value": {
            "calibration": None,
            "receipts": facts.receipts,
            "approval_request_ids": facts.approval_request_ids,
            "context_exception": facts.context_exception,
            "is_user": facts.is_user,
            "is_user_forkpoint": facts.is_user_forkpoint,
            "message_preview": facts.message_preview,
            "projection_digest": facts.projection_digest,
            "identity_digest": facts.identity_digest,
        },
    }


def decode_row_facts(raw: str | bytes) -> object:
    try:
        stored = _json_loads(raw)
    except (ValueError, TypeError) as exc:
        raise ConversationIntegrityError("warm row facts are malformed") from exc
    stored_type = type(stored)
    if stored_type is dict:
        kind = stored.get("kind")
        value = stored.get("value")
        if kind == "MessageFacts" and type(value) is dict:
            projection_digest = value.get("projection_digest")
            identity_digest = value.get("identity_digest")
            if type(projection_digest) is not str:
                raise ConversationIntegrityError("warm message facts lack projection digest")
            if type(identity_digest) is not str:
                raise ConversationIntegrityError("warm message facts lack identity digest")
            calibration = value.get("calibration")
            raw_receipts = value.get("receipts")
            raw_approvals = value.get("approval_request_ids")
            return MessageFacts(
                ContextCalibrationRecord(**calibration)
                if type(calibration) is dict
                else None,
                tuple(tuple(item) for item in raw_receipts) if raw_receipts else (),
                tuple(raw_approvals) if raw_approvals else (),
                bool(value.get("context_exception")),
                bool(value.get("is_user")),
                bool(value.get("is_user_forkpoint")),
                value.get("message_preview"),
                projection_digest,
                identity_digest,
            )
        if kind == "NoneType":
            return None
        if kind == "tuple" and type(value) is list:
            return tuple(value)
        raise ConversationIntegrityError(f"unsupported warm row facts: {kind}")
    if stored_type is list:
        return tuple(
            tuple(value) if type(value) is list else value for value in stored
        )
    raise ConversationIntegrityError("warm row facts are malformed")


class ResidentRows:
    """One owner for the row skeleton and its bounded resident payload set."""

    _BULK_TYPES = frozenset({"message", "compaction", "notification"})
    _RECENT_WINDOW = 64

    def __init__(self, entries: Iterable[ConversationEntry] = ()) -> None:
        self.rows: list[RowRef] = []
        self._rows_by_id: dict[str, RowRef] = {}
        self._branch_refs: list[RowRef] = []
        self._context_refs: list[RowRef] = []
        self._context_required: set[int] = set()
        self._context_source_seqs: set[int] = set()
        self._legacy_pinned_source_seqs: dict[str, int] = {}
        self.payloads: dict[int, ConversationEntry] = {}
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
        self._relative_offsets = False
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
        new_identity = None if identity is None else identity[:2]
        unchanged = (
            self._source_dir_fd == directory_fd
            and self._source_identity == new_identity
            and self._source_generation == generation
        )
        self._source_dir_fd = directory_fd
        self._source_identity = new_identity
        self._source_generation = generation
        self._generation_reader = generation_reader
        if not unchanged:
            self._rebalance_resident()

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
        else:
            self._rebuild_branch()
        if row.type in {"message", "compaction"}:
            self._context_source_seqs.add(row.seq)
        if row.type == "compaction" or not linear:
            self._rebalance_resident()
        else:
            self._context_refs.append(row)
            self._pinned.add(row.seq)
            self._remove_lru(row.seq)
            self._trim_payload_cache()

    def append_loaded(
        self, entry: ConversationEntry, *, offset: int, length: int
    ) -> None:
        self._append_row(entry, offset=offset, length=length)
        self._trim_payload_cache()

    def _append_row(
        self, entry: ConversationEntry, *, offset: int, length: int
    ) -> tuple[RowRef | None, RowRef]:
        previous = self.rows[-1] if self.rows else None
        size = length or len(_encode_ascii_json_bytes(entry.to_dict())) + 1
        if not self.rows and offset == 0:
            self._relative_offsets = True
        elif self._relative_offsets and previous is not None:
            offset = previous.offset + previous.length
        row = RowRef(
            entry.seq,
            entry.id,
            entry.parent_id,
            entry.lane,
            entry.type,
            offset,
            size,
            row_facts(entry),
        )
        self.rows.append(row)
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
            length = len(_encode_ascii_json_bytes(entry.to_dict())) + 1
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
        payload_entries: Iterable[ConversationEntry],
    ) -> ResidentRows:
        rows = cls()
        decode = decode_row_facts
        row_list = [
            RowRef(
                seq if type(seq) is int else int(seq),
                entry_id if type(entry_id) is str else str(entry_id),
                None if parent_id is None else (parent_id if type(parent_id) is str else str(parent_id)),
                lane if type(lane) is str else str(lane),
                entry_type if type(entry_type) is str else str(entry_type),
                offset if type(offset) is int else int(offset),
                length if type(length) is int else int(length),
                decode(facts),
            )
            for seq, entry_id, parent_id, lane, entry_type, offset, length, facts in raw_rows
        ]
        rows.rows = row_list
        rows_by_id = {row.id: row for row in row_list}
        rows._rows_by_id = rows_by_id
        rows._rebuild_branch()
        rows._rebalance_resident()
        pinned = rows._pinned
        if rows.payload_cache_bytes <= 0:
            for entry in payload_entries:
                ref = rows_by_id[entry.id]
                if ref.seq in pinned:
                    rows._store_payload(ref, entry)
        else:
            for entry in payload_entries:
                ref = rows_by_id[entry.id]
                rows._store_payload(ref, entry)
            rows._trim_payload_cache()
        return rows

    def clone(self) -> ResidentRows:
        rows = type(self).__new__(type(self))
        rows.rows = list(self.rows)
        rows._rows_by_id = dict(self._rows_by_id)
        rows._branch_refs = list(self._branch_refs)
        rows._context_refs = list(self._context_refs)
        rows._context_source_seqs = set(self._context_source_seqs)
        rows._legacy_pinned_source_seqs = dict(self._legacy_pinned_source_seqs)
        rows.payloads = dict(self.payloads)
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
        rows._relative_offsets = self._relative_offsets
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
        self._context_source_seqs = {
            ref.seq
            for ref in self._branch_refs
            if ref.type in {"message", "compaction"}
        }

    def branch_refs(self) -> tuple[RowRef, ...]:
        return tuple(self._branch_refs)

    def resident_refs(self) -> tuple[RowRef, ...]:
        return tuple(self.rows)

    def last_message_ref(self) -> RowRef | None:
        return next(
            (ref for ref in reversed(self._branch_refs) if ref.type == "message"),
            None,
        )

    def row_by_id(self, entry_id: str) -> RowRef | None:
        return self._rows_by_id.get(entry_id)

    @property
    def relative_offsets(self) -> bool:
        return self._relative_offsets

    def context_refs(self) -> tuple[RowRef, ...]:
        return tuple(self._context_refs)

    def context_source_seqs(self) -> set[int]:
        return self._context_source_seqs

    def legacy_pinned_source_seq(self, marker_id: str) -> int | None:
        return self._legacy_pinned_source_seqs.get(marker_id)

    @staticmethod
    def _compaction_values(ref: RowRef) -> tuple[object, object, object, object]:
        return ref.facts if isinstance(ref.facts, tuple) and len(ref.facts) == 4 else (None,) * 4

    def _resolve_legacy_pinned_sources(self, live_markers: Sequence[RowRef]) -> None:
        live_marker_ids = {ref.id for ref in live_markers}
        self._legacy_pinned_source_seqs = {
            marker_id: seq
            for marker_id, seq in self._legacy_pinned_source_seqs.items()
            if marker_id in live_marker_ids
        }
        for marker in live_markers:
            if marker.id in self._legacy_pinned_source_seqs:
                continue
            payload = self.payloads.get(marker.seq)
            start, end, _, _ = self._compaction_values(marker)
            pinned = None if payload is None else payload.data.get("pinned_message")
            if (
                type(start) is not int
                or type(end) is not int
                or not isinstance(pinned, dict)
                or type(pinned.get("source_seq")) is int
            ):
                continue
            try:
                projection = without_client_delivery_marker(Message.from_dict(pinned))
            except (KeyError, TypeError, ValueError):
                continue
            digest = _message_projection_digest(projection.to_dict())
            match = next(
                (
                    ref.seq
                    for ref in reversed(self._branch_refs)
                    if start <= ref.seq <= end
                    and isinstance(ref.facts, MessageFacts)
                    and ref.facts.projection_digest == digest
                ),
                None,
            )
            if match is not None:
                self._legacy_pinned_source_seqs[marker.id] = match

    def _required_payloads(self) -> set[int]:
        required: set[int] = set()
        context_required = {
            ref.seq for ref in self.rows if ref.type not in self._BULK_TYPES
        }
        context_required.update(
            ref.seq
            for ref in self.rows
            if isinstance(ref.facts, MessageFacts)
            and (ref.facts.approval_request_ids or ref.facts.context_exception)
        )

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
        self._resolve_legacy_pinned_sources(live_markers)
        required.update(ref.seq for ref in live_markers)
        coverage_end = max(
            (
                value
                for ref in live_markers
                for value in [self._compaction_values(ref)[1]]
                if type(value) is int
            ),
            default=0,
        )
        context_required.update(ref.seq for ref in self._branch_refs if ref.seq > coverage_end)
        recent = self.rows[-self._RECENT_WINDOW :]
        required.update(
            ref.seq
            for ref in recent
            if ref.type != "compaction" or ref in live_markers
        )
        self._context_required = context_required | required
        return required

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
        fd = os.open("conversation.jsonl", os.O_RDONLY, dir_fd=self._source_dir_fd)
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
        offset = ref.offset
        if self._relative_offsets:
            header = os.pread(fd, 4096, 0)
            header_end = header.find(b"\n") + 1
            if header_end <= 0:
                from ._history_index import StaleHistorySnapshot
                raise StaleHistorySnapshot("conversation header is incomplete")
            offset += header_end
        raw = os.pread(fd, ref.length, offset)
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

    def lazy_branch(self, tail: Sequence[ConversationEntry] = ()) -> Sequence[ConversationEntry]:
        """Branch rows plus an unpublished tail, decoded only when indexed, so a
        history-index catch-up reads O(missed rows) instead of the whole branch."""
        return _LazyBranch(self, self.rows, tail)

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
                entry = self.payloads.get(ref.seq)
                if entry is None:
                    fd = self._open_source() if fd is None else fd
                    entry = _json_loads(self._raw(fd, ref))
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
        self, rows: ResidentRows, refs: list[RowRef], tail: Sequence[ConversationEntry]
    ) -> None:
        self._rows, self._refs, self._tail = rows, refs, tail

    def __len__(self) -> int:
        return len(self._refs) + len(self._tail)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(len(self))[index]]
        if index < 0:
            index += len(self)
        if index < len(self._refs):
            return self._rows.entry(self._refs[index])
        return self._tail[index - len(self._refs)]

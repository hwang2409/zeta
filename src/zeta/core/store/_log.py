"""Incremental append-only conversation log synchronization.

The log contract permits only appends by cooperating Zeta writers under the
session flock. Mutation detection is intentionally bounded: it detects file
replacement, truncation, and rewrites in the most recent 64 KiB, but an in-place
rewrite earlier in the prefix followed by growth is not detected by a resident
store. Reopen the session to force a full load after unsupported external edits.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import threading
import time
import warnings
from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import suppress
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from ...agent.receipt import encode_json
from ...protocol.types import Message
from ...storage_format import StorageFeature, feature_enabled
from ..checkpoints import (
    CONVERSATION_ENTRY_TYPES,
    ConversationEntry,
    ConversationIntegrityError,
    _now,
    load_session_json,
)
from ..session_files import open_session_file
from ..transcript_recovery import (
    TranscriptFailureKind,
    TranscriptLoadError,
    TranscriptSourceFacts,
    ValidatedPrefix,
    reconcile_pending,
    repair_transcript,
)
from ..transcript_recovery.stream import TranscriptObservation, TranscriptStream
from ._client_delivery import CLIENT_DELIVERY_METADATA
from ._delivery_fold import DeliveryFold
from ._incremental_validation import _ApprovalValidationOverlay
from ._rows import MessageFacts, ResidentRows, RowRef, store_generation_reader

if TYPE_CHECKING:
    from ._client_delivery import ClientDelivery
    from ._store import ConversationStore


@dataclass(frozen=True, slots=True)
class PersistedAppend:
    """Proof of one byte range durably appended by this store process."""

    start_offset: int
    end_offset: int
    digest: str
    source_device: int
    source_inode: int
    before_mtime_ns: int
    before_ctime_ns: int
    after_mtime_ns: int
    after_ctime_ns: int


SCHEMA = "zeta.conversation.v1"
PREFIX_FINGERPRINT_BYTES = 64 * 1024
MAX_PENDING_APPEND_RECEIPTS = 256


@dataclass(frozen=True, slots=True)
class _DetachedLogState:
    """Validated transcript state that is safe to install without file access."""

    cwd: str
    resident_rows: ResidentRows
    entry_ids: set[str]
    entry_prefix_digest: bytes
    delivery_fold: DeliveryFold
    task_notification_ids: set[str]
    sent_message_receipts: list[tuple[str, str]]
    client_deliveries: OrderedDict[str, ClientDelivery]
    client_delivery_outcomes: dict[bytes, bytes]
    log_identity: tuple[int, int, int]
    log_offset: int
    log_mtime_ns: int
    log_prefix_fingerprint: bytes


@dataclass(frozen=True, slots=True)
class _PhysicalRow:
    row_number: int
    byte_offset: int
    length: int
    prefix_digest: str
    value: dict[str, Any] | None
    terminated: bool
    final: bool
    torn: bool = False


def _encode_with_member(value: dict[str, Any], key: str, encoded: bytes) -> bytes:
    """``encode_json(value)`` where ``encoded`` is ``encode_json(value[key])``.

    With sorted keys and fixed separators an object encodes as its members in
    key order, and a member value encodes the same wherever it sits. ``key``
    is a plain ASCII name, so it needs no escaping.
    """
    before = {name: item for name, item in value.items() if name < key}
    after = {name: item for name, item in value.items() if name > key}
    members = [encode_json(before)[1:-1]] if before else []
    members.append(b'"' + key.encode() + b'":' + encoded)
    if after:
        members.append(encode_json(after)[1:-1])
    return b"{" + b",".join(members) + b"}"


def _message_entry_line(entry: ConversationEntry, message_json: bytes) -> bytes:
    """``_encoded_entry_line(entry)``, reusing ``encode_json`` of its message."""
    data = _encode_with_member(entry.data, "message", message_json)
    return _encode_with_member(entry.to_dict(), "data", data) + b"\n"


class _FullLoadValidator:
    """Validate rows in order and retain every index needed by the loaded store."""

    _STATE_ATTRIBUTES = (
        "cwd",
        "_entry_ids",
        "_entry_prefix_digest",
        "_delivery_fold",
        "_task_notification_ids",
        "_sent_message_receipts",
        "_client_deliveries",
        "_client_delivery_outcomes",
    )

    def __init__(
        self,
        store: ConversationStore,
        source: TranscriptStream,
        *,
        active_branch_ids: tuple[str, ...] | None = None,
        keep_decoded: bool = False,
    ) -> None:
        self.store = store
        self.source = source
        self._keep_decoded = keep_decoded
        # The resident rows stay a prefix only if the digest at their count matches.
        self.baseline = (len(store._resident_rows.rows), store._entry_prefix_digest)
        self._digest_at_baseline: bytes | None = b"" if not store._resident_rows.rows else None
        self.state = copy.copy(store)
        self.state._resident_rows = type(store._resident_rows)(())
        self.state._resident_rows.bind_source(
            store.directory_fd,
            (source.stat.st_dev, source.stat.st_ino, source.stat.st_ctime_ns),
            store._reset_generation,
            store_generation_reader(store),
        )
        self.state._entry_prefix_digest = b""
        self.state._reset_incremental_validation_state()
        self.state._task_notification_ids = set()
        self.state._sent_message_receipts = []
        self._client_delivery_entries: list[ConversationEntry] = []
        self.by_id: dict[str, RowRef] = {}
        self.rows_by_id: dict[str, _PhysicalRow] = {}
        self.header_seen = False
        # The semantic fold runs inline along one path of the log: each folded row
        # is a child of the previous one. A fresh index restricts the path to its
        # active branch; otherwise the path is the linear chain from the root.
        # `_select_branch` reuses the fold when the selected branch is this path.
        self._warm_branch_set = (
            frozenset(active_branch_ids) if active_branch_ids is not None else None
        )
        self._inline_path: list[str] = []
        self._inline_approvals = _ApprovalValidationOverlay()
        self._inline_semantic_error: tuple[_PhysicalRow, ConversationIntegrityError] | None = None

    def _error(
        self,
        row: _PhysicalRow,
        *,
        kind: TranscriptFailureKind,
        reason_code: str,
        repairable: bool = True,
    ) -> TranscriptLoadError:
        return self.store._transcript_error(
            kind=kind,
            row_number=row.row_number,
            byte_offset=row.byte_offset,
            valid_prefix_end=None if row.row_number == 1 else row.byte_offset,
            reason_code=reason_code,
            repairable=repairable,
            stat=self.source.stat,
            prefix_digest=row.prefix_digest,
            source_digest=self.source.finish_digest(),
            validated_prefix=(
                self.validated_prefix(row.byte_offset) if row.row_number > 1 else None
            ),
        )

    def accept(self, row: _PhysicalRow) -> ConversationEntry | None:
        value = row.value
        assert value is not None
        if row.row_number == 1:
            self.header_seen = True
            try:
                self.state._validate_header(value)
            except ConversationIntegrityError as exc:
                data = value.get("data")
                unsupported = (
                    value.get("type") == "header"
                    and type(data) is dict
                    and type(data.get("schema")) is str
                    and data.get("schema") != SCHEMA
                )
                mismatch = (
                    type(data) is dict
                    and data.get("schema") == SCHEMA
                    and data.get("session_id") != self.store.session_id
                )
                raise self._error(
                    row,
                    kind="unsupported_format"
                    if unsupported
                    else "unrecoverable_header",
                    reason_code=(
                        "unsupported_schema"
                        if unsupported
                        else "header_session_mismatch"
                        if mismatch
                        else "invalid_header"
                    ),
                    repairable=False,
                ) from exc
            return None
        entry_type = value.get("type")
        if type(entry_type) is str and entry_type not in CONVERSATION_ENTRY_TYPES:
            try:
                ConversationEntry.from_dict({**value, "type": "warning"})
            except ConversationIntegrityError:
                pass
            else:
                raise self._error(
                    row,
                    kind="unsupported_format",
                    reason_code="unknown_entry_type",
                    repairable=False,
                )
        try:
            entry = ConversationEntry.from_dict(value)
        except (ConversationIntegrityError, KeyError, TypeError, ValueError) as exc:
            raise self._error(
                row, kind="invalid_row", reason_code="invalid_common_fields"
            ) from exc
        if isinstance(self.source, TranscriptObservation):
            self.source.entries[row.row_number] = entry
        try:
            validated_payload = self.state._validate_entry_payload(entry)
            if entry.type == "fork":
                self.state._validate_fork_entry(entry)
        except ConversationIntegrityError as exc:
            raise self._error(
                row, kind="invalid_row", reason_code="invalid_payload"
            ) from (exc.__cause__ or exc)

        if isinstance(self.source, TranscriptObservation) and isinstance(validated_payload, Message):
            self.source.messages[row.row_number] = validated_payload

        reason_code = None
        if entry.seq != row.row_number - 1:
            reason_code = "invalid_sequence"
        elif entry.id in self.by_id:
            reason_code = "duplicate_id"
        elif self.state._resident_rows.rows and entry.parent_id is None:
            reason_code = "orphaned_root"
        elif entry.parent_id is not None and entry.parent_id not in self.by_id:
            reason_code = "missing_parent"
        if reason_code is not None:
            raise self._error(row, kind="broken_links", reason_code=reason_code)

        if entry.parent_id == (
            self._inline_path[-1] if self._inline_path else None
        ) and (self._warm_branch_set is None or entry.id in self._warm_branch_set):
            self._inline_path.append(entry.id)
            on_branch = True
        else:
            on_branch = False
        if self._inline_semantic_error is None:
            try:
                if on_branch:
                    self.state._apply_to_working_fold(
                        entry,
                        self._inline_approvals,
                        validated_payload if isinstance(validated_payload, Message) else None,
                    )
                else:
                    self.state._delivery_fold.apply_off_branch(entry)
            except ConversationIntegrityError as exc:
                self._inline_semantic_error = (row, exc)
        # One encode of the message serves its identity digest and its line.
        message_json = (
            encode_json(entry.data["message"]) if entry.type == "message" else None
        )
        self.state._resident_rows.append_loaded(
            entry, offset=row.byte_offset, length=row.length,
            message_json=message_json,
            decoded=value if self._keep_decoded else None,
        )
        metadata = (
            entry.data["message"].get("metadata", {})
            if entry.type == "message"
            else {}
        )
        if entry.type == "client_delivery" or (
            type(metadata) is dict and CLIENT_DELIVERY_METADATA in metadata
        ):
            self._client_delivery_entries.append(entry)
        self.by_id[entry.id] = self.state._resident_rows.rows[-1]
        self.rows_by_id[entry.id] = replace(row, value=None)
        self.state._entry_ids.add(entry.id)
        self.state._record_entry_prefix(
            self.state._encoded_entry_line(entry)
            if message_json is None
            else _message_entry_line(entry, message_json)
        )
        if len(self.state._resident_rows.rows) == self.baseline[0]:
            self._digest_at_baseline = self.state._entry_prefix_digest
        facts = self.state._resident_rows.rows[-1].facts
        if isinstance(facts, MessageFacts):
            # `sent_message_receipts(entry)`, already computed for the row facts.
            self.state._sent_message_receipts.extend(facts.receipts)
        self.state._record_physical_entry(entry)
        return entry

    def validated_prefix(self, end_offset: int) -> ValidatedPrefix:
        """Return the exact prefix already accepted by this one-pass validator."""
        last = next(
            (
                ref
                for ref in reversed(self.state._resident_rows.rows)
                if self.rows_by_id[ref.id].byte_offset < end_offset
            ),
            None,
        )
        return ValidatedPrefix(
            end_offset=end_offset,
            last_sequence=last.seq if last is not None else 0,
            last_entry_id=last.id if last is not None else None,
            last_lane=last.lane if last is not None else "main",
        )

    def _apply_semantic_entry(
        self,
        entry: ConversationEntry,
        row: _PhysicalRow,
        approvals: _ApprovalValidationOverlay,
        message: Message | None = None,
        *,
        on_branch: bool,
    ) -> None:
        try:
            if on_branch:
                self.state._apply_to_working_fold(entry, approvals, message)
            else:
                self.state._delivery_fold.apply_off_branch(entry)
        except ConversationIntegrityError as exc:
            raise self._error(
                row,
                kind="broken_links",
                reason_code=self._semantic_reason(exc),
            ) from exc

    def _select_branch(self, head: RowRef) -> None:
        entry_ids = set(self.by_id)
        branch: list[RowRef] = []
        current: RowRef | None = head
        while current is not None:
            branch.append(current)
            current = self.by_id.get(current.parent_id) if current.parent_id else None
        if [ref.id for ref in reversed(branch)] == self._inline_path:
            if self._inline_semantic_error is not None:
                row, error = self._inline_semantic_error
                raise self._error(
                    row,
                    kind="broken_links",
                    reason_code=self._semantic_reason(error),
                ) from error
            self.state._entry_ids = entry_ids
            return
        # A forked log selects a branch other than the inline path: fold it again.
        self.state._reset_incremental_validation_state()
        self.state._entry_ids = entry_ids
        approvals = _ApprovalValidationOverlay()
        branch_ids = {ref.id for ref in branch}
        relevant = (ref for ref in self.state._resident_rows.rows if ref.id in branch_ids
                    or ref.type in {"notification", "notification_ack", "notification_tui_presented"})
        if isinstance(self.source, TranscriptObservation):
            for ref in relevant:
                number = ref.seq + 1
                self._apply_semantic_entry(
                    self.source.entries[number], self.rows_by_id[ref.id], approvals,
                    self.source.messages.get(number), on_branch=ref.id in branch_ids,
                )
            return
        for entry in self.state._resident_rows.stream_loaded_entries(relevant, self.source.fd):
            self._apply_semantic_entry(
                entry, self.rows_by_id[entry.id], approvals, on_branch=entry.id in branch_ids,
            )

    @staticmethod
    def _semantic_reason(error: ConversationIntegrityError) -> str:
        message = str(error)
        prefixes = (
            ("standalone approval requests", "standalone_approval_request"),
            ("approval resolution is not linked", "unlinked_approval_resolution"),
            ("duplicate approval request", "duplicate_approval_request"),
            ("duplicate approval resolution", "duplicate_approval_resolution"),
            ("notification acknowledgement is not linked", "unlinked_notification_ack"),
            ("duplicate notification acknowledgement", "duplicate_notification_ack"),
            (
                "notification TUI presentation is not linked",
                "unlinked_notification_presentation",
            ),
            (
                "duplicate notification TUI presentation",
                "duplicate_notification_presentation",
            ),
            (
                "pending prompt acknowledgement is not linked",
                "unlinked_pending_prompt_ack",
            ),
            (
                "duplicate pending prompt acknowledgement",
                "duplicate_pending_prompt_ack",
            ),
        )
        return next(
            (code for prefix, code in prefixes if message.startswith(prefix)),
            "invalid_active_branch_links",
        )

    def finish(self, *, install: bool = True) -> None:
        if not self.header_seen:
            raise self.store._transcript_error(
                kind="unrecoverable_header",
                row_number=None,
                byte_offset=None,
                valid_prefix_end=None,
                reason_code="missing_header",
                repairable=False,
                stat=self.source.stat,
                prefix_digest=hashlib.sha256().hexdigest(),
                source_digest=self.source.finish_digest(),
            )
        self.state._resident_rows._rebuild_branch()
        if self.state._resident_rows.rows:
            self._select_branch(self.state._resident_rows.rows[-1])
        self.state._resident_rows._rebalance_resident()
        self.state._rebuild_client_deliveries(iter(self._client_delivery_entries))
        if install:
            if self.resets_resident_rows:
                self.store._reset_generation += 1
            for attribute in self._STATE_ATTRIBUTES:
                setattr(self.store, attribute, getattr(self.state, attribute))
            self.store._resident_rows = self.state._resident_rows
            self.store._resident_rows.bind_source(
                self.store.directory_fd,
                (
                    self.source.stat.st_dev,
                    self.source.stat.st_ino,
                    self.source.stat.st_ctime_ns,
                ),
                self.store._reset_generation,
                store_generation_reader(self.store),
            )

    @property
    def resets_resident_rows(self) -> bool:
        """True when the loaded log is not an extension of the resident rows."""
        return self._digest_at_baseline != self.baseline[1]


class ConversationLogMixin:
    """Load a log once, then synchronize only bytes appended by other writers."""

    def _initialize_append_unlock_work(self: ConversationStore) -> None:
        self._append_unlock_local = threading.local()
        self._full_reload_count = 0

    def _detach_log_state(self: ConversationStore) -> _DetachedLogState:
        """Return the worker-owned validated state for an atomic loop install."""
        return _DetachedLogState(
            cwd=self.cwd,
            resident_rows=self._resident_rows.clone(),
            entry_ids=self._entry_ids,
            entry_prefix_digest=self._entry_prefix_digest,
            delivery_fold=self._delivery_fold,
            task_notification_ids=self._task_notification_ids,
            sent_message_receipts=self._sent_message_receipts,
            client_deliveries=self._client_deliveries,
            client_delivery_outcomes=self._client_delivery_outcomes,
            log_identity=self._log_identity,
            log_offset=self._log_offset,
            log_mtime_ns=self._log_mtime_ns,
            log_prefix_fingerprint=self._log_prefix_fingerprint,
        )

    def _snapshot_log_state(self: ConversationStore) -> _DetachedLogState:
        """Copy mutable indexes so a retained writer can keep its own state."""
        state = self._detach_log_state()
        # The delivery fold is immutable after install, so a retained writer can
        # share the reference and build its own fold by staged()+swap instead.
        return replace(
            state,
            resident_rows=state.resident_rows.clone(),
            entry_ids=set(state.entry_ids),
            task_notification_ids=set(state.task_notification_ids),
            sent_message_receipts=list(state.sent_message_receipts),
            client_deliveries=state.client_deliveries.copy(),
            client_delivery_outcomes=dict(state.client_delivery_outcomes),
        )

    @staticmethod
    def _encoded_entry_line(entry: ConversationEntry) -> bytes:
        return encode_json(entry.to_dict()) + b"\n"

    @staticmethod
    def _next_entry_prefix_digest(previous: bytes, encoded_line: bytes) -> bytes:
        digest = hashlib.sha256(previous)
        digest.update(encoded_line)
        return digest.digest()

    def linear_history_append(
        self: ConversationStore, previous: tuple[int, bytes], previous_head: str,
        current: tuple[int, bytes], current_head: str,
    ) -> tuple[ConversationEntry, ...] | None:
        """Prove a small, contiguous extension of a validated log and branch."""
        old_offset, digest = previous
        offset, current_digest = current
        if not 0 < offset - old_offset <= 2 * 1024 * 1024:
            return None
        rows = self._resident_rows
        refs = []
        head = current_head
        while offset > old_offset:
            ref = rows.row_by_id(head)
            if (
                len(refs) == 64 or ref is None or ref.parent_id is None
                or ref.length <= 0 or ref.offset + ref.length != offset
            ):
                return None
            refs.append(ref)
            offset, head = ref.offset, ref.parent_id
        if offset != old_offset or head != previous_head:
            return None
        entries = []
        for ref in reversed(refs):
            entry = self.entry(ref)
            encoded = self._encoded_entry_line(entry)
            if len(encoded) != ref.length or (entry.id, entry.parent_id) != (ref.id, ref.parent_id):
                return None
            digest = self._next_entry_prefix_digest(digest, encoded)
            entries.append(entry)
        # Reuse the store's rolling prefix digest: a rewritten prefix or any
        # physical row outside the proven ancestry cannot reach this digest.
        return tuple(entries) if digest == current_digest else None

    def _record_entry_prefix(self: ConversationStore, encoded_line: bytes) -> None:
        """Advance the prefix digest by one row's `_encoded_entry_line` bytes."""
        self._entry_prefix_digest = self._next_entry_prefix_digest(
            self._entry_prefix_digest, encoded_line
        )

    def _start_append_unlock_work(self: ConversationStore) -> None:
        self._append_unlock_local.flock_held = True

    def _after_append_unlock(self: ConversationStore, work: Callable[[], object]) -> None:
        """Run derived work once this thread's append lock is released (ZETA-270)."""
        local = self._append_unlock_local
        if getattr(local, "flock_held", False):
            local.after_unlock = [*getattr(local, "after_unlock", ()), work]
        else:
            work()

    def _finish_append_unlock_work(self: ConversationStore) -> None:
        local = self._append_unlock_local
        local.flock_held = False
        work = getattr(local, "after_unlock", ())
        local.after_unlock = []
        for item in work:
            item()

    def _install_log_state(
        self: ConversationStore, state: _DetachedLogState
    ) -> _DetachedLogState:
        """Install validated state on the owner thread using pointer swaps only."""
        self._assert_owner_thread()
        previous = self._detach_log_state() if hasattr(self, "_entry_ids") else state
        self._before_incremental_state_install()
        self.cwd = state.cwd
        self._entry_ids = state.entry_ids
        self._entry_prefix_digest = state.entry_prefix_digest
        self._delivery_fold = state.delivery_fold
        self._task_notification_ids = state.task_notification_ids
        self._sent_message_receipts = state.sent_message_receipts
        self._client_deliveries = state.client_deliveries
        self._client_delivery_outcomes = state.client_delivery_outcomes
        self._log_identity = state.log_identity
        self._log_offset = state.log_offset
        self._log_mtime_ns = state.log_mtime_ns
        self._log_prefix_fingerprint = state.log_prefix_fingerprint
        # Publish entries last so readers never see rows without matching indexes.
        self._resident_rows = state.resident_rows.clone()
        self._resident_rows.bind_source(
            self.directory_fd,
            state.log_identity,
            self._reset_generation,
            store_generation_reader(self),
        )
        self._transcript_generation += 1
        return previous

    def enable_persisted_append_tracking(self: ConversationStore) -> None:
        """Collect bounded append proofs for incremental transcript indexing."""
        self._collect_persisted_appends = True

    def disable_persisted_append_tracking(self: ConversationStore) -> None:
        """Stop collecting append proofs and discard pending tracking state."""
        self._collect_persisted_appends = False
        self._persisted_appends.clear()
        self._persisted_appends_unverified = False

    def _record_persisted_append(
        self: ConversationStore, receipt: PersistedAppend
    ) -> None:
        if not self._collect_persisted_appends or self._persisted_appends_unverified:
            return
        if len(self._persisted_appends) >= MAX_PENDING_APPEND_RECEIPTS:
            self._persisted_appends.clear()
            self._persisted_appends_unverified = True
            return
        self._persisted_appends.append(receipt)

    def _accept_persisted_appends(
        self: ConversationStore, receipts: tuple[PersistedAppend, ...] | None
    ) -> None:
        if not self._collect_persisted_appends:
            return
        if receipts is None:
            self._persisted_appends.clear()
            self._persisted_appends_unverified = True
            return
        for receipt in receipts:
            self._record_persisted_append(receipt)

    def take_persisted_appends(
        self: ConversationStore,
    ) -> tuple[PersistedAppend, ...] | None:
        """Transfer append proofs, or report that the pending range is unverified."""
        if self._persisted_appends_unverified:
            self._persisted_appends_unverified = False
            return None
        receipts = tuple(self._persisted_appends)
        self._persisted_appends.clear()
        return receipts

    def _log_sync_point(self: ConversationStore) -> tuple[object, ...]:
        """Return the log metadata the resident indexes were synchronized to."""
        return (
            getattr(self, "_log_identity", None),
            getattr(self, "_log_offset", None),
            getattr(self, "_log_mtime_ns", None),
        )

    def _log_metadata_matches(
        self: ConversationStore, sync_point: tuple[object, ...] | None = None
    ) -> bool:
        """Return whether the durable log still matches ``sync_point``
        (default: the resident indexes)."""
        try:
            fd = open_session_file(self.directory_fd, "conversation.jsonl", os.O_RDONLY)
        except FileNotFoundError:
            return False
        try:
            stat = os.fstat(fd)
        finally:
            os.close(fd)
        return (sync_point or self._log_sync_point()) == (
            (stat.st_dev, stat.st_ino, stat.st_ctime_ns),
            stat.st_size,
            stat.st_mtime_ns,
        )

    def _resync_after_failed_append(
        self: ConversationStore, sync_point: tuple[object, ...]
    ) -> None:
        """Reload the log after a failed append-lock scope changed it.

        A write can fail after none, some, or all of its bytes landed, and a
        failure after the write leaves the rows uninstalled while the offset
        moved. A full reload reads what a reopen would (a torn tail is
        repaired, not counted), so the next seq never reuses one on disk.
        The caller's error propagates; this only repairs memory.
        """
        if self._read_only:
            return
        with suppress(OSError):  # an unknown check counts as changed
            if self._log_metadata_matches(sync_point):
                return
        # A forgotten identity makes this and, if it fails, the next load reparse the log.
        self._log_identity = None
        with suppress(Exception):  # the caller's error wins; the next lock reparses
            self._load()

    def _sync_log_without_waiting(self: ConversationStore) -> None:
        """Synchronize changed log metadata unless another writer owns it."""
        if self._observer_snapshot:
            self._sync_observer_snapshot()
            return
        if self._log_metadata_matches():
            return
        with self._append_lock(wait=False, observer=self._read_only) as acquired:
            if not acquired:
                # A writer can expose a new size before releasing the lock. A
                # later query synchronizes the append after the writer exits.
                return

    def _load(self: ConversationStore) -> None:
        """Synchronize in-memory state with the durable log.

        Callers hold the session append flock unless the store is read-only.
        Replacements, truncations, and non-linear tails fall back to a complete
        parse; ordinary external appends read and validate only the new bytes.
        """
        self._assert_owner_thread()
        had_entries = bool(self._resident_rows.rows)
        try:
            fd = open_session_file(self.directory_fd, "conversation.jsonl", os.O_RDONLY)
        except FileNotFoundError:
            if self._read_only or self._must_exist:
                raise ConversationIntegrityError(
                    f"conversation file is missing: {self.path}"
                )
            self._resident_rows.replace(())
            self._entry_prefix_digest = b""
            self._sent_message_receipts = []
            self._reset_incremental_validation_state()
            self._rebuild_client_deliveries(
                self._resident_rows.stream_rows(self._resident_rows.rows)
            )
            if had_entries:
                self._reset_generation += 1
            header = {
                "schema": SCHEMA,
                "session_id": self.session_id,
                "cwd": self.cwd,
                "created_at": _now(),
            }
            self._write_line(encode_json({"type": "header", "data": header}) + b"\n")
            return

        try:
            stat = os.fstat(fd)
            identity = (stat.st_dev, stat.st_ino, stat.st_ctime_ns)
            known_identity = getattr(self, "_log_identity", None)
            known_offset = getattr(self, "_log_offset", 0)
            known_mtime = getattr(self, "_log_mtime_ns", None)
            replaced = known_identity is None or known_identity[:2] != identity[:2]
            metadata_changed = (
                known_identity != identity or stat.st_mtime_ns != known_mtime
            )
            if replaced or stat.st_size < known_offset:
                os.close(fd)
                fd = -1
                self._load_full()
                return
            if stat.st_size == known_offset:
                if metadata_changed:
                    os.close(fd)
                    fd = -1
                    self._load_full()
                return
            if not self._known_prefix_matches(fd, known_offset):
                os.close(fd)
                fd = -1
                self._load_full()
                return
            os.lseek(fd, known_offset, os.SEEK_SET)
            raw = self._read_fd(fd, stat.st_size - known_offset)
        finally:
            if fd >= 0:
                os.close(fd)

        try:
            entries, torn_at, ends = self._parse_entry_lines(
                raw, first_row=len(self._resident_rows.rows) + 2
            )
        except ConversationIntegrityError:
            self._load_full()
            return
        if torn_at is not None:
            if self._read_only:
                raise ConversationIntegrityError(
                    f"invalid conversation row {len(self._resident_rows.rows) + len(entries) + 2}: {self.path}"
                )
            self._strict_snapshot_sync = False
            self._load_full()
            return

        try:
            starts = [0, *ends[:-1]]
            spans = [
                (known_offset + start, end - start) for start, end in zip(starts, ends)
            ]
            if not self._read_only and not raw.endswith(b"\n") and spans:
                # The row slot includes the terminator written below.
                spans[-1] = (spans[-1][0], spans[-1][1] + 1)
            accepted = self._accept_incremental_entries(entries, spans)
        except ConversationIntegrityError:
            self._load_full()
            return
        if not accepted:
            self._load_full()
            return
        if self._history_index is not None:
            self._history_index.invalidate_status_projection()
        if not self._read_only and not raw.endswith(b"\n"):
            # Preserve the loader's historical recovery for a complete JSON row
            # whose writer omitted only the line terminator.
            self._write_bytes(b"\n")
        else:
            self._set_log_stat(stat)

    def _transcript_error(
        self: ConversationStore,
        *,
        kind: TranscriptFailureKind,
        row_number: int | None,
        byte_offset: int | None,
        valid_prefix_end: int | None,
        reason_code: str,
        repairable: bool,
        stat: os.stat_result,
        prefix_digest: str,
        source_digest: str,
        validated_prefix: ValidatedPrefix | None = None,
    ) -> TranscriptLoadError:
        return TranscriptLoadError(
            kind=kind,
            session_id=(
                self._repair_target.root_session_id
                if getattr(self, "_child_history_reader", False)
                else self.session_id
            ),
            row_number=row_number,
            byte_offset=byte_offset,
            valid_prefix_end=valid_prefix_end,
            reason_code=reason_code,
            repairable=repairable,
            repair_available=repairable and self._repair_enabled,
            source_device=stat.st_dev,
            source_inode=stat.st_ino,
            source_size=stat.st_size,
            prefix_digest=prefix_digest,
            child_run_id=self._repair_target.child_run_id,
            source_facts=(
                TranscriptSourceFacts(
                    device=stat.st_dev,
                    inode=stat.st_ino,
                    size=stat.st_size,
                    source_digest=source_digest,
                    prefix_digest=prefix_digest,
                    first_bad_row=row_number,
                    first_bad_offset=byte_offset,
                    prefix=validated_prefix,
                    diagnosed_at=_now(),
                )
                if repairable
                and row_number is not None
                and byte_offset is not None
                and validated_prefix is not None
                else None
            ),
        )

    def _iter_physical_rows(
        self: ConversationStore,
        source: TranscriptStream,
        validated_prefix: Callable[[int], ValidatedPrefix],
    ) -> Iterator[_PhysicalRow]:
        """Yield decoded physical rows and one marker for a writable torn tail."""
        for raw_row in source.rows():
            if raw_row.row_number > 1 and (raw_row.row_number - 1) % 64 == 0:
                time.sleep(0.0001)
            try:
                value = (
                    source.decode(raw_row) if isinstance(source, TranscriptObservation)
                    else load_session_json(raw_row.data)
                )
            except ConversationIntegrityError as exc:
                torn = (
                    raw_row.final
                    and not raw_row.terminated
                    and isinstance(exc.__cause__, (json.JSONDecodeError, UnicodeError))
                )
                row = _PhysicalRow(
                    raw_row.row_number,
                    raw_row.byte_offset,
                    len(raw_row.data),
                    raw_row.prefix_digest,
                    None,
                    raw_row.terminated,
                    raw_row.final,
                    torn=torn,
                )
                if torn and not self._read_only:
                    yield row
                    return
                repairable = raw_row.row_number > 1
                raise self._transcript_error(
                    kind=(
                        "unrecoverable_header"
                        if raw_row.row_number == 1
                        else "torn_tail"
                        if torn
                        else "invalid_row"
                    ),
                    row_number=raw_row.row_number,
                    byte_offset=raw_row.byte_offset,
                    valid_prefix_end=(
                        None if raw_row.row_number == 1 else raw_row.byte_offset
                    ),
                    reason_code="invalid_json",
                    repairable=repairable,
                    stat=source.stat,
                    prefix_digest=raw_row.prefix_digest,
                    source_digest=source.finish_digest(),
                    validated_prefix=(
                        validated_prefix(raw_row.byte_offset) if repairable else None
                    ),
                ) from exc
            row = _PhysicalRow(
                raw_row.row_number,
                raw_row.byte_offset,
                len(raw_row.data),
                raw_row.prefix_digest,
                value if isinstance(value, dict) else None,
                raw_row.terminated,
                raw_row.final,
            )
            if not isinstance(value, dict):
                repairable = raw_row.row_number > 1
                raise self._transcript_error(
                    kind=(
                        "unrecoverable_header"
                        if raw_row.row_number == 1
                        else "invalid_row"
                    ),
                    row_number=raw_row.row_number,
                    byte_offset=raw_row.byte_offset,
                    valid_prefix_end=(
                        None if raw_row.row_number == 1 else raw_row.byte_offset
                    ),
                    reason_code="row_not_object",
                    repairable=repairable,
                    stat=source.stat,
                    prefix_digest=raw_row.prefix_digest,
                    source_digest=source.finish_digest(),
                    validated_prefix=(
                        validated_prefix(raw_row.byte_offset) if repairable else None
                    ),
                )
            yield row

    @property
    def _repair_enabled(self: ConversationStore) -> bool:
        return feature_enabled(
            self._storage_lease.observed_epoch, StorageFeature.TRANSCRIPT_REPAIR
        )

    @property
    def _tail_evidence_enabled(self: ConversationStore) -> bool:
        return feature_enabled(
            self._storage_lease.observed_epoch, StorageFeature.TRANSCRIPT_TAIL_EVIDENCE
        )

    def _repair_explicit_load_error(
        self: ConversationStore, error: TranscriptLoadError
    ) -> bool:
        if not self._repair_explicit or error._source_facts is None:
            return False
        if not self._repair_enabled:
            raise error
        self._last_repair_result = repair_transcript(
            self.directory_fd,
            self._repair_target,
            error._source_facts,
            strict_reopen=self._strict_reopen_repaired_transcript,
            memory_review_required=self._repair_target.child_run_id is None,
            tail_evidence=self._tail_evidence_enabled,
        )
        self._repair_explicit = False
        self._load_full()
        return True

    def _repair_torn_row(
        self: ConversationStore,
        torn_row: _PhysicalRow | None,
        validator: _FullLoadValidator,
        source: TranscriptStream,
    ) -> bool:
        if torn_row is None:
            return False
        torn_offset = torn_row.byte_offset
        if not self._repair_enabled:
            self._repair_torn_tail_legacy(torn_offset)
            self._log_offset = torn_offset
            self._append_torn_warning_legacy()
            return True
        prefix = validator.validated_prefix(torn_offset)
        source_facts = TranscriptSourceFacts(
            device=source.stat.st_dev,
            inode=source.stat.st_ino,
            size=source.stat.st_size,
            source_digest=source.finish_digest(),
            prefix_digest=torn_row.prefix_digest,
            first_bad_row=torn_row.row_number,
            first_bad_offset=torn_offset,
            prefix=prefix,
            diagnosed_at=_now(),
        )
        self._last_repair_result = repair_transcript(
            self.directory_fd,
            self._repair_target,
            source_facts,
            strict_reopen=self._strict_reopen_repaired_transcript,
            memory_review_required=False,
            tail_evidence=self._tail_evidence_enabled,
        )
        warnings.warn(
            f"dropped torn final conversation line from {self.path}",
            RuntimeWarning,
            stacklevel=2,
        )
        self._load_full()
        return True

    def _load_full(
        self: ConversationStore,
        *, on_validated_delivery: Callable[[ConversationEntry], None] | None = None,
        require_complete: bool = False,
    ) -> None:
        self._full_reload_count += 1
        if not self._read_only and self._repair_enabled:
            reconcile_pending(
                self.directory_fd,
                self._repair_target,
                strict_reopen=self._strict_reopen_repaired_transcript,
            )
        observation = self._transcript_observation
        fd = (
            open_session_file(self.directory_fd, "conversation.jsonl", os.O_RDONLY)
            if observation is None else observation.fd
        )
        try:
            stat = os.fstat(fd) if observation is None else observation.stat
            # An observation must stream every row: status reads its entries and store_validated.
            if observation is None and self._history_index is not None and on_validated_delivery is None:
                snapshot = self._history_index.warm_snapshot(stat)
                if snapshot is not None:
                    raw_rows, raw_payloads, facts = snapshot
                    try:
                        payloads = [
                            ConversationEntry.from_dict(row) for row in raw_payloads
                        ]
                        resident = type(self._resident_rows).warm(raw_rows, payloads)
                    except (ConversationIntegrityError, KeyError, TypeError, ValueError):
                        snapshot = None
                    simple_messages = snapshot is not None and all(
                        ref.type != "message"
                        or (
                            isinstance(ref.facts, MessageFacts)
                            and not ref.facts.receipts
                            and not ref.facts.approval_request_ids
                        )
                        for ref in resident.rows
                    )
                    if simple_messages:
                        self.cwd = str(facts["cwd"])
                        self._resident_rows = resident
                        self._reset_incremental_validation_state()
                        self._entry_ids = {ref.id for ref in resident.rows}
                        self._entry_prefix_digest = bytes.fromhex(
                            str(facts["prefix_digest"])
                        )
                        for entry in payloads:
                            if entry.type == "message":
                                self._delivery_fold.apply(entry)
                        self._task_notification_ids = set()
                        self._sent_message_receipts = []
                        # Warm snapshots exclude delivery rows and delivery metadata.
                        self._rebuild_client_deliveries(())
                        self._reset_generation += 1
                        self._set_log_stat(
                            stat, bytes.fromhex(str(facts["prefix_fingerprint"]))
                        )
                        return
            source = observation if observation is not None else TranscriptStream(fd, stat)
            validator = _FullLoadValidator(
                self,
                source,
                active_branch_ids=(
                    self._history_index.warm_active_ids
                    if self._history_index is not None
                    else None
                ),
                # A writable open rebuilds an index that does not match this log
                # stat from these rows, so it keeps the rows decoded here.
                keep_decoded=(
                    self._keep_decoded_for_index
                    and observation is None
                    and on_validated_delivery is None
                    and self._history_index is not None
                    and self._history_index.warm_active_ids is None
                ),
            )
            torn_row: _PhysicalRow | None = None
            last_row: _PhysicalRow | None = None
            try:
                for physical_row in self._iter_physical_rows(
                    source, validator.validated_prefix
                ):
                    last_row = physical_row
                    if require_complete and not physical_row.terminated:
                        raise ConversationIntegrityError("incomplete conversation row")
                    if physical_row.torn:
                        torn_row = physical_row
                        break
                    entry = validator.accept(physical_row)
                    if on_validated_delivery is not None and entry is not None and entry.type == "client_delivery":
                        on_validated_delivery(entry)
                validator.finish()
            except TranscriptLoadError as error:
                if self._repair_explicit_load_error(error):
                    return
                raise

            if self._repair_torn_row(torn_row, validator, source):
                return
            source.finish_digest()
            if observation is not None:
                # The pathname may already point to a newer generation.
                self._set_log_stat(stat, self._prefix_fingerprint(fd, stat.st_size))
                observation.store_validated = True
            elif require_complete:
                current = os.stat("conversation.jsonl", dir_fd=self.directory_fd, follow_symlinks=False)
                if (current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns, current.st_ctime_ns) != (
                    stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns,
                ):
                    raise ConversationIntegrityError("conversation changed during strict read")
                self._set_log_stat(stat, self._prefix_fingerprint(fd, stat.st_size))
            elif not self._read_only and last_row is not None and not last_row.terminated:
                self._write_bytes(b"\n")
            else:
                self._set_log_stat(stat)
        finally:
            if observation is None:
                os.close(fd)

    def _validate_header(self: ConversationStore, header: dict[str, Any]) -> None:
        header_data = header.get("data")
        if (
            type(header.get("type")) is not str
            or header.get("type") != "header"
            or type(header_data) is not dict
            or type(header_data.get("schema")) is not str
            or header_data.get("schema") != SCHEMA
        ):
            raise ConversationIntegrityError(
                f"unsupported conversation schema: {self.path}"
            )
        header_session_id = header_data.get("session_id")
        cwd = header_data.get("cwd")
        created_at = header_data.get("created_at")
        if (
            type(header_session_id) is not str
            or not header_session_id
            or type(cwd) is not str
            or not cwd
            or type(created_at) is not str
        ):
            raise ConversationIntegrityError(
                f"conversation header is incomplete: {self.path}"
            )
        self.cwd = cwd
        if header_session_id != self.session_id:
            raise ConversationIntegrityError(
                f"conversation header session id mismatch: {self.path}"
            )

    def _parse_entry_lines(
        self: ConversationStore, raw: bytes, *, first_row: int
    ) -> tuple[list[ConversationEntry], int | None, list[int]]:
        """Parse whole rows; also return the end offset of each parsed row."""
        entries: list[ConversationEntry] = []
        ends: list[int] = []
        offset = 0
        index = 0
        while offset < len(raw):
            newline = raw.find(b"\n", offset)
            line_end = len(raw) if newline < 0 else newline + 1
            line = raw[offset:line_end]
            # Parsing runs in worker threads for live views. A short sleep
            # releases the GIL long enough for the owner event loop to paint.
            if index and index % 64 == 0:
                time.sleep(0.001)
            try:
                row = load_session_json(line)
            except ConversationIntegrityError as exc:
                if (
                    line_end != len(raw)
                    or line.endswith(b"\n")
                    or not isinstance(
                        exc.__cause__, (json.JSONDecodeError, UnicodeError)
                    )
                ):
                    kind = "terminated " if line.endswith(b"\n") else ""
                    raise ConversationIntegrityError(
                        f"invalid {kind}conversation row {first_row + index}: {self.path}"
                    ) from exc
                return entries, offset, ends
            if not isinstance(row, dict):
                raise ConversationIntegrityError(
                    f"conversation row {first_row + index} is not an object: {self.path}"
                )
            try:
                entries.append(ConversationEntry.from_dict(row))
            except ConversationIntegrityError:
                raise
            except (KeyError, TypeError, ValueError) as exc:
                raise ConversationIntegrityError(
                    f"invalid conversation entry: {self.path}"
                ) from exc
            offset = line_end
            ends.append(line_end)
            index += 1
        return entries, None, ends

    @staticmethod
    def _read_fd(fd: int, length: int) -> bytes:
        chunks: list[bytes] = []
        remaining = length
        while remaining:
            chunk = os.read(fd, min(remaining, 1024 * 1024))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def _strict_reopen_repaired_transcript(self: ConversationStore) -> None:
        fd = open_session_file(self.directory_fd, "conversation.jsonl", os.O_RDONLY)
        try:
            source = TranscriptStream(fd, os.fstat(fd))
            validator = _FullLoadValidator(self, source)
            for physical_row in self._iter_physical_rows(
                source, validator.validated_prefix
            ):
                if physical_row.torn:
                    raise ConversationIntegrityError(
                        f"invalid conversation row {physical_row.row_number}: {self.path}"
                    )
                validator.accept(physical_row)
            validator.finish()
            source.finish_digest()
        finally:
            os.close(fd)

    def _repair_torn_tail_legacy(self: ConversationStore, offset: int) -> None:
        with os.fdopen(
            open_session_file(self.directory_fd, "conversation.jsonl", os.O_RDWR),
            "r+b",
        ) as handle:
            handle.truncate(offset)
            handle.flush()
            os.fsync(handle.fileno())
            self._set_log_stat(os.fstat(handle.fileno()))

    def _append_torn_warning_legacy(self: ConversationStore) -> None:
        self._append_row_unlocked(
            "warning", {"message": "dropped torn final conversation line"}
        )
        warnings.warn(
            f"dropped torn final conversation line from {self.path}",
            RuntimeWarning,
            stacklevel=2,
        )

    def _write_line(self: ConversationStore, encoded: bytes) -> None:
        if (
            self._write_deadline is not None
            and time.monotonic() >= self._write_deadline
        ):
            from ._pending_prompts import PendingPromptCommitTimeoutError

            raise PendingPromptCommitTimeoutError(
                "pending prompt commit deadline exceeded"
            )
        self._write_bytes(encoded)

    def _write_bytes(self: ConversationStore, data: bytes) -> None:
        with os.fdopen(
            open_session_file(
                self.directory_fd,
                "conversation.jsonl",
                os.O_WRONLY | os.O_APPEND | os.O_CREAT,
            ),
            "ab",
        ) as handle:
            before = (
                os.fstat(handle.fileno()) if self._collect_persisted_appends else None
            )
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
            after = os.fstat(handle.fileno())
            self._set_log_stat(after)
            if before is not None:
                self._record_persisted_append(
                    PersistedAppend(
                        start_offset=before.st_size,
                        end_offset=after.st_size,
                        digest=hashlib.sha256(data).hexdigest(),
                        source_device=after.st_dev,
                        source_inode=after.st_ino,
                        before_mtime_ns=before.st_mtime_ns,
                        before_ctime_ns=before.st_ctime_ns,
                        after_mtime_ns=after.st_mtime_ns,
                        after_ctime_ns=after.st_ctime_ns,
                    )
                )

    @staticmethod
    def _prefix_fingerprint(fd: int, offset: int) -> bytes:
        length = min(offset, PREFIX_FINGERPRINT_BYTES)
        start = offset - length
        return hashlib.blake2b(os.pread(fd, length, start), digest_size=16).digest()

    def _known_prefix_matches(self: ConversationStore, fd: int, offset: int) -> bool:
        known = getattr(self, "_log_prefix_fingerprint", None)
        return known is not None and self._prefix_fingerprint(fd, offset) == known

    def _set_log_stat(
        self: ConversationStore,
        stat: os.stat_result,
        fingerprint: bytes | None = None,
    ) -> None:
        if fingerprint is None:
            fd = open_session_file(self.directory_fd, "conversation.jsonl", os.O_RDONLY)
            try:
                fingerprint = self._prefix_fingerprint(fd, stat.st_size)
            finally:
                os.close(fd)
        self._log_identity = (stat.st_dev, stat.st_ino, stat.st_ctime_ns)
        self._resident_rows.bind_source(
            self.directory_fd,
            self._log_identity,
            self._reset_generation,
            store_generation_reader(self),
        )
        self._log_offset = stat.st_size
        self._log_mtime_ns = stat.st_mtime_ns
        self._log_prefix_fingerprint = fingerprint
        self._transcript_generation += 1

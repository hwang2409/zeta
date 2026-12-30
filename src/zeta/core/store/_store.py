"""Append-only session persistence."""

from __future__ import annotations

import copy
import json
import os
import threading
import uuid
import weakref
from collections.abc import Callable, Iterable, Mapping
from contextlib import ExitStack, nullcontext
from pathlib import Path
from typing import Any

from ...agent.receipt import encode_json
from ...locking import shape_lock
from ...protocol.types import (
    Message,
    MessageRole,
    ToolResult,
    ToolUseContent,
    memory_excluded,
    require_new_message_origin,
)
from ...storage_format import (
    StorageFeature,
    StorageFormatError,
    WriterLease,
    feature_enabled,
    open_writer,
    release_later,
    release_now,
)
from .. import session_execution
from ..agent_state import AgentStateMixin, _parse_agent_state
from ..checkpoints import (
    CheckpointForkMixin,
    ConversationEntry,
    ConversationIntegrityError,
    load_session_json,
)
from ..checkpoints.entry_types import validate_conversation_entry
from ..checkpoints.mutation import (
    AppendConversationRows,
    ConversationRow,
    register_conversation_target,
)
from ..delivery_tool_policy import DELIVERY_POLICY_BOUNDS
from ..session_files import (
    child_directory,
    open_session_file,
    read_session_file,
    session_directory,
    session_root,
)
from ..session_tree_budget import WINDOW_EVENT_ROW
from ..todo import TodoItem, parse_todo_items
from ..transcript_recovery import (
    RepairResult,
    RepairTarget,
    repair_target_for_session_dir,
)
from ..transcript_recovery.stream import TranscriptObservation
from ._approval_display import ApprovalAuditRequest, normalize_approval_requests
from ._approval_history import ApprovalHistoryStoreMixin
from ._async_writes import (
    AsyncDurableWritesMixin,
    _AppendMessageCommand,
    _AppendMessageWithApprovalsCommand,
)
from ._child_runs import ChildRunStoreMixin
from ._client_delivery import ClientDeliveryMixin
from ._delivery_fold import DeliveryFold
from ._execution_owner import ExecutionOwnerStoreMixin
from ._history_index import HistoryIndex
from ._history_rebuild import HistoryPageStoreMixin
from ._incremental_validation import (
    IncrementalValidationMixin,
    _ApprovalValidationOverlay,
    validate_approval_reason,
)
from ._lifecycle import StoreLifecycleMixin
from ._log import ConversationLogMixin, PersistedAppend, _DetachedLogState
from ._notifications import NotificationStateMixin
from ._observer import ObserverSnapshotMixin
from ._pending_prompts import PendingPromptQueue, PendingPromptStoreMixin
from ._row_history import WAKE_START, RecentRowsMixin, TurnHistoryMixin
from ._rows import (
    MessageFacts,
    NotificationEvidence,
    ResidentRows,
    RowRef,
    StartupFactsMixin,
    TranscriptRows,
    _message_identity_digest,
    sent_message_receipts,
)
from ._session_state import ChildMarkers, SessionStatePersistenceMixin
from ._step_delivery import StepDeliveryStoreMixin
from ._validation import (
    AGENT_COMPLETION_NOTIFICATION_KIND,
    NOTIFICATION_KINDS,
    _ValidatedAgentNotification,
)
from .eviction_view import StoredEvictionView, remember_resolved_view


class ConversationStore(
    RecentRowsMixin,
    ApprovalHistoryStoreMixin,
    AsyncDurableWritesMixin,
    PendingPromptStoreMixin,
    ClientDeliveryMixin,
    StartupFactsMixin,
    ConversationLogMixin,
    HistoryPageStoreMixin,
    ObserverSnapshotMixin,
    IncrementalValidationMixin,
    NotificationStateMixin,
    session_execution.StoreRuntimeLeaseMixin,
    ExecutionOwnerStoreMixin,
    AgentStateMixin,
    CheckpointForkMixin,
    StepDeliveryStoreMixin,
    TurnHistoryMixin,
    StoreLifecycleMixin,
    ChildRunStoreMixin,
    SessionStatePersistenceMixin,
):
    @classmethod
    def read_physical_entries(
        cls, path: Path, directory_fd: int, source: TranscriptObservation, *, epoch: int,
    ) -> tuple[ConversationEntry, ...]:
        """Validate one bounded, caller-pinned source without a writer lease or sidecars."""
        with cls(
            path.parent, session_id=path.name, _read_only=True,
            _transcript_observation=source, _physical_read=(directory_fd, epoch),
        ):
            return tuple(source.entries.values())

    def __init__(
        self,
        session_dir: str | Path | None = None,
        *,
        session_id: str | None = None,
        cwd: str | Path | None = None,
        bash_cwd: str | Path | None = None,
        _lock_deadline: float | None = None,
        _read_only: bool = False,
        _observer_snapshot: bool = False,
        _must_exist: bool = False,
        _collect_persisted_appends: bool = False,
        _validated_log_state: _DetachedLogState | None = None,
        _storage_lease: WriterLease | None = None,
        _execution_lease: session_execution.SessionExecutionLease | None = None,
        _owner_surface: session_execution.OwnerSurface = "tui",
        _recovery_owner: bool = False,
        _mutation_target: bool = False,
        _resident: weakref.ref[ConversationStore] | None = None,
        _repair_explicit: bool = False,
        _repair_target: RepairTarget | None = None,
        _expected_directory: os.stat_result | None = None,
        _initialization_execution_ranked: bool = True,
        _on_initialized: Callable[[ConversationStore], None] | None = None,
        _history_index: HistoryIndex | None = None,
        _on_validated_delivery: Callable[[ConversationEntry], None] | None = None,
        _transcript_observation: TranscriptObservation | None = None,
        _physical_read: tuple[int, int] | None = None,
    ) -> None:
        default_home = Path(os.environ.get("ZETA_HOME", Path.home() / ".zeta"))
        # Descendant lifecycle lookups reuse this absolute root without querying cwd.
        self.root_dir = Path(session_dir or default_home / "sessions").absolute()
        home = self.root_dir
        while home.name != "sessions" and home != home.parent:
            home = home.parent
        home = home.parent if home.name == "sessions" else self.root_dir.parent
        self.session_id = uuid.uuid4().hex if session_id is None else session_id
        session_path = Path(self.session_id)
        if (
            not self.session_id
            or self.session_id in {".", ".."}
            or "\x00" in self.session_id
            or session_path.is_absolute()
            or session_path.parts != (self.session_id,)
        ):
            raise ConversationIntegrityError(
                f"session id must be one safe path component: {self.session_id!r}"
            )
        with ExitStack() as storage_ownership:
            self._storage_lease = storage_ownership.enter_context(
                nullcontext(None) if _physical_read is not None else
                _storage_lease.retain()
                if _storage_lease is not None
                else open_writer(home)
            )
            self._physical_epoch = _physical_read[1] if _physical_read is not None else None
            self.on_persisted_activity: Callable[[int], None] | None = None
            self._initialize_append_unlock_work()
            self.session_dir = self.root_dir / self.session_id
            if _observer_snapshot and not _read_only:
                raise ValueError("observer snapshots must be read-only")
            self._read_only = _read_only
            self._observer_snapshot = _observer_snapshot
            self._transcript_observation = _transcript_observation
            if _transcript_observation is not None and (
                not _read_only or _observer_snapshot or _history_index is not None
            ):
                raise ValueError("transcript observation requires a fresh read-only store")
            self._must_exist = _must_exist
            self._mutation_target = _mutation_target
            # A durable writer posts lifecycle progress as the resident store it writes for (weak: no cycle).
            self._resident = _resident
            self._repair_explicit = _repair_explicit
            self._repair_target = _repair_target or repair_target_for_session_dir(
                self.session_dir, self.session_id
            )
            self._last_repair_result: RepairResult | None = None
            self._repair_generation: str | None = None
            self._runtime_lease: session_execution.SessionExecutionLease | None = None
            self._closed = False
            self._closing = False
            # ((head_seq, head_id), snapshot); memoizes the resident approval
            # projection read by the `*_now` seam. None until the first read.
            self._approval_now_cache = None
            self._pending_approval_executions = {}
            self._owner_thread_id: int | None = None
            self._transcript_generation = 0
            self._initialize_async_writes()
            if not _read_only and not _must_exist:
                with (
                    shape_lock(),
                    session_root(self.root_dir, create=True) as root_fd,
                    child_directory(root_fd, self.session_id, create=True) as directory_fd,
                ):
                    os.close(
                        open_session_file(directory_fd, ".lock", os.O_RDWR | os.O_CREAT)
                    )
            self.path = self.session_dir / "conversation.jsonl"
            self.state_path = self.session_dir / "session_state.json"
            self._history_index = _history_index
            self._history_index_owner = _history_index is None
            # One background sidecar rebuild per owner store; close settles it.
            self._history_rebuild: threading.Thread | None = None
            self._history_rebuild_lock = threading.Lock()
            self._history_rebuild_open = self._history_index_owner
            # Set only around the writable open's first load and index sync.
            self._keep_decoded_for_index = False
            self.agent_lifecycle_path = self.session_dir / "agent_lifecycle.json"
            self.lock_path = self.session_dir / ".lock"
            self.cwd = str(cwd or Path.cwd())
            self.bash_cwd = str(bash_cwd or self.cwd)
            self._resident_rows = ResidentRows()
            self._entry_prefix_digest = b""
            self._initialize_client_delivery_lifecycle()
            self._collect_persisted_appends = _collect_persisted_appends
            self._persisted_appends: list[PersistedAppend] = []
            self._persisted_appends_unverified = False
            # Task-exit task ids from all durable history. Acknowledgement and
            # compaction do not make a task eligible for a second exit receipt.
            self._task_notification_ids: set[str] = set()
            self._sent_message_receipts: list[tuple[str, str]] = []
            self._todo_items: list[TodoItem] = []
            self._todo_dismissed = False
            self._agent_counter = 0
            self._child_markers = ChildMarkers(journal=_mutation_target)
            # The last session_state.json bytes this store read or wrote, and their
            # validated parse, so an unchanged file is not parsed or validated again.
            self._session_state_cache: (
                tuple[bytes, tuple[str, list[TodoItem], bool, dict[str, Any]]] | None
            ) = None
            self._agent_parent: dict[str, Any] | None = None
            self._agent_canceled: dict[str, Any] | None = None
            self._agent_lifecycle: dict[str, Any] | None = None
            self._write_deadline: float | None = None
            self._rank_execution = _initialization_execution_ranked
            self.pending_prompt_queue = PendingPromptQueue(self)
            if _physical_read is not None:
                assert _read_only and _transcript_observation is not None
                self.directory_fd = os.dup(_physical_read[0])
                self._release_lease = weakref.finalize(self, release_later, os.close, self.directory_fd)
                try:
                    directory = os.fstat(self.directory_fd)
                    self.directory_identity = directory.st_dev, directory.st_ino
                    if self.directory_identity != _transcript_observation.directory_identity:
                        raise ConversationIntegrityError("physical transcript directory changed")
                    self._history_index_owner = False
                    self._load_full()
                except BaseException:
                    release_now(self._release_lease)
                    raise
                return
            with ExitStack() as lease:
                _, self.directory_fd = lease.enter_context(
                    session_directory(self.root_dir, self.session_id, lifetime=True)
                )
                directory = os.fstat(self.directory_fd)
                self.directory_identity = (directory.st_dev, directory.st_ino)
                if _expected_directory is not None and not os.path.samestat(
                    _expected_directory, directory,
                ):
                    from ..session_operation import SessionGenerationChangedError

                    raise SessionGenerationChangedError("session directory changed before open")
                self._resident_rows.bind_source(
                    self.directory_fd,
                    None,
                    self._reset_generation,
                    lambda: self._reset_generation,
                )
                if _read_only:
                    # The observer index exists before the load so a current sidecar serves the warm path.
                    self._initialize_history_index(observer=True)
                    if _on_validated_delivery is not None:
                        self._load_full(on_validated_delivery=_on_validated_delivery)
                    elif _transcript_observation is not None:
                        directory = os.fstat(self.directory_fd)
                        if (directory.st_dev, directory.st_ino) != _transcript_observation.directory_identity:
                            raise ConversationIntegrityError("session directory changed during observation")
                        self._load_full()
                    elif _observer_snapshot:
                        self._sync_observer_snapshot()
                    else:
                        self._load()
                    self._load_session_state()
                    self._refresh_repair_generation()
                else:
                    self._runtime_lease = self._open_execution_lease(
                        self.directory_fd,
                        self.session_id,
                        _execution_lease,
                        _owner_surface,
                        _recovery_owner,
                    )
                    lease.callback(self._runtime_lease.close)
                    if self._history_index is None:
                        self._history_index = HistoryIndex(
                            self.session_dir, self.directory_fd, observer=False
                        )
                    if _validated_log_state is not None:
                        self._install_log_state(_validated_log_state)
                        self._strict_snapshot_sync = True
                    self._keep_decoded_for_index = True
                    with self._append_lock(
                        deadline=_lock_deadline,
                        rank_execution=_initialization_execution_ranked,
                        after_shape=(
                            None
                            if _on_initialized is None
                            else lambda: _on_initialized(self)
                        ),
                    ):
                        self._load_session_state()
                        self._refresh_repair_generation()
                        self._initialize_history_index(observer=False)
                    self._strict_snapshot_sync = False
                self._release_lease = weakref.finalize(
                    self,
                    release_later,
                    session_execution.close_store_leases,
                    self._runtime_lease,
                    lease.pop_all(),
                    self._storage_lease,
                )
            storage_ownership.pop_all()
        if not _read_only and not _mutation_target:
            register_conversation_target(self)

    @property
    def last_repair_result(self) -> RepairResult | None:
        return self._last_repair_result

    def bind_owner_thread(self) -> None:
        self._owner_thread_id = threading.get_ident()

    def _assert_owner_thread(self) -> None:
        owner = self._owner_thread_id
        if owner is not None and owner != threading.get_ident():
            raise RuntimeError("resident conversation store accessed off owner thread")

    def set_bash_cwd(self, cwd: str | Path) -> None:
        """Persist the shell's current directory outside the append-only log."""
        resolved = str(cwd)
        if not resolved:
            raise ValueError("bash cwd must be a nonempty string")
        self._update_session_state(bash_cwd=resolved)

    def refresh_todo_state(self) -> None:
        """Reload durable TODO state without reparsing the conversation log."""
        if self._closed:
            raise ConversationIntegrityError("conversation store is closed")
        try:
            value = load_session_json(
                read_session_file(self.directory_fd, "session_state.json")
            )
            if not isinstance(value, dict):
                raise TypeError
            bash_cwd = value.get("bash_cwd")
            todo_items = parse_todo_items(value.get("todo_items", []))
            todo_dismissed = value.get("todo_dismissed", False)
            if (
                type(bash_cwd) is not str
                or not bash_cwd
                or type(todo_dismissed) is not bool
            ):
                raise ValueError
            agent_state = _parse_agent_state(value, self.state_path)
        except (FileNotFoundError, TypeError, ValueError) as exc:
            raise ConversationIntegrityError(
                f"session state is invalid: {self.state_path}"
            ) from exc
        self.bash_cwd = bash_cwd
        self._todo_items = todo_items
        self._todo_dismissed = todo_dismissed
        self._agent_counter = agent_state["agent_counter"]
        self._child_markers.reconcile_stored(agent_state["agent_children"])
        self._agent_parent = agent_state["agent_parent"]
        self._agent_canceled = agent_state["agent_canceled"]

    def todo_items(self) -> list[TodoItem]:
        """Return a detached snapshot of the current session todo list."""
        return [dict(item) for item in self._todo_items]

    @property
    def todo_dismissed(self) -> bool:
        """Return whether the terminal todo receipt was dismissed."""
        return self._todo_dismissed

    def dismiss_todo(self) -> None:
        """Persist dismissal of the terminal todo receipt."""
        self._update_session_state(_todo_dismissed=True)

    def _parse_session_state(
        self, value: object
    ) -> tuple[str, list[TodoItem], bool, dict[str, Any]]:
        """Validate a parsed session state; markers equal to cached ones skip validation."""

        bash_cwd = value.get("bash_cwd") if isinstance(value, dict) else None
        if type(bash_cwd) is not str or not bash_cwd:
            raise ConversationIntegrityError(
                f"session state bash cwd is invalid: {self.state_path}"
            )
        try:
            todo_items = parse_todo_items(value.get("todo_items", []))
        except ValueError as exc:
            raise ConversationIntegrityError(
                f"session state todo list is invalid: {self.state_path}"
            ) from exc
        cached = self._session_state_cache
        agent_state = _parse_agent_state(
            value,
            self.state_path,
            None if cached is None else cached[1][3]["agent_children"],
        )
        todo_dismissed = value.get("todo_dismissed", False)
        if type(todo_dismissed) is not bool:
            raise ConversationIntegrityError(
                f"session state todo dismissal is invalid: {self.state_path}"
            )
        return bash_cwd, todo_items, todo_dismissed, agent_state

    def _load_session_state(self) -> None:
        self._load_session_state_file()
        self._agent_lifecycle = None
        try:
            lifecycle = load_session_json(
                read_session_file(self.directory_fd, "agent_lifecycle.json")
            )
        except FileNotFoundError:
            pass
        else:
            if type(lifecycle) is not dict:
                raise ConversationIntegrityError(
                    f"agent lifecycle is invalid: {self.agent_lifecycle_path}"
                )
            self._agent_lifecycle = self._sanitize_lifecycle(lifecycle)

    def _load_session_state_file(self) -> None:
        """Reload only session_state.json; the in-memory lifecycle can be ahead of its file."""
        try:
            raw = read_session_file(self.directory_fd, "session_state.json")
        except FileNotFoundError:
            if not self._read_only:
                self._write_session_state(self.cwd, ())
            parsed = self._parse_session_state({"bash_cwd": self.cwd})
        else:
            cached = self._session_state_cache
            if cached is not None and cached[0] == raw:
                parsed = cached[1]
            else:
                parsed = self._parse_session_state(load_session_json(raw))
                self._session_state_cache = (raw, parsed)
        bash_cwd, todo_items, todo_dismissed, agent_state = parsed
        self.bash_cwd = bash_cwd
        self._todo_items = [dict(item) for item in todo_items]
        self._todo_dismissed = todo_dismissed
        self._child_markers.reconcile_stored(agent_state["agent_children"])
        # allocate_agent_index raises the counter in memory; the next state write persists it.
        self._agent_counter = max(self._agent_counter, agent_state["agent_counter"])
        self._agent_parent = copy.deepcopy(agent_state["agent_parent"])
        self._agent_canceled = copy.deepcopy(agent_state["agent_canceled"])

    def _validate_entries(
        self,
        approval_overlay: _ApprovalValidationOverlay | None = None,
        approval_candidate_ids: set[str] | None = None,
    ) -> None:
        ids: set[str] = set()
        approval_requests: dict[str, ConversationEntry] = {}
        approval_resolutions: set[str] = set()
        notifications: set[str] = set()
        notification_acks: set[str] = set()
        notification_tui_presentations: set[str] = set()
        pending_prompts: set[str] = set()
        pending_prompt_acks: set[str] = set()
        by_id = {ref.id: ref for ref in self._resident_rows.rows}
        active_ids: set[str] = set()
        current = self._resident_rows.rows[-1] if self._resident_rows.rows else None
        while current is not None:
            if current.id in active_ids:
                break
            active_ids.add(current.id)
            current = by_id.get(current.parent_id) if current.parent_id else None
        for expected_seq, entry in enumerate(
            self._resident_rows.stream_rows(self._resident_rows.rows), start=1
        ):
            if entry.seq != expected_seq:
                raise ConversationIntegrityError(
                    f"non-monotonic conversation sequence at {entry.id}"
                )
            if entry.id in ids:
                raise ConversationIntegrityError(
                    f"duplicate conversation id: {entry.id}"
                )
            if expected_seq > 1 and entry.parent_id is None:
                raise ConversationIntegrityError(
                    f"conversation entry {entry.id} is an orphaned root"
                )
            if entry.parent_id is not None and entry.parent_id not in ids:
                raise ConversationIntegrityError(
                    f"missing prior parent {entry.parent_id} for {entry.id}"
                )
            if entry.id not in active_ids:
                ids.add(entry.id)
                continue
            if (
                approval_overlay is not None
                and approval_candidate_ids is not None
                and entry.id in approval_candidate_ids
                and entry.type in {"message", "approval_request", "approval_resolution"}
            ):
                approval_overlay.record(entry)
            elif approval_overlay is not None and entry.type in {
                "message",
                "approval_request",
                "approval_resolution",
            }:
                pass
            elif entry.type == "message":
                requests = entry.data.get("approval_requests", [])
                if type(requests) is list:
                    for request in requests:
                        if type(request) is not dict:
                            continue
                        request_id = request.get("request_id")
                        if type(request_id) is str and request_id:
                            if request_id in approval_requests:
                                raise ConversationIntegrityError(
                                    f"duplicate approval request: {request_id}"
                                )
                            approval_requests[request_id] = entry
            elif entry.type == "approval_request":
                raise ConversationIntegrityError(
                    "standalone approval requests are not supported"
                )
            elif entry.type == "approval_resolution":
                request_id = entry.data.get("request_id")
                request = (
                    approval_requests.get(request_id)
                    if type(request_id) is str
                    else None
                )
                if request is None or not self._is_ancestor(
                    request.id, entry.id, by_id
                ):
                    raise ConversationIntegrityError(
                        f"approval resolution is not linked to request: {request_id}"
                    )
                if request_id in approval_resolutions:
                    raise ConversationIntegrityError(
                        f"duplicate approval resolution: {request_id}"
                    )
                approval_resolutions.add(request_id)
            elif entry.type == "notification":
                notifications.add(entry.id)
            elif entry.type == "notification_ack":
                notification_id = entry.data.get("notification_id")
                if notification_id not in notifications:
                    raise ConversationIntegrityError(
                        f"notification acknowledgement is not linked: {notification_id}"
                    )
                if notification_id in notification_acks:
                    raise ConversationIntegrityError(
                        f"duplicate notification acknowledgement: {notification_id}"
                    )
                notification_acks.add(notification_id)
            elif entry.type == "notification_tui_presented":
                notification_id = entry.data.get("notification_id")
                if notification_id not in notifications:
                    raise ConversationIntegrityError(
                        f"notification TUI presentation is not linked: {notification_id}"
                    )
                if notification_id in notification_tui_presentations:
                    raise ConversationIntegrityError(
                        f"duplicate notification TUI presentation: {notification_id}"
                    )
                notification_tui_presentations.add(notification_id)
            elif entry.type == "pending_prompt":
                pending_prompts.add(entry.id)
            elif entry.type == "pending_prompt_ack":
                prompt_id = entry.data.get("prompt_id")
                if prompt_id not in pending_prompts:
                    raise ConversationIntegrityError(
                        f"pending prompt acknowledgement is not linked: {prompt_id}"
                    )
                if prompt_id in pending_prompt_acks:
                    raise ConversationIntegrityError(
                        f"duplicate pending prompt acknowledgement: {prompt_id}"
                    )
                pending_prompt_acks.add(prompt_id)
            ids.add(entry.id)

    @staticmethod
    def _is_ancestor(
        ancestor_id: str,
        descendant_id: str,
        by_id: Mapping[str, ConversationEntry],
    ) -> bool:
        current = by_id.get(descendant_id)
        seen: set[str] = set()
        while current is not None and current.parent_id is not None:
            if current.id in seen:
                return False
            seen.add(current.id)
            if current.parent_id == ancestor_id:
                return True
            current = by_id.get(current.parent_id)
        return False

    @property
    def _row_validation_epoch(self) -> int:
        if self._physical_epoch is not None:
            return self._physical_epoch
        return self._storage_lease.observed_epoch

    def _validate_entry_payload(self, entry: ConversationEntry) -> object | None:
        try:
            if entry.type == WINDOW_EVENT_ROW:
                self._require_budget_window_epoch()
            payload = validate_conversation_entry(self, entry)
            if entry.type == "notification_context_registered":
                from .notification_context import NotificationContextRegistry

                if entry.data["version"] == 2 and not feature_enabled(
                    self._row_validation_epoch, StorageFeature.NOTIFICATION_CONTEXT_TERMINAL_ASSOCIATION,
                ):
                    raise ValueError("notification context v2 requires an advanced storage epoch")
                NotificationContextRegistry(self).validate_registration_entry(entry)
            if isinstance(payload, Message):
                from .notification_context import (
                    STAGED_CONTEXT,
                    NotificationContextRegistry,
                )

                if (
                    payload.tool_result is not None
                    and payload.tool_result.started_at is not None
                    and not self.tool_timing_enabled
                ):
                    raise ValueError("tool timing requires an advanced storage epoch")
                if STAGED_CONTEXT in payload.metadata:
                    if not feature_enabled(self._row_validation_epoch, StorageFeature.STAGED_NOTIFICATION_CONTEXT):
                        raise ValueError("notification context claim requires an advanced storage epoch")
                    NotificationContextRegistry(self).validate_staged(entry, payload)
        except (KeyError, TypeError, ValueError) as exc:
            raise ConversationIntegrityError(
                f"invalid payload for conversation entry {entry.id}"
            ) from exc
        if (
            entry.type == "compaction"
            and ("view_zlib" in entry.data or "view_base" in entry.data)
            and not self.eviction_view_zlib_enabled
        ):
            raise StorageFormatError("zlib eviction views require an advanced storage epoch")
        if (
            isinstance(payload, Message)
            and payload.tool_result is not None
            and payload.tool_result.content_blocks is not None
            and any(memory_excluded(block) for block in payload.tool_result.content_blocks)
            and not feature_enabled(
                self._row_validation_epoch,
                StorageFeature.MCP_MEMORY_EXCLUSION,
            )
        ):
            raise StorageFormatError(
                "MCP memory exclusion requires an advanced storage epoch"
            )
        return payload

    def _require_budget_window_epoch(self) -> None:
        if not feature_enabled(
            self._row_validation_epoch, StorageFeature.SESSION_TREE_BUDGET_WINDOWS,
        ):
            raise StorageFormatError("window budget events require an advanced storage epoch")

    def _validate_row_write(self, entry_type: str, data: Mapping[str, Any]) -> None:
        if entry_type == WINDOW_EVENT_ROW:
            self._require_budget_window_epoch()
            if "generation_id" in data and not feature_enabled(
                self._storage_lease.observed_epoch, StorageFeature.SESSION_TREE_BUDGET_MUTATION,
            ):
                raise StorageFormatError("window budget v2 events require an advanced storage epoch")
        if entry_type == "notification_context_registered" and not feature_enabled(
            self._storage_lease.observed_epoch, StorageFeature.NOTIFICATION_CONTEXT
        ):
            raise StorageFormatError("notification context requires an advanced storage epoch")
        if entry_type != "notification":
            return
        kind = data.get("kind", AGENT_COMPLETION_NOTIFICATION_KIND)
        if kind not in NOTIFICATION_KINDS:
            raise ValueError(f"unknown notification kind: {kind!r}")
        if DELIVERY_POLICY_BOUNDS in data and not feature_enabled(
            self._storage_lease.observed_epoch, StorageFeature.DELIVERY_TOOL_POLICY_DEFERRED
        ):
            raise StorageFormatError("deferred delivery tool policy requires an advanced storage epoch")

    def _append_row(
        self,
        entry_type: str,
        data: dict[str, Any],
        parent_id: str | None = None,
    ) -> ConversationEntry:
        command = AppendConversationRows(
            (ConversationRow(entry_type, data, parent_id),), accept_external_generation=True
        )
        return self.commit(command, self.conversation_generation).committed_entries[0]

    def append_many(
        self, rows: Iterable[tuple[str, dict[str, Any]]]
    ) -> list[ConversationEntry]:
        """Durably append ordered rows with one flock acquisition and one fsync.
        Rows become visible together at the byte-write boundary and are ordered
        exactly as supplied. Each later row is parented to the preceding row.
        """
        materialized = [(entry_type, dict(data)) for entry_type, data in rows]
        if not materialized:
            return []
        command = AppendConversationRows(
            tuple(
                ConversationRow(entry_type, data) for entry_type, data in materialized
            ),
            accept_external_generation=True,
        )
        return list(self.commit(command, self.conversation_generation).committed_entries)

    def _append_many_unlocked(
        self, rows: list[tuple[str, dict[str, Any]]]
    ) -> list[ConversationEntry]:
        prior_ids = self._entry_ids
        batch_ids: set[str] = set()
        parent_id = self._resident_rows.rows[-1].id if self._resident_rows.rows else None
        next_seq = self._resident_rows.rows[-1].seq + 1 if self._resident_rows.rows else 1
        entries: list[ConversationEntry] = []
        validated_messages: list[Message | None] = []
        for index, (entry_type, data) in enumerate(rows):
            self._validate_row_write(entry_type, data)
            entry_id = uuid.uuid4().hex
            if entry_id in prior_ids or entry_id in batch_ids:
                raise ConversationIntegrityError(
                    f"duplicate conversation id: {entry_id}"
                )
            batch_ids.add(entry_id)
            entry = ConversationEntry(
                seq=next_seq + index,
                id=entry_id,
                parent_id=parent_id,
                lane="main",
                type=entry_type,
                data=copy.deepcopy(data),
            )
            validated_payload = self._validate_entry_payload(entry)
            validated_messages.append(
                validated_payload if isinstance(validated_payload, Message) else None
            )
            entries.append(entry)
            parent_id = entry_id
        # The batch extends the validated active tip and this loop fixed its
        # seq, ids and parents, so only its relations need checks before
        # authoritative bytes reach disk.
        self._validate_linear_tail(entries)
        encoded_rows = [encode_json(entry.to_dict()) + b"\n" for entry in entries]
        encoded = b"".join(encoded_rows)
        self._write_bytes(encoded)
        start_offset = (
            os.stat(
                "conversation.jsonl",
                dir_fd=self.directory_fd,
                follow_symlinks=False,
            ).st_size
            - len(encoded)
        )
        self._apply_history_index_entries(tuple(entries))
        fold = self._delivery_fold.staged()
        offset = start_offset
        for entry, encoded_row, validated_message in zip(
            entries, encoded_rows, validated_messages, strict=True
        ):
            self._resident_rows.append(
                entry, offset=offset, length=len(encoded_row)
            )
            offset += len(encoded_row)
            self._record_entry_prefix(encoded_row)
            self._entry_ids.add(entry.id)
            if validated_message is None:
                fold.apply(entry)
            else:
                fold.apply_validated(entry, None, validated_message)
            self._sent_message_receipts.extend(sent_message_receipts(entry))
            self._record_physical_entry(entry)
        self._delivery_fold = fold
        self._record_client_delivery_entries(entries)
        if self.on_persisted_activity is not None:
            self.on_persisted_activity(entries[-1].seq)
        return entries

    def _append_row_unlocked(
        self,
        entry_type: str,
        data: dict[str, Any] | _ValidatedAgentNotification,
        parent_id: str | None = None,
        *,
        deadline: float | None = None,
        copy_data: bool = True,
    ) -> ConversationEntry:
        self._assert_owner_thread()
        validated_notice = isinstance(data, _ValidatedAgentNotification)
        if isinstance(data, _ValidatedAgentNotification):
            assert entry_type == "notification"
            data = json.loads(data.payload)
            copy_data = False
        self._validate_row_write(entry_type, data)
        prior_ids = self._entry_ids
        if parent_id is not None and parent_id not in prior_ids:
            raise ConversationIntegrityError(f"missing prior parent {parent_id}")
        entry_id = uuid.uuid4().hex
        if entry_id in prior_ids:
            raise ConversationIntegrityError(f"duplicate conversation id: {entry_id}")
        entry = ConversationEntry(
            seq=(self._resident_rows.rows[-1].seq + 1 if self._resident_rows.rows else 1),
            id=entry_id,
            parent_id=(
                parent_id
                if parent_id is not None
                else (self._resident_rows.rows[-1].id if self._resident_rows.rows else None)
            ),
            lane="main",
            type=entry_type,
            data=copy.deepcopy(data) if copy_data else data,
        )
        # Reject with the same payload and relation validators used while loading
        # before any authoritative bytes reach disk.
        validated_payload = None if validated_notice else self._validate_entry_payload(entry)
        validated_message = (
            validated_payload if isinstance(validated_payload, Message) else None
        )
        linear = not self._resident_rows.rows or entry.parent_id == self._resident_rows.rows[-1].id
        if linear:
            # Stage the fold first: it raises the relation errors, and it is
            # swapped in only after the write.
            approvals = _ApprovalValidationOverlay(self._delivery_fold.approval_decisions)
            fold = self._delivery_fold.staged()
            if validated_message is None:
                fold.apply(entry, approvals)
            else:
                fold.apply_validated(entry, approvals, validated_message)
        else:
            # A fork re-selects the active branch, so the active-branch
            # index cannot seed a sibling branch. Validate the whole
            # candidate branch before any bytes reach disk.
            resident_length = len(self._resident_rows.rows)
            self._resident_rows.append(entry)
            try:
                self._validate_entries(
                    _ApprovalValidationOverlay(),
                    {row.id for row in self._resident_rows.rows},
                )
            finally:
                self._resident_rows.truncate_to(resident_length)
        encoded_line = self._encoded_entry_line(entry)
        encoded_length = len(encoded_line)
        previous_deadline = self._write_deadline
        self._write_deadline = deadline
        try:
            self._write_line(encoded_line)
        finally:
            self._write_deadline = previous_deadline
        if linear:
            self._apply_history_index_entries(
                (entry,), rebuild_unavailable=deadline is None
            )
        # A fork is rebuilt by _sync_history_index below: skipping the
        # incremental apply leaves the stored boundary behind, so the sync
        # detects the non-contiguous tail and fully rebuilds the active branch.
        self._resident_rows.append(
            entry,
            offset=(
                os.stat(
                    "conversation.jsonl",
                    dir_fd=self.directory_fd,
                    follow_symlinks=False,
                ).st_size
                - encoded_length
            ),
            length=encoded_length,
        )
        self._record_entry_prefix(encoded_line)
        self._entry_ids.add(entry.id)
        self._sent_message_receipts.extend(sent_message_receipts(entry))
        if linear:
            self._delivery_fold = fold
        else:
            # Explicit branch appends are rare; rebuild active-branch indexes.
            self._rebuild_incremental_validation_state()
            self._sync_history_index(
                self._resident_rows.stream_rows(self._resident_rows.rows)
            )
        if self.on_persisted_activity is not None:
            self.on_persisted_activity(entry.seq)
        self._record_physical_entry(entry)
        return entry

    def append_message(
        self, message: Message, *, parent_id: str | None = None
    ) -> ConversationEntry:
        return self._append_row(
            "message",
            {"message": require_new_message_origin(message).to_dict()},
            parent_id,
        )

    async def append_message_async(
        self,
        message: Message,
        *,
        parent_id: str | None = None,
        on_persisted: Callable[[], None] | None = None,
    ) -> ConversationEntry:
        """Append off-loop and run ``on_persisted`` before deferred cancellation."""
        return await self._commit_storage_command(
            _AppendMessageCommand(
                message=message, parent_id=parent_id, callback=on_persisted
            )
        )

    def append_compaction_marker(
        self,
        summary: str,
        source_seq_start: int,
        source_seq_end: int,
        *,
        replaces: Iterable[str] = (),
        pinned_message: Message | None = None,
        parent_id: str | None = None,
        expected_parent_id: str | None = None,
        kind: str = "summary",
        view: list[dict[str, Any]] | None = None,
        telemetry: Mapping[str, Any] | None = None,
        fact_floor: Mapping[str, Any] | None = None,
    ) -> ConversationEntry:
        data = self._compaction_marker_data(
            summary,
            source_seq_start,
            source_seq_end,
            replaces=replaces,
            pinned_message=pinned_message,
            kind=kind,
            view=view,
            telemetry=telemetry,
            fact_floor=fact_floor,
        )
        if expected_parent_id is None:
            return self._append_row("compaction", data, parent_id)
        with self._append_lock():
            current_parent_id = self.active_branch_head_id()
            if current_parent_id != expected_parent_id:
                raise ConversationIntegrityError(
                    "active branch changed while appending compaction"
                )
            entry = self._append_row_unlocked(
                "compaction",
                data,
                expected_parent_id,
            )
            return self._snapshot_entry(entry)

    def commit_compaction_marker(
        self,
        summary: str,
        source_seq_start: int,
        source_seq_end: int,
        *,
        replaces: Iterable[str] = (),
        pinned_message: Message | None = None,
        expected_parent_id: str,
        kind: str = "summary",
        view: list[dict[str, Any]] | None = None,
        stored_view: StoredEvictionView | None = None,
        telemetry: Mapping[str, Any] | None = None,
        fact_floor: Mapping[str, Any] | None = None,
    ) -> str:
        """Commit an unshared marker and return its id without copying its payload.

        ``stored_view`` replaces the inline ``view`` on homes at the zlib-view epoch.
        """
        data = self._compaction_marker_data(
            summary,
            source_seq_start,
            source_seq_end,
            replaces=replaces,
            pinned_message=pinned_message,
            kind=kind,
            view=view,
            telemetry=telemetry,
            fact_floor=fact_floor,
        )
        if stored_view is not None:
            data["view_zlib"] = stored_view.view_zlib
            if stored_view.view_base is not None:
                data["view_base"] = stored_view.view_base
        with self._append_lock():
            if self.active_branch_head_id() != expected_parent_id:
                raise ConversationIntegrityError(
                    "active branch changed while appending compaction"
                )
            entry = self._append_row_unlocked(
                "compaction", data, expected_parent_id, copy_data=False
            )
        if stored_view is not None:
            remember_resolved_view(entry, stored_view)
        return entry.id

    @staticmethod
    def _compaction_marker_data(
        summary: str,
        source_seq_start: int,
        source_seq_end: int,
        *,
        replaces: Iterable[str],
        pinned_message: Message | None,
        kind: str,
        view: list[dict[str, Any]] | None,
        telemetry: Mapping[str, Any] | None,
        fact_floor: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        data: dict[str, Any] = {
            "summary": summary,
            "source_seq_start": source_seq_start,
            "source_seq_end": source_seq_end,
            "replaces": list(replaces),
        }
        if kind != "summary":
            data["kind"] = kind
        if view is not None:
            data["view"] = view
        if telemetry is not None:
            data["telemetry"] = dict(telemetry)
        if fact_floor is not None:
            from ...context_eviction._fact_floor import validate_fact_floor
            if not validate_fact_floor(fact_floor):
                raise ValueError("invalid eviction fact floor")
            data["fact_floor"] = dict(fact_floor)
        if pinned_message is not None:
            if pinned_message.role is not MessageRole.USER:
                raise ValueError("compaction pinned message must be a user message")
            data["pinned_message"] = pinned_message.to_dict()
        return data

    async def append_message_with_approval_requests_async(
        self,
        message: Message,
        approval_requests: Iterable[ApprovalAuditRequest] = (),
    ) -> ConversationEntry:
        """Append off-loop; a cancel during the write returns the committed entry.

        The caller owns delivering that deferred cancel after its follow-up
        work for the committed row (receipts, aborts).
        """
        return await self._commit_storage_command(
            _AppendMessageWithApprovalsCommand(
                message=message,
                approval_requests=tuple(approval_requests),
                return_committed_on_cancel=True,
            )
        )

    def append_message_with_approval_requests(
        self,
        message: Message,
        approval_requests: Iterable[ApprovalAuditRequest] = (),
        *,
        parent_id: str | None = None,
    ) -> ConversationEntry:
        request_data = normalize_approval_requests(message, approval_requests)
        data: dict[str, Any] = {
            "message": require_new_message_origin(message).to_dict()
        }
        if request_data:
            data["approval_requests"] = request_data
        with self._append_lock():
            current_refs = self.branch_refs()
            resolved_parent = (
                parent_id
                if parent_id is not None
                else (current_refs[-1].id if current_refs else None)
            )
            on_tip = bool(current_refs) and resolved_parent == current_refs[-1].id
            active_child_ref = next(
                (
                    ref
                    for ref in current_refs
                    if ref.type == "message" and ref.parent_id == resolved_parent
                ),
                None,
            )
            active_child = (
                self.entry(active_child_ref) if active_child_ref is not None else None
            )
            target_entries = [active_child] if request_data and active_child else []
            if request_data:
                for entry in target_entries:
                    if entry.data == data:
                        return self._snapshot_entry(entry)
                request_ids = {request["request_id"] for request in request_data}
                for entry in target_entries:
                    existing_ids = {
                        request["request_id"]
                        for request in entry.data.get("approval_requests", [])
                    }
                    if existing_ids and existing_ids < request_ids:
                        entry = self._append_row_unlocked("message", data, parent_id)
                        return self._snapshot_entry(entry)
            if on_tip:
                # The active tip: the fold indexes every request on this branch.
                persisted_requests = {
                    request["request_id"]: self.entry(ref)
                    for request in request_data
                    if (ref := self._approval_request_ref(request["request_id"]))
                    is not None
                }
            else:
                persisted_requests = self._approval_request_entries(
                    self._approval_payloads(self._refs_to_parent(resolved_parent))
                )
            missing_requests: list[dict[str, Any]] = []
            for request in request_data:
                existing = persisted_requests.get(request["request_id"])
                if existing is None:
                    missing_requests.append(request)
                    continue
                existing_request = next(
                    candidate
                    for candidate in existing.data["approval_requests"]
                    if candidate["request_id"] == request["request_id"]
                )
                if existing_request["tool_call"] != request["tool_call"]:
                    raise ConversationIntegrityError(
                        f"approval request tool call mismatch: {request['request_id']}"
                    )
                if (
                    "approval_facts" in request
                    and existing_request.get("approval_facts")
                    != request["approval_facts"]
                ):
                    raise ConversationIntegrityError(
                        f"approval request facts mismatch: {request['request_id']}"
                    )
                if (
                    "approval_display" in request
                    and existing_request.get("approval_display")
                    != request["approval_display"]
                ):
                    raise ConversationIntegrityError(
                        f"approval request display mismatch: {request['request_id']}"
                    )
            append_data = copy.deepcopy(data)
            if missing_requests:
                append_data["approval_requests"] = missing_requests
            else:
                append_data.pop("approval_requests", None)
            entry = self._append_row_unlocked("message", append_data, parent_id)
            return self._snapshot_entry(entry)

    def _branch_to_parent(self, parent_id: str | None) -> list[ConversationEntry]:
        if parent_id is None:
            return []
        current = self._resident_rows.row_by_id(parent_id)
        branch: list[RowRef] = []
        seen: set[str] = set()
        while current is not None:
            if current.id in seen:
                raise ConversationIntegrityError(
                    f"conversation parent cycle at {current.id}"
                )
            seen.add(current.id)
            branch.append(current)
            current = (
                self._resident_rows.row_by_id(current.parent_id)
                if current.parent_id
                else None
            )
        return list(self._resident_rows.stream_rows(reversed(branch)))

    def append_approval_resolution(
        self,
        request_id: str,
        decision: str,
        *,
        reason: str | None = None,
        parent_id: str | None = None,
    ) -> ConversationEntry:
        if type(request_id) is not str or not request_id:
            raise ValueError("approval resolution id must be a nonempty string")
        if decision not in {"allow", "deny", "abort"}:
            raise ValueError(f"invalid approval resolution: {decision}")
        validate_approval_reason(decision, reason)
        with self._append_lock():
            entry = self._resolve_approval_unlocked(
                request_id,
                decision,
                parent_id,
                reason,
            )
            if entry is None:
                raise ConversationIntegrityError(
                    f"approval request is already resolved or unknown: {request_id}"
                )
            return self._snapshot_entry(entry)

    def resolve_approval(
        self, request_id: str, decision: str, *, reason: str | None = None
    ) -> bool:
        """Resolve one pending request atomically.

        The state check and resolution append share one file lock.
        """
        if type(request_id) is not str or not request_id:
            raise ValueError("approval resolution id must be a nonempty string")
        if decision not in {"allow", "deny", "abort"}:
            raise ValueError(f"invalid approval resolution: {decision}")
        validate_approval_reason(decision, reason)
        with self._append_lock():
            return (
                self._resolve_approval_unlocked(request_id, decision, reason=reason)
                is not None
            )

    def _resolve_approval_unlocked(
        self,
        request_id: str,
        decision: str,
        parent_id: str | None = None,
        reason: str | None = None,
    ) -> ConversationEntry | None:
        fold = self._delivery_fold
        if request_id not in fold.approval_decisions or fold.approval_decisions[request_id] is not None:
            return None
        # The request is on the active branch, so the tip descends from it; an
        # explicit parent must be checked against the branch.
        if parent_id:
            request_ref = self._approval_request_ref(request_id)
            assert request_ref is not None
            branch_refs = self.branch_refs()
            if parent_id not in {ref.id for ref in branch_refs}:
                raise ConversationIntegrityError(
                    f"approval resolution parent is not on the active branch: {parent_id}"
                )
            if parent_id != request_ref.id and not self._is_ancestor(
                request_ref.id,
                parent_id,
                {ref.id: ref for ref in branch_refs},
            ):
                raise ConversationIntegrityError(
                    f"approval resolution parent is not descended from request: {request_id}"
                )
        data = {"request_id": request_id, "decision": decision}
        if reason is not None:
            data["reason"] = reason
        return self._append_row_unlocked("approval_resolution", data, parent_id)

    def compaction_marker_count(self) -> int:
        return sum(ref.type == "compaction" for ref in self.branch_refs())

    def latest_compaction_marker(self) -> ConversationEntry | None:
        """Return the newest compaction marker on the active branch (no copy).

        Reverse-scans the resident branch and snapshots only the one hit, so a
        caller that reads ``marker.data`` never touches resident state.
        """
        for ref in reversed(self.branch_refs()):
            if ref.type == "compaction":
                return self._snapshot_entry(self.entry(ref))
        return None

    @property
    def resident_payload_bytes(self) -> int:
        return self._resident_rows.resident_payload_bytes

    @property
    def closed(self) -> bool:
        """Whether this store instance has been closed (its fd released)."""
        return self._closed

    def active_branch_head_id(self) -> str | None:
        """Return the active leaf identity without materializing the branch."""
        return self._resident_rows.rows[-1].id if self._resident_rows.rows else None

    def active_branch_head_sequence(self) -> int:
        """Return the active leaf sequence without materializing the branch."""
        return self._resident_rows.rows[-1].seq if self._resident_rows.rows else 0

    def dispatch_progress_sequence(self) -> int:
        """Return the head sequence excluding trailing turn-start receipts."""
        rows = self._resident_rows
        ref = rows.rows[-1] if rows.rows else None
        while (
            ref is not None and ref.type == "warning"
            and ref.facts == (WAKE_START,)
        ):
            ref = rows.row_by_id(ref.parent_id) if ref.parent_id else None
        return ref.seq if ref is not None else 0

    def branch_refs(self):
        return self._resident_rows.branch_refs()

    def unresolved_notification_evidence(
        self, pending: frozenset[tuple[str, str]],
    ) -> tuple[tuple[NotificationEvidence, ...], tuple[tuple[str, str, str], ...]]:
        self._assert_owner_thread()
        cards = self._delivery_fold.question_cards
        return self._resident_rows.unresolved_notices(), tuple(
            (card.id, handle, question_id) for handle, question_id in pending
            if (card := cards.get((handle, question_id))) is not None
        )

    def notification_branch_snapshot(self) -> TranscriptRows:
        self._assert_owner_thread()
        return self._resident_rows.notification_branch_snapshot(self.path)

    def notification_generation(self) -> tuple[str | None, int, int]:
        self._assert_owner_thread()
        return (self.active_branch_head_id(), self.active_branch_head_sequence(), self.conversation_generation)

    def active_branch_length(self) -> int:
        """Return the active branch length without materializing the branch."""
        return self._resident_rows.branch_length()

    def context_refs(self):
        return self._resident_rows.context_refs()

    def context_source_seqs(self):
        return self._resident_rows.context_source_seqs()

    def pinned_source_seq(self, marker: ConversationEntry) -> int | None:
        return self._resident_rows.pinned_source_seq(marker)

    def last_message_ref(self):
        return self._resident_rows.last_message_ref()

    def relation_payloads(self, kinds):
        """Return active relation rows of the requested kinds."""
        payloads = []
        for ref in self.branch_refs():
            if (
                ref.type not in {"message", "compaction", "notification"}
                and ref.type in kinds
            ):
                payloads.append(self.entry(ref))
        return tuple(payloads)

    def _approval_payloads(self, refs):
        payloads = []
        for ref in refs:
            if ref.type in {"approval_resolution", "approval_history"} or (
                ref.type == "message"
                and isinstance(ref.facts, MessageFacts)
                and ref.facts.approval_request_ids
            ):
                payloads.append(self.entry(ref))
        return tuple(payloads)

    def _approval_request_ref(self, request_id: str) -> RowRef | None:
        """Return the active-branch row that carries ``request_id``, from the fold."""
        seq = self._delivery_fold.approval_request_seqs.get(request_id)
        if seq is None:
            return None
        # Row seqs are validated contiguous from 1.
        ref = self._resident_rows.rows[seq - 1]
        assert ref.seq == seq
        return ref

    def approval_payloads(self):
        """Return active approval relations and request-bearing messages."""
        return self._approval_payloads(self.branch_refs())

    def _refs_to_parent(self, parent_id):
        if parent_id is None:
            return ()
        by_id = {ref.id: ref for ref in self.resident_refs()}
        current = by_id.get(parent_id)
        refs = []
        while current is not None:
            refs.append(current)
            current = by_id.get(current.parent_id) if current.parent_id else None
        return tuple(reversed(refs))

    def resident_refs(self):
        return self._resident_rows.resident_refs()

    def entry(self, ref):
        if self._transcript_observation is not None:
            return self._transcript_observation.entries[ref.seq + 1]
        return self._resident_rows.entry(ref)

    def transcript_rows(self, refs) -> TranscriptRows:
        stat = os.stat("conversation.jsonl", dir_fd=self.directory_fd, follow_symlinks=False)
        return TranscriptRows(
            path=self.path,
            refs=tuple(refs),
            source_identity=(stat.st_dev, stat.st_ino),
        )

    def stream_rows(self, refs, *, batch=256):
        if self._owner_thread_id == threading.get_ident():
            raise RuntimeError("stream_rows must run off the owner thread")
        if self._transcript_observation is not None:
            entries = self._transcript_observation.entries
            return (entries[ref.seq + 1] for ref in refs)
        return self._resident_rows.stream_rows(refs, batch=batch)

    def active_agent_receipts(self) -> tuple[tuple[str, str], ...]:
        """Return immutable child receipt coordinates from the active branch."""

        return tuple(self._delivery_fold.agent_receipts)

    @property
    def delivery_fold(self) -> DeliveryFold:
        """Resident notification/prompt/receipt relations for the active branch.

        The returned fold is immutable; callers read its fields and never mutate
        it. A branch change replaces the whole object, so hold the reference only
        for one read.
        """
        return self._delivery_fold

    @classmethod
    def _snapshot_branch(
        cls, branch: Iterable[ConversationEntry]
    ) -> list[ConversationEntry]:
        return [cls._snapshot_entry(entry) for entry in branch]

    @staticmethod
    def _snapshot_entry(entry: ConversationEntry) -> ConversationEntry:
        return ConversationEntry(
            seq=entry.seq,
            id=entry.id,
            parent_id=entry.parent_id,
            lane=entry.lane,
            type=entry.type,
            data=copy.deepcopy(entry.data),
        )

    def active_branch_contains_message(self, message: Message) -> bool:
        """Return whether ``message`` is on the active branch (tail-first scan).

        Replaces a full branch message scan on the interactive delivery
        path: the message was just appended, so a reverse scan finds it near
        the tail without copying the whole branch.
        """
        digest = _message_identity_digest(message.to_dict())
        for ref in reversed(self._resident_rows.branch_refs()):
            if not isinstance(ref.facts, MessageFacts):
                continue
            if ref.facts.identity_digest == digest:
                return True
        return False

    def unresolved_tool_call_ids(self) -> list[str]:
        """Return active-branch tool call ids that have no result yet, in order."""
        return list(dict.fromkeys(
            item.tool_call.id
            for ref in self.branch_refs() if ref.type == "message"
            for item in Message.from_dict(self.entry(ref).data["message"]).content
            if isinstance(item, ToolUseContent) and item.tool_call.id not in self._delivery_fold.tool_result_seqs
        ))

    def tool_result(self, tool_call_id: str) -> ToolResult | None:
        """Return a strict tool result after waiting for concurrent writers."""
        with self._append_lock():
            seq = self._delivery_fold.tool_result_seqs.get(tool_call_id)
            if seq is None:
                return None
            ref = self._resident_rows.rows[seq - 1]
            return Message.from_dict(self.entry(ref).data["message"]).tool_result

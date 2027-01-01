"""Authenticated, read-only views of one agent subtree."""

from __future__ import annotations

import os
import threading
import weakref
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ...accounts.session import SessionAccountContext
from ...agent._delivery_notifications import status_update_digest
from ...core.agent_state import _parse_agent_state
from ...core.checkpoints import load_session_json
from ...core.child_runs import child_can_suspend, read_child_run_metadata
from ...core.session_files import open_session_file, read_session_file, session_root
from ...core.store import ConversationStore
from ...core.store._history_index import HistoryIndexError
from ...core.store._pending_prompts import PENDING_PROMPT_ID_METADATA
from ...core.transcript_recovery.stream import TranscriptObservation
from ...protocol.types import StructuredContentValue, ToolCall

if TYPE_CHECKING:
    from ...core.checkpoints import ConversationEntry
    from ...core.store._delivery_fold import DeliveryFold
    from ...core.store._rows import RowRef


def _caller_handle(store: ConversationStore) -> str:
    return store.agent_handle() or store.session_id


def _root_path(store: ConversationStore, caller: str) -> Path:
    path = store.session_dir.absolute()
    for _ in range(caller.count(":")):
        path = path.parent.parent
    return path


def _segments(root_id: str, handle: object) -> tuple[str, ...] | None:
    if type(handle) is not str or not handle.startswith(f"{root_id}:"):
        return None
    parts = handle.split(":")
    if parts[0] != root_id or any(
        not part.isdigit() or int(part) < 1 for part in parts[1:]
    ):
        return None
    return tuple(parts[1:])


def _path_for(root_path: Path, root_id: str, handle: object) -> Path | None:
    if handle == root_id:
        return root_path
    segments = _segments(root_id, handle)
    if segments is None:
        return None
    path = root_path
    for segment in segments:
        path = path / "agents" / segment
    return path


def _agent_call(block: object) -> ToolCall | None:
    if not isinstance(block, dict) or block.get("type") != "tool_use":
        return None
    raw = block.get("tool_call")
    if not isinstance(raw, dict):
        return None
    try:
        call = ToolCall.from_dict(raw)
    except ValueError:
        return None
    return call if call.name.casefold() == "agent" else None


def _active_agent_calls(entries: list[ConversationEntry]) -> dict[str, ToolCall]:
    calls: dict[str, ToolCall] = {}
    for entry in entries:
        message = entry.data.get("message") if entry.type == "message" else None
        if not isinstance(message, dict):
            continue
        for block in message.get("content", []):
            call = _agent_call(block)
            if call is not None:
                calls[call.id] = call
    return calls


def _open_snapshot(
    path: Path, *, observation: TranscriptObservation | None = None
) -> ConversationStore:
    return ConversationStore(
        path.parent,
        session_id=path.name,
        _read_only=True,
        _must_exist=True,
        _transcript_observation=observation,
    )


@dataclass(frozen=True)
class _Snapshot:
    """What discovery reads from one session, kept after its store closes."""

    started: tuple[ConversationEntry, ...]
    calls: dict[str, ToolCall]
    receipts: tuple[tuple[str, str], ...]
    children: tuple[Any, ...]
    parent_marker: object
    follow_ups: tuple[tuple[str, bool, bool], ...]


# Discovery reads agent calls (message rows), start rows, and follow-up
# prompt and ack rows. Filtering on the row ref skips decoding the rest,
# mostly notification rows.
_DISCOVERY_ROW_TYPES = frozenset(
    {"message", "child_run_started", "pending_prompt", "pending_prompt_ack"}
)


@dataclass(frozen=True)
class _CallerFold:
    """Discovery facts folded over one prefix of a live caller's branch."""

    source: tuple[int, int] | None
    refs: tuple[RowRef, ...]
    started: tuple[ConversationEntry, ...]
    calls: dict[str, ToolCall]


# One fold per live caller store, dropped with the store. Calls run on worker
# threads, so the lock guards only the swap, never a transcript read.
_CALLER_FOLDS: weakref.WeakKeyDictionary[ConversationStore, _CallerFold] = (
    weakref.WeakKeyDictionary()
)
_CALLER_FOLDS_LOCK = threading.Lock()


def _caller_discovery(
    store: ConversationStore,
) -> tuple[tuple[ConversationEntry, ...], dict[str, ToolCall]]:
    """Fold only the discovery rows appended since the last call.

    The fold extends only when the cached refs are an exact prefix of the
    current branch in the same transcript file; any rewrite, branch switch, or
    replaced file folds the whole branch again.
    """
    try:
        source: tuple[int, int] | None = store.transcript_rows(()).source_identity
    except OSError:
        source = None
    refs = tuple(ref for ref in store.branch_refs() if ref.type in _DISCOVERY_ROW_TYPES)
    with _CALLER_FOLDS_LOCK:
        fold = _CALLER_FOLDS.get(store)
    if (
        fold is None
        or source is None
        or fold.source != source
        or len(fold.refs) > len(refs)
        or refs[: len(fold.refs)] != fold.refs
    ):
        fold = _CallerFold(source, (), (), {})
    # Always stream, even an empty suffix: it keeps the store's stale-source
    # and owner-thread checks on every call.
    entries = tuple(store.stream_rows(refs[len(fold.refs):]))
    calls = dict(fold.calls)
    calls.update(_active_agent_calls(entries))
    started = fold.started + tuple(
        entry for entry in entries if entry.type == "child_run_started"
    )
    with _CALLER_FOLDS_LOCK:
        _CALLER_FOLDS[store] = _CallerFold(source, refs, started, calls)
    return started, dict(calls)


def _read_snapshot(
    store: ConversationStore, *, with_follow_ups: bool = False, caller: bool = False
) -> _Snapshot:
    if caller:
        started, calls = _caller_discovery(store)
        entries: tuple[ConversationEntry, ...] = ()
    else:
        # One transcript descriptor for every row not in the payload cache, and
        # no change to a live caller store's cache from this worker thread.
        entries = tuple(
            store.stream_rows(
                ref for ref in store.branch_refs() if ref.type in _DISCOVERY_ROW_TYPES
            )
        )
        started = tuple(entry for entry in entries if entry.type == "child_run_started")
        calls = _active_agent_calls(entries)
    return _Snapshot(
        started=started,
        calls=calls,
        receipts=store.active_agent_receipts(),
        children=tuple(store.agent_children().values()),
        parent_marker=getattr(store, "_agent_parent", None),
        follow_ups=_follow_up_facts(entries) if with_follow_ups else (),
    )


_FOLLOW_UP_RECENT = 3


def _follow_up_facts(
    entries: tuple[ConversationEntry, ...],
) -> tuple[tuple[str, bool, bool], ...]:
    """Each queued follow-up, oldest first: (prompt id, admitted, acknowledged).

    Admitted means its user message row is in the child's conversation;
    acknowledged means a `pending_prompt_ack` row closed it.
    """
    facts: dict[str, list[bool]] = {}
    for entry in entries:
        if entry.type == "pending_prompt":
            facts[entry.id] = [False, False]
            continue
        if entry.type == "pending_prompt_ack":
            prompt_id, slot = entry.data.get("prompt_id"), 1
        elif entry.type == "message":
            prompt_id, slot = _admitted_prompt_id(entry), 0
        else:
            continue
        if type(prompt_id) is str and prompt_id in facts:
            facts[prompt_id][slot] = True
    return tuple((key, admitted, acked) for key, (admitted, acked) in facts.items())


def _admitted_prompt_id(entry: ConversationEntry) -> object:
    message = entry.data.get("message")
    if not isinstance(message, dict):
        return None
    metadata = message.get("metadata")
    if not isinstance(metadata, dict):
        return None
    return metadata.get(PENDING_PROMPT_ID_METADATA)


def _follow_up_state(admitted: bool, acked: bool, *, terminal: bool) -> str:
    """Name transport facts only; none of these says the model read the text."""
    if admitted:
        return "settled" if acked else "admitted"
    return "terminal_unread" if acked or terminal else "queued"


def _project_follow_ups(
    facts: tuple[tuple[str, bool, bool], ...], *, terminal: bool
) -> dict[str, object] | None:
    """Bounded follow-up receipts: counts per state and the newest few ids."""
    if not facts:
        return None
    states = [
        (prompt_id, _follow_up_state(admitted, acked, terminal=terminal))
        for prompt_id, admitted, acked in facts
    ]
    counts: dict[str, int] = {}
    for _prompt_id, state in states:
        counts[state] = counts.get(state, 0) + 1
    return {
        "counts": counts,
        "recent": [
            {"prompt_id": prompt_id, "state": state}
            for prompt_id, state in states[-_FOLLOW_UP_RECENT:]
        ],
    }


def _logical_parent(handle: str) -> str:
    return handle.rpartition(":")[0]


def _direct_child(parent: str, child: str) -> bool:
    return _logical_parent(child) == parent


def _authenticated_marker_call(
    marker: object, calls: dict[str, ToolCall]
) -> ToolCall | None:
    if not isinstance(marker, dict):
        return None
    raw_call = marker.get("tool_call")
    if not isinstance(raw_call, dict):
        return None
    try:
        call = ToolCall.from_dict(raw_call)
    except ValueError:
        return None
    if call.name.casefold() != "agent" or calls.get(call.id) != call:
        return None
    return call


def _started_child_handle(entry: ConversationEntry, *, parent: str) -> str | None:
    if entry.type != "child_run_started":
        return None
    handle = entry.data.get("run_id")
    expected_parent = parent if ":" in parent else None
    if (
        type(handle) is not str
        or not _direct_child(parent, handle)
        or entry.data.get("parent_run_id") != expected_parent
    ):
        return None
    return handle


@dataclass(frozen=True)
class _StatusObservation:
    transcript_error: str | None
    recovery: bool | Exception
    follow_ups: tuple[tuple[str, bool, bool], ...] = ()

    def can_suspend(self) -> bool:
        if isinstance(self.recovery, Exception):
            raise self.recovery
        return self.recovery


def _observe_status_child(
    path: Path,
) -> tuple[_Snapshot | Exception | None, _StatusObservation]:
    from . import _observed_transcript_messages, _sanitize_status_reason

    try:
        with session_root(path) as directory_fd:
            fd = open_session_file(directory_fd, "conversation.jsonl", os.O_RDONLY)
            try:
                observation = TranscriptObservation(fd, directory_fd)
                try:
                    store = _open_snapshot(path, observation=observation)
                except (OSError, ValueError) as exc:
                    try:
                        if not observation.store_validated:
                            _observed_transcript_messages(path, observation)
                    except (OSError, ValueError):
                        return None, _StatusObservation("could not read child transcript", False)
                    except Exception as transcript_error:  # noqa: BLE001 - isolate the leaf
                        return None, _StatusObservation(_sanitize_status_reason(transcript_error), False)
                    return None, _StatusObservation(None, ValueError(str(exc)))
                try:
                    try:
                        snapshot = _read_snapshot(store, with_follow_ups=True)
                    except (HistoryIndexError, OSError, ValueError) as exc:
                        snapshot = exc.with_traceback(None)
                    return snapshot, _StatusObservation(
                        None,
                        child_can_suspend(store),
                        snapshot.follow_ups if isinstance(snapshot, _Snapshot) else (),
                    )
                finally:
                    store._transcript_observation = None
                    store.close()
            finally:
                os.close(fd)
    except (OSError, ValueError):
        return None, _StatusObservation("could not read child transcript", False)


@dataclass(frozen=True)
class _OutputObservation:
    identity: tuple[int, int, int]
    output: str
    full_bytes: int
    cacheable: bool
    error: str | None = None


def _observe_output_child(
    path: Path,
    cached: tuple[tuple[int, int, int], str, int] | None = None,
) -> tuple[_Snapshot | Exception | None, _OutputObservation]:
    from . import _observed_transcript_messages, _serialize_agent_transcript

    try:
        with session_root(path) as directory_fd:
            fd = open_session_file(directory_fd, "conversation.jsonl", os.O_RDONLY)
            try:
                before = os.fstat(fd)
                before_key = (before.st_ino, before.st_size, before.st_mtime_ns)
                if cached is not None and cached[0] == before_key:
                    return (
                        _Snapshot(
                            started=(),
                            calls={},
                            receipts=(),
                            children=(),
                            parent_marker=_read_parent_marker_fd(directory_fd, path),
                            follow_ups=(),
                        ),
                        _OutputObservation(before_key, cached[1], cached[2], True),
                    )
                observation = TranscriptObservation(fd, directory_fd)
                try:
                    store = _open_snapshot(path, observation=observation)
                except (OSError, ValueError):
                    try:
                        messages = _observed_transcript_messages(path, observation)
                        output = _serialize_agent_transcript(messages)
                        after = os.fstat(fd)
                        after_key = (after.st_ino, after.st_size, after.st_mtime_ns)
                    except (OSError, ValueError):
                        return None, _OutputObservation(
                            (0, 0, 0), "", 0, False, "could not read child transcript"
                        )
                    return None, _OutputObservation(
                        after_key,
                        output,
                        len(output.encode("utf-8")),
                        after_key == before_key,
                    )
                try:
                    try:
                        snapshot = _read_snapshot(store)
                    except (HistoryIndexError, OSError, ValueError) as exc:
                        snapshot = exc.with_traceback(None)
                    if isinstance(snapshot, Exception):
                        return snapshot, _OutputObservation(
                            (0, 0, 0), "", 0, False, "could not read child transcript"
                        )
                    messages = [
                        observation.messages[ref.seq + 1]
                        for ref in store.branch_refs()
                        if ref.type == "message"
                    ]
                    output = _serialize_agent_transcript(messages)
                    after = os.fstat(fd)
                    after_key = (after.st_ino, after.st_size, after.st_mtime_ns)
                    return snapshot, _OutputObservation(
                        after_key,
                        output,
                        len(output.encode("utf-8")),
                        after_key == before_key,
                    )
                finally:
                    store._transcript_observation = None
                    store.close()
            finally:
                os.close(fd)
    except (OSError, ValueError):
        return None, _OutputObservation(
            (0, 0, 0), "", 0, False, "could not read child transcript"
        )


def _ancestors(handle: str) -> Iterator[str]:
    while ":" in handle:
        handle = _logical_parent(handle)
        yield handle


@dataclass(frozen=True)
class _FinishedTree:
    """List form: the children whose lifecycle file alone shows them finished.

    A finished child with no unfinished or unreadable lifecycle below it is
    skipped: its transcript and subtree are never read, and its finished
    descendants are counted from their lifecycle files.
    """

    finished: dict[str, Path]
    open_ancestors: frozenset[str]
    rows: dict[str, dict[str, StructuredContentValue]]

    def skippable(self, handle: str, path: Path | None) -> bool:
        return (
            path is not None
            and self.finished.get(handle) == path
            and handle not in self.open_ancestors
        )

    def omitted(self, found: dict[str, Path]) -> set[str]:
        counted = {
            handle for handle, path in found.items()
            if self.finished.get(handle) == path
        }
        skipped = counted - self.open_ancestors
        return counted | {
            handle for handle in self.finished
            if any(ancestor in skipped for ancestor in _ancestors(handle))
        }


def _finished_tree(store: ConversationStore) -> _FinishedTree | None:
    """Read only lifecycle files; None (any damage on the way) means read in full."""
    from . import _is_finished_agent_status, _project_agent_status

    caller = _caller_handle(store)
    root_id = caller.split(":", 1)[0]
    root_path = _root_path(store, caller)
    finished: dict[str, Path] = {}
    rows: dict[str, dict[str, StructuredContentValue]] = {}
    open_ancestors: set[str] = set()
    try:
        for handle, lifecycle, _ in read_child_run_metadata(
            store.directory_fd, store.session_dir.absolute(), caller
        ):
            path = _path_for(root_path, root_id, handle)
            try:
                row = (
                    _project_agent_status(lifecycle, handle, path)
                    if path is not None and lifecycle is not None
                    else None
                )
            except Exception:  # noqa: BLE001 - damage takes the full path
                row = None
            if path is not None and row is not None and _is_finished_agent_status(row):
                finished[handle] = path
                rows[handle] = row
            else:
                open_ancestors.update(_ancestors(handle))
    except (OSError, ValueError, TypeError):
        return None
    return _FinishedTree(finished, frozenset(open_ancestors), rows)


def _read_parent_marker_fd(directory_fd: int, path: Path) -> object:
    try:
        value = load_session_json(read_session_file(directory_fd, "session_state.json"))
    except (OSError, ValueError, TypeError):
        return None
    if type(value) is not dict:
        return None
    try:
        return _parse_agent_state(value, path / "session_state.json")["agent_parent"]
    except (OSError, ValueError, TypeError):
        return None


def _read_parent_marker(path: Path) -> object:
    """The child's ``agent_parent`` marker, read without opening its transcript."""
    try:
        with session_root(path) as directory_fd:
            return _read_parent_marker_fd(directory_fd, path)
    except (OSError, ValueError, TypeError):
        return None


class _SubtreeDiscovery:
    def __init__(
        self, store: ConversationStore, requested_handle: str | None,
        observations: dict[Path, _StatusObservation] | None,
        tree: _FinishedTree | None = None,
        output_observations: dict[Path, _OutputObservation] | None = None,
        cached_outputs: Mapping[Path, tuple[tuple[int, int, int], str, int]] | None = None,
    ) -> None:
        self.store = store
        self.requested_handle = requested_handle
        self.observations = observations
        self.tree = tree
        self.output_observations = output_observations
        self.cached_outputs = cached_outputs
        self.caller = _caller_handle(store)
        self.root_id = self.caller.split(":", 1)[0]
        self.root_path = _root_path(store, self.caller)
        self.found: dict[str, Path] = {}
        # Extracted data only: an open store pins descriptors, so holding one
        # per child made fds grow with the number of children (EMFILE).
        self.snapshots: dict[str, _Snapshot | Exception | None] = {}
        self.pending = [self.caller]

    def discover(self) -> dict[str, Path]:
        self._validate_request()
        while self.pending:
            parent = self.pending.pop()
            snapshot = (
                _read_snapshot(self.store, caller=True)
                if parent == self.caller
                else self._snapshot(parent)
            )
            if snapshot is not None:
                self._visit(parent, snapshot)

        if self.requested_handle is None:
            return self.found
        path = self.found.get(self.requested_handle)
        if path is None:
            raise ValueError("unknown child handle")
        return {self.requested_handle: path}

    def _validate_request(self) -> None:
        if self.requested_handle is None:
            return
        requested = _segments(self.root_id, self.requested_handle)
        caller = _segments(self.root_id, self.caller) or ()
        if (
            requested is None
            or len(requested) <= len(caller)
            or requested[: len(caller)] != caller
        ):
            raise ValueError("unknown child handle")

    def _snapshot(self, handle: str, *, checking: bool = False) -> _Snapshot | None:
        """Read one child once; an unreadable child only being checked is skipped."""
        if handle not in self.snapshots:
            self.snapshots[handle] = self._read_child(handle)
        snapshot = self.snapshots[handle]
        if isinstance(snapshot, Exception):
            if checking:
                return None
            raise snapshot
        return snapshot

    def _read_child(self, handle: str) -> _Snapshot | Exception | None:
        path = _path_for(self.root_path, self.root_id, handle)
        if path is None:
            return None
        if self.observations is not None:
            snapshot, self.observations[path] = _observe_status_child(path)
            return snapshot
        if self.output_observations is not None and handle == self.requested_handle:
            cached = self.cached_outputs.get(path) if self.cached_outputs else None
            snapshot, self.output_observations[path] = _observe_output_child(path, cached)
            return snapshot
        try:
            store = _open_snapshot(path)
        except (OSError, ValueError):
            return None
        try:
            return _read_snapshot(store)
        except (HistoryIndexError, OSError, ValueError) as exc:
            return exc
        finally:
            store.close()

    def _visit(self, parent: str, snapshot: _Snapshot) -> None:
        self._add_receipt_edges(parent, snapshot)
        self._add_started_edges(parent, snapshot)
        self._add_marker_edges(parent, snapshot)

    def _add_receipt_edges(self, parent: str, parent_snapshot: _Snapshot) -> None:
        parent_path = _path_for(self.root_path, self.root_id, parent)
        for handle, stored_path in parent_snapshot.receipts:
            if _segments(self.root_id, handle) is not None and _direct_child(
                parent, handle
            ):
                self._add_edge(handle, stored_path, parent=parent)
                continue
            stored = Path(stored_path).absolute()
            if (
                self.requested_handle is None
                and parent_path is not None
                and stored.parent == parent_path / "agents"
            ):
                self.found[handle] = stored

    def _add_started_edges(self, parent: str, parent_snapshot: _Snapshot) -> None:
        for entry in parent_snapshot.started:
            handle = _started_child_handle(entry, parent=parent)
            if handle is None or not self._relevant(handle):
                continue
            child_path = _path_for(self.root_path, self.root_id, handle)
            if self._skippable(handle, child_path):
                marker = _read_parent_marker(child_path)
            else:
                child_snapshot = self._snapshot(handle, checking=True)
                marker = child_snapshot.parent_marker if child_snapshot else None
            if (
                not isinstance(marker, dict)
                or marker.get("tool_call_id") not in parent_snapshot.calls
            ):
                continue
            if child_path is not None:
                self._add_edge(handle, str(child_path), parent=parent)

    def _add_marker_edges(self, parent: str, parent_snapshot: _Snapshot) -> None:
        for marker in parent_snapshot.children:
            if not isinstance(marker, dict):
                continue
            handle = marker.get("child_instance_id")
            if type(handle) is not str or not self._relevant(handle):
                continue
            logical_parent = _logical_parent(handle)
            logical_snapshot = (
                parent_snapshot
                if logical_parent == parent
                else self._snapshot(logical_parent)
            )
            if logical_snapshot is None:
                continue
            if _authenticated_marker_call(marker, logical_snapshot.calls) is not None:
                self._add_edge(
                    handle,
                    marker.get("child_session_path"),
                    parent=logical_parent,
                )

    def _add_edge(self, handle: object, stored_path: object, *, parent: str) -> None:
        if type(handle) is not str or type(stored_path) is not str:
            return
        path = _path_for(self.root_path, self.root_id, handle)
        if path is None or Path(stored_path).absolute() != path:
            return
        if not self._relevant(handle):
            return
        if handle not in self.found:
            self.found[handle] = path
            if _direct_child(parent, handle) and not self._skippable(handle, path):
                self.pending.append(handle)

    def _skippable(self, handle: str, path: Path | None) -> bool:
        return self.tree is not None and self.tree.skippable(handle, path)

    def _relevant(self, handle: str) -> bool:
        """Checked before any child open, so one handle never reads its siblings."""
        if not handle.startswith(f"{self.caller}:"):
            return False
        requested = self.requested_handle
        # The handle form reads only the path to the handle: its output
        # reports nothing from the handle's descendants.
        return requested is None or (
            requested == handle or requested.startswith(f"{handle}:")
        )


def _discover(
    store: ConversationStore, requested_handle: str | None, *,
    observations: dict[Path, _StatusObservation] | None = None,
    tree: _FinishedTree | None = None,
    output_observations: dict[Path, _OutputObservation] | None = None,
    cached_outputs: Mapping[Path, tuple[tuple[int, int, int], str, int]] | None = None,
) -> dict[str, Path]:
    return _SubtreeDiscovery(
        store,
        requested_handle,
        observations,
        tree,
        output_observations=output_observations,
        cached_outputs=cached_outputs,
    ).discover()


def read_output_result(
    store: ConversationStore,
    *,
    requested_handle: str,
    offset: int,
    limit: int | None,
    max_bytes: int,
    cached_outputs: Mapping[Path, tuple[tuple[int, int, int], str, int]] | None = None,
) -> tuple[Path, tuple[int, int, int], str, int, bool, dict[str, object]]:
    from . import _agent_output_page

    output_observations: dict[Path, _OutputObservation] = {}
    child_path = _discover(
        store,
        requested_handle,
        output_observations=output_observations,
        cached_outputs=cached_outputs,
    )[requested_handle]
    if child_path not in output_observations:
        cached = cached_outputs.get(child_path) if cached_outputs else None
        _, output_observations[child_path] = _observe_output_child(child_path, cached)
    observed = output_observations[child_path]
    if observed.error is not None:
        raise ValueError(observed.error)
    result = _agent_output_page(
        observed.output,
        handle=requested_handle,
        offset=offset,
        limit=limit,
        max_bytes=max_bytes,
        full_size=observed.full_bytes,
    )
    if result is None:
        raise ValueError("transcript page exceeds response limit")
    return (
        child_path,
        observed.identity,
        observed.output,
        observed.full_bytes,
        observed.cacheable,
        result,
    )


def read_status_result(
    store: ConversationStore,
    *,
    delivery_fold: DeliveryFold,
    requested_handle: str | None,
    offset: int,
    limit: int | None,
    max_bytes: int,
    running_handles: frozenset[str] | None = None,
    account_context: SessionAccountContext | None = None,
    sandbox_states: Mapping[str, Mapping[str, object]] | None = None,
) -> dict[str, object]:
    from . import (
        _AGENT_STATES_REQUIRING_OWNER,
        _DURABLE_TERMINAL_AGENT_STATES,
        BrokenAgentLifecycle,
        LoadedAgentLifecycle,
        MissingAgentLifecycle,
        _agent_error,
        _fit_status_row,
        _is_finished_agent_status,
        _lost_agent_status,
        _project_agent_status,
        _read_child_lifecycle,
        _recent_terminal,
        _recent_terminal_text,
        _sanitize_status_reason,
        _status_response,
        _unreadable_agent_status,
        encode_json,
        idle_resource_usage,
        live_agent_lifecycle,
        select_legacy_child_lifecycle,
        text_block,
    )

    session_accounts = (
        account_context.status_snapshot()
        if requested_handle is None and isinstance(account_context, SessionAccountContext)
        else []
    )
    observations: dict[Path, _StatusObservation] = {}
    tree = _finished_tree(store) if requested_handle is None else None
    receipts = _discover(store, requested_handle, observations=observations, tree=tree)
    omitted = tree.omitted(receipts) if tree is not None else set()
    children = []
    for handle, child_path in receipts.items():
        if handle in omitted:
            continue
        try:
            if child_path not in observations:
                _, observations[child_path] = _observe_status_child(child_path)
            observation = observations[child_path]
            if observation.transcript_error is not None:
                raise ValueError(observation.transcript_error)
            lifecycle_read, owner_state = _read_child_lifecycle(
                store, child_path, recovery=observation.can_suspend
            )
            if isinstance(lifecycle_read, MissingAgentLifecycle):
                item = _unreadable_agent_status(
                    handle, reason="missing lifecycle record"
                )
            elif isinstance(lifecycle_read, BrokenAgentLifecycle):
                item = _unreadable_agent_status(
                    handle, reason=lifecycle_read.reason
                )
            elif isinstance(lifecycle_read, LoadedAgentLifecycle):
                live = live_agent_lifecycle(child_path / "agent_lifecycle.json")
                lifecycle = select_legacy_child_lifecycle(
                    lifecycle_read.value, live
                )
                item = _project_agent_status(
                    lifecycle,
                    handle,
                    child_path,
                    report_status=delivery_fold.report_status_by_child.get(handle),
                    latest_update=delivery_fold.latest_update_by_child.get(handle),
                    requested_handle=requested_handle,
                )
                if (
                    running_handles is not None
                    and handle not in running_handles
                    and owner_state in {None, "recovery"}
                    and item["state"] in _AGENT_STATES_REQUIRING_OWNER
                ):
                    item = _lost_agent_status(
                        item, requested=requested_handle is not None
                    )
                follow_ups = _project_follow_ups(
                    observation.follow_ups,
                    terminal=item["state"] in _DURABLE_TERMINAL_AGENT_STATES,
                )
                if follow_ups is not None:
                    item["follow_ups"] = follow_ups
                if sandbox_states and (sandbox := sandbox_states.get(handle)) is not None:
                    item["sandbox"] = dict(sandbox)
            else:
                raise TypeError("unknown lifecycle read result")
        except Exception as exc:  # noqa: BLE001 - damage is isolated per leaf
            item = _unreadable_agent_status(
                handle, reason=_sanitize_status_reason(exc)
            )
        children.append(item)
    children.sort(key=lambda child: str(child["started_at"]))

    if requested_handle is None:
        finished = [child for child in children if _is_finished_agent_status(child)]
        finished_omitted = len(omitted) + len(finished)
        # A skipped child is listed from its lifecycle row only when discovery
        # authenticated its handle; descendants of a skipped child are only counted.
        recent_terminal = _recent_terminal(
            finished + [tree.rows[handle] for handle in omitted if handle in receipts]
            if tree is not None
            else finished
        )
        children = [child for child in children if not _is_finished_agent_status(child)]
    else:
        finished_omitted = 0
        recent_terminal = []
    total = len(children)
    root_idle_usage = idle_resource_usage(children)
    raw_page = children[offset : offset + limit if limit is not None else None]
    page = []
    for index, child in enumerate(raw_page):
        child_offset = offset + index
        child_truncated = child_offset + 1 < total
        fitted = _fit_status_row(
            child,
            offset=child_offset,
            total=total,
            truncated=child_truncated,
            next_offset=child_offset + 1 if child_truncated else None,
            finished_omitted=finished_omitted,
            max_bytes=max_bytes,
        )
        if fitted is None:
            break
        page.append(fitted)

    def response(
        rows: list[dict[str, StructuredContentValue]],
        recent: list[dict[str, StructuredContentValue]],
    ) -> dict[str, object] | None:
        """The response with the newest recent rows that fit; active rows come first."""
        next_offset = offset + len(rows)
        truncated = next_offset < total
        for kept in range(len(recent), -1, -1):
            result = _status_response(
                rows,
                offset=offset,
                total=total,
                truncated=truncated,
                next_offset=next_offset if truncated else None,
                finished_omitted=finished_omitted,
                idle_usage=root_idle_usage,
                session_accounts=session_accounts,
                recent_terminal=recent[:kept],
            )
            if not rows and len(children) == 1 and not session_accounts:
                result["content"] = [
                    text_block(
                        "agent status: 1 child"
                        + (
                            f"\n{finished_omitted} finished children omitted "
                            "(query by handle for results)"
                            if finished_omitted
                            else ""
                        )
                        + _recent_terminal_text(recent[:kept])
                    )
                ]
            try:
                if len(encode_json(result)) <= max_bytes:
                    return result
            except (OverflowError, RecursionError, TypeError, ValueError, UnicodeError):
                pass
        return None

    while page:
        result = response(page, recent_terminal)
        if result is not None:
            digest = status_update_digest(delivery_fold, {str(row["handle"]) for row in page})
            if digest:
                content = [text_block(result["content"][0]["text"] + digest)]
                projected = {**result, "content": content}
                if len(encode_json(projected)) <= max_bytes:
                    return projected
            return result
        page.pop()
    if offset < total:
        return _agent_error("status item exceeds response limit", max_bytes)
    return response([], recent_terminal) or _agent_error(
        "response exceeds response limit", max_bytes
    )

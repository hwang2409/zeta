"""Immutable snapshots for every live child-transcript view."""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import os
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ...core.agent_progress import (
    live_agent_lifecycle,
    overlay_agent_progress,
    read_agent_lifecycle,
)
from ...core.agent_state import LoadedAgentLifecycle
from ...core.checkpoints import (
    ConversationEntry,
    ConversationIntegrityError,
    load_session_json,
)
from ...core.child_runs import child_run_path, read_child_lifecycle
from ...core.session_execution import execution_owner_state
from ...core.session_files import (
    SessionError,
    SessionFileReplaced,
    open_session_file,
    session_directory,
    session_root,
)
from ...core.store import (
    ConversationStore,
    ObserverSnapshotChanged,
    TranscriptLoadError,
)
from ...core.transcript_recovery.runtime import repair_command_for_child_path
from ...protocol.types import is_passive_harness_message
from ..agent_view_state import (
    _TERMINAL_AGENT_STATES,
    AgentEntry,
    _durable_agent_metadata,
)
from ..todo import TodoSnapshot
from .agent_shutdown import SHUTDOWN_BUDGET_SECONDS, finish_cleanup_or_handoff

_REFRESH_LOCK = threading.Lock()
_REVERSE_READ_BYTES = 64 * 1024
_MAX_REVERSE_SCAN_BYTES = 1024 * 1024
_MAX_FULL_FALLBACK_BYTES = 16 * 1024 * 1024
_BOUNDED_UNAVAILABLE = "child transcript unavailable: history exceeds bounded scan"
_REFRESH_UNAVAILABLE = "child transcript unavailable: refresh failed"
_LOGGER = logging.getLogger(__name__)


def _registered_child_path(path: Path, marker: dict[str, Any]) -> Path | None:
    if "child_instance_id" in marker:
        try:
            child_path = child_run_path(path, marker["child_instance_id"])
        except ValueError:
            return None
        return child_path if child_path.parent.parent == path else None

    recorded = marker.get("child_session_path")
    if not isinstance(recorded, str):
        return None
    recorded_path = Path(recorded)
    segment = recorded_path.name
    if (
        not recorded_path.is_absolute() or ".." in recorded_path.parts
        or not recorded.endswith(f"/agents/{segment}")
        or not segment.isascii() or not segment.isdecimal() or segment.startswith("0")
    ):
        return None
    # Without a run ID, the registration supplies only the direct child index.
    return path / "agents" / segment


def registered_child_markers(path: Path) -> dict[Path, dict[str, Any]]:
    try:
        state = json.loads((path / "session_state.json").read_bytes())
    except (OSError, ValueError):
        state = {}
    if type(state) is not dict:
        return {}
    children = state.get("agent_children")
    if not isinstance(children, dict):
        return {}
    markers = {}
    for marker in children.values():
        if not isinstance(marker, dict):
            continue
        child_path = _registered_child_path(path, marker)
        if child_path is not None:
            markers[child_path] = marker
    return markers


def candidate_paths(
    signature: tuple[object, ...],
    previous_signature: tuple[object, ...] | None,
    fallback: dict[Path, dict[str, Any]],
    known: set[Path],
    force: bool,
) -> set[Path] | None:
    scan_all = force or previous_signature is None
    if not scan_all:
        previous_registration = previous_signature[2]
        current_registration = signature[2]
        scan_all = (
            current_registration[0] == previous_registration[0]
            and current_registration[1] != previous_registration[1]
        )
    return None if scan_all else known | set(fallback)


def agent_path_signature(path: Path) -> tuple[int, int, int] | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    return stat.st_mtime_ns, stat.st_size, stat.st_ino


def _has_entries(path: Path) -> bool:
    # An empty agents/<n> is a reserved index with no child store yet, not a child.
    try:
        with os.scandir(path) as entries:
            return next(entries, None) is not None
    except OSError:
        return False


def agent_child_paths(path: Path, candidates: set[Path] | None) -> tuple[Path, ...]:
    if candidates is None:
        try:
            candidates = set((path / "agents").iterdir())
        except OSError:
            return ()
    children = (
        child for child in candidates
        if child.is_dir() and not child.is_symlink() and _has_entries(child)
    )
    return tuple(sorted(children, key=lambda child: (not child.name.isdigit(), child.name)))


def agent_tree_signature(
    path: Path,
    selected_index: int,
    running: Iterable[Path],
    path_signature: Callable[[Path], tuple[int, int, int] | None],
) -> tuple[object, ...]:
    state = path_signature(path / "session_state.json")
    registration = state, path_signature(path / "agents")
    lifecycles = []
    for child in running:
        marker = child / "agent_lifecycle.json"
        live = live_agent_lifecycle(marker)
        lifecycles.append((child, path_signature(marker), live.get("state") if live else None))
    return path, selected_index, registration, tuple(lifecycles)


AgentMetadataCache = dict[Path, tuple[tuple[object, ...], dict[str, Any]]]


def agent_child_entries(
    path: Path,
    fallback: dict[Path, dict[str, Any]],
    candidates: set[Path] | None,
    cache: AgentMetadataCache,
    root_path: Path,
) -> tuple[list[AgentEntry], AgentMetadataCache]:
    """Live child entries under ``path`` and the cache pruned to them."""

    children = agent_child_paths(path, candidates)
    entries: list[AgentEntry] = []
    for child in children:
        metadata = cached_agent_metadata(cache, child, fallback.get(child))
        entries.append(
            AgentEntry(
                child,
                str(metadata.get("description") or f"child {child.name}"),
                str(metadata.get("agent_type") or "child"),
                str(metadata.get("state") or "running"),
            )
        )
    candidate_set = set(children)
    cache = {
        child: cached
        for child, cached in cache.items()
        if child == root_path or child in candidate_set
    }
    return [
        entry for entry in entries if entry.state not in _TERMINAL_AGENT_STATES
    ], cache


def cached_agent_metadata(
    cache: AgentMetadataCache, path: Path, fallback: dict[str, Any] | None = None
) -> dict[str, Any]:
    lifecycle_path = path / "agent_lifecycle.json"
    try:
        stat = lifecycle_path.stat()
        key: tuple[object, ...] = (1, stat.st_mtime_ns, stat.st_size, stat.st_ino)
    except OSError:
        # No lifecycle yet: the parent's marker, written later, supplies the label.
        try:
            stat = (path / "session_state.json").stat()
            key = (0, stat.st_mtime_ns, stat.st_size, stat.st_ino, fallback)
        except OSError:
            key = (0, 0, 0, 0, fallback)
    cached = cache.get(path)
    if cached is None or cached[0] != key:
        cached = (key, _durable_agent_metadata(path, fallback))
        cache[path] = cached
    return overlay_agent_progress(cached[1], live_agent_lifecycle(lifecycle_path))


def _has_owner(path: Path) -> bool:
    # A live owner rules out crash projection, so only orphans pay for the parent store.
    with session_root(path) as directory_fd:
        return execution_owner_state(directory_fd) is not None


def _read_agent_lifecycle(path: Path) -> dict[str, object] | None:
    try:
        lifecycle = read_agent_lifecycle(path / "agent_lifecycle.json")
        if not isinstance(lifecycle, dict):
            return None
        root = path.absolute()
        while root.parent.name == "agents":
            root = root.parent.parent
        if root != path.absolute() and lifecycle.get("state") in {"running", "idle", "parked", "finishing"} and not _has_owner(path):
            with ConversationStore(root.parent, session_id=root.name, _read_only=True, _must_exist=True) as parent:
                durable, _ = read_child_lifecycle(parent, path.absolute())
                if isinstance(durable, LoadedAgentLifecycle) and durable.value.get("state") == "suspended":
                    return durable.value
        return lifecycle
    except (ConversationIntegrityError, OSError, ValueError):
        return None



class TodoStateNotWritten(Exception):
    """The child directory exists, but its session_state.json does not yet."""


class AgentTodoSource:
    """Own one read-only child store and publish cached todo snapshots."""

    def __init__(self, path: Path, *, cwd: str) -> None:
        self.path = path
        self._cwd = cwd
        self._store: ConversationStore | None = None
        self._signature: tuple[int, int, int, int] | None = None
        self._snapshot: TodoSnapshot | None = None
        self._closed = False
        self._lock = threading.Lock()

    @staticmethod
    def _state_signature(path: Path) -> tuple[int, int, int, int]:
        stat = (path / "session_state.json").stat()
        return stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size

    def refresh(self) -> TodoSnapshot:
        """Refresh changed state while preserving a snapshot across replace races."""

        with self._lock:
            if self._closed:
                raise RuntimeError("agent todo source is closed")
            previous = self._snapshot
            try:
                return self._refresh_locked()
            except SessionFileReplaced:
                if previous is None:
                    raise
                return previous

    def _refresh_locked(self) -> TodoSnapshot:
        try:
            before = self._state_signature(self.path)
        except FileNotFoundError:
            if self.path.is_dir():
                raise TodoStateNotWritten() from None
            raise
        if self._store is None:
            store = ConversationStore(
                self.path.parent,
                session_id=self.path.name,
                cwd=self._cwd,
                _read_only=True,
                _observer_snapshot=True,
                _must_exist=True,
            )
            after = self._state_signature(self.path)
            if after != before:
                store.close()
                raise SessionFileReplaced("session state changed while opening")
            self._store = store
        elif before != self._signature:
            self._store.refresh_todo_state()
            after = self._state_signature(self.path)
            if after != before:
                raise SessionFileReplaced("session state changed while refreshing")
        snapshot = TodoSnapshot(
            tuple(self._store.todo_items()),
            self._store.todo_dismissed,
        )
        self._signature = before
        self._snapshot = snapshot
        return snapshot

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._store is not None:
                self._store.close()
            self._store = None
            self._snapshot = None


class AgentTodoControl:
    """Coalesce child todo storage refreshes and publish in-memory snapshots."""

    def __init__(self, *, cwd: str) -> None:
        self._cwd = cwd
        self._source: AgentTodoSource | None = None
        self._snapshot: TodoSnapshot | None = None
        self._snapshot_path: Path | None = None
        self._task: asyncio.Task[bool] | None = None
        self._pending_path: Path | None = None
        self._refresh_requested = False
        self._closed = False
        self._refresh_error_logged = False
        self._state_seen = False

    def snapshot(self, path: Path) -> TodoSnapshot | None:
        return self._snapshot if self._snapshot_path == path else None

    async def _refresh(self, path: Path | None) -> bool:
        if path is None:
            source, self._source = self._source, None
            if source is not None:
                await asyncio.to_thread(source.close)
            changed = self._snapshot is not None
            self._snapshot = None
            self._snapshot_path = None
            self._refresh_error_logged = False
            self._state_seen = False
            return changed
        if self._source is None or self._source.path != path:
            previous, self._source = self._source, None
            self._refresh_error_logged = False
            self._state_seen = False
            if previous is not None:
                await asyncio.to_thread(previous.close)
            if self._closed:
                return False
            self._source = AgentTodoSource(path, cwd=self._cwd)
        try:
            snapshot = await asyncio.to_thread(self._source.refresh)
        except TodoStateNotWritten:
            # A child without state yet has no todos. State that disappears
            # after it was seen is a real failure.
            if self._state_seen:
                snapshot = TodoSnapshot((), False, unavailable=True)
            else:
                snapshot = TodoSnapshot((), False)
        except (SessionError, ConversationIntegrityError, OSError) as error:
            if not self._refresh_error_logged:
                _LOGGER.warning("agent todo refresh failed for %s: %s", path, error)
                self._refresh_error_logged = True
            snapshot = TodoSnapshot((), False, unavailable=True)
        else:
            self._refresh_error_logged = False
            self._state_seen = True
        if self._closed:
            return False
        changed = snapshot != self._snapshot or path != self._snapshot_path
        self._snapshot = snapshot
        self._snapshot_path = path
        return changed

    def request(
        self, path: Path | None, invalidate: Callable[[], None] | None = None
    ) -> bool:
        """Coalesce refreshes onto one worker-backed task."""

        if self._closed:
            return False
        self._pending_path = path
        self._refresh_requested = True
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self._refresh_requested = False
            return asyncio.run(self._refresh(path))
        if self._task is not None and not self._task.done():
            return False

        async def run_pending() -> bool:
            changed = False
            while self._refresh_requested:
                requested = self._pending_path
                self._refresh_requested = False
                changed = await self._refresh(requested) or changed
            if changed and not self._closed and invalidate is not None:
                invalidate()
            return changed

        self._task = loop.create_task(run_pending())
        return False

    async def settle(self) -> None:
        """Wait until the current published snapshot is ready."""

        task = self._task
        if task is not None:
            await asyncio.shield(task)

    def clear(self, invalidate: Callable[[], None] | None = None) -> None:
        self._snapshot = None
        self._snapshot_path = None
        self.request(None, invalidate)

    async def close(self, deadline: float | None = None) -> None:
        if self._closed:
            return
        self._closed = True
        self._refresh_requested = False
        if deadline is None:
            deadline = time.monotonic() + SHUTDOWN_BUDGET_SECONDS
        tasks = (
            {self._task}
            if self._task is not None and not self._task.done()
            else set()
        )
        source, self._source = self._source, None
        self._snapshot = None
        self._snapshot_path = None
        await finish_cleanup_or_handoff(
            tasks,
            source.close if source is not None else None,
            deadline=deadline,
            label="agent todo",
        )


@dataclass(frozen=True, slots=True)
class AgentTailSnapshot:
    """One immutable active-branch projection from a child transcript."""

    entry_ids: tuple[str, ...]
    messages: tuple[tuple[str, dict[str, Any]], ...]
    unavailable_reason: str | None = None
    # Follow-ups sent to this child that its loop has not consumed yet.
    pending_prompts: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class AgentTranscriptTreeSnapshot:
    """A child transcript and every nested child referenced by its branch."""

    root: Path
    transcripts: tuple[tuple[Path, AgentTailSnapshot], ...]
    lifecycles: tuple[dict[str, object], ...] = ()

    def transcript(self, path: Path) -> AgentTailSnapshot | None:
        return next(
            (snapshot for candidate, snapshot in self.transcripts if candidate == path),
            None,
        )


class _TailNotResolved(Exception):
    """The bounded reverse scan needs the guarded full-read fallback."""


class _BoundedTailUnavailable(Exception):
    """The active tail cannot be resolved without an unbounded read."""


class _TranscriptSourceClosed(RuntimeError):
    """A selected refresh lost the race with source close."""


class AgentTranscriptSource:
    """Own child transcript storage and publish detached immutable snapshots.

    The source reverse-scans only the active branch tail and never retains a
    store or file descriptor between refreshes.
    Sources have an explicit lifetime: callers must close them and cannot
    refresh them after close.
    """

    def __init__(self, path: Path, *, message_limit: int = 64) -> None:
        self.path = path
        self._message_limit = message_limit
        self._snapshots: dict[Path, AgentTailSnapshot] = {}
        self._closed = False
        self._refresh_error_logged = False
        self._observer_movement_logged = False
        self._closed_refresh_logged = False

    def refresh(self, *, recursive: bool = False) -> AgentTranscriptTreeSnapshot:
        """Refresh this source. Calls are serialized across all TUI sources."""

        with _REFRESH_LOCK:
            if self._closed:
                if not self._closed_refresh_logged:
                    _LOGGER.warning(
                        "agent transcript refresh skipped: source closed (%s)", self.path
                    )
                    self._closed_refresh_logged = True
                raise _TranscriptSourceClosed("agent transcript source is closed")
            previous = self._snapshots.copy()
            try:
                try:
                    snapshot = self._refresh_locked(recursive=recursive)
                except ObserverSnapshotChanged:
                    # Discard partial tree updates and reopen through the same reader once.
                    self._snapshots = previous.copy()
                    snapshot = self._refresh_locked(recursive=recursive)
            except ObserverSnapshotChanged:
                self._snapshots = previous
                if not self._observer_movement_logged:
                    _LOGGER.warning(
                        "agent transcript moved during both refresh attempts (%s)", self.path
                    )
                    self._observer_movement_logged = True
                if previous:
                    return self._tree_snapshot()
                unavailable = AgentTailSnapshot((), (), _REFRESH_UNAVAILABLE)
                return AgentTranscriptTreeSnapshot(self.path, ((self.path, unavailable),))
            except SessionFileReplaced as error:
                if not previous:
                    raise
                self._snapshots = previous
                self._log_refresh_error(error, traceback=False)
                return self._tree_snapshot()
            self._refresh_error_logged = False
            self._observer_movement_logged = False
            return snapshot

    def close(self) -> None:
        """Close owned stores and make this source unusable."""

        with _REFRESH_LOCK:
            if self._closed:
                return
            self._closed = True
            self._snapshots.clear()

    def _refresh_locked(self, *, recursive: bool) -> AgentTranscriptTreeSnapshot:
        pending = [self.path]
        projected: list[tuple[Path, AgentTailSnapshot]] = []
        seen: set[Path] = set()
        while pending:
            path = pending.pop(0)
            if path in seen:
                continue
            seen.add(path)
            try:
                snapshot = self._refresh_path(path)
            except ObserverSnapshotChanged:
                raise
            except Exception as error:  # isolate nested transcripts
                if path == self.path:
                    raise
                snapshot = self._failed_path_snapshot(path, error)
            projected.append((path, snapshot))
            if recursive:
                pending.extend(
                    child
                    for child in _nested_child_paths(snapshot)
                    if child not in seen
                )
        lifecycles = tuple(
            lifecycle
            for path, _snapshot in projected
            if (lifecycle := _read_agent_lifecycle(path)) is not None
        )
        return AgentTranscriptTreeSnapshot(self.path, tuple(projected), lifecycles)

    def _refresh_path(self, path: Path) -> AgentTailSnapshot:
        try:
            entries = _read_active_message_tail(path, self._message_limit)
        except _BoundedTailUnavailable:
            snapshot = AgentTailSnapshot((), (), _BOUNDED_UNAVAILABLE)
            self._snapshots[path] = snapshot
            return snapshot
        snapshot = self._project(path, entries)
        self._snapshots[path] = snapshot
        return snapshot

    def _project(
        self, path: Path, entries: Sequence[ConversationEntry]
    ) -> AgentTailSnapshot:
        message_entries = [entry for entry in entries if entry.type == "message"]
        message_entries = message_entries[-self._message_limit :]
        entry_ids = tuple(entry.id for entry in message_entries)
        previous = self._snapshots.get(path)
        previous_by_id = dict(previous.messages) if previous is not None else {}
        messages: list[tuple[str, dict[str, Any]]] = []
        for entry in message_entries:
            message = entry.data.get("message")
            if not isinstance(message, dict):
                continue
            if is_passive_harness_message(message):
                continue
            retained = previous_by_id.get(entry.id)
            messages.append(
                (entry.id, retained if retained == message else copy.deepcopy(message))
            )
        acknowledged = {
            entry.data.get("prompt_id")
            for entry in entries
            if entry.type == "pending_prompt_ack"
        }
        pending_entries = tuple(
            entry
            for entry in entries
            if entry.type == "pending_prompt" and entry.id not in acknowledged
        )
        pending_prompts = tuple(
            str(entry.data.get("text", "")) for entry in pending_entries
        )
        return AgentTailSnapshot(
            entry_ids,
            tuple(messages),
            pending_prompts=pending_prompts,
        )

    def _tree_snapshot(self) -> AgentTranscriptTreeSnapshot:
        items = tuple(self._snapshots.items())
        lifecycles = tuple(
            lifecycle
            for path, _snapshot in items
            if (lifecycle := _read_agent_lifecycle(path)) is not None
        )
        return AgentTranscriptTreeSnapshot(self.path, items, lifecycles)

    def _log_refresh_error(self, error: Exception, *, traceback: bool) -> None:
        if self._refresh_error_logged:
            return
        if isinstance(error, TranscriptLoadError):
            _LOGGER.warning("agent transcript refresh failed: %s", error)
        else:
            _LOGGER.warning(
                "agent transcript refresh failed for %s: %s",
                self.path,
                error,
                exc_info=error if traceback else None,
            )
        self._refresh_error_logged = True

    def _failed_path_snapshot(
        self, path: Path, error: Exception
    ) -> AgentTailSnapshot:
        if not isinstance(error, TranscriptLoadError):
            try:
                ConversationStore(
                    path.parent,
                    session_id=path.name,
                    _read_only=True,
                    _observer_snapshot=True,
                    _must_exist=True,
                ).close()
            except TranscriptLoadError as diagnosis:
                error = diagnosis
            except Exception:  # noqa: BLE001,S110 - preserve original failure
                pass
        self._log_refresh_error(error, traceback=True)
        reason = (
            (
                f"{error}; run {command}"
                if error.repair_available
                and (command := repair_command_for_child_path(path))
                else str(error)
            )
            if isinstance(error, TranscriptLoadError)
            else _REFRESH_UNAVAILABLE
        )
        snapshot = AgentTailSnapshot((), (), reason)
        self._snapshots[path] = snapshot
        return snapshot

    def _failed_snapshot(self, error: Exception) -> AgentTranscriptTreeSnapshot:
        snapshot = self._failed_path_snapshot(self.path, error)
        return AgentTranscriptTreeSnapshot(self.path, ((self.path, snapshot),))


def _read_active_message_tail(path: Path, limit: int) -> tuple[ConversationEntry, ...]:
    """Read a bounded active-branch message tail without retaining a store."""

    if limit < 1:
        return ()
    conversation_path = path / "conversation.jsonl"
    with session_directory(path.parent, path.name) as (_, directory_fd):
        try:
            fd = open_session_file(directory_fd, "conversation.jsonl", os.O_RDONLY)
        except FileNotFoundError as exc:
            raise ConversationIntegrityError(
                f"conversation file is missing: {conversation_path}"
            ) from exc
        try:
            size = os.fstat(fd).st_size
            if size and os.pread(fd, 1, size - 1) != b"\n":
                raise SessionFileReplaced("conversation changed while refreshing")
            try:
                return _reverse_scan_message_tail(fd, size, limit)
            except _TailNotResolved:
                pass
        finally:
            os.close(fd)

    if size > _MAX_FULL_FALLBACK_BYTES:
        raise _BoundedTailUnavailable
    store = ConversationStore(
        path.parent,
        session_id=path.name,
        _read_only=True,
        _observer_snapshot=True,
        _must_exist=True,
    )
    try:
        messages = [
            entry for entry in tuple(store.entry(ref) for ref in store.branch_refs()) if entry.type == "message"
        ]
        return tuple(messages[-limit:])
    finally:
        store.close()


def _reverse_scan_message_tail(
    fd: int, size: int, limit: int
) -> tuple[ConversationEntry, ...]:
    expected_id: str | None = None
    messages: list[ConversationEntry] = []
    saw_entry = False
    for raw in _reverse_lines(fd, size, _MAX_REVERSE_SCAN_BYTES):
        row = load_session_json(raw)
        if not isinstance(row, dict):
            raise ConversationIntegrityError("conversation row is not an object")
        if row.get("type") == "header":
            if not saw_entry:
                return ()
            if expected_id is not None:
                raise _TailNotResolved
            break
        entry = ConversationEntry.from_dict(row)
        if not saw_entry:
            saw_entry = True
            expected_id = entry.id
        if entry.id != expected_id:
            continue
        if entry.type == "message":
            messages.append(entry)
            if len(messages) == limit:
                return tuple(reversed(messages))
        expected_id = entry.parent_id
        if expected_id is None:
            return tuple(reversed(messages))
    if expected_id is not None:
        raise _TailNotResolved
    if not saw_entry:
        raise ConversationIntegrityError("conversation file is empty")
    return tuple(reversed(messages))


def _reverse_lines(fd: int, size: int, max_bytes: int) -> Iterator[bytes]:
    position = size
    suffix = b""
    scanned = 0
    while position:
        read_size = min(_REVERSE_READ_BYTES, position)
        position -= read_size
        chunk = os.pread(fd, read_size, position)
        if len(chunk) != read_size:
            raise ConversationIntegrityError("conversation file changed while reading")
        scanned += len(chunk)
        if scanned > max_bytes:
            raise _TailNotResolved
        parts = (chunk + suffix).split(b"\n")
        suffix = parts[0]
        for line in reversed(parts[1:]):
            if line:
                yield line
    if suffix:
        yield suffix


def refresh_agent_transcripts(
    sources: Iterable[tuple[AgentTranscriptSource, bool]],
) -> list[AgentTranscriptTreeSnapshot | None]:
    """Refresh several sources serially, with no snapshot for closed sources."""

    snapshots: list[AgentTranscriptTreeSnapshot | None] = []
    for source, recursive in sources:
        try:
            snapshots.append(source.refresh(recursive=recursive))
        except _TranscriptSourceClosed:
            snapshots.append(None)
        except Exception as error:  # noqa: BLE001 - isolate each source
            snapshots.append(source._failed_snapshot(error))
    return snapshots


def _nested_child_paths(snapshot: AgentTailSnapshot) -> list[Path]:
    paths: list[Path] = []
    for _entry_id, message in snapshot.messages:
        result = message.get("tool_result")
        structured = result.get("structured_content") if isinstance(result, dict) else None
        child = structured.get("child_session_path") if isinstance(structured, dict) else None
        if isinstance(child, str) and child:
            paths.append(Path(child))
    return paths


async def refresh_agent_cards(cards: Iterable[Any]) -> list[bool]:
    """Refresh eligible card snapshots in one serialized worker call."""

    card_list = list(cards)
    eligible = [
        (card, source)
        for card in card_list
        if card.refresh_eligible and (source := card.transcript_source) is not None
    ]
    if not eligible:
        return [False] * len(card_list)
    import asyncio

    snapshots = await asyncio.to_thread(
        refresh_agent_transcripts,
        [(source, True) for _, source in eligible],
    )
    changes: dict[int, bool] = {}
    for (card, source), snapshot in zip(eligible, snapshots):
        if snapshot is None or card.transcript_source is not source or not card.refresh_eligible:
            continue
        try:
            changes[id(card)] = card.apply_transcript_snapshot(snapshot)
        except Exception as error:  # noqa: BLE001 - keep later cards refreshing
            await asyncio.to_thread(source._failed_snapshot, error)
            changes[id(card)] = False
    return [changes.get(id(card), False) for card in card_list]

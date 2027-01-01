"""Store side of the history index: page and approval reads, readiness
catch-up, and the one background owner that rebuilds a lost sidecar."""

from __future__ import annotations

import asyncio
import fcntl
import os
import threading
from collections.abc import Callable, Iterable, Mapping
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from ...agent.receipt import encode_json
from ...protocol.types import ToolCall
from ...storage_format import StorageFeature, feature_enabled
from .. import session_files
from ..checkpoints import ConversationEntry, ConversationIntegrityError
from ..session_execution import RUNTIME_LEASE_NAME, OwnerHint, SessionExecutionLease
from ..session_files import SessionError, SessionInUseError
from ..transcript_recovery import recovery_status
from . import _row_history
from ._history_index import (
    HistoryIndex,
    HistoryIndexError,
    HistoryIndexUnavailableError,
    IndexedHistoryPage,
    IndexedPendingApprovalPage,
    RebuildSource,
    StaleHistorySnapshot,
    _tool_call_entry,
)

_HISTORY_PAGE_ATTEMPTS = 16

if TYPE_CHECKING:
    from ._store import ConversationStore


def rebuild_history_index(store: ConversationStore) -> None:
    """Rebuild the sidecar from resident rows; runs only on the rebuild thread."""
    writer = store._new_persistent_durable_writer()
    try:
        with writer._append_lock():
            rows = writer._resident_rows
            writer._sync_history_index(rows.stream_rows(rows.rows))
    finally:
        writer.close()


def catch_up_history(path: Path, directory_fd: int) -> bool | None:
    """Catch a store's lagging index up to its committed log, without opening a runtime.

    None means temporary lock contention: an append or snapshot holder is
    active. False means the source is unavailable or corrupt. The read-only
    observer parses the whole log before any lock, as observers always may,
    so the locks are held only to read and validate the bytes appended since
    and to write the index. Lock order is the runtime lease, then ``.lock``,
    both non-blocking. A finished store (free runtime lease) gets the missing
    suffix, or a revalidating rebuild when its index does not extend; only
    that rebuild holds the lease for O(transcript) SQLite work. A live store's
    runtime keeps its lease: then ``.lock`` alone stops its appends, and only
    the rows its existing index is missing are added, so the owner's own
    update finds a contiguous index or one already at its facts. Hold the
    locks through validation and publication; a momentary observation that a
    writer is absent is not sufficient.
    """
    from ._store import ConversationStore

    session_files.require_off_loop_lock("history catch-up")
    directory = os.fstat(directory_fd)
    try:
        observer = ConversationStore(
            path.parent, session_id=path.name, _read_only=True, _must_exist=True,
            _expected_directory=directory,
        )
    except (HistoryIndexError, OSError, ValueError, KeyError, TypeError):
        return False
    with observer, ExitStack() as locks:
        finished = True
        for name in (RUNTIME_LEASE_NAME, ".lock"):
            try:
                fd = session_files.open_session_file(directory_fd, name, os.O_RDWR)
            except (OSError, ValueError):
                return False
            locks.callback(os.close, fd)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                if name != RUNTIME_LEASE_NAME:
                    return None
                finished = False  # A live runtime: suffix only, under .lock.
            except OSError:
                return False
        if not finished and not session_files.regular_file_exists(directory_fd, HistoryIndex._NAME):
            return None  # A live owner rebuilds its own lost index.
        try:
            observer._load()  # Loaded: reads and validates only the new bytes.
            index = HistoryIndex(path, observer.directory_fd)
            try:
                caught_up = index.catch_up_validated(
                    observer._history_index_facts(), observer._resident_rows.lazy_branch()
                )
                if finished and not caught_up:
                    _sync_validated_history(observer, index)
                return index.available
            finally:
                index.close()
        except (HistoryIndexError, OSError, ValueError, KeyError, TypeError):
            return False


def _sync_validated_history(store: ConversationStore, index: HistoryIndex) -> None:
    refs = store._resident_rows.resident_refs()
    index.sync_validated(
        store._history_index_facts(), refs,
        lambda: store._resident_rows.stream_validated_rows(refs),
    )


def _run(store: ConversationStore) -> None:
    try:
        rebuild_history_index(store)
    except Exception:  # noqa: BLE001 -- derived state; the next read schedules again
        store._history_index._mark_unavailable()
    finally:
        with store._history_rebuild_lock:
            store._history_rebuild = None


def _catch_up_after_unlock(
    store: ConversationStore, index: HistoryIndex, cancel: threading.Event | None
) -> bool:
    """Catch the writable store's sidecar up to its log; False sends the
    caller to the shared background rebuild.

    Each try snapshots under ``.lock`` and catches up after it, like a
    commit's derived update; a raced try adds only the new suffix next time.
    """
    for _attempt in range(_HISTORY_PAGE_ATTEMPTS):
        if index._rebuilds_cancelled:
            return False  # the store is closing
        if cancel is not None and cancel.is_set():
            break
        with store._append_excluded():
            facts = store._history_index_facts()
            generation = index.generation
            branch = store._resident_rows.lazy_branch()
        caught_up = index.update_after_unlock(store.directory_fd, facts, generation, branch)
        if caught_up is not None:
            return caught_up
    # Appends kept racing, or the reader was cancelled: one catch-up under
    # .lock cannot race, and the suffix it adds is small.
    with store._append_excluded():
        return index.catch_up_validated(
            store._history_index_facts(), store._resident_rows.lazy_branch()
        )


def history_index_ready(
    store: ConversationStore, cancel: threading.Event | None = None
) -> bool:
    """Make the sidecar current without a full rebuild on the reader's thread.

    A writer appends only the rows the index missed. Anything more starts, or
    joins, the store's one background rebuild, and the reader answers from
    resident rows until the rebuild installs the sidecar.
    """
    index = store._history_index
    if index.available:
        return True
    with store._history_rebuild_lock:
        settled = store._history_index_owner and not store._history_rebuild_open
        if store._history_rebuild is not None or settled or store._closing or store._closed:
            return False
        if store._read_only:
            return False  # an observer never schedules a rebuild
        if _catch_up_after_unlock(store, index, cancel):
            return True
        if store._history_rebuild_open and not index._rebuilds_cancelled:
            store._history_rebuild = threading.Thread(
                target=_run,
                args=(store,),
                name=f"zeta-history-rebuild-{store.session_id}",
                daemon=True,
            )
            store._history_rebuild.start()
    return False


def join_history_index(
    store: ConversationStore, cancel: threading.Event | None = None
) -> bool:
    """Wait for the store's one rebuild instead of starting a second one."""
    if history_index_ready(store, cancel):
        return True
    rebuild = store._history_rebuild
    while rebuild is not None and rebuild.is_alive():
        if cancel is not None and cancel.is_set():
            return False
        rebuild.join(0.05)
    return history_index_ready(store, cancel)


def refill_observer_index(store: ConversationStore) -> bool:
    """Refill a missing or stale sidecar for an index-only observer read.

    The refill is a short-lived normal owner: it takes ``runtime.lease`` the
    way a writable open does, refusing any owner (this process's included),
    and the writable open rebuilds the sidecar under ``.lock`` from the log it
    reads itself, exactly like every other owner open. It runs only when the
    observer's snapshot is the whole current log, so a stale snapshot or a
    torn tail never sends it to a writer. A refused lease or a failed open
    leaves the read retryable. Its owner record is marked ``refill``: an
    off-loop opener of the closed session waits it out instead of refusing,
    and it never makes a retention planner yield. Plain observer opens never call this.
    """
    try:
        if not store._facts_describe_resident_log(store._history_index_facts()):
            return False
        lease = SessionExecutionLease.acquire(
            store.directory_fd,
            session_id=store.session_id,
            owner=OwnerHint("serve", refill=True),
            require_unowned=True,
            home=store._storage_lease.home,
        )
    except (SessionInUseError, OSError):
        return False
    try:
        owner = type(store)(
            store.root_dir,
            session_id=store.session_id,
            _must_exist=True,
            _storage_lease=store._storage_lease,
            _execution_lease=lease,
            _mutation_target=True,
        )
    except (SessionError, ConversationIntegrityError, OSError):
        return False
    else:
        try:
            return owner._history_index.available
        finally:
            owner.close()
    finally:
        lease.close()


def settle_history_rebuild(store: ConversationStore) -> None:
    """Cancel rebuilds and reader catch-ups, stop scheduling, then join the
    running rebuild. Cancel comes first: a reader holds the rebuild lock
    across its catch-up tries and stops at the next one."""
    store._history_index.cancel_rebuilds()
    with store._history_rebuild_lock:
        store._history_rebuild_open = False
        rebuild = store._history_rebuild
    if rebuild is not None:
        rebuild.join()


def _read_stable_page(
    store: ConversationStore,
    index: HistoryIndex,
    request: Mapping[str, object],
    read: Callable[[object, object], IndexedHistoryPage],
    ready: Callable[[ConversationStore], bool],
) -> IndexedHistoryPage | None:
    """Read one index page, or None while the sidecar cannot answer it."""
    attempts = _HISTORY_PAGE_ATTEMPTS if "end" in request else 1
    for attempt in range(attempts):
        try:
            if not store._read_only and not ready(store):
                return None
            facts = store._history_index_facts()
            page = read(request, facts)
        except (StaleHistorySnapshot, HistoryIndexUnavailableError):
            index._mark_unavailable()
            if store._read_only or attempt == attempts - 1:
                return None
            continue
        if store._history_index_facts() == facts:
            return page
        if store._read_only or attempt == attempts - 1:
            return None
        index._mark_unavailable()
    return None


def _decide_approval(
    store: ConversationStore, index_query: object, resident: object
) -> object:
    """Answer an approval read from the index when its facts match, else from
    the resident active branch.

    The seam never rebuilds the sidecar and never marks it unavailable: a
    closed, read-only, or index-less store, an unavailable index (any on-loop
    append marks it so), or a facts change around the query all fall back to
    ``resident``, the O(1) memoized in-memory projection. The async caller has
    already run ``_sync_log_without_waiting`` so resident is current. The
    sidecar rebuild belongs to the history-page path (``_read_stable_page``),
    not to an approval read on the hot loop.
    """
    index = store._history_index
    if store._closed or store._read_only or index is None or not index.available:
        return resident()
    facts = store._history_index_facts()
    try:
        result = index_query(index, facts)
    except (StaleHistorySnapshot, HistoryIndexUnavailableError, OSError):
        return resident()
    if store._history_index_facts() == facts:
        return result
    return resident()


class HistoryPageStoreMixin:
    def slash_status_projection(
        self: ConversationStore,
    ) -> tuple[int, int, tuple[object, ...]] | None:
        index = self._history_index
        return index.status_projection if index is not None and index.available else None

    def _refresh_repair_generation(self: ConversationStore) -> None:
        record = recovery_status(self.directory_fd, self._repair_target).latest_committed
        self._repair_generation = record.quarantine_id if record is not None else None

    def _initialize_history_index(
        self: ConversationStore, *, observer: bool
    ) -> None:
        if self._history_index is None:
            self._history_index = HistoryIndex(
                self.session_dir, self.directory_fd, observer=observer
            )
        try:
            if not self._history_index_owner or observer:
                return
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                pass
            else:
                self._history_index._mark_unavailable()
                return
            try:
                self._sync_history_index(
                    self.entry(ref) for ref in self.branch_refs()
                )
            except (OSError, HistoryIndexError):
                self._history_index._mark_unavailable()
        finally:
            # Rows the open's full load kept serve only this first sync.
            self._keep_decoded_for_index = False
            self._resident_rows.drop_decoded()

    def _history_index_facts(self: ConversationStore) -> dict[str, object]:
        stat = os.stat(
            "conversation.jsonl", dir_fd=self.directory_fd, follow_symlinks=False
        )
        last = self.entry(self._resident_rows.rows[-1]) if self._resident_rows.rows else None
        return {
            "cwd": self.cwd,
            "st_dev": stat.st_dev,
            "st_ino": stat.st_ino,
            "byte_boundary": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "ctime_ns": stat.st_ctime_ns,
            "last_seq": last.seq if last else 0,
            "last_id": last.id if last else None,
            "last_parent": last.parent_id if last else None,
            "prefix_digest": self._entry_prefix_digest.hex(),
            "prefix_fingerprint": self._log_prefix_fingerprint.hex(),
            "repair_generation": self._repair_generation,
        }

    def _facts_describe_resident_log(
        self: ConversationStore, facts: Mapping[str, object]
    ) -> bool:
        """Whether ``facts`` read live from disk name the log the resident rows came from."""
        return (
            (facts["st_dev"], facts["st_ino"], facts["ctime_ns"]) == self._log_identity
            and facts["byte_boundary"] == self._log_offset
            and facts["mtime_ns"] == self._log_mtime_ns
        )

    def _sync_history_index(
        self: ConversationStore, entries: Iterable[ConversationEntry]
    ) -> None:
        if self._history_index is None:
            return
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            _sync_validated_history(self, self._history_index)
        else:
            self._history_index._mark_unavailable()

    def _apply_history_index_entries(
        self: ConversationStore, entries: tuple[ConversationEntry, ...], *,
        rebuild_unavailable: bool = True,
    ) -> None:
        if self._history_index is None or not entries:
            return
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            self._history_index._mark_unavailable()
            return
        digest = self._entry_prefix_digest
        for entry in entries:
            digest = self._next_entry_prefix_digest(
                digest, encode_json(entry.to_dict()) + b"\n"
            )
        # Facts, generation and the pinned branch are taken under the append
        # lock; the sidecar and status writes run after it is released.
        index = self._history_index
        # The file stat is post-write, but the resident row and digest still
        # describe the validated predecessor. Only its stable identity and
        # validated row facts can prove that the index is safe to extend.
        before = self._history_index_facts()
        last = entries[-1]
        facts = {
            **before,
            "last_seq": last.seq,
            "last_id": last.id,
            "last_parent": last.parent_id,
            "prefix_digest": digest.hex(),
        }
        resident = self._resident_rows
        rows, count = resident.rows, len(resident.rows)
        update = partial(
            index.update_after_unlock,
            self.directory_fd,
            facts,
            index.generation,
            resident.lazy_branch(entries, tail_validated=True),
            entries,
            predecessor=before,
            catch_up=rebuild_unavailable,
            # Append only the rows an on-loop append left out; a fork, repair, or other writer rebuilds.
            rebuild=(
                RebuildSource(before, lambda: tuple(rows[:count]), resident.stream_validated_rows)
                if rebuild_unavailable
                else None
            ),
        )
        self._after_append_unlock(update)

    @property
    def repair_generation(self: ConversationStore) -> str | None:
        return self._repair_generation

    async def approval_state(
        self, request_id: str
    ) -> tuple[ToolCall, str | None] | None:
        if not self._closed:
            self._sync_log_without_waiting()

        def index_query(index: HistoryIndex, facts: Mapping[str, object]) -> object:
            result = index.approval_state(facts, request_id)
            return (
                None
                if result is None
                else (ToolCall.from_dict(dict(result.tool_call)), result.decision)
            )

        return await self._to_thread_store(
            lambda: _decide_approval(
                self,
                index_query,
                lambda: self.approval_state_now(request_id),
            )
        )

    async def approval_state_fresh(
        self, request_id: str
    ) -> tuple[ToolCall, str | None] | None:
        """``approval_state`` for a hot poll: the resident projection after a
        non-blocking log sync, with no thread hop and no sqlite connection.

        ``_decide_approval`` uses the index only when its facts equal this
        store's resident facts, so both describe the same log and give the same
        answer. Rebalancing evicts payloads, never row refs; an evicted approval
        payload is decoded again from the log. If that decode fails (the log
        was replaced), this falls back to the index read.
        """
        if not self._closed:
            self._sync_log_without_waiting()
        try:
            return self.approval_state_now(request_id)
        except (StaleHistorySnapshot, OSError):
            return await self.approval_state(request_id)

    async def approval_resolution(self, request_id: str) -> Mapping[str, str] | None:
        if not self._closed:
            self._sync_log_without_waiting()

        def index_query(index: HistoryIndex, facts: Mapping[str, object]) -> object:
            result = index.approval_resolution(facts, request_id)
            return None if result is None else result.data

        return await self._to_thread_store(
            lambda: _decide_approval(
                self,
                index_query,
                lambda: self.approval_resolution_now(request_id),
            )
        )

    async def pending_approval_page(
        self, after_seq: int = 0, limit: int = HistoryIndex.PAGE_LIMIT
    ) -> IndexedPendingApprovalPage:
        if not self._closed:
            self._sync_log_without_waiting()
        return await self._to_thread_store(
            lambda: _decide_approval(
                self,
                lambda index, facts: index.pending_approval_page(
                    facts, after_seq, limit
                ),
                lambda: self._resident_pending_approval_page(after_seq, limit),
            )
        )

    def tui_history_search(
        self: ConversationStore,
        query: str,
        *,
        limit: int = 200,
        cancel: threading.Event | None = None,
    ) -> tuple[tuple[str, int], ...]:
        index = self._history_index
        if self._closed or index is None:
            return ()
        for _attempt in range(_HISTORY_PAGE_ATTEMPTS):
            try:
                # A search needs every row, so it has no resident answer.
                if not join_history_index(self, cancel):
                    return ()
                result, stored = index.tui_search(query, limit, cancel)
            except (StaleHistorySnapshot, HistoryIndexUnavailableError):
                index._mark_unavailable()
                if self._read_only:
                    return ()
                continue
            # The catch-up above indexed every row that existed when the search
            # began. Rows appended since only extend the searched sidecar, so
            # the result stands for that snapshot; any other change retries.
            if index.extends_to(
                stored, self._history_index_facts(), self._resident_rows.lazy_branch()
            ):
                return result
            index._mark_unavailable()
        return ()

    def _tui_dependency(
        self: ConversationStore,
        read: Callable[[HistoryIndex, Mapping[str, object]], ConversationEntry | None],
        resident: Callable[[ConversationEntry], ConversationEntry | None],
        before_seq: int,
        ref_type: str = "message",
    ) -> ConversationEntry | None:
        index = self._history_index
        if self._closed or index is None or (self._read_only and not index.available):
            return None
        for _attempt in range(2):
            try:
                if not history_index_ready(self):
                    break
                facts = self._history_index_facts()
                dependency = read(index, facts)
            except (StaleHistorySnapshot, HistoryIndexUnavailableError):
                index._mark_unavailable()
                if self._read_only:
                    return None
                continue
            if self._history_index_facts() == facts:
                return dependency
        if self._read_only:
            return None
        return self._resident_dependency(resident, before_seq, ref_type)

    def _resident_dependency(
        self: ConversationStore,
        resident: Callable[[ConversationEntry], ConversationEntry | None],
        before_seq: int,
        ref_type: str = "message",
    ) -> ConversationEntry | None:
        # shortcut: scans back to the nearest match, O(branch) only when none exists.
        for ref in reversed(self.branch_refs()):
            if ref.seq < before_seq and ref.type == ref_type:
                dependency = resident(self.entry(ref))
                if dependency is not None:
                    return dependency
        return None

    def tui_user_dependency(
        self: ConversationStore, before_seq: int
    ) -> ConversationEntry | None:
        return self._tui_dependency(
            lambda index, facts: index.user_dependency(before_seq, facts),
            lambda entry: entry if _row_history.is_user_dependency(entry) else None,
            before_seq,
        )

    def tui_tool_call_dependency(
        self: ConversationStore, call_id: str, before_seq: int
    ) -> ConversationEntry | None:
        def resident(entry: ConversationEntry) -> ConversationEntry | None:
            call = _row_history.tool_call_in(entry, call_id)
            return None if call is None else _tool_call_entry(
                entry.seq, entry.id, entry.parent_id, entry.lane, call
            )

        return self._tui_dependency(
            lambda index, facts: index.tool_call_dependency(call_id, before_seq, facts),
            resident,
            before_seq,
        )

    def fleet_notification_dependency(
        self: ConversationStore, notification_id: str, before_seq: int
    ) -> ConversationEntry | None:
        """A branch-local delivery marker can refer to a root-scoped admission."""
        if notification_id in self._delivery_fold.fleet_notification_ids:
            ref = self._resident_rows.row_by_id(notification_id)
            if ref is not None and ref.seq < before_seq:
                return self.entry(ref)
        return None

    def tui_notification_dependency(
        self: ConversationStore, notification_id: str, before_seq: int
    ) -> ConversationEntry | None:
        """The notification a delivery marker row settles, for its card."""
        if fleet := self.fleet_notification_dependency(notification_id, before_seq):
            return fleet
        return self._tui_dependency(
            lambda index, facts: index.notification_dependency(notification_id, before_seq, facts),
            lambda entry: entry if entry.id == notification_id else None,
            before_seq,
            "notification",
        )

    def tui_approval_call(
        self: ConversationStore, request_id: str, before_seq: int
    ) -> Mapping[str, object] | None:
        """The tool call an approval resolution row settles, for its row text."""

        def resident(entry: ConversationEntry) -> Mapping[str, object] | None:
            return next(
                (
                    request["tool_call"]
                    for request in entry.data.get("approval_requests", ())
                    if request["request_id"] == request_id
                ),
                None,
            )

        return self._tui_dependency(
            lambda index, facts: index.approval_call(request_id, facts),
            resident,
            before_seq,
        )

    def _resident_tui_page(
        self: ConversationStore, request: Mapping[str, object]
    ) -> IndexedHistoryPage | None:
        """The TUI page the index would return, read from resident rows."""
        refs = self.branch_refs()
        total = int(request.get("end", len(refs)))
        if not 0 <= total <= len(refs):
            return None
        start, stop = self._history_index._page_bounds(request, total)
        return IndexedHistoryPage(
            tuple((self.entry(ref),) for ref in refs[start:stop]),
            start,
            total,
            {},
            refs[total - 1].id if total else None,
            self._repair_generation,
        )

    def tui_history_index_page(
        self: ConversationStore, request: Mapping[str, object]
    ) -> IndexedHistoryPage | None:
        index = self._history_index
        if self._closed:
            return None
        if index is None:
            return None
        association = feature_enabled(
            self._storage_lease.observed_epoch, StorageFeature.NOTIFICATION_CONTEXT_TERMINAL_ASSOCIATION,
        ) and any(ref.type == "notification_context_registered" for ref in self._resident_rows.rows)
        page = _read_stable_page(
            self, index, request, index.tui_page, join_history_index if association else history_index_ready,
        )
        if page is None and not self._read_only and not association:
            page = self._resident_tui_page(request)
        return (
            _row_history.overlay_resident_entries(self, page)
            if page is not None
            else None
        )

    def history_index_page(
        self: ConversationStore, request: Mapping[str, object]
    ) -> IndexedHistoryPage | None:
        """Read one stable derived page, or defer to the resident projection.

        Serve groups are numbered over the whole branch, so no resident page is
        bounded: this read joins the store's background rebuild. An observer
        of a session with no owner refills a missing or stale sidecar.
        """
        index = self._history_index
        if self._closed:
            return None
        if index is None:
            return None
        page = _read_stable_page(
            self, index, request, index.page, join_history_index
        )
        if page is None and self._read_only and refill_observer_index(self):
            page = _read_stable_page(
                self, index, request, index.page, join_history_index
            )
        return (
            _row_history.overlay_resident_entries(self, page)
            if page is not None
            else None
        )

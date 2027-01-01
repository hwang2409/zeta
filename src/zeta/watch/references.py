"""Root-local references for the original watch owner and its child sources."""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from collections import OrderedDict
from collections.abc import Iterator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from typing import Any

from ..core.agent_state import LoadedAgentLifecycle, read_agent_lifecycle_state
from ..core.session_files import (
    atomic_publish_file,
    child_directory,
    open_session_file,
    read_session_file,
    reference_publication,
    session_directory,
)
from ..core.store._child_runs import child_run_segments, verify_child_run_directory
from ..core.store._log import PREFIX_FINGERPRINT_BYTES
from ..locking import domain_authority
from ..session_incarnation import SessionOwner, current_owner
from ..storage_format import ACCEPTED_KEY_SETS, WriterLease
from .ledger import Ledger, Record

_NAME = "watch-refs.json"
_MAX_REFS = 2048
_MAX_BYTES = 1 << 20
_ID = re.compile(r"[0-9a-f]{32}")
_MAX_ACCEPTED_CACHE = 128
_ACCEPTED_CACHE_LOCK = threading.Lock()
_ACCEPTED_CACHE: OrderedDict[
    tuple[str, str, str, str | None],
    tuple[TranscriptRevision, frozenset[str]],
] = OrderedDict()
_ACCEPTED_IN_FLIGHT: dict[
    tuple[tuple[str, str, str, str | None], TranscriptRevision],
    threading.Event,
] = {}


@dataclass(frozen=True, slots=True)
class TranscriptRevision:
    """Exact durable identity and tail content fingerprint of one transcript file."""

    directory_identity: tuple[int, int]
    log_identity: tuple[int, int, int]
    log_offset: int
    log_mtime_ns: int
    prefix_fingerprint: bytes


@dataclass(frozen=True, slots=True)
class ResidentAcceptedSnapshot:
    """An immutable resident fold snapshot pinned to its synchronized log revision."""

    revision: TranscriptRevision
    accepted: frozenset[str]


def _read_transcript_revision(directory_fd: int) -> tuple[os.stat_result, TranscriptRevision | None]:
    """Read bounded stat + tail fingerprint for ``conversation.jsonl`` in ``directory_fd``."""
    dir_stat = os.fstat(directory_fd)
    conv_fd = open_session_file(directory_fd, "conversation.jsonl", os.O_RDONLY)
    try:
        before = os.fstat(conv_fd)
        length = min(before.st_size, PREFIX_FINGERPRINT_BYTES)
        tail = os.pread(conv_fd, length, before.st_size - length) if length else b""
        after = os.fstat(conv_fd)
    finally:
        os.close(conv_fd)
    if (
        len(tail) != length
        or (before.st_dev, before.st_ino, before.st_ctime_ns, before.st_size, before.st_mtime_ns)
        != (after.st_dev, after.st_ino, after.st_ctime_ns, after.st_size, after.st_mtime_ns)
    ):
        return dir_stat, None
    return dir_stat, TranscriptRevision(
        directory_identity=(dir_stat.st_dev, dir_stat.st_ino),
        log_identity=(before.st_dev, before.st_ino, before.st_ctime_ns),
        log_offset=before.st_size,
        log_mtime_ns=before.st_mtime_ns,
        prefix_fingerprint=hashlib.blake2b(tail, digest_size=16).digest(),
    )


def _validated_revision(store: Any) -> TranscriptRevision | None:
    directory_identity = getattr(store, "directory_identity", None)
    log_identity = getattr(store, "_log_identity", None)
    log_offset = getattr(store, "_log_offset", None)
    log_mtime_ns = getattr(store, "_log_mtime_ns", None)
    prefix_fingerprint = getattr(store, "_log_prefix_fingerprint", None)
    if (
        directory_identity is None
        or log_identity is None
        or log_offset is None
        or log_mtime_ns is None
        or prefix_fingerprint is None
    ):
        return None
    return TranscriptRevision(
        directory_identity=directory_identity,
        log_identity=log_identity,
        log_offset=log_offset,
        log_mtime_ns=log_mtime_ns,
        prefix_fingerprint=prefix_fingerprint,
    )


def _cached_accepted(
    key: tuple[str, str, str, str | None], revision: TranscriptRevision,
) -> frozenset[str] | None:
    with _ACCEPTED_CACHE_LOCK:
        entry = _ACCEPTED_CACHE.get(key)
        if entry is None or entry[0] != revision:
            return None
        _ACCEPTED_CACHE.move_to_end(key)
        return entry[1]


def _store_cached_accepted(
    key: tuple[str, str, str, str | None], revision: TranscriptRevision, accepted: frozenset[str],
) -> None:
    with _ACCEPTED_CACHE_LOCK:
        _ACCEPTED_CACHE[key] = (revision, accepted)
        _ACCEPTED_CACHE.move_to_end(key)
        while len(_ACCEPTED_CACHE) > _MAX_ACCEPTED_CACHE:
            _ACCEPTED_CACHE.popitem(last=False)


def _evict_cached_accepted(key: tuple[str, str, str, str | None]) -> None:
    with _ACCEPTED_CACHE_LOCK:
        _ACCEPTED_CACHE.pop(key, None)


def _read(fd: int) -> dict[str, list[str | None]]:
    try:
        row = json.loads(read_session_file(fd, _NAME, limit=_MAX_BYTES))
    except FileNotFoundError:
        return {}
    if type(row) is not dict or set(row) != ACCEPTED_KEY_SETS["watch_references"] or row["version"] != 1:
        raise ValueError("invalid watch reference record")
    refs = row["watches"]
    if type(refs) is not dict or len(refs) > _MAX_REFS:
        raise ValueError("invalid watch reference index")
    for watch_id, ref in refs.items():
        if (not _ID.fullmatch(watch_id) or type(ref) is not list or len(ref) != 2
            or any(value is not None and (type(value) is not str or not 1 <= len(value) <= 256) for value in ref)):
            raise ValueError("invalid watch reference")
    return refs


def _write(fd: int, refs: dict[str, list[str | None]]) -> None:
    data = json.dumps({"version": 1, "watches": refs}, separators=(",", ":"), sort_keys=True).encode()
    if len(data) > _MAX_BYTES or len(refs) > _MAX_REFS:
        raise ValueError("watch reference index is full")
    atomic_publish_file(fd, _NAME, data)


def _owner_key(owner: SessionOwner, run_id: str | None) -> str:
    return f"{owner.source_incarnation_id}/{run_id or owner.source_session_id}"


@contextmanager
def _open_run(root_fd: int, session_id: str, run_id: str | None) -> Iterator[int]:
    with ExitStack() as stack:
        fd = root_fd
        for segment in child_run_segments(session_id, run_id):
            children = stack.enter_context(child_directory(fd, "agents"))
            fd = stack.enter_context(child_directory(children, str(segment)))
        if run_id is not None:
            verify_child_run_directory(fd, run_id)
        yield fd


def _is_protected(row: Record) -> bool:
    return row.destination is not None or row.state == "pending" or row.state == "settled" and row.result is not None


def _matching_refs(
    lease: WriterLease, root_fd: int, owner: SessionOwner, refs: dict[str, list[str | None]],
) -> Iterator[str]:
    # One bounded lookup per destination owner, not a scan of sessions.
    by_run: dict[str | None, list[str]] = {}
    for watch_id, (run, _) in refs.items():
        by_run.setdefault(run, []).append(watch_id)
    for run, ids in by_run.items():
        with _open_run(root_fd, owner.source_session_id, run) as fd:
            ledger = Ledger(lease, fd, _owner_key(owner, run))
            keep = {row.watch_id for row in ledger.records(_is_protected)}
        yield from (watch_id for watch_id in ids if watch_id in keep)


def has_watch_references(lease: WriterLease, root_fd: int, session_id: str) -> bool:
    """Targeted deletion check. Hold reference exclusion or the root's exclusive inode lock."""
    try:
        refs = _read(root_fd)
        if not refs:
            return False
        owner = current_owner(lease.home, session_id)
        if owner is None:
            return True
        return next(_matching_refs(lease, root_fd, owner, refs), None) is not None
    except (ValueError, OSError):
        return True  # never delete through ambiguous reference evidence


@dataclass(frozen=True, slots=True)
class WatchOwner:
    """A validated owner generation plus the exact optional child run."""

    root: SessionOwner
    run: str | None = None

    @contextmanager
    def open(self, lease: WriterLease) -> Iterator[Ledger]:
        with self._open(lease) as (ledger, _):
            yield ledger

    def pending_count(self, lease: WriterLease) -> int:
        """Count durable pending watches owned by this exact owner without provider calls."""
        with self.open(lease) as ledger:
            return len(ledger.records(lambda row: row.state == "pending" and row.destination is None))

    @contextmanager
    def _open(self, lease: WriterLease) -> Iterator[tuple[Ledger, int]]:
        with self._directories(lease) as (fd, root_fd):
            yield Ledger(lease, fd, _owner_key(self.root, self.run)), root_fd

    @contextmanager
    def _directories(self, lease: WriterLease) -> Iterator[tuple[int, int]]:
        session_id = self.root.source_session_id
        with session_directory(lease.home / "sessions", session_id, lifetime=True) as (_, root_fd):
            if current_owner(lease.home, session_id) != self.root:
                raise ValueError("watch owner is unavailable")
            with _open_run(root_fd, session_id, self.run) as fd:
                yield fd, root_fd

    def pin_handoff(self, lease: WriterLease, row: Record) -> None:
        """Store a retention pin in the existing watch index, under reference publication."""
        session_id = self.root.source_session_id
        with (self._open(lease) as (ledger, root_fd),
              domain_authority(lease.home, session_id, "watch-refs", exclusive=True, leaf=True)):
            if ledger.records(lambda candidate: candidate.watch_id == row.watch_id) != (row,) or not _is_protected(row):
                raise ValueError("watch reference unavailable")
            refs = _read(root_fd)
            refs[row.watch_id] = [self.run, None]
            _write(root_fd, refs)

    def require_handoff_pin(self, lease: WriterLease, row: Record) -> None:
        with self._directories(lease) as (_, root_fd):
            if _read(root_fd).get(row.watch_id) != [self.run, None] or not _is_protected(row):
                raise ValueError("watch reference unavailable")

    def accepted_watch_ids(
        self,
        lease: WriterLease,
        *,
        resident: ResidentAcceptedSnapshot | None = None,
    ) -> frozenset[str]:
        """Read accepted results from the exact owner's validated durable transcript."""
        from ..core.store import ConversationStore

        session_id = self.root.source_session_id
        cache_key = (str(lease.home), session_id, self.root.source_incarnation_id, self.run)
        path = lease.home / "sessions" / session_id
        for segment in child_run_segments(session_id, self.run):
            path = path / "agents" / str(segment)
        with self._directories(lease) as (fd, _):
            try:
                dir_stat, revision = _read_transcript_revision(fd)
            except OSError:
                _evict_cached_accepted(cache_key)
                raise
            owner_event: threading.Event | None = None
            inflight_key: tuple[tuple[str, str, str, str | None], TranscriptRevision] | None = None
            if revision is not None:
                if resident is not None and resident.revision == revision:
                    return resident.accepted
                inflight_key = (cache_key, revision)
                with _ACCEPTED_CACHE_LOCK:
                    entry = _ACCEPTED_CACHE.get(cache_key)
                    if entry is not None and entry[0] == revision:
                        _ACCEPTED_CACHE.move_to_end(cache_key)
                        return entry[1]
                    waiter = _ACCEPTED_IN_FLIGHT.get(inflight_key)
                    if waiter is None:
                        owner_event = threading.Event()
                        _ACCEPTED_IN_FLIGHT[inflight_key] = owner_event
                if waiter is not None:
                    waiter.wait()
                    cached = _cached_accepted(cache_key, revision)
                    if cached is not None:
                        return cached
                    inflight_key = None
            try:
                with ConversationStore(
                    path.parent, session_id=path.name, _storage_lease=lease,
                    _read_only=True, _observer_snapshot=True, _must_exist=True,
                    _expected_directory=dir_stat,
                ) as store:
                    accepted = frozenset(store.delivery_fold.watch_results)
                    validated = _validated_revision(store)
                if validated is not None:
                    try:
                        _, current = _read_transcript_revision(fd)
                    except OSError:
                        current = None
                    if current == validated:
                        _store_cached_accepted(cache_key, validated, accepted)
                return accepted
            except (OSError, ValueError):
                _evict_cached_accepted(cache_key)
                raise
            finally:
                if owner_event is not None and inflight_key is not None:
                    with _ACCEPTED_CACHE_LOCK:
                        if _ACCEPTED_IN_FLIGHT.get(inflight_key) is owner_event:
                            del _ACCEPTED_IN_FLIGHT[inflight_key]
                    owner_event.set()

    def register(
        self, lease: WriterLease, operation_id: str, specs: tuple[Mapping[str, Any], ...],
        binding: Mapping[str, Any], *, now: float | None = None,
    ) -> tuple[Record, ...]:
        """Publish durable refs and then the ledger under the session reference authority.

        The caller has already authorized the exact bound sources. Child
        references are currently confined to the owner's canonical root.
        """
        session_id = self.root.source_session_id
        with (reference_publication(lease.home, lease, referenced_ids=(session_id,)),
              self._open(lease) as (ledger, root_fd),
              domain_authority(lease.home, session_id, "watch-refs", exclusive=True, leaf=True)):
            refs = _read(root_fd)
            keep = set(_matching_refs(lease, root_fd, self.root, refs))
            live_refs = {key: ref for key, ref in refs.items() if key in keep}

            def publish(records: tuple[Record, ...]) -> None:
                for record in records:
                    child = record.spec.get("handle") if record.spec.get("selector") == "child" else None
                    if record.spec.get("selector") == "child":
                        if type(child) is not str or child == self.run:
                            raise ValueError("invalid child watch source")
                        with _open_run(root_fd, session_id, child):
                            pass
                    live_refs[record.watch_id] = [self.run, child]
                _write(root_fd, live_refs)
                os.fsync(root_fd)

            return ledger.register(operation_id, specs, binding, publish_refs=publish, now=now)

    def child_result(self, lease: WriterLease, handle: str) -> dict[str, Any] | None:
        """Read committed child terminal facts. The caller revalidates source access."""
        session_id = self.root.source_session_id
        path = lease.home / "sessions" / session_id
        for segment in child_run_segments(session_id, handle):
            path = path / "agents" / str(segment)
        with self._open(lease) as (_, root_fd), _open_run(root_fd, session_id, handle) as fd:
            raw = read_agent_lifecycle_state(fd, path / "agent_lifecycle.json")
        if not isinstance(raw, LoadedAgentLifecycle) or raw.value.get("handle") != handle:
            return None
        state = raw.value["state"]
        if state not in {"completed", "failed", "canceled"}:
            return None
        return {
            "selector": "child", "handle": handle, "state": state,
            "finished_at": raw.value["finished_at"],
        }


def pending_watches(lease: WriterLease, session_id: str) -> Iterator[tuple[WatchOwner, Record]]:
    """Discover only owners in this root's bounded reference index."""
    with session_directory(lease.home / "sessions", session_id, lifetime=True) as (_, fd):
        refs = _read(fd)
        root = current_owner(lease.home, session_id) if refs else None
        if root is None:
            return
        by_run: dict[str | None, set[str]] = {}
        for watch_id, (run, _) in refs.items():
            by_run.setdefault(run, set()).add(watch_id)
        for run, ids in by_run.items():
            with _open_run(fd, session_id, run) as directory:
                ledger = Ledger(lease, directory, _owner_key(root, run))
                rows = ledger.records(lambda row, ids=ids: row.watch_id in ids and row.state == "pending" and row.destination is None)
            owner = WatchOwner(root, run)
            for row in rows:
                yield owner, row

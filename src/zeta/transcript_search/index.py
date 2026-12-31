"""Deep project transcript index: ingestion, lifecycle, and lexical search."""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import os
import re
import sqlite3
import stat
import tempfile
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import closing, contextmanager, suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

if TYPE_CHECKING:
    from zeta.project_registry import ProjectRegistry

from zeta.core.session_files import (
    read_session_file,
    unlink_session_file,
    write_json_file,
)
from zeta.core.store import TranscriptLoadError
from zeta.core.store._log import PersistedAppend
from zeta.core.transcript_recovery.runtime import format_repair_transcript_command
from zeta.locking import open_created
from zeta.transcript_search.source import (
    _Cursor,
    _prefix_digest,
    _read_transcript,
)

logger = logging.getLogger(__name__)

from zeta.transcript_search.render import (
    MAX_UNIT_BYTES,  # noqa: F401 - compatibility re-export
    TranscriptUnit,
    render_transcript,
)

SCHEMA_VERSION = 6
# A bump marks every stored project index stale; the next use rebuilds it in
# the background while appends keep working.
SANITIZER_VERSION = 4
INDEX_FILENAME = f"transcript-index-v{SCHEMA_VERSION}.sqlite3"
MAX_META_BYTES = 1024 * 1024
_MAX_APPEND_PREPARE_ATTEMPTS = 3
# A grown source commits a prepared read only after re-hashing its last row;
# a larger boundary row falls back to requiring an unchanged source.
MAX_BOUNDARY_ROW_BYTES = 1024 * 1024
MAX_DIRTY_SOURCES = 1024
REBUILDING = "index rebuilding"
NEWER_INDEX = "index was built by a newer zeta; restart this zeta to search it"
_VERSIONS = (SCHEMA_VERSION, SANITIZER_VERSION)
# One rebuild slice holds the index lock for at most this many sessions or seconds.
REBUILD_SLICE_SESSIONS = 32
REBUILD_SLICE_SECONDS = 0.5
_REQUIRED_SAFE_OPEN_NAMES = ("O_NOFOLLOW", "O_NONBLOCK", "O_CLOEXEC")
_TOKEN = re.compile(r"[\w.-]+", re.UNICODE)
# FTS5 unicode61 keeps only letters and digits; a term without one matches nothing.
_TOKEN_CHARACTER = re.compile(r"[^\W_]")
_PROJECT_ID = re.compile(r"p_[0-9a-f]{32}\Z")
_PROJECT_LOCKS: dict[tuple[Path, str], threading.RLock] = {}
_PROJECT_LOCKS_GUARD = threading.Lock()


def is_indexable_top_level_project_session(
    *,
    agent_depth: int,
    project_id: str | None,
    parent_session_id: str | None,
    session_dir: Path,
) -> bool:
    """Return whether one session belongs in ordinary project transcript search."""

    if agent_depth != 0 or project_id is None or parent_session_id is not None:
        return False
    try:
        (Path(session_dir) / "attention_fork.json").lstat()
    except FileNotFoundError:
        return True
    except OSError:
        return False
    return False


class TranscriptIndexError(RuntimeError):
    """A recoverable derived-index failure."""


class TranscriptIndexUnavailable(TranscriptIndexError):
    """The disposable index must be rebuilt before it can serve reads."""


@dataclass(frozen=True, slots=True)
class TranscriptSource:
    session_id: str
    session_dir: Path
    expected_project_id: str | None = None
    append_receipts: tuple[PersistedAppend, ...] | None = None

    @property
    def conversation_path(self) -> Path:
        return self.session_dir / "conversation.jsonl"


@dataclass(frozen=True, slots=True)
class _StoredCursor:
    byte_offset: int
    last_seq: int
    source_device: int
    source_inode: int
    source_mtime_ns: int
    source_ctime_ns: int
    source_size: int
    last_entry_id: str | None
    tail_offset: int
    tail_seq: int
    prefix_digest: str | None

    def as_cursor(self) -> _Cursor:
        return _Cursor(
            self.byte_offset,
            self.last_seq,
            self.source_device,
            self.source_inode,
            self.source_mtime_ns,
            self.source_ctime_ns,
            self.source_size,
            self.last_entry_id,
            self.tail_offset,
            self.tail_seq,
            self.prefix_digest,
        )


@dataclass(frozen=True, slots=True)
class _CursorSnapshot:
    expected: _StoredCursor | None
    read_from: _Cursor | None


@dataclass(frozen=True, slots=True)
class _PreparedAppend:
    source: TranscriptSource
    expected_cursor: _StoredCursor | None
    full: bool
    units: tuple[TranscriptUnit, ...]
    next_cursor: _StoredCursor
    # Start offset and sha256 of the last row read; proves an append-only growth.
    last_row: tuple[int, str] | None


@dataclass(frozen=True, slots=True)
class SearchHit:
    unit: TranscriptUnit
    score: float
    match: str

    @property
    def unit_id(self) -> str:
        return self.unit.unit_id


def _skip_message(session_id: str, error: TranscriptLoadError) -> str:
    """Name one skipped corrupt session with #1100's wording and repair hint."""
    return f"skipped {error}; run {format_repair_transcript_command(session_id)}"


@dataclass(frozen=True, slots=True)
class IndexStatus:
    project_id: str
    schema_version: int
    sanitizer_version: int
    generation: int
    unit_count: int
    session_count: int
    cursors: dict[str, int]
    path: Path
    size_bytes: int
    ready: bool
    detail: str | None = None
    skipped: tuple[str, ...] = ()


class TranscriptIndex:
    """Own one project's complete derived index behind a small interface."""

    def __init__(self, project_dir: Path, project_id: str) -> None:
        if not _PROJECT_ID.fullmatch(project_id):
            raise ValueError("invalid project id")
        self.project_dir = Path(project_dir)
        self.project_id = project_id
        self.path = self.project_dir / INDEX_FILENAME
        self.lock_path = self.path.with_name(f".{self.path.name}.lock")
        self.staging_path = self.path.with_name(f".{self.path.name}.rebuild")
        self.dirty_path = self.path.with_name(f".{self.path.name}.dirty")
        try:
            self.project_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            with self._write_guard():
                if not self.path.exists():
                    with self._replacement_database(generation=0):
                        pass
        except (OSError, sqlite3.Error) as exc:
            raise TranscriptIndexError(
                f"could not initialize transcript index: {exc}"
            ) from exc

    def append(self, source: TranscriptSource) -> IndexStatus:
        """Incrementally ingest one source without holding the guard while reading."""

        for _ in range(_MAX_APPEND_PREPARE_ATTEMPTS):
            snapshot = self._cursor_snapshot(source.session_id)
            prepared = self._prepare_append(source, snapshot)
            status = self._commit_prepared(prepared)
            if status is not None:
                return status
        raise TranscriptIndexError(
            "transcript changed during index refresh; retry required"
        )

    @classmethod
    def _reference(cls, project_dir: Path, project_id: str) -> TranscriptIndex:
        index = object.__new__(cls)
        index.project_dir = Path(project_dir)
        index.project_id = project_id
        index.path = index.project_dir / INDEX_FILENAME
        index.lock_path = index.path.with_name(f".{index.path.name}.lock")
        index.staging_path = index.path.with_name(f".{index.path.name}.rebuild")
        index.dirty_path = index.path.with_name(f".{index.path.name}.dirty")
        return index

    def rebuild(self, sources: Iterable[TranscriptSource]) -> IndexStatus:
        """Build a fresh generation and atomically publish it."""

        with self._write_guard():
            self._discard_staging()
            return self._rebuild_locked(tuple(sources))

    def rebuilding(self) -> bool:
        return self.staging_path.exists()

    def rebuild_slice(self, sources: Sequence[TranscriptSource]) -> bool:
        """Advance a needed rebuild by one bounded slice; return whether to call again.

        Progress lives in the staging file, so any process resumes it. A held
        index lock means another owner is writing or rebuilding, so we skip.
        """

        try:
            with self._write_guard(blocking=False):
                try:
                    return self._rebuild_slice_locked(sources)
                except sqlite3.Error:
                    # An unusable staging file would wedge search; start over.
                    self._discard_staging()
                    raise
        except BlockingIOError:
            return self.rebuilding()
        except (OSError, sqlite3.Error, ValueError, TypeError) as exc:
            raise TranscriptIndexError(
                f"could not rebuild transcript index: {exc}"
            ) from exc

    def _clear_legacy_build_marker(self) -> None:
        """Remove a pre-staging zeta's marker; it existed only while that zeta held the lock."""

        marker = self.path.with_name(f".{self.path.name}.building")
        if marker.exists():
            with suppress(BlockingIOError), self._write_guard(blocking=False):
                marker.unlink(missing_ok=True)

    def _needs_rebuild(self, sources: Sequence[TranscriptSource] | None) -> bool:
        """Whether this process should rebuild the published index.

        Missing, unreadable, older, and legacy-empty indexes rebuild; an index
        from a newer zeta never does, so two releases do not rebuild against
        each other. ``None`` sources means not read yet.
        """

        if not self.path.exists():
            return True
        status = self._status()
        if status.ready:
            # generation 0 is the legacy #1123 empty file; any completed
            # rebuild bumps it >= 1, so a project whose only linked sources
            # are all unbound (they publish 0 cursors) backfills once.
            return (
                status.session_count == 0
                and status.generation == 0
                and (sources is None or bool(sources))
            )
        return status.detail != NEWER_INDEX

    def _rebuild_slice_locked(self, sources: Sequence[TranscriptSource]) -> bool:
        if self.staging_path.exists():
            staged = _versions(self.staging_path)
            if staged > _VERSIONS:
                # A newer zeta owns this rebuild; our rows would be stale in it.
                return False
            if staged < _VERSIONS:
                self._discard_staging()
        if not self.staging_path.exists():
            if not self._needs_rebuild(sources):
                return False
            self._start_staging()
        if self._stage_slice(sources):
            return True
        # Marks stay: a session staged early may have grown since, and the next
        # index_dirty appends only what the published cursor lacks.
        _remove_sqlite_sidecars(self.path)
        os.replace(self.staging_path, self.path)
        _remove_sqlite_sidecars(self.staging_path)
        return False

    def _start_staging(self) -> None:
        with self._replacement_database(
            self._generation_best_effort() + 1, self.staging_path
        ) as connection:
            connection.execute(
                "CREATE TABLE rebuild_done (session_id TEXT PRIMARY KEY) WITHOUT ROWID"
            )

    def _stage_slice(self, sources: Sequence[TranscriptSource]) -> bool:
        """Stage one bounded slice; return whether sessions remain."""

        deadline = time.monotonic() + REBUILD_SLICE_SECONDS
        with closing(self._connect(self.staging_path)) as connection:
            if not connection.execute(
                "SELECT 1 FROM sqlite_master WHERE name = 'rebuild_done'"
            ).fetchone():
                # A crash after the last slice's commit left it complete.
                return False
            done = {row[0] for row in connection.execute("SELECT session_id FROM rebuild_done")}
            remaining = [source for source in sources if source.session_id not in done]
            empty_snapshot = _CursorSnapshot(expected=None, read_from=None)
            for count, source in enumerate(remaining, 1):
                try:
                    self._rebuild_source(connection, source, empty_snapshot)
                except TranscriptLoadError as corrupt:
                    logger.warning(
                        "transcript index rebuild %s",
                        _skip_message(source.session_id, corrupt),
                    )
                connection.execute(
                    "INSERT OR IGNORE INTO rebuild_done(session_id) VALUES (?)",
                    (source.session_id,),
                )
                connection.commit()
                if count < len(remaining) and (
                    count >= REBUILD_SLICE_SESSIONS or time.monotonic() >= deadline
                ):
                    return True
            connection.execute("DROP TABLE rebuild_done")
            connection.commit()
        return False

    def _discard_staging(self) -> None:
        self.staging_path.unlink(missing_ok=True)
        _remove_sqlite_sidecars(self.staging_path)

    def _rebuild_locked(self, sources: Sequence[TranscriptSource]) -> IndexStatus:
        generation = self._generation_best_effort() + 1
        skipped: list[str] = []
        try:
            with self._replacement_database(generation) as connection:
                empty_snapshot = _CursorSnapshot(expected=None, read_from=None)
                for source in sources:
                    try:
                        self._rebuild_source(connection, source, empty_snapshot)
                    except TranscriptLoadError as corrupt:
                        skipped.append(_skip_message(source.session_id, corrupt))
            # The new generation re-read these sources; their older marks are moot.
            # A marked session outside ``sources`` (not linked yet) keeps its mark.
            rebuilt = {source.session_id for source in sources}
            dirty = self._read_dirty()
            if rebuilt & dirty.keys():
                self._write_dirty(
                    {key: entry for key, entry in dirty.items() if key not in rebuilt}
                )
            return replace(self._status(), skipped=tuple(skipped))
        except (OSError, sqlite3.Error, ValueError, TypeError) as exc:
            raise TranscriptIndexError(
                f"could not rebuild transcript index: {exc}"
            ) from exc

    def _rebuild_source(
        self,
        connection: sqlite3.Connection,
        source: TranscriptSource,
        empty_snapshot: _CursorSnapshot,
    ) -> None:
        for _ in range(_MAX_APPEND_PREPARE_ATTEMPTS):
            try:
                prepared = self._prepare_append(source, empty_snapshot, force_full=True)
            except FileNotFoundError:
                # A stale link to a deleted session has nothing to index.
                if self._source_is_bound(source):
                    raise
                return
            if not self._source_is_bound(source):
                return
            if self._source_matches_prepared(prepared):
                self._replace_units(connection, source.session_id, prepared.units)
                self._upsert_cursor(connection, prepared)
                return
        raise TranscriptIndexError(
            "transcript changed during index refresh; retry required"
        )

    def delete_session(self, session_id: str) -> None:
        with self._write_guard():
            try:
                dirty = self._read_dirty()
                if dirty.pop(session_id, None) is not None:
                    self._write_dirty(dirty)
                # Staged rows would publish the session again. A published file
                # sqlite cannot read fails here, so cleanup never skips it.
                for path in (self.staging_path, self.path):
                    if not path.exists():
                        continue
                    with closing(self._connect(path)) as connection:
                        connection.execute("BEGIN IMMEDIATE")
                        connection.execute(
                            "DELETE FROM units WHERE session_id = ?", (session_id,)
                        )
                        connection.execute(
                            "DELETE FROM session_cursors WHERE session_id = ?",
                            (session_id,),
                        )
                        connection.commit()
            except (OSError, ValueError, sqlite3.Error) as exc:
                raise TranscriptIndexError(
                    f"could not remove indexed session: {exc}"
                ) from exc

    def mark_dirty(self, sources: Sequence[TranscriptSource]) -> None:
        """Durably record sources whose changes are not committed to the index yet.

        One entry per session; a new mark replaces the old one, so a refresh that
        read the old mark cannot clear the newer one.
        """

        try:
            self.project_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            with self._write_guard():
                dirty = self._read_dirty()
                for source in sources:
                    dirty[source.session_id] = {
                        "session_dir": str(source.session_dir),
                        "mark": uuid.uuid4().hex,
                    }
                if len(dirty) > MAX_DIRTY_SOURCES:
                    raise TranscriptIndexError(
                        f"more than {MAX_DIRTY_SOURCES} sessions wait for indexing; "
                        "run zeta project index rebuild"
                    )
                self._write_dirty(dirty)
        except (OSError, ValueError) as exc:
            raise TranscriptIndexError(
                f"could not record pending transcript changes: {exc}"
            ) from exc

    def index_dirty(self, sources: Sequence[TranscriptSource] = ()) -> None:
        """Index every marked source and clear each mark only after its commit.

        ``sources`` lend their append receipts to the matching marks.
        """

        if self.rebuilding():
            # Marks stay queued; the rebuild's last slice leaves them for us.
            return
        try:
            dirty = self._read_dirty()
        except (OSError, ValueError) as exc:
            raise TranscriptIndexError(
                f"could not read pending transcript changes: {exc}"
            ) from exc
        by_session = {source.session_id: source for source in sources}
        failure: Exception | None = None
        for session_id, entry in dirty.items():
            source = by_session.get(session_id)
            if source is None or str(source.session_dir) != entry["session_dir"]:
                source = TranscriptSource(
                    session_id, Path(entry["session_dir"]), self.project_id
                )
            outcome = self._index_marked(source, entry["mark"])
            failure = failure or outcome
        if isinstance(failure, TranscriptIndexError):
            raise failure
        if failure is not None:
            # Callers add the "could not refresh transcript index" context.
            raise TranscriptIndexError(str(failure)) from failure

    def _index_marked(self, source: TranscriptSource, mark: str) -> Exception | None:
        """Index one marked source; return its failure instead of raising."""

        try:
            if not source.conversation_path.exists():
                # A deleted session has nothing left to index.
                self._clear_dirty(source.session_id, mark)
                return None
            failure: Exception | None = None
            try:
                self.append(source)
            except TranscriptIndexUnavailable:
                # A rebuild started: keep the mark for after it publishes.
                return None
            except TranscriptLoadError as corrupt:
                # Retrying cannot fix a corrupt transcript; the first
                # refresh after repair marks it again.
                failure = corrupt
            self._clear_dirty(source.session_id, mark)
            return failure
        except (
            OSError,
            sqlite3.Error,
            TranscriptIndexError,
            TypeError,
            ValueError,
        ) as exc:
            return exc

    def _read_dirty(self) -> dict[str, dict[str, str]]:
        try:
            with self._project_dir_fd() as directory_fd:
                payload = read_session_file(directory_fd, self.dirty_path.name)
        except FileNotFoundError:
            return {}
        try:
            value = json.loads(payload)
        except ValueError:
            value = None
        if not isinstance(value, dict) or not all(
            isinstance(entry, dict)
            and isinstance(entry.get("session_dir"), str)
            and isinstance(entry.get("mark"), str)
            for entry in value.values()
        ):
            logger.warning("ignoring malformed transcript index dirty marker")
            return {}
        return value

    def _write_dirty(self, dirty: Mapping[str, Mapping[str, str]]) -> None:
        with self._project_dir_fd() as directory_fd:
            if dirty:
                write_json_file(directory_fd, self.dirty_path.name, dirty)
            else:
                unlink_session_file(directory_fd, self.dirty_path.name)

    def _clear_dirty(self, session_id: str, mark: str) -> None:
        try:
            with self._write_guard():
                dirty = self._read_dirty()
                if dirty.get(session_id, {}).get("mark") == mark:
                    del dirty[session_id]
                    self._write_dirty(dirty)
        except (OSError, ValueError) as exc:
            raise TranscriptIndexError(
                f"could not clear pending transcript changes: {exc}"
            ) from exc

    @contextmanager
    def _project_dir_fd(self) -> Iterator[int]:
        directory_fd = os.open(self.project_dir, os.O_RDONLY | os.O_DIRECTORY)
        try:
            yield directory_fd
        finally:
            os.close(directory_fd)

    def search(self, query: str, *, limit: int = 10) -> tuple[SearchHit, ...]:
        """Index pending marked changes, then rank all-term matches first."""

        if self.rebuilding():
            raise TranscriptIndexUnavailable(REBUILDING)
        try:
            self.index_dirty()
        except TranscriptIndexError as exc:
            logger.warning("could not index pending transcript changes: %s", exc)
        with self._read_guard():
            return self._search(query, limit=limit)

    def _search(self, query: str, *, limit: int) -> tuple[SearchHit, ...]:
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("search limit must be between 1 and 100")
        self._require_ready()
        terms = list(dict.fromkeys(_tokens(query)))
        if not terms:
            return ()
        try:
            with closing(self._connect()) as connection:
                complete = self._search_query(
                    connection, " AND ".join(_quote(term) for term in terms), limit
                )
                hits = [self._hit(row, "all") for row in complete]
                if len(hits) >= limit:
                    return tuple(hits)
                counts = Counter()
                for term in terms:
                    row = connection.execute(
                        "SELECT count(*) FROM unit_fts WHERE unit_fts MATCH ?",
                        (_quote(term),),
                    ).fetchone()
                    counts[term] = int(row[0]) if row else 0
                distinctive = [
                    term
                    for term, count in sorted(
                        counts.items(), key=lambda item: (item[1] or 10**12, item[0])
                    )
                    if count
                ][: max(1, (len(terms) + 1) // 2)]
                if not distinctive:
                    return tuple(hits)
                partial = self._search_query(
                    connection,
                    " OR ".join(_quote(term) for term in distinctive),
                    limit * 3,
                )
                seen = {hit.unit_id for hit in hits}
                for row in partial:
                    hit = self._hit(row, "partial")
                    if hit.unit_id not in seen:
                        hits.append(hit)
                        seen.add(hit.unit_id)
                        if len(hits) == limit:
                            break
                return tuple(hits)
        except sqlite3.Error as exc:
            raise TranscriptIndexError(
                f"could not search transcript index: {exc}"
            ) from exc

    def status(self) -> IndexStatus:
        if self.rebuilding():
            return self._rebuilding_status()
        with self._read_guard():
            return self._status()

    def _rebuilding_status(self) -> IndexStatus:
        return IndexStatus(
            project_id=self.project_id,
            schema_version=SCHEMA_VERSION,
            sanitizer_version=SANITIZER_VERSION,
            generation=self._generation_best_effort(),
            unit_count=0,
            session_count=0,
            cursors={},
            path=self.path,
            size_bytes=self.path.stat().st_size if self.path.exists() else 0,
            ready=False,
            detail=REBUILDING,
        )

    def _status(self) -> IndexStatus:
        version, sanitizer, generation, detail = self._version_state()
        ready = version == SCHEMA_VERSION and sanitizer == SANITIZER_VERSION
        unit_count = 0
        cursors: dict[str, int] = {}
        if ready:
            try:
                with closing(self._connect()) as connection:
                    unit_count = int(
                        connection.execute("SELECT count(*) FROM units").fetchone()[0]
                    )
                    cursors = {
                        str(session_id): int(last_seq)
                        for session_id, last_seq in connection.execute(
                            "SELECT session_id, last_seq FROM session_cursors ORDER BY session_id"
                        )
                    }
            except sqlite3.Error as exc:
                ready = False
                detail = f"index is unreadable and requires rebuild: {exc}"
        return IndexStatus(
            project_id=self.project_id,
            schema_version=version,
            sanitizer_version=sanitizer,
            generation=generation,
            unit_count=unit_count,
            session_count=len(cursors),
            cursors=cursors,
            path=self.path,
            size_bytes=self.path.stat().st_size if self.path.exists() else 0,
            ready=ready,
            detail=detail,
        )

    def _cursor_snapshot(self, session_id: str) -> _CursorSnapshot:
        with self._read_guard():
            self._require_ready()
            return self._cursor_snapshot_locked(session_id)

    def _cursor_snapshot_locked(self, session_id: str) -> _CursorSnapshot:
        try:
            with closing(self._connect()) as connection:
                expected = self._stored_cursor(connection, session_id)
                indexed_seq = int(
                    connection.execute(
                        "SELECT coalesce(max(seq_end), 0) FROM units WHERE session_id = ?",
                        (session_id,),
                    ).fetchone()[0]
                )
            read_from = expected.as_cursor() if expected is not None else None
            if read_from is not None and indexed_seq > read_from.last_seq:
                read_from = None
            return _CursorSnapshot(expected=expected, read_from=read_from)
        except sqlite3.Error as exc:
            raise TranscriptIndexError(
                f"could not refresh transcript index: {exc}"
            ) from exc

    def _prepare_append(
        self,
        source: TranscriptSource,
        snapshot: _CursorSnapshot,
        *,
        force_full: bool = False,
    ) -> _PreparedAppend:
        cursor = None if force_full else snapshot.read_from
        read = _read_transcript(
            source.conversation_path,
            cursor,
            None if force_full else source.append_receipts,
            session_id=source.session_id,
        )
        if not read.full and cursor is not None and not _extends_linearly(
            cursor.last_entry_id,
            [row for row in read.rows if row["seq"] > cursor.last_seq],
        ):
            read = _read_transcript(
                source.conversation_path, None, session_id=source.session_id
            )
        rendered = render_transcript(self.project_id, source.session_id, read.rows)
        tail_seq = rendered.open_turn_seq
        if tail_seq is None:
            tail_offset, tail_seq = read.byte_offset, read.last_seq
        else:
            tail_offset = read.row_offsets[tail_seq - read.rows[0]["seq"]]
            tail_seq -= 1
        return _PreparedAppend(
            source=source,
            expected_cursor=snapshot.expected,
            full=read.full,
            units=rendered.units,
            next_cursor=_StoredCursor(
                byte_offset=read.byte_offset,
                last_seq=read.last_seq,
                source_device=read.source_device,
                source_inode=read.source_inode,
                source_mtime_ns=read.source_mtime_ns,
                source_ctime_ns=read.source_ctime_ns,
                source_size=read.source_size,
                last_entry_id=read.last_entry_id,
                tail_offset=tail_offset,
                tail_seq=tail_seq,
                prefix_digest=read.prefix_digest,
            ),
            last_row=read.last_row,
        )

    def _commit_prepared(self, prepared: _PreparedAppend) -> IndexStatus | None:
        with self._write_guard():
            self._require_ready()
            return self._commit_prepared_locked(prepared)

    def _commit_prepared_locked(self, prepared: _PreparedAppend) -> IndexStatus | None:
        try:
            with closing(self._connect()) as connection:
                connection.execute("BEGIN IMMEDIATE")
                if (
                    self._stored_cursor(connection, prepared.source.session_id)
                    != prepared.expected_cursor
                ):
                    connection.rollback()
                    return None
                if not self._source_is_bound(prepared.source):
                    connection.execute(
                        "DELETE FROM units WHERE session_id = ?",
                        (prepared.source.session_id,),
                    )
                    connection.execute(
                        "DELETE FROM session_cursors WHERE session_id = ?",
                        (prepared.source.session_id,),
                    )
                    connection.commit()
                    return self._status()
                if not self._source_matches_prepared(prepared):
                    connection.rollback()
                    return None
                if prepared.full:
                    self._replace_units(
                        connection, prepared.source.session_id, prepared.units
                    )
                else:
                    self._upsert_units(connection, prepared.units)
                self._upsert_cursor(connection, prepared)
                if not self._source_matches_prepared(prepared):
                    connection.rollback()
                    return None
                connection.commit()
            return self._status()
        except sqlite3.Error as exc:
            raise TranscriptIndexError(
                f"could not refresh transcript index: {exc}"
            ) from exc

    @staticmethod
    def _upsert_cursor(connection: sqlite3.Connection, prepared: _PreparedAppend) -> None:
        cursor = prepared.next_cursor
        connection.execute(
            """INSERT INTO session_cursors(
                session_id, byte_offset, last_seq, source_device,
                source_inode, source_mtime_ns, source_ctime_ns,
                source_size, last_entry_id, tail_offset, tail_seq, prefix_digest
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                byte_offset=excluded.byte_offset,
                last_seq=excluded.last_seq,
                source_device=excluded.source_device,
                source_inode=excluded.source_inode,
                source_mtime_ns=excluded.source_mtime_ns,
                source_ctime_ns=excluded.source_ctime_ns,
                source_size=excluded.source_size,
                last_entry_id=excluded.last_entry_id,
                tail_offset=excluded.tail_offset,
                tail_seq=excluded.tail_seq,
                prefix_digest=excluded.prefix_digest""",
            (
                prepared.source.session_id,
                cursor.byte_offset,
                cursor.last_seq,
                cursor.source_device,
                cursor.source_inode,
                cursor.source_mtime_ns,
                cursor.source_ctime_ns,
                cursor.source_size,
                cursor.last_entry_id,
                cursor.tail_offset,
                cursor.tail_seq,
                cursor.prefix_digest,
            ),
        )

    @staticmethod
    def _safe_open_flags() -> int | None:
        values = [getattr(os, name, None) for name in _REQUIRED_SAFE_OPEN_NAMES]
        if any(type(value) is not int for value in values):
            return None
        return os.O_RDONLY | values[0] | values[1] | values[2]

    def _source_is_bound(self, source: TranscriptSource) -> bool:
        expected = source.expected_project_id
        if expected is None:
            return True
        flags = self._safe_open_flags()
        if flags is None:
            return False
        try:
            fd = os.open(source.session_dir / "meta.json", flags)
        except OSError:
            return False
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_META_BYTES:
                return False
            payload = bytearray()
            while len(payload) <= MAX_META_BYTES:
                chunk = os.read(fd, MAX_META_BYTES + 1 - len(payload))
                if not chunk:
                    break
                payload.extend(chunk)
            if len(payload) > MAX_META_BYTES:
                return False
            value = json.loads(payload)
        except (OSError, ValueError, TypeError):
            return False
        finally:
            os.close(fd)
        return (
            isinstance(value, dict)
            and value.get("project_id") == expected == self.project_id
        )

    def _source_matches_prepared(self, prepared: _PreparedAppend) -> bool:
        flags = self._safe_open_flags()
        if flags is None:
            return False
        try:
            fd = os.open(prepared.source.conversation_path, flags)
        except OSError:
            return False
        try:
            info = os.fstat(fd)
            cursor = prepared.next_cursor
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_dev != cursor.source_device
                or info.st_ino != cursor.source_inode
                or not 0 <= cursor.byte_offset <= cursor.source_size
            ):
                return False
            unchanged = (
                info.st_size == cursor.source_size
                and info.st_mtime_ns == cursor.source_mtime_ns
                and info.st_ctime_ns == cursor.source_ctime_ns
            )
            if not unchanged and not _only_appended(fd, info, prepared):
                return False
            return _prefix_digest(fd, cursor.source_size) == cursor.prefix_digest
        except (OSError, ValueError, TypeError):
            return False
        finally:
            os.close(fd)

    @staticmethod
    def _stored_cursor(
        connection: sqlite3.Connection, session_id: str
    ) -> _StoredCursor | None:
        row = connection.execute(
            """SELECT byte_offset, last_seq, source_device, source_inode,
                source_mtime_ns, source_ctime_ns, source_size, last_entry_id,
                tail_offset, tail_seq, prefix_digest
            FROM session_cursors WHERE session_id = ?""",
            (session_id,),
        ).fetchone()
        if row is None:
            return None
        return _StoredCursor(
            *(int(row[index]) for index in range(7)),
            str(row[7]) if row[7] is not None else None,
            int(row[8]),
            int(row[9]),
            str(row[10]) if row[10] is not None else None,
        )

    @staticmethod
    def _cursor(connection: sqlite3.Connection, session_id: str) -> _Cursor | None:
        stored = TranscriptIndex._stored_cursor(connection, session_id)
        return stored.as_cursor() if stored is not None else None

    @staticmethod
    def _replace_units(
        connection: sqlite3.Connection,
        session_id: str,
        units: Sequence[TranscriptUnit],
    ) -> None:
        connection.execute("DELETE FROM units WHERE session_id = ?", (session_id,))
        connection.executemany(
            """INSERT INTO units(
                unit_id, turn_id, project_id, session_id, seq_start, seq_end,
                started_at, ended_at, origin, kind, chunk_index, chunk_count, text
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            [
                (
                    unit.unit_id,
                    unit.turn_id,
                    unit.project_id,
                    unit.session_id,
                    unit.seq_start,
                    unit.seq_end,
                    unit.started_at,
                    unit.ended_at,
                    unit.origin,
                    unit.kind,
                    unit.chunk_index,
                    unit.chunk_count,
                    unit.text,
                )
                for unit in units
            ],
        )

    @staticmethod
    def _upsert_units(
        connection: sqlite3.Connection, units: Sequence[TranscriptUnit]
    ) -> None:
        connection.executemany(
            """INSERT INTO units(
                unit_id, turn_id, project_id, session_id, seq_start, seq_end,
                started_at, ended_at, origin, kind, chunk_index, chunk_count, text
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(unit_id) DO UPDATE SET
                turn_id=excluded.turn_id,
                project_id=excluded.project_id,
                session_id=excluded.session_id,
                seq_start=excluded.seq_start,
                seq_end=excluded.seq_end,
                started_at=excluded.started_at,
                ended_at=excluded.ended_at,
                origin=excluded.origin,
                kind=excluded.kind,
                chunk_index=excluded.chunk_index,
                chunk_count=excluded.chunk_count,
                text=excluded.text""",
            [
                (
                    unit.unit_id,
                    unit.turn_id,
                    unit.project_id,
                    unit.session_id,
                    unit.seq_start,
                    unit.seq_end,
                    unit.started_at,
                    unit.ended_at,
                    unit.origin,
                    unit.kind,
                    unit.chunk_index,
                    unit.chunk_count,
                    unit.text,
                )
                for unit in units
            ],
        )

    def _search_query(
        self, connection: sqlite3.Connection, expression: str, limit: int
    ) -> list[sqlite3.Row]:
        return connection.execute(
            """SELECT units.*, bm25(unit_fts) AS rank
            FROM unit_fts JOIN units ON units.id = unit_fts.rowid
            WHERE unit_fts MATCH ? ORDER BY rank, units.unit_id LIMIT ?""",
            (expression, limit),
        ).fetchall()

    @staticmethod
    def _hit(row: sqlite3.Row, match: str) -> SearchHit:
        unit = TranscriptUnit(
            schema_version=1,
            unit_id=row["unit_id"],
            turn_id=row["turn_id"],
            project_id=row["project_id"],
            session_id=row["session_id"],
            seq_start=row["seq_start"],
            seq_end=row["seq_end"],
            started_at=row["started_at"],
            ended_at=row["ended_at"],
            origin=row["origin"],
            kind=row["kind"],
            chunk_index=row["chunk_index"],
            chunk_count=row["chunk_count"],
            text=row["text"],
        )
        return SearchHit(unit, float(row["rank"]), match)

    def _connect(self, path: Path | None = None) -> sqlite3.Connection:
        connection = sqlite3.connect(path or self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA busy_timeout=30000")
        connection.execute("PRAGMA journal_mode=WAL")
        return connection

    @contextmanager
    def _replacement_database(
        self, generation: int, target: Path | None = None
    ) -> Iterator[sqlite3.Connection]:
        target = target or self.path
        fd, temporary = tempfile.mkstemp(
            dir=self.project_dir, prefix=".transcript-index.", suffix=".sqlite3"
        )
        os.close(fd)
        path = Path(temporary)
        try:
            with closing(sqlite3.connect(path)) as connection:
                connection.executescript(_SCHEMA)
                connection.executemany(
                    "INSERT INTO metadata(key, value) VALUES (?, ?)",
                    (
                        ("schema_version", str(SCHEMA_VERSION)),
                        ("sanitizer_version", str(SANITIZER_VERSION)),
                        ("generation", str(generation)),
                    ),
                )
                yield connection
                connection.commit()
                # Enable WAL only after the build so publication moves one file.
                connection.execute("PRAGMA journal_mode=WAL").fetchone()
            _remove_sqlite_sidecars(target)
            os.replace(path, target)
        finally:
            path.unlink(missing_ok=True)
            Path(f"{path}-journal").unlink(missing_ok=True)
            _remove_sqlite_sidecars(path)

    def _version_state(self) -> tuple[int, int, int, str | None]:
        try:
            metadata = _metadata(self.path)
            version = int(metadata.get("schema_version", -1))
            sanitizer = int(metadata.get("sanitizer_version", -1))
            generation = int(metadata.get("generation", 0))
        except (OSError, sqlite3.Error, TypeError, ValueError) as exc:
            return -1, -1, 0, f"index is unreadable and requires rebuild: {exc}"
        if (version, sanitizer) > _VERSIONS:
            # Rows sanitized by our older rules must not enter it; marks wait.
            return version, sanitizer, generation, NEWER_INDEX
        if (version, sanitizer) < _VERSIONS:
            # Search and appends wait while the next open rebuilds it.
            return version, sanitizer, generation, REBUILDING
        return version, sanitizer, generation, None

    def _require_ready(self) -> None:
        if self.rebuilding():
            raise TranscriptIndexUnavailable(REBUILDING)
        status = self._status()
        if not status.ready:
            raise TranscriptIndexUnavailable(
                status.detail or "transcript index requires rebuild"
            )

    def _generation_best_effort(self) -> int:
        return self._version_state()[2]

    def _read_guard(self):
        return _ProjectFileGuard(
            self.project_dir, self.project_id, self.lock_path, fcntl.LOCK_SH
        )

    def _write_guard(self, *, blocking: bool = True):
        return _ProjectFileGuard(
            self.project_dir,
            self.project_id,
            self.lock_path,
            fcntl.LOCK_EX if blocking else fcntl.LOCK_EX | fcntl.LOCK_NB,
        )


class _ProjectFileGuard:
    def __init__(
        self, project_dir: Path, project_id: str, lock_path: Path, mode: int
    ) -> None:
        key = (project_dir.resolve(), project_id)
        with _PROJECT_LOCKS_GUARD:
            self.thread_lock = _PROJECT_LOCKS.setdefault(key, threading.RLock())
        self.lock_path = lock_path
        self.mode = mode
        self.fd = -1

    def __enter__(self) -> Self:
        if not self.thread_lock.acquire(blocking=not self.mode & fcntl.LOCK_NB):
            raise BlockingIOError("transcript index lock is held")
        try:
            self.fd = open_created(
                self.lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600
            )
            fcntl.flock(self.fd, self.mode)
            return self
        except BaseException:
            if self.fd >= 0:
                os.close(self.fd)
            self.thread_lock.release()
            raise

    def __exit__(self, exc_type, exc, traceback) -> None:
        try:
            fcntl.flock(self.fd, fcntl.LOCK_UN)
            os.close(self.fd)
        finally:
            self.thread_lock.release()



def linked_transcript_sources(
    registry: ProjectRegistry, project_id: str
) -> tuple[TranscriptSource, ...]:
    """Select the linked parent sessions owned by project transcript search."""

    sources = []
    for link in registry.list_session_links(project_id, limit=10_000):
        session_id = link.get("session_id")
        transcript_path = link.get("transcript_path")
        if (
            isinstance(session_id, str)
            and isinstance(transcript_path, str)
            and is_indexable_top_level_project_session(
                agent_depth=0,
                project_id=project_id,
                parent_session_id=link.get("parent_session_id"),
                session_dir=Path(transcript_path),
            )
        ):
            sources.append(
                TranscriptSource(session_id, Path(transcript_path), project_id)
            )
    return tuple(sources)


def advance_rebuild(registry: ProjectRegistry, project_id: str) -> bool:
    """Advance a needed rebuild by one bounded slice; return whether to call again.

    The source list is read from the registry only when a rebuild is needed,
    so the common ready path stays off the registry. A project the registry
    cannot list has nothing to backfill, so we stop instead of retrying.
    """

    from zeta.project_errors import ProjectRegistryError

    project_dir = registry.root / project_id
    project_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    index = TranscriptIndex._reference(project_dir, project_id)
    index._clear_legacy_build_marker()
    if not index.rebuilding():
        with index._read_guard():
            if not index._needs_rebuild(None):
                return False
    try:
        sources = linked_transcript_sources(registry, project_id)
    except ProjectRegistryError:
        return False
    return index.rebuild_slice(sources)


def open_project_index(
    registry: ProjectRegistry, project_id: str
) -> TranscriptIndex:
    """Open the current index, advancing one rebuild slice when it needs one.

    A missing, stale, unreadable, or legacy-empty index rebuilds itself in
    bounded slices; it reports ``index rebuilding`` until the last slice
    publishes. Without a rebuild, the empty file exists for the caller to
    append to.
    """

    advance_rebuild(registry, project_id)
    index = TranscriptIndex._reference(registry.root / project_id, project_id)
    if index.rebuilding() or index.path.exists():
        return index
    return TranscriptIndex(registry.root / project_id, project_id)


def remove_indexed_sessions(
    projects_root: Path,
    project_ids: tuple[str, ...],
    session_ids: tuple[str, ...],
    *,
    charge: Callable[[], None],
) -> None:
    """Durably remove quarantined ids from every named external index."""
    for project_id in project_ids:
        charge()
        index = TranscriptIndex._reference(projects_root / project_id, project_id)
        if not index.path.exists() and not index.rebuilding():
            continue
        for session_id in session_ids:
            charge()
            index.delete_session(session_id)


def delete_indexed_session(
    projects_root: Path, project_id: str, session_id: str
) -> str | None:
    """Best-effort coordinated cleanup; return a repair warning on failure."""

    try:
        TranscriptIndex(projects_root / project_id, project_id).delete_session(
            session_id
        )
    except (OSError, sqlite3.Error, TranscriptIndexError, ValueError) as exc:
        return (
            f"transcript search for project {project_id} still lists session "
            f"{session_id} ({exc}); run zeta project index {project_id} rebuild"
        )
    return None


def _only_appended(fd: int, info: os.stat_result, prepared: _PreparedAppend) -> bool:
    """Whether the source only grew past a read that ended on a complete row.

    The writer appended while this read ran. The prepared units stay exact for
    the bytes they read, so they commit with the read's cursor and the next
    refresh reads the growth incrementally. The last row read must still hold
    the same bytes; the caller checks the prefix digest. Anything else, such
    as a torn read end or a large boundary row, keeps the exact-identity rule.
    """

    cursor = prepared.next_cursor
    if (
        prepared.last_row is None
        or info.st_size <= cursor.source_size
        or cursor.byte_offset != cursor.source_size
    ):
        return False
    start, digest = prepared.last_row
    length = cursor.byte_offset - start
    if not 0 < length <= MAX_BOUNDARY_ROW_BYTES:
        return False
    row = os.pread(fd, length, start)
    return len(row) == length and hashlib.sha256(row).hexdigest() == digest


def _extends_linearly(
    last_entry_id: str | None, rows: Sequence[Mapping[str, Any]]
) -> bool:
    """Return whether appended rows only extend the indexed branch (no rewind)."""

    for row in rows:
        if row.get("parent_id") != last_entry_id:
            return False
        last_entry_id = row.get("id")
    return True


def _metadata(path: Path) -> dict[str, str]:
    with closing(
        sqlite3.connect(f"{path.absolute().as_uri()}?mode=ro", uri=True)
    ) as connection:
        return dict(connection.execute("SELECT key, value FROM metadata"))


def _versions(path: Path) -> tuple[int, int]:
    """Read one index file's (schema, sanitizer) versions; sqlite errors propagate."""

    metadata = _metadata(path)
    return (
        int(metadata.get("schema_version", -1)),
        int(metadata.get("sanitizer_version", -1)),
    )


def _remove_sqlite_sidecars(path: Path) -> None:
    for suffix in ("-wal", "-shm"):
        Path(f"{path}{suffix}").unlink(missing_ok=True)


def _tokens(value: str) -> list[str]:
    return [
        match.group().casefold()
        for match in _TOKEN.finditer(value)
        if _TOKEN_CHARACTER.search(match.group())
    ][:64]


def _quote(term: str) -> str:
    return '"' + term.replace('"', '""') + '"'


_SCHEMA = """
PRAGMA synchronous=FULL;
BEGIN IMMEDIATE;
CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL) WITHOUT ROWID;
CREATE TABLE session_cursors (
    session_id TEXT PRIMARY KEY,
    byte_offset INTEGER NOT NULL CHECK(byte_offset >= 0),
    last_seq INTEGER NOT NULL CHECK(last_seq >= 0),
    source_device INTEGER NOT NULL,
    source_inode INTEGER NOT NULL,
    source_mtime_ns INTEGER NOT NULL,
    source_ctime_ns INTEGER NOT NULL,
    source_size INTEGER NOT NULL CHECK(source_size >= 0),
    last_entry_id TEXT,
    tail_offset INTEGER NOT NULL CHECK(tail_offset >= 0),
    tail_seq INTEGER NOT NULL CHECK(tail_seq >= 0),
    prefix_digest TEXT
) WITHOUT ROWID;
CREATE TABLE units (
    id INTEGER PRIMARY KEY,
    unit_id TEXT NOT NULL UNIQUE,
    turn_id TEXT NOT NULL,
    project_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    seq_start INTEGER NOT NULL,
    seq_end INTEGER NOT NULL,
    started_at TEXT,
    ended_at TEXT,
    origin TEXT NOT NULL,
    kind TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    chunk_count INTEGER NOT NULL,
    text TEXT NOT NULL
);
CREATE INDEX units_session ON units(session_id);
CREATE VIRTUAL TABLE unit_fts USING fts5(
    text, content='units', content_rowid='id', tokenize='unicode61'
);
CREATE TRIGGER units_ai AFTER INSERT ON units BEGIN
    INSERT INTO unit_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER units_ad AFTER DELETE ON units BEGIN
    INSERT INTO unit_fts(unit_fts, rowid, text) VALUES('delete', old.id, old.text);
END;
CREATE TRIGGER units_au AFTER UPDATE ON units BEGIN
    INSERT INTO unit_fts(unit_fts, rowid, text) VALUES('delete', old.id, old.text);
    INSERT INTO unit_fts(rowid, text) VALUES (new.id, new.text);
END;
"""

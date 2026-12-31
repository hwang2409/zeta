"""serialized disposable index for bounded session history reads."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import secrets
import sqlite3
import threading
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import closing, contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

from ...agent.receipt import encode_json
from .. import history_status, session_files
from ..checkpoints import ConversationEntry
from . import _row_history
from .notification_context import history as association_history
from .notification_context.fold import AssociationFold

if TYPE_CHECKING:
    from ._rows import _LazyBranch

_LOGGER = logging.getLogger(__name__)


class HistoryIndexError(RuntimeError):
    """base class for derived history index failures."""


class HistoryIndexClosedError(HistoryIndexError):
    """the index has been closed and cannot be reopened."""


class HistoryIndexUnavailableError(HistoryIndexError):
    """the disposable index is missing, corrupt, or unavailable."""


class HistoryIndexThreadSafetyError(HistoryIndexError):
    """sqlite cannot safely be used by the store's executor threads."""

    def __init__(self, observed: int, *, required: int = 3) -> None:
        super().__init__(f"sqlite threadsafety {observed}; required {required}")
        self.observed = observed
        self.required = required


class StaleHistorySnapshot(HistoryIndexError):
    """the authoritative transcript changed during a history request."""


class StaleHistoryBoundary(HistoryIndexError):
    """A valid index no longer contains the requested pinned end."""


class InvalidHistoryPageRequest(HistoryIndexError):
    """the caller supplied a cursor outside the indexed history."""


@dataclass(frozen=True, slots=True)
class IndexedApprovalState:
    request_entry_id: str
    tool_call: Mapping[str, object]
    decision: str | None


@dataclass(frozen=True, slots=True)
class IndexedApprovalResolution:
    data: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class IndexedPendingApprovalPage:
    items: tuple[tuple[str, Mapping[str, object]], ...]
    next_seq: int | None


@dataclass(frozen=True, slots=True)
class IndexedHistoryPage:
    groups: tuple[tuple[ConversationEntry, ...], ...]
    start: int
    total: int
    approval_calls: Mapping[str, object]
    endpoint: str | None
    repair_generation: str | None
    nested_anchors: frozenset[str] = frozenset()
    association_owners: Mapping[str, dict] | None = None
    frontier: tuple[int, str | None] = (0, None)


class RebuildSource(NamedTuple):
    """What a full rebuild needs: the facts before the commit and its rows."""

    facts: Mapping[str, object]
    refs: Callable[[], Sequence[object]]
    rows: Callable[[Iterable[object]], Iterable[object]]


class HistoryIndex:
    """A serialized leaf owner for one store family's derived history."""

    PAGE_LIMIT = 128
    PAGE_BYTES = 1024 * 1024
    # Version 15 writers could stamp current transcript facts on stale rows.
    SCHEMA_VERSION = 16
    _NAME = "history-index.sqlite3"
    _STAGING_NAME = "history-index.sqlite3.rebuild"
    # Observer refills stage under _NAME + DETACHED_PREFIX + hex; scrub matches it.
    DETACHED_PREFIX = ".observer-"

    def __init__(
        self,
        session_dir: Path,
        directory_fd: int,
        *,
        observer: bool = False,
    ) -> None:
        self.path = session_dir / self._NAME
        self._directory_fd = directory_fd
        self._session_name = session_dir.name
        self._observer = observer
        self._lock = threading.Lock()
        self._closed = False
        self._rebuilds_cancelled = False
        self._available = False
        # Bumped by every lock-free unavailable mark, so a deferred update that
        # finishes after a newer append cannot leave stale facts available.
        self._generation = 0
        self._status_projection: tuple[int, int, tuple[object, ...]] | None = None
        self._warm_active_ids: tuple[str, ...] | None = None

    @property
    def available(self) -> bool:
        return self._available

    @property
    def generation(self) -> int:
        return self._generation

    def _check_directory(self) -> None:
        pinned = os.fstat(self._directory_fd)
        parent_fd = os.open("..", os.O_RDONLY | os.O_DIRECTORY, dir_fd=self._directory_fd)
        try:
            named = os.stat(self._session_name, dir_fd=parent_fd, follow_symlinks=False)
        except OSError as exc:
            raise HistoryIndexUnavailableError("session directory identity changed") from exc
        finally:
            os.close(parent_fd)
        if (named.st_dev, named.st_ino) != (pinned.st_dev, pinned.st_ino):
            raise HistoryIndexUnavailableError("session directory identity changed")

    def _connection(self, *, write: bool, name: str = _NAME) -> sqlite3.Connection:
        if sqlite3.threadsafety != 3:
            raise HistoryIndexThreadSafetyError(sqlite3.threadsafety)
        self._check_directory()
        read_only = self._observer or not write
        if (self._observer and write) or (
            read_only and not session_files.regular_file_exists(self._directory_fd, name)
        ):
            raise HistoryIndexUnavailableError("observer index is unavailable")
        if not self._observer:
            # Warm reopen can read the index without ever making a write connection.
            try:
                session_files.ensure_private_file(self._directory_fd, name, read_only=read_only)
            except session_files.SessionError as exc:
                raise HistoryIndexUnavailableError("invalid history index file") from exc
        path = self.path.with_name(name)
        uri = f"file:{path}?mode=ro" if read_only else str(path)
        connection = sqlite3.connect(
            uri,
            uri=read_only,
            timeout=0 if read_only else 5,
            check_same_thread=False,
        )
        try:
            self._check_directory()
            if read_only:
                connection.execute("PRAGMA busy_timeout=0")
            else:
                # The transcript is authoritative and repairs interrupted cache writes.
                connection.execute("PRAGMA journal_mode=OFF")
                connection.execute("PRAGMA synchronous=OFF")
                connection.execute("PRAGMA foreign_keys=ON")
            return connection
        except BaseException:
            connection.close()
            raise

    @staticmethod
    def _value(value: object) -> str:
        return json.dumps(value, separators=(",", ":"), sort_keys=True)

    @staticmethod
    def _value_ordered(value: object) -> str:
        # Approval-resolution data is read back and reserialized for a
        # byte-identical transcript row, so its key order must be preserved.
        return json.dumps(value, separators=(",", ":"))

    @staticmethod
    def _row(entry: object) -> tuple[int, str, str | None, str, str, str]:
        if isinstance(entry, Mapping):
            value = entry
            return (
                value["seq"], value["id"], value.get("parent_id"),
                value.get("lane", "main"), value["type"], HistoryIndex._value(value["data"]),
            )
        return (
            entry.seq,
            entry.id,
            entry.parent_id,
            entry.lane,
            entry.type,
            HistoryIndex._value(getattr(entry, "data", None)),
        )

    def _create_schema(self, connection: sqlite3.Connection) -> None:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value BLOB NOT NULL)"
        )
        connection.execute(
            "CREATE TABLE IF NOT EXISTS entries ("
            "seq INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE, parent_id TEXT, "
            "lane TEXT NOT NULL, type TEXT NOT NULL, data BLOB NOT NULL, "
            "history_group INTEGER, tui_group INTEGER)"
        )
        connection.execute("CREATE INDEX IF NOT EXISTS entries_parent ON entries(parent_id)")
        connection.execute("CREATE INDEX IF NOT EXISTS entries_type ON entries(type)")
        connection.execute("CREATE INDEX IF NOT EXISTS entries_history_group ON entries(history_group,seq)")
        connection.execute("CREATE INDEX IF NOT EXISTS entries_tui_group ON entries(tui_group,seq)")
        connection.execute(
            "CREATE TABLE IF NOT EXISTS approval_calls ("
            "request_id TEXT PRIMARY KEY, tool_call BLOB NOT NULL)"
        )
        connection.execute(
            "CREATE TABLE IF NOT EXISTS accepted_messages ("
            "delivery_id TEXT PRIMARY KEY, message BLOB NOT NULL)"
        )
        connection.execute(
            "CREATE TABLE IF NOT EXISTS message_tool_calls ("
            "entry_seq INTEGER NOT NULL, tool_ordinal INTEGER NOT NULL, "
            "entry_id TEXT NOT NULL, call_id TEXT NOT NULL, call_data BLOB NOT NULL, "
            "PRIMARY KEY(entry_seq,tool_ordinal))"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS message_tool_calls_lookup "
            "ON message_tool_calls(call_id,entry_seq)"
        )
        _row_history.create_schema(connection)
        association_history.create_table(connection)
        connection.execute(
            "CREATE TABLE IF NOT EXISTS active_approval_requests ("
            "request_id TEXT PRIMARY KEY, request_seq INTEGER NOT NULL, "
            "request_entry_id TEXT NOT NULL, tool_call BLOB NOT NULL)"
        )
        connection.execute(
            "CREATE TABLE IF NOT EXISTS active_approval_resolutions ("
            "request_id TEXT PRIMARY KEY, decision TEXT NOT NULL, data BLOB NOT NULL)"
        )
        connection.execute(
            "CREATE TABLE IF NOT EXISTS warm_rows ("
            "seq INTEGER PRIMARY KEY, byte_offset INTEGER NOT NULL, "
            "byte_length INTEGER NOT NULL, facts BLOB)"
        )

    @property
    def warm_active_ids(self) -> tuple[str, ...] | None:
        return self._warm_active_ids

    def warm_snapshot(
        self, stat: os.stat_result
    ) -> tuple[list[tuple[object, ...]], list[dict[str, object]], dict[str, object]] | None:
        """Return a compact unchanged message transcript, or require full validation."""
        with self._lock:
            self._warm_active_ids = None
            try:
                connection = self._connection(write=False)
            except (HistoryIndexError, OSError, sqlite3.Error):
                return None
            try:
                facts = history_status.stored_facts(connection)
                expected = {
                    "st_dev": stat.st_dev,
                    "st_ino": stat.st_ino,
                    "byte_boundary": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                    "ctime_ns": stat.st_ctime_ns,
                    "schema_version": self.SCHEMA_VERSION,
                }
                if (
                    facts is None
                    or type(facts.get("cwd")) is not str
                    or not facts["cwd"]
                    or type(facts.get("prefix_fingerprint")) is not str
                    or any(facts.get(key) != value for key, value in expected.items())
                ):
                    return None
                if len(bytes.fromhex(facts["prefix_fingerprint"])) != 16:
                    return None
                try:
                    expected_digest = bytes.fromhex(str(facts.get("prefix_digest")))
                    if len(expected_digest) != 32:
                        return None
                except ValueError:
                    return None
                self._warm_active_ids = tuple(
                    row[0] for row in connection.execute(
                        "SELECT id FROM entries WHERE tui_group IS NOT NULL ORDER BY seq"
                    )
                )
                if connection.execute(
                    "SELECT 1 FROM entries "
                    "WHERE type NOT IN ('message','compaction') LIMIT 1"
                ).fetchone() is not None:
                    return None
                digest = b""
                indexed_entries = connection.execute(
                    "SELECT seq,id,parent_id,lane,type,data FROM entries ORDER BY seq"
                )
                for seq, entry_id, parent_id, lane, entry_type, data in indexed_entries:
                    encoded_line = b"".join(
                        (
                            b'{"data":',
                            data.encode(),
                            b',"id":',
                            encode_json(entry_id),
                            b',"lane":',
                            encode_json(lane),
                            b',"parent_id":',
                            encode_json(parent_id),
                            b',"seq":',
                            encode_json(seq),
                            b',"type":',
                            encode_json(entry_type),
                            b"}\n",
                        )
                    )
                    digest = hashlib.sha256(digest + encoded_line).digest()
                if digest != expected_digest:
                    return None
                rows = connection.execute(
                    "SELECT e.seq,e.id,e.parent_id,e.lane,e.type,w.byte_offset,"
                    "w.byte_length,w.facts FROM entries e JOIN warm_rows w USING(seq) "
                    "ORDER BY e.seq"
                ).fetchall()
                if len(rows) != facts.get("last_seq") or any(
                    row[4] not in {"message", "compaction"} for row in rows
                ):
                    return None
                unsupported_message = connection.execute(
                    "SELECT 1 FROM entries WHERE type='message' AND ("
                    "COALESCE(json_array_length(json_extract(data,'$.message.content')),0) != 1 "
                    "OR json_extract(data,'$.message.content[0].type') != 'text' "
                    "OR EXISTS (SELECT 1 FROM json_each(json_extract(data,'$.message.metadata')) "
                    "WHERE key != 'zeta.origin')) LIMIT 1"
                ).fetchone()
                if unsupported_message is not None:
                    return None
                # Only active-branch rows reach the delivery fold, as on a cold open.
                payload_rows = connection.execute(
                    "SELECT seq,id,parent_id,lane,type,data FROM entries "
                    "WHERE tui_group IS NOT NULL AND (type='compaction' OR seq>?) "
                    "ORDER BY seq",
                    (max(0, len(rows) - 1024),),
                ).fetchall()
                payloads = [
                    {
                        "seq": row[0],
                        "id": row[1],
                        "parent_id": row[2],
                        "lane": row[3],
                        "type": row[4],
                        "data": json.loads(row[5]),
                    }
                    for row in payload_rows
                ]
                return rows, payloads, facts
            except (HistoryIndexError, OSError, sqlite3.Error, ValueError, TypeError):
                return None
            finally:
                connection.close()

    @property
    def status_projection(self) -> tuple[int, int, tuple[object, ...]] | None:
        return self._status_projection

    def invalidate_status_projection(self) -> None:
        self._status_projection = None

    def _set_meta(
        self,
        connection: sqlite3.Connection,
        facts: object,
        *,
        total: int,
        tui_total: int,
    ) -> None:
        payload = history_status.facts(facts)
        payload.update(
            schema_version=self.SCHEMA_VERSION,
            history_groups=total,
            tui_groups=tui_total,
        )
        connection.execute(
            "INSERT INTO meta(key,value) VALUES('facts',?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (self._value(payload),),
        )

    def _check_open(self) -> None:
        if self._closed:
            raise HistoryIndexClosedError("history index is closed")

    def _remove_file(self, name: str) -> None:
        try:
            os.unlink(name, dir_fd=self._directory_fd)
        except FileNotFoundError:
            pass

    def _rebuild(
        self,
        source_facts: object,
        row_refs: Sequence[object],
        validated_rows: Iterable[object],
    ) -> None:
        """Build the sidecar under a staging name, then install it atomically."""
        try:
            self._remove_file(self._STAGING_NAME)
            self._build(self._STAGING_NAME, source_facts, row_refs, validated_rows)
            os.replace(
                self._STAGING_NAME, self._NAME,
                src_dir_fd=self._directory_fd, dst_dir_fd=self._directory_fd,
            )
            self._available = True
        finally:
            self._remove_file(self._STAGING_NAME)

    def build_detached(
        self,
        source_facts: object,
        row_refs: Sequence[object],
        validated_rows: Iterable[object],
    ) -> str:
        """Build a complete sidecar under a private, unique staging name.

        An observer refill builds here without ``.lock``; the caller installs
        it with :meth:`install_detached` or removes it with ``_remove_file``.
        """
        name = f"{self._NAME}{self.DETACHED_PREFIX}{secrets.token_hex(8)}"
        os.close(session_files.open_session_file(
            self._directory_fd, name, os.O_RDWR | os.O_CREAT | os.O_EXCL,
        ))
        try:
            self._build(name, source_facts, row_refs, validated_rows)
        except BaseException:
            self._remove_file(name)
            raise
        return name

    def install_detached(self, name: str) -> None:
        os.replace(name, self._NAME, src_dir_fd=self._directory_fd, dst_dir_fd=self._directory_fd)

    def serves(self, source_facts: object) -> bool:
        """Whether the installed sidecar is current for ``source_facts``."""
        if not session_files.regular_file_exists(self._directory_fd, self._NAME):
            return False
        expected = history_status.facts(source_facts)
        try:
            with closing(self._connection(write=False)) as connection:
                stored = history_status.stored_facts(connection)
        except (HistoryIndexError, OSError, sqlite3.Error, TypeError, ValueError):
            return False
        return (
            stored is not None
            and stored.get("schema_version") == self.SCHEMA_VERSION
            and all(stored.get(key) == value for key, value in expected.items())
        )

    def _build(
        self,
        name: str,
        source_facts: object,
        row_refs: Sequence[object],
        validated_rows: Iterable[object],
    ) -> None:
        active_ids = history_status.active_ids(row_refs)
        connection: sqlite3.Connection | None = None
        try:
            connection = self._connection(write=True, name=name)
            self._create_schema(connection)
            for index in (
                "entries_parent",
                "entries_type",
                "entries_history_group",
                "entries_tui_group",
            ):
                connection.execute(f"DROP INDEX {index}")
            fold = AssociationFold(self._session_name)
            group = 0
            tui_group = 0
            # The indexed active rows, kept for the status projection below.
            active_entries: list[ConversationEntry] = []
            with connection:
                count = 0
                entry_batch: list[tuple[object, ...]] = []
                warm_batch: list[tuple[object, ...]] = []
                for ref, entry in zip(row_refs, validated_rows, strict=True):
                    if count % 2048 == 0 and self._rebuilds_cancelled:
                        raise HistoryIndexClosedError("history index rebuild cancelled")
                    count += 1
                    seq, entry_id, parent_id, lane, entry_type, encoded = self._row(entry)
                    data = (
                        entry["data"]
                        if isinstance(entry, Mapping)
                        else json.loads(encoded)
                    )
                    owner_count = len(fold.consumed_by_registration)
                    fold.feed(entry_id, parent_id, entry_type, data)
                    owns_association = len(fold.consumed_by_registration) != owner_count
                    public_data = association_history.public_entry_data(entry_type, data)
                    if public_data is not data:
                        encoded = self._value(public_data)
                    active = entry_id in active_ids
                    history_group = (
                        group if active and (owns_association or _row_history.belongs_in_history(entry_type, data)) else None
                    )
                    if active and (owns_association or _row_history.starts_next_group(entry_type, data)):
                        group += 1
                    tui_history_group = tui_group if active else None
                    if active:
                        tui_group += 1
                        active_entries.append(
                            ConversationEntry(
                                seq=seq, id=entry_id, parent_id=parent_id,
                                lane=lane, type=entry_type, data=public_data,
                            )
                        )
                    entry_batch.append(
                        (
                            seq, entry_id, parent_id, lane, entry_type, encoded,
                            history_group, tui_history_group,
                        )
                    )
                    warm_batch.append(
                        (
                            seq,
                            int(getattr(ref, "offset", 0)),
                            int(getattr(ref, "length", 0)),
                            self._value(history_status.warm_facts(getattr(ref, "facts", None))),
                        )
                    )
                    if len(entry_batch) == 2048:
                        connection.executemany(
                            "INSERT INTO entries("
                            "seq,id,parent_id,lane,type,data,history_group,tui_group) "
                            "VALUES(?,?,?,?,?,?,?,?)",
                            entry_batch,
                        )
                        connection.executemany(
                            "INSERT INTO warm_rows(seq,byte_offset,byte_length,facts) "
                            "VALUES(?,?,?,?)",
                            warm_batch,
                        )
                        entry_batch.clear()
                        warm_batch.clear()
                    if active:
                        _row_history.write_text(
                            connection, seq, entry_id, entry_type, public_data
                        )
                    if active and entry_type == "message":
                        self._write_tool_calls(connection, seq, entry_id, data)
                        for approval in data.get("approval_requests", ()):
                            connection.execute(
                                "INSERT OR REPLACE INTO approval_calls(request_id,tool_call) VALUES(?,?)",
                                (approval["request_id"], self._value(approval["tool_call"])),
                            )
                            connection.execute(
                                "INSERT INTO active_approval_requests(request_id,request_seq,request_entry_id,tool_call) VALUES(?,?,?,?)",
                                (approval["request_id"], seq, entry_id, self._value(approval["tool_call"])),
                            )
                    if active and entry_type == "approval_resolution":
                        connection.execute(
                            "INSERT INTO active_approval_resolutions(request_id,decision,data) VALUES(?,?,?)",
                            (data["request_id"], data["decision"], self._value_ordered(data)),
                        )
                    if active and entry_type == "client_delivery" and isinstance(data.get("accepted_message"), dict):
                        connection.execute(
                            "INSERT OR REPLACE INTO accepted_messages(delivery_id,message) VALUES(?,?)",
                            (data["delivery_id"], self._value(data["accepted_message"])),
                        )
                connection.executemany(
                    "INSERT INTO entries("
                    "seq,id,parent_id,lane,type,data,history_group,tui_group) "
                    "VALUES(?,?,?,?,?,?,?,?)",
                    entry_batch,
                )
                connection.executemany(
                    "INSERT INTO warm_rows(seq,byte_offset,byte_length,facts) "
                    "VALUES(?,?,?,?)",
                    warm_batch,
                )
                association_history.write_owners(connection, fold)
                connection.execute("CREATE INDEX entries_parent ON entries(parent_id)")
                connection.execute("CREATE INDEX entries_type ON entries(type)")
                connection.execute(
                    "CREATE INDEX entries_history_group ON entries(history_group,seq)"
                )
                connection.execute(
                    "CREATE INDEX entries_tui_group ON entries(tui_group,seq)"
                )
                self._set_meta(
                    connection, source_facts, total=group, tui_total=tui_group
                )
                self._status_projection = history_status.write(
                    connection, active_entries
                )
                connection.execute(
                    "INSERT INTO meta(key,value) VALUES('startup_projection',?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    (
                        self._value(
                            {
                                "active_head": self._row(row_refs[-1])[1] if row_refs else None,
                                "row_count": count,
                                "resident_tail_start": max(1, count - 1023) if count else 0,
                            }
                        ),
                    ),
                )
        finally:
            if connection is not None:
                connection.close()

    @staticmethod
    def _entry_digest(previous: bytes, entry: object) -> bytes:
        value = entry if isinstance(entry, Mapping) else entry.to_dict()
        return hashlib.sha256(previous + encode_json(value) + b"\n").digest()

    def _suffix_start(
        self,
        stored: Mapping[str, object],
        expected: Mapping[str, object],
        rows: Sequence[object],
    ) -> int | None:
        return _row_history.history_index_suffix_start(
            stored, expected, rows, schema_version=self.SCHEMA_VERSION,
            row=self._row, digest_entry=self._entry_digest,
        )

    def _project_entries(
        self, entries: tuple[object, ...], total: int, tui_total: int
    ) -> tuple[list[tuple[object, int | None, int]], int, int]:
        return _row_history.project_history_entries(
            entries, total, tui_total, data=lambda entry: dict(entry.data),
            belongs=_row_history.belongs_in_history, starts=_row_history.starts_next_group,
        )

    def _write_tool_calls(
        self,
        connection: sqlite3.Connection,
        seq: int,
        entry_id: str,
        data: Mapping[str, object],
    ) -> None:
        message = data.get("message")
        if not isinstance(message, Mapping):
            return
        content = message.get("content")
        if not isinstance(content, list):
            return
        ordinal = 0
        for block in content:
            if not isinstance(block, Mapping) or block.get("type") != "tool_use":
                continue
            call = block.get("tool_call")
            call_id = call.get("id") if isinstance(call, Mapping) else None
            if not isinstance(call_id, str):
                continue
            connection.execute(
                "INSERT OR REPLACE INTO message_tool_calls("
                "entry_seq,tool_ordinal,entry_id,call_id,call_data) VALUES(?,?,?,?,?)",
                (seq, ordinal, entry_id, call_id, self._value(call)),
            )
            ordinal += 1

    def _write_correlations(
        self, connection: sqlite3.Connection, entries: tuple[object, ...]
    ) -> None:
        for entry in entries:
            data = dict(entry.data)
            _row_history.write_text(
                connection, entry.seq, entry.id, entry.type, data
            )
            if entry.type == "message":
                self._write_tool_calls(connection, entry.seq, entry.id, data)
                for approval in data.get("approval_requests", ()):
                    connection.execute(
                        "INSERT OR REPLACE INTO approval_calls(request_id,tool_call) VALUES(?,?)",
                        (approval["request_id"], self._value(approval["tool_call"])),
                    )
                    connection.execute(
                        "INSERT INTO active_approval_requests(request_id,request_seq,request_entry_id,tool_call) VALUES(?,?,?,?)",
                        (
                            approval["request_id"],
                            entry.seq,
                            entry.id,
                            self._value(approval["tool_call"]),
                        ),
                    )
            if entry.type == "approval_resolution":
                connection.execute(
                    "INSERT INTO active_approval_resolutions(request_id,decision,data) VALUES(?,?,?)",
                    (data["request_id"], data["decision"], self._value_ordered(data)),
                )
            accepted = data.get("accepted_message")
            if entry.type == "client_delivery" and isinstance(accepted, dict):
                connection.execute(
                    "INSERT OR REPLACE INTO accepted_messages(delivery_id,message) VALUES(?,?)",
                    (data["delivery_id"], self._value(accepted)),
                )

    def _prove_extension(
        self,
        connection: sqlite3.Connection,
        stored: Mapping[str, object],
        entries: tuple[object, ...],
        branch: _LazyBranch,
    ) -> None:
        """The one gate for extending the index with a delta instead of a rebuild.

        Every append route (direct post-fsync apply, checked suffix catch-up,
        re-apply after a rebuild) and every row type passes here before any
        write. The registration fact comes from the physical refs, which every
        load path (full, warm, durable writer reload) counts. Anything not
        proven raises, and the caller falls back to catch-up, then a rebuild.
        """
        indexed_last_seq = int(
            connection.execute("SELECT COALESCE(MAX(seq),0) FROM entries").fetchone()[0]
        )
        if indexed_last_seq + 1 != self._row(entries[0])[0]:
            raise HistoryIndexUnavailableError("history index delta is not contiguous")
        if stored.get("schema_version") != self.SCHEMA_VERSION:
            raise HistoryIndexUnavailableError("outdated history index schema")
        if association_history.requires_rebuild(entries, branch.proves_no_registrations):
            raise HistoryIndexUnavailableError("association ownership requires a rebuild")
        ack_targets = tuple(
            entry.data["notification_id"] for entry in entries if entry.type == "notification_ack"
        )
        if not ack_targets:
            return
        # The direct predecessor or checked suffix has already proven the
        # prefix digest. Check the physical boundary too: MAX(seq) above
        # guards the tip, and these primary-key probes guard its rows.
        # This is not an audit for arbitrary damage inside a disposable cache.
        last_seq = stored.get("last_seq")
        tip = branch.physical_ref(last_seq) if type(last_seq) is int else None
        if tip is None or tip.seq != indexed_last_seq or tip.id != stored.get("last_id"):
            raise HistoryIndexUnavailableError("ack has no validated history index predecessor")
        for seq in range(max(1, tip.seq - 1), tip.seq + 1):
            ref = tip if seq == tip.seq else branch.physical_ref(seq)
            row = connection.execute(
                "SELECT id,parent_id,lane,type FROM entries WHERE seq=?", (seq,)
            ).fetchone()
            if ref is None or row != (ref.id, ref.parent_id, ref.lane, ref.type):
                raise HistoryIndexUnavailableError("ack does not match history index predecessor rows")
        if not _row_history.ack_targets_pending(connection, ack_targets):
            raise HistoryIndexUnavailableError("ack target is not pending in the history index")

    def _append_entries(
        self,
        connection: sqlite3.Connection,
        facts: object,
        entries: tuple[object, ...],
        stored: Mapping[str, object],
        branch: _LazyBranch,
    ) -> None:
        if not entries:
            return
        # Prove before writes: the disposable sidecar uses journal_mode=OFF.
        self._prove_extension(connection, stored, entries, branch)
        try:
            self._write_delta(connection, facts, entries, stored)
        except Exception:
            # journal_mode=OFF cannot promise a rollback of a partial delta.
            # Commit the loss of the facts instead: every reader and catch-up
            # then sees a cache miss, and the caller rebuilds.
            with suppress(sqlite3.Error):
                connection.execute("DELETE FROM meta WHERE key='facts'")
                connection.commit()
            raise

    def _write_delta(
        self,
        connection: sqlite3.Connection,
        facts: object,
        entries: tuple[object, ...],
        stored: Mapping[str, object],
    ) -> None:
        projected, total, tui_total = self._project_entries(
            entries,
            int(stored.get("history_groups", 0)),
            int(stored.get("tui_groups", 0)),
        )
        connection.executemany(
            "INSERT INTO entries("
            "seq,id,parent_id,lane,type,data,history_group,tui_group) "
            "VALUES(?,?,?,?,?,?,?,?)",
            (
                (*self._row(entry), group, tui_group)
                for entry, group, tui_group in projected
            ),
        )
        from ._rows import row_facts

        lengths = [len(encode_json(entry.to_dict())) + 1 for entry in entries]
        offset = int(history_status.facts(facts)["byte_boundary"]) - sum(lengths)
        warm_rows = []
        for entry, length in zip(entries, lengths, strict=True):
            warm_rows.append(
                (
                    entry.seq,
                    offset,
                    length,
                    self._value(history_status.warm_facts(row_facts(entry))),
                )
            )
            offset += length
        connection.executemany(
            "INSERT INTO warm_rows(seq,byte_offset,byte_length,facts) VALUES(?,?,?,?)",
            warm_rows,
        )
        self._write_correlations(connection, entries)
        self._set_meta(
            connection, facts, total=total, tui_total=tui_total
        )
        self._status_projection = history_status.update(
            connection, self._status_projection, entries
        )

    def catch_up_validated(
        self, source_facts: object, validated_rows: _LazyBranch
    ) -> bool:
        """Append only rows after a matching indexed boundary."""
        with self._lock:
            return self._catch_up_unlocked(source_facts, validated_rows)

    def _catch_up_unlocked(
        self, source_facts: object, validated_rows: _LazyBranch
    ) -> bool:
        self._check_open()
        if self._observer:
            return False
        expected = history_status.facts(source_facts)
        try:
            with closing(self._connection(write=True)) as connection, connection:
                self._create_schema(connection)
                connection.execute("BEGIN IMMEDIATE")
                stored = history_status.stored_facts(connection)
                if stored is None:
                    return False
                if all(
                    stored.get(key) == value for key, value in expected.items()
                ) and stored.get("schema_version") == self.SCHEMA_VERSION:
                    self._status_projection = history_status.load(connection)
                else:
                    suffix_start = self._suffix_start(stored, expected, validated_rows)
                    if suffix_start is None:
                        return False
                    self._append_entries(
                        connection, source_facts, tuple(validated_rows[suffix_start:]), stored, validated_rows
                    )
            self._available = True
            return True
        except (HistoryIndexError, OSError, sqlite3.Error, TypeError, ValueError, json.JSONDecodeError):
            self._available = False
            return False

    def sync_validated(
        self,
        source_facts: object,
        row_refs: Iterable[object],
        validated_rows: Iterable[object] | Callable[[], Iterable[object]] | None = None,
    ) -> None:
        """Make the disposable index match validated authority without retaining it."""
        with self._lock:
            self._sync_unlocked(source_facts, row_refs, validated_rows)

    def _sync_unlocked(
        self,
        source_facts: object,
        row_refs: Iterable[object],
        validated_rows: Iterable[object] | Callable[[], Iterable[object]] | None = None,
    ) -> None:
        self._check_open()
        if self._observer:
            self._available = session_files.regular_file_exists(self._directory_fd, self._NAME)
            return
        refs = tuple(row_refs)
        def rows() -> Iterable[object]:
            if validated_rows is None:
                return refs
            return validated_rows() if callable(validated_rows) else validated_rows
        expected = history_status.facts(source_facts)
        try:
            connection = self._connection(write=True)
            try:
                self._create_schema(connection)
                stored = history_status.stored_facts(connection)
                warm_count = connection.execute(
                    "SELECT COUNT(*) FROM warm_rows"
                ).fetchone()[0]
                if (
                    stored is not None
                    and all(
                        stored.get(key) == value for key, value in expected.items()
                    )
                    and stored.get("schema_version") == self.SCHEMA_VERSION
                    and warm_count == len(refs)
                ):
                    self._status_projection = history_status.load(connection)
                    self._available = True
                    return
            finally:
                connection.close()
            # A schema mismatch is a cache miss, even if all log facts match.
            self._rebuild(source_facts, refs, rows())
        except (
            HistoryIndexError,
            OSError,
            sqlite3.Error,
            TypeError,
            ValueError,
            json.JSONDecodeError,
        ):
            self._available = False
            try:
                self._rebuild(source_facts, refs, rows())
            except (
                HistoryIndexError,
                OSError,
                sqlite3.Error,
                TypeError,
                ValueError,
                json.JSONDecodeError,
            ):
                self._available = False

    def update_after_unlock(
        self,
        directory_fd: int,
        facts: Mapping[str, object],
        generation: int,
        branch: _LazyBranch,
        entries: tuple[object, ...] = (),
        *,
        predecessor: Mapping[str, object] | None = None,
        catch_up: bool = True,
        rebuild: RebuildSource | None = None,
    ) -> bool | None:
        """Bring the index to ``facts`` (captured under the append lock) after
        the lock is released.

        Returns True when the index is current, False when it cannot catch up,
        and None when a later append raced it: it writes only while the log
        still ends at ``facts``, and any mark since ``generation`` keeps the
        index unavailable, so a later append always wins. ``entries`` is a
        commit's delta. Direct apply requires a match with the validated
        ``predecessor``; otherwise use checked suffix catch-up, then ``rebuild``.
        """
        with self._lock:
            try:
                self._check_open()
                if self._observer:
                    return False
                log = os.stat("conversation.jsonl", dir_fd=directory_fd, follow_symlinks=False)
                if (log.st_dev, log.st_ino, log.st_size) != (
                    facts["st_dev"], facts["st_ino"], facts["byte_boundary"]
                ):
                    return None  # the later append's update owns the index now
                done = (
                    bool(entries) and predecessor is not None
                    and (self._available or not catch_up)
                    and self._apply_unlocked(facts, entries, predecessor, branch)
                )
                if not done and catch_up:
                    done = self._catch_up_unlocked(facts, branch)
                    if not done and rebuild is not None:
                        if self._stored_after(facts):
                            return None  # a later writer won after the log check
                        refs = rebuild.refs()
                        self._sync_unlocked(rebuild.facts, refs, lambda: rebuild.rows(refs))
                        done = self._apply_unlocked(facts, entries, rebuild.facts, branch)
            except HistoryIndexClosedError:
                return False  # the store closed first; nothing to write
            except Exception:  # derived state never fails the commit
                _LOGGER.warning("history index update failed", exc_info=True)
                done = False
            # A lock-free mark bumps the generation before it clears the flag,
            # so checking after the set lets every later mark win.
            if self._generation != generation:
                self._available = False
                return None
            if not done:
                self._available = False
            return done

    def _stored_after(self, facts: Mapping[str, object]) -> bool:
        """Whether the sidecar already records rows past ``facts``."""
        try:
            with closing(self._connection(write=False)) as connection:
                stored = history_status.stored_facts(connection)
        except (HistoryIndexError, OSError, sqlite3.Error, TypeError, ValueError):
            return False
        last_seq = stored.get("last_seq") if stored is not None else None
        return isinstance(last_seq, int) and last_seq > facts["last_seq"]  # type: ignore[operator]

    def _apply_unlocked(
        self, facts: object, entries: tuple[object, ...], predecessor: Mapping[str, object],
        branch: _LazyBranch,
    ) -> bool:
        """Prove the predecessor for every direct post-fsync delta.

        Even an ordinary append would bless stale rows by stamping new facts.
        """
        try:
            with closing(self._connection(write=True)) as connection, connection:
                # A different store can write the sidecar. Keep the prefix check,
                # physical row checks and delta write in one SQLite transaction.
                connection.execute("BEGIN IMMEDIATE")
                stored = history_status.stored_facts(connection) or {}
                if not all(
                    key in stored and stored[key] == predecessor[key]
                    for key in ("st_dev", "st_ino", "repair_generation", "last_seq", "last_id", "prefix_digest")
                ):
                    return False
                self._append_entries(connection, facts, entries, stored, branch)
            self._available = True
            return True
        except (HistoryIndexUnavailableError, OSError, sqlite3.Error, TypeError, ValueError):
            return False

    def _page_bounds(
        self, request: Mapping[str, object], total: int
    ) -> tuple[int, int]:
        if request.get("backward"):
            raw_before = request.get("before")
            if raw_before is None:
                before = total + 1
            else:
                before = int(raw_before)
                if before < 0 or before > total:
                    raise InvalidHistoryPageRequest("before must not exceed history end")
            return max(0, before - self.PAGE_LIMIT), before
        start = int(request.get("offset", 0))
        if start < 0:
            raise InvalidHistoryPageRequest("offset must be nonnegative")
        if start > total:
            return start, start
        return start, min(total + 1, start + self.PAGE_LIMIT)

    def _read_groups(
        self, connection: sqlite3.Connection, start: int, stop: int
    ) -> tuple[tuple[tuple[ConversationEntry, ...], ...], set[str]]:
        raw = connection.execute(
            "SELECT seq,id,parent_id,lane,type,data,history_group FROM entries "
            "WHERE history_group>=? AND history_group<? ORDER BY seq",
            (start, stop),
        ).fetchall()
        groups: list[list[ConversationEntry]] = [[] for _ in range(stop - start)]
        request_ids: set[str] = set()
        for seq, entry_id, parent_id, lane, entry_type, data_json, group in raw:
            data = json.loads(data_json)
            if entry_type == "approval_resolution":
                request_ids.add(data["request_id"])
            if entry_type == "client_delivery" and data.get("status") in {"delivered", "dropped"}:
                accepted = connection.execute(
                    "SELECT message FROM accepted_messages WHERE delivery_id=?",
                    (data.get("delivery_id"),),
                ).fetchone()
                if accepted is not None:
                    data = {**data, "_accepted_message": json.loads(accepted[0])}
            groups[int(group) - start].append(
                ConversationEntry(seq, entry_id, parent_id, lane, entry_type, data)
            )
        return tuple(tuple(group) for group in groups), request_ids

    def _approval_calls(
        self, connection: sqlite3.Connection, request_ids: set[str]
    ) -> dict[str, object]:
        if not request_ids:
            return {}
        placeholders = ",".join("?" for _ in request_ids)
        return {
            request_id: json.loads(tool_call)
            for request_id, tool_call in connection.execute(
                f"SELECT request_id,tool_call FROM approval_calls WHERE request_id IN ({placeholders})",
                tuple(request_ids),
            ).fetchall()
        }

    def _query_page(
        self,
        connection: sqlite3.Connection,
        request: Mapping[str, object],
        total: int,
        stored: Mapping[str, object],
    ) -> IndexedHistoryPage:
        start, stop = self._page_bounds(request, total)
        groups, request_ids = self._read_groups(connection, start, stop)
        groups = _row_history.settle_notifications(connection, groups)
        endpoint_row = connection.execute(
            "SELECT id FROM entries WHERE history_group=? ORDER BY seq DESC LIMIT 1",
            (total - 1,),
        ).fetchone() if total else None
        return IndexedHistoryPage(
            groups,
            start,
            total,
            self._approval_calls(connection, request_ids),
            endpoint_row[0] if endpoint_row else None, stored.get("repair_generation"),
            _row_history.nested_anchors(connection, groups),
            association_history.read_owners(connection, groups) or None,
            (stored["last_seq"], stored["last_id"]),
        )

    def page(self, request: object, g0: object) -> IndexedHistoryPage:
        """Return at most one bounded group page; the caller performs g1."""
        with self._lock:
            self._check_open()
            if not self._available and not self._observer:
                raise HistoryIndexUnavailableError("history index is unavailable")
            connection: sqlite3.Connection | None = None
            try:
                page_request = request if isinstance(request, Mapping) else vars(request)
                connection = self._connection(write=False)
                connection.execute("BEGIN")
                stored = history_status.stored_facts(connection)
                requested = history_status.facts(g0)
                if stored is None or stored.get("schema_version") != self.SCHEMA_VERSION or any(
                    stored.get(key) != value for key, value in requested.items()
                ):
                    self._available = False
                    raise StaleHistorySnapshot
                current_total = int(stored.get("history_groups", 0))
                total = int(page_request.get("end", current_total))
                if total < 0 or total > current_total:
                    raise StaleHistoryBoundary
                return self._query_page(connection, page_request, total, stored)
            except HistoryIndexError:
                raise
            except (OSError, sqlite3.Error, TypeError, ValueError, json.JSONDecodeError) as exc:
                raise HistoryIndexUnavailableError("history index page failed") from exc
            finally:
                if connection is not None:
                    connection.close()

    @contextmanager
    def _tui_snapshot(self) -> Iterator[tuple[sqlite3.Connection, dict[str, object]]]:
        """One read of the sidecar and the facts it was built from."""
        with self._lock:
            self._check_open()
            try:
                with closing(self._connection(write=False)) as connection:
                    connection.execute("BEGIN")
                    stored = history_status.stored_facts(connection)
                    if stored is None or stored.get("schema_version") != self.SCHEMA_VERSION:
                        raise StaleHistorySnapshot
                    yield connection, stored
            except (OSError, sqlite3.Error, TypeError, ValueError) as exc:
                raise HistoryIndexUnavailableError("TUI history index read failed") from exc

    @contextmanager
    def _tui_read(self, g0: object) -> Iterator[tuple[sqlite3.Connection, dict[str, object]]]:
        with self._tui_snapshot() as (connection, stored):
            if any(
                stored.get(key) != value
                for key, value in history_status.facts(g0).items()
            ):
                raise StaleHistorySnapshot
            yield connection, stored

    def tui_page(self, request: object, g0: object) -> IndexedHistoryPage:
        with self._tui_read(g0) as (connection, stored):
            page_request = request if isinstance(request, Mapping) else vars(request)
            current_total = int(stored.get("tui_groups", 0))
            total = int(page_request.get("end", current_total))
            if total < 0 or total > current_total:
                raise StaleHistorySnapshot
            start, stop = self._page_bounds(page_request, total)
            rows = connection.execute(
                "SELECT seq,id,parent_id,lane,type,data FROM entries "
                "WHERE tui_group>=? AND tui_group<? ORDER BY tui_group",
                (start, stop),
            ).fetchall()
            groups = tuple(
                (
                    ConversationEntry(
                        seq, entry_id, parent_id, lane, entry_type, json.loads(data)
                    ),
                )
                for seq, entry_id, parent_id, lane, entry_type, data in rows
            )
            endpoint = connection.execute(
                "SELECT id FROM entries WHERE tui_group=?", (total - 1,)
            ).fetchone() if total else None
            return IndexedHistoryPage(
                groups,
                start,
                total,
                {},
                endpoint[0] if endpoint else None,
                stored.get("repair_generation")
                if isinstance(stored.get("repair_generation"), str)
                else None,
                association_owners=association_history.read_owners(connection, groups) or None,
            )

    def tui_search(
        self,
        query: str,
        limit: int,
        cancel: threading.Event | None = None,
    ) -> tuple[tuple[tuple[str, int], ...], dict[str, object]]:
        """Search the sidecar as stored; the caller checks the returned facts
        with ``extends_to``."""
        with self._tui_snapshot() as (connection, stored):
            return _row_history.search(connection, query, limit, cancel), stored

    def extends_to(
        self, stored: Mapping[str, object], facts: object, rows: Sequence[object]
    ) -> bool:
        """Whether ``stored`` describes ``facts`` or a prefix that ``rows`` only
        append to: same log file and repair generation, a byte boundary not past
        the log's, and a parent-linked suffix whose digest chain reaches the
        current prefix digest. A rewrite, branch switch, or repair fails it."""
        expected = history_status.facts(facts)
        return all(
            stored.get(key) == value for key, value in expected.items()
        ) or self._suffix_start(stored, expected, rows) is not None

    def user_dependency(
        self, before_seq: int, g0: object
    ) -> ConversationEntry | None:
        with self._tui_read(g0) as (connection, _):
            row = connection.execute(
                "SELECT seq,id,parent_id,lane,type,data FROM entries "
                "WHERE seq<? AND tui_group IS NOT NULL AND type='message' "
                "AND json_extract(data,'$.message.role')='user' "
                "AND COALESCE(json_extract(data,"
                "'$.message.metadata.\"zeta.origin\"'),'')!='harness_nudge' "
                "ORDER BY seq DESC LIMIT 1",
                (before_seq,),
            ).fetchone()
            if row is None:
                return None
            seq, entry_id, parent_id, lane, entry_type, data = row
            return ConversationEntry(
                seq, entry_id, parent_id, lane, entry_type, json.loads(data)
            )

    def tool_call_dependency(
        self, call_id: str, before_seq: int, g0: object
    ) -> ConversationEntry | None:
        with self._tui_read(g0) as (connection, _):
            row = connection.execute(
                "SELECT e.seq,e.id,e.parent_id,e.lane,t.call_data "
                "FROM message_tool_calls t JOIN entries e ON e.seq=t.entry_seq "
                "WHERE t.call_id=? AND t.entry_seq<? AND e.history_group IS NOT NULL "
                "ORDER BY t.entry_seq DESC,t.tool_ordinal DESC LIMIT 1",
                (call_id, before_seq),
            ).fetchone()
            if row is None:
                return None
            seq, entry_id, parent_id, lane, call_data = row
            return _tool_call_entry(
                seq, entry_id, parent_id, lane, json.loads(call_data)
            )

    def notification_dependency(
        self, notification_id: str, before_seq: int, g0: object
    ) -> ConversationEntry | None:
        with self._tui_read(g0) as (connection, _):
            row = connection.execute(
                "SELECT seq,id,parent_id,lane,type,data FROM entries "
                "WHERE id=? AND type='notification' AND seq<? AND tui_group IS NOT NULL",
                (notification_id, before_seq),
            ).fetchone()
            if row is None:
                return None
            seq, entry_id, parent_id, lane, entry_type, data = row
            return ConversationEntry(
                seq, entry_id, parent_id, lane, entry_type, json.loads(data)
            )

    def approval_call(self, request_id: str, g0: object) -> Mapping[str, object] | None:
        with self._tui_read(g0) as (connection, _):
            row = connection.execute(
                "SELECT tool_call FROM active_approval_requests WHERE request_id=?",
                (request_id,),
            ).fetchone()
            return None if row is None else json.loads(row[0])

    def _approval_query(
        self,
        facts: object,
        query: str,
        parameters: tuple[object, ...] = (),
    ) -> list[tuple[object, ...]]:
        with self._lock:
            self._check_open()
            if not self._available and not self._observer:
                raise HistoryIndexUnavailableError("history index is unavailable")
            connection: sqlite3.Connection | None = None
            try:
                connection = self._connection(write=False)
                stored = history_status.stored_facts(connection)
                expected = history_status.facts(facts)
                if stored is None or any(
                    stored.get(key) != value for key, value in expected.items()
                ):
                    # A facts mismatch around an approval read is transient: the
                    # caller (_decide_approval) falls back to the resident
                    # projection. Do not clear _available; only the history-page
                    # path owns the sidecar rebuild, so clearing it here would
                    # make the "never marks it unavailable" docstring false.
                    raise StaleHistorySnapshot
                return connection.execute(query, parameters).fetchall()
            except HistoryIndexError:
                raise
            except (OSError, sqlite3.Error, TypeError, ValueError, json.JSONDecodeError) as exc:
                raise HistoryIndexUnavailableError("approval index query failed") from exc
            finally:
                if connection is not None:
                    connection.close()

    def approval_state(
        self, facts: object, request_id: str
    ) -> IndexedApprovalState | None:
        rows = self._approval_query(
            facts,
            "SELECT r.request_entry_id,r.tool_call,s.decision FROM active_approval_requests r "
            "LEFT JOIN active_approval_resolutions s USING(request_id) "
            "WHERE r.request_id=?",
            (request_id,),
        )
        if not rows:
            return None
        request_entry_id, tool_call, decision = rows[0]
        return IndexedApprovalState(request_entry_id, json.loads(tool_call), decision)

    def approval_resolution(
        self, facts: object, request_id: str
    ) -> IndexedApprovalResolution | None:
        rows = self._approval_query(
            facts,
            "SELECT data FROM active_approval_resolutions WHERE request_id=?",
            (request_id,),
        )
        return (
            None
            if not rows
            else IndexedApprovalResolution(json.loads(rows[0][0]))
        )

    def pending_approval_page(
        self, facts: object, after_seq: int, limit: int = PAGE_LIMIT
    ) -> IndexedPendingApprovalPage:
        if not 1 <= limit <= self.PAGE_LIMIT:
            raise InvalidHistoryPageRequest("invalid pending approval page limit")
        # ``limit`` bounds distinct message seqs, not rows: a page returns every
        # pending request of the first ``limit`` pending messages after
        # ``after_seq``. The cursor is a seq with a strict ``>``, so ending a
        # page inside a message would skip its remaining requests forever.
        rows = self._approval_query(
            facts,
            "SELECT r.request_id,r.request_seq,r.tool_call "
            "FROM active_approval_requests r "
            "LEFT JOIN active_approval_resolutions s USING(request_id) "
            "WHERE s.request_id IS NULL AND r.request_seq IN ("
            "  SELECT seq FROM ("
            "    SELECT DISTINCT r2.request_seq AS seq "
            "    FROM active_approval_requests r2 "
            "    LEFT JOIN active_approval_resolutions s2 ON s2.request_id=r2.request_id "
            "    WHERE s2.request_id IS NULL AND r2.request_seq>? "
            "    ORDER BY seq LIMIT ?"
            "  )"
            ") ORDER BY r.request_seq",
            (after_seq, limit),
        )
        seqs = {row[1] for row in rows}
        return IndexedPendingApprovalPage(
            tuple((request_id, json.loads(tool_call)) for request_id, _seq, tool_call in rows),
            int(rows[-1][1]) if len(seqs) == limit else None,
        )

    def _mark_unavailable(self) -> None:
        self._generation += 1
        self._available = False

    def cancel_rebuilds(self) -> None:
        """Stop a running and every later rebuild; its owner store is closing."""
        self._rebuilds_cancelled = True

    def close(self) -> None:
        with self._lock:
            self._closed = True


def _tool_call_entry(
    seq: int, entry_id: str, parent_id: str | None, lane: str, call: object
) -> ConversationEntry:
    return ConversationEntry(
        seq,
        entry_id,
        parent_id,
        lane,
        "message",
        {
            "message": {
                "role": "assistant",
                "content": [{"type": "tool_use", "tool_call": call}],
            }
        },
    )

"""Owned observations, content-addressed payloads, and bounded writer maintenance."""

from __future__ import annotations

import json
import re
import sqlite3
import time
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

from ...session_incarnation import SessionOwner
from ..redaction import MAX_CONTENT_BYTES, REPRESENTATION_VERSION, canonicalize

# One discriminated table keeps liveness queries and deletion in one index.
# Each ordered part/output is its own observation; each may have one payload.
KINDS = frozenset({
    "logical_call", "logical_call_part", "provider_attempt", "attempt_output",
    "tool", "acp", "effect", "decision", "version",
})
SCHEMA = (
    """CREATE TABLE content_blobs (
        hash TEXT PRIMARY KEY, codec TEXT NOT NULL CHECK(codec='zlib'),
        uncompressed_bytes INTEGER NOT NULL, compressed_bytes INTEGER NOT NULL,
        content BLOB NOT NULL
    ) WITHOUT ROWID""",
    f"""CREATE TABLE content_observations (
        source_session_id TEXT NOT NULL, source_incarnation_id TEXT NOT NULL,
        group_id TEXT NOT NULL, kind TEXT NOT NULL CHECK(kind IN ({','.join(map(repr, sorted(KINDS)))})),
        ordinal INTEGER NOT NULL CHECK(ordinal>=0), created_ns INTEGER NOT NULL,
        PRIMARY KEY(source_session_id, source_incarnation_id, group_id, kind, ordinal)
    ) WITHOUT ROWID""",
    """CREATE TABLE content_refs (
        source_session_id TEXT NOT NULL, source_incarnation_id TEXT NOT NULL,
        group_id TEXT NOT NULL, kind TEXT NOT NULL, ordinal INTEGER NOT NULL,
        blob_hash TEXT REFERENCES content_blobs(hash), source_ref TEXT,
        CHECK((blob_hash IS NULL) != (source_ref IS NULL)),
        PRIMARY KEY(source_session_id, source_incarnation_id, group_id, kind, ordinal),
        FOREIGN KEY(source_session_id, source_incarnation_id, group_id, kind, ordinal)
            REFERENCES content_observations ON DELETE CASCADE
    ) WITHOUT ROWID""",
    "CREATE INDEX content_blob_refs ON content_refs(blob_hash)",
)
_OWNER = "source_session_id,source_incarnation_id"
_KEY = f"{_OWNER},group_id,kind,ordinal"
_MATCH = f"({_KEY})=(?,?,?,?,?)"
_JOIN = f"LEFT JOIN content_refs USING ({_KEY})"


class Result(NamedTuple):
    status: str
    content: object = None


@dataclass(frozen=True, slots=True)
class TranscriptRef:
    """A source row identity; a child run never supplies its own SessionOwner."""

    owner: SessionOwner
    root_session_id: str
    entry_seq: int
    entry_id: str
    expected_redacted_hash: str
    child_run_id: str | None = None
    block_identity: str | None = None
    tool_call_id: str | None = None
    representation_version: int = REPRESENTATION_VERSION

    def __post_init__(self) -> None:
        # The logical root and authenticated run are query dimensions, not a
        # fallback if the exact native owner is unavailable.
        if self.owner.source_session_id != self.root_session_id:
            raise ValueError("source reference must inherit its top-level owner")
        if (type(self.entry_seq) is not int or not 0 <= self.entry_seq < 2**63
                or not re.fullmatch(r"[0-9a-f]{64}", self.expected_redacted_hash)):
            raise ValueError("invalid source reference")
        for label in (self.entry_id, self.child_run_id, self.block_identity, self.tool_call_id):
            if label is not None and (not label or len(label) > 256 or canonicalize(label).data != json.dumps(label).encode("ascii")):
                raise ValueError("invalid source identity")

    def resolve(self, home: Path, load: Callable[[TranscriptRef], SourceValue | None]) -> Result:
        """The adapter authenticates the root/run and reads the exact physical sequence."""
        if self.owner.liveness(home) != "live":
            return Result("deleted")
        if self.representation_version != REPRESENTATION_VERSION:
            return Result("unavailable")
        try:
            found = load(self)
        except (OSError, ValueError):
            found = None
        if self.owner.liveness(home) != "live":
            return Result("deleted")
        if found is None or found.owner != self.owner or found.child_run_id != self.child_run_id:
            return Result("unavailable")
        if (found.entry_seq, found.entry_id, found.block_identity, found.tool_call_id) != (
            self.entry_seq, self.entry_id, self.block_identity, self.tool_call_id,
        ):
            return Result("hash_mismatch")
        content = canonicalize(found.value)
        if content.hash != self.expected_redacted_hash:
            return Result("hash_mismatch")
        if self.owner.liveness(home) != "live":
            return Result("deleted")
        return Result("available", json.loads(content.data))


@dataclass(frozen=True, slots=True)
class SourceValue:
    owner: SessionOwner
    child_run_id: str | None
    entry_seq: int
    entry_id: str
    value: object
    block_identity: str | None = None
    tool_call_id: str | None = None


@dataclass(frozen=True, slots=True)
class Observation:
    owner: SessionOwner
    group_id: str
    kind: str
    ordinal: int
    value: object = None
    media_type: str | None = None
    source: TranscriptRef | None = None

    @property
    def key(self) -> tuple[str, str, str, str, int]:
        return (self.owner.source_session_id, self.owner.source_incarnation_id,
                self.group_id, self.kind, self.ordinal)


class ContentRefused(ValueError):
    pass


def insert(connection: sqlite3.Connection, home: Path, item: Observation, now_ns: int) -> None:
    """Writer-thread only. A deletion race rolls back both the observation and its payload."""
    owner = item.owner
    if (item.kind not in KINDS or not item.group_id or len(item.group_id) > 128
            or not 0 <= item.ordinal < 2**63 or (item.source and item.source.owner != owner)):
        raise ContentRefused("invalid observation")
    state = owner.liveness(home)
    if state != "live":
        raise ContentRefused(state)
    if item.source is None:
        canonical = canonicalize(item.value, media_type=item.media_type)
        payload = zlib.compress(canonical.data, level=1)
        if len(payload) > MAX_CONTENT_BYTES:
            raise ContentRefused("oversize")
    with connection:
        connection.execute("BEGIN IMMEDIATE")
        connection.execute("INSERT INTO content_observations VALUES(?,?,?,?,?,?)", (*item.key, now_ns))
        if item.source is None:
            connection.execute("INSERT OR IGNORE INTO content_blobs VALUES(?,'zlib',?,?,?)",
                               (canonical.hash, len(canonical.data), len(payload), payload))
            connection.execute("INSERT INTO content_refs VALUES(?,?,?,?,?,?,NULL)", (*item.key, canonical.hash))
        else:
            ref = item.source
            location = [ref.root_session_id, ref.entry_seq, ref.entry_id, ref.expected_redacted_hash,
                        ref.child_run_id, ref.block_identity, ref.tool_call_id, ref.representation_version]
            connection.execute("INSERT INTO content_refs VALUES(?,?,?,?,?,NULL,?)", (*item.key, json.dumps(location)))
        state = owner.liveness(home)
        if state != "live":
            raise ContentRefused(state)


def read(connection: sqlite3.Connection, home: Path, owner: SessionOwner, group_id: str,
         kind: str, ordinal: int, load: Callable[[TranscriptRef], SourceValue | None] | None) -> Result:
    if owner.liveness(home) != "live":
        return Result("deleted")
    row = connection.execute(
        f"SELECT blob_hash,source_ref,content FROM content_refs LEFT JOIN content_blobs ON hash=blob_hash WHERE {_MATCH}",
        (owner.source_session_id, owner.source_incarnation_id, group_id, kind, ordinal),
    ).fetchone()
    if row is None:
        return Result("unavailable")
    digest, source, payload = row
    try:
        if source is not None:
            if load is None:
                return Result("unavailable")
            return TranscriptRef(owner, *json.loads(source)).resolve(home, load)
        decompressor = zlib.decompressobj()
        raw = decompressor.decompress(payload, MAX_CONTENT_BYTES + 1)
        if len(raw) > MAX_CONTENT_BYTES or not decompressor.eof or decompressor.unused_data:
            return Result("unavailable")
        canonical = canonicalize(json.loads(raw))
        if canonical.hash != digest or canonical.data != raw:
            return Result("unavailable")
        if owner.liveness(home) != "live":
            return Result("deleted")
        return Result("available", json.loads(raw))
    except (TypeError, ValueError, RecursionError, zlib.error):
        return Result("unavailable")


SWEEP_INTERVAL_SECONDS = 240  # leave one minute of the five-minute window for work
WRITER_QUANTUM_SECONDS = .1
_TARGET_SECONDS = .05
_MAX_ROWS = 2_000
_MAX_BLOBS = 256


class Sweep:
    """One resumable pass, with an indexed cursor and at most one transaction per step."""

    def __init__(self, home: Path, *, clock: Callable[[], float] = time.monotonic) -> None:
        self.home = home
        self.clock = clock
        self.owner_key = ("", "")
        self.blob_key = ""
        self.owner_limit = _MAX_ROWS // 2  # observation plus its cascading ref
        self.blob_limit = _MAX_BLOBS
        self.owners_done = False
        self.pending: list[str] = []

    def step(self, connection: sqlite3.Connection) -> bool:
        if self.pending:
            self._orphans(connection, pending=True)
            return False
        if self.owners_done:
            return self._orphans(connection, pending=False)
        # Bound the number of filesystem checks even when all owners are live.
        for _ in range(16):
            key = connection.execute(
                f"SELECT {_OWNER} FROM content_observations WHERE ({_OWNER})>(?,?) ORDER BY {_OWNER} LIMIT 1",
                self.owner_key,
            ).fetchone()
            if key is None:
                self.owners_done = True
                break
            try:
                live = SessionOwner(*key).liveness(self.home) == "live"
            except ValueError:
                live = False
            if not live:
                self._delete_owner_chunk(connection, key)
                return False
            self.owner_key = tuple(key)
        return False

    def _delete_owner_chunk(self, connection: sqlite3.Connection, owner: tuple[str, str]) -> None:
        start = self.clock()
        with connection:
            connection.execute("BEGIN IMMEDIATE")
            rows = connection.execute(
                f"SELECT {_KEY},blob_hash,coalesce(compressed_bytes,0) FROM content_observations {_JOIN} "
                f"LEFT JOIN content_blobs ON hash=blob_hash WHERE ({_OWNER})=(?,?) ORDER BY {_KEY} LIMIT ?",
                (*owner, self.owner_limit),
            )
            batch = list(_budget(rows))
            connection.executemany(f"DELETE FROM content_observations WHERE {_MATCH}", (key for key, _ in batch))
        self.pending = list(dict.fromkeys(digest for _, digest in batch if digest is not None))
        if self.clock() - start > _TARGET_SECONDS:
            self.owner_limit = max(1, self.owner_limit // 2)

    def _orphans(self, connection: sqlite3.Connection, *, pending: bool) -> bool:
        start = self.clock()
        count = 0
        limit = self.blob_limit
        unreferenced = "NOT EXISTS(SELECT 1 FROM content_refs WHERE blob_hash=content_blobs.hash)"
        next_key = self.blob_key
        with connection:
            connection.execute("BEGIN IMMEDIATE")
            if pending:
                keys = self.pending[:limit]
                rows = [connection.execute(
                    f"SELECT hash,compressed_bytes,{unreferenced} FROM content_blobs WHERE hash=?",
                    (key,),
                ).fetchone() or (key, 0, False) for key in keys]
            else:
                rows = connection.execute(
                    f"SELECT hash,compressed_bytes,{unreferenced} FROM content_blobs "
                    "WHERE hash>? ORDER BY hash LIMIT ?", (self.blob_key, limit),
                ).fetchall()
            bytes_deleted = 0
            for digest, size, orphan in rows:
                if orphan:
                    if bytes_deleted + size > MAX_CONTENT_BYTES:
                        break
                    connection.execute("DELETE FROM content_blobs WHERE hash=?", (digest,))
                    bytes_deleted += size
                next_key = digest
                count += 1
        if pending:
            del self.pending[:count]
        else:
            self.blob_key = next_key
        if self.clock() - start > _TARGET_SECONDS:
            self.blob_limit = max(1, limit // 2)
        return count == len(rows) < limit


def _budget(rows: sqlite3.Cursor):
    work = 0
    for *key, digest, size in rows:
        work += size
        if work > MAX_CONTENT_BYTES:
            break
        yield key, digest

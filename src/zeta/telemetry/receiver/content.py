"""Owned observations, content-addressed v2 payloads, v1 read-only compat, and bounded maintenance."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import time
import zlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple

from ...session_incarnation import SIDECAR
from ...tools._shared._external_identity import identity
from ..capture_control import KINDS
from ..encrypted_stage import FaultCallback, TransformIntegrityError
from ..owner import (
    CaptureOwner,
    SessionOwner,
    owner_from_storage_key,
    owner_liveness,
    owner_storage_key,
)
from ..redaction import (
    REPRESENTATION_VERSION,
    CanonicalContent,
    ContentInvalidError,
    canonicalize,
)
from ..spool import read_exact
from ..transform import validate_canonical_v2_bytes

if TYPE_CHECKING:
    from ..capture_client import SeriesJoin

_KINDS_SQL = ",".join(map(repr, sorted(KINDS)))

# Schema-6 tables (created on fresh DBs before MIGRATION_7 applies v2 columns/tables).
SCHEMA = (
    """CREATE TABLE content_blobs (
        hash TEXT PRIMARY KEY, codec TEXT NOT NULL CHECK(codec='zlib'),
        uncompressed_bytes INTEGER NOT NULL, compressed_bytes INTEGER NOT NULL,
        content BLOB NOT NULL
    ) WITHOUT ROWID""",
    f"""CREATE TABLE content_observations (
        source_session_id TEXT NOT NULL, source_incarnation_id TEXT NOT NULL,
        group_id TEXT NOT NULL, kind TEXT NOT NULL CHECK(kind IN ({_KINDS_SQL})),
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

# Schema-7 migration: canonical v2 version column (existing v1 rows default to 1) + attempt manifests.
MIGRATION_7 = (
    "ALTER TABLE content_blobs ADD COLUMN representation_version INTEGER NOT NULL DEFAULT 1 CHECK(representation_version IN (1, 2))",
    """CREATE TABLE content_v2_payloads (
        hash TEXT NOT NULL REFERENCES content_blobs(hash),
        ordinal INTEGER NOT NULL CHECK(ordinal>=0),
        content BLOB NOT NULL CHECK(length(content) BETWEEN 1 AND 65536),
        PRIMARY KEY(hash, ordinal)
    ) WITHOUT ROWID""",
    f"""CREATE TABLE content_attempts (
        source_session_id TEXT NOT NULL,
        source_incarnation_id TEXT NOT NULL,
        attempt_id TEXT NOT NULL,
        group_id TEXT NOT NULL,
        kind TEXT NOT NULL CHECK(kind IN ({_KINDS_SQL})),
        ordinal INTEGER NOT NULL CHECK(ordinal>=0),
        blob_hash TEXT NOT NULL REFERENCES content_blobs(hash),
        representation_version INTEGER NOT NULL CHECK(representation_version=2),
        canonical_bytes INTEGER NOT NULL CHECK(canonical_bytes>=0),
        safe_facts TEXT NOT NULL,
        terminal_status TEXT NOT NULL CHECK(terminal_status='available'),
        created_ns INTEGER NOT NULL,
        PRIMARY KEY(source_session_id, source_incarnation_id, attempt_id),
        FOREIGN KEY(source_session_id, source_incarnation_id, group_id, kind, ordinal)
            REFERENCES content_observations ON DELETE CASCADE
    ) WITHOUT ROWID""",
    "CREATE INDEX content_attempt_blobs ON content_attempts(blob_hash)",
)

ATTEMPT_OUTPUT_SCHEMA = ("""CREATE TABLE output_attempts (
    source_session_id TEXT NOT NULL,
    source_incarnation_id TEXT NOT NULL,
    group_id TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'attempt_output' CHECK(kind='attempt_output'),
    first_ordinal INTEGER NOT NULL DEFAULT 0 CHECK(first_ordinal=0),
    next_ordinal INTEGER NOT NULL CHECK(next_ordinal>=0),
    terminal TEXT,
    incomplete_reason TEXT,
    pid INTEGER NOT NULL,
    birth TEXT NOT NULL,
    transcript_ref TEXT,
    PRIMARY KEY(source_session_id, source_incarnation_id, group_id),
    FOREIGN KEY(source_session_id, source_incarnation_id, group_id, kind, first_ordinal)
        REFERENCES content_observations ON DELETE CASCADE
) WITHOUT ROWID""",
    "CREATE INDEX output_open ON output_attempts(source_session_id,source_incarnation_id,group_id) WHERE terminal IS NULL",
    """CREATE TABLE output_refs (
        source_session_id TEXT NOT NULL, source_incarnation_id TEXT NOT NULL,
        group_id TEXT NOT NULL, kind TEXT NOT NULL CHECK(kind='attempt_output'),
        ordinal INTEGER NOT NULL, blob_hash TEXT NOT NULL REFERENCES content_blobs(hash),
        PRIMARY KEY(source_session_id,source_incarnation_id,group_id,kind,ordinal),
        FOREIGN KEY(source_session_id,source_incarnation_id,group_id,kind,ordinal)
            REFERENCES content_observations ON DELETE CASCADE
    ) WITHOUT ROWID""",
    "CREATE INDEX output_blob_refs ON output_refs(blob_hash)",
)

_OWNER = "source_session_id,source_incarnation_id"
_KEY = f"{_OWNER},group_id,kind,ordinal"
_MATCH = f"({_KEY})=(?,?,?,?,?)"
_JOIN = f"LEFT JOIN content_refs USING ({_KEY}) LEFT JOIN output_refs USING ({_KEY})"
_BLOB = "coalesce(content_refs.blob_hash,output_refs.blob_hash)"
_UNREFERENCED = (
    "NOT EXISTS(SELECT 1 FROM content_refs WHERE blob_hash=content_blobs.hash) "
    "AND NOT EXISTS(SELECT 1 FROM output_refs WHERE blob_hash=content_blobs.hash) "
    "AND NOT EXISTS(SELECT 1 FROM content_attempts WHERE blob_hash=content_blobs.hash)"
)

# Independent maintenance purge work limit (replaces the deleted 8 MiB v1 transform constant).
PURGE_BYTES_BUDGET = 8 * 1024 * 1024
_DECOMPRESS_CHUNK = 65_536
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_V2_BLOB_PREFIX = "v2:"


class Result(NamedTuple):
    status: str
    content: object = None


@dataclass(frozen=True, slots=True)
class CompletedAttemptOutput:
    terminal: str
    records: tuple[object, ...]
    incomplete_reason: str | None


@dataclass(frozen=True, slots=True)
class CompletedAttemptOutputFailure:
    reason: Literal["advertised_content_missing", "advertised_content_corrupt_or_unreadable"]


@dataclass(frozen=True, slots=True)
class AttemptManifest:
    attempt_id: str
    group_id: str
    kind: str
    ordinal: int
    blob_hash: str
    representation_version: int
    canonical_bytes: int
    safe_facts: dict[str, object]
    terminal_status: str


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
                or not _SHA256_RE.fullmatch(self.expected_redacted_hash)):
            raise ValueError("invalid source reference")
        if self.representation_version not in (1, REPRESENTATION_VERSION):
            raise ValueError("unsupported representation version")
        for label in (self.entry_id, self.child_run_id, self.block_identity, self.tool_call_id):
            if label is not None and (
                not label
                or len(label) > 256
                or canonicalize(label).data != json.dumps(label, ensure_ascii=False).encode()
            ):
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
        try:
            canonical = canonicalize(found.value)
        except ContentInvalidError:
            return Result("unavailable")
        if canonical.hash != self.expected_redacted_hash:
            return Result("hash_mismatch")
        if self.owner.liveness(home) != "live":
            return Result("deleted")
        return Result("available", validate_canonical_v2_bytes(canonical.data))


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
    owner: CaptureOwner
    group_id: str
    kind: str
    ordinal: int
    value: object = None
    media_type: str | None = None
    source: TranscriptRef | None = None

    @property
    def key(self) -> tuple[str, str, str, str, int]:
        owner_id, owner_inc = owner_storage_key(self.owner)
        return (owner_id, owner_inc, self.group_id, self.kind, self.ordinal)


@dataclass(frozen=True, slots=True)
class FinalizedObservation:
    """Validated canonical v2 capture payload ready for sole-writer SQLite commit."""

    owner: CaptureOwner
    attempt_id: str
    group_id: str
    kind: str
    ordinal: int
    redacted_hash: str
    canonical_bytes: int
    compressed_bytes: int
    compressed_fd: int
    safe_facts_json: str
    validated_wire_bytes: int
    representation_version: int = REPRESENTATION_VERSION

    @property
    def key(self) -> tuple[str, str, str, str, int]:
        owner_id, owner_inc = owner_storage_key(self.owner)
        return (owner_id, owner_inc, self.group_id, self.kind, self.ordinal)


@dataclass(frozen=True, slots=True)
class InsertAccounting:
    """Bounded writer-private scalar accounting returned by content insertion helpers."""

    accepted: bool
    kind: str
    canonical_bytes: int | None = None
    logical_compressed_bytes: int | None = None
    new_unique_blob_bytes: int = 0
    wire_bytes: int | None = None


class ContentRefused(ValueError):
    pass


class RedactedConflictError(ContentRefused):
    def __init__(self) -> None:
        super().__init__("redacted_conflict")


def _stream_compress_bytes(data: bytes) -> bytes:
    compressor = zlib.compressobj(level=1)
    out = bytearray()
    for off in range(0, len(data), _DECOMPRESS_CHUNK):
        chunk = compressor.compress(data[off : off + _DECOMPRESS_CHUNK])
        if chunk:
            out.extend(chunk)
    tail = compressor.flush()
    if tail:
        out.extend(tail)
    return bytes(out)


def _decompress_and_verify(
    chunks: Iterator[bytes],
    expected_hash: str,
    expected_uncompressed: int,
    *,
    keep: tuple[int, int] | None,
) -> bytes:
    """Bounded chunked zlib decompression with streaming SHA-256 and exact length verification.

    Returns the plain bytes in ``keep = (start, end)`` (none when ``keep`` is None), and only after the
    whole payload's hash and size verify; memory is one window plus the kept range."""
    if expected_uncompressed < 0:
        raise ValueError("negative uncompressed size")
    decompressor = zlib.decompressobj()
    hasher = hashlib.sha256()
    out = bytearray()
    total_uncompressed = 0

    def accept(piece: bytes) -> None:
        nonlocal total_uncompressed
        if not piece:
            return
        start = total_uncompressed
        total_uncompressed += len(piece)
        if total_uncompressed > expected_uncompressed:
            raise ValueError("decompressed payload exceeded declared size")
        hasher.update(piece)
        if keep is not None and keep[0] < total_uncompressed and start < keep[1]:
            out.extend(piece[max(keep[0] - start, 0):keep[1] - start])

    # A single input chunk can expand by orders of magnitude. Limit the
    # output window too, including when draining zlib's internal output.
    def inflate(data: bytes) -> int:
        limit = min(_DECOMPRESS_CHUNK, expected_uncompressed - total_uncompressed + 1)
        piece = decompressor.decompress(data, limit)
        accept(piece)
        return len(piece)

    for part in chunks:
        inflate(part)
        while decompressor.unconsumed_tail:
            inflate(decompressor.unconsumed_tail)
    while inflate(b""):
        pass
    if not decompressor.eof or decompressor.unused_data:
        raise ValueError("incomplete or trailing zlib data")
    if total_uncompressed != expected_uncompressed:
        raise ValueError("uncompressed byte count mismatch")
    if hasher.hexdigest() != expected_hash:
        raise ValueError("redacted hash mismatch")
    return bytes(out)


def _stream_decompress_and_verify(payload: bytes, expected_hash: str, expected_uncompressed: int) -> bytes:
    view = memoryview(payload)
    chunks = (bytes(view[off : off + _DECOMPRESS_CHUNK]) for off in range(0, len(view), _DECOMPRESS_CHUNK))
    return _decompress_and_verify(chunks, expected_hash, expected_uncompressed, keep=(0, expected_uncompressed))


def _publish_v2_blob(
    connection: sqlite3.Connection,
    digest: str,
    canonical_bytes: int,
    compressed_bytes: int,
    chunks: Iterator[bytes],
) -> tuple[str, bool]:
    """Verify and copy the same compressed chunks in the writer's transaction."""
    # v1 and v2 can have identical canonical bytes (e.g. a JSON string).
    # Keep storage identities versioned without changing the public digest.
    blob_key = _V2_BLOB_PREFIX + digest
    inserted = bool(connection.execute(
        "INSERT OR IGNORE INTO content_blobs "
        "(hash, codec, uncompressed_bytes, compressed_bytes, content, representation_version) "
        "VALUES(?,'zlib',?,?,X'',?)",
        (blob_key, canonical_bytes, compressed_bytes, REPRESENTATION_VERSION),
    ).rowcount)
    if not inserted:
        (previous_size,) = connection.execute(
            "SELECT compressed_bytes FROM content_blobs WHERE hash=?", (blob_key,),
        ).fetchone()
        (last_part,) = connection.execute(
            "SELECT max(ordinal) FROM content_v2_payloads WHERE hash=?", (blob_key,),
        ).fetchone()
        # Purge removes the tail first. A replay may rehydrate an interrupted
        # orphan purge, but it must replace every part before publishing refs.
        inserted = last_part != (previous_size - 1) // _DECOMPRESS_CHUNK
        if inserted:
            connection.execute("UPDATE content_blobs SET compressed_bytes=? WHERE hash=?", (compressed_bytes, blob_key))
    seen = 0

    def counted_chunks() -> Iterator[bytes]:
        nonlocal seen
        for ordinal, chunk in enumerate(chunks):
            if len(chunk) != min(_DECOMPRESS_CHUNK, compressed_bytes - seen):
                raise TransformIntegrityError()
            seen += len(chunk)
            if inserted:
                connection.execute(
                    "INSERT OR REPLACE INTO content_v2_payloads VALUES(?,?,?)", (blob_key, ordinal, chunk),
                )
            yield chunk

    try:
        _decompress_and_verify(counted_chunks(), digest, canonical_bytes, keep=None)
    except (OSError, ValueError, zlib.error):
        raise TransformIntegrityError() from None
    if seen != compressed_bytes:
        raise TransformIntegrityError()
    if inserted:
        connection.execute(
            "DELETE FROM content_v2_payloads WHERE hash=? AND ordinal>?",
            (blob_key, (compressed_bytes - 1) // _DECOMPRESS_CHUNK),
        )
    return blob_key, inserted


def _spool_chunks(fd: int, check_active: Callable[[], None] | None) -> Iterator[bytes]:
    os.lseek(fd, 0, os.SEEK_SET)
    while True:
        if check_active is not None:
            check_active()
        chunk = read_exact(fd, _DECOMPRESS_CHUNK)
        if not chunk:
            return
        yield chunk


class _MissingBlobPayload(ValueError):
    pass


def read_v2_slice(
    connection: sqlite3.Connection, blob_key: str, canonical_bytes: int, compressed_bytes: int, offset: int, limit: int,
) -> bytes:
    """Canonical bytes ``[offset, offset + limit)`` of one stored v2 blob, returned only after the whole
    blob verifies. Raises ``_MissingBlobPayload`` for an absent part, ``ValueError``/``zlib.error`` otherwise."""
    digest = blob_key.removeprefix(_V2_BLOB_PREFIX)
    if not blob_key.startswith(_V2_BLOB_PREFIX) or not _SHA256_RE.fullmatch(digest):
        raise ValueError("invalid v2 blob identity")
    def chunks() -> Iterator[bytes]:
        seen = 0
        rows = connection.execute(
            "SELECT ordinal,content FROM content_v2_payloads WHERE hash=? ORDER BY ordinal", (blob_key,),
        )
        for ordinal, (stored_ordinal, payload) in enumerate(rows):
            if stored_ordinal > ordinal:
                raise _MissingBlobPayload("missing compressed chunk")
            if stored_ordinal != ordinal or len(payload) != min(_DECOMPRESS_CHUNK, compressed_bytes - seen):
                raise ValueError("invalid compressed chunk framing")
            seen += len(payload)
            yield payload
        if seen < compressed_bytes:
            raise _MissingBlobPayload("missing compressed chunk")
        if seen != compressed_bytes:
            raise ValueError("compressed byte count mismatch")

    return _decompress_and_verify(chunks(), digest, canonical_bytes, keep=(offset, offset + limit))


def insert(
    connection: sqlite3.Connection,
    home: Path,
    item: Observation,
    now_ns: int,
    *,
    on_accepted: Callable[[sqlite3.Connection, InsertAccounting], None] | None = None,
) -> InsertAccounting:
    """Writer-thread only. Writes canonical v2 only; malformed/unsupported input fails closed."""
    owner = item.owner
    if (item.kind not in KINDS or not item.group_id or len(item.group_id) > 128
            or not 0 <= item.ordinal < 2**63 or (item.source and item.source.owner != owner)):
        raise ContentRefused("invalid observation")
    state = owner_liveness(owner, home)
    if state != "live":
        raise ContentRefused(state)
    if item.source is None:
        try:
            canonical = canonicalize(item.value, media_type=item.media_type)
        except ContentInvalidError:
            raise ContentRefused("content_invalid") from None
        payload = _stream_compress_bytes(canonical.data)
    with connection:
        connection.execute("BEGIN IMMEDIATE")
        connection.execute("INSERT INTO content_observations VALUES(?,?,?,?,?,?)", (*item.key, now_ns))
        if item.source is None:
            chunks = (payload[i:i + _DECOMPRESS_CHUNK] for i in range(0, len(payload), _DECOMPRESS_CHUNK))
            blob_key, newly_stored = _publish_v2_blob(connection, canonical.hash, len(canonical.data), len(payload), chunks)
            connection.execute("INSERT INTO content_refs VALUES(?,?,?,?,?,?,NULL)", (*item.key, blob_key))
            accounting = InsertAccounting(
                accepted=True,
                kind=item.kind,
                canonical_bytes=len(canonical.data),
                logical_compressed_bytes=len(payload),
                new_unique_blob_bytes=len(payload) if newly_stored else 0,
                wire_bytes=None,
            )
        else:
            ref = item.source
            location = [ref.root_session_id, ref.entry_seq, ref.entry_id, ref.expected_redacted_hash,
                        ref.child_run_id, ref.block_identity, ref.tool_call_id, ref.representation_version]
            connection.execute("INSERT INTO content_refs VALUES(?,?,?,?,?,NULL,?)", (*item.key, json.dumps(location)))
            accounting = InsertAccounting(
                accepted=True,
                kind=item.kind,
                canonical_bytes=None,
                logical_compressed_bytes=None,
                new_unique_blob_bytes=0,
                wire_bytes=None,
            )
        state = owner_liveness(owner, home)
        if state != "live":
            raise ContentRefused(state)
        if on_accepted is not None:
            on_accepted(connection, accounting)
    return accounting


@dataclass(frozen=True, slots=True)
class OutputBatch:
    owner: CaptureOwner
    attempt: str
    ordinal: int
    terminal: str | None
    pid: int
    birth: tuple[int, ...]
    canonical: CanonicalContent
    compressed: bytes
    series: SeriesJoin


def _projection(series: SeriesJoin) -> tuple[str, str | None, str | None]:
    """The join columns a series row carries; a pre-v12 row (all NULL) never matches a header."""
    return series.kind, series.child_run_id, series.tool_activity_id


def insert_output(
    connection: sqlite3.Connection,
    home: Path,
    item: OutputBatch,
    now_ns: int,
    *,
    on_accepted: Callable[[sqlite3.Connection, InsertAccounting], None] | None = None,
) -> InsertAccounting:
    """Extend the durable series only if this is the next batch or an exact replay."""
    state = owner_liveness(item.owner, home)
    if state != "live":
        raise ContentRefused(state)
    key = (*owner_storage_key(item.owner), item.attempt)
    observation = (*key, "attempt_output", item.ordinal)
    digest = _V2_BLOB_PREFIX + item.canonical.hash
    with connection:
        connection.execute("BEGIN IMMEDIATE")
        series = connection.execute(
            f"SELECT next_ordinal,terminal,incomplete_reason,pid,birth,series_kind,child_run_id,tool_activity_id "
            f"FROM output_attempts WHERE ({_OWNER},group_id)=(?,?,?)", key,
        ).fetchone()
        actor = (item.pid, json.dumps(item.birth), *_projection(item.series))
        if series is not None and series[3:] != actor:
            raise RedactedConflictError()
        if series is not None and item.ordinal < series[0]:
            existing = connection.execute(f"SELECT blob_hash FROM output_refs WHERE {_MATCH}", observation).fetchone()
            old_terminal = series[1] if item.ordinal == series[0] - 1 and series[2] is None else None
            if existing != (digest,) or item.terminal != old_terminal:
                raise RedactedConflictError()
            return InsertAccounting(accepted=False, kind="attempt_output")
        if series is None and item.ordinal != 0 or series is not None and series[:2] != (item.ordinal, None):
            raise RedactedConflictError()
        chunks = (item.compressed[i:i + _DECOMPRESS_CHUNK] for i in range(0, len(item.compressed), _DECOMPRESS_CHUNK))
        blob_key, newly_stored = _publish_v2_blob(connection, item.canonical.hash, len(item.canonical.data), len(item.compressed), chunks)
        connection.execute("INSERT INTO content_observations VALUES(?,?,?,?,?,?)", (*observation, now_ns))
        connection.execute("INSERT INTO output_refs VALUES(?,?,?,?,?,?)", (*observation, blob_key))
        if series is None:
            connection.execute(
                f"INSERT INTO output_attempts ({_OWNER},group_id,next_ordinal,terminal,pid,birth,"
                "series_kind,child_run_id,tool_activity_id) VALUES(?,?,?,1,?,?,?,?,?,?)",
                (*key, item.terminal, *actor),
            )
        else:
            connection.execute(
                f"UPDATE output_attempts SET next_ordinal=next_ordinal+1,terminal=? WHERE ({_OWNER},group_id)=(?,?,?)",
                (item.terminal, *key),
            )
        state = owner_liveness(item.owner, home)
        if state != "live":
            raise ContentRefused(state)
        accounting = InsertAccounting(
            accepted=True,
            kind="attempt_output",
            canonical_bytes=len(item.canonical.data),
            logical_compressed_bytes=len(item.compressed),
            new_unique_blob_bytes=len(item.compressed) if newly_stored else 0,
            wire_bytes=None,
        )
        if on_accepted is not None:
            on_accepted(connection, accounting)
    return accounting


@dataclass(frozen=True, slots=True)
class OutputReceipt:
    owner: CaptureOwner
    attempt: str
    terminal: str
    pid: int
    birth: tuple[int, ...]
    reason: str
    series: SeriesJoin


def _insert_output_receipt(
    connection: sqlite3.Connection,
    home: Path,
    item: OutputReceipt,
    now_ns: int,
    *,
    on_accepted: Callable[[sqlite3.Connection, InsertAccounting], None] | None = None,
) -> InsertAccounting:
    """Seal without a blob, including when no earlier content batch was admitted."""
    key = (*owner_storage_key(item.owner), item.attempt)
    receipt = (item.terminal, item.reason, item.pid, json.dumps(item.birth), *_projection(item.series))
    with connection:
        connection.execute("BEGIN IMMEDIATE")
        state = owner_liveness(item.owner, home)
        if state != "live":
            raise ContentRefused(state)
        existing = connection.execute(
            f"SELECT terminal,incomplete_reason,pid,birth,series_kind,child_run_id,tool_activity_id "
            f"FROM output_attempts WHERE ({_OWNER},group_id)=(?,?,?)", key,
        ).fetchone()
        if existing == receipt:
            return InsertAccounting(accepted=False, kind="attempt_output")
        if existing is None:
            # Share the content owner/lifecycle index, but create no payload reference.
            connection.execute("INSERT INTO content_observations VALUES(?,?,?,?,0,?)", (*key, "attempt_output", now_ns))
            connection.execute(
                f"INSERT INTO output_attempts ({_OWNER},group_id,next_ordinal,terminal,incomplete_reason,pid,birth,"
                "series_kind,child_run_id,tool_activity_id) VALUES(?,?,?,0,?,?,?,?,?,?,?)", (*key, *receipt),
            )
            accounting = InsertAccounting(accepted=True, kind="attempt_output")
        elif existing == (None, None, *receipt[2:]):
            connection.execute(
                f"UPDATE output_attempts SET terminal=?,incomplete_reason=? WHERE ({_OWNER},group_id)=(?,?,?)",
                (*receipt[:2], *key),
            )
            accounting = InsertAccounting(accepted=False, kind="attempt_output")
        else:
            raise RedactedConflictError()
        state = owner_liveness(item.owner, home)
        if state != "live":
            raise ContentRefused(state)
        if accounting.accepted and on_accepted is not None:
            on_accepted(connection, accounting)
    return accounting


@dataclass(frozen=True, slots=True)
class OutputLink:
    attempt: str
    source: TranscriptRef


def insert_output_link(connection: sqlite3.Connection, home: Path, item: OutputLink) -> None:
    ref = item.source
    key = (*owner_storage_key(ref.owner), item.attempt)
    location = json.dumps([ref.root_session_id, ref.entry_seq, ref.entry_id, ref.expected_redacted_hash, ref.child_run_id])
    with connection:
        connection.execute("BEGIN IMMEDIATE")
        state = owner_liveness(ref.owner, home)
        if state != "live":
            raise ContentRefused(state)
        cursor = connection.execute(
            f"UPDATE output_attempts SET transcript_ref=? WHERE ({_OWNER},group_id)=(?,?,?) "
            "AND terminal='success' AND (transcript_ref IS NULL OR transcript_ref=?)",
            (location, *key, location),
        )
        if not cursor.rowcount:
            raise RedactedConflictError()
        state = owner_liveness(ref.owner, home)
        if state != "live":
            raise ContentRefused(state)


def read_output_link(connection: sqlite3.Connection, home: Path, owner: SessionOwner, attempt: str,
                     load: Callable[[TranscriptRef], SourceValue | None]) -> Result:
    if owner_liveness(owner, home) != "live":
        return Result("deleted")
    row = connection.execute(
        f"SELECT transcript_ref FROM output_attempts WHERE ({_OWNER},group_id)=(?,?,?)",
        (*owner_storage_key(owner), attempt),
    ).fetchone()
    if row is None or row[0] is None:
        return Result("unavailable")
    return TranscriptRef(owner, *json.loads(row[0])).resolve(home, load)


Output = OutputBatch | OutputReceipt | OutputLink


def commit(
    connection: sqlite3.Connection,
    home: Path,
    item: Observation | Output,
    now_ns: int,
    *,
    admits_raw: bool,
    on_accepted: Callable[[sqlite3.Connection, InsertAccounting], None] | None = None,
) -> InsertAccounting:
    if isinstance(item, OutputReceipt):
        return _insert_output_receipt(connection, home, item, now_ns, on_accepted=on_accepted)
    if not admits_raw:
        raise ContentRefused("capacity_refused")
    if isinstance(item, Observation):
        return insert(connection, home, item, now_ns, on_accepted=on_accepted)
    if isinstance(item, OutputBatch):
        return insert_output(connection, home, item, now_ns, on_accepted=on_accepted)
    insert_output_link(connection, home, item)
    return InsertAccounting(accepted=False, kind="attempt_output")


def _decode_output_batch(connection: sqlite3.Connection, batch: sqlite3.Row | None, ordinal: int) -> list[object]:
    if batch is None or batch[0] != ordinal or batch[1] is None:
        raise _MissingBlobPayload("missing advertised output batch")
    _, digest, codec, version, size, compressed = batch
    if (not isinstance(digest, str) or codec != "zlib" or version != 2
            or type(size) is not int or type(compressed) is not int or min(size, compressed) <= 0):
        raise ValueError("invalid output blob metadata")
    value = validate_canonical_v2_bytes(read_v2_slice(connection, digest, size, compressed, 0, size))
    if not isinstance(value, list) or len(value) != 2 or value[0] != "a" or not isinstance(value[1], list):
        raise ValueError("output batch is not an array")
    return value[1]


def _read_completed_output(connection: sqlite3.Connection, owner: CaptureOwner, attempt: str) -> Result:
    key = (*owner_storage_key(owner), attempt)
    row = connection.execute(
        f"SELECT next_ordinal,terminal,incomplete_reason FROM output_attempts WHERE ({_OWNER},group_id)=(?,?,?)",
        key,
    ).fetchone()
    if row is None or row[1] is None:
        return Result("unavailable")
    count, terminal, incomplete_reason = row
    try:
        if (type(count) is not int or count < 0 or not isinstance(terminal, str)
                or incomplete_reason is not None and not isinstance(incomplete_reason, str)):
            raise ValueError("invalid output series metadata")
        rows = connection.execute(
            "SELECT ordinal,hash,codec,representation_version,uncompressed_bytes,compressed_bytes "
            f"FROM content_observations LEFT JOIN output_refs USING ({_KEY}) "
            "LEFT JOIN content_blobs ON hash=blob_hash "
            f"WHERE ({_OWNER},group_id)=(?,?,?) AND kind='attempt_output' AND ordinal>=0 AND ordinal<? "
            "ORDER BY ordinal",
            (*key, count),
        )
        records: list[object] = []
        for ordinal in range(count):
            records.extend(_decode_output_batch(connection, rows.fetchone(), ordinal))
        return Result("available", CompletedAttemptOutput(terminal, tuple(records), incomplete_reason))
    except _MissingBlobPayload:
        return Result("terminal_failure", CompletedAttemptOutputFailure("advertised_content_missing"))
    except (TypeError, ValueError, RecursionError, sqlite3.Error, zlib.error):
        return Result("terminal_failure", CompletedAttemptOutputFailure("advertised_content_corrupt_or_unreadable"))


def read_output_state(connection: sqlite3.Connection, home: Path, owner: CaptureOwner, attempt: str) -> Result:
    if owner_liveness(owner, home) != "live":
        return Result("deleted")
    row = connection.execute(
        f"SELECT next_ordinal,terminal,incomplete_reason FROM output_attempts WHERE ({_OWNER},group_id)=(?,?,?)",
        (*owner_storage_key(owner), attempt),
    ).fetchone()
    if owner_liveness(owner, home) != "live":
        return Result("deleted")
    if row is None:
        return Result("unavailable")
    count, terminal, reason = row
    state = {"batches": count, "terminal": terminal}
    if reason is not None:
        state.update(content_incomplete=True, incomplete_reason=reason)
    return Result("available", state)


def _repair_open_output(connection: sqlite3.Connection, after: tuple[str, str, str]) -> tuple[str, str, str] | None:
    rows = connection.execute(
        f"SELECT {_OWNER},group_id,pid,birth FROM output_attempts WHERE terminal IS NULL "
        f"AND ({_OWNER},group_id)>(?,?,?) ORDER BY {_OWNER},group_id LIMIT 16", after,
    ).fetchall()
    dead = []
    for session, incarnation, attempt, pid, birth_json in rows:
        birth = tuple(json.loads(birth_json))
        if not birth:
            continue
        try:
            actor = identity(pid)
        except OSError:
            continue  # Lookup failure is not evidence of death.
        if actor is None or actor.zombie or actor.birth != birth:
            dead.append((session, incarnation, attempt, pid, birth_json))
    if dead:
        with connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.executemany(
                "UPDATE output_attempts SET terminal='process_lost',incomplete_reason='process_lost' "
                f"WHERE ({_OWNER},group_id,pid,birth)=(?,?,?,?,?) AND terminal IS NULL", dead,
            )
    return tuple(rows[-1][:3]) if rows else None


def insert_finalized(
    connection: sqlite3.Connection,
    home: Path,
    item: FinalizedObservation,
    now_ns: int,
    *,
    fault_hook: FaultCallback | None = None,
    check_active: Callable[[], None] | None = None,
    on_accepted: Callable[[sqlite3.Connection, InsertAccounting], None] | None = None,
) -> InsertAccounting:
    """Writer-thread only. Commits a finalized canonical v2 capture idempotently."""
    from ..capture_client import CaptureFacts

    owner = item.owner
    owner_id, owner_inc = owner_storage_key(owner)
    if (
        item.representation_version != REPRESENTATION_VERSION
        or item.kind not in KINDS
        or not item.group_id
        or len(item.group_id) > 128
        or not item.attempt_id
        or len(item.attempt_id) > 128
        or not 0 <= item.ordinal < 2**63
        or not _SHA256_RE.fullmatch(item.redacted_hash)
        or item.canonical_bytes < 0
        or item.compressed_bytes < 0
    ):
        raise TransformIntegrityError()
    try:
        parsed_facts = CaptureFacts.from_safe_dict(json.loads(item.safe_facts_json))
    except (ValueError, TypeError, KeyError):
        raise TransformIntegrityError() from None
    if type(item.validated_wire_bytes) is not int or item.validated_wire_bytes != parsed_facts.wire_bytes:
        raise TransformIntegrityError()
    state = owner_liveness(owner, home)
    if state != "live":
        raise ContentRefused(state)

    if check_active is not None:
        check_active()
    with connection:
        connection.execute("BEGIN IMMEDIATE")
        terminal = connection.execute(
            "SELECT status FROM capture_terminals WHERE session=? AND owner=? AND attempt=?",
            (owner_id, owner_inc, item.attempt_id),
        ).fetchone()
        if terminal is not None and terminal[0] != "available":
            raise ContentRefused(terminal[0])
        blob_key, newly_stored = _publish_v2_blob(
            connection, item.redacted_hash, item.canonical_bytes, item.compressed_bytes,
            _spool_chunks(item.compressed_fd, check_active),
        )
        existing = connection.execute(
            "SELECT group_id, kind, ordinal, blob_hash, canonical_bytes, safe_facts, representation_version "
            "FROM content_attempts WHERE source_session_id=? AND source_incarnation_id=? AND attempt_id=?",
            (owner_id, owner_inc, item.attempt_id),
        ).fetchone()
        if existing is not None:
            e_group, e_kind, e_ord, e_hash, e_cbytes, e_facts, e_ver = existing
            if (e_group, e_kind, e_ord, e_hash, e_cbytes, e_facts, e_ver) != (
                item.group_id,
                item.kind,
                item.ordinal,
                blob_key,
                item.canonical_bytes,
                item.safe_facts_json,
                REPRESENTATION_VERSION,
            ):
                raise RedactedConflictError()
            state = owner_liveness(owner, home)
            if state != "live":
                raise ContentRefused(state)
            return InsertAccounting(accepted=False, kind=item.kind)

        # Also detect conflicting content at the same observation key across attempts.
        existing_ref = connection.execute(
            f"SELECT blob_hash FROM content_refs WHERE {_MATCH}",
            item.key,
        ).fetchone()
        if existing_ref is not None and existing_ref[0] != blob_key:
            raise RedactedConflictError()

        obs_inserted = bool(connection.execute(
            "INSERT OR IGNORE INTO content_observations VALUES(?,?,?,?,?,?)",
            (*item.key, now_ns),
        ).rowcount)
        connection.execute(
            "INSERT OR IGNORE INTO content_refs VALUES(?,?,?,?,?,?,NULL)",
            (*item.key, blob_key),
        )
        connection.execute(
            "INSERT INTO content_attempts VALUES(?,?,?,?,?,?,?,?,?,?, 'available', ?)",
            (
                owner_id,
                owner_inc,
                item.attempt_id,
                item.group_id,
                item.kind,
                item.ordinal,
                blob_key,
                REPRESENTATION_VERSION,
                item.canonical_bytes,
                item.safe_facts_json,
                now_ns,
            ),
        )
        # The content and its terminal commit together; nothing later can contradict it.
        connection.execute(
            "INSERT OR IGNORE INTO capture_terminals VALUES(?,?,?,'available',?)",
            (owner_id, owner_inc, item.attempt_id, now_ns),
        )
        if fault_hook is not None:
            fault_hook("before_commit_sql", {"attempt_id": item.attempt_id})
        if check_active is not None:
            check_active()
        state = owner_liveness(owner, home)
        if state != "live":
            raise ContentRefused(state)
        accounting = (
            InsertAccounting(
                accepted=True,
                kind=item.kind,
                canonical_bytes=item.canonical_bytes,
                logical_compressed_bytes=item.compressed_bytes,
                new_unique_blob_bytes=item.compressed_bytes if newly_stored else 0,
                wire_bytes=parsed_facts.wire_bytes,
            )
            if obs_inserted
            else InsertAccounting(accepted=False, kind=item.kind)
        )
        if accounting.accepted and on_accepted is not None:
            on_accepted(connection, accounting)
    return accounting


def read(connection: sqlite3.Connection, home: Path, owner: CaptureOwner, group_id: str,
         kind: str, ordinal: int, load: Callable[[TranscriptRef], SourceValue | None] | None) -> Result:
    """Read v1 (read-only compat) or canonical v2 owned observation with exact liveness checks."""
    if owner_liveness(owner, home) != "live":
        return Result("deleted")
    owner_id, owner_inc = owner_storage_key(owner)
    row = connection.execute(
        "SELECT blob_hash, source_ref, content, uncompressed_bytes, representation_version, compressed_bytes "
        f"FROM content_refs LEFT JOIN content_blobs ON hash=blob_hash WHERE {_MATCH}",
        (owner_id, owner_inc, group_id, kind, ordinal),
    ).fetchone()
    if row is None:
        return Result("unavailable")
    blob_key, source, payload, uncompressed_bytes, rep_version, compressed_bytes = row
    try:
        if source is not None:
            if load is None or not isinstance(owner, SessionOwner):
                return Result("unavailable")
            return TranscriptRef(owner, *json.loads(source)).resolve(home, load)
        if payload is None or uncompressed_bytes is None or rep_version not in (1, 2):
            return Result("unavailable")
        if rep_version == 1:
            # Read-only v1 compatibility branch: verify hash + JSON without running any v1 writer.
            raw = _stream_decompress_and_verify(payload, blob_key, uncompressed_bytes)
            parsed = json.loads(raw.decode("utf-8"))
        else:
            parsed = validate_canonical_v2_bytes(
                read_v2_slice(connection, blob_key, uncompressed_bytes, compressed_bytes, 0, uncompressed_bytes))
        if owner_liveness(owner, home) != "live":
            return Result("deleted")
        return Result("available", parsed)
    except (TypeError, ValueError, UnicodeDecodeError, RecursionError, sqlite3.Error, zlib.error):
        return Result("unavailable")


def read_attempt_manifest(
    connection: sqlite3.Connection,
    home: Path,
    owner: CaptureOwner,
    attempt_id: str,
) -> tuple[str, AttemptManifest | None]:
    """Read one safe v2 attempt manifest with exact owner liveness checks."""
    if owner_liveness(owner, home) != "live":
        return "deleted", None
    owner_id, owner_inc = owner_storage_key(owner)
    row = connection.execute(
        "SELECT attempt_id, group_id, kind, ordinal, blob_hash, representation_version, "
        "canonical_bytes, safe_facts, terminal_status "
        "FROM content_attempts WHERE source_session_id=? AND source_incarnation_id=? AND attempt_id=?",
        (owner_id, owner_inc, attempt_id),
    ).fetchone()
    if row is None:
        return "unavailable", None
    if owner_liveness(owner, home) != "live":
        return "deleted", None
    manifest = AttemptManifest(
        attempt_id=row[0],
        group_id=row[1],
        kind=row[2],
        ordinal=row[3],
        blob_hash=row[4].removeprefix(_V2_BLOB_PREFIX),
        representation_version=row[5],
        canonical_bytes=row[6],
        safe_facts=json.loads(row[7]),
        terminal_status=row[8],
    )
    return "available", manifest


SWEEP_INTERVAL_SECONDS = 240  # leave one minute of the five-minute window for work
WRITER_QUANTUM_SECONDS = .1
_TARGET_SECONDS = .05
_MAX_ROWS = 2_000
_MAX_BLOBS = 256


def session_gone(owner: SessionOwner, home: Path) -> bool:
    """True only on proof: the session path is absent, or its sidecar names another incarnation.

    ``current_owner`` reads every error as absent; the sweep must not delete a live session's content
    because of a transient error such as descriptor exhaustion.
    """
    path = home / "sessions" / owner.source_session_id / SIDECAR
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except (FileNotFoundError, NotADirectoryError):
        return True
    except OSError:
        return False
    try:
        return os.read(fd, 34) != f"{owner.source_incarnation_id}\n".encode("ascii")
    except OSError:
        return False
    finally:
        os.close(fd)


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
        self.fact_sequence: int | None = 0
        self.output_key: tuple[str, str, str] | None = ("", "", "")

    def step(self, connection: sqlite3.Connection) -> bool:
        if self.pending:
            self._orphans(connection, pending=True)
            return False
        if self.owners_done:
            if self.output_key is not None:
                self.output_key = _repair_open_output(connection, self.output_key)
                return False
            if self.fact_sequence is not None:
                from .facts import sweep

                self.fact_sequence = sweep(connection, self.home, self.fact_sequence)
                return False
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
                owner = owner_from_storage_key(*key)
                state = owner_liveness(owner, self.home)
            except (TypeError, ValueError):
                owner, state = None, "invalid"
            if state == "source_absent" and isinstance(owner, SessionOwner) and not session_gone(owner, self.home):
                # A transient error (EMFILE, EIO) hid a live session: keep its content and look again next pass.
                state = "live"
            if state != "live":
                self._delete_owner_chunk(connection, key)
                return False
            self.owner_key = tuple(key)
        return False

    def _delete_owner_chunk(self, connection: sqlite3.Connection, owner: tuple[str, str]) -> None:
        start = self.clock()
        with connection:
            connection.execute("BEGIN IMMEDIATE")
            rows = connection.execute(
                f"SELECT {_KEY},{_BLOB},CASE WHEN hash GLOB 'v2:*' THEN 0 ELSE coalesce(compressed_bytes,0) END "
                f"FROM content_observations {_JOIN} "
                f"LEFT JOIN content_blobs ON hash={_BLOB} WHERE ({_OWNER})=(?,?) ORDER BY {_KEY} LIMIT ?",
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
        unreferenced = _UNREFERENCED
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
                    budget = PURGE_BYTES_BUDGET - bytes_deleted
                    if digest.startswith(_V2_BLOB_PREFIX):
                        removed, complete = _purge_v2_parts(connection, digest, budget)
                        bytes_deleted += removed
                        if not complete:
                            break
                    elif size > budget:
                        break
                    else:
                        bytes_deleted += size
                    connection.execute("DELETE FROM content_blobs WHERE hash=?", (digest,))
                next_key = digest
                count += 1
        if pending:
            del self.pending[:count]
        else:
            self.blob_key = next_key
        if self.clock() - start > _TARGET_SECONDS:
            self.blob_limit = max(1, limit // 2)
        return count == len(rows) < limit


def _purge_v2_parts(connection: sqlite3.Connection, digest: str, budget: int) -> tuple[int, bool]:
    # Deleting a contiguous suffix makes an interrupted purge distinguishable
    # from a complete payload and makes its cursor durable without another table.
    limit = budget // _DECOMPRESS_CHUNK
    rows = connection.execute(
        "SELECT ordinal, length(content) FROM content_v2_payloads WHERE hash=? ORDER BY ordinal DESC LIMIT ?",
        (digest, limit + 1),
    ).fetchall()
    batch = rows[:limit]
    if batch:
        connection.execute("DELETE FROM content_v2_payloads WHERE hash=? AND ordinal>=?", (digest, batch[-1][0]))
    return sum(size for _, size in batch), len(rows) <= limit


def delete_oldest_chunk(connection: sqlite3.Connection, *, limit: int = 128) -> tuple[int, list[str]]:
    """Delete up to ``limit`` oldest retained content observations in one transaction for soft-cap reclaim."""
    with connection:
        connection.execute("BEGIN IMMEDIATE")
        rows = connection.execute(
            f"SELECT {_KEY},{_BLOB},CASE WHEN hash GLOB 'v2:*' THEN 0 ELSE coalesce(compressed_bytes,0) END "
            f"FROM content_observations {_JOIN} "
            f"LEFT JOIN content_blobs ON hash={_BLOB} "
            "WHERE kind<>'attempt_output' OR output_refs.blob_hash IS NOT NULL "
            f"ORDER BY created_ns, {_KEY} LIMIT ?",
            (limit,),
        )
        batch = list(_budget(rows))
        if not batch:
            return 0, []
        # Rows are oldest first, so the last one is the newest content this chunk deletes.
        newest = connection.execute(f"SELECT created_ns FROM content_observations WHERE {_MATCH}", batch[-1][0]).fetchone()[0]
        connection.execute(
            "UPDATE viewer_meta SET content_reclaimed_through_ns=max(content_reclaimed_through_ns,?)", (newest,),
        )
        connection.executemany(f"DELETE FROM content_observations WHERE {_MATCH}", (key for key, _ in batch))
    blobs = list(dict.fromkeys(digest for _, digest in batch if digest is not None))
    return len(batch), blobs


def purge_orphan_blobs(
    connection: sqlite3.Connection,
    pending: list[str] | None = None,
    *,
    limit: int = _MAX_BLOBS,
) -> tuple[int, list[str]]:
    """Delete one bounded chunk of unreferenced content blobs/v2 payload parts."""
    unreferenced = _UNREFERENCED
    removed_units = 0
    remaining = list(pending) if pending else []
    with connection:
        connection.execute("BEGIN IMMEDIATE")
        if remaining:
            keys = remaining[:limit]
            rows = [
                connection.execute(
                    f"SELECT hash,compressed_bytes,{unreferenced} FROM content_blobs WHERE hash=?",
                    (key,),
                ).fetchone() or (key, 0, False)
                for key in keys
            ]
        else:
            rows = connection.execute(
                f"SELECT hash,compressed_bytes,{unreferenced} FROM content_blobs "
                f"WHERE {unreferenced} ORDER BY hash LIMIT ?",
                (limit,),
            ).fetchall()
        bytes_deleted = 0
        consumed = 0
        for digest, size, orphan in rows:
            if orphan:
                budget = PURGE_BYTES_BUDGET - bytes_deleted
                if digest.startswith(_V2_BLOB_PREFIX):
                    removed, complete = _purge_v2_parts(connection, digest, budget)
                    bytes_deleted += removed
                    if removed > 0:
                        removed_units += 1
                    if not complete:
                        break
                elif size > budget and removed_units > 0:
                    break
                else:
                    bytes_deleted += size
                connection.execute("DELETE FROM content_blobs WHERE hash=?", (digest,))
                removed_units += 1
            consumed += 1
    if remaining:
        del remaining[:consumed]
    return removed_units, remaining


def delete_expired_non_session_chunk(
    connection: sqlite3.Connection,
    raw_cutoff_ns: int,
    *,
    limit: int = 128,
) -> tuple[int, list[str]]:
    """Delete up to ``limit`` non-session content observations past the adaptive raw window."""
    with connection:
        connection.execute("BEGIN IMMEDIATE")
        rows = connection.execute(
            f"SELECT {_KEY},{_BLOB},CASE WHEN hash GLOB 'v2:*' THEN 0 ELSE coalesce(compressed_bytes,0) END "
            f"FROM content_observations {_JOIN} "
            f"LEFT JOIN content_blobs ON hash={_BLOB} "
            f"WHERE instr(source_session_id, '/') > 0 AND created_ns < ? "
            f"ORDER BY created_ns, {_KEY} LIMIT ?",
            (raw_cutoff_ns, limit),
        )
        batch = list(_budget(rows))
        if not batch:
            return 0, []
        connection.executemany(f"DELETE FROM content_observations WHERE {_MATCH}", (key for key, _ in batch))
    blobs = list(dict.fromkeys(digest for _, digest in batch if digest is not None))
    return len(batch), blobs


def lookup_committed_attempt(
    connection: sqlite3.Connection,
    home: Path,
    owner: CaptureOwner,
    attempt_id: str,
    facts_json: str,
) -> tuple[str, str | None, int | None]:
    """Read-only lookup of an attempt's outcome: its committed content, or else its durable terminal."""
    state = owner_liveness(owner, home)
    if state != "live":
        return state, None, None
    owner_id, owner_inc = owner_storage_key(owner)
    row = connection.execute(
        "SELECT blob_hash, canonical_bytes, safe_facts "
        "FROM content_attempts WHERE source_session_id=? AND source_incarnation_id=? AND attempt_id=?",
        (owner_id, owner_inc, attempt_id),
    ).fetchone()
    if row is None:
        terminal = connection.execute(
            "SELECT status FROM capture_terminals WHERE session=? AND owner=? AND attempt=?",
            (owner_id, owner_inc, attempt_id),
        ).fetchone()
        return (terminal[0] if terminal is not None and terminal[0] != "available" else "absent"), None, None
    state = owner_liveness(owner, home)
    if state != "live":
        return state, None, None
    blob_hash, canonical_bytes, stored_facts = row
    if stored_facts != facts_json:
        return "redacted_conflict", None, None
    return "available", blob_hash.removeprefix(_V2_BLOB_PREFIX), canonical_bytes


def _budget(rows: sqlite3.Cursor):
    work = 0
    for *key, digest, size in rows:
        work += size
        if work > PURGE_BYTES_BUDGET:
            break
        yield key, digest

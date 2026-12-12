"""Closed safe structural/scalar decision tape for two-pass canonical v2 replay.

Records contain ONLY ordinal path links, structural node kinds, structural
redaction reasons, embedded-JSON validity flags, scalar EMIT|SUPPRESS decisions,
and TABLE_END record counts. No raw keys, values, fragments, offsets, lengths,
lexical families, hashes, or arbitrary strings ever enter this tape.
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass
from enum import IntEnum

from .spool import SpoolFile, SpoolLedger, read_exact

RECORD_STRUCT = struct.Struct("!BBQQq")
RECORD_BYTES = RECORD_STRUCT.size  # 26 bytes
EMBEDDED_JSON_STEP = -1
_BUFFER_RECORDS = 2048  # ~53 KiB buffer


class RecordKind(IntEnum):
    NODE = 1
    REDACT_NODE = 2
    REDACT_KEY = 3
    EMBEDDED_JSON = 4
    SCALAR = 5
    TABLE_END = 6


class NodeKind(IntEnum):
    OBJECT = 1
    ARRAY = 2
    STRING = 3
    NUMBER = 4
    BOOL = 5
    NULL = 6


class StructuralReason(IntEnum):
    SENSITIVE_KEY = 1
    NAMED_VALUE = 2
    SENSITIVE_PAIR = 3
    CLI_INLINE = 4
    CLI_NEXT = 5


class ScalarDecisionCode(IntEnum):
    EMIT = 1
    SUPPRESS = 2


class BodyChangedError(RuntimeError):
    """Pass 2 disagreed with pass 1 on structure, decisions, counts, or wire framing."""

    def __init__(self) -> None:
        super().__init__("body_changed")


def pack_record(
    kind: RecordKind,
    arg: int,
    path_id: int,
    parent_path_id: int,
    step: int,
) -> bytes:
    return RECORD_STRUCT.pack(int(kind), arg, path_id, parent_path_id, step)


@dataclass(frozen=True, slots=True)
class TapeCheckpoint:
    file_offset: int
    record_count: int


class MetadataTapeWriter:
    """Pass-1 safe metadata writer backed by a receiver-owned 0600 spool file."""

    def __init__(
        self,
        ledger: SpoolLedger,
        owner_tag: tuple[str, str],
        attempt_id: str,
    ) -> None:
        self._ledger = ledger
        self._file: SpoolFile | None = ledger.create_file("meta", owner_tag, attempt_id)
        self._buf = bytearray()
        self._count = 0
        self._closed = False

    @property
    def record_count(self) -> int:
        return self._count

    @property
    def spool_file(self) -> SpoolFile | None:
        return self._file

    def emit(
        self,
        kind: RecordKind,
        arg: int,
        path_id: int,
        parent_path_id: int,
        step: int,
    ) -> None:
        if self._closed or self._file is None:
            raise RuntimeError("metadata tape is closed")
        self._buf.extend(pack_record(kind, arg, path_id, parent_path_id, step))
        self._count += 1
        if len(self._buf) >= _BUFFER_RECORDS * RECORD_BYTES:
            self._flush()

    def _flush(self) -> None:
        if not self._buf or self._file is None:
            return
        self._ledger.write_reserved(self._file, self._buf)
        self._buf.clear()

    def checkpoint(self) -> TapeCheckpoint:
        self._flush()
        if self._file is None:
            raise RuntimeError("metadata tape is closed")
        return TapeCheckpoint(file_offset=self._file.written, record_count=self._count)

    def rollback(self, cp: TapeCheckpoint) -> None:
        self._buf.clear()
        if self._file is None:
            raise RuntimeError("metadata tape is closed")
        os.ftruncate(self._file.fd, cp.file_offset)
        os.lseek(self._file.fd, cp.file_offset, os.SEEK_SET)
        self._file.written = cp.file_offset
        self._file.reserved = cp.file_offset
        self._count = cp.record_count

    def finish(self) -> int:
        if self._closed or self._file is None:
            raise RuntimeError("metadata tape already finished")
        total = self._count
        self._buf.extend(pack_record(RecordKind.TABLE_END, 0, total, 0, 0))
        self._flush()
        self._closed = True
        return total

    def purge(self) -> None:
        self._buf.clear()
        self._closed = True
        if self._file is not None:
            self._ledger.purge_file(self._file)
            self._file = None


class MetadataTapeVerifier:
    """Pass-2 independent record-for-record comparator against pass 1's closed tape."""

    def __init__(
        self,
        ledger: SpoolLedger,
        pass1_file: SpoolFile,
        owner_tag: tuple[str, str],
        attempt_id: str,
    ) -> None:
        self._ledger = ledger
        self._pass1_file = pass1_file
        self._owner_tag = owner_tag
        self._attempt_id = attempt_id
        self._read_buf = b""
        self._read_pos = 0
        self._count = 0
        self._spec_stack: list[SpoolFile] = []
        self._spec_buf = bytearray()
        os.lseek(self._pass1_file.fd, 0, os.SEEK_SET)

    def _next_expected(self) -> bytes:
        if self._read_pos + RECORD_BYTES > len(self._read_buf):
            tail = self._read_buf[self._read_pos :]
            chunk = read_exact(self._pass1_file.fd, _BUFFER_RECORDS * RECORD_BYTES)
            self._read_buf = tail + chunk
            self._read_pos = 0
            if len(self._read_buf) < RECORD_BYTES:
                raise BodyChangedError()
        rec = self._read_buf[self._read_pos : self._read_pos + RECORD_BYTES]
        self._read_pos += RECORD_BYTES
        return rec

    def _verify_raw(self, rec: bytes) -> None:
        expected = self._next_expected()
        if rec != expected:
            raise BodyChangedError()
        self._count += 1

    def _flush_spec_buf(self) -> None:
        if self._spec_buf and self._spec_stack:
            self._ledger.write_reserved(self._spec_stack[-1], self._spec_buf)
            self._spec_buf.clear()

    def begin_speculative(self) -> None:
        """Buffer nested embedded-JSON decisions until embedded validity is known."""
        self._flush_spec_buf()
        sf = self._ledger.create_file("meta", self._owner_tag, self._attempt_id)
        self._spec_stack.append(sf)

    def commit_speculative(self, suffix_record: bytes) -> None:
        """Compare/forward buffered records then emit ``EMBEDDED_JSON(path, True)``."""
        self._flush_spec_buf()
        if not self._spec_stack:
            raise RuntimeError("no speculative metadata segment open")
        sf = self._spec_stack.pop()
        try:
            os.lseek(sf.fd, 0, os.SEEK_SET)
            while True:
                chunk = read_exact(sf.fd, _BUFFER_RECORDS * RECORD_BYTES)
                if not chunk:
                    break
                if len(chunk) % RECORD_BYTES != 0:
                    raise BodyChangedError()
                for off in range(0, len(chunk), RECORD_BYTES):
                    self._emit_raw(chunk[off : off + RECORD_BYTES])
            self._emit_raw(suffix_record)
        finally:
            self._ledger.purge_file(sf)

    def rollback_speculative(self) -> None:
        self._spec_buf.clear()
        if not self._spec_stack:
            raise RuntimeError("no speculative metadata segment open")
        sf = self._spec_stack.pop()
        self._ledger.purge_file(sf)

    def _emit_raw(self, rec: bytes) -> None:
        if self._spec_stack:
            self._spec_buf.extend(rec)
            if len(self._spec_buf) >= _BUFFER_RECORDS * RECORD_BYTES:
                self._flush_spec_buf()
            return
        self._verify_raw(rec)

    def emit(
        self,
        kind: RecordKind,
        arg: int,
        path_id: int,
        parent_path_id: int,
        step: int,
    ) -> None:
        self._emit_raw(pack_record(kind, arg, path_id, parent_path_id, step))

    def finish(self) -> int:
        if self._spec_stack:
            raise BodyChangedError()
        expected = self._next_expected()
        want = pack_record(RecordKind.TABLE_END, 0, self._count, 0, 0)
        if expected != want:
            raise BodyChangedError()
        # Ensure exact EOF with no trailing bytes or extra records.
        if self._read_pos != len(self._read_buf):
            raise BodyChangedError()
        if read_exact(self._pass1_file.fd, 1):
            raise BodyChangedError()
        return self._count

    def cleanup(self) -> None:
        self._spec_buf.clear()
        while self._spec_stack:
            self._ledger.purge_file(self._spec_stack.pop())

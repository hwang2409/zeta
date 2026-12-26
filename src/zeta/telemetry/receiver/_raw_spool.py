"""Receiver-owned encrypted raw body spool: one client upload, replayed for both passes.

Each file has its own AES-256-GCM key, held only in this object. Purge unlinks the
file and drops the key, so nothing in the file survives the job that made it.
"""

from __future__ import annotations

import os
import secrets
import struct
from collections.abc import Iterator

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from ..capture_client import MAX_CHUNK_BYTES
from ..encrypted_stage import TransformIntegrityError
from ..spool import SpoolLedger, pread_exact

RECORD_BYTES = MAX_CHUNK_BYTES
TAG_BYTES = 16


def sealed_bytes(wire_bytes: int) -> int:
    """File size of a sealed body: every record carries one tag; an empty body is one empty record."""
    return wire_bytes + TAG_BYTES * max(1, -(-wire_bytes // RECORD_BYTES))


class RawSpool:
    """One body sealed as fixed records plus one variable-length last record."""

    def __init__(self, ledger: SpoolLedger, owner_tag: tuple[str, str], attempt_id: str) -> None:
        self._ledger = ledger
        self.file = ledger.create_file("raw", owner_tag, attempt_id)
        self._aead: AESGCM | None = AESGCM(AESGCM.generate_key(bit_length=256))
        self._prefix = secrets.token_bytes(4)
        self._buffer = bytearray()
        self._records = 0
        self.total = 0
        self._finished = False

    def _nonce(self, seq: int) -> bytes:
        return self._prefix + struct.pack("!Q", seq)

    def _aad(self, seq: int, length: int, last: bool) -> bytes:
        return self.file.file_id.encode() + struct.pack("!QI?", seq, length, last)

    def _seal(self, plaintext: bytes, last: bool) -> None:
        if self._aead is None:
            raise FileNotFoundError("raw spool purged")
        seq = self._records
        sealed = self._aead.encrypt(self._nonce(seq), plaintext, self._aad(seq, len(plaintext), last))
        self._ledger.write(self.file, sealed)
        self._records += 1

    def append(self, data: bytes) -> None:
        self._buffer += data
        self.total += len(data)
        # Keep at least one byte back so the last record is never empty unless the body is.
        while len(self._buffer) > RECORD_BYTES:
            self._seal(bytes(self._buffer[:RECORD_BYTES]), last=False)
            del self._buffer[:RECORD_BYTES]

    def finish(self) -> None:
        self._seal(bytes(self._buffer), last=True)
        self._buffer.clear()
        self._finished = True
        # Queued jobs hold no descriptor; the replay reopens the file by name.
        self._ledger.close_fd(self.file)

    def chunks(self) -> Iterator[tuple[int, bytes]]:
        """Yield ``(offset, plaintext)`` in order; any change to the file is an integrity failure."""
        if not self._finished:
            raise TransformIntegrityError()
        fd = self._ledger.reopen(self.file)
        try:
            records = max(1, -(-self.total // RECORD_BYTES))
            position = offset = 0
            for seq in range(records):
                last = seq == records - 1
                length = self.total - offset if last else RECORD_BYTES
                sealed = pread_exact(fd, length + TAG_BYTES, position)
                aead = self._aead
                if aead is None:
                    raise FileNotFoundError("raw spool purged")
                try:
                    plaintext = aead.decrypt(self._nonce(seq), sealed, self._aad(seq, length, last))
                except InvalidTag:
                    raise TransformIntegrityError() from None
                if plaintext:
                    yield offset, plaintext
                position += len(sealed)
                offset += length
            if os.fstat(fd).st_size != position:
                raise TransformIntegrityError()
        finally:
            os.close(fd)

    def purge(self) -> None:
        self._aead = None
        self._buffer.clear()
        self._ledger.purge_file(self.file)

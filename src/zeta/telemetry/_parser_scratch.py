"""One private, authenticated scratch arena for all JSON parsing in a capture pass."""

from __future__ import annotations

import hashlib
import os
import secrets
import struct
from collections.abc import Callable, Iterator
from functools import cmp_to_key
from itertools import islice, pairwise
from typing import TYPE_CHECKING

from .encrypted_stage import FaultCallback, TransformIntegrityError
from .spool import SpoolFile, SpoolLedger, pread_exact

if TYPE_CHECKING:  # cryptography loads only when a staging or scratch arena opens
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

# All records have the same physical size. A clear run number selects an AAD
# domain, not an equality bucket; its value depends only on record placement.
_PAYLOAD = 256
_HEADER = struct.Struct("!QH")
_RUN = struct.Struct("!Q")
_RECORD = _RUN.size + _HEADER.size + _PAYLOAD + 16
_BATCH = 64
_FRAME, _KEY_PART, _KEY_END, _FIRST_RUN = range(1, 5)
_KEY_HEAD = struct.Struct("!Q16s")
_PART_BYTES = _PAYLOAD - _KEY_HEAD.size
_LINK = struct.Struct("!Q")


class ParserScratch:
    """Store structural frames and validate decoded keys without resident per-object maps.

    A pass owns the arena; embedded parsers share it. Object frames carry only
    a descriptor head and count. Linking descriptors lets objects be checked
    independently, including objects in speculative embedded JSON that may roll back.
    """

    def __init__(
        self,
        ledger: SpoolLedger,
        owner: tuple[str, str],
        attempt: str,
        generation: bytes,
        pass_no: int,
        *,
        check_active: Callable[[], None] | None,
        fault_hook: FaultCallback | None,
    ) -> None:
        self._ledger = ledger
        self._owner = owner
        self._attempt = attempt
        self._pass = pass_no
        self._check_active = check_active
        self._fault_hook = fault_hook
        self._key = bytearray(secrets.token_bytes(32))
        self._tag_key = bytearray(secrets.token_bytes(32))
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        self._aead: AESGCM | None = AESGCM(bytes(self._key))
        binding = tuple(x.encode() for x in (*owner, attempt)) + (generation,)
        self._aad = b"zeta capture parser scratch\x01" + bytes([pass_no]) + b"".join(
            struct.pack("!I", len(part)) + part for part in binding
        )
        self._file: SpoolFile | None = None
        self._next = 1  # zero is the end-of-chain sentinel; ordinals are never reused
        self._merged = False

    def _write(self, run: int, link: int, data: bytes | bytearray) -> int:
        if self._check_active is not None:
            self._check_active()
        if self._aead is None or len(data) > _PAYLOAD or self._next >= 1 << 64:
            raise TransformIntegrityError()
        if self._file is None:
            self._file = self._ledger.create_file("parser", self._owner, self._attempt)
        record = self._next
        nonce = record.to_bytes(12, "big")
        prefix = _RUN.pack(run)
        plain = _HEADER.pack(link, len(data)) + data + bytes(_PAYLOAD - len(data))
        self._ledger.write(self._file, prefix + self._aead.encrypt(nonce, plain, self._aad + prefix + nonce))
        self._next += 1
        return record

    def _read(self, record: int, run: int | None) -> tuple[int, bytes]:
        if self._check_active is not None:
            self._check_active()
        if self._aead is None or self._file is None or not 0 < record < self._next:
            raise TransformIntegrityError()
        raw = pread_exact(self._file.fd, _RECORD, (record - 1) * _RECORD)
        if len(raw) != _RECORD:
            raise TransformIntegrityError()
        prefix = raw[:_RUN.size]
        if run is not None and prefix != _RUN.pack(run):
            raise TransformIntegrityError()
        nonce = record.to_bytes(12, "big")
        from cryptography.exceptions import InvalidTag

        try:
            plain = self._aead.decrypt(nonce, raw[_RUN.size:], self._aad + prefix + nonce)
        except InvalidTag:
            raise TransformIntegrityError() from None
        link, size = _HEADER.unpack_from(plain)
        if size > _PAYLOAD or link >= record:
            raise TransformIntegrityError()
        return link, plain[_HEADER.size:_HEADER.size + size]

    def push_frame(self, top: int, payload: bytes) -> int:
        return self._write(_FRAME, top, payload)

    def pop_frame(self, top: int) -> tuple[int, bytes]:
        return self._read(top, _FRAME)

    def _new_tag(self):
        return hashlib.blake2b(key=self._tag_key, digest_size=16)

    def begin_key(self) -> KeyWriter:
        return KeyWriter(self)

    def _descriptor(self, record: int) -> tuple[int, bytes, int, bytes]:
        prev, data = self._read(record, _KEY_END)
        tail, tag = _KEY_HEAD.unpack_from(data)
        return prev, tag, tail, data[_KEY_HEAD.size:]

    def _compare(self, a: tuple[bytes, int], b: tuple[bytes, int]) -> int:
        if a[0] != b[0]:
            return -1 if a[0] < b[0] else 1
        _, _, left, x = self._descriptor(a[1])
        _, _, right, y = self._descriptor(b[1])
        # Compare the same fixed fragmentation from the end of each key. This
        # gives an exact total order even when every comparison tag collides.
        while x == y:
            if not left or not right:
                return (left != 0) - (right != 0)
            left, x = self._read(left, _KEY_PART)
            right, y = self._read(right, _KEY_PART)
        return -1 if x < y else 1

    def _keys(self, first: int) -> Iterator[tuple[bytes, int]]:
        while first:
            prev, tag, _, _ = self._descriptor(first)
            yield tag, first
            first = prev

    def _run_item(self, slot: int, run: int) -> tuple[bytes, int]:
        key, tag = self._read(slot, run)
        return tag, key

    def validate_object(self, first: int, count: int) -> bool:
        """Return whether this object has no duplicate decoded member key."""
        if count < 2:
            return True
        keys = self._keys(first)
        order = cmp_to_key(self._compare)
        if count <= _BATCH:
            batch = sorted(keys, key=order)
            return all(self._compare(a, b) != 0 for a, b in pairwise(batch))

        # Initial sorted runs occupy consecutive extents. Each merge sweep
        # doubles run width; the bases and lengths are arithmetic, not a table.
        start = self._next
        for left in range(0, count, _BATCH):
            run = _FIRST_RUN + self._next
            for tag, record in sorted(islice(keys, min(_BATCH, count - left)), key=order):
                self._write(run, record, tag)
        width = _BATCH
        while width < count:
            output = self._next
            for base in range(0, count, width * 2):
                middle = min(base + width, count)
                end = min(middle + width, count)
                left_run = _FIRST_RUN + start + base
                right_run = _FIRST_RUN + start + middle
                run = _FIRST_RUN + self._next
                i, j = base, middle
                a = self._run_item(start + i, left_run)
                b = self._run_item(start + j, right_run) if j < end else None
                while a is not None or b is not None:
                    if b is None or (a is not None and self._compare(a, b) <= 0):
                        assert a is not None
                        self._write(run, a[1], a[0])
                        i += 1
                        a = self._run_item(start + i, left_run) if i < middle else None
                    else:
                        self._write(run, b[1], b[0])
                        j += 1
                        b = self._run_item(start + j, right_run) if j < end else None
            start = output
            width *= 2
        self._merged = True
        run = _FIRST_RUN + start
        prev = self._run_item(start, run)
        for ordinal in range(start + 1, start + count):
            item = self._run_item(ordinal, run)
            if self._compare(prev, item) == 0:
                return False
            prev = item
        return True

    def finish(self) -> None:
        """Authenticate even unused fragments, abandoned embeddings and old runs; then unlink."""
        try:
            if self._file is not None:
                if self._fault_hook is not None:
                    self._fault_hook("parser_scratch_sorted", {"pass": self._pass, "merged": self._merged})
                if os.fstat(self._file.fd).st_size != (self._next - 1) * _RECORD:
                    raise TransformIntegrityError()
                for record in range(1, self._next):
                    self._read(record, None)
        finally:
            self.close()

    def close(self) -> None:
        self._aead = None
        self._key[:] = bytes(len(self._key))
        self._tag_key[:] = bytes(len(self._tag_key))
        if self._file is not None:
            self._ledger.purge_file(self._file)
            self._file = None


class KeyWriter:
    """Stream one decoded key into fixed encrypted fragments and a compact tail descriptor."""

    def __init__(self, arena: ParserScratch) -> None:
        self._arena = arena
        self._tag = arena._new_tag()
        self._tail = 0
        self._buf = bytearray()

    def append(self, data: bytes) -> None:
        self._tag.update(data)
        for offset in range(0, len(data), _PART_BYTES):
            self._buf.extend(data[offset:offset + _PART_BYTES])
            if len(self._buf) > _PART_BYTES:
                self._tail = self._arena._write(_KEY_PART, self._tail, self._buf[:_PART_BYTES])
                del self._buf[:_PART_BYTES]

    def finish(self, previous: int) -> int:
        return self._arena._write(_KEY_END, previous, _KEY_HEAD.pack(self._tail, self._tag.digest()) + self._buf)

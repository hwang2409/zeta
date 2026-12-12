"""Private authenticated AES-256-GCM staging sink for canonical v2 transforms.

Callers never receive a staging pathname, key, nonce, decryptor, frame position,
or scalar size. All provisional canonical and decoded scalar bytes persist only as
fixed 65,557-byte AES-256-GCM records under a fresh per-attempt process-only key.
Named redacted plaintext is created only after explicit validation and per-frame
authentication.
"""

from __future__ import annotations

import hashlib
import os
import secrets
import struct
import zlib
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import NewType

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from .lexical import REDACTED_SECRET
from .spool import CapacityRefused, SpoolFile, SpoolLedger, pread_exact, read_exact

FORMAT_MAGIC = b"ZEC2"
FORMAT_VERSION = 2
PAYLOAD_BYTES = 65_536
HEADER_BYTES = 5  # 1-byte flag + 4-byte uint32_be used_len
PLAINTEXT_RECORD_BYTES = HEADER_BYTES + PAYLOAD_BYTES  # 65,541
TAG_BYTES = 16
CIPHERTEXT_RECORD_BYTES = PLAINTEXT_RECORD_BYTES + TAG_BYTES  # 65,557

FLAG_DATA = 0
FLAG_FINAL = 1
ROLE_CANONICAL = 1
ROLE_SCALAR_TX = 2

MAX_CANONICAL_COUNTER = (1 << 62) - 1
TX_ROUTE_COUNTER_BASE = 1 << 62
TX_COUNTER_BASE = 1 << 63
MAX_TX_COUNTER = (1 << 64) - 2

_CANONICAL_MARKER_BYTES = f'"{REDACTED_SECRET}"'.encode()
_ZERO_PAD = b"\x00" * PAYLOAD_BYTES

# Fast ASCII JSON escape table for compact UTF-8 canonical escaping.
_JSON_ESCAPES: dict[int, bytes] = {
    0x08: b"\\b",
    0x09: b"\\t",
    0x0A: b"\\n",
    0x0C: b"\\f",
    0x0D: b"\\r",
    0x22: b'\\"',
    0x5C: b"\\\\",
}
for _cp in range(0x20):
    _JSON_ESCAPES.setdefault(_cp, f"\\u{_cp:04x}".encode("ascii"))


class TransformIntegrityError(RuntimeError):
    """Generic integrity failure for staging/finalize; reveals no crypto or length details."""

    def __init__(self) -> None:
        super().__init__("transform_integrity_failed")


class CaptureCancelledError(RuntimeError):
    """Raised when an active transform is cancelled or its owner is no longer live."""

    def __init__(self, reason: str = "cancelled") -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True, slots=True)
class FinalizedContent:
    """Validated redacted canonical v2 output ready for the sole SQLite writer."""

    redacted_hash: str
    canonical_bytes: int
    compressed_bytes: int
    redacted_file: SpoolFile
    compressed_file: SpoolFile


# Stable opaque handle: high bits distinguish even empty transactions starting
# at the same slot; low bits are where the transaction can first have records.
ScalarTx = NewType("ScalarTx", int)
_TX_ROUTE = struct.Struct("!Q")
_TX_ROUTE_BYTES = _TX_ROUTE.size + TAG_BYTES
_TX_RECORD_BYTES = _TX_ROUTE_BYTES + CIPHERTEXT_RECORD_BYTES
_TX_SLOT_MASK = (1 << 32) - 1


FaultCallback = Callable[[str, dict[str, object]], None]


def _escape_utf8_for_json(data: bytes | memoryview) -> bytes:
    """Escape valid UTF-8 bytes for a compact UTF-8 JSON string literal."""
    raw = bytes(data)
    # Fast path when no control char, quote, or backslash appears.
    needs_escape = False
    for b in raw:
        if b < 0x20 or b == 0x22 or b == 0x5C:
            needs_escape = True
            break
    if not needs_escape:
        return raw
    out = bytearray()
    start = 0
    for idx, b in enumerate(raw):
        esc = _JSON_ESCAPES.get(b)
        if esc is not None:
            if idx > start:
                out.extend(raw[start:idx])
            out.extend(esc)
            start = idx + 1
    if start < len(raw):
        out.extend(raw[start:])
    return bytes(out)


def _canonical_aad(
    staging_id: bytes,
    receiver_generation: bytes,
    counter: int,
) -> bytes:
    return struct.pack(
        "!4sB16s16sBQQ",
        FORMAT_MAGIC,
        FORMAT_VERSION,
        staging_id,
        receiver_generation,
        ROLE_CANONICAL,
        0,
        counter,
    )


def _tx_aad(
    staging_id: bytes,
    receiver_generation: bytes,
    tx_id: int,
    counter: int,
) -> bytes:
    return struct.pack(
        "!4sB16s16sBQQ",
        FORMAT_MAGIC,
        FORMAT_VERSION,
        staging_id,
        receiver_generation,
        ROLE_SCALAR_TX,
        tx_id,
        counter,
    )


class EncryptedCanonicalStage:
    """Private authenticated staging sink with fixed-record AES-256-GCM encryption."""

    def __init__(
        self,
        ledger: SpoolLedger,
        owner_tag: tuple[str, str],
        attempt_id: str,
        receiver_generation: bytes,
        *,
        fault_hook: FaultCallback | None = None,
        check_active: Callable[[], None] | None = None,
        force_tx_spill: bool = False,
    ) -> None:
        if len(receiver_generation) != 16:
            raise ValueError("receiver_generation must be 16 bytes")
        self._ledger = ledger
        self._owner_tag = owner_tag
        self._attempt_id = attempt_id
        self._receiver_generation = receiver_generation
        self._fault_hook = fault_hook
        self._check_active = check_active
        self._force_tx_spill = force_tx_spill

        self._staging_id = secrets.token_bytes(16)
        self._nonce_prefix = secrets.token_bytes(4)
        self._key_buf = bytearray(secrets.token_bytes(32))
        self._aead: AESGCM | None = AESGCM(bytes(self._key_buf))

        self._stage_file: SpoolFile | None = None
        self._tx_file: SpoolFile | None = None
        self._canon_buf = bytearray()
        self._canon_counter = 0
        self._tx_next_id = 1
        self._tx_slot_count = 0
        self._tx_count = 0
        self._tx_buffer_owner: ScalarTx | None = None
        self._tx_buf = bytearray()

        self._sealed = False
        self._finalized = False
        self._aborted = False
        self._finalize_token = f"finalize:{self._staging_id.hex()}"

    def _require_writable(self) -> AESGCM:
        if self._aborted or self._sealed or self._finalized or self._aead is None:
            raise TransformIntegrityError()
        return self._aead

    def _ensure_stage_file(self) -> SpoolFile:
        if self._stage_file is None:
            self._stage_file = self._ledger.create_file(
                "stage", self._owner_tag, self._attempt_id
            )
        return self._stage_file

    def _ensure_tx_file(self) -> SpoolFile:
        if self._tx_file is None:
            self._tx_file = self._ledger.create_file(
                "tx", self._owner_tag, self._attempt_id
            )
        return self._tx_file

    def _nonce(self, counter: int) -> bytes:
        return self._nonce_prefix + struct.pack("!Q", counter)

    def _encrypt_record(
        self,
        aead: AESGCM,
        flag: int,
        payload: bytes | bytearray | memoryview,
        counter: int,
        aad: bytes,
    ) -> bytes:
        used = len(payload)
        if used > PAYLOAD_BYTES:
            raise TransformIntegrityError()
        frame = bytearray(PLAINTEXT_RECORD_BYTES)
        struct.pack_into("!BI", frame, 0, flag, used)
        if used:
            frame[HEADER_BYTES : HEADER_BYTES + used] = payload
        ct = aead.encrypt(self._nonce(counter), bytes(frame), aad)
        frame[:] = b"\x00" * PLAINTEXT_RECORD_BYTES
        if len(ct) != CIPHERTEXT_RECORD_BYTES:
            raise TransformIntegrityError()
        return ct

    def _decrypt_record(
        self,
        aead: AESGCM,
        ct: bytes,
        counter: int,
        aad: bytes,
    ) -> tuple[int, bytes]:
        if len(ct) != CIPHERTEXT_RECORD_BYTES:
            raise TransformIntegrityError()
        try:
            pt = aead.decrypt(self._nonce(counter), ct, aad)
        except InvalidTag:
            raise TransformIntegrityError() from None
        if len(pt) != PLAINTEXT_RECORD_BYTES:
            raise TransformIntegrityError()
        flag, used = struct.unpack_from("!BI", pt, 0)
        if flag not in (FLAG_DATA, FLAG_FINAL) or used > PAYLOAD_BYTES:
            raise TransformIntegrityError()
        if flag == FLAG_FINAL and used >= PAYLOAD_BYTES:
            raise TransformIntegrityError()
        if used < PAYLOAD_BYTES and pt[HEADER_BYTES + used :] != _ZERO_PAD[: PAYLOAD_BYTES - used]:
            # Verify unused padding bytes are strictly zero.
            raise TransformIntegrityError()
        return flag, pt[HEADER_BYTES : HEADER_BYTES + used]

    def _write_canonical_record(self, flag: int, payload: bytes | bytearray | memoryview) -> None:
        if self._check_active is not None:
            self._check_active()
        aead = self._require_writable()
        if self._canon_counter >= MAX_CANONICAL_COUNTER:
            raise TransformIntegrityError()
        stage_file = self._ensure_stage_file()
        self._ledger.reserve(stage_file, CIPHERTEXT_RECORD_BYTES)
        counter = self._canon_counter
        aad = _canonical_aad(self._staging_id, self._receiver_generation, counter)
        ct = self._encrypt_record(aead, flag, payload, counter, aad)
        self._ledger.write_reserved(stage_file, ct)
        self._canon_counter += 1
        if self._fault_hook is not None:
            self._fault_hook("pass2_stage_append", {"frame_index": counter, "flag": flag})
        if self._check_active is not None:
            self._check_active()

    def append(self, data: bytes | bytearray | memoryview) -> None:
        """Append provisional canonical v2 bytes into authenticated ciphertext staging."""
        self._require_writable()
        if not data:
            return
        view = memoryview(data)
        offset = 0
        total = len(view)
        while offset < total:
            space = PAYLOAD_BYTES - len(self._canon_buf)
            take = min(space, total - offset)
            self._canon_buf.extend(view[offset : offset + take])
            offset += take
            if len(self._canon_buf) == PAYLOAD_BYTES:
                self._write_canonical_record(FLAG_DATA, self._canon_buf)
                self._canon_buf.clear()

    # -- Private scalar / deferred transactions -----------------------------------------

    def _clear_tx_buffer(self) -> None:
        self._tx_buf[:] = bytes(len(self._tx_buf))
        self._tx_buf.clear()
        self._tx_buffer_owner = None

    def _flush_tx_buffer(self, *, final: bool = False) -> None:
        owner = self._tx_buffer_owner
        if owner is None:
            return
        if self._check_active is not None:
            self._check_active()
        aead = self._require_writable()
        counter = TX_COUNTER_BASE + self._tx_slot_count
        if counter > MAX_TX_COUNTER:
            raise TransformIntegrityError()
        tx_file = self._ensure_tx_file()
        self._ledger.reserve(tx_file, _TX_RECORD_BYTES)
        aad = _tx_aad(self._staging_id, self._receiver_generation, owner, counter)
        ct = self._encrypt_record(aead, FLAG_FINAL if final else FLAG_DATA, self._tx_buf, counter, aad)
        self._clear_tx_buffer()
        route_tag = aead.encrypt(self._nonce(TX_ROUTE_COUNTER_BASE + self._tx_slot_count), b"", aad)
        self._ledger.write_reserved(tx_file, _TX_ROUTE.pack(owner) + route_tag + ct)
        self._tx_slot_count += 1
        if self._fault_hook is not None:
            self._fault_hook("pass2_scalar_staged", {"final": final})
        if self._check_active is not None:
            self._check_active()

    def begin_scalar(self) -> ScalarTx:
        """Start a private encrypted scalar or deferred canonical transaction."""
        self._require_writable()
        self._flush_tx_buffer()
        if self._tx_next_id > _TX_SLOT_MASK or self._tx_slot_count > _TX_SLOT_MASK:
            raise TransformIntegrityError()
        tx = ScalarTx((self._tx_next_id << 32) | self._tx_slot_count)
        self._tx_next_id += 1
        self._tx_count += 1
        return tx

    def append_decoded(self, tx: ScalarTx, data: bytes | bytearray | memoryview) -> None:
        """Append provisional decoded scalar or canonical bytes into ``tx``."""
        self._require_writable()
        view = memoryview(data)
        offset = 0
        while offset < len(view):
            if self._tx_buffer_owner != tx:
                self._flush_tx_buffer()
                self._tx_buffer_owner = tx
            take = min(PAYLOAD_BYTES - len(self._tx_buf), len(view) - offset)
            self._tx_buf.extend(view[offset:offset + take])
            offset += take
            if len(self._tx_buf) == PAYLOAD_BYTES:
                self._flush_tx_buffer()
        if self._force_tx_spill and self._tx_buffer_owner == tx and len(self._tx_buf) >= 32:
            self._flush_tx_buffer()

    def _emit_to_target(self, data: bytes, target: ScalarTx | None) -> None:
        if not data:
            return
        if target is None:
            self.append(data)
        else:
            self.append_decoded(target, data)

    def commit_safe(
        self,
        tx: ScalarTx,
        *,
        json_escape: bool = True,
        target: ScalarTx | None = None,
    ) -> None:
        """Authenticate and boundedly replay ``tx`` into canonical staging (or outer ``target``)."""
        if json_escape:
            self._emit_to_target(b'"', target)
        for chunk in self._consume_tx(tx):
            self._emit_to_target(_escape_utf8_for_json(chunk) if json_escape else chunk, target)
        if json_escape:
            self._emit_to_target(b'"', target)

    def commit_marker(self, tx: ScalarTx, *, target: ScalarTx | None = None) -> None:
        """Discard provisional scalar bytes and emit one encrypted canonical marker."""
        self._require_writable()
        self.discard_tx(tx)
        self._emit_to_target(_CANONICAL_MARKER_BYTES, target)

    def discard_tx(self, tx: ScalarTx) -> None:
        """Retire the transaction and drop any buffered plaintext."""
        self._tx_count -= 1
        if self._tx_buffer_owner == tx:
            self._clear_tx_buffer()

    def _read_tx_record(self, slot: int, tx: ScalarTx | None = None) -> tuple[int, bytes] | None:
        tx_file = self._tx_file
        if tx_file is None:
            raise TransformIntegrityError()
        off = slot * _TX_RECORD_BYTES
        route = pread_exact(tx_file.fd, _TX_ROUTE_BYTES, off)
        if len(route) != _TX_ROUTE_BYTES:
            raise TransformIntegrityError()
        owner = ScalarTx(_TX_ROUTE.unpack_from(route)[0])
        counter = TX_COUNTER_BASE + slot
        aad = _tx_aad(self._staging_id, self._receiver_generation, owner, counter)
        aead = self._require_writable()
        # Authenticate the route before it may cause a frame to be skipped.
        try:
            aead.decrypt(self._nonce(TX_ROUTE_COUNTER_BASE + slot), route[_TX_ROUTE.size:], aad)
        except InvalidTag:
            raise TransformIntegrityError() from None
        if tx is not None and owner != tx:
            return None
        ct = pread_exact(tx_file.fd, CIPHERTEXT_RECORD_BYTES, off + _TX_ROUTE_BYTES)
        return self._decrypt_record(aead, ct, counter, aad)

    def _consume_tx(self, tx: ScalarTx) -> Iterator[bytes]:
        self._require_writable()
        first = tx & _TX_SLOT_MASK
        if first == self._tx_slot_count and not self._force_tx_spill:
            chunk = bytes(self._tx_buf) if self._tx_buffer_owner == tx else b""
            self.discard_tx(tx)
            if chunk:
                yield chunk
            return
        if self._tx_buffer_owner != tx:
            self._flush_tx_buffer()
            self._tx_buffer_owner = tx
        self._flush_tx_buffer(final=True)
        end = self._tx_slot_count
        self._tx_count -= 1
        for slot in range(first, end):
            if self._check_active is not None:
                self._check_active()
            record = self._read_tx_record(slot, tx)
            if record is None:
                continue
            flag, payload = record
            if flag != (FLAG_FINAL if slot == end - 1 else FLAG_DATA):
                raise TransformIntegrityError()
            if payload:
                yield payload

    # -- Validation barrier, finalize, and abort ----------------------------------------

    def seal_validated(self) -> None:
        """Seal staging after complete independent pass agreement and canonical end."""
        self._require_writable()
        if self._tx_count or self._tx_buffer_owner is not None:
            raise TransformIntegrityError()
        if self._tx_file is not None:
            if os.fstat(self._tx_file.fd).st_size != self._tx_slot_count * _TX_RECORD_BYTES:
                raise TransformIntegrityError()
            for slot in range(self._tx_slot_count):
                if self._check_active is not None:
                    self._check_active()
                self._read_tx_record(slot)
        if len(self._canon_buf) == PAYLOAD_BYTES:
            self._write_canonical_record(FLAG_DATA, self._canon_buf)
            self._canon_buf.clear()
        self._write_canonical_record(FLAG_FINAL, self._canon_buf)
        self._canon_buf[:] = b"\x00" * len(self._canon_buf)
        self._canon_buf.clear()
        self._sealed = True

    def finalize(self) -> FinalizedContent:
        """Authenticate every frame, write named 0600 redacted/compressed spools, and destroy key."""
        if self._aborted or not self._sealed or self._finalized or self._aead is None:
            raise TransformIntegrityError()
        if self._stage_file is None or self._canon_counter <= 0:
            raise TransformIntegrityError()
        aead = self._aead
        redacted_file: SpoolFile | None = None
        compressed_file: SpoolFile | None = None
        try:
            if self._fault_hook is not None:
                self._fault_hook("after_validation_before_finalize", {"records": self._canon_counter})
            expected_stage_bytes = self._canon_counter * CIPHERTEXT_RECORD_BYTES
            if os.fstat(self._stage_file.fd).st_size != expected_stage_bytes:
                raise TransformIntegrityError()
            # Reserve simultaneous redacted + worst-case zlib compressed growth BEFORE creating outputs.
            worst_plain = self._canon_counter * PAYLOAD_BYTES
            # zlib stored blocks worst-case overhead is ~5 bytes per 16 KiB + 16 header/trailer.
            worst_compressed = worst_plain + (worst_plain // 16384 + 2) * 16 + 64
            self._ledger.reserve_extra(self._finalize_token, worst_plain + worst_compressed)

            redacted_file = self._ledger.create_file("redacted", self._owner_tag, self._attempt_id)
            compressed_file = self._ledger.create_file("compressed", self._owner_tag, self._attempt_id)
            # Transfer finalize headroom directly onto the two output files so write_reserved stays exact.
            self._ledger.release_extra(self._finalize_token)
            self._ledger.reserve(redacted_file, worst_plain)
            self._ledger.reserve(compressed_file, worst_compressed)

            os.lseek(self._stage_file.fd, 0, os.SEEK_SET)
            hasher = hashlib.sha256()
            compressor = zlib.compressobj(level=1)
            canonical_bytes = 0
            compressed_bytes = 0
            expected_counter = 0
            saw_final = False

            while True:
                ct = read_exact(self._stage_file.fd, CIPHERTEXT_RECORD_BYTES)
                if not ct:
                    break
                if saw_final:
                    raise TransformIntegrityError()
                if len(ct) != CIPHERTEXT_RECORD_BYTES:
                    raise TransformIntegrityError()
                if self._fault_hook is not None:
                    self._fault_hook("finalize_frame", {"frame_index": expected_counter})
                if self._check_active is not None:
                    self._check_active()
                aad = _canonical_aad(self._staging_id, self._receiver_generation, expected_counter)
                flag, pt = self._decrypt_record(aead, ct, expected_counter, aad)
                if flag == FLAG_DATA:
                    if len(pt) != PAYLOAD_BYTES:
                        raise TransformIntegrityError()
                elif flag == FLAG_FINAL:
                    saw_final = True
                else:
                    raise TransformIntegrityError()
                if pt:
                    self._ledger.write_reserved(redacted_file, pt)
                    hasher.update(pt)
                    canonical_bytes += len(pt)
                    zchunk = compressor.compress(pt)
                    if zchunk:
                        self._ledger.write_reserved(compressed_file, zchunk)
                        compressed_bytes += len(zchunk)
                expected_counter += 1

            if not saw_final or expected_counter != self._canon_counter:
                raise TransformIntegrityError()
            tail = compressor.flush()
            if tail:
                self._ledger.write_reserved(compressed_file, tail)
                compressed_bytes += len(tail)
            # Shrink excess worst-case reservations on the output files to exact written sizes.
            redacted_file.reserved = redacted_file.written
            compressed_file.reserved = compressed_file.written

            # Destroy key and unlink ciphertext immediately BEFORE returning for sole-writer commit.
            self._finalized = True
            self._destroy_crypto_and_ciphertext()
            return FinalizedContent(
                redacted_hash=hasher.hexdigest(),
                canonical_bytes=canonical_bytes,
                compressed_bytes=compressed_bytes,
                redacted_file=redacted_file,
                compressed_file=compressed_file,
            )
        except (CapacityRefused, TransformIntegrityError, CaptureCancelledError):
            self._cleanup_outputs(redacted_file, compressed_file)
            self.abort()
            raise
        except Exception:  # noqa: BLE001 - mask internal finalize details behind generic integrity error
            self._cleanup_outputs(redacted_file, compressed_file)
            self.abort()
            raise TransformIntegrityError() from None
        except BaseException:
            self._cleanup_outputs(redacted_file, compressed_file)
            self.abort()
            raise

    def _cleanup_outputs(
        self,
        redacted_file: SpoolFile | None,
        compressed_file: SpoolFile | None,
    ) -> None:
        self._ledger.release_extra(self._finalize_token)
        if redacted_file is not None:
            self._ledger.purge_file(redacted_file)
        if compressed_file is not None:
            self._ledger.purge_file(compressed_file)

    def _destroy_crypto_and_ciphertext(self) -> None:
        self._ledger.release_extra(self._finalize_token)
        # Disable finalize first, close descriptors, overwrite key buffer, drop AEAD, then unlink.
        self._sealed = False
        if self._stage_file is not None:
            self._ledger.close_fd(self._stage_file)
        if self._tx_file is not None:
            self._ledger.close_fd(self._tx_file)
        self._key_buf[:] = b"\x00" * len(self._key_buf)
        self._canon_buf[:] = b"\x00" * len(self._canon_buf)
        self._canon_buf.clear()
        self._clear_tx_buffer()
        self._aead = None
        if self._stage_file is not None:
            self._ledger.purge_file(self._stage_file)
            self._stage_file = None
        if self._tx_file is not None:
            self._ledger.purge_file(self._tx_file)
            self._tx_file = None

    def abort(self) -> None:
        """Idempotently disable finalize, wipe key buffer, drop AEAD, and unlink ciphertext."""
        self._aborted = True
        self._destroy_crypto_and_ciphertext()

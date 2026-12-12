"""Iterative bounded streaming RFC 8259 JSON parser for two-pass canonical v2 transform."""

from __future__ import annotations

import codecs
import hashlib
import heapq
import json
import math
import os
import re
import struct
from collections.abc import Iterator
from dataclasses import dataclass

from .encrypted_stage import (
    EncryptedCanonicalStage,
    ScalarTx,
    TransformIntegrityError,
)
from .lexical import (
    REDACTED_SECRET,
    LexicalDecision,
    LexicalSuppressor,
    SensitiveNameMatcher,
)
from .metadata import (
    EMBEDDED_JSON_STEP,
    MetadataTapeVerifier,
    MetadataTapeWriter,
    NodeKind,
    RecordKind,
    ScalarDecisionCode,
    StructuralReason,
    TapeCheckpoint,
    pack_record,
)
from .spool import SpoolFile, SpoolLedger, pread_exact

REPRESENTATION_VERSION = 2
_MARKER_JSON = f'"{REDACTED_SECRET}"'.encode()
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")
_JSON_WS = frozenset(" \t\r\n")
_DIGITS = frozenset("0123456789")
_PLAIN_STR_RE = re.compile(r'[^"\\\x00-\x1f]{1,4096}')
_SIMPLE_ESCAPES = {
    '"': '"',
    "\\": "\\",
    "/": "/",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
}
_LITERALS: dict[str, tuple[NodeKind, bytes, str]] = {
    "t": (NodeKind.BOOL, b"true", "true"),
    "f": (NodeKind.BOOL, b"false", "false"),
    "n": (NodeKind.NULL, b"null", "null"),
}

_MAX_IN_MEMORY_FRAMES = 64
_MAX_IN_MEMORY_KEYS_PER_OBJ = 1024
_KEY_DIGEST_SIZE = 16
_FRAME_STRUCT = struct.Struct("!BBQQqQIIQQQ")
_FRAME_BYTES = _FRAME_STRUCT.size

_OBJ_KIND = 1
_ARR_KIND = 2

_OBJ_FIRST_OR_END = 1
_OBJ_KEY = 2
_OBJ_COLON = 3
_OBJ_VALUE = 4
_OBJ_COMMA_OR_END = 5
_ARR_FIRST_OR_END = 6
_ARR_VALUE = 7
_ARR_COMMA_OR_END = 8

_STR_KEY = 1
_STR_VAL = 2

_EMB_LEAD_WS = 0
_EMB_NONE = 1
_EMB_ACTIVE = 2
_EMB_FAILED = 3


class ContentInvalidError(ValueError):
    """Input violates declared encoding, structure, finiteness, or duplicate-key rules."""

    def __init__(self, detail: str = "content_invalid") -> None:
        super().__init__(detail)


def normalize_media_type(media_type: str | None) -> str:
    return (media_type or "").partition(";")[0].strip().lower()


def is_supported_media_type(media_type: str) -> bool:
    return (
        media_type == "application/json"
        or media_type.endswith("+json")
        or media_type == "text/plain"
        or media_type == "application/x-www-form-urlencoded"
    )


def _iter_digest_run(stage: EncryptedCanonicalStage, tx: ScalarTx) -> Iterator[bytes]:
    buf = bytearray()
    for chunk in stage.iter_tx_chunks(tx):
        buf.extend(chunk)
        full = (len(buf) // _KEY_DIGEST_SIZE) * _KEY_DIGEST_SIZE
        for off in range(0, full, _KEY_DIGEST_SIZE):
            yield bytes(buf[off : off + _KEY_DIGEST_SIZE])
        if full:
            del buf[:full]
    if buf:
        raise TransformIntegrityError()


class _EphemeralKeySet:
    """Per-object duplicate-key detector using an ephemeral per-attempt keyed MAC."""

    __slots__ = ("_key", "_overflow_runs", "_seen", "_stage")

    def __init__(self, attempt_key: bytes, stage: EncryptedCanonicalStage | None) -> None:
        self._key = attempt_key
        self._seen: set[bytes] = set()
        self._overflow_runs: list[ScalarTx] = []
        self._stage = stage

    def new_hasher(self) -> hashlib.blake2b:
        return hashlib.blake2b(key=self._key, digest_size=_KEY_DIGEST_SIZE)

    def add(self, digest: bytes) -> None:
        if digest in self._seen:
            raise ContentInvalidError("duplicate object key")
        self._seen.add(digest)
        if len(self._seen) >= _MAX_IN_MEMORY_KEYS_PER_OBJ and self._stage is not None:
            tx = self._stage.begin_scalar()
            for item in sorted(self._seen):
                self._stage.append_decoded(tx, item)
            self._seen.clear()
            self._overflow_runs.append(tx)

    def discard_runs(self) -> None:
        self._seen.clear()
        if self._stage is not None:
            for tx in self._overflow_runs:
                self._stage.discard_tx(tx)
        self._overflow_runs.clear()

    def check_and_clear(self) -> None:
        if not self._overflow_runs:
            self._seen.clear()
            return
        assert self._stage is not None
        runs: list[Iterator[bytes]] = [iter(sorted(self._seen))]
        self._seen.clear()
        for tx in self._overflow_runs:
            runs.append(_iter_digest_run(self._stage, tx))
        try:
            prev: bytes | None = None
            for digest in heapq.merge(*runs):
                if digest == prev:
                    raise ContentInvalidError("duplicate object key")
                prev = digest
        finally:
            for tx in self._overflow_runs:
                self._stage.discard_tx(tx)
            self._overflow_runs.clear()


@dataclass(slots=True)
class _ContainerFrame:
    kind: int
    expect: int
    path_id: int
    parent_path_id: int
    step: int
    ordinal: int
    flags: int
    deferred_val_ord: int
    deferred_val_path: int
    elem0_path: int
    elem1_path: int
    parent_target: ScalarTx | None = None
    tx_value: ScalarTx | None = None
    tx_rest: ScalarTx | None = None
    tx_elem0: ScalarTx | None = None
    tx_elem1: ScalarTx | None = None
    key_set: _EphemeralKeySet | None = None


_F_SUPPRESSED = 1 << 0
_F_CUR_NAME = 1 << 1
_F_CUR_KEY = 1 << 2
_F_CUR_VALUE = 1 << 3
_F_CUR_KEY_SENS = 1 << 4
_F_NAMED_SECRET = 1 << 5
_F_FIRST_SENS_STR = 1 << 6
_F_FIRST_CLI_OPT = 1 << 7
_F_FIRST_CLI_INLINE = 1 << 8
_F_HIDE_NEXT = 1 << 9
_F_DEFERRED_VAL = 1 << 10
_F_ELEM1_CLI_INLINE = 1 << 11


class _SafeFrameStack:
    """Spill-backed safe structural stack: keeps <=64 frames in RAM, spills older frames to 0600 file."""

    def __init__(self, ledger: SpoolLedger, owner_tag: tuple[str, str], attempt_id: str) -> None:
        self._ledger = ledger
        self._owner_tag = owner_tag
        self._attempt_id = attempt_id
        self._frames: list[_ContainerFrame] = []
        self._spill_file: SpoolFile | None = None
        self._spilled_count = 0
        self._side_key_sets: dict[int, _EphemeralKeySet] = {}
        self._side_txs: dict[int, tuple[ScalarTx | None, ScalarTx | None, ScalarTx | None, ScalarTx | None, ScalarTx | None]] = {}

    @property
    def depth(self) -> int:
        return self._spilled_count + len(self._frames)

    def top(self) -> _ContainerFrame | None:
        if not self._frames and self._spilled_count > 0:
            self._unspill_top()
        return self._frames[-1] if self._frames else None

    def push(self, frame: _ContainerFrame) -> None:
        if len(self._frames) >= _MAX_IN_MEMORY_FRAMES:
            self._spill_bottom()
        self._frames.append(frame)

    def pop(self) -> _ContainerFrame:
        if not self._frames:
            if self._spilled_count == 0:
                raise IndexError("empty structural stack")
            self._unspill_top()
        return self._frames.pop()

    def _spill_bottom(self) -> None:
        bottom = self._frames.pop(0)
        slot = self._spilled_count
        if self._spill_file is None:
            self._spill_file = self._ledger.create_file("stack", self._owner_tag, self._attempt_id)
        packed = _FRAME_STRUCT.pack(
            bottom.kind,
            bottom.expect,
            bottom.path_id,
            bottom.parent_path_id,
            bottom.step,
            bottom.ordinal,
            bottom.flags,
            0 if bottom.deferred_val_ord < 0 else bottom.deferred_val_ord + 1,
            bottom.deferred_val_path,
            bottom.elem0_path,
            bottom.elem1_path,
        )
        os.lseek(self._spill_file.fd, slot * _FRAME_BYTES, os.SEEK_SET)
        self._ledger.write_reserved(self._spill_file, packed)
        if bottom.key_set is not None:
            self._side_key_sets[slot] = bottom.key_set
        txs = (bottom.parent_target, bottom.tx_value, bottom.tx_rest, bottom.tx_elem0, bottom.tx_elem1)
        if any(x is not None for x in txs):
            self._side_txs[slot] = txs
        self._spilled_count += 1

    def _unspill_top(self) -> None:
        assert self._spill_file is not None and self._spilled_count > 0
        self._spilled_count -= 1
        slot = self._spilled_count
        raw = pread_exact(self._spill_file.fd, _FRAME_BYTES, slot * _FRAME_BYTES)
        if len(raw) != _FRAME_BYTES:
            raise TransformIntegrityError()
        (
            kind,
            expect,
            path_id,
            parent_path_id,
            step,
            ordinal,
            flags,
            def_val_enc,
            def_val_path,
            elem0_path,
            elem1_path,
        ) = _FRAME_STRUCT.unpack(raw)
        txs = self._side_txs.pop(slot, (None, None, None, None, None))
        ks = self._side_key_sets.pop(slot, None)
        self._frames.append(
            _ContainerFrame(
                kind=kind,
                expect=expect,
                path_id=path_id,
                parent_path_id=parent_path_id,
                step=step,
                ordinal=ordinal,
                flags=flags,
                deferred_val_ord=def_val_enc - 1,
                deferred_val_path=def_val_path,
                elem0_path=elem0_path,
                elem1_path=elem1_path,
                parent_target=txs[0],
                tx_value=txs[1],
                tx_rest=txs[2],
                tx_elem0=txs[3],
                tx_elem1=txs[4],
                key_set=ks,
            )
        )
        os.ftruncate(self._spill_file.fd, slot * _FRAME_BYTES)
        self._spill_file.written = slot * _FRAME_BYTES
        self._spill_file.reserved = slot * _FRAME_BYTES

    def cleanup(self, stage: EncryptedCanonicalStage | None = None) -> None:
        if stage is not None:
            for frame in self._frames:
                for tx in (frame.tx_value, frame.tx_rest, frame.tx_elem0, frame.tx_elem1):
                    if tx is not None:
                        stage.discard_tx(tx)
                if frame.key_set is not None:
                    frame.key_set.discard_runs()
            for txs in self._side_txs.values():
                for tx in txs[1:]:
                    if tx is not None:
                        stage.discard_tx(tx)
            for ks in self._side_key_sets.values():
                ks.discard_runs()
        self._frames.clear()
        self._side_key_sets.clear()
        self._side_txs.clear()
        self._spilled_count = 0
        if self._spill_file is not None:
            self._ledger.purge_file(self._spill_file)
            self._spill_file = None


class _ExactLabelTracker:
    """Fixed-state exact matcher for ``'name'``, ``'key'``, and ``'value'``."""

    __slots__ = ("_buf", "_overflow")

    def __init__(self) -> None:
        self._buf = ""
        self._overflow = False

    def reset(self) -> None:
        self._buf = ""
        self._overflow = False

    def feed(self, text: str) -> None:
        if self._overflow:
            return
        if len(self._buf) + len(text) > 5:
            self._overflow = True
            self._buf = ""
            return
        self._buf += text

    def match(self) -> tuple[bool, bool, bool]:
        if self._overflow:
            return (False, False, False)
        return (self._buf == "name", self._buf == "key", self._buf == "value")


class _CliOptionTracker:
    """Fixed-state streaming detector for sensitive CLI options ``-opt`` / ``--opt=val``."""

    __slots__ = ("_is_dash", "_matcher", "_saw_eq", "_started")

    def __init__(self) -> None:
        self._started = False
        self._is_dash = False
        self._saw_eq = False
        self._matcher = SensitiveNameMatcher()

    def reset(self) -> None:
        self._started = False
        self._is_dash = False
        self._saw_eq = False
        self._matcher.reset()

    def feed(self, text: str) -> None:
        if not text:
            return
        if not self._started:
            self._started = True
            self._is_dash = text[0] == "-"
            if not self._is_dash:
                return
        if not self._is_dash or self._saw_eq:
            return
        eq = text.find("=")
        if eq >= 0:
            self._matcher.feed(text[:eq])
            self._saw_eq = True
        else:
            self._matcher.feed(text)

    def finish(self) -> tuple[bool, bool]:
        if not self._is_dash:
            return (False, False)
        sens = self._matcher.finish()
        return (sens, sens and self._saw_eq)


class _PathAllocator:
    """Monotonic ordinal path-id allocator shared across nested embedded JSON parsers."""

    __slots__ = ("next_id",)

    def __init__(self) -> None:
        self.next_id = 1

    def alloc(self) -> int:
        pid = self.next_id
        self.next_id += 1
        return pid


class _EmbeddedJsonSpeculator:
    """Shared speculative embedded-JSON parser lifecycle for JSON strings, text, and form scalars."""

    __slots__ = (
        "_attempt_id",
        "_attempt_key",
        "_cp",
        "_embed_depth",
        "_ledger",
        "_owner_tag",
        "_parent_path",
        "_parser",
        "_path_alloc",
        "_path_id",
        "_saved_path_id",
        "_stage",
        "_step",
        "_tape",
        "_tx",
        "state",
    )

    def __init__(
        self,
        *,
        ledger: SpoolLedger,
        owner_tag: tuple[str, str],
        attempt_id: str,
        attempt_key: bytes,
        tape: MetadataTapeWriter | MetadataTapeVerifier,
        path_alloc: _PathAllocator,
        stage: EncryptedCanonicalStage | None,
        embed_depth: int = 0,
    ) -> None:
        self._ledger = ledger
        self._owner_tag = owner_tag
        self._attempt_id = attempt_id
        self._attempt_key = attempt_key
        self._tape = tape
        self._path_alloc = path_alloc
        self._stage = stage
        self._embed_depth = embed_depth
        self.state = _EMB_NONE
        self._path_id = 0
        self._parent_path = 0
        self._step = 0
        self._parser: _StreamingJsonParser | None = None
        self._tx: ScalarTx | None = None
        self._cp: TapeCheckpoint | None = None
        self._saved_path_id = 0

    def arm(self, path_id: int, parent_path: int, step: int, *, enabled: bool = True) -> None:
        self.state = _EMB_LEAD_WS if enabled else _EMB_NONE
        self._path_id = path_id
        self._parent_path = parent_path
        self._step = step
        self._parser = None
        self._tx = None
        self._cp = None
        self._saved_path_id = 0

    def abort(self) -> None:
        if self._parser is not None:
            self._parser.cleanup()
            self._parser = None
        if self._tx is not None and self._stage is not None:
            self._stage.discard_tx(self._tx)
            self._tx = None
        if isinstance(self._tape, MetadataTapeWriter):
            if self._cp is not None:
                self._tape.rollback(self._cp)
                self._cp = None
        elif self.state == _EMB_ACTIVE:
            self._tape.rollback_speculative()
        self._path_alloc.next_id = self._saved_path_id
        self.state = _EMB_FAILED

    def feed_text(self, text: str) -> None:
        st = self.state
        if st in (_EMB_NONE, _EMB_FAILED) or not text:
            return
        if st == _EMB_LEAD_WS:
            idx = 0
            n = len(text)
            while idx < n and text[idx].isspace():
                idx += 1
            if idx == n:
                return
            if text[idx] not in ("{", "["):
                self.state = _EMB_NONE
                return
            self._saved_path_id = self._path_alloc.next_id
            if isinstance(self._tape, MetadataTapeWriter):
                self._cp = self._tape.checkpoint()
            else:
                self._tape.begin_speculative()
            if self._stage is not None:
                self._tx = self._stage.begin_scalar()
            self._parser = _StreamingJsonParser(
                ledger=self._ledger,
                owner_tag=self._owner_tag,
                attempt_id=self._attempt_id,
                attempt_key=self._attempt_key,
                tape=self._tape,
                path_alloc=self._path_alloc,
                stage=self._stage,
                root_parent_path=self._path_id,
                root_step=EMBEDDED_JSON_STEP,
                root_target=self._tx,
                embed_depth=self._embed_depth + 1,
            )
            self.state = _EMB_ACTIVE
            text = text[idx:]
        assert self._parser is not None
        try:
            self._parser.feed_text(text)
        except ContentInvalidError:
            self.abort()

    def try_commit(self, scalar_tx: ScalarTx | None, target: ScalarTx | None) -> bool:
        """Attempt to commit valid embedded JSON; return True if committed, False to fall back."""
        if self.state != _EMB_ACTIVE:
            if self.state == _EMB_FAILED:
                self._tape.emit(RecordKind.EMBEDDED_JSON, 0, self._path_id, self._parent_path, self._step)
            return False
        assert self._parser is not None
        try:
            self._parser.finish_text()
        except ContentInvalidError:
            self.abort()
            self._tape.emit(RecordKind.EMBEDDED_JSON, 0, self._path_id, self._parent_path, self._step)
            return False
        self._parser.cleanup()
        self._parser = None
        if isinstance(self._tape, MetadataTapeWriter):
            self._tape.emit(RecordKind.EMBEDDED_JSON, 1, self._path_id, self._parent_path, self._step)
            self._cp = None
        else:
            self._tape.commit_speculative(
                pack_record(RecordKind.EMBEDDED_JSON, 1, self._path_id, self._parent_path, self._step)
            )
        if self._stage is not None:
            if scalar_tx is not None:
                self._stage.discard_tx(scalar_tx)
            assert self._tx is not None
            self._stage.commit_safe(self._tx, json_escape=True, target=target)
            self._tx = None
        return True

    def cleanup(self) -> None:
        if self._parser is not None:
            self._parser.cleanup()
            self._parser = None
        if self._tx is not None and self._stage is not None:
            self._stage.discard_tx(self._tx)
            self._tx = None


class _StreamingJsonParser:
    """Iterative chunk-invariant RFC 8259 JSON parser driving pass 1 or pass 2."""

    def __init__(
        self,
        *,
        ledger: SpoolLedger,
        owner_tag: tuple[str, str],
        attempt_id: str,
        attempt_key: bytes,
        tape: MetadataTapeWriter | MetadataTapeVerifier,
        path_alloc: _PathAllocator,
        stage: EncryptedCanonicalStage | None,
        root_parent_path: int = 0,
        root_step: int = 0,
        root_target: ScalarTx | None = None,
        root_suppressed: bool = False,
        embed_depth: int = 0,
    ) -> None:
        self._attempt_key = attempt_key
        self._tape = tape
        self._path_alloc = path_alloc
        self._stage = stage
        self._root_parent_path = root_parent_path
        self._root_step = root_step
        self._root_suppressed = root_suppressed

        self._stack = _SafeFrameStack(ledger, owner_tag, attempt_id)
        self._target: ScalarTx | None = root_target
        self._started = False
        self._done = False
        self._utf8 = codecs.getincrementaldecoder("utf-8")("strict")

        self._tok_mode = 0  # 0=none, 1=string, 2=number, 3=literal
        self._lit_target = ""
        self._lit_pos = 0

        self._num_state = 0
        self._num_is_float = False
        self._num_buf = bytearray()
        self._num_suppressed = False

        self._str_role = 0
        self._str_suppressed = False
        self._str_path_id = 0
        self._str_parent_path = 0
        self._str_step = 0
        self._str_esc = 0
        self._str_uval = 0
        self._str_high_surrogate = 0

        self._str_lex = LexicalSuppressor()
        self._str_key_sens = SensitiveNameMatcher()
        self._str_key_exact = _ExactLabelTracker()
        self._str_key_hasher: hashlib.blake2b | None = None
        self._str_label_sens = SensitiveNameMatcher()
        self._str_first_sens = SensitiveNameMatcher()
        self._str_cli = _CliOptionTracker()
        self._str_tx: ScalarTx | None = None
        self._emb = _EmbeddedJsonSpeculator(
            ledger=ledger,
            owner_tag=owner_tag,
            attempt_id=attempt_id,
            attempt_key=attempt_key,
            tape=tape,
            path_alloc=path_alloc,
            stage=stage,
            embed_depth=embed_depth,
        )

    def _emit_out(self, data: bytes) -> None:
        if self._stage is None or not data:
            return
        if self._target is None:
            self._stage.append(data)
        else:
            self._stage.append_decoded(self._target, data)

    def _finish_tx(self, tx: ScalarTx | None, *, suppress: bool, json_escape: bool = False) -> None:
        if self._stage is None or tx is None:
            return
        if suppress:
            self._stage.commit_marker(tx, target=self._target)
        else:
            self._stage.commit_safe(tx, json_escape=json_escape, target=self._target)

    def _next_value_location(self, *, is_string: bool) -> tuple[int, int, int, bool]:
        """Return ``(path_id, parent_path_id, step, is_suppressed)`` for the next JSON value."""
        top = self._stack.top()
        if top is None:
            return self._path_alloc.alloc(), self._root_parent_path, self._root_step, self._root_suppressed
        step = top.ordinal
        pid = self._path_alloc.alloc()
        if top.kind == _OBJ_KIND:
            sup = bool(top.flags & (_F_SUPPRESSED | _F_CUR_KEY_SENS))
            if not sup and (top.flags & _F_CUR_VALUE):
                if top.flags & _F_NAMED_SECRET:
                    sup = True
                    self._tape.emit(RecordKind.REDACT_NODE, StructuralReason.NAMED_VALUE, pid, top.path_id, step)
                else:
                    top.flags |= _F_DEFERRED_VAL
                    top.deferred_val_ord = step
                    top.deferred_val_path = pid
                    if self._stage is not None:
                        top.tx_value = self._stage.begin_scalar()
                        self._target = top.tx_value
            return pid, top.path_id, step, sup
        sup = bool(top.flags & _F_SUPPRESSED)
        if not sup:
            if step == 0:
                top.elem0_path = pid
                if is_string and self._stage is not None:
                    top.tx_elem0 = self._stage.begin_scalar()
                    self._target = top.tx_elem0
            elif step == 1:
                top.elem1_path = pid
                if top.flags & _F_HIDE_NEXT:
                    sup = True
                elif (top.flags & _F_FIRST_SENS_STR) and self._stage is not None:
                    top.tx_elem1 = self._stage.begin_scalar()
                    self._target = top.tx_elem1
            elif top.flags & _F_HIDE_NEXT:
                sup = True
                self._tape.emit(RecordKind.REDACT_NODE, StructuralReason.CLI_NEXT, pid, top.path_id, step)
        return pid, top.path_id, step, sup

    def _begin_value_token(self, ch: str) -> None:
        top = self._stack.top()
        if top is None:
            if self._started:
                raise ContentInvalidError("trailing token")
            self._started = True
        elif top.kind == _OBJ_KIND:
            if top.expect != _OBJ_VALUE:
                raise ContentInvalidError("unexpected object value")
        elif top.expect not in (_ARR_FIRST_OR_END, _ARR_VALUE):
            raise ContentInvalidError("unexpected array value")

        if ch not in ('{', '[', '"', '-', 't', 'f', 'n') and ch not in _DIGITS:
            raise ContentInvalidError("invalid JSON token")

        pid, parent_pid, step, sup = self._next_value_location(is_string=(ch == '"'))
        defer_elem1_marker = (
            top is not None
            and top.kind == _ARR_KIND
            and top.ordinal == 1
            and bool(top.flags & _F_FIRST_SENS_STR)
            and bool(top.flags & _F_HIDE_NEXT)
        )
        emit_sup_marker = sup and not defer_elem1_marker and (
            (top is not None and not (top.flags & _F_SUPPRESSED))
            or (top is None and self._root_suppressed)
        )

        if ch in ("{", "["):
            is_obj = ch == "{"
            if not sup:
                self._tape.emit(RecordKind.NODE, NodeKind.OBJECT if is_obj else NodeKind.ARRAY, pid, parent_pid, step)
                self._emit_out(b'["o",[' if is_obj else b'["a",[')
            elif emit_sup_marker:
                self._emit_out(_MARKER_JSON)
            self._stack.push(
                _ContainerFrame(
                    kind=_OBJ_KIND if is_obj else _ARR_KIND,
                    expect=_OBJ_FIRST_OR_END if is_obj else _ARR_FIRST_OR_END,
                    path_id=pid,
                    parent_path_id=parent_pid,
                    step=step,
                    ordinal=0,
                    flags=_F_SUPPRESSED if sup else 0,
                    deferred_val_ord=-1,
                    deferred_val_path=0,
                    elem0_path=0,
                    elem1_path=0,
                    parent_target=self._target,
                    key_set=_EphemeralKeySet(self._attempt_key, self._stage) if is_obj else None,
                )
            )
            return

        if ch == '"':
            if not sup:
                self._tape.emit(RecordKind.NODE, NodeKind.STRING, pid, parent_pid, step)
            elif emit_sup_marker:
                self._emit_out(_MARKER_JSON)
            self._start_string(_STR_VAL, pid, parent_pid, step, sup)
            return

        if ch == "-" or ch in _DIGITS:
            if not sup:
                self._tape.emit(RecordKind.NODE, NodeKind.NUMBER, pid, parent_pid, step)
            elif emit_sup_marker:
                self._emit_out(_MARKER_JSON)
            self._tok_mode = 2
            self._num_suppressed = sup
            self._num_is_float = False
            self._num_buf.clear()
            self._num_buf.append(ord(ch))
            self._num_state = 1 if ch == "-" else (2 if ch == "0" else 3)
            return

        kind, out_bytes, target = _LITERALS[ch]
        if not sup:
            self._tape.emit(RecordKind.NODE, kind, pid, parent_pid, step)
            self._emit_out(out_bytes)
        elif emit_sup_marker:
            self._emit_out(_MARKER_JSON)
        self._tok_mode = 3
        self._lit_target = target
        self._lit_pos = 1

    def _finish_value(self, *, was_cli_opt: bool = False, was_cli_inline: bool = False) -> None:
        top = self._stack.top()
        if top is None:
            self._done = True
            return
        if top.kind == _OBJ_KIND:
            if not (top.flags & _F_SUPPRESSED):
                if (top.flags & _F_CUR_VALUE) and (top.flags & _F_DEFERRED_VAL) and top.deferred_val_ord == top.ordinal:
                    if self._stage is not None:
                        top.tx_rest = self._stage.begin_scalar()
                        self._target = top.tx_rest
                else:
                    self._emit_out(b"]")
            top.ordinal += 1
            top.flags &= ~(_F_CUR_NAME | _F_CUR_KEY | _F_CUR_VALUE | _F_CUR_KEY_SENS)
            top.expect = _OBJ_COMMA_OR_END
            return
        step = top.ordinal
        if not (top.flags & _F_SUPPRESSED):
            if step == 0:
                if was_cli_opt:
                    top.flags |= _F_FIRST_CLI_OPT
                if was_cli_inline:
                    top.flags |= _F_FIRST_CLI_INLINE
                if was_cli_opt and not was_cli_inline:
                    top.flags |= _F_HIDE_NEXT
                self._target = top.parent_target
            elif step == 1:
                if not (top.flags & _F_HIDE_NEXT):
                    if was_cli_inline:
                        top.flags |= _F_ELEM1_CLI_INLINE
                    elif was_cli_opt:
                        top.flags |= _F_HIDE_NEXT
                else:
                    top.flags &= ~_F_HIDE_NEXT
                self._target = top.parent_target
            else:
                if top.flags & _F_HIDE_NEXT:
                    top.flags &= ~_F_HIDE_NEXT
                elif was_cli_opt and not was_cli_inline:
                    top.flags |= _F_HIDE_NEXT
        top.ordinal += 1
        top.expect = _ARR_COMMA_OR_END

    def _step_number(self, ch: str) -> bool:
        st = self._num_state
        if st == 1:
            if ch not in _DIGITS:
                raise ContentInvalidError("invalid JSON number")
            self._num_state = 2 if ch == "0" else 3
        elif st in (2, 3):
            if ch == ".":
                self._num_state = 4
                self._num_is_float = True
            elif ch in ("e", "E"):
                self._num_state = 6
                self._num_is_float = True
            elif ch in _DIGITS:
                if st == 2:
                    raise ContentInvalidError("leading zero in JSON number")
            else:
                self._finish_number()
                return False
        elif st == 4:
            if ch not in _DIGITS:
                raise ContentInvalidError("invalid JSON fraction")
            self._num_state = 5
        elif st == 5:
            if ch in ("e", "E"):
                self._num_state = 6
            elif ch not in _DIGITS:
                self._finish_number()
                return False
        elif st == 6:
            if ch in ("+", "-"):
                self._num_state = 7
            elif ch in _DIGITS:
                self._num_state = 8
            else:
                raise ContentInvalidError("invalid JSON exponent")
        elif st == 7:
            if ch not in _DIGITS:
                raise ContentInvalidError("invalid JSON exponent")
            self._num_state = 8
        elif ch not in _DIGITS:
            self._finish_number()
            return False
        if len(self._num_buf) < 4096:
            self._num_buf.append(ord(ch))
        elif self._num_is_float:
            raise ContentInvalidError("non-finite or excessive float representation")
        elif not self._num_suppressed and self._stage is not None:
            self._emit_out(bytes(self._num_buf))
            self._num_buf.clear()
            self._num_buf.append(ord(ch))
        return True

    def _finish_number(self) -> None:
        if self._num_state in (1, 4, 6, 7):
            raise ContentInvalidError("incomplete JSON number")
        self._tok_mode = 0
        raw = bytes(self._num_buf)
        if self._num_is_float:
            # Redaction changes emission, not whether the declared body is valid.
            try:
                val = float(raw)
            except ValueError:
                raise ContentInvalidError("invalid float") from None
            if not math.isfinite(val):
                raise ContentInvalidError("non-finite float")
            if not self._num_suppressed:
                self._emit_out(json.dumps(val, allow_nan=False).encode("ascii"))
        elif not self._num_suppressed:
            self._emit_out(b"0" if raw == b"-0" else raw)
        self._num_buf.clear()
        self._finish_value()

    def _start_string(self, role: int, path_id: int, parent_path: int, step: int, suppressed: bool) -> None:
        self._tok_mode = 1
        self._str_role = role
        self._str_suppressed = suppressed
        self._str_path_id = path_id
        self._str_parent_path = parent_path
        self._str_step = step
        self._str_esc = 0
        self._str_uval = 0
        self._str_high_surrogate = 0
        self._str_lex.reset()
        self._str_tx = None
        if role == _STR_KEY:
            top = self._stack.top()
            assert top is not None and top.key_set is not None
            self._str_key_hasher = top.key_set.new_hasher()
            self._str_key_sens.reset()
            self._str_key_exact.reset()
            self._emb.arm(path_id, parent_path, step, enabled=False)
            if not suppressed and self._stage is not None:
                self._str_tx = self._stage.begin_scalar()
        else:
            self._str_key_hasher = None
            if not suppressed:
                self._str_label_sens.reset()
                self._str_first_sens.reset()
                self._str_cli.reset()
                self._emb.arm(path_id, parent_path, step, enabled=True)
                if self._stage is not None:
                    self._str_tx = self._stage.begin_scalar()
            else:
                self._emb.arm(path_id, parent_path, step, enabled=False)

    def _on_decoded_span(self, span: str) -> None:
        if self._str_role == _STR_KEY:
            utf8 = span.encode()
            assert self._str_key_hasher is not None
            self._str_key_hasher.update(utf8)
            if not self._str_suppressed:
                if self._str_tx is not None and not self._str_key_sens.matched and not self._str_lex.suppressed:
                    assert self._stage is not None
                    self._stage.append_decoded(self._str_tx, utf8)
                self._str_key_exact.feed(span)
                self._str_key_sens.feed(span)
                self._str_lex.feed(span)
            return

        if self._str_suppressed:
            return

        # Stage provisional decoded bytes into encrypted ScalarTx before lexical suppression
        # closes off further writes, guaranteeing encrypted staging never exposes plaintext.
        if self._str_tx is not None and not self._str_lex.suppressed:
            assert self._stage is not None
            self._stage.append_decoded(self._str_tx, span.encode())

        self._str_lex.feed(span)
        top = self._stack.top()
        if top is not None:
            if top.kind == _OBJ_KIND and (top.flags & (_F_CUR_NAME | _F_CUR_KEY)):
                self._str_label_sens.feed(span)
            elif top.kind == _ARR_KIND:
                if top.ordinal == 0:
                    self._str_first_sens.feed(span)
                self._str_cli.feed(span)

        if self._emb.state in (_EMB_LEAD_WS, _EMB_ACTIVE):
            self._emb.feed_text(span)

    def _step_string_char(self, ch: str) -> None:
        esc = self._str_esc
        if esc == 0:
            if self._str_high_surrogate:
                if ch == "\\":
                    self._str_esc = 1
                    return
                raise ContentInvalidError("unpaired UTF-16 high surrogate")
            if ch == '"':
                self._finish_string()
                return
            if ch == "\\":
                self._str_esc = 1
                return
            if ord(ch) < 0x20:
                raise ContentInvalidError("unescaped control character in JSON string")
            self._on_decoded_span(ch)
            return
        if esc == 1:
            if self._str_high_surrogate and ch != "u":
                raise ContentInvalidError("unpaired UTF-16 high surrogate")
            simple = _SIMPLE_ESCAPES.get(ch)
            if simple is not None:
                self._str_esc = 0
                self._on_decoded_span(simple)
                return
            if ch == "u":
                self._str_esc = 2
                self._str_uval = 0
                return
            raise ContentInvalidError("invalid JSON escape")
        if ch not in _HEX_DIGITS:
            raise ContentInvalidError("invalid \\u escape")
        self._str_uval = (self._str_uval << 4) | int(ch, 16)
        if esc < 5:
            self._str_esc = esc + 1
            return
        self._str_esc = 0
        unit = self._str_uval
        if self._str_high_surrogate:
            if not (0xDC00 <= unit <= 0xDFFF):
                raise ContentInvalidError("invalid UTF-16 surrogate pair")
            cp = 0x10000 + ((self._str_high_surrogate - 0xD800) << 10) + (unit - 0xDC00)
            self._str_high_surrogate = 0
            self._on_decoded_span(chr(cp))
            return
        if 0xD800 <= unit <= 0xDBFF:
            self._str_high_surrogate = unit
            return
        if 0xDC00 <= unit <= 0xDFFF:
            raise ContentInvalidError("unpaired UTF-16 low surrogate")
        self._on_decoded_span(chr(unit))

    def _finish_string(self) -> None:
        if self._str_high_surrogate:
            raise ContentInvalidError("unpaired UTF-16 high surrogate")
        self._tok_mode = 0
        if self._str_role == _STR_KEY:
            top = self._stack.top()
            assert top is not None and top.key_set is not None and self._str_key_hasher is not None
            top.key_set.add(self._str_key_hasher.digest())
            self._str_key_hasher = None
            if not self._str_suppressed:
                is_name, is_key, is_value = self._str_key_exact.match()
                key_sens = self._str_key_sens.finish()
                key_lex = self._str_lex.finish()
                if is_name:
                    top.flags |= _F_CUR_NAME
                if is_key:
                    top.flags |= _F_CUR_KEY
                if is_value:
                    top.flags |= _F_CUR_VALUE
                if key_sens:
                    top.flags |= _F_CUR_KEY_SENS
                if top.ordinal > 0:
                    self._emit_out(b",")
                self._emit_out(f"[{top.ordinal},".encode("ascii"))
                if key_sens or key_lex == LexicalDecision.SUPPRESS:
                    self._tape.emit(RecordKind.REDACT_KEY, 0, top.path_id, top.parent_path_id, top.ordinal)
                    if key_sens:
                        self._tape.emit(
                            RecordKind.REDACT_NODE,
                            StructuralReason.SENSITIVE_KEY,
                            top.path_id,
                            top.parent_path_id,
                            top.ordinal,
                        )
                    self._finish_tx(self._str_tx, suppress=True)
                else:
                    self._finish_tx(self._str_tx, suppress=False, json_escape=True)
                self._str_tx = None
                self._emit_out(b",")
            top.expect = _OBJ_COLON
            return

        if self._str_suppressed:
            self._finish_value()
            return

        top = self._stack.top()
        is_cli_opt = is_cli_inline = False
        if top is not None:
            if top.kind == _OBJ_KIND and (top.flags & (_F_CUR_NAME | _F_CUR_KEY)):
                if self._str_label_sens.finish():
                    top.flags |= _F_NAMED_SECRET
            elif top.kind == _ARR_KIND:
                if top.ordinal == 0 and self._str_first_sens.finish():
                    top.flags |= _F_FIRST_SENS_STR
                is_cli_opt, is_cli_inline = self._str_cli.finish()
                if is_cli_inline and (top.ordinal >= 2 or (top.ordinal == 1 and not (top.flags & _F_FIRST_SENS_STR))):
                    if self._emb.state == _EMB_ACTIVE:
                        self._emb.abort()
                    self._tape.emit(
                        RecordKind.REDACT_NODE,
                        StructuralReason.CLI_INLINE,
                        self._str_path_id,
                        self._str_parent_path,
                        self._str_step,
                    )
                    self._finish_tx(self._str_tx, suppress=True)
                    self._str_tx = None
                    self._finish_value(was_cli_opt=is_cli_opt, was_cli_inline=is_cli_inline)
                    return

        if self._emb.try_commit(self._str_tx, self._target):
            self._str_tx = None
            self._finish_value(was_cli_opt=is_cli_opt, was_cli_inline=is_cli_inline)
            return

        decision = self._str_lex.finish()
        self._tape.emit(
            RecordKind.SCALAR,
            ScalarDecisionCode.SUPPRESS if decision == LexicalDecision.SUPPRESS else ScalarDecisionCode.EMIT,
            self._str_path_id,
            self._str_parent_path,
            self._str_step,
        )
        self._finish_tx(self._str_tx, suppress=(decision == LexicalDecision.SUPPRESS), json_escape=True)
        self._str_tx = None
        self._finish_value(was_cli_opt=is_cli_opt, was_cli_inline=is_cli_inline)

    def _close_object(self, frame: _ContainerFrame) -> None:
        if frame.key_set is not None:
            frame.key_set.check_and_clear()
        if not (frame.flags & _F_SUPPRESSED):
            self._target = frame.parent_target
            if frame.flags & _F_DEFERRED_VAL:
                if frame.flags & _F_NAMED_SECRET:
                    self._tape.emit(
                        RecordKind.REDACT_NODE,
                        StructuralReason.NAMED_VALUE,
                        frame.deferred_val_path,
                        frame.path_id,
                        frame.deferred_val_ord,
                    )
                self._finish_tx(frame.tx_value, suppress=bool(frame.flags & _F_NAMED_SECRET))
                self._emit_out(b"]")
                self._finish_tx(frame.tx_rest, suppress=False)
                frame.tx_value = frame.tx_rest = None
            self._emit_out(b"]]")
        self._finish_value()

    def _commit_array_prefix_on_comma(self, frame: _ContainerFrame) -> None:
        if frame.flags & _F_SUPPRESSED:
            return
        if frame.ordinal == 1:
            if not (frame.flags & _F_FIRST_SENS_STR):
                self._finish_tx(frame.tx_elem0, suppress=False)
                frame.tx_elem0 = None
                self._emit_out(b",")
            return
        if frame.ordinal == 2 and (frame.flags & _F_FIRST_SENS_STR):
            cli0 = bool(frame.flags & _F_FIRST_CLI_INLINE)
            if cli0:
                self._tape.emit(RecordKind.REDACT_NODE, StructuralReason.CLI_INLINE, frame.elem0_path, frame.path_id, 0)
            self._finish_tx(frame.tx_elem0, suppress=cli0)
            frame.tx_elem0 = None
            self._emit_out(b",")
            if (frame.flags & _F_FIRST_CLI_OPT) and not cli0:
                self._tape.emit(RecordKind.REDACT_NODE, StructuralReason.CLI_NEXT, frame.elem1_path, frame.path_id, 1)
                self._emit_out(_MARKER_JSON)
            elif frame.flags & _F_ELEM1_CLI_INLINE:
                self._tape.emit(RecordKind.REDACT_NODE, StructuralReason.CLI_INLINE, frame.elem1_path, frame.path_id, 1)
                self._finish_tx(frame.tx_elem1, suppress=True)
                frame.tx_elem1 = None
            else:
                self._finish_tx(frame.tx_elem1, suppress=False)
                frame.tx_elem1 = None
        self._emit_out(b",")

    def _close_array(self, frame: _ContainerFrame) -> None:
        if not (frame.flags & _F_SUPPRESSED):
            self._target = frame.parent_target
            if frame.ordinal == 1:
                cli0 = bool(frame.flags & _F_FIRST_CLI_INLINE)
                if cli0:
                    self._tape.emit(RecordKind.REDACT_NODE, StructuralReason.CLI_INLINE, frame.elem0_path, frame.path_id, 0)
                self._finish_tx(frame.tx_elem0, suppress=cli0)
                frame.tx_elem0 = None
            elif frame.ordinal == 2 and (frame.flags & _F_FIRST_SENS_STR):
                self._finish_tx(frame.tx_elem0, suppress=False)
                frame.tx_elem0 = None
                self._emit_out(b",")
                self._tape.emit(RecordKind.REDACT_NODE, StructuralReason.SENSITIVE_PAIR, frame.elem1_path, frame.path_id, 1)
                if frame.tx_elem1 is not None:
                    self._finish_tx(frame.tx_elem1, suppress=True)
                    frame.tx_elem1 = None
                else:
                    self._emit_out(_MARKER_JSON)
            self._emit_out(b"]]")
        self._finish_value()

    def feed_bytes(self, chunk: bytes) -> None:
        try:
            text = self._utf8.decode(chunk, final=False)
        except UnicodeDecodeError as exc:
            raise ContentInvalidError("invalid UTF-8") from exc
        if text:
            self.feed_text(text)

    def feed_text(self, text: str) -> None:
        pos = 0
        n = len(text)
        while pos < n:
            if self._tok_mode == 1 and self._str_esc == 0 and self._str_high_surrogate == 0:
                m = _PLAIN_STR_RE.match(text, pos)
                if m is not None:
                    self._on_decoded_span(m.group(0))
                    pos = m.end()
                    continue
            self._step_char(text[pos])
            pos += 1

    def _step_char(self, ch: str) -> None:
        mode = self._tok_mode
        if mode == 1:
            self._step_string_char(ch)
            return
        if mode == 2:
            if self._step_number(ch):
                return
        elif mode == 3:
            if ch != self._lit_target[self._lit_pos]:
                raise ContentInvalidError("invalid JSON literal")
            self._lit_pos += 1
            if self._lit_pos == len(self._lit_target):
                self._tok_mode = 0
                self._finish_value()
            return

        if ch in _JSON_WS:
            return
        if self._done:
            raise ContentInvalidError("trailing content after JSON value")

        top = self._stack.top()
        if top is None:
            self._begin_value_token(ch)
            return

        expect = top.expect
        if expect in (_OBJ_FIRST_OR_END, _OBJ_KEY):
            if expect == _OBJ_FIRST_OR_END and ch == "}":
                self._close_object(self._stack.pop())
                return
            if ch == '"':
                self._start_string(_STR_KEY, top.path_id, top.parent_path_id, top.ordinal, bool(top.flags & _F_SUPPRESSED))
                return
            raise ContentInvalidError("expected object key")
        if expect == _OBJ_COLON:
            if ch == ":":
                top.expect = _OBJ_VALUE
                return
            raise ContentInvalidError("expected ':'")
        if expect in (_OBJ_VALUE, _ARR_VALUE):
            self._begin_value_token(ch)
            return
        if expect == _OBJ_COMMA_OR_END:
            if ch == ",":
                top.expect = _OBJ_KEY
                return
            if ch == "}":
                self._close_object(self._stack.pop())
                return
            raise ContentInvalidError("expected ',' or '}'")
        if expect == _ARR_FIRST_OR_END:
            if ch == "]":
                self._close_array(self._stack.pop())
                return
            self._begin_value_token(ch)
            return
        if expect == _ARR_COMMA_OR_END:
            if ch == ",":
                self._commit_array_prefix_on_comma(top)
                top.expect = _ARR_VALUE
                return
            if ch == "]":
                self._close_array(self._stack.pop())
                return
            raise ContentInvalidError("expected ',' or ']'")
        raise ContentInvalidError("invalid parser state")

    def finish_bytes(self) -> None:
        try:
            tail = self._utf8.decode(b"", final=True)
        except UnicodeDecodeError as exc:
            raise ContentInvalidError("truncated UTF-8 sequence") from exc
        if tail:
            self.feed_text(tail)
        self.finish_text()

    def finish_text(self) -> None:
        if self._tok_mode == 2:
            self._finish_number()
        elif self._tok_mode != 0:
            raise ContentInvalidError("incomplete JSON token")
        if not self._done or self._stack.depth != 0:
            raise ContentInvalidError("incomplete JSON document")

    def cleanup(self) -> None:
        self._emb.cleanup()
        if self._stage is not None and self._str_tx is not None:
            self._stage.discard_tx(self._str_tx)
            self._str_tx = None
        self._stack.cleanup(self._stage)

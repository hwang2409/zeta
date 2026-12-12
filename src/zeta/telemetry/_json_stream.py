"""Two-pass bounded streaming canonical v2 transform over an immutable body.

Supports UTF-8 JSON/+json, UTF-8 text/plain, and ASCII
application/x-www-form-urlencoded. Uses iterative parsing with a spill-backed
safe structural stack, one monotonic LexicalSuppressor, closed ordinal metadata,
and private AES-256-GCM staging.
"""

from __future__ import annotations

import codecs
import hashlib
import json
import math
import os
import secrets
import struct
from dataclasses import dataclass
from typing import Literal

from .encrypted_stage import (
    EncryptedCanonicalStage,
    FaultCallback,
    FinalizedContent,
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
    BodyChangedError,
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
_MARKER_JSON = f'"{REDACTED_SECRET}"'.encode("utf-8")
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")
_JSON_WS = frozenset(" \t\r\n")
_DIGITS = frozenset("0123456789")

_MAX_IN_MEMORY_FRAMES = 64
_MAX_IN_MEMORY_KEYS_PER_OBJ = 1024
_KEY_DIGEST_SIZE = 16
_FRAME_STRUCT = struct.Struct("!BBQQqQIIQQQ")
_FRAME_BYTES = _FRAME_STRUCT.size

_OBJ_KIND = 1
_ARR_KIND = 2

# Container expectation states
_OBJ_FIRST_OR_END = 1
_OBJ_KEY = 2
_OBJ_COLON = 3
_OBJ_VALUE = 4
_OBJ_COMMA_OR_END = 5
_ARR_FIRST_OR_END = 6
_ARR_VALUE = 7
_ARR_COMMA_OR_END = 8

# String roles
_STR_KEY = 1
_STR_VAL = 2

# Embedded JSON speculative states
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


class _EphemeralKeySet:
    """Per-object duplicate-key detector using an ephemeral per-attempt keyed MAC.

    Digests are never persisted to metadata or exposed to callers. For large
    objects (>1024 keys), sorted runs spill into an encrypted transaction on
    ``EncryptedCanonicalStage`` or an in-attempt salted spill, bounded in RAM.
    """

    __slots__ = ("_key", "_seen", "_overflow_runs", "_stage")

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
            self._spill_run()

    def _spill_run(self) -> None:
        assert self._stage is not None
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
        all_digests: set[bytes] = set(self._seen)
        self._seen.clear()
        for tx in self._overflow_runs:
            for chunk in self._stage.consume_tx_chunks(tx):
                for off in range(0, len(chunk), _KEY_DIGEST_SIZE):
                    d = chunk[off : off + _KEY_DIGEST_SIZE]
                    if d in all_digests:
                        raise ContentInvalidError("duplicate object key")
                    all_digests.add(d)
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
    # Ephemeral non-spilled pass-2 references (present only while frame is active in memory):
    parent_target: ScalarTx | None = None
    tx_value: ScalarTx | None = None
    tx_rest: ScalarTx | None = None
    tx_elem0: ScalarTx | None = None
    tx_elem1: ScalarTx | None = None
    key_set: _EphemeralKeySet | None = None


# Bitflags inside _ContainerFrame.flags (strictly safe structural booleans):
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
        # Active frames with deferred pass-2 transactions or key_sets stay indexed only by depth.
        self._side_key_sets: dict[int, _EphemeralKeySet] = {}
        self._side_txs: dict[int, tuple[ScalarTx | None, ScalarTx | None, ScalarTx | None, ScalarTx | None, ScalarTx | None]] = {}

    @property
    def depth(self) -> int:
        return self._spilled_count + len(self._frames)

    def top(self) -> _ContainerFrame | None:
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
        if any(x is not None for x in (bottom.parent_target, bottom.tx_value, bottom.tx_rest, bottom.tx_elem0, bottom.tx_elem1)):
            self._side_txs[slot] = (
                bottom.parent_target,
                bottom.tx_value,
                bottom.tx_rest,
                bottom.tx_elem0,
                bottom.tx_elem1,
            )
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
        frame = _ContainerFrame(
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
        os.ftruncate(self._spill_file.fd, slot * _FRAME_BYTES)
        self._spill_file.written = slot * _FRAME_BYTES
        self._spill_file.reserved = slot * _FRAME_BYTES
        self._frames.append(frame)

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

    def feed_char(self, ch: str) -> None:
        if self._overflow:
            return
        if len(self._buf) >= 5:
            self._overflow = True
            self._buf = ""
            return
        self._buf += ch

    def match(self) -> tuple[bool, bool, bool]:
        if self._overflow:
            return False, False, False
        return self._buf == "name", self._buf == "key", self._buf == "value"


class _CliOptionTracker:
    """Fixed-state streaming detector for sensitive CLI options ``-opt`` / ``--opt=val``."""

    __slots__ = ("_started", "_is_dash", "_saw_eq", "_matcher")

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

    def feed_char(self, ch: str) -> None:
        if not self._started:
            self._started = True
            self._is_dash = ch == "-"
            if self._is_dash:
                self._matcher.feed_char(ch)
            return
        if not self._is_dash or self._saw_eq:
            return
        if ch == "=":
            self._saw_eq = True
            return
        self._matcher.feed_char(ch)

    def finish(self) -> tuple[bool, bool]:
        if not self._is_dash:
            return False, False
        sens = self._matcher.finish()
        return sens, sens and self._saw_eq


class _PathAllocator:
    """Shared monotonic ordinal path-id allocator across a pass (supports speculative rollback)."""

    __slots__ = ("next_id",)

    def __init__(self) -> None:
        self.next_id = 1

    def alloc(self) -> int:
        pid = self.next_id
        self.next_id += 1
        return pid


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
        self._ledger = ledger
        self._owner_tag = owner_tag
        self._attempt_id = attempt_id
        self._attempt_key = attempt_key
        self._tape = tape
        self._path_alloc = path_alloc
        self._stage = stage
        self._root_parent_path = root_parent_path
        self._root_step = root_step
        self._root_target = root_target
        self._root_suppressed = root_suppressed
        self._embed_depth = embed_depth

        self._stack = _SafeFrameStack(ledger, owner_tag, attempt_id)
        self._target: ScalarTx | None = root_target
        self._started = False
        self._done = False
        self._utf8 = codecs.getincrementaldecoder("utf-8")("strict")

        # Token lexer state
        self._tok_mode = 0  # 0=none, 1=string, 2=number, 3=literal
        self._lit_target = ""
        self._lit_pos = 0

        # Number lexer state
        self._num_state = 0  # 0=start,1=minus,2=zero,3=int,4=dot,5=frac,6=exp,7=expsign,8=expdig
        self._num_is_float = False
        self._num_is_neg = False
        self._num_buf = bytearray()
        self._num_tx: ScalarTx | None = None
        self._num_suppressed = False

        # String lexer state
        self._str_role = 0
        self._str_suppressed = False
        self._str_path_id = 0
        self._str_parent_path = 0
        self._str_step = 0
        self._str_esc = 0  # 0=normal, 1=backslash, 2..5=\uXXXX
        self._str_uval = 0
        self._str_high_surrogate = 0

        # String analysis helpers (fixed state!)
        self._str_lex = LexicalSuppressor()
        self._str_key_sens = SensitiveNameMatcher()
        self._str_key_exact = _ExactLabelTracker()
        self._str_key_hasher: hashlib.blake2b | None = None
        self._str_label_sens = SensitiveNameMatcher()
        self._str_first_sens = SensitiveNameMatcher()
        self._str_cli = _CliOptionTracker()
        self._str_tx: ScalarTx | None = None

        # Speculative embedded JSON state
        self._emb_state = _EMB_NONE
        self._emb_parser: _StreamingJsonParser | None = None
        self._emb_tx: ScalarTx | None = None
        self._emb_cp: TapeCheckpoint | None = None
        self._emb_saved_path_id = 0

    def _emit_out(self, data: bytes) -> None:
        if self._stage is None or not data:
            return
        if self._target is None:
            self._stage.append(data)
        else:
            self._stage.append_decoded(self._target, data)

    def _is_suppressed_now(self) -> bool:
        top = self._stack.top()
        if top is None:
            return self._root_suppressed
        return bool(top.flags & _F_SUPPRESSED)

    def _next_value_location(self) -> tuple[int, int, int, bool]:
        """Return ``(path_id, parent_path_id, step, is_suppressed)`` for the next JSON value."""
        top = self._stack.top()
        if top is None:
            pid = self._path_alloc.alloc()
            return pid, self._root_parent_path, self._root_step, self._root_suppressed
        if top.kind == _OBJ_KIND:
            step = top.ordinal
            pid = self._path_alloc.alloc()
            sup = bool(top.flags & _F_SUPPRESSED) or bool(top.flags & _F_CUR_KEY_SENS)
            if not sup and (top.flags & _F_CUR_VALUE) and (top.flags & _F_NAMED_SECRET):
                sup = True
                self._tape.emit(
                    RecordKind.REDACT_NODE,
                    StructuralReason.NAMED_VALUE,
                    pid,
                    top.path_id,
                    step,
                )
            elif not sup and (top.flags & _F_CUR_VALUE) and not (top.flags & _F_NAMED_SECRET):
                # Defer "value" emission until '}' in case a later sensitive "name"/"key" arrives.
                top.flags |= _F_DEFERRED_VAL
                top.deferred_val_ord = step
                top.deferred_val_path = pid
                if self._stage is not None:
                    top.tx_value = self._stage.begin_scalar()
                    self._target = top.tx_value
            return pid, top.path_id, step, sup
        # Array element
        step = top.ordinal
        pid = self._path_alloc.alloc()
        sup = bool(top.flags & _F_SUPPRESSED)
        if not sup:
            if step == 0:
                top.elem0_path = pid
                # Defer elem0 in pass 2 only if it might be a CLI inline option vs 2-element pair.
                if self._stage is not None:
                    top.tx_elem0 = self._stage.begin_scalar()
                    self._target = top.tx_elem0
            elif step == 1:
                top.elem1_path = pid
                if top.flags & _F_HIDE_NEXT:
                    # Wait until delimiter after elem1 to distinguish SENSITIVE_PAIR (len==2) vs CLI_NEXT (len>=3).
                    sup = True
                elif top.flags & _F_FIRST_SENS_STR:
                    # Might be a 2-element sensitive pair (suppress elem1 if ']' follows).
                    if self._stage is not None:
                        top.tx_elem1 = self._stage.begin_scalar()
                        self._target = top.tx_elem1
            else:
                if top.flags & _F_HIDE_NEXT:
                    sup = True
                    self._tape.emit(
                        RecordKind.REDACT_NODE,
                        StructuralReason.CLI_NEXT,
                        pid,
                        top.path_id,
                        step,
                    )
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
        else:
            if top.expect not in (_ARR_FIRST_OR_END, _ARR_VALUE):
                raise ContentInvalidError("unexpected array value")

        if ch not in ('{', '[', '"', '-', 't', 'f', 'n') and ch not in _DIGITS:
            raise ContentInvalidError("invalid JSON token")

        pid, parent_pid, step, sup = self._next_value_location()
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

        if ch == "{":
            if not sup:
                self._tape.emit(RecordKind.NODE, NodeKind.OBJECT, pid, parent_pid, step)
                self._emit_out(b'["o",[')
            elif emit_sup_marker:
                self._emit_out(_MARKER_JSON)
            frame = _ContainerFrame(
                kind=_OBJ_KIND,
                expect=_OBJ_FIRST_OR_END,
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
                key_set=_EphemeralKeySet(self._attempt_key, self._stage),
            )
            self._stack.push(frame)
            return

        if ch == "[":
            if not sup:
                self._tape.emit(RecordKind.NODE, NodeKind.ARRAY, pid, parent_pid, step)
                self._emit_out(b'["a",[')
            elif emit_sup_marker:
                self._emit_out(_MARKER_JSON)
            frame = _ContainerFrame(
                kind=_ARR_KIND,
                expect=_ARR_FIRST_OR_END,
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
            )
            self._stack.push(frame)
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
            self._start_number(ch, sup)
            return

        if ch == "t":
            if not sup:
                self._tape.emit(RecordKind.NODE, NodeKind.BOOL, pid, parent_pid, step)
                self._emit_out(b"true")
            elif emit_sup_marker:
                self._emit_out(_MARKER_JSON)
            self._tok_mode = 3
            self._lit_target = "true"
            self._lit_pos = 1
            return

        if ch == "f":
            if not sup:
                self._tape.emit(RecordKind.NODE, NodeKind.BOOL, pid, parent_pid, step)
                self._emit_out(b"false")
            elif emit_sup_marker:
                self._emit_out(_MARKER_JSON)
            self._tok_mode = 3
            self._lit_target = "false"
            self._lit_pos = 1
            return

        if ch == "n":
            if not sup:
                self._tape.emit(RecordKind.NODE, NodeKind.NULL, pid, parent_pid, step)
                self._emit_out(b"null")
            elif emit_sup_marker:
                self._emit_out(_MARKER_JSON)
            self._tok_mode = 3
            self._lit_target = "null"
            self._lit_pos = 1
            return

        raise ContentInvalidError("invalid JSON token")

    def _finish_value(self, *, was_cli_opt: bool = False, was_cli_inline: bool = False) -> None:
        top = self._stack.top()
        if top is None:
            self._done = True
            return
        if top.kind == _OBJ_KIND:
            if not (top.flags & _F_SUPPRESSED):
                if (top.flags & _F_CUR_VALUE) and (top.flags & _F_DEFERRED_VAL) and top.deferred_val_ord == top.ordinal:
                    # Switch target to tx_rest so subsequent members buffer separately until '}'.
                    if self._stage is not None:
                        top.tx_rest = self._stage.begin_scalar()
                        self._target = top.tx_rest
                else:
                    self._emit_out(b"]")
            top.ordinal += 1
            top.flags &= ~(_F_CUR_NAME | _F_CUR_KEY | _F_CUR_VALUE | _F_CUR_KEY_SENS)
            top.expect = _OBJ_COMMA_OR_END
            return
        # Array element completed
        step = top.ordinal
        if not (top.flags & _F_SUPPRESSED):
            if step == 0:
                if was_cli_opt:
                    top.flags |= _F_FIRST_CLI_OPT
                if was_cli_inline:
                    top.flags |= _F_FIRST_CLI_INLINE
                if was_cli_opt and not was_cli_inline:
                    top.flags |= _F_HIDE_NEXT
                # Restore parent_target; elem0 sits in tx_elem0 until ',' or ']'.
                self._target = top.parent_target
            elif step == 1:
                if was_cli_inline and not (top.flags & _F_HIDE_NEXT):
                    top.flags |= _F_ELEM1_CLI_INLINE
                if was_cli_opt and not was_cli_inline and not (top.flags & _F_HIDE_NEXT):
                    top.flags |= _F_HIDE_NEXT
                else:
                    # Clear hide_next from elem0 unless elem1 itself set hide_next.
                    if not (was_cli_opt and not was_cli_inline and not (top.flags & _F_HIDE_NEXT)):
                        top.flags &= ~_F_HIDE_NEXT
                self._target = top.parent_target
            else:
                if top.flags & _F_HIDE_NEXT:
                    top.flags &= ~_F_HIDE_NEXT
                elif was_cli_opt and not was_cli_inline:
                    top.flags |= _F_HIDE_NEXT
        top.ordinal += 1
        top.expect = _ARR_COMMA_OR_END

    def _start_number(self, ch: str, suppressed: bool) -> None:
        self._tok_mode = 2
        self._num_suppressed = suppressed
        self._num_is_float = False
        self._num_is_neg = ch == "-"
        self._num_buf.clear()
        self._num_buf.append(ord(ch))
        if ch == "-":
            self._num_state = 1
        elif ch == "0":
            self._num_state = 2
        else:
            self._num_state = 3

    def _step_number(self, ch: str) -> bool:
        """Consume a number char; return True if ``ch`` belongs to the number, False if delimiter."""
        st = self._num_state
        if st == 1:  # after '-'
            if ch == "0":
                self._num_state = 2
            elif ch in _DIGITS:
                self._num_state = 3
            else:
                raise ContentInvalidError("invalid JSON number")
        elif st == 2:  # after leading '0'
            if ch == ".":
                self._num_state = 4
                self._num_is_float = True
            elif ch in ("e", "E"):
                self._num_state = 6
                self._num_is_float = True
            elif ch in _DIGITS:
                raise ContentInvalidError("leading zero in JSON number")
            else:
                self._finish_number()
                return False
        elif st == 3:  # integer digits
            if ch in _DIGITS:
                pass
            elif ch == ".":
                self._num_state = 4
                self._num_is_float = True
            elif ch in ("e", "E"):
                self._num_state = 6
                self._num_is_float = True
            else:
                self._finish_number()
                return False
        elif st == 4:  # after '.'
            if ch in _DIGITS:
                self._num_state = 5
            else:
                raise ContentInvalidError("invalid JSON fraction")
        elif st == 5:  # fraction digits
            if ch in _DIGITS:
                pass
            elif ch in ("e", "E"):
                self._num_state = 6
            else:
                self._finish_number()
                return False
        elif st == 6:  # after 'e'/'E'
            if ch in ("+", "-"):
                self._num_state = 7
            elif ch in _DIGITS:
                self._num_state = 8
            else:
                raise ContentInvalidError("invalid JSON exponent")
        elif st == 7:  # after exponent sign
            if ch in _DIGITS:
                self._num_state = 8
            else:
                raise ContentInvalidError("invalid JSON exponent")
        elif st == 8:  # exponent digits
            if ch in _DIGITS:
                pass
            else:
                self._finish_number()
                return False
        if not self._num_suppressed:
            if len(self._num_buf) < 4096:
                self._num_buf.append(ord(ch))
            elif self._num_is_float:
                raise ContentInvalidError("non-finite or excessive float representation")
            else:
                # Stream arbitrarily long integer digits directly without unbounded RAM.
                if self._stage is not None:
                    self._emit_out(bytes(self._num_buf))
                    self._num_buf.clear()
                    self._num_buf.append(ord(ch))
        return True

    def _finish_number(self) -> None:
        if self._num_state in (1, 4, 6, 7):
            raise ContentInvalidError("incomplete JSON number")
        self._tok_mode = 0
        if not self._num_suppressed:
            raw = bytes(self._num_buf)
            if self._num_is_float:
                try:
                    val = float(raw.decode("ascii"))
                except ValueError as exc:
                    raise ContentInvalidError("invalid float") from exc
                if not math.isfinite(val):
                    raise ContentInvalidError("non-finite float")
                self._emit_out(json.dumps(val, allow_nan=False).encode("ascii"))
            else:
                if raw == b"-0":
                    raw = b"0"
                self._emit_out(raw)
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
        self._emb_state = _EMB_NONE
        self._emb_parser = None
        self._emb_tx = None
        self._emb_cp = None

        if role == _STR_KEY:
            top = self._stack.top()
            assert top is not None and top.key_set is not None
            self._str_key_hasher = top.key_set.new_hasher()
            self._str_key_sens.reset()
            self._str_key_exact.reset()
            if not suppressed and self._stage is not None:
                self._str_tx = self._stage.begin_scalar()
        else:
            self._str_key_hasher = None
            if not suppressed:
                self._str_label_sens.reset()
                self._str_first_sens.reset()
                self._str_cli.reset()
                self._emb_state = _EMB_LEAD_WS
                if self._stage is not None:
                    self._str_tx = self._stage.begin_scalar()

    def _abort_embedded(self) -> None:
        if self._emb_parser is not None:
            self._emb_parser.cleanup()
            self._emb_parser = None
        if self._emb_tx is not None and self._stage is not None:
            self._stage.discard_tx(self._emb_tx)
            self._emb_tx = None
        if isinstance(self._tape, MetadataTapeWriter):
            if self._emb_cp is not None:
                self._tape.rollback(self._emb_cp)
                self._emb_cp = None
        else:
            if self._emb_state == _EMB_ACTIVE:
                self._tape.rollback_speculative()
        self._path_alloc.next_id = self._emb_saved_path_id
        self._emb_state = _EMB_FAILED

    def _on_decoded_char(self, ch: str) -> None:
        if self._str_role == _STR_KEY:
            utf8 = ch.encode("utf-8")
            assert self._str_key_hasher is not None
            self._str_key_hasher.update(utf8)
            if not self._str_suppressed:
                self._str_key_exact.feed_char(ch)
                self._str_key_sens.feed_char(ch)
                self._str_lex.feed(ch)
                if self._str_tx is not None and not self._str_key_sens.matched and not self._str_lex.suppressed:
                    assert self._stage is not None
                    self._stage.append_decoded(self._str_tx, utf8)
            return

        if self._str_suppressed:
            return

        self._str_lex.feed(ch)
        top = self._stack.top()
        if top is not None:
            if top.kind == _OBJ_KIND and (top.flags & (_F_CUR_NAME | _F_CUR_KEY)):
                self._str_label_sens.feed_char(ch)
            elif top.kind == _ARR_KIND:
                if top.ordinal == 0:
                    self._str_first_sens.feed_char(ch)
                self._str_cli.feed_char(ch)

        utf8 = ch.encode("utf-8")
        if self._emb_state == _EMB_LEAD_WS:
            if ch.isspace():
                pass
            elif ch in ("{", "["):
                self._emb_saved_path_id = self._path_alloc.next_id
                if isinstance(self._tape, MetadataTapeWriter):
                    self._emb_cp = self._tape.checkpoint()
                else:
                    self._tape.begin_speculative()
                if self._stage is not None:
                    self._emb_tx = self._stage.begin_scalar()
                self._emb_parser = _StreamingJsonParser(
                    ledger=self._ledger,
                    owner_tag=self._owner_tag,
                    attempt_id=self._attempt_id,
                    attempt_key=self._attempt_key,
                    tape=self._tape,
                    path_alloc=self._path_alloc,
                    stage=self._stage,
                    root_parent_path=self._str_path_id,
                    root_step=EMBEDDED_JSON_STEP,
                    root_target=self._emb_tx,
                    root_suppressed=False,
                    embed_depth=self._embed_depth + 1,
                )
                self._emb_state = _EMB_ACTIVE
                try:
                    self._emb_parser.feed_text(ch)
                except ContentInvalidError:
                    self._abort_embedded()
            else:
                self._emb_state = _EMB_NONE
        elif self._emb_state == _EMB_ACTIVE:
            assert self._emb_parser is not None
            try:
                self._emb_parser.feed_text(ch)
            except ContentInvalidError:
                self._abort_embedded()

        if self._str_tx is not None and not self._str_lex.suppressed:
            assert self._stage is not None
            self._stage.append_decoded(self._str_tx, utf8)

    def _step_string(self, ch: str) -> None:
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
            self._on_decoded_char(ch)
            return
        if esc == 1:
            if self._str_high_surrogate and ch != "u":
                raise ContentInvalidError("unpaired UTF-16 high surrogate")
            simple = {
                '"': '"',
                "\\": "\\",
                "/": "/",
                "b": "\b",
                "f": "\f",
                "n": "\n",
                "r": "\r",
                "t": "\t",
            }.get(ch)
            if simple is not None:
                self._str_esc = 0
                self._on_decoded_char(simple)
                return
            if ch == "u":
                self._str_esc = 2
                self._str_uval = 0
                return
            raise ContentInvalidError("invalid JSON escape")
        # esc in (2, 3, 4, 5): 4 hex digits of \uXXXX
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
            self._on_decoded_char(chr(cp))
            return
        if 0xD800 <= unit <= 0xDBFF:
            self._str_high_surrogate = unit
            return
        if 0xDC00 <= unit <= 0xDFFF:
            raise ContentInvalidError("unpaired UTF-16 low surrogate")
        self._on_decoded_char(chr(unit))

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
                if key_sens:
                    self._tape.emit(RecordKind.REDACT_KEY, 0, top.path_id, top.parent_path_id, top.ordinal)
                    self._tape.emit(
                        RecordKind.REDACT_NODE,
                        StructuralReason.SENSITIVE_KEY,
                        top.path_id,
                        top.parent_path_id,
                        top.ordinal,
                    )
                    if self._stage is not None and self._str_tx is not None:
                        self._stage.commit_marker(self._str_tx, target=self._target)
                        self._str_tx = None
                elif key_lex == LexicalDecision.SUPPRESS:
                    self._tape.emit(RecordKind.REDACT_KEY, 0, top.path_id, top.parent_path_id, top.ordinal)
                    if self._stage is not None and self._str_tx is not None:
                        self._stage.commit_marker(self._str_tx, target=self._target)
                        self._str_tx = None
                else:
                    if self._stage is not None and self._str_tx is not None:
                        self._stage.commit_safe(self._str_tx, json_escape=True, target=self._target)
                        self._str_tx = None
                self._emit_out(b",")
            top.expect = _OBJ_COLON
            return

        # _STR_VAL
        if self._str_suppressed:
            self._finish_value()
            return

        top = self._stack.top()
        is_cli_opt = False
        is_cli_inline = False
        if top is not None:
            if top.kind == _OBJ_KIND and (top.flags & (_F_CUR_NAME | _F_CUR_KEY)):
                if self._str_label_sens.finish():
                    top.flags |= _F_NAMED_SECRET
            elif top.kind == _ARR_KIND:
                if top.ordinal == 0 and self._str_first_sens.finish():
                    top.flags |= _F_FIRST_SENS_STR
                is_cli_opt, is_cli_inline = self._str_cli.finish()
                # For ordinal >= 2 (or ordinal == 1 when elem0 wasn't sensitive), CLI inline suppresses immediately.
                if is_cli_inline and (top.ordinal >= 2 or (top.ordinal == 1 and not (top.flags & _F_FIRST_SENS_STR))):
                    if self._emb_state == _EMB_ACTIVE:
                        self._abort_embedded()
                    self._tape.emit(
                        RecordKind.REDACT_NODE,
                        StructuralReason.CLI_INLINE,
                        self._str_path_id,
                        self._str_parent_path,
                        self._str_step,
                    )
                    if self._stage is not None and self._str_tx is not None:
                        self._stage.commit_marker(self._str_tx, target=self._target)
                        self._str_tx = None
                    self._finish_value(was_cli_opt=is_cli_opt, was_cli_inline=is_cli_inline)
                    return

        if self._emb_state == _EMB_ACTIVE:
            assert self._emb_parser is not None
            try:
                self._emb_parser.finish_text()
            except ContentInvalidError:
                self._abort_embedded()
            else:
                self._emb_parser.cleanup()
                self._emb_parser = None
                suffix = pack_record(
                    RecordKind.EMBEDDED_JSON,
                    1,
                    self._str_path_id,
                    self._str_parent_path,
                    self._str_step,
                )
                if isinstance(self._tape, MetadataTapeWriter):
                    self._tape.emit(
                        RecordKind.EMBEDDED_JSON,
                        1,
                        self._str_path_id,
                        self._str_parent_path,
                        self._str_step,
                    )
                    self._emb_cp = None
                else:
                    self._tape.commit_speculative(suffix)
                if self._stage is not None:
                    if self._str_tx is not None:
                        self._stage.discard_tx(self._str_tx)
                        self._str_tx = None
                    assert self._emb_tx is not None
                    self._stage.commit_safe(self._emb_tx, json_escape=True, target=self._target)
                    self._emb_tx = None
                self._finish_value(was_cli_opt=is_cli_opt, was_cli_inline=is_cli_inline)
                return

        if self._emb_state == _EMB_FAILED:
            self._tape.emit(
                RecordKind.EMBEDDED_JSON,
                0,
                self._str_path_id,
                self._str_parent_path,
                self._str_step,
            )

        decision = self._str_lex.finish()
        self._tape.emit(
            RecordKind.SCALAR,
            ScalarDecisionCode.SUPPRESS if decision == LexicalDecision.SUPPRESS else ScalarDecisionCode.EMIT,
            self._str_path_id,
            self._str_parent_path,
            self._str_step,
        )
        if self._stage is not None and self._str_tx is not None:
            if decision == LexicalDecision.SUPPRESS:
                self._stage.commit_marker(self._str_tx, target=self._target)
            else:
                self._stage.commit_safe(self._str_tx, json_escape=True, target=self._target)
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
                    if self._stage is not None:
                        assert frame.tx_value is not None
                        self._stage.commit_marker(frame.tx_value, target=self._target)
                        self._emit_out(b"]")
                        if frame.tx_rest is not None:
                            self._stage.commit_safe(frame.tx_rest, json_escape=False, target=self._target)
                else:
                    if self._stage is not None:
                        assert frame.tx_value is not None
                        self._stage.commit_safe(frame.tx_value, json_escape=False, target=self._target)
                        self._emit_out(b"]")
                        if frame.tx_rest is not None:
                            self._stage.commit_safe(frame.tx_rest, json_escape=False, target=self._target)
                frame.tx_value = None
                frame.tx_rest = None
            self._emit_out(b"]]")
        self._finish_value()

    def _commit_array_prefix_on_comma(self, frame: _ContainerFrame) -> None:
        """Called when ',' arrives in an array after elem0 or elem1."""
        if frame.flags & _F_SUPPRESSED:
            return
        if frame.ordinal == 1:
            # Wait: elem0 is still deferred if first_is_cli_inline, because len==2 vs len>=3 is unknown until after elem1.
            # If elem0 was NOT sensitive string, commit elem0 right now!
            if not (frame.flags & _F_FIRST_SENS_STR):
                if self._stage is not None and frame.tx_elem0 is not None:
                    self._stage.commit_safe(frame.tx_elem0, json_escape=False, target=self._target)
                    frame.tx_elem0 = None
                self._emit_out(b",")
            return
        if frame.ordinal == 2:
            # Now len >= 3 is KNOWN: NOT a 2-element sensitive pair!
            if frame.flags & _F_FIRST_SENS_STR:
                if frame.flags & _F_FIRST_CLI_INLINE:
                    self._tape.emit(
                        RecordKind.REDACT_NODE,
                        StructuralReason.CLI_INLINE,
                        frame.elem0_path,
                        frame.path_id,
                        0,
                    )
                    if self._stage is not None and frame.tx_elem0 is not None:
                        self._stage.commit_marker(frame.tx_elem0, target=self._target)
                        frame.tx_elem0 = None
                else:
                    if self._stage is not None and frame.tx_elem0 is not None:
                        self._stage.commit_safe(frame.tx_elem0, json_escape=False, target=self._target)
                        frame.tx_elem0 = None
                self._emit_out(b",")
                if frame.flags & _F_FIRST_CLI_OPT and not (frame.flags & _F_FIRST_CLI_INLINE):
                    # elem1 was suppressed by CLI_NEXT (not SENSITIVE_PAIR).
                    self._tape.emit(
                        RecordKind.REDACT_NODE,
                        StructuralReason.CLI_NEXT,
                        frame.elem1_path,
                        frame.path_id,
                        1,
                    )
                    self._emit_out(_MARKER_JSON)
                elif frame.flags & _F_ELEM1_CLI_INLINE:
                    self._tape.emit(
                        RecordKind.REDACT_NODE,
                        StructuralReason.CLI_INLINE,
                        frame.elem1_path,
                        frame.path_id,
                        1,
                    )
                    if self._stage is not None and frame.tx_elem1 is not None:
                        self._stage.commit_marker(frame.tx_elem1, target=self._target)
                        frame.tx_elem1 = None
                else:
                    if self._stage is not None and frame.tx_elem1 is not None:
                        self._stage.commit_safe(frame.tx_elem1, json_escape=False, target=self._target)
                        frame.tx_elem1 = None
            self._emit_out(b",")
            return
        # ordinal >= 3
        self._emit_out(b",")

    def _close_array(self, frame: _ContainerFrame) -> None:
        if not (frame.flags & _F_SUPPRESSED):
            self._target = frame.parent_target
            if frame.ordinal == 1:
                # 1-element array: not a 2-element pair; apply CLI inline rule to elem0 if applicable.
                if frame.flags & _F_FIRST_CLI_INLINE:
                    self._tape.emit(
                        RecordKind.REDACT_NODE,
                        StructuralReason.CLI_INLINE,
                        frame.elem0_path,
                        frame.path_id,
                        0,
                    )
                    if self._stage is not None and frame.tx_elem0 is not None:
                        self._stage.commit_marker(frame.tx_elem0, target=self._target)
                        frame.tx_elem0 = None
                elif self._stage is not None and frame.tx_elem0 is not None:
                    self._stage.commit_safe(frame.tx_elem0, json_escape=False, target=self._target)
                    frame.tx_elem0 = None
            elif frame.ordinal == 2 and (frame.flags & _F_FIRST_SENS_STR):
                # 2-element pair whose first item is a sensitive string!
                # Preserve recursively redacted elem0, suppress elem1!
                if self._stage is not None and frame.tx_elem0 is not None:
                    self._stage.commit_safe(frame.tx_elem0, json_escape=False, target=self._target)
                    frame.tx_elem0 = None
                self._emit_out(b",")
                self._tape.emit(
                    RecordKind.REDACT_NODE,
                    StructuralReason.SENSITIVE_PAIR,
                    frame.elem1_path,
                    frame.path_id,
                    1,
                )
                if self._stage is not None:
                    if frame.tx_elem1 is not None:
                        self._stage.commit_marker(frame.tx_elem1, target=self._target)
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
        for ch in text:
            self._step_char(ch)

    def _step_char(self, ch: str) -> None:
        mode = self._tok_mode
        if mode == 1:
            self._step_string(ch)
            return
        if mode == 2:
            if self._step_number(ch):
                return
            # Fall through to process delimiter char ``ch``.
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
        if expect == _OBJ_FIRST_OR_END:
            if ch == "}":
                self._close_object(self._stack.pop())
                return
            if ch == '"':
                self._start_string(_STR_KEY, top.path_id, top.parent_path_id, top.ordinal, bool(top.flags & _F_SUPPRESSED))
                return
            raise ContentInvalidError("expected object key or '}'")

        if expect == _OBJ_KEY:
            if ch == '"':
                self._start_string(_STR_KEY, top.path_id, top.parent_path_id, top.ordinal, bool(top.flags & _F_SUPPRESSED))
                return
            raise ContentInvalidError("expected object key")

        if expect == _OBJ_COLON:
            if ch == ":":
                top.expect = _OBJ_VALUE
                return
            raise ContentInvalidError("expected ':'")

        if expect == _OBJ_VALUE:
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

        if expect == _ARR_VALUE:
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
        if self._emb_parser is not None:
            self._emb_parser.cleanup()
            self._emb_parser = None
        if self._stage is not None:
            if self._str_tx is not None:
                self._stage.discard_tx(self._str_tx)
                self._str_tx = None
            if self._emb_tx is not None:
                self._stage.discard_tx(self._emb_tx)
                self._emb_tx = None
        self._stack.cleanup(self._stage)



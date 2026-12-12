"""Two-pass bounded streaming canonical v2 transform over an immutable body.

Supports UTF-8 JSON/+json, UTF-8 text/plain, and ASCII
application/x-www-form-urlencoded. Uses iterative parsing with a spill-backed
safe structural stack, one monotonic LexicalSuppressor, closed ordinal metadata,
and private AES-256-GCM staging.
"""

from __future__ import annotations

import codecs
import json
import math
import secrets
from typing import Literal

from ._json_stream import (
    _DIGITS,
    _EMB_ACTIVE,
    _EMB_FAILED,
    _EMB_LEAD_WS,
    _EMB_NONE,
    _HEX_DIGITS,
    _MARKER_JSON,
    REPRESENTATION_VERSION,
    ContentInvalidError,
    _PathAllocator,
    _StreamingJsonParser,
    is_supported_media_type,
    normalize_media_type,
)
from .encrypted_stage import (
    EncryptedCanonicalStage,
    FaultCallback,
    FinalizedContent,
    ScalarTx,
)
from .lexical import LexicalDecision, LexicalSuppressor, SensitiveNameMatcher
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
from .spool import SpoolLedger


class _StreamingScalarRunner:
    """Shared scalar pipeline for ``text/plain`` and form-urlencoded keys/values."""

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
        path_id: int,
        parent_path: int,
        step: int,
        allow_embedded: bool = True,
        target: ScalarTx | None = None,
    ) -> None:
        self._ledger = ledger
        self._owner_tag = owner_tag
        self._attempt_id = attempt_id
        self._attempt_key = attempt_key
        self._tape = tape
        self._path_alloc = path_alloc
        self._stage = stage
        self._path_id = path_id
        self._parent_path = parent_path
        self._step = step
        self._target = target
        self._lex = LexicalSuppressor()
        self._tx = stage.begin_scalar() if stage is not None else None
        self._emb_state = _EMB_LEAD_WS if allow_embedded else _EMB_NONE
        self._emb_parser: _StreamingJsonParser | None = None
        self._emb_tx: ScalarTx | None = None
        self._emb_cp: TapeCheckpoint | None = None
        self._emb_saved_path_id = 0
        tape.emit(RecordKind.NODE, NodeKind.STRING, path_id, parent_path, step)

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
        elif self._emb_state == _EMB_ACTIVE:
            self._tape.rollback_speculative()
        self._path_alloc.next_id = self._emb_saved_path_id
        self._emb_state = _EMB_FAILED

    def feed_text(self, text: str) -> None:
        for ch in text:
            self._lex.feed(ch)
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
                        root_parent_path=self._path_id,
                        root_step=EMBEDDED_JSON_STEP,
                        root_target=self._emb_tx,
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
            if self._tx is not None and not self._lex.suppressed:
                assert self._stage is not None
                self._stage.append_decoded(self._tx, ch.encode("utf-8"))

    def finish(self) -> None:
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
                    RecordKind.EMBEDDED_JSON, 1, self._path_id, self._parent_path, self._step
                )
                if isinstance(self._tape, MetadataTapeWriter):
                    self._tape.emit(RecordKind.EMBEDDED_JSON, 1, self._path_id, self._parent_path, self._step)
                    self._emb_cp = None
                else:
                    self._tape.commit_speculative(suffix)
                if self._stage is not None:
                    if self._tx is not None:
                        self._stage.discard_tx(self._tx)
                        self._tx = None
                    assert self._emb_tx is not None
                    self._stage.commit_safe(self._emb_tx, json_escape=True, target=self._target)
                    self._emb_tx = None
                return

        if self._emb_state == _EMB_FAILED:
            self._tape.emit(RecordKind.EMBEDDED_JSON, 0, self._path_id, self._parent_path, self._step)

        decision = self._lex.finish()
        self._tape.emit(
            RecordKind.SCALAR,
            ScalarDecisionCode.SUPPRESS if decision == LexicalDecision.SUPPRESS else ScalarDecisionCode.EMIT,
            self._path_id,
            self._parent_path,
            self._step,
        )
        if self._stage is not None and self._tx is not None:
            if decision == LexicalDecision.SUPPRESS:
                self._stage.commit_marker(self._tx, target=self._target)
            else:
                self._stage.commit_safe(self._tx, json_escape=True, target=self._target)
            self._tx = None

    def cleanup(self) -> None:
        if self._emb_parser is not None:
            self._emb_parser.cleanup()
            self._emb_parser = None
        if self._stage is not None:
            if self._tx is not None:
                self._stage.discard_tx(self._tx)
                self._tx = None
            if self._emb_tx is not None:
                self._stage.discard_tx(self._emb_tx)
                self._emb_tx = None


class _StreamingTextParser:
    """Strict UTF-8 ``text/plain`` streaming parser."""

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
    ) -> None:
        self._utf8 = codecs.getincrementaldecoder("utf-8")("strict")
        pid = path_alloc.alloc()
        self._scalar = _StreamingScalarRunner(
            ledger=ledger,
            owner_tag=owner_tag,
            attempt_id=attempt_id,
            attempt_key=attempt_key,
            tape=tape,
            path_alloc=path_alloc,
            stage=stage,
            path_id=pid,
            parent_path=0,
            step=0,
            allow_embedded=True,
        )

    def feed_bytes(self, chunk: bytes) -> None:
        try:
            text = self._utf8.decode(chunk, final=False)
        except UnicodeDecodeError as exc:
            raise ContentInvalidError("invalid UTF-8") from exc
        if text:
            self._scalar.feed_text(text)

    def finish_bytes(self) -> None:
        try:
            tail = self._utf8.decode(b"", final=True)
        except UnicodeDecodeError as exc:
            raise ContentInvalidError("truncated UTF-8") from exc
        if tail:
            self._scalar.feed_text(tail)
        self._scalar.finish()

    def cleanup(self) -> None:
        self._scalar.cleanup()


class _StreamingFormParser:
    """Strict ASCII ``application/x-www-form-urlencoded`` streaming parser."""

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
    ) -> None:
        self._ledger = ledger
        self._owner_tag = owner_tag
        self._attempt_id = attempt_id
        self._attempt_key = attempt_key
        self._tape = tape
        self._path_alloc = path_alloc
        self._stage = stage

        self._root_path = path_alloc.alloc()
        tape.emit(RecordKind.NODE, NodeKind.ARRAY, self._root_path, 0, 0)
        if stage is not None:
            stage.append(b'["a",[')

        self._ordinal = 0
        self._has_any = False
        self._in_val = False
        self._cur_pair_path = 0
        self._pct_state = 0
        self._pct_h1 = ""
        self._utf8 = codecs.getincrementaldecoder("utf-8")("strict")
        self._key_sens = SensitiveNameMatcher()
        self._cur_key_sensitive = False
        self._cur_scalar: _StreamingScalarRunner | None = None

    def _begin_pair(self) -> None:
        if self._ordinal > 0 and self._stage is not None:
            self._stage.append(b",")
        self._cur_pair_path = self._path_alloc.alloc()
        self._tape.emit(RecordKind.NODE, NodeKind.ARRAY, self._cur_pair_path, self._root_path, self._ordinal)
        if self._stage is not None:
            self._stage.append(b'["a",[')
        self._key_sens.reset()
        self._cur_key_sensitive = False
        key_pid = self._path_alloc.alloc()
        self._cur_scalar = _StreamingScalarRunner(
            ledger=self._ledger,
            owner_tag=self._owner_tag,
            attempt_id=self._attempt_id,
            attempt_key=self._attempt_key,
            tape=self._tape,
            path_alloc=self._path_alloc,
            stage=self._stage,
            path_id=key_pid,
            parent_path=self._cur_pair_path,
            step=0,
            allow_embedded=True,
        )
        self._in_val = False
        self._pct_state = 0
        self._utf8.reset()

    def _decode_char(self, ch: str) -> str:
        if self._pct_state == 1:
            if ch in _HEX_DIGITS:
                self._pct_h1 = ch
                self._pct_state = 2
                return ""
            raise ContentInvalidError("invalid percent encoding in form data")
        if self._pct_state == 2:
            if ch in _HEX_DIGITS:
                byte = int(self._pct_h1 + ch, 16)
                self._pct_state = 0
                self._pct_h1 = ""
                try:
                    return self._utf8.decode(bytes((byte,)), final=False)
                except UnicodeDecodeError as exc:
                    raise ContentInvalidError("invalid UTF-8 percent escape in form data") from exc
            raise ContentInvalidError("invalid percent encoding in form data")
        if ch == "%":
            self._pct_state = 1
            return ""
        try:
            flushed = self._utf8.decode(b"", final=True)
        except UnicodeDecodeError as exc:
            raise ContentInvalidError("truncated UTF-8 percent escape in form data") from exc
        self._utf8.reset()
        return flushed + (" " if ch == "+" else ch)

    def _flush_decoder(self) -> str:
        if self._pct_state != 0:
            raise ContentInvalidError("incomplete percent escape in form data")
        try:
            out = self._utf8.decode(b"", final=True)
        except UnicodeDecodeError as exc:
            raise ContentInvalidError("truncated UTF-8 percent escape in form data") from exc
        self._utf8.reset()
        return out

    def feed_bytes(self, chunk: bytes) -> None:
        if not chunk:
            return
        try:
            text = chunk.decode("ascii")
        except UnicodeDecodeError as exc:
            raise ContentInvalidError("non-ASCII form data") from exc
        for ch in text:
            if not self._has_any:
                self._has_any = True
                self._begin_pair()
            if not self._in_val:
                if ch == "&":
                    raise ContentInvalidError("form field missing '='")
                if ch == "=":
                    tail = self._flush_decoder()
                    assert self._cur_scalar is not None
                    if tail:
                        self._key_sens.feed(tail)
                        self._cur_scalar.feed_text(tail)
                    self._cur_scalar.finish()
                    self._cur_scalar = None
                    self._cur_key_sensitive = self._key_sens.finish()
                    if self._stage is not None:
                        self._stage.append(b",")
                    val_pid = self._path_alloc.alloc()
                    if self._cur_key_sensitive:
                        self._tape.emit(
                            RecordKind.REDACT_NODE,
                            StructuralReason.SENSITIVE_PAIR,
                            val_pid,
                            self._cur_pair_path,
                            1,
                        )
                        if self._stage is not None:
                            self._stage.append(_MARKER_JSON)
                    else:
                        self._cur_scalar = _StreamingScalarRunner(
                            ledger=self._ledger,
                            owner_tag=self._owner_tag,
                            attempt_id=self._attempt_id,
                            attempt_key=self._attempt_key,
                            tape=self._tape,
                            path_alloc=self._path_alloc,
                            stage=self._stage,
                            path_id=val_pid,
                            parent_path=self._cur_pair_path,
                            step=1,
                            allow_embedded=True,
                        )
                    self._in_val = True
                    continue
                decoded = self._decode_char(ch)
                if decoded:
                    self._key_sens.feed(decoded)
                    assert self._cur_scalar is not None
                    self._cur_scalar.feed_text(decoded)
            else:
                if ch == "&":
                    tail = self._flush_decoder()
                    if self._cur_scalar is not None:
                        if tail:
                            self._cur_scalar.feed_text(tail)
                        self._cur_scalar.finish()
                        self._cur_scalar = None
                    if self._stage is not None:
                        self._stage.append(b"]]")
                    self._ordinal += 1
                    self._begin_pair()
                    continue
                decoded = self._decode_char(ch)
                if decoded and self._cur_scalar is not None:
                    self._cur_scalar.feed_text(decoded)

    def finish_bytes(self) -> None:
        if self._has_any:
            if not self._in_val:
                raise ContentInvalidError("form field missing '='")
            tail = self._flush_decoder()
            if self._cur_scalar is not None:
                if tail:
                    self._cur_scalar.feed_text(tail)
                self._cur_scalar.finish()
                self._cur_scalar = None
            if self._stage is not None:
                self._stage.append(b"]]")
        if self._stage is not None:
            self._stage.append(b"]]")

    def cleanup(self) -> None:
        if self._cur_scalar is not None:
            self._cur_scalar.cleanup()
            self._cur_scalar = None


class TwoPassTransformSession:
    """Two-pass bounded transform state machine over one immutable body lease."""

    def __init__(
        self,
        ledger: SpoolLedger,
        owner_tag: tuple[str, str],
        attempt_id: str,
        media_type: str,
        receiver_generation: bytes,
        *,
        fault_hook: FaultCallback | None = None,
        force_tx_spill: bool = False,
    ) -> None:
        self._ledger = ledger
        self._owner_tag = owner_tag
        self._attempt_id = attempt_id
        self._media_type = normalize_media_type(media_type)
        if not is_supported_media_type(self._media_type):
            raise ContentInvalidError(f"unsupported media type: {self._media_type}")
        self._receiver_generation = receiver_generation
        self._fault_hook = fault_hook
        self._force_tx_spill = force_tx_spill
        self._attempt_key = secrets.token_bytes(32)

        self._phase: Literal["init", "pass1", "pass1_done", "pass2", "done", "aborted"] = "init"
        self._pass1_wire_bytes = 0
        self._pass2_wire_bytes = 0
        self._pass1_records = 0

        self._tape_writer: MetadataTapeWriter | None = None
        self._tape_verifier: MetadataTapeVerifier | None = None
        self._stage: EncryptedCanonicalStage | None = None
        self._parser: _StreamingJsonParser | _StreamingTextParser | _StreamingFormParser | None = None

    def _make_parser(
        self,
        tape: MetadataTapeWriter | MetadataTapeVerifier,
        stage: EncryptedCanonicalStage | None,
    ) -> _StreamingJsonParser | _StreamingTextParser | _StreamingFormParser:
        alloc = _PathAllocator()
        if self._media_type == "application/json" or self._media_type.endswith("+json"):
            return _StreamingJsonParser(
                ledger=self._ledger,
                owner_tag=self._owner_tag,
                attempt_id=self._attempt_id,
                attempt_key=self._attempt_key,
                tape=tape,
                path_alloc=alloc,
                stage=stage,
            )
        if self._media_type == "text/plain":
            return _StreamingTextParser(
                ledger=self._ledger,
                owner_tag=self._owner_tag,
                attempt_id=self._attempt_id,
                attempt_key=self._attempt_key,
                tape=tape,
                path_alloc=alloc,
                stage=stage,
            )
        return _StreamingFormParser(
            ledger=self._ledger,
            owner_tag=self._owner_tag,
            attempt_id=self._attempt_id,
            attempt_key=self._attempt_key,
            tape=tape,
            path_alloc=alloc,
            stage=stage,
        )

    def begin_pass1(self) -> None:
        if self._phase != "init":
            raise BodyChangedError()
        self._tape_writer = MetadataTapeWriter(self._ledger, self._owner_tag, self._attempt_id)
        self._parser = self._make_parser(self._tape_writer, stage=None)
        self._pass1_wire_bytes = 0
        self._phase = "pass1"

    def feed_pass1(self, chunk: bytes) -> None:
        if self._phase != "pass1" or self._parser is None:
            raise BodyChangedError()
        self._pass1_wire_bytes += len(chunk)
        self._parser.feed_bytes(chunk)

    def end_pass1(self, declared_wire_bytes: int) -> int:
        if self._phase != "pass1" or self._parser is None or self._tape_writer is None:
            raise BodyChangedError()
        if declared_wire_bytes != self._pass1_wire_bytes:
            raise BodyChangedError()
        self._parser.finish_bytes()
        self._parser.cleanup()
        self._parser = None
        self._pass1_records = self._tape_writer.finish()
        self._phase = "pass1_done"
        if self._fault_hook is not None:
            self._fault_hook("after_pass1_end", {"record_count": self._pass1_records})
        return self._pass1_records

    def begin_pass2(self) -> None:
        if self._phase != "pass1_done" or self._tape_writer is None or self._tape_writer.spool_file is None:
            raise BodyChangedError()
        self._tape_verifier = MetadataTapeVerifier(
            self._ledger,
            self._tape_writer.spool_file,
            self._owner_tag,
            self._attempt_id,
        )
        self._stage = EncryptedCanonicalStage(
            self._ledger,
            self._owner_tag,
            self._attempt_id,
            self._receiver_generation,
            fault_hook=self._fault_hook,
            force_tx_spill=self._force_tx_spill,
        )
        self._parser = self._make_parser(self._tape_verifier, stage=self._stage)
        self._pass2_wire_bytes = 0
        self._phase = "pass2"

    def feed_pass2(self, chunk: bytes) -> None:
        if self._phase != "pass2" or self._parser is None:
            raise BodyChangedError()
        self._pass2_wire_bytes += len(chunk)
        if self._pass2_wire_bytes > self._pass1_wire_bytes:
            raise BodyChangedError()
        try:
            self._parser.feed_bytes(chunk)
        except ContentInvalidError:
            # Pass 1 accepted the input; a parse error in pass 2 means the body changed.
            raise BodyChangedError() from None

    def end_pass2(self, declared_wire_bytes: int) -> FinalizedContent:
        if (
            self._phase != "pass2"
            or self._parser is None
            or self._tape_verifier is None
            or self._stage is None
            or self._tape_writer is None
        ):
            raise BodyChangedError()
        if declared_wire_bytes != self._pass2_wire_bytes or declared_wire_bytes != self._pass1_wire_bytes:
            raise BodyChangedError()
        try:
            self._parser.finish_bytes()
        except ContentInvalidError:
            raise BodyChangedError() from None
        finally:
            self._parser.cleanup()
            self._parser = None

        count = self._tape_verifier.finish()
        if count != self._pass1_records:
            raise BodyChangedError()
        self._tape_verifier.cleanup()
        self._tape_verifier = None

        if self._fault_hook is not None:
            self._fault_hook("after_pass2_end", {"record_count": count})

        self._stage.seal_validated()
        # Pass-1 metadata is no longer needed once validated; purge before finalize reservations.
        self._tape_writer.purge()
        self._tape_writer = None

        finalized = self._stage.finalize()
        self._phase = "done"
        return finalized

    def abort(self) -> None:
        self._phase = "aborted"
        if self._parser is not None:
            self._parser.cleanup()
            self._parser = None
        if self._tape_verifier is not None:
            self._tape_verifier.cleanup()
            self._tape_verifier = None
        if self._tape_writer is not None:
            self._tape_writer.purge()
            self._tape_writer = None
        if self._stage is not None:
            self._stage.abort()
            self._stage = None


def _parse_canonical_v2_iterative(text: str) -> object:
    """Iterative (non-recursive) strict compact UTF-8 canonical v2 JSON parser."""
    n = len(text)
    pos = 0
    if n == 0:
        raise ValueError("empty canonical v2")

    def parse_string() -> str:
        nonlocal pos
        if pos >= n or text[pos] != '"':
            raise ValueError("expected string")
        pos += 1
        out: list[str] = []
        start = pos
        while pos < n:
            ch = text[pos]
            if ch == '"':
                if pos > start:
                    out.append(text[start:pos])
                pos += 1
                return "".join(out)
            if ch == "\\":
                if pos > start:
                    out.append(text[start:pos])
                pos += 1
                if pos >= n:
                    raise ValueError("truncated escape")
                esc = text[pos]
                pos += 1
                if esc in ('"', "\\", "b", "f", "n", "r", "t"):
                    out.append({'"': '"', "\\": "\\", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}[esc])
                elif esc == "u":
                    if pos + 4 > n:
                        raise ValueError("truncated \\u escape")
                    hx = text[pos : pos + 4]
                    if hx != hx.lower() or any(c not in _HEX_DIGITS for c in hx):
                        raise ValueError("non-canonical \\u escape")
                    cp = int(hx, 16)
                    if cp >= 0x20 or cp in (0x08, 0x09, 0x0A, 0x0C, 0x0D):
                        raise ValueError("non-canonical \\u escape for printable/short char")
                    out.append(chr(cp))
                    pos += 4
                else:
                    raise ValueError("non-canonical escape")
                start = pos
                continue
            if ord(ch) < 0x20:
                raise ValueError("unescaped control char")
            pos += 1
        raise ValueError("unterminated string")

    def parse_number() -> int | float:
        nonlocal pos
        start = pos
        if pos < n and text[pos] == "-":
            pos += 1
        if pos >= n:
            raise ValueError("invalid number")
        if text[pos] == "0":
            pos += 1
        elif text[pos] in _DIGITS:
            while pos < n and text[pos] in _DIGITS:
                pos += 1
        else:
            raise ValueError("invalid number")
        is_float = False
        if pos < n and text[pos] == ".":
            is_float = True
            pos += 1
            if pos >= n or text[pos] not in _DIGITS:
                raise ValueError("invalid fraction")
            while pos < n and text[pos] in _DIGITS:
                pos += 1
        if pos < n and text[pos] in ("e", "E"):
            is_float = True
            pos += 1
            if pos < n and text[pos] in ("+", "-"):
                pos += 1
            if pos >= n or text[pos] not in _DIGITS:
                raise ValueError("invalid exponent")
            while pos < n and text[pos] in _DIGITS:
                pos += 1
        raw = text[start:pos]
        if is_float:
            val = float(raw)
            if not math.isfinite(val) or json.dumps(val, allow_nan=False) != raw:
                raise ValueError("non-canonical or non-finite float")
            return val
        if raw == "-0":
            raise ValueError("non-canonical -0")
        return int(raw)

    # Stack entries: ("o", members_list, expected_ord, member_slot) or ("a", items_list)
    stack: list[list[object]] = []
    root_assigned = False
    root: object = None

    def attach(value: object) -> None:
        nonlocal root, root_assigned
        if not stack:
            if root_assigned:
                raise ValueError("trailing canonical v2 value")
            root = value
            root_assigned = True
            return
        frame = stack[-1]
        if frame[0] == "a":
            items = frame[1]
            assert isinstance(items, list)
            items.append(value)
        else:
            member = frame[3]
            assert isinstance(member, list)
            member.append(value)
            members = frame[1]
            assert isinstance(members, list)
            members.append(member)
            frame[2] = int(frame[2]) + 1
            frame[3] = None

    def expect_literal(lit: str) -> None:
        nonlocal pos
        if not text.startswith(lit, pos):
            raise ValueError(f"expected {lit!r}")
        pos += len(lit)

    while True:
        # Parse next value at pos
        if pos >= n:
            raise ValueError("unexpected EOF")
        ch = text[pos]
        if ch == "[":
            pos += 1
            tag = parse_string()
            if tag not in ("o", "a"):
                raise ValueError("invalid canonical v2 type tag")
            expect_literal(",[")
            if pos < n and text[pos] == "]":
                pos += 1
                expect_literal("]")
                attach([tag, []])
            elif tag == "a":
                stack.append(["a", []])
                continue
            else:
                # Parse first object member header: [0,"key",
                expect_literal("[0,")
                key = parse_string()
                expect_literal(",")
                stack.append(["o", [], 0, [0, key]])
                continue
        elif ch == '"':
            attach(parse_string())
        elif ch == "-" or ch in _DIGITS:
            attach(parse_number())
        elif ch == "t":
            expect_literal("true")
            attach(True)
        elif ch == "f":
            expect_literal("false")
            attach(False)
        elif ch == "n":
            expect_literal("null")
            attach(None)
        else:
            raise ValueError("invalid canonical v2 value")

        # Unwind completed containers
        while stack:
            frame = stack[-1]
            if frame[0] == "a":
                if pos < n and text[pos] == ",":
                    pos += 1
                    break
                expect_literal("]]")
                stack.pop()
                attach(["a", frame[1]])
            else:
                expect_literal("]")
                if pos < n and text[pos] == ",":
                    pos += 1
                    expected_ord = int(frame[2])
                    expect_literal(f"[{expected_ord},")
                    key = parse_string()
                    expect_literal(",")
                    frame[3] = [expected_ord, key]
                    break
                expect_literal("]]")
                stack.pop()
                attach(["o", frame[1]])
        if not stack:
            break

    if pos != n or not root_assigned:
        raise ValueError("trailing bytes in canonical v2")
    return root


def validate_canonical_v2_bytes(data: bytes) -> object:
    """Validate compact UTF-8 canonical v2 bytes iteratively (arbitrary depth) and return parsed structure."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("invalid UTF-8 in canonical v2") from exc
    return _parse_canonical_v2_iterative(text)

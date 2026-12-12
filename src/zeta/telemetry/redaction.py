"""Canonical v2 redaction entrypoint (v1 write path deleted in slice 2a r15)."""

from __future__ import annotations

import json
import math
import os
import secrets
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .lexical import REDACTED_SECRET
from .spool import SpoolLedger, read_exact
from .transform import (
    REPRESENTATION_VERSION,
    ContentInvalidError,
    TwoPassTransformSession,
    normalize_media_type,
)

__all__ = [
    "REDACTED_SECRET",
    "REPRESENTATION_VERSION",
    "CanonicalContent",
    "ContentInvalidError",
    "canonicalize",
]


@dataclass(frozen=True, slots=True)
class CanonicalContent:
    data: bytes
    hash: str
    representation_version: int = REPRESENTATION_VERSION


def _validate_python_value(value: object) -> bytes:
    """Validate supported Python values and serialize compact UTF-8 JSON for v2 transform."""
    stack: list[object] = [value]
    while stack:
        item = stack.pop()
        if item is None or isinstance(item, (bool, int, str)):
            continue
        if isinstance(item, float):
            if not math.isfinite(item):
                raise ContentInvalidError("non-finite float")
            continue
        if isinstance(item, dict):
            for key, child in item.items():
                if type(key) is not str:
                    raise ContentInvalidError("non-string mapping key")
                stack.append(child)
            continue
        if isinstance(item, (list, tuple)):
            stack.extend(item)
            continue
        raise ContentInvalidError("unsupported content value")
    try:
        return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError, OverflowError) as exc:
        raise ContentInvalidError(str(exc)) from exc


def canonicalize(value: object, *, media_type: str | None = None) -> CanonicalContent:
    """Transform ``value`` through the two-pass canonical v2 pipeline and return redacted bytes + hash."""
    if isinstance(value, bytes):
        raw = value
        media = normalize_media_type(media_type)
    else:
        raw = _validate_python_value(value)
        media = "application/json"

    with tempfile.TemporaryDirectory(prefix="zeta-canon-v2-") as tmp:
        directory = Path(tmp)
        os.chmod(directory, 0o700)
        ledger = SpoolLedger(directory)
        session: TwoPassTransformSession | None = None
        try:
            ledger.open_and_cleanup()
            session = TwoPassTransformSession(
                ledger=ledger,
                owner_tag=("inline", "0" * 32),
                attempt_id=secrets.token_hex(8),
                media_type=media,
                receiver_generation=secrets.token_bytes(16),
            )
            session.begin_pass1()
            for off in range(0, len(raw), 65_536):
                session.feed_pass1(raw[off : off + 65_536])
            session.end_pass1(len(raw))
            session.begin_pass2()
            for off in range(0, len(raw), 65_536):
                session.feed_pass2(raw[off : off + 65_536])
            finalized = session.end_pass2(len(raw))
            os.lseek(finalized.redacted_file.fd, 0, os.SEEK_SET)
            chunks: list[bytes] = []
            while True:
                part = read_exact(finalized.redacted_file.fd, 65_536)
                if not part:
                    break
                chunks.append(part)
            data = b"".join(chunks)
            return CanonicalContent(data, finalized.redacted_hash, REPRESENTATION_VERSION)
        finally:
            if session is not None:
                session.abort()
            ledger.close()

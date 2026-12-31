"""observer snapshot mixin."""

from __future__ import annotations

import copy
import fcntl
import hashlib
import os
import zlib
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..checkpoints import ConversationIntegrityError
from ..session_files import open_session_file
from ..transcript_recovery import ObserverSnapshotChanged
from ..transcript_recovery.stream import TranscriptStream
from ._log import (
    PREFIX_FINGERPRINT_BYTES,
    _FullLoadValidator,
)

if TYPE_CHECKING:
    from ._store import ConversationStore


def _resize_stat(stat: os.stat_result, size: int) -> os.stat_result:
    """Return ``stat`` with ``st_size`` set to ``size``, identity fields intact."""
    values = list(stat)
    values[6] = size
    return os.stat_result(
        values,
        {
            "st_atime_ns": stat.st_atime_ns,
            "st_mtime_ns": stat.st_mtime_ns,
            "st_ctime_ns": stat.st_ctime_ns,
        },
    )


@dataclass(frozen=True, slots=True)
class _ObserverValidation:
    """One validated transcript range: accepted state plus any integrity error."""

    state: ConversationStore
    error: ConversationIntegrityError | None


class ObserverSnapshotMixin:
    def _sync_observer_snapshot(
        self: ConversationStore, *, retry_source_change: bool = True
    ) -> None:
        """Install only a validated prefix from one authoritative source view."""
        fd = open_session_file(self.directory_fd, "conversation.jsonl", os.O_RDONLY)
        try:
            g0 = os.fstat(fd)
            raw = self._read_fd(fd, g0.st_size)
            complete_end = raw.rfind(b"\n") + 1
            if (
                complete_end == g0.st_size
                and complete_end == getattr(self, "_log_offset", 0)
                and self._observer_prefix_unchanged(g0, raw)
            ):
                self._check_observer_source(g0, retry_source_change)
                return
            if self._install_observer_append(g0, raw, retry_source_change):
                return
            candidate = raw[:complete_end]
            validation = self._validate_observer_range(fd, g0, candidate)
            has_suffix = complete_end < g0.st_size
            full_validation: _ObserverValidation | None = None
            if has_suffix:
                full_validation = self._validate_observer_range(fd, g0, raw)
            append_active = has_suffix and self._observer_append_active()
            if self._check_observer_source(g0, retry_source_change):
                return
            if validation.error is not None:
                raise validation.error
            if has_suffix and not append_active:
                assert full_validation is not None
                if full_validation.error is not None:
                    raise full_validation.error
                validation = full_validation
                candidate = raw
            for attribute in _FullLoadValidator._STATE_ATTRIBUTES:
                setattr(self, attribute, getattr(validation.state, attribute))
            self._resident_rows = validation.state._resident_rows
            self._set_observer_log_stat(g0, len(candidate), raw)
        finally:
            os.close(fd)

    def _install_observer_append(
        self: ConversationStore,
        g0: os.stat_result,
        raw: bytes,
        retry_source_change: bool,
    ) -> bool:
        """Validate and install only rows appended after the validated prefix.

        Runs only on a proven pure append: the same file, the old end on a row
        boundary, the whole validated prefix unchanged, a suffix at most a
        quarter of that prefix, and complete new rows that extend the tip. Any
        other case returns False and the caller runs the full validation, which
        owns every error report.
        """
        offset = getattr(self, "_log_offset", 0)
        if not (
            self._resident_rows.rows
            and 0 < offset < g0.st_size
            # A large append validates faster in one full pass than row by row.
            and (len(raw) - offset) * 4 <= offset
            and raw.endswith(b"\n")
            and raw[offset - 1 : offset] == b"\n"
            and self._observer_prefix_unchanged(g0, raw)
        ):
            return False
        staged = copy.copy(self)
        staged._resident_rows = self._resident_rows.clone()
        staged._client_deliveries = self._client_deliveries.copy()
        staged._client_delivery_outcomes = dict(self._client_delivery_outcomes)
        try:
            entries, torn_at, ends = self._parse_entry_lines(
                raw[offset:], first_row=len(self._resident_rows.rows) + 2
            )
            if torn_at is not None:
                return False
            starts = [0, *ends[:-1]]
            spans = [(offset + start, end - start) for start, end in zip(starts, ends)]
            if not staged._accept_incremental_entries(entries, spans):
                return False
        except Exception:  # noqa: BLE001 -- any failure takes the full validation
            return False
        if self._check_observer_source(g0, retry_source_change):
            return True
        for attribute in _FullLoadValidator._STATE_ATTRIBUTES:
            setattr(self, attribute, getattr(staged, attribute))
        self._resident_rows = staged._resident_rows
        self._set_observer_log_stat(g0, len(raw), raw)
        return True

    def _observer_prefix_unchanged(
        self: ConversationStore, g0: os.stat_result, raw: bytes
    ) -> bool:
        """True when ``raw`` is the same file and starts with every validated byte."""
        offset = getattr(self, "_log_offset", 0)
        identity = getattr(self, "_log_identity", None)
        return (
            0 < offset <= len(raw)
            and identity is not None
            and identity[:2] == (g0.st_dev, g0.st_ino)
            and getattr(self, "_observer_prefix_crc", None)
            == (offset, zlib.crc32(memoryview(raw)[:offset]))
            and self._known_prefix_matches_bytes(raw, offset)
        )

    def _validate_observer_range(
        self: ConversationStore, fd: int, g0: os.stat_result, data: bytes
    ) -> _ObserverValidation:
        """Validate one in-memory byte range through the shared streaming validator.

        The authoritative bytes are read once (``data``); feeding them to
        ``TranscriptStream`` reuses the loader's validator and physical-row
        iteration without a second parse. ``finish_digest`` re-stats ``fd`` only
        on the error path, so a resized stat keeps the digest bound to ``data``.
        """
        stat = g0 if len(data) == g0.st_size else _resize_stat(g0, len(data))
        cursor = 0

        def read(_fd: int, size: int) -> bytes:
            nonlocal cursor
            chunk = data[cursor : cursor + size]
            cursor += len(chunk)
            return chunk

        source = TranscriptStream(fd, stat, read=read)
        validator = _FullLoadValidator(self, source)
        try:
            for physical_row in self._iter_physical_rows(
                source, validator.validated_prefix
            ):
                validator.accept(physical_row)
            validator.finish(install=False)
        except ConversationIntegrityError as exc:
            return _ObserverValidation(validator.state, exc)
        return _ObserverValidation(validator.state, None)

    def _check_observer_source(
        self: ConversationStore,
        g0: os.stat_result,
        retry_source_change: bool,
    ) -> bool:
        fd = open_session_file(self.directory_fd, "conversation.jsonl", os.O_RDONLY)
        try:
            g1 = os.fstat(fd)
        finally:
            os.close(fd)
        if (g0.st_dev, g0.st_ino, g0.st_ctime_ns, g0.st_size, g0.st_mtime_ns) == (
            g1.st_dev,
            g1.st_ino,
            g1.st_ctime_ns,
            g1.st_size,
            g1.st_mtime_ns,
        ):
            return False
        replaced = (g0.st_dev, g0.st_ino) != (g1.st_dev, g1.st_ino)
        if retry_source_change and (not self._resident_rows.rows or not replaced):
            self._sync_observer_snapshot(retry_source_change=False)
            return True
        raise ObserverSnapshotChanged("observer transcript changed during read")

    def _observer_append_active(self: ConversationStore) -> bool:
        fd = open_session_file(self.directory_fd, ".lock", os.O_RDWR)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            else:
                fcntl.flock(fd, fcntl.LOCK_UN)
                return False
        finally:
            os.close(fd)

    def _known_prefix_matches_bytes(self: ConversationStore, raw: bytes, offset: int) -> bool:
        known = getattr(self, "_log_prefix_fingerprint", None)
        if known is None:
            return False
        length = min(offset, PREFIX_FINGERPRINT_BYTES)
        return hashlib.blake2b(raw[offset - length : offset], digest_size=16).digest() == known

    def _set_observer_log_stat(
        self: ConversationStore, stat: os.stat_result, offset: int, raw: bytes
    ) -> None:
        length = min(offset, PREFIX_FINGERPRINT_BYTES)
        self._log_identity = (stat.st_dev, stat.st_ino, stat.st_ctime_ns)
        self._log_offset = offset
        self._log_mtime_ns = stat.st_mtime_ns
        self._log_prefix_fingerprint = hashlib.blake2b(
            raw[offset - length : offset], digest_size=16
        ).digest()
        self._observer_prefix_crc = (offset, zlib.crc32(memoryview(raw)[:offset]))
        self._transcript_generation += 1


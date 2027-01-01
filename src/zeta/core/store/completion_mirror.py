"""Compact root display mirrors of descendant completions.

The root keeps one display-only mirror for each completion that a deeper store
accepted. The full report already lives in that store's receipt row, so a
compact mirror keeps only the facts root readers fold (handle, path, status,
report status, category, disposition) and a pointer to the receipt. Readers
that show the report (serve history, transcript search, export, discussion
forks) call ``mirror_payload`` and get the payload a full mirror holds. A full
mirror (no ``mirror_of``) is returned unchanged.
"""

from __future__ import annotations

import os
import re
import threading
from collections import OrderedDict
from collections.abc import Mapping
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from ...storage_format import ACCEPTED_KEY_SETS, StorageFormatError, reject_unknown_keys
from ..checkpoints import ConversationEntry, load_session_json
from ..child_notice import CHILD_DISPOSITION
from ..session_files import SessionError, child_directory, open_session_file

MIRROR_OF = "mirror_of"
UNAVAILABLE = "child report unavailable"
# The facts a compact mirror keeps; everything else is read from the receipt.
COMPACT_KEYS = tuple(sorted(ACCEPTED_KEY_SETS["agent_completion_mirror"] - {MIRROR_OF}))
MIRROR_OF_KEYS = ACCEPTED_KEY_SETS["agent_completion_mirror.mirror_of"]
# The receipt session, relative to the root session directory.
SESSION_PATTERN = re.compile(r"agents/[0-9]+(?:/agents/[0-9]+)*")
RECEIPT_ID_PATTERN = re.compile(r"[0-9A-Za-z_.:-]{1,128}")
# Receipt-only fields: a reroute's orphaned_from and the parent's own admission.
_RECEIPT_ONLY = frozenset({"orphaned_from", CHILD_DISPOSITION})
_CACHE_BYTES = 32 * 1024 * 1024
_CHUNK = 4096
_MAX_CHUNK = 1024 * 1024
# Bytes at a row's end that hold its own seq and type.
_SEQ_TAIL = 256


class _Unavailable(Exception):
    pass


def is_compact_mirror(data: Mapping[str, Any]) -> bool:
    return MIRROR_OF in data


def receipt_session(root_dir: Path, receipt_dir: Path) -> str | None:
    """The pointer session for a receipt store, or None if it is not below root."""
    try:
        relative = receipt_dir.relative_to(root_dir).as_posix()
    except ValueError:
        return None
    return relative if SESSION_PATTERN.fullmatch(relative) else None


def compact_mirror(
    mirror: Mapping[str, Any], *, session: str, receipt: ConversationEntry,
) -> dict[str, Any]:
    """Keep the folded facts of a full mirror and point at its committed receipt."""
    return {
        **{key: mirror[key] for key in COMPACT_KEYS if key in mirror},
        MIRROR_OF: {"session": session, "id": receipt.id, "seq": receipt.seq},
    }


def mirror_payload(root_fd: int, data: Mapping[str, Any]) -> Mapping[str, Any]:
    """The payload a full mirror holds; a compact row that cannot be read says so."""
    if MIRROR_OF not in data:
        return data
    try:
        return _hydrate(_receipt(root_fd, data), data)
    except _Unavailable as exc:
        return unavailable_mirror(data, str(exc))


def exported_row(root_fd: int, row: object) -> object:
    """A log row for export: the export holds no agents/ tree, so a compact mirror carries its report."""
    if (
        isinstance(row, dict) and row.get("type") == "notification"
        and isinstance(data := row.get("data"), dict) and MIRROR_OF in data
    ):
        return {**row, "data": mirror_payload(root_fd, data)}
    return row


def unavailable_mirror(data: Mapping[str, Any], reason: str) -> dict[str, Any]:
    """A compact mirror whose receipt cannot be read, shown as a valid notice."""
    return {
        **{key: value for key, value in data.items() if key != MIRROR_OF},
        "text": f"{UNAVAILABLE}: {reason}",
    }


def mirror_source(root_fd: int, data: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """Like ``mirror_payload``, but None when a compact row's receipt cannot be read."""
    if MIRROR_OF not in data:
        return data
    try:
        return _hydrate(_receipt(root_fd, data), data)
    except _Unavailable:
        return None


def _hydrate(receipt: Mapping[str, Any], mirror: Mapping[str, Any]) -> dict[str, Any]:
    disposition = mirror.get(CHILD_DISPOSITION)
    return {
        **{key: value for key, value in receipt.items() if key not in _RECEIPT_ONLY},
        "display_only": True,
        **({CHILD_DISPOSITION: disposition} if disposition is not None else {}),
    }


# Receipt row bytes by (root dev, root inode, session, receipt id, seq). The cache holds the
# raw row line, so the byte bound is the memory it holds; a hit decodes the line again.
_cache: OrderedDict[tuple[int, int, str, str, int], bytes] = OrderedDict()
_cache_bytes = 0
_cache_lock = threading.Lock()


def _cached(key: tuple[int, int, str, str, int]) -> bytes | None:
    with _cache_lock:
        line = _cache.get(key)
        if line is not None:
            _cache.move_to_end(key)
        return line


def _remember(key: tuple[int, int, str, str, int], line: bytes) -> None:
    global _cache_bytes
    with _cache_lock:
        if key in _cache:
            return
        _cache[key] = line
        _cache_bytes += len(line)
        while _cache_bytes > _CACHE_BYTES and _cache:
            _key, evicted = _cache.popitem(last=False)
            _cache_bytes -= len(evicted)


def valid_receipt_pointer(pointer: object) -> bool:
    if not isinstance(pointer, Mapping):
        return False
    try:
        reject_unknown_keys(pointer, "agent_completion_mirror.mirror_of")
    except StorageFormatError:
        return False
    return (
        pointer.keys() >= MIRROR_OF_KEYS
        and type(pointer["session"]) is str and SESSION_PATTERN.fullmatch(pointer["session"]) is not None
        and type(pointer["id"]) is str and RECEIPT_ID_PATTERN.fullmatch(pointer["id"]) is not None
        and type(pointer["seq"]) is int and pointer["seq"] >= 1
    )


def check_mirror_write(data: Mapping[str, Any], *, enabled: bool) -> None:
    """Refuse a compact mirror row below the feature epoch or with a bad pointer."""
    if not enabled:
        raise StorageFormatError("compact completion mirrors require an advanced storage epoch")
    if not valid_receipt_pointer(data[MIRROR_OF]):
        raise ValueError("invalid agent completion mirror pointer")


def _receipt(root_fd: int, mirror: Mapping[str, Any]) -> Mapping[str, Any]:
    pointer = mirror.get(MIRROR_OF)
    if not valid_receipt_pointer(pointer):
        raise _Unavailable("invalid receipt pointer")
    assert isinstance(pointer, Mapping)
    session, receipt_id, seq = pointer["session"], pointer["id"], pointer["seq"]
    try:
        root = os.fstat(root_fd)
    except OSError:
        raise _Unavailable("session closed") from None
    # Receipt rows are append-only and ids never repeat, so a hit never goes stale.
    key = (root.st_dev, root.st_ino, session, receipt_id, seq)
    if (line := _cached(key)) is not None:
        return _checked(load_session_json(line)["data"], mirror)
    try:
        with ExitStack() as cleanup:
            directory_fd = root_fd
            for component in session.split("/"):
                directory_fd = cleanup.enter_context(child_directory(directory_fd, component))
            log_fd = open_session_file(directory_fd, "conversation.jsonl", os.O_RDONLY)
            cleanup.callback(os.close, log_fd)
            line = _row_line(log_fd, seq)
    except FileNotFoundError:
        raise _Unavailable("receipt session missing") from None
    except (OSError, SessionError):
        # SessionError: a hard-linked, non-regular, or replaced log (session_files integrity)
        raise _Unavailable("receipt session unreadable") from None
    checked = _checked(_decoded(line, receipt_id, seq), mirror)
    _remember(key, line)
    return checked


def _decoded(line: bytes | None, receipt_id: str, seq: int) -> Mapping[str, Any]:
    try:
        row = load_session_json(line) if line is not None else None
    except ValueError:
        row = None
    if not (
        isinstance(row, dict) and row.get("id") == receipt_id and row.get("seq") == seq
        and row.get("type") == "notification" and isinstance(row.get("data"), dict)
    ):
        raise _Unavailable("receipt not found")
    from ._validation import validate_notification_data

    try:
        validate_notification_data(row["data"])
    except ValueError:
        raise _Unavailable("receipt is invalid") from None
    return row["data"]


def _row_line(log_fd: int, seq: int) -> bytes | None:
    """The committed log line with ``seq``, found by binary search over byte offsets.

    A store validates that its rows carry seq 1, 2, ... in log order (after a header
    row without one), so a search costs about log2(size) small reads instead of a scan.
    """
    size = os.fstat(log_fd).st_size
    lo, hi = 0, size  # lo is a line start; the wanted line, if any, starts in [lo, hi)
    while lo < hi:
        mid = (lo + hi) // 2
        start = _line_start(log_fd, mid, lo, hi)
        if start is None:
            hi = mid
            continue
        end = _newline_after(log_fd, start, size)
        if end is None:  # a torn tail row is not committed
            if start == lo:
                return None
            hi = start
            continue
        found = _line_seq(log_fd, start, end)
        if found == seq:
            return _pread(log_fd, end - start, start)
        if found < seq:
            lo = end + 1
        elif start == lo:
            return None
        else:
            hi = start
    return None


def _pread(fd: int, length: int, offset: int) -> bytes:
    data = os.pread(fd, length, offset)
    if len(data) != length:
        raise OSError("receipt log shrank while reading")  # a concurrent torn-tail repair
    return data


def _newline_after(fd: int, position: int, limit: int) -> int | None:
    chunk = _CHUNK
    while position < limit:
        data = os.pread(fd, min(chunk, limit - position), position)
        if not data:
            return None
        if (found := data.find(b"\n")) >= 0:
            return position + found
        position += len(data)
        chunk = min(chunk * 2, _MAX_CHUNK)
    return None


def _line_start(fd: int, position: int, lo: int, hi: int) -> int | None:
    """The first line start in [position, hi); ``lo`` is a known line start."""
    if position == lo:
        return lo
    newline = _newline_after(fd, position - 1, hi - 1)
    return None if newline is None else newline + 1


def _line_seq(fd: int, start: int, end: int) -> int:
    # Rows are sorted-key JSON: the row's own seq is the last one, before its type.
    tail_start = max(start, end - _SEQ_TAIL)
    tail = _pread(fd, end - tail_start, tail_start)
    at = tail.rfind(b',"seq":')
    if at < 0:
        if start == 0:
            return 0  # the header row
        raise OSError("receipt log row has no seq")
    digits = re.match(rb"[0-9]+", tail[at + 7:])
    if digits is None:
        raise OSError("receipt log row has no seq")
    return int(digits.group())


def _checked(receipt: Mapping[str, Any], mirror: Mapping[str, Any]) -> Mapping[str, Any]:
    if (
        receipt.get("kind", "agent_completion") != "agent_completion"
        or receipt.get("child_instance_id") != mirror.get("child_instance_id")
        or receipt.get("display_only") is True
        or MIRROR_OF in receipt
    ):
        raise _Unavailable("receipt does not match")
    return receipt

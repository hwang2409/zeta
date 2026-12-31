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

import mmap
import os
import re
import threading
from collections import OrderedDict
from collections.abc import Mapping
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ...storage_format import ACCEPTED_KEY_SETS
from ..checkpoints import ConversationEntry, load_session_json
from ..child_notice import CHILD_DISPOSITION
from ..session_files import child_directory, open_session_file

if TYPE_CHECKING:
    from collections.abc import Iterator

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


_cache: OrderedDict[tuple[int, int, str, str], tuple[Mapping[str, Any], int]] = OrderedDict()
_cache_bytes = 0
_cache_lock = threading.Lock()


def _cached(key: tuple[int, int, str, str]) -> Mapping[str, Any] | None:
    with _cache_lock:
        hit = _cache.get(key)
        if hit is None:
            return None
        _cache.move_to_end(key)
        return hit[0]


def _remember(key: tuple[int, int, str, str], receipt: Mapping[str, Any], size: int) -> None:
    global _cache_bytes
    with _cache_lock:
        if key in _cache:
            return
        _cache[key] = (receipt, size)
        _cache_bytes += size
        while _cache_bytes > _CACHE_BYTES and _cache:
            _key, (_value, evicted) = _cache.popitem(last=False)
            _cache_bytes -= evicted


def valid_receipt_pointer(pointer: object) -> bool:
    return (
        isinstance(pointer, Mapping) and set(pointer) == MIRROR_OF_KEYS
        and type(pointer["session"]) is str and SESSION_PATTERN.fullmatch(pointer["session"]) is not None
        and type(pointer["id"]) is str and RECEIPT_ID_PATTERN.fullmatch(pointer["id"]) is not None
        and type(pointer["seq"]) is int and pointer["seq"] >= 1
    )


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
    key = (root.st_dev, root.st_ino, session, receipt_id)
    if (hit := _cached(key)) is not None:
        return _checked(hit, mirror)
    try:
        with ExitStack() as cleanup:
            directory_fd = root_fd
            for component in session.split("/"):
                directory_fd = cleanup.enter_context(child_directory(directory_fd, component))
            log_fd = open_session_file(directory_fd, "conversation.jsonl", os.O_RDONLY)
            cleanup.callback(os.close, log_fd)
            found = _find_row(log_fd, receipt_id, seq)
    except FileNotFoundError:
        raise _Unavailable("receipt session missing") from None
    except OSError:
        raise _Unavailable("receipt session unreadable") from None
    if found is None:
        raise _Unavailable("receipt not found")
    receipt, size = found
    from ._validation import validate_notification_data

    try:
        validate_notification_data(receipt)
    except ValueError:
        raise _Unavailable("receipt is invalid") from None
    checked = _checked(receipt, mirror)
    _remember(key, receipt, size)
    return checked


def _find_row(log_fd: int, receipt_id: str, seq: int) -> tuple[Mapping[str, Any], int] | None:
    size = os.fstat(log_fd).st_size
    if size == 0:
        return None
    # Rows are sorted-key JSON, so the row's own id follows its data object.
    needle = b',"id":"' + receipt_id.encode("ascii") + b'"'
    with mmap.mmap(log_fd, size, access=mmap.ACCESS_READ) as view:
        for start, end in _candidate_lines(view, needle):
            try:
                row = load_session_json(view[start:end])
            except ValueError:
                continue
            if isinstance(row, dict) and row.get("id") == receipt_id:
                if row.get("seq") != seq or row.get("type") != "notification":
                    return None
                data = row.get("data")
                return (data, end - start) if isinstance(data, dict) else None
    return None


def _candidate_lines(view: mmap.mmap, needle: bytes) -> Iterator[tuple[int, int]]:
    position = view.find(needle)
    while position >= 0:
        start = view.rfind(b"\n", 0, position) + 1
        end = view.find(b"\n", position)
        if end < 0:
            return  # a torn tail row is not committed
        yield start, end
        position = view.find(needle, end)


def _checked(receipt: Mapping[str, Any], mirror: Mapping[str, Any]) -> Mapping[str, Any]:
    if (
        receipt.get("kind", "agent_completion") != "agent_completion"
        or receipt.get("child_instance_id") != mirror.get("child_instance_id")
        or receipt.get("display_only") is True
        or MIRROR_OF in receipt
    ):
        raise _Unavailable("receipt does not match")
    return receipt

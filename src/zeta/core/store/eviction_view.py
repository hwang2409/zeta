"""Stored eviction views: inline lists or zlib blobs with a bounded delta base.

An eviction marker stores its exact replacement view. Rows written below the
``EVICTION_VIEW_ZLIB`` epoch keep the inline ``view`` list. Later rows store
``view_zlib`` (base64 of zlib-6 of ``encode_json(items)``) and, for a delta,
``view_base``: the id of the replaced evict marker. A delta lists every seq of
the view in order; ``{"seq": s}`` stands for the base's item with that seq.

``eviction_view_items`` is the only reader of the stored forms. It fails
closed: any bad blob, base, ref, or depth gives ``None`` (an invalid view),
never a partial list.
"""

from __future__ import annotations

import base64
import binascii
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ...agent.receipt import encode_json
from ...protocol.types import Message
from ...storage_format import StorageFormatError, reject_unknown_keys
from ..checkpoints import ConversationEntry, load_session_json

MAX_VIEW_ZLIB_BYTES = 16 * 1024 * 1024
MAX_VIEW_INFLATED_BYTES = 64 * 1024 * 1024
MAX_VIEW_BASE_DEPTH = 4

type ViewItems = tuple[Mapping[str, Any], ...]


@dataclass(frozen=True, slots=True)
class StoredEvictionView:
    """A planned view in its stored form; the blob resolves to ``items``' encoded bytes."""

    view_zlib: str
    view_base: str | None
    items: ViewItems
    depth: int


def eviction_view_items(
    entry: ConversationEntry, branch: Sequence[ConversationEntry]
) -> ViewItems | None:
    """The marker's exact view items, or ``None`` when the stored view is unusable.

    ``branch`` holds the rows the caller reads; a delta's base chain must be in it.
    """
    resolved = _resolved(entry, branch)
    return None if resolved is None else resolved[0]


def stored_eviction_view(
    view: Sequence[Mapping[str, Any]],
    replaces: Sequence[str],
    branch: Sequence[ConversationEntry],
) -> StoredEvictionView:
    """Encode a planned view for storage; off the event loop.

    A delta is written only when its base is the single replaced evict marker,
    stores a blob, resolves within the depth bound, and the encoded delta
    resolves to exactly the planned view's bytes. Otherwise the view is full.
    """
    planned = encode_json(list(view))
    by_id = _compaction_rows(branch)
    bases = [by_id[marker_id] for marker_id in replaces if _is_evict(by_id.get(marker_id))]
    if len(bases) == 1 and "view_zlib" in bases[0].data:
        base = bases[0]
        resolved = _resolved(base, branch)
        if resolved is not None and resolved[1] < MAX_VIEW_BASE_DEPTH:
            base_bytes = {item["seq"]: encode_json(item["message"]) for item in resolved[0]}
            delta = [
                {"seq": item["seq"]}
                if base_bytes.get(item["seq"]) == encode_json(item["message"])
                else item
                for item in view
            ]
            blob = _deflate(delta)
            stored = _inflate(blob)
            merged = None if stored is None else _merge(stored, resolved[0])
            if merged is not None and encode_json(merged) == planned:
                return StoredEvictionView(blob, base.id, tuple(view), resolved[1] + 1)
    return StoredEvictionView(_deflate_bytes(planned), None, tuple(view), 0)


def remember_resolved_view(entry: ConversationEntry, stored: StoredEvictionView) -> None:
    """Hold the committed marker's planned items as its resolved view.

    The live turn already uses these objects, as an inline row's payload does
    until the store is reopened; a reopen resolves the stored bytes.
    """
    object.__setattr__(
        entry, "resolved_view", (entry.data["view_zlib"], stored.view_base, (stored.items, stored.depth))
    )


def stored_view_length(data: Mapping[str, Any]) -> int:
    """Item count of a stored view without its base (deltas list every seq)."""
    view = data.get("view")
    if isinstance(view, list):
        return len(view)
    items = _inflate(data.get("view_zlib"))
    return 0 if items is None else len(items)


def drop_resolved_view(entry: ConversationEntry) -> None:
    """Release a replaced marker's resolved items; only a live marker keeps them."""
    if entry.resolved_view is not None:
        object.__setattr__(entry, "resolved_view", None)


def _resolved(
    entry: ConversationEntry, branch: Sequence[ConversationEntry]
) -> tuple[ViewItems, int] | None:
    data = entry.data
    view = data.get("view")
    if "view_zlib" not in data:
        return (tuple(view), 0) if isinstance(view, list) else None
    blob, base_id = data["view_zlib"], data.get("view_base")
    cached = entry.resolved_view
    if cached is not None and cached[0] is blob and cached[1] == base_id:
        return cached[2]
    result = _resolve(entry, _compaction_rows(branch), 0)
    if result is not None and not _messages_decode(result[0]):
        result = None
    # The cache holds one marker's items; the store drops it once the marker is replaced.
    object.__setattr__(entry, "resolved_view", (blob, base_id, result))
    return result


def _resolve(
    entry: ConversationEntry, by_id: Mapping[str, ConversationEntry], depth: int
) -> tuple[ViewItems, int] | None:
    data = entry.data
    items = _inflate(data.get("view_zlib"))
    if items is None or "view" in data:
        return None
    base_id = data.get("view_base")
    if base_id is None:
        if any("message" not in item for item in items):
            return None
        return tuple(items), depth
    base = by_id.get(base_id)
    replaces = data.get("replaces")
    if (
        depth >= MAX_VIEW_BASE_DEPTH
        or not isinstance(replaces, list)
        or base_id not in replaces
        or not _is_evict(base)
    ):
        return None
    resolved = _resolve(base, by_id, depth + 1)
    if resolved is None:
        return None
    merged = _merge(items, resolved[0])
    return None if merged is None else (merged, resolved[1])


def _merge(
    items: Sequence[Mapping[str, Any]], base: Sequence[Mapping[str, Any]]
) -> ViewItems | None:
    by_seq = {item["seq"]: item for item in base}
    merged = []
    for item in items:
        if "message" not in item:
            item = by_seq.get(item["seq"])
            if item is None:
                return None
        merged.append(item)
    return tuple(merged)


def _inflate(blob: object) -> list[dict[str, Any]] | None:
    if type(blob) is not str or not blob or len(blob) > MAX_VIEW_ZLIB_BYTES:
        return None
    try:
        inflater = zlib.decompressobj()
        raw = inflater.decompress(base64.b64decode(blob, validate=True), MAX_VIEW_INFLATED_BYTES)
        if inflater.unconsumed_tail or inflater.unused_data or not inflater.eof:
            return None
        items = load_session_json(raw)
    except (binascii.Error, ValueError, zlib.error):
        return None
    if type(items) is not list or not items:
        return None
    try:
        for item in items:
            if type(item) is not dict:
                return None
            reject_unknown_keys(item, "eviction_view_item")
            if type(item.get("seq")) is not int or ("message" in item and type(item["message"]) is not dict):
                return None
    except StorageFormatError:
        return None
    return items


def _messages_decode(items: ViewItems) -> bool:
    try:
        for item in items:
            Message.from_dict(item["message"])
    except (KeyError, TypeError, ValueError):
        return False
    return True


def _deflate(items: Sequence[Mapping[str, Any]]) -> str:
    return _deflate_bytes(encode_json(list(items)))


def _deflate_bytes(raw: bytes) -> str:
    return base64.b64encode(zlib.compress(raw, 6)).decode("ascii")


def _compaction_rows(branch: Sequence[ConversationEntry]) -> dict[str, ConversationEntry]:
    return {row.id: row for row in branch if row.type == "compaction"}


def _is_evict(entry: ConversationEntry | None) -> bool:
    return entry is not None and entry.type == "compaction" and entry.data.get("kind") == "evict"

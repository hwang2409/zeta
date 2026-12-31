"""Physical record validation for retained usage, without a resident store."""

from __future__ import annotations

import os
from collections.abc import Iterator
from dataclasses import dataclass

from ..core.checkpoints import (
    CheckpointForkMixin,
    ConversationEntry,
    ConversationIntegrityError,
    load_session_json,
)
from ..core.checkpoints.entry_types import validate_conversation_entry
from ..core.store import SCHEMA
from ..core.transcript_recovery.stream import TranscriptStream


@dataclass
class _RecordContext(CheckpointForkMixin):
    # The shared record validators need the session ID and the checkpoint/fork
    # payload validator; they do not need a resident store or an active branch.
    session_id: str


def physical_entries(fd: int, stat: os.stat_result, session_id: str) -> Iterator[ConversationEntry]:
    """Read the caller's size-capped source; do not replay branch/runtime state.

    Exhaust the iterator and confirm that the pinned generation is still
    current before publishing any projected facts.
    """
    source = TranscriptStream(fd, stat)
    rows = iter(source.rows())
    first = next(rows, None)
    if first is None or not first.terminated:
        raise ConversationIntegrityError("missing transcript header")
    header = load_session_json(first.data)
    data = header.get("data") if isinstance(header, dict) and header.get("type") == "header" else None
    if not isinstance(data, dict) or data.get("schema") != SCHEMA or data.get("session_id") != session_id:
        raise ConversationIntegrityError("invalid transcript header")

    context = _RecordContext(session_id)
    seen: dict[str, int] = {}
    for row in rows:
        if not row.terminated:
            raise ConversationIntegrityError("unterminated transcript record")
        raw = load_session_json(row.data)
        if not isinstance(raw, dict):
            raise ConversationIntegrityError("invalid transcript record")
        entry = ConversationEntry.from_dict(raw)
        if (
            entry.seq != row.row_number - 1
            or entry.id in seen
            or (entry.parent_id is None and seen)
            or (entry.parent_id is not None and entry.parent_id not in seen)
        ):
            raise ConversationIntegrityError("invalid physical record links")
        validate_conversation_entry(context, entry)
        if entry.type == "fork" and (
            entry.parent_id != entry.data["from_entry_id"]
            or seen.get(entry.data["from_entry_id"]) != entry.data["from_seq"]
        ):
            raise ConversationIntegrityError("invalid fork location")
        seen[entry.id] = entry.seq
        yield entry
    source.finish_digest()

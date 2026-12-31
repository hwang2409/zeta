"""Public owner facts in the disposable history index.

A staged message can own a batch. Its immutable row ID is the sole lookup key.
"""

from __future__ import annotations

import json
from collections import defaultdict
from itertools import batched
from typing import TYPE_CHECKING

from . import _ROW, ASSOCIATED_EVENT, STAGED_CONTEXT

if TYPE_CHECKING:
    import sqlite3
    from collections.abc import Callable, Iterable

    from ...checkpoints import ConversationEntry
    from .fold import AssociationFold


def affects_ownership(entry: ConversationEntry) -> bool:
    return entry.type in {_ROW, 'notification_ack'} or (
        entry.type == 'message' and STAGED_CONTEXT in (entry.data['message'].get('metadata') or {})
    )


def requires_rebuild(
    entries: Iterable[ConversationEntry], proves_no_registrations: Callable[[], bool],
) -> bool:
    has_ack = False
    for entry in entries:
        if entry.type == 'notification_ack':
            has_ack = True
        elif affects_ownership(entry):
            return True
    # An ack can consume an existing registration, but it cannot create one.
    # Use the pinned fact from physical ingestion, not a negative cache lookup.
    return has_ack and not proves_no_registrations()


def public_entry_data(kind: str, data: dict) -> dict:
    if kind == _ROW:
        return {}  # Registry rows never render their private receipt data.
    if kind == 'message' and STAGED_CONTEXT in (data['message'].get('metadata') or {}):
        # Keep the staged identities for v1 projection, not the private provider frame.
        return {**data, 'message': {**data['message'], 'content': []}}
    return data


def discussion_message(message: dict, *, fleet: bool) -> dict:
    """Preserve the notice body, not the source session's delivery or private context."""
    metadata = message.get("metadata", {})
    if not fleet and STAGED_CONTEXT not in metadata:
        return message
    result = {**message, "metadata": {
        key: value for key, value in metadata.items()
        if key not in {STAGED_CONTEXT, "zeta.step_delivery"}
    }}
    if STAGED_CONTEXT in metadata:
        from ....protocol.host_context import without_notification_frame

        block, = message["content"]
        result["content"] = [{**block, "text": without_notification_frame(block["text"])}]
    return result


def create_table(connection: sqlite3.Connection) -> None:
    connection.execute(
        'CREATE TABLE IF NOT EXISTS association_owners ('
        'owner_row_id TEXT PRIMARY KEY REFERENCES entries(id), facts TEXT NOT NULL)'
    )


def write_owners(connection: sqlite3.Connection, fold: AssociationFold) -> None:
    owners = defaultdict(list)
    for owner in fold.consumed_by_registration.values():
        owners[owner.owner_row_id].append({
            'registration_row_id': owner.registration_row_id,
            'owner_kind': owner.owner_kind,
            **owner.item(),
        })
    connection.executemany(
        'INSERT INTO association_owners(owner_row_id,facts) VALUES (?,?)',
        ((row_id, json.dumps(facts, ensure_ascii=False)) for row_id, facts in owners.items()),
    )


def read_owners(
    connection: sqlite3.Connection, groups: Iterable[Iterable[ConversationEntry]],
) -> dict[str, dict]:
    result = {}
    ids = (entry.id for group in groups for entry in group if affects_ownership(entry))
    # Prepare against the schema even on an empty page.
    connection.execute("SELECT owner_row_id, facts FROM association_owners LIMIT 0")
    for batch in batched(ids, 512):
        placeholders = ','.join('?' * len(batch))
        for owner_id, facts in connection.execute(
            f'SELECT owner_row_id,facts FROM association_owners WHERE owner_row_id IN ({placeholders})', batch,
        ):
            try:
                items = [
                    {key: fact[key] for key in ('correlation_key', 'work', 'source')}
                    for fact in json.loads(facts)
                ]
            except (TypeError, KeyError) as exc:
                raise ValueError("malformed association owner facts") from exc
            if not 1 <= len(items) <= 256:
                raise ValueError("invalid association owner batch")
            result[owner_id] = {'items': items}
    return result


def history_row(owner_id: str, data: dict) -> dict:
    return {'id': f'{owner_id}:{ASSOCIATED_EVENT}', 'role': 'system', 'event': ASSOCIATED_EVENT, 'data': data}

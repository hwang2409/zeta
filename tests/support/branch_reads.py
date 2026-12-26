
"""test-only readers for the store's public row-reference interface."""

import copy

from zeta.core.checkpoints import ConversationEntry
from zeta.core.store import ConversationStore
from zeta.core.store.eviction_view import eviction_view_items
from zeta.protocol.types import Message, MessageRole


def branch_entries(store: ConversationStore) -> list[ConversationEntry]:
    return [copy.deepcopy(store.entry(ref)) for ref in store.branch_refs()]


def resident_entries(store: ConversationStore) -> list[ConversationEntry]:
    return [copy.deepcopy(store.entry(ref)) for ref in store.resident_refs()]


def marker_view(store: ConversationStore, marker: ConversationEntry) -> list[dict]:
    """The marker's resolved eviction view items, read through the production decoder."""
    items = eviction_view_items(marker, branch_entries(store))
    assert items is not None, f"marker {marker.id} has no resolvable view"
    return list(items)


def branch_messages(store: ConversationStore) -> list[Message]:
    return [
        Message.from_dict(entry.data["message"])
        for entry in branch_entries(store)
        if entry.type == "message"
    ]


def ends_between_turns(store: ConversationStore) -> bool:
    """Whether the branch tip closes a turn: no unanswered prompt or open tool call."""
    messages = branch_messages(store)
    return not store.has_outstanding_tool_calls() and (
        not messages or messages[-1].role is not MessageRole.USER
    )

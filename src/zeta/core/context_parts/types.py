"""Internal values produced while assembling one provider context."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ...context_eviction.notification_lanes import BundleIdentities
from ...protocol.types import Message
from ..store import ConversationEntry
from ..store.eviction_view import StoredEvictionView

if TYPE_CHECKING:
    from .eviction_sources import EvictionSources


@dataclass(frozen=True, slots=True)
class AssembledContext:
    messages: list[Message]
    token_count: int
    compacted: bool = False


@dataclass(frozen=True, slots=True)
class _ContextItem:
    entry: ConversationEntry | None
    message: Message
    fixed: bool = False
    # A resident stored value whose content alone determines `message`, so its
    # token count can be reused on later turns.
    count_source: object | None = None
    pinned_source_seq: int | None = None

    @property
    def source_seq(self) -> int:
        """The transcript row this message stands for; requires an entry."""
        seq = self.message.metadata.get("source_seq", self.pinned_source_seq)
        return int(self.entry.seq if seq is None else seq)


@dataclass(frozen=True, slots=True)
class _AssemblyPreparation:
    items: list[_ContextItem]
    result_seqs: dict[int, int]
    boundary: int
    system_messages: list[Message]
    latest_user: int | None
    committed_messages: list[Message]
    committed_tokens: int
    all_messages: list[Message]
    context: AssembledContext
    should_compact: bool
    adaptive_tail: bool
    pinned_user: _ContextItem | None
    prefix_has_uncompacted_items: bool
    active_source_seqs: frozenset[int]
    pinned_source_seqs: Mapping[str, int | None]
    notification_bundles: tuple[BundleIdentities | None, ...]
    sources: EvictionSources


@dataclass(frozen=True, slots=True)
class _EvictionPlan:
    outcome: str
    context: AssembledContext | None = None
    source_start: int | None = None
    source_end: int | None = None
    replaces: tuple[str, ...] = ()
    pinned_message: Message | None = None
    view: tuple[Mapping[str, Any], ...] = ()
    telemetry: Mapping[str, Any] | None = None
    fact_floor: Mapping[str, Any] | None = None
    stored_view: StoredEvictionView | None = None  # replaces the inline view at the zlib-view epoch

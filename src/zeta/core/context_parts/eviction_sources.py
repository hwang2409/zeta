"""Branch message rows an eviction plan rebuilds receipts from, read on demand."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence

from ...context_eviction.source_messages import SourceMessages
from ...protocol.types import Message, ToolCall, ToolUseContent
from ..store import ConversationEntry
from ..store._rows import RowRef
from .markers import ProjectionCache

# Tool call ids of a message row, by row-ref identity. Rows are immutable, so an
# entry stays exact while its ref object lives.
CallRows = dict[int, tuple[RowRef, tuple[str, ...]]]
Loaded = Mapping[int, tuple[object, ConversationEntry]]


def _call_ids(entry: ConversationEntry) -> tuple[str, ...]:
    return tuple(
        block["tool_call"]["id"]
        for block in entry.data["message"].get("content", ())
        if block.get("type") == "tool_use"
    )


class EvictionSources(SourceMessages):
    """Stored messages of the message rows in ``refs``.

    A row in ``loaded`` comes from the projection cache. Any other row is read
    through ``read`` (an off-owner-thread row reader) only when a plan asks for
    it, once per plan. ``call_rows`` keeps each row's call ids across plans, so
    only the first plan that needs calls of unloaded rows reads them all.
    """

    def __init__(
        self,
        refs: Sequence[RowRef],
        loaded: Loaded,
        projections: ProjectionCache,
        call_rows: CallRows,
        read: Callable[[Sequence[RowRef]], Iterable[ConversationEntry]],
    ) -> None:
        self._refs = refs
        self._loaded = loaded
        self._projections = projections
        self._call_rows = call_rows
        self._read = read
        self._excluded: frozenset[int] = frozenset()
        self._by_seq_cache: dict[int, RowRef] | None = None
        self._messages: dict[int, Message] = {}

    def without(self, seqs: Iterable[int]) -> EvictionSources:
        """A view without ``seqs``; it shares the rows this plan already read."""
        view = EvictionSources(
            self._refs, self._loaded, self._projections, self._call_rows, self._read
        )
        view._excluded = self._excluded | frozenset(seqs)
        view._by_seq_cache = self._by_seq()
        view._messages = self._messages
        return view

    def _by_seq(self) -> dict[int, RowRef]:
        if self._by_seq_cache is None:
            self._by_seq_cache = {ref.seq: ref for ref in self._refs if ref.type == "message"}
        return self._by_seq_cache

    def _entry(self, ref: RowRef) -> ConversationEntry | None:
        hit = self._loaded.get(id(ref))
        return hit[1] if hit is not None and hit[0] is ref else None

    def __contains__(self, seq: object) -> bool:
        return seq in self._by_seq() and seq not in self._excluded

    def __iter__(self) -> Iterator[int]:
        return (seq for seq in self._by_seq() if seq not in self._excluded)

    def __len__(self) -> int:
        return sum(1 for _ in self)

    def __getitem__(self, seq: int) -> Message:
        return self.many((seq,))[seq]

    def many(self, seqs: Iterable[int]) -> dict[int, Message]:
        seqs = list(seqs)
        missing: list[RowRef] = []
        for seq in seqs:
            if seq not in self:
                raise KeyError(seq)
            if seq in self._messages:
                continue
            ref = self._by_seq()[seq]
            entry = self._entry(ref)
            if entry is None:
                missing.append(ref)
            else:
                self._messages[seq] = self._projections.stored_message(entry)
        for entry in self._read(missing):
            self._messages[entry.seq] = Message.from_dict(entry.data["message"])
        return {seq: self._messages[seq] for seq in seqs}

    def calls(self, ids: Iterable[str]) -> dict[str, ToolCall]:
        wanted = set(ids)
        if not wanted:
            return {}
        last: dict[str, int] = {}
        for seq, call_ids in self._row_call_ids():
            if seq not in self._excluded:
                last.update((call_id, seq) for call_id in call_ids if call_id in wanted)
        rows = self.many(sorted(set(last.values())))
        calls: dict[str, ToolCall] = {}
        for seq, message in rows.items():
            for block in message.content:
                if isinstance(block, ToolUseContent) and last.get(block.tool_call.id) == seq:
                    calls[block.tool_call.id] = block.tool_call
        return calls

    def _row_call_ids(self) -> list[tuple[int, tuple[str, ...]]]:
        """(seq, call ids) of every row in scope, in branch order."""
        unknown: list[RowRef] = []
        for ref in self._by_seq().values():
            hit = self._call_rows.get(id(ref))
            if hit is not None and hit[0] is ref:
                continue
            entry = self._entry(ref)
            if entry is None:
                unknown.append(ref)
            else:
                self._call_rows[id(ref)] = (ref, _call_ids(entry))
        for entry, ref in zip(self._read(unknown), unknown, strict=True):
            self._call_rows[id(ref)] = (ref, _call_ids(entry))
        return [(ref.seq, self._call_rows[id(ref)][1]) for ref in self._by_seq().values()]

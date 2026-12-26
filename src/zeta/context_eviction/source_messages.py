"""The stored source messages a deterministic eviction rebuilds receipts from."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Iterable, Iterator, Mapping

from ..protocol.types import Message, ToolCall


def result_call_ids(messages: Iterable[Message]) -> set[str]:
    return {
        message.tool_result.tool_call_id
        for message in messages
        if message.tool_result is not None
    }


class SourceMessages(Mapping[int, Message]):
    """Active-branch source messages by seq, and the tool calls they hold.

    ``calls`` answers as if every source message were scanned, so a caller asks
    only for the call ids it looks up. An implementation may read rows lazily.
    """

    @classmethod
    def of(cls, messages: Mapping[int, Message]) -> SourceMessages:
        return messages if isinstance(messages, SourceMessages) else _MappedSources(messages)

    def many(self, seqs: Iterable[int]) -> dict[int, Message]:
        """The messages of ``seqs``, in one read where rows are not loaded."""
        return {seq: self[seq] for seq in seqs}

    def without(self, seqs: Iterable[int]) -> SourceMessages:
        """These sources without ``seqs``."""
        dropped = set(seqs)
        return _MappedSources({seq: self[seq] for seq in self if seq not in dropped})

    @abstractmethod
    def calls(self, ids: Iterable[str]) -> dict[str, ToolCall]:
        """The source call of each id, from the last source message holding it."""


class _MappedSources(SourceMessages):
    def __init__(self, messages: Mapping[int, Message]) -> None:
        self._messages = messages
        self._calls: dict[str, ToolCall] | None = None

    def __getitem__(self, seq: int) -> Message:
        return self._messages[seq]

    def __contains__(self, seq: object) -> bool:
        return seq in self._messages

    def __iter__(self) -> Iterator[int]:
        return iter(self._messages)

    def __len__(self) -> int:
        return len(self._messages)

    def calls(self, ids: Iterable[str]) -> dict[str, ToolCall]:
        if self._calls is None:
            from . import _tool_calls

            self._calls = _tool_calls(list(self._messages.values()))
        return {call_id: self._calls[call_id] for call_id in ids if call_id in self._calls}

"""Read-only compaction pressure measurement using production context accounting."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ...context_accounting import cooperative_call
from ...protocol.types import Message
from ..store import ConversationEntry

if TYPE_CHECKING:
    from ..context import ContextAssembler


@dataclass(frozen=True, slots=True)
class CompactionPressure:
    fixed_floor_tokens: int
    pressured_context_tokens: int


class NoCompactionPressure(ValueError):
    """A projected context has no compactible pressure."""


def _account_pressure(
    assembler: ContextAssembler,
    branch: Sequence[ConversationEntry],
    pressure: Sequence[dict[str, Any]],
    source_seqs: frozenset[int],
    pinned: Mapping[str, int | None],
    prompt: Message,
) -> CompactionPressure:
    projected = list(branch)
    for data in pressure:
        previous = projected[-1] if projected else None
        seq = previous.seq + 1 if previous else 1
        projected.append(ConversationEntry(
            seq, f"projected-pressure-{seq}", previous.id if previous else None,
            previous.lane if previous else "main", "message", data,
        ))
    items = assembler._visible_items(projected, active_source_seqs=source_seqs, pinned_source_seqs=pinned)
    system = assembler._system_prompt_message(system_prompt=prompt)
    system_messages = [] if system is None else [system]
    minimum = assembler._minimum_tail_boundary(items)
    while minimum > 0 and not assembler._is_valid_tail_boundary(items, minimum):
        minimum -= 1
    committed = assembler._committed_messages(items, minimum, system_messages, assembler._latest_user_index(items))
    floor = assembler._count(committed)
    full = assembler._count([*system_messages, *(item.message for item in items)])
    return CompactionPressure(floor, full)


async def measure_compaction_pressure(
    assembler: ContextAssembler, pressure_messages: Sequence[Message],
) -> CompactionPressure:
    pressure = tuple({"message": message.to_dict()} for message in pressure_messages)
    if not pressure:
        raise ValueError("pressure messages are required")

    store = assembler.store
    while True:
        head = store.active_branch_head_id()
        generation, prompt = assembler._prompt_state()
        refs = store.branch_refs()
        branch = await asyncio.to_thread(lambda refs=refs: tuple(store.stream_rows(refs)))
        if store.active_branch_head_id() != head:
            continue
        source_seqs = frozenset(store.context_source_seqs())
        pinned = {
            row.id: store.pinned_source_seq(row) for row in branch
            if row.type == "compaction" and row.data.get("pinned_message") is not None
        }
        measured = await asyncio.to_thread(
            cooperative_call, _account_pressure, assembler, branch, pressure, source_seqs, pinned, prompt,
        )
        if store.active_branch_head_id() != head or assembler._prompt_state()[0] != generation:
            continue
        break
    if not 0 <= measured.fixed_floor_tokens < measured.pressured_context_tokens:
        raise NoCompactionPressure("projected context has no compactible pressure")
    return measured

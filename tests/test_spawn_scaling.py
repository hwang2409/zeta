"""Per-spawn cost stays flat as one parent spawns many background children."""

from __future__ import annotations

import asyncio
import copy
import os
import stat
import statistics
import time

import pytest

from tests.support.owned import await_or_fail
from zeta.core.store import ConversationStore, _rows, _session_state
from zeta.protocol.types import (
    CompletionBackend,
    Message,
    MessageOrigin,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
    ToolCall,
    ToolUseContent,
)
from zeta.providers.completion import owned_completion
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog

_PARENT_PROMPT = "spawn the fan-out"
_BATCH = 10


def _markers_in(value: object) -> int:
    """Count child markers (the only state dicts naming a child session path) inside a value."""

    if type(value) is dict:
        if "child_session_path" in value:
            return 1
        return sum(_markers_in(item) for item in value.values())
    if type(value) in (list, tuple):
        return sum(_markers_in(item) for item in value)
    return 0


class _Counters:
    def __init__(self) -> None:
        self.parent_inode: int | None = None
        self.parent_dir: str | None = None
        self.values = {"publishes": 0, "parses": 0, "copies": 0, "decodes": 0, "parent_fsyncs": 0}

    def in_parent_store(self, fd: int) -> bool:
        """True for the parent session dir or a file directly in it; agents/ is the child side."""

        if self.parent_dir is None:
            return False
        status = os.fstat(fd)
        parent = os.stat(self.parent_dir)
        if status.st_dev != parent.st_dev:
            return False
        if status.st_ino == parent.st_ino:
            return True
        return stat.S_ISREG(status.st_mode) and any(
            entry.inode() == status.st_ino for entry in os.scandir(self.parent_dir)
        )

    def snapshot(self) -> dict[str, int]:
        return dict(self.values)


class _FanOutBackend(CompletionBackend):
    """Parent turns each ask for ten background children; children block in their first call."""

    model, provider = "gpt-5.6-sol", "codex"

    def __init__(self, counters: _Counters, spawns: int) -> None:
        self.counters = counters
        self.spawns = spawns
        self.batches: list[tuple[float, dict[str, int]]] = []
        self.release = asyncio.Event()
        self.next_child = 0

    @owned_completion
    async def complete(self, messages, tool_schemas):
        texts = [
            block.text
            for message in messages
            if message.role is MessageRole.USER
            for block in message.content
            if isinstance(block, TextContent)
        ]
        if _PARENT_PROMPT in texts:
            self.batches.append((time.perf_counter(), self.counters.snapshot()))
            calls = []
            while self.next_child < self.spawns and len(calls) < _BATCH:
                index = self.next_child
                self.next_child += 1
                calls.append(
                    ToolCall(
                        f"spawn-{index}",
                        "agent",
                        {"prompt": f"child task {index}", "description": f"child {index}", "background": True},
                    )
                )
            blocks = [ToolUseContent(call) for call in calls] if calls else [TextContent("done")]
        else:
            await asyncio.wait_for(self.release.wait(), 600)
            blocks = [TextContent("child done")]
        yield StreamEvent(StreamEventType.MESSAGE_START)
        for block in blocks:
            yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=block)
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(role=MessageRole.ASSISTANT, content=blocks),
            data={},
        )


async def _fan_out(tmp_path, monkeypatch, spawns: int) -> list[dict[str, float]]:
    """Spawn through the public `agent` tool; return per-spawn counters and milliseconds per batch.

    A batch is the ten `agent` calls of one parent turn. They run concurrently, so a per-spawn
    cost is the wall time between two parent model calls divided by ten (as the bench measures).
    """

    counters = _Counters()
    real_deepcopy = copy.deepcopy

    def counting_deepcopy(value, memo=None):
        counters.values["copies"] += _markers_in(value)
        return real_deepcopy(value, memo)

    real_write = _session_state.write_session_file

    def counting_write(directory_fd, name, data):
        if name == "session_state.json" and os.fstat(directory_fd).st_ino == counters.parent_inode:
            counters.values["publishes"] += 1
        return real_write(directory_fd, name, data)

    real_parse = ConversationStore._parse_session_state

    def counting_parse(self, value):
        if os.fstat(self.directory_fd).st_ino == counters.parent_inode:
            counters.values["parses"] += 1
        return real_parse(self, value)

    real_decode = _rows.ResidentRows._decode

    def counting_decode(self, fd, ref):
        counters.values["decodes"] += 1
        return real_decode(self, fd, ref)

    real_fsync = os.fsync

    def counting_fsync(fd):
        if counters.in_parent_store(fd):
            counters.values["parent_fsyncs"] += 1
        return real_fsync(fd)

    monkeypatch.setattr(copy, "deepcopy", counting_deepcopy)
    # test-contract: complexity count parent-store fsyncs, the durable cost of one parent write.
    monkeypatch.setattr(os, "fsync", counting_fsync)
    monkeypatch.setattr(_session_state, "write_session_file", counting_write)
    # test-contract: complexity count state parses and row decodes, the per-spawn work that grew.
    monkeypatch.setattr(ConversationStore, "_parse_session_state", counting_parse)
    # test-contract: complexity count row decodes, the per-spawn work that grew.
    monkeypatch.setattr(_rows.ResidentRows, "_decode", counting_decode)

    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    backend = _FanOutBackend(counters, spawns)
    store = await asyncio.to_thread(
        ConversationStore, os.environ["ZETA_HOME"] + "/sessions", cwd=project
    )
    try:
        counters.parent_inode = os.fstat(store.directory_fd).st_ino
        counters.parent_dir = str(store.session_dir)
        loop = AgentLoop(
            backend, store, skill_catalog=SkillCatalog.empty(), max_turns=spawns // _BATCH + 3,
        )
        try:

            async def drive() -> None:
                async for _event in loop.run_turn(_PARENT_PROMPT, origin=MessageOrigin.USER):
                    pass

            await await_or_fail(drive(), timeout=600, what="parent fan-out turn")
            assert backend.next_child == spawns
            assert len(store.agent_children()) == spawns
        finally:
            backend.release.set()
            await await_or_fail(loop.close(), timeout=300, what="close the fan-out parent")
    finally:
        store.close()
    return [
        {"ms": (end - start) * 1000 / _BATCH}
        | {key: (after[key] - before[key]) / _BATCH for key in before}
        for (start, before), (end, after) in zip(
            backend.batches, backend.batches[1:spawns // _BATCH + 1], strict=False
        )
    ]


@pytest.mark.asyncio
async def test_each_background_spawn_publishes_the_parent_state_once(tmp_path, monkeypatch) -> None:
    per_spawn = await _fan_out(tmp_path, monkeypatch, 30)

    assert [batch["publishes"] for batch in per_spawn] == [1.0, 1.0, 1.0], per_spawn
    fsyncs = [batch["parent_fsyncs"] for batch in per_spawn]
    assert fsyncs == [fsyncs[0]] * 3, f"parent store fsyncs per spawn changed: {per_spawn}"


@pytest.mark.asyncio
async def test_per_spawn_cost_does_not_grow_with_live_children(tmp_path, monkeypatch) -> None:
    per_spawn = await _fan_out(tmp_path, monkeypatch, 400)

    early, late = per_spawn[4], per_spawn[39]
    # One parent state write and one parent state parse per spawn, at 40 and at 390 live children.
    assert (early["publishes"], late["publishes"]) == (1.0, 1.0), (early, late)
    assert (early["parses"], late["parses"]) == (1.0, 1.0), (early, late)
    assert late["copies"] <= early["copies"] + 1, f"marker copies per spawn grew: {early} -> {late}"
    # Parent store fsyncs (its dir and top-level files, not agents/): 4 per spawn plus 1 per parent
    # turn, at 40 and at 390 live children (8.1 before the one-write spawn).
    assert (early["parent_fsyncs"], late["parent_fsyncs"]) == (4.1, 4.1), (early, late)
    # One batch is one sample; five batches (50 spawns) each side keep one slow turn from deciding.
    early_ms = statistics.median(batch["ms"] for batch in per_spawn[4:9])
    late_ms = statistics.median(batch["ms"] for batch in per_spawn[35:40])
    # Loose bound for loaded runners: measured 1.7x-2.9x here, 9.4x before the append-path slice.
    assert late_ms <= 4 * early_ms, f"per-spawn {early_ms:.1f} ms at 40-89 vs {late_ms:.1f} ms at 350-399"

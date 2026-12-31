"""Measure what a live root retains after real child runtimes have closed."""

from __future__ import annotations

import asyncio
import gc
import subprocess
import sys
import tracemalloc
import weakref
from pathlib import Path

import pytest

from tests.support.fake_backend import FakeBackend, OfflineBackend
from tests.support.owned import await_or_fail, hang_guard
from zeta.agent import runner
from zeta.core.store import ConversationStore
from zeta.protocol.types import (
    Message,
    MessageRole,
    StreamEvent,
    StreamEventType,
    TextContent,
)
from zeta.providers.completion import owned_completion
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog

_CHILDREN = 12
_PAYLOAD_BYTES = 48 * 1024
_PAYLOAD_LINE = "synthetic child completion for a memory ownership test.\n"


class _SyntheticChild(OfflineBackend):
    @owned_completion
    async def complete(self, messages, tool_schemas):
        # Make a new text object per child, owned by its normal transcript.
        block = TextContent((_PAYLOAD_LINE * (_PAYLOAD_BYTES // len(_PAYLOAD_LINE) + 1))[:_PAYLOAD_BYTES])
        yield StreamEvent(StreamEventType.MESSAGE_START)
        yield StreamEvent(StreamEventType.MESSAGE_UPDATE, content=block)
        yield StreamEvent(
            StreamEventType.MESSAGE_END,
            message=Message(role=MessageRole.ASSISTANT, content=[block]),
        )


@pytest.mark.platform
def test_completed_children_are_collectible_while_root_remains_open(tmp_path, capsys):
    # pytest's resource safety net deliberately retains every runtime owner for
    # teardown. Measure in a fresh process that owns and closes its own root.
    run = subprocess.run(
        [sys.executable, "-m", "tests.test_child_runtime_retirement", str(tmp_path)],
        cwd=Path(__file__).resolve().parents[1],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=hang_guard(45),
        check=False,
    )
    with capsys.disabled():
        print(run.stdout, end="")
    assert run.returncode == 0, run.stdout


async def _measure(store: ConversationStore, monkeypatch: pytest.MonkeyPatch) -> None:
    # test-contract: seam replace provider I/O, not child runtime or storage.
    monkeypatch.setattr(runner, "resolve_child_backend", lambda *_a, **_kw: (_SyntheticChild(), None))
    build = runner._build_child_loop
    children = []
    stores = []
    task_registries = []
    transcripts = []

    async def record_child(*args, **kwargs):
        child, policy = await build(*args, **kwargs)
        children.append(weakref.ref(child))
        stores.append(weakref.ref(child.store))
        task_registries.append(weakref.ref(child.tool_registry.background_tasks))
        transcripts.append(child.store.path)
        return child, policy

    # test-contract: seam observe the real built runtime without adding a strong owner.
    monkeypatch.setattr(runner, "_build_child_loop", record_child)
    root = AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty())
    owner = root._background_owner
    try:
        tracemalloc.start()
        try:
            gc.collect()
            first = tracemalloc.get_traced_memory()[0]
            for _ in range(_CHILDREN):
                await await_or_fail(
                    runner.spawn_child(root, agent_type="general", task="synthetic work", cwd=None),
                    what="spawn synthetic child",
                )
                await await_or_fail(owner.wait(), what="settle child before spawning the next")
            gc.collect()
            last = tracemalloc.get_traced_memory()[0]
        finally:
            tracemalloc.stop()
        retained = tuple(sum(ref() is not None for ref in refs) for refs in (children, stores, task_registries))
        print(
            f"ZETA-633 python={sys.version.split()[0]} children={_CHILDREN} "
            f"base_executable={sys._base_executable} payload_bytes={_PAYLOAD_BYTES} concurrency=1 "
            f"live_loops_stores_registries={retained} "
            f"traced_before_bytes={first} traced_after_bytes={last} traced_delta_bytes={last - first}"
        )
        assert len(children) == _CHILDREN
        completions = store.agent_completion_notifications_by_child().values()
        assert [entry.data["status"] for entry in completions] == ["completed"] * _CHILDREN
        for transcript in transcripts:
            assert _PAYLOAD_LINE.strip() in await asyncio.to_thread(transcript.read_text)
        assert not owner.running
        # test-contract: seam measure retention before root shutdown, not after.
        assert not root._closed
        assert retained == (0, 0, 0), "live root retained completed child runtimes"
    finally:
        await await_or_fail(root.close(), what="close the root after measurement")


if __name__ == "__main__":
    path = Path(sys.argv[1])
    # Use the pre-recovery writer epoch so no provider credentials are involved.
    (path / "storage-format.json").write_text('{"writer_epoch":12}\n')
    with ConversationStore(path / "sessions", cwd=path) as store, pytest.MonkeyPatch.context() as monkeypatch:
        asyncio.run(_measure(store, monkeypatch))

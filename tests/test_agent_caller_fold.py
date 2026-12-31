"""agent_status / agent_output read only the caller rows appended since the
last call, with the same discovery facts as a full read of the caller."""

import asyncio
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from tests.support.fake_backend import FakeBackend
from tests.support.owned import await_or_fail, hang_guard
from tests.test_agent_status_finished_skip import _spawn
from zeta.core.store import ConversationStore
from zeta.protocol.types import Message, MessageRole, TextContent, ToolCall
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog
from zeta.tools.agent import subtree


def _count_caller_reads(monkeypatch: pytest.MonkeyPatch, caller: ConversationStore) -> list[int]:
    """Rows streamed from the caller's own transcript, one item per stream call."""
    reads: list[int] = []
    original = ConversationStore.stream_rows

    def counted(self, refs, **kwargs):
        refs = list(refs)
        if self is caller:
            reads.append(len(refs))
        return original(self, refs, **kwargs)

    # test-contract: seam count caller rows read per discovery
    monkeypatch.setattr(ConversationStore, "stream_rows", counted)
    return reads


async def _status(loop: AgentLoop, arguments: dict[str, object]) -> dict:
    result = await loop.tool_registry.execute(ToolCall("fold-call", "agent_status", arguments))
    assert result["isError"] is False, result
    return result["structuredContent"]


def _handles(content: dict) -> list[str]:
    return sorted(row["handle"] for row in content["children"])


def _add_child(root: ConversationStore, number: int, *, finished: bool = False) -> None:
    _spawn(root, f"root:{number}", finished=finished, index=number).close()


@pytest.mark.asyncio
async def test_repeated_status_reads_only_new_caller_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = ConversationStore(tmp_path, session_id="root")
    loop = AgentLoop(FakeBackend([]), root, max_turns=1, skill_catalog=SkillCatalog.empty())
    try:
        for number in (1, 2):
            _add_child(root, number)
        for filler in range(20):
            root.append_message(Message(MessageRole.ASSISTANT, [TextContent(f"filler {filler}")]))
        reads = _count_caller_reads(monkeypatch, root)

        first = await _status(loop, {"handle": "root:1"})
        second = await _status(loop, {"handle": "root:1"})
        assert first == second
        assert reads[0] > 20
        assert reads[1:] == [0], "a call with no caller append re-read the caller transcript"

        # A new agent call and its start row are read, and only they are read.
        _add_child(root, 3)
        assert _handles(await _status(loop, {})) == ["root:1", "root:2", "root:3"]
        assert reads[2] == 2
        # A pending prompt is a discovery row too.
        await await_or_fail(
            asyncio.to_thread(root.append_pending_prompt, "later"), what="pending prompt append"
        )
        assert _handles(await _status(loop, {})) == ["root:1", "root:2", "root:3"]
        assert reads[3] == 1

        # A branch switch drops later agent calls, so the caller is folded again.
        fork_point = root.branch_refs()[2].id
        root.append_message(
            Message(MessageRole.ASSISTANT, [TextContent("rewind")]), parent_id=fork_point
        )
        rewound = await _status(loop, {})
        assert "root:3" not in _handles(rewound)
        subtree._CALLER_FOLDS.clear()
        assert await _status(loop, {}) == rewound
        assert reads[4] == len(
            [ref for ref in root.branch_refs() if ref.type in subtree._DISCOVERY_ROW_TYPES]
        )
    finally:
        await loop.close()
        root.close()


def _full_read(store: ConversationStore) -> tuple[object, ...]:
    snapshot = subtree._read_snapshot(store)
    return snapshot.started, snapshot.calls, snapshot.receipts, snapshot.children


def _folded_read(store: ConversationStore) -> tuple[object, ...]:
    snapshot = subtree._read_snapshot(store, caller=True)
    return snapshot.started, snapshot.calls, snapshot.receipts, snapshot.children


def test_folded_caller_snapshot_equals_the_full_read(tmp_path: Path) -> None:
    root = ConversationStore(tmp_path, session_id="root")
    rng = random.Random(625)
    # Reads run off the store's owner thread, as discovery does.
    reader = ThreadPoolExecutor(max_workers=1)
    try:
        spawned = 0
        heads = [root.active_branch_head_id()]
        for _ in range(60):
            action = rng.choice(("spawn", "spawn", "finish", "send", "text", "prompt", "fork"))
            if action == "spawn":
                spawned += 1
                _add_child(root, spawned, finished=rng.random() < 0.5)
            elif action == "finish" and spawned:
                root.append_message(
                    Message(MessageRole.ASSISTANT, [TextContent(f"child root:{spawned} completed")])
                )
            elif action == "send" and spawned:
                child = ConversationStore(
                    root.session_dir / "agents", session_id=str(rng.randint(1, spawned))
                )
                try:
                    child.append_pending_prompt("follow-up")
                finally:
                    child.close()
            elif action == "text":
                root.append_message(Message(MessageRole.ASSISTANT, [TextContent("progress")]))
            elif action == "prompt":
                root.append_pending_prompt("queued")
            elif action == "fork" and len(heads) > 1:
                root.append_message(
                    Message(MessageRole.ASSISTANT, [TextContent("fork")]), parent_id=rng.choice(heads)
                )
            heads.append(root.active_branch_head_id())
            folded = reader.submit(_folded_read, root).result(timeout=hang_guard())
            full = reader.submit(_full_read, root).result(timeout=hang_guard())
            assert folded == full, action
            assert list(folded[1]) == list(full[1]), action
    finally:
        reader.shutdown(wait=True)
        root.close()

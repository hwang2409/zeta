"""agent_status list form: finished subtrees are decided from lifecycle files and
never read, with the same result as the full read except two approved changes."""

import json
from pathlib import Path

import pytest

from tests.support.fake_backend import FakeBackend
from zeta.core.agent_progress import remove_live_agent_lifecycle
from zeta.core.store import ConversationStore
from zeta.protocol.types import (
    Message,
    MessageRole,
    TextContent,
    ToolCall,
    ToolUseContent,
)
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog

_DAMAGED_ROW = b'{"seq": "not a row"}\n'


def _spawn(parent: ConversationStore, handle: str, *, finished: bool, index: int) -> ConversationStore:
    child = ConversationStore(parent.session_dir / "agents", session_id=handle.rsplit(":", 1)[1])
    call = ToolCall(f"call-{handle}", "agent", {"prompt": handle})
    parent.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))
    parent.register_agent_child(
        call,
        child_session_path=str(child.session_dir),
        description=handle,
        background=True,
        child_instance_id=handle,
    )
    parent_run = handle.rpartition(":")[0]
    started_at = f"2026-11-08T00:00:{index:02d}+00:00"
    parent.append_child_run_started(
        handle, parent_run if ":" in parent_run else None, "general", handle, started_at
    )
    child.mark_agent_parent(call.id)
    child.start_agent_lifecycle(
        model="offline",
        handle=handle,
        started_at=started_at,
        depth=handle.count(":"),
        agent_type="general",
        description=handle,
    )
    child.append_message(Message(MessageRole.ASSISTANT, [TextContent(f"answer {handle}")]))
    if finished:
        child.finish_agent_lifecycle(
            "completed", final_result="done", turns_used=1,
            finished_at="2026-11-08T00:01:00+00:00",
        )
    else:
        lifecycle = child.agent_lifecycle()
        assert lifecycle is not None
        child.agent_lifecycle_path.write_text(json.dumps(lifecycle), encoding="utf-8")
    remove_live_agent_lifecycle(child.agent_lifecycle_path)
    return child


def _build_tree(tmp_path: Path) -> ConversationStore:
    """1 finished -> {1:1 finished, 1:2 torn lifecycle, 1:3 missing lifecycle}; 2 running -> {2:1 running, 2:2 finished};
    3 finished -> 3:1 running (lost); 4 torn lifecycle; 5 missing lifecycle;
    6 running with a corrupt transcript."""
    root = ConversationStore(tmp_path, session_id="root")
    plan = (
        ("root", "root:1", True), ("root:1", "root:1:1", True),
        ("root:1", "root:1:2", True), ("root:1", "root:1:3", True),
        ("root", "root:2", False), ("root:2", "root:2:1", False), ("root:2", "root:2:2", True),
        ("root", "root:3", True), ("root:3", "root:3:1", False),
        ("root", "root:4", True), ("root", "root:5", True), ("root", "root:6", False),
    )
    stores = {"root": root}
    try:
        for index, (parent, handle, finished) in enumerate(plan, start=1):
            stores[handle] = _spawn(stores[parent], handle, finished=finished, index=index)
    finally:
        for handle, store in stores.items():
            if handle != "root":
                store.close()
    agents = root.session_dir / "agents"
    for torn in (agents / "4" / "agent_lifecycle.json", agents / "1" / "agents" / "2" / "agent_lifecycle.json"):
        torn.write_bytes(torn.read_bytes()[: len(torn.read_bytes()) // 2])
    for missing in (agents / "5", agents / "1" / "agents" / "3"):
        (missing / "agent_lifecycle.json").unlink()
    with (agents / "6" / "conversation.jsonl").open("ab") as handle:
        handle.write(_DAMAGED_ROW)
    return root


def _add_unlinked_finished_grandchild(root: ConversationStore) -> None:
    """A finished child slot under finished root:2:2 with no link from root:2:2."""
    child = ConversationStore(root.session_dir / "agents" / "2" / "agents" / "2" / "agents", session_id="1")
    try:
        child.start_agent_lifecycle(
            model="offline", handle="root:2:2:1", started_at="2026-11-08T00:00:30+00:00",
            depth=3, agent_type="general", description="root:2:2:1",
        )
        child.finish_agent_lifecycle(
            "completed", final_result="done", turns_used=1,
            finished_at="2026-11-08T00:01:00+00:00",
        )
        remove_live_agent_lifecycle(child.agent_lifecycle_path)
    finally:
        child.close()


def _damage_finished_transcript(root: ConversationStore) -> None:
    with (root.session_dir / "agents" / "1" / "agents" / "1" / "conversation.jsonl").open("ab") as handle:
        handle.write(_DAMAGED_ROW)


async def _call(loop: AgentLoop, arguments: dict[str, object]) -> dict:
    result = await loop.tool_registry.execute(ToolCall("skip-call", "agent_status", arguments))
    assert result["isError"] is False
    return result


async def _list_both_ways(
    root: ConversationStore, monkeypatch: pytest.MonkeyPatch
) -> tuple[dict, dict, list[Path]]:
    """Return (lifecycle path result, full read result, transcripts the lifecycle path opened)."""
    from zeta.tools.agent import subtree

    opened: list[Path] = []
    original_open = subtree._open_snapshot

    def tracked_open(path: Path, **kwargs) -> ConversationStore:
        opened.append(path.absolute())
        return original_open(path, **kwargs)

    # test-contract: seam count the child transcripts the list call opens
    monkeypatch.setattr(subtree, "_open_snapshot", tracked_open)
    loop = AgentLoop(FakeBackend([]), root, max_turns=1, skill_catalog=SkillCatalog.empty())
    try:
        fast = await _call(loop, {})
        fast_opened = list(opened)
        with monkeypatch.context() as patch:
            # test-contract: seam no lifecycle walk is today's full read of every child
            patch.setattr(subtree, "_finished_tree", lambda store: None, raising=False)
            full = await _call(loop, {})
    finally:
        await loop.close()
    return fast, full, fast_opened


def _rows(result: dict) -> dict[str, dict]:
    return {row["handle"]: row for row in result["structuredContent"]["children"]}


@pytest.mark.asyncio
async def test_list_form_skips_finished_subtrees_with_the_full_read_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _build_tree(tmp_path)
    try:
        fast, full, opened = await _list_both_ways(root, monkeypatch)
        agents = (root.session_dir / "agents").absolute()

        assert fast == full
        # Skipped finished children are listed from their lifecycle rows.
        assert [row["handle"] for row in fast["structuredContent"]["recent_terminal"]] == [
            "root:3", "root:2:2", "root:1:1", "root:1",
        ]
        rows = _rows(fast)
        assert set(rows) == {
            "root:1:2", "root:1:3", "root:2", "root:2:1", "root:3:1", "root:4", "root:5", "root:6",
        }
        assert rows["root:3:1"]["reason"].startswith("lost:")
        assert rows["root:4"]["reason"] == "unreadable: invalid lifecycle json"
        assert rows["root:5"]["reason"] == "unreadable: missing lifecycle record"
        # A damaged lifecycle below finished root:1 keeps root:1 on the full read.
        assert rows["root:1:2"]["reason"] == "unreadable: invalid lifecycle json"
        assert rows["root:1:3"]["reason"] == "unreadable: missing lifecycle record"
        assert rows["root:6"]["reason"].startswith("unreadable:")
        assert fast["structuredContent"]["finished_omitted"] == 4
        # No finished store is opened unless an unfinished descendant lies below it.
        for skipped in ("1/agents/1", "2/agents/2"):
            assert agents / skipped not in opened
        assert agents / "1" in opened and agents / "3" in opened

        _add_unlinked_finished_grandchild(root)
        fast, full, _ = await _list_both_ways(root, monkeypatch)
        # Approved change: a finished subtree's slots count without their links.
        assert full["structuredContent"]["finished_omitted"] == 4
        assert fast["structuredContent"]["finished_omitted"] == 5
        assert fast["structuredContent"]["children"] == full["structuredContent"]["children"]
        # A slot with a finished lifecycle but no link is counted, never listed.
        assert [row["handle"] for row in fast["structuredContent"]["recent_terminal"]] == [
            "root:3", "root:2:2", "root:1:1", "root:1",
        ]

        _damage_finished_transcript(root)
        fast, full, _ = await _list_both_ways(root, monkeypatch)
        # Approved change: a finished lifecycle counts as finished despite a damaged transcript.
        assert _rows(full)["root:1:1"]["reason"].startswith("unreadable:")
        assert "root:1:1" not in _rows(fast)
        assert fast["structuredContent"]["finished_omitted"] == 5
        assert fast["structuredContent"]["children"] == [
            row for row in full["structuredContent"]["children"] if row["handle"] != "root:1:1"
        ]
        loop = AgentLoop(FakeBackend([]), root, max_turns=1, skill_catalog=SkillCatalog.empty())
        try:
            explicit = await _call(loop, {"handle": "root:1:1"})
        finally:
            await loop.close()
        assert explicit["structuredContent"]["children"][0]["reason"].startswith("unreadable:")
    finally:
        root.close()


@pytest.mark.asyncio
async def test_a_non_object_session_state_falls_back_to_the_full_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _build_tree(tmp_path)
    try:
        (root.session_dir / "agents" / "2" / "session_state.json").write_text("[]", encoding="utf-8")
        fast, full, _ = await _list_both_ways(root, monkeypatch)
        assert fast == full
    finally:
        root.close()



def _plain_tree(tmp_path: Path, plan: tuple[tuple[str, str, bool], ...]) -> ConversationStore:
    root = ConversationStore(tmp_path, session_id="root")
    stores = {"root": root}
    try:
        for index, (parent, handle, finished) in enumerate(plan, start=1):
            stores[handle] = _spawn(stores[parent], handle, finished=finished, index=index)
    finally:
        for handle, store in stores.items():
            if handle != "root":
                store.close()
    return root


@pytest.mark.asyncio
async def test_a_finished_grandchild_of_a_skipped_child_is_counted_not_listed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _plain_tree(tmp_path, (("root", "root:1", True), ("root:1", "root:1:1", True)))
    try:
        fast, _, opened = await _list_both_ways(root, monkeypatch)
        assert (root.session_dir / "agents" / "1").absolute() not in opened
        assert fast["structuredContent"]["finished_omitted"] == 2
        assert [row["handle"] for row in fast["structuredContent"]["recent_terminal"]] == ["root:1"]
    finally:
        root.close()


def _read(root: ConversationStore, *, offset: int, max_bytes: int) -> dict:
    from zeta.tools.agent.subtree import read_status_result

    return read_status_result(
        root, report_statuses={}, latest_updates={}, requested_handle=None, offset=offset, limit=None,
        max_bytes=max_bytes,
    )


def _stable_rows(result: dict) -> list[dict]:
    return [
        {key: value for key, value in row.items() if key not in {"elapsed", "seconds_since_progress"}}
        for row in result["structuredContent"]["children"]
    ]


_ONE_ACTIVE_FOUR_FINISHED = (("root", "root:1", False),) + tuple(
    ("root", f"root:{index}", True) for index in range(2, 6)
)


def test_active_rows_keep_their_space_and_recent_rows_use_what_is_left(tmp_path: Path) -> None:
    from zeta.agent.receipt import encode_json

    root = _plain_tree(tmp_path, _ONE_ACTIVE_FOUR_FINISHED)
    try:
        full = _read(root, offset=0, max_bytes=1_000_000)
        assert len(full["structuredContent"]["recent_terminal"]) == 4
        # Less than one recent row short; the margin absorbs elapsed-time digits.
        tight = _read(root, offset=0, max_bytes=len(encode_json(full)) - 40)
        assert tight["isError"] is False, tight
        assert _stable_rows(tight) == _stable_rows(full)
        assert tight["structuredContent"]["recent_terminal"] == full["structuredContent"]["recent_terminal"][:3]
    finally:
        root.close()


def test_an_empty_page_for_one_child_keeps_the_recent_lines(tmp_path: Path) -> None:
    root = _plain_tree(tmp_path, _ONE_ACTIVE_FOUR_FINISHED)
    try:
        result = _read(root, offset=1, max_bytes=1_000_000)
        text = result["content"][0]["text"]
        assert text.startswith("agent status: 1 child\n4 finished children omitted"), text
        assert "recent finished children (newest first):\nfinished root:5:" in text, text
    finally:
        root.close()


def test_child_lifecycle_tests_completion_without_copying_notifications(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.core.agent_state import LoadedAgentLifecycle
    from zeta.core.child_runs import read_child_lifecycle
    from zeta.core.store._notifications import AGENT_COMPLETION_NOTIFICATION_KIND

    store = ConversationStore(tmp_path, session_id="root")
    try:
        done, open_ = "root:1", "root:2"
        for index, handle in enumerate((done, open_), start=1):
            child = ConversationStore(store.session_dir / "agents", session_id=str(index))
            child.close()
        store.append_many([(
            "notification",
            {
                "origin": "notification", "kind": AGENT_COMPLETION_NOTIFICATION_KIND,
                "child_instance_id": done, "child_session_path": "/x", "description": "d",
                "status": "completed", "text": "done",
            },
        )])
        copies = 0
        original = ConversationStore._snapshot_entry

        def counted(entry):  # type: ignore[no-untyped-def]
            nonlocal copies
            copies += 1
            return original(entry)

        # test-contract: seam counts detached notification copies
        monkeypatch.setattr(ConversationStore, "_snapshot_entry", staticmethod(counted))
        for index, handle in enumerate((done, open_), start=1):
            lifecycle = {"state": "idle", "handle": handle}
            result, owner = read_child_lifecycle(
                store,
                store.session_dir.absolute() / "agents" / str(index),
                read_state=lambda _fd, _path, value=lifecycle: LoadedAgentLifecycle(value),
                recovery=lambda: True,
            )
            assert owner is None
            assert result == LoadedAgentLifecycle(lifecycle)
        assert copies == 0, f"{copies} notification rows were copied"
    finally:
        store.close()


def test_caller_snapshot_reads_uncached_rows_through_one_descriptor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.core.store._rows import ResidentRows
    from zeta.tools.agent import subtree

    store = ConversationStore(tmp_path, session_id="root")
    try:
        for index in range(200):
            call = ToolCall(f"call-{index}", "agent", {"prompt": str(index)})
            store.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))
        store._resident_rows.payload_cache_bytes = 0
        store._resident_rows._trim_payload_cache()
        assert len(store._resident_rows.payloads) < 100
        opens = 0
        original = ResidentRows._open_source

        def counted(self: ResidentRows) -> int:
            nonlocal opens
            opens += 1
            return original(self)

        # test-contract: seam counts transcript opens of the row reader
        monkeypatch.setattr(ResidentRows, "_open_source", counted)
        snapshot = subtree._read_snapshot(store)
        assert sorted(snapshot.calls) == sorted(f"call-{index}" for index in range(200))
        assert opens == 1, f"the transcript was opened {opens} times"
    finally:
        store.close()

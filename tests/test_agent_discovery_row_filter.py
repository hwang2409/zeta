"""agent_status/agent_output decode only the rows discovery needs, with identical results."""

import json
import os
from pathlib import Path

import pytest

from tests.support.fake_backend import FakeBackend
from zeta.core.store import ConversationStore
from zeta.core.store._rows import ResidentRows
from zeta.protocol.types import (
    Message,
    MessageOrigin,
    MessageRole,
    TextContent,
    ToolCall,
    ToolResult,
    ToolUseContent,
    harness_notice,
    with_message_origin,
)
from zeta.runtime.loop import AgentLoop
from zeta.skills import SkillCatalog

# More than the resident window (64 recent rows), so older rows are read from disk.
_FILLER_ROUNDS = 30
_CALLS = (
    ("agent_status", {}),
    ("agent_status", {"handle": "root:2"}),
    ("agent_status", {"handle": "root:2:1"}),
    ("agent_output", {"handle": "root:2:1"}),
    ("agent_output", {"handle": "root:1"}),
)


def _filler(store: ConversationStore, label: str) -> None:
    for index in range(_FILLER_ROUNDS):
        call = ToolCall(f"{label}-bash-{index}", "bash", {"command": "true"})
        store.append_message(
            with_message_origin(
                Message(MessageRole.USER, [TextContent(f"{label} prompt {index}")]),
                MessageOrigin.USER,
            )
        )
        store.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))
        store.append_message(
            Message(
                MessageRole.TOOL_RESULT,
                [TextContent("ok")],
                tool_result=ToolResult(call.id, "ok"),
            )
        )
        store.append_message(harness_notice("note", f"{label} {index}", event="test"))
        store.append_many([("warning", {"message": f"{label} warning {index}"})])


def _spawn(
    parent: ConversationStore, child: ConversationStore, handle: str, depth: int
) -> None:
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
    parent.append_child_run_started(
        handle,
        parent_run if ":" in parent_run else None,
        "general",
        handle,
        f"2026-11-08T00:00:0{depth}+00:00",
    )
    child.mark_agent_parent(call.id)
    child.start_agent_lifecycle(
        model="offline",
        handle=handle,
        started_at=f"2026-11-08T00:00:0{depth}+00:00",
        depth=depth,
        agent_type="general",
        description=handle,
    )


def _build_tree(tmp_path: Path) -> tuple[ConversationStore, Path, Path]:
    """root -> 1 (finished output), 2 -> {2:1, 2:2}, 3 corrupt, 4 racing."""
    root = ConversationStore(tmp_path, session_id="root")
    agents = root.session_dir / "agents"
    stores = []
    try:
        _filler(root, "root")
        for number in (1, 2, 3, 4):
            child = ConversationStore(agents, session_id=str(number))
            stores.append(child)
            _spawn(root, child, f"root:{number}", 1)
            _filler(child, f"child-{number}")
            child.append_message(
                Message(MessageRole.ASSISTANT, [TextContent(f"answer {number}")])
            )
        child_two = stores[1]
        for number in (1, 2):
            grandchild = ConversationStore(
                child_two.session_dir / "agents", session_id=str(number)
            )
            stores.append(grandchild)
            _spawn(child_two, grandchild, f"root:2:{number}", 2)
            _filler(grandchild, f"grandchild-{number}")
            grandchild.append_message(
                Message(MessageRole.ASSISTANT, [TextContent(f"leaf {number}")])
            )
        stores[0].finish_agent_lifecycle(
            "completed",
            final_result="done",
            turns_used=1,
            finished_at="2026-11-08T00:00:09+00:00",
        )
        _filler(root, "root-tail")
    finally:
        for store in stores:
            store.close()
    corrupt = agents / "3" / "conversation.jsonl"
    with corrupt.open("ab") as handle:
        handle.write(b'{"seq": "not a row"}\n')
    return root, agents / "4", corrupt


class _EveryRowType:
    def __contains__(self, _row_type: object) -> bool:
        return True


async def _results(
    root: ConversationStore, racing_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> list[str]:
    from zeta.tools.agent import subtree

    transcript = racing_dir / "conversation.jsonl"
    pristine = transcript.read_bytes()
    original_open = subtree._open_snapshot

    def racing_open(path: Path, **kwargs) -> ConversationStore:
        store = original_open(path, **kwargs)
        if path.absolute() == racing_dir.absolute():
            # The child appends a torn row right after the snapshot opened.
            with transcript.open("ab") as handle:
                handle.write(b'{"seq": 9999, "id": "torn"')
        return store

    # test-contract: seam a child transcript that changes during the scan
    monkeypatch.setattr(subtree, "_open_snapshot", racing_open)
    loop = AgentLoop(FakeBackend([]), root, max_turns=1, skill_catalog=SkillCatalog.empty())
    results = []
    try:
        for name, arguments in _CALLS:
            transcript.write_bytes(pristine)
            result = await loop.tool_registry.execute(
                ToolCall("filter-call", name, dict(arguments))
            )
            results.append(json.dumps(result, sort_keys=True, default=str))
    finally:
        await loop.close()
        transcript.write_bytes(pristine)
    return results


@pytest.mark.asyncio
async def test_discovery_row_filter_keeps_results_identical(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.tools.agent import subtree

    root, racing_dir, corrupt = _build_tree(tmp_path)
    decoded_roles: list[object] = []
    original_decode = ResidentRows._decode

    def tracked_decode(self: ResidentRows, fd: int, ref: object):
        entry = original_decode(self, fd, ref)
        message = entry.data.get("message") if entry.type == "message" else None
        decoded_roles.append(message.get("role") if isinstance(message, dict) else entry.type)
        return entry

    try:
        # test-contract: seam count the rows read back from disk
        monkeypatch.setattr(ResidentRows, "_decode", tracked_decode)
        filtered = await _results(root, racing_dir, monkeypatch)
        filtered_roles = list(decoded_roles)
        decoded_roles.clear()
        # The pre-filter behavior: decode every branch row.
        # test-contract: seam disable the row filter for the reference run
        monkeypatch.setattr(subtree, "_DISCOVERY_ROW_TYPES", _EveryRowType())
        unfiltered = await _results(root, racing_dir, monkeypatch)
    finally:
        root.close()

    assert filtered == unfiltered
    status = json.loads(filtered[0])["structuredContent"]
    states = {child["handle"]: child["state"] for child in status["children"]}
    # The tree is really discovered, damage included (finished root:1 is omitted).
    assert set(states) == {"root:2", "root:2:1", "root:2:2", "root:3", "root:4"}
    assert states["root:3"] == "failed"
    assert os.path.getsize(corrupt) > 0
    # Discovery skips non-discovery rows; other readers (output) may still read them.
    assert filtered_roles.count("warning") < decoded_roles.count("warning")

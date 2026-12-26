from __future__ import annotations

import json
from pathlib import Path

import pytest

from zeta.cli.main import main
from zeta.core.store import ConversationStore
from zeta.protocol.types import (
    ASSISTANT_RESPONSE_SYNTHETIC,
    Message,
    MessageRole,
    ToolCall,
    ToolResult,
    ToolUseContent,
)


def _call(store: ConversationStore, call_id: str, name: str, structured=None) -> None:
    store.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(ToolCall(call_id, name, {}))]))
    store.append_message(Message(
        MessageRole.TOOL_RESULT,
        tool_result=ToolResult(call_id, "ok", structured_content=structured),
    ))


def _code_result(*names: str, omitted: int = 0) -> dict:
    calls = [{"id": f"c1:code:{i}", "name": name, "index": i, "state": "completed", "summary": "-"}
             for i, name in enumerate(names, 1)]
    return {"code_mode": {"version": 1, "state": "completed", "source_sha256": "0" * 64,
                          "calls": calls, "output_bytes": 2, "omitted_calls": omitted}}


def test_stats_counts_tree_and_code_mode_nested_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("ZETA_HOME", str(home))
    root = ConversationStore(home / "sessions", session_id="rootsession")
    child = ConversationStore(root.session_dir / "agents", session_id="1")
    grandchild = ConversationStore(child.session_dir / "agents", session_id="1")
    try:
        _call(root, "r1", "bash")
        _call(root, "r2", "read")
        first = root.branch_refs()[0].seq
        root.append_compaction_marker("summary", first, root.branch_refs()[-1].seq)
        _call(root, "r3", "bash")
        child.start_agent_lifecycle(
            model="m-child", handle="rootsession:1", started_at="2026-12-09T00:00:00+00:00",
            depth=1, agent_type="worker", description="child",
        )
        _call(child, "c0", "agent_send")
        # A nested approval row repeats the inner call; only the code result counts it.
        child.append_message(Message(
            MessageRole.ASSISTANT, [ToolUseContent(ToolCall("c1:code:1", "bash", {}))],
            metadata={"response_state": ASSISTANT_RESPONSE_SYNTHETIC},
        ))
        _call(child, "c1", "code", _code_result("bash", "read", "bash", omitted=2))
        grandchild.start_agent_lifecycle(
            model="m-grand", handle="rootsession:1:1", started_at="2026-12-09T00:00:00+00:00",
            depth=2, agent_type="reviewer", description="grandchild",
        )
        _call(grandchild, "g1", "agent_status")
        _call(grandchild, "g2", "code", _code_result("read"))

        assert main(["session", "stats", "rootsess", "--json"]) == 0
        report = json.loads(capsys.readouterr().out)
        assert report["session_id"] == "rootsession"
        assert report["unreadable"] == []
        assert [(a["handle"], a["agent_type"], a["model"]) for a in report["agents"]] == [
            ("rootsession", "root", None),
            ("rootsession:1", "worker", "m-child"),
            ("rootsession:1:1", "reviewer", "m-grand"),
        ]
        assert report["agents"][1]["stats"]["nested_by_name"] == {"bash": 2, "read": 1}
        assert report["total"] == {
            "tool_calls": 7,
            "by_name": {"bash": 2, "code": 2, "read": 1, "agent_send": 1, "agent_status": 1},
            "code_calls": 2,
            "code_share": round(2 / 7, 4),
            "nested_calls": 6,
            "nested_by_name": {"bash": 2, "read": 2},
            "nested_omitted": 2,
        }

        assert main(["session", "stats", "rootsession"]) == 0
        text = capsys.readouterr().out
        assert "tree total: 7 tool calls, code 2 (28.6%), nested 6 (2 unnamed)" in text
        assert "rootsess:1:1" in text
    finally:
        for store in (grandchild, child, root):
            store.close()

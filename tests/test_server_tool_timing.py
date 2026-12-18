"""tool_timing_v1 over real ``zeta serve``: live tool events and the four history reads."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.serve_close import close_serve
from tests.support.server_client import frames_until_event, request
from tests.support.sockets import short_socket_path as _socket_path
from tests.test_server_child_run_events_routes import Actors
from zeta.core.approval import ApprovalDecision
from zeta.protocol.types import (
    Message,
    MessageRole,
    TextContent,
    ToolCall,
    ToolResult,
    ToolUseContent,
)
from zeta.server import ZetaServer

pytest_plugins = ("tests.support.socket_fixtures",)

_FEATURES = ["session_history_fidelity", "session_replay_seq", "session_history_read_v1", "child_run_history", "child_runs"]
_TIMING = ("started_at", "ended_at")


async def _open(tmp_path: Path, backend, features: list[str]):
    server = ZetaServer(
        provider="codex", home=tmp_path, socket_path=_socket_path(tmp_path),
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
        approval_reconnect_grace=0,
    )
    await server.start()
    reader, writer = await asyncio.open_unix_connection(str(server.socket_path))
    hello = await request(reader, writer, 1, "hello", {"protocol_version": "1.2", "features": features})
    session = await request(reader, writer, 2, "new_session", {"provider": "codex"})
    policy = server.controllers.attached().runtime.loop.tool_registry.approval_policy
    policy.default = ApprovalDecision.ALLOW
    return server, reader, writer, hello[-1]["result"], session[-1]["result"]["session"]["session_id"]


def _events(frames, name: str) -> list[dict]:
    return [frame["params"] for frame in frames if frame.get("params", {}).get("event") == name]


def _result_rows(result: dict) -> dict[str, dict]:
    return {
        row["tool_result"]["tool_call_id"]: row["tool_result"]
        for row in result["messages"] if row.get("role") == "tool_result" and row.get("tool_result")
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("negotiated", [True, False], ids=["tool_timing_v1", "without"])
async def test_tool_timing_reaches_live_events_and_history_only_when_negotiated(
    tmp_path: Path, negotiated: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Both sessions start outside any git checkout, so they resolve the same project scope and
    # session_history_read does not depend on a git discovery that can time out under load.
    monkeypatch.chdir(tmp_path)
    target = tmp_path / "note.txt"
    target.write_text("ok")
    backend = FakeBackend([
        ScriptedTurn(tool_calls=[ToolCall("timed-read", "read", {"path": str(target)})]),
        ScriptedTurn([TextContent("done")]),
    ])
    features = [*_FEATURES, *(["tool_timing_v1"] if negotiated else [])]
    server, reader, writer, hello, session_id = await _open(tmp_path, backend, features)
    try:
        assert ("tool_timing_v1" in hello["capabilities"]["features"]) is negotiated
        await request(reader, writer, 3, "send", {"text": "hello"})
        frames = await frames_until_event(reader, "agent_end")
        [start] = _events(frames, "tool_start")
        [end] = _events(frames, "tool_end")
        assert ("started_at" in start) is negotiated
        assert "started_at" not in start["data"]
        assert all((key in end["tool_result"]) is negotiated for key in _TIMING)
        if negotiated:
            assert start["started_at"] == end["tool_result"]["started_at"] <= end["tool_result"]["ended_at"]

        store = server.controllers.attached().runtime.opened.store
        old = ToolCall("old-call", "read", {"path": str(target)})
        store.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(old)]))
        store.append_message(Message(MessageRole.TOOL_RESULT, [TextContent("old")], tool_result=ToolResult(old.id, "old")))

        history = (await request(reader, writer, 4, "session_history", {"session_id": session_id}))[-1]["result"]
        joined = (await request(reader, writer, 5, "session_history_and_subscribe", {"session_id": session_id}))[-1]["result"]
        await request(reader, writer, 6, "new_session", {"provider": "codex"})
        reply = (await request(reader, writer, 7, "session_history_read", {"session_id": session_id}))[-1]
        assert "result" in reply, reply
        read = reply["result"]
        for name, result in (("session_history", history), ("session_history_and_subscribe", joined), ("session_history_read", read)):
            rows = _result_rows(result)
            assert all((key in rows["timed-read"]) is negotiated for key in _TIMING), name
            if negotiated:
                assert rows["timed-read"]["started_at"] == end["tool_result"]["started_at"], name
            assert not any(key in rows["old-call"] for key in _TIMING), name
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
@pytest.mark.parametrize("negotiated", [True, False], ids=["tool_timing_v1", "without"])
async def test_child_tool_events_and_child_history_carry_the_childs_own_timing(tmp_path: Path, negotiated: bool) -> None:
    target = tmp_path / "child.txt"
    target.write_text("child")
    backend = Actors({
        "parent task": [
            ScriptedTurn(tool_calls=[ToolCall("child-1", "agent", {"prompt": "child task", "description": "child"})]),
            ScriptedTurn([TextContent("parent done")]),
        ],
        "child task": [
            ScriptedTurn(tool_calls=[ToolCall("child-read", "read", {"path": str(target)})]),
            ScriptedTurn([TextContent("child done")]),
        ],
    })
    features = [*_FEATURES, *(["tool_timing_v1"] if negotiated else [])]
    server, reader, writer, _hello, session_id = await _open(tmp_path, backend, features)
    try:
        await request(reader, writer, 3, "send", {"text": "parent task"})
        frames = await frames_until_event(reader, "agent_end")
        [child_start] = [e for e in _events(frames, "tool_start") if e["tool_call"]["id"] == "child-read"]
        [child_end] = [e for e in _events(frames, "tool_end") if e["tool_call"]["id"] == "child-read"]
        assert ("started_at" in child_start) is negotiated
        assert all((key in child_end["tool_result"]) is negotiated for key in _TIMING)
        run_id = child_start["data"]["agent_instance_id"]
        history = (await request(
            reader, writer, 4, "child_run_history", {"session_id": session_id, "run_id": run_id},
        ))[-1]["result"]
        row = _result_rows(history)["child-read"]
        assert all((key in row) is negotiated for key in _TIMING)
        if negotiated:
            assert child_start["started_at"] == child_end["tool_result"]["started_at"] == row["started_at"]
    finally:
        await close_serve(server, writer)

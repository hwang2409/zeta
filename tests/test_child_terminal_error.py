import asyncio
import json
from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console

from tests.support.agent_lifecycle import wait_background_owner
from tests.support.completion import completion_control
from tests.support.fake_backend import FakeBackend, OfflineBackend, ScriptedTurn
from tests.support.owned import await_or_fail
from tests.support.serve_close import close_serve
from tests.support.server_client import frames_until_event, open_serve_tcp, request
from zeta.agent import runner
from zeta.core.store import ConversationStore
from zeta.protocol.terminal_error import read_terminal_error
from zeta.protocol.types import (
    ErrorInfo,
    StreamEvent,
    StreamEventType,
    TextContent,
    ToolCall,
)
from zeta.providers.completion import owned_completion
from zeta.runtime.loop import AgentLoop
from zeta.server import ZetaServer
from zeta.skills import SkillCatalog
from zeta.tui.agent_card import AgentNavigation
from zeta.tui.render import render_event


@pytest.mark.asyncio
async def test_terminal_error_wins_over_earlier_segment_reports(tmp_path, monkeypatch):
    async def consume(_loop, _prompt, *, record_report, **kwargs):
        record_report("old progress 1")
        record_report("old progress 2")
        return {
            "content": [{"type": "text", "text": "agent error: cyber_policy: stream error"}],
            "isError": True,
        }

    # test-contract: seam inject segment reports at the child consumer boundary.
    monkeypatch.setattr(runner, "consume_child", consume)
    with ConversationStore(tmp_path, session_id="run") as store:
        loop = AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty())
        try:
            result = await await_or_fail(
                runner.consume_run(loop, "work", child_store=store, receipt_components={}),
                what="child terminal receipt",
            )
            assert result["isError"] is True
            assert result["content"][0]["text"].startswith(
                "agent error: cyber_policy: stream error"
            ), result["content"][0]["text"]
        finally:
            await loop.close()


@pytest.mark.asyncio
async def test_provider_failure_is_persisted_and_rendered_on_the_real_child_path(tmp_path):
    call = ToolCall("spawn", "agent", {
        "prompt": "child job", "description": "worker", "background": True,
    })
    parent = FakeBackend([ScriptedTurn(tool_calls=[call]), ScriptedTurn([TextContent("started")])])
    private = "provider echoed a request: example private text\n" * 400

    class Backend(OfflineBackend):
        @owned_completion
        async def complete(self, messages, schemas):
            if any(TextContent("child job") in message.content for message in messages):
                yield StreamEvent(
                    StreamEventType.ERROR,
                    error=ErrorInfo("cyber_policy", private),
                )
                return
            async for event in parent.complete(messages, schemas, control=completion_control()):
                yield event

    server = ZetaServer(
        home=tmp_path, port=0, provider="codex",
        backend_factory=lambda _provider, model, _home: (Backend(), model or "offline"),
    )
    navigation = None
    writer = None
    try:
        await await_or_fail(server.start(), what="serve startup")
        reader, writer = await await_or_fail(open_serve_tcp(server), what="serve connection")
        hello = (await request(reader, writer, 1, "hello", {
            "protocol_version": "1.2",
            "features": ["child_runs"],
        }))[-1]["result"]
        assert "child_runs" in hello["capabilities"]["features"]
        await request(reader, writer, 2, "new_session", {"provider": "codex"})
        frames = await request(reader, writer, 3, "send", {"text": "start"})
        assert "result" in frames[-1], frames
        await await_or_fail(frames_until_event(reader, "turn_end"), what="parent turn")

        controller = server.controllers.attached()
        store = controller.runtime.opened.store
        loop = controller.runtime.loop
        await wait_background_owner(loop)
        notice, = store.agent_notifications()
        reply = (await request(reader, writer, 4, "session_history", {
            "session_id": store.session_id,
        }))[-1]["result"]
        wire_notice = next(row["notification"] for row in reply["messages"] if row.get("notification"))
        assert notice.data["text"].startswith("agent error: provider refused (cyber_policy); not retryable")
        assert wire_notice["text"] == notice.data["text"]
        assert notice.data["status"] == "error"
        assert notice.data["stats"]["error"] is True
        error = {
            "kind": "provider", "code": "cyber_policy", "retryable": False,
            "message": "provider refused (cyber_policy); not retryable",
        }
        child_path = Path(notice.data["child_session_path"])
        lifecycle = json.loads((child_path / "agent_lifecycle.json").read_text())
        status = await loop.tool_registry.execute(ToolCall(
            "status", "agent_status", {"handle": notice.data["child_instance_id"]},
        ))
        child, = status["structuredContent"]["children"]
        assert child["state"] == lifecycle["state"] == "failed"
        assert child["final_result"] == lifecycle["final_result"] == notice.data["text"]
        assert child["terminal_error"] == lifecycle["terminal_error"] == notice.data["terminal_error"] == error
        runs = (await request(reader, writer, 5, "child_run_list", {
            "session_id": store.session_id,
        }))[-1]["result"]["runs"]
        run, = runs
        assert wire_notice["terminal_error"] == run["terminal_error"] == error
        assert "private text" not in json.dumps([notice.data, lifecycle, child])
        rendered = render_event(StreamEvent(StreamEventType.AGENT_NOTIFICATION, data=notice.data))
        assert rendered is not None
        output = StringIO()
        Console(file=output, width=120, color_system=None).print(rendered)
        assert "provider refused (cyber_policy); not retryable" in output.getvalue()

        navigation = await asyncio.to_thread(AgentNavigation, store)
        task = navigation.transcript_control.activate(child_path)
        assert task is not None
        await await_or_fail(task, what="opening failed child's transcript")
        assert navigation.child_view_active
        breadcrumb = "".join(text for _, text in navigation._breadcrumb_fragments())
        assert breadcrumb.endswith(" · failed: provider refused (cyber_policy); not retryable")
    finally:
        if navigation is not None:
            await navigation.close()
        await close_serve(server, writer)


def test_terminal_error_written_with_older_wording_reads_with_current_message():
    stored = {"kind": "provider", "code": "cyber_policy", "retryable": False,
              "message": "cyber_policy: stream error"}
    assert read_terminal_error(stored) == {**stored, "message": "provider refused (cyber_policy); not retryable"}
    assert read_terminal_error({**stored, "extra": 1}) is None
    assert read_terminal_error({**stored, "message": None}) is None
    assert read_terminal_error({**stored, "message": "sk-secret"}) is None
    assert read_terminal_error({**stored, "code": "sk-x"}) is None

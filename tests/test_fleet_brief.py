"""`/brief` through the real TUI and serve slash paths: snapshots only, no provider call."""

from __future__ import annotations

import asyncio
import json
import subprocess
from contextlib import aclosing
from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console

from tests.support.completion import completion_control
from tests.support.fake_backend import FakeBackend
from tests.support.owned import await_or_fail, owned_app
from tests.support.serve_close import close_serve
from tests.support.server_backend import ServerFakeBackend
from tests.test_agent_status_handle_path import _completion
from tests.test_commands import _drain_submission_consumer
from tests.test_server import TIMEOUT, _ready_extensions, _request
from zeta.agent.conversation_channel import child_note_prefix
from zeta.attention_records import AttentionStore
from zeta.core.agent_progress import remove_live_agent_lifecycle
from zeta.core.session import SessionManager
from zeta.core.store import ConversationStore
from zeta.protocol.types import (
    Message,
    MessageRole,
    StreamEventType,
    ToolCall,
    ToolUseContent,
)
from zeta.providers.completion import owned_completion
from zeta.runtime.loop import AgentLoop
from zeta.server import ZetaServer
from zeta.skills import SkillCatalog
from zeta.storage_format import WRITER_EPOCH
from zeta.tui.app import TUIApp


def _child_store(parent_dir: Path, handle: str, index: int, finished: bool) -> None:
    child = ConversationStore(parent_dir / "agents", session_id=handle.rsplit(":", 1)[1])
    try:
        child.mark_agent_parent(f"call-{handle}")
        child.start_agent_lifecycle(
            model="offline", handle=handle, started_at=f"2026-11-08T00:00:{index:02d}+00:00",
            depth=1, agent_type="general", description=handle,
        )
        if finished:
            child.finish_agent_lifecycle(
                "completed", final_result="done\nsecond result line", turns_used=1,
                finished_at="2026-11-08T00:01:00+00:00",
            )
        else:
            child.agent_lifecycle_path.write_text(json.dumps(child.agent_lifecycle()), encoding="utf-8")
        remove_live_agent_lifecycle(child.agent_lifecycle_path)
    finally:
        child.close()


async def _seed_children(store: ConversationStore) -> tuple[str, str]:
    """One live child with a blocker note and one finished child with a report.

    Parent rows go through the store's owner thread; child stores open off the loop.
    """
    root = store.session_id
    live, done = f"{root}:1", f"{root}:2"
    for index, (handle, finished) in enumerate(((live, False), (done, True)), start=1):
        call = ToolCall(f"call-{handle}", "agent", {"prompt": handle})
        store.append_message(Message(MessageRole.ASSISTANT, [ToolUseContent(call)]))
        store.register_agent_child(
            call, child_session_path=str(store.session_dir / "agents" / str(index)),
            description=handle, background=True, child_instance_id=handle,
        )
        store.append_child_run_started(handle, None, "general", handle, f"2026-11-08T00:00:{index:02d}+00:00")
        await asyncio.to_thread(_child_store, store.session_dir, handle, index, finished)
    blocker = child_note_prefix(live, "blocker") + "needs a \x1b[2Jcredential\nsecond line"
    with store._append_lock():
        store._append_row_unlocked("notification", {
            "origin": "notification", "kind": "child_idle", "child_instance_id": live,
            "child_session_path": str(store.session_dir / "agents" / "1"),
            "description": live, "status": "child_idle", "text": blocker,
        })
    _completion(store, done, {"status": "done", "summary": "merged"})
    return live, done


def _seed_attention(store: ConversationStore, project_id: str | None) -> None:
    attention = AttentionStore(store.session_dir, writer_epoch=WRITER_EPOCH)
    for title, kind in (("pick one", "decision"), ("fyi a", "answer"), ("fyi b", "decided")):
        attention.request(
            session_id=store.session_id, project_id=project_id, entry_id=None,
            entry_seq=None, title=title, why=title, kind=kind,
        )


@pytest.mark.asyncio
async def test_tui_brief_shows_children_and_attention_without_a_provider_call(tmp_path: Path) -> None:
    home = tmp_path / "home"

    def seeded():
        opened = SessionManager(home).create(
            provider="codex", model="fake", cwd=tmp_path, project_id=None, auto_project=False,
        )
        _seed_attention(opened.store, None)
        return opened.store

    store = await asyncio.to_thread(seeded)
    live, done = await _seed_children(store)
    backend = FakeBackend([])
    output = StringIO()
    app = TUIApp(
        AgentLoop(backend, store, skill_catalog=SkillCatalog.empty()),
        provider="codex",
        model="fake",
        zeta_home=home,
        console=Console(file=output, force_terminal=False, width=400),
    )
    owner = app.loop._background_owner
    # test-contract: seam placeholder task models a live child watcher
    watcher = asyncio.create_task(asyncio.Event().wait())
    owner.register(live, watcher.cancel, watcher, parent_store=store)
    branch_before = store.active_branch_length()
    try:
        async with owned_app(app):
            app._input_loop_active = True
            await app._handle_prompt_value("/brief")
            await _drain_submission_consumer(app)
    finally:
        watcher.cancel()
        await await_or_fail(asyncio.gather(watcher, return_exceptions=True), what="placeholder watcher")
    text = output.getvalue()
    assert f"brief · session {store.session_id[:8]} · 2 children: 1 completed, 1 running" in text
    assert "attention: 1 need action · 2 FYI" in text
    live_row = next(line for line in text.splitlines() if line.strip().startswith(live))
    assert "running  progress" in live_row and "[general]" in live_row
    assert "update: reports a blocker (it keeps working): needs a  [2Jcredential" in text
    assert "second line" not in text and "\x1b" not in text
    assert f"{done}  completed/done  finished" in text
    assert "result: done" in text
    assert backend.calls == []
    assert store.active_branch_length() == branch_before


@pytest.mark.asyncio
async def test_serve_brief_runs_while_busy_without_a_provider_call(tmp_path: Path) -> None:
    await asyncio.to_thread(
        subprocess.run, ["git", "init", "--quiet", str(tmp_path)], check=True, capture_output=True,
    )
    started = asyncio.Event()
    release = asyncio.Event()
    calls: list[int] = []

    class PausedBackend(ServerFakeBackend):
        @owned_completion
        async def complete(self, messages, tool_schemas):
            calls.append(1)
            inner = super().complete(messages, tool_schemas, control=completion_control())
            async with aclosing(inner):
                async for event in inner:
                    yield event
                    if event.type == StreamEventType.MESSAGE_UPDATE:
                        started.set()
                        # test-contract: seam the whole serve journey owns the hang guard
                        await release.wait()

    server = ZetaServer(
        home=tmp_path, cwd=tmp_path, port=0, provider="codex",
        backend_factory=lambda *_args: (PausedBackend(delay=0), "offline"),
    )

    async def journey() -> None:
        reader, writer, sid = await _ready_extensions(server)
        try:
            runtime = server.controllers.attached().runtime
            store = runtime.loop.store
            _live, done = await _seed_children(store)
            await asyncio.to_thread(_seed_attention, store, runtime.opened.metadata.project_id)
            await _request(reader, writer, 3, "send", {"text": "slow"})
            await asyncio.wait_for(started.wait(), TIMEOUT)
            reply = (await _request(reader, writer, "brief", "slash_run", {"session_id": sid, "text": "/brief"}))[-1]
            assert reply["result"]["kind"] == "output", reply
            text = reply["result"]["text"]
            assert text.startswith(f"brief · session {sid[:8]} · 2 children"), text
            assert "attention: 1 need action · 2 FYI" in text
            assert f"{done}  completed/done" in text and "result: done" in text
            # Nothing tracks the live child in this serve, so it shows as lost, not running.
            assert "reason: lost: owner process exited" in text
            refused = (await _request(reader, writer, "args", "slash_run", {"session_id": sid, "text": "/brief x"}))[-1]
            assert refused["result"]["text"] == "usage: /brief"
            assert calls == [1]
        finally:
            release.set()
            await close_serve(server, writer)

    await await_or_fail(journey(), timeout=120, what="/brief serve journey")


def test_brief_lists_live_children_first_and_bounds_finished_ones() -> None:
    from zeta.fleet_brief import FINISHED_SHOWN, LINE_MAX, render_brief

    def child(index: int, state: str) -> dict[str, object]:
        return {
            "handle": f"root:{index}", "state": state, "agent_type": "worker",
            "description": "d" * 400, "last_progress_at": None,
            "finished_at": f"2026-11-08T00:{index:02d}:00+00:00" if state == "completed" else None,
            "final_result": "r" * 400,
        }

    children = [child(index, "completed") for index in range(1, FINISHED_SHOWN + 3)]
    children.append(child(99, "idle"))
    text = render_brief("session root", children, None)
    rows = [line for line in text.splitlines() if line.startswith("  root:")]
    assert rows[0].startswith("  root:99  idle  progress at unknown time")
    assert [row.split()[0] for row in rows[1:]] == [f"root:{index}" for index in range(FINISHED_SHOWN + 2, 2, -1)]
    assert text.splitlines()[-1] == "  +2 older finished children not shown"
    assert "attention: unavailable" in text
    assert all(len(line) <= LINE_MAX + 80 for line in text.splitlines())

"""ZETA-627 §4: semantics-based notification wake admission across flow, TUI, and serve."""

from __future__ import annotations

import asyncio
import json
from io import StringIO
from pathlib import Path

import pytest
from rich.console import Console

from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.notification_fixtures import bind_notice_owner, notification_payloads
from tests.support.owned import await_or_fail, owned_app
from tests.support.serve_contract import ServeClient
from tests.support.sockets import short_socket_path
from zeta.agent.child_run_owner import ChildRunTransitionOwner
from zeta.agent.conversation_channel import child_note_prefix
from zeta.agent.pending_delivery import NotificationInput
from zeta.core.store import ConversationStore
from zeta.protocol.types import (
    MessageOrigin,
    StreamEvent,
    TextContent,
)
from zeta.runtime.loop import AgentLoop
from zeta.server.server import ZetaServer
from zeta.skills import SkillCatalog
from zeta.tui.app import TUIApp

pytestmark = pytest.mark.usefixtures("close_direct_test_agent_loops")


async def _collect(events) -> list[StreamEvent]:
    return [event async for event in events]


async def _start_serve_client(server: ZetaServer) -> ServeClient:
    await await_or_fail(server.start(), what="serve start")
    reader, writer = await await_or_fail(
        asyncio.open_unix_connection(str(server.socket_path)),
        what="serve unix connect",
    )
    return ServeClient(reader=reader, writer=writer)


@pytest.mark.asyncio
async def test_passive_routine_note_without_display_only_never_wakes_and_delivers_once_on_user_turn(
    tmp_path: Path,
) -> None:
    payloads = notification_payloads()
    note_text = child_note_prefix("root:1", "note") + "tests green on branch"
    note_data = {**payloads["child_idle"], "text": note_text}
    assert "display_only" not in note_data

    with ConversationStore(tmp_path) as store:
        session_id = store.session_id
        wakes: list[str] = []
        loop = AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty())
        loop.set_background_wake_callback(lambda: wakes.append("wake"))
        try:
            flow = await loop._ensure_step_delivery()
            produced = await flow.produce(NotificationInput("child_idle", note_data))
            assert produced.changed
            note_id = produced.entries[0].id
            assert wakes == []
            assert not flow.has_pending_edge
            # not a new wake input, so it cannot re-admit a stalled inbox wake
            assert flow.wake_inputs() == frozenset()
            assert loop.notification_system_message() is None
            assert not loop.schedule_notification_turn()
            flow.capacity_changed()
            loop.notify_background_persisted()
            assert wakes == []
            assert not flow.has_pending_edge
        finally:
            await loop.close()

    backend = FakeBackend([
        ScriptedTurn([TextContent("first reply")]),
        ScriptedTurn([TextContent("second reply")]),
    ])
    with ConversationStore(tmp_path, session_id=session_id) as store:
        wakes = []
        loop = AgentLoop(backend, store, skill_catalog=SkillCatalog.empty())
        loop.set_background_wake_callback(lambda: wakes.append("wake"))
        try:
            # Restart/resume must still not wake idle for passive routine progress.
            assert loop.notification_system_message() is None
            assert not loop.schedule_notification_turn()
            assert wakes == []
            assert backend.calls == []

            await _collect(loop.run_turn("status check", origin=MessageOrigin.USER))
            assert len(backend.calls) == 1
            first_messages, _ = backend.calls[0]
            first_dump = json.dumps([m.to_dict() for m in first_messages])
            assert "Ordinary child updates" in first_dump
            assert "tests green on branch" in first_dump
            assert note_id not in store.delivery_fold.active_notifications

            # Delivered once: the following real turn does not repeat it.
            await _collect(loop.run_turn("next step", origin=MessageOrigin.USER))
            assert len(backend.calls) == 2
            second_messages, _ = backend.calls[1]
            second_dump = json.dumps([m.to_dict() for m in second_messages])
            assert "tests green on branch" not in second_dump
        finally:
            await loop.close()


@pytest.mark.asyncio
async def test_tui_real_render_path_shows_passive_note_once_without_idle_wake(
    tmp_path: Path,
) -> None:
    output = StringIO()
    backend = FakeBackend([ScriptedTurn([TextContent("user turn saw note")])])
    with ConversationStore(tmp_path) as store:
        session_id = store.session_id
        loop = AgentLoop(backend, store, skill_catalog=SkillCatalog.empty(), skip_mcp_mount=True)
        app = TUIApp(
            loop,
            provider="codex",
            model="offline",
            console=Console(file=output, force_terminal=False, width=160),
        )
        child_store = ConversationStore(tmp_path / "child")
        try:
            child_store.start_agent_lifecycle(
                model="offline",
                handle="root:1",
                started_at="2026-12-30T00:00:00+00:00",
                depth=1,
                agent_type="worker",
                description="worker",
            )
            bind_notice_owner(loop._background_owner, child_store, "root:1")
            async with owned_app(app):
                flow = await loop._ensure_step_delivery()
                # Publish a routine progress note WITHOUT display_only via channel.publish_idle.
                entry = await loop._background_owner.conversation_channel.publish_idle(
                    child_instance_id="root:1",
                    child_session_path=str(child_store.session_dir),
                    description="worker",
                    text="milestone reached cleanly",
                    prefix=child_note_prefix("root:1", "note"),
                    priority=True,
                )
                assert entry is not None
                assert "display_only" not in entry.data
                if app._background_drain is not None:
                    await await_or_fail(app._background_drain, what="tui live note drain")
                rendered = output.getvalue()
                assert "note ← worker :1 · running" in rendered
                assert rendered.count("milestone reached cleanly") == 1
                assert store.is_agent_notification_presented_to_tui(entry.id)
                assert not flow.has_pending_edge
                assert not loop.schedule_notification_turn()
                assert backend.calls == []

                # User turn delivers the passive routine note once and acknowledges it.
                await _collect(loop.run_turn("check progress", origin=MessageOrigin.USER))
                assert len(backend.calls) == 1
                messages, _ = backend.calls[0]
                assert "milestone reached cleanly" in json.dumps([m.to_dict() for m in messages])
                assert entry.id not in store.delivery_fold.active_notifications
        finally:
            child_store.close()

    # Reopening and replaying through the real TUI transcript rebuild still renders once without waking.
    reopened_output = StringIO()
    with ConversationStore(tmp_path, session_id=session_id) as store:
        loop = AgentLoop(FakeBackend([]), store, skill_catalog=SkillCatalog.empty(), skip_mcp_mount=True)
        app = TUIApp(
            loop,
            provider="codex",
            model="offline",
            console=Console(file=reopened_output, force_terminal=False, width=160),
        )
        async with owned_app(app):
            await app._rebuild_transcript_async()
            replayed = reopened_output.getvalue()
            assert "note ← worker :1 · running" in replayed
            assert replayed.count("milestone reached cleanly") == 1
            assert not loop.schedule_notification_turn()


@pytest.mark.platform
@pytest.mark.asyncio
async def test_serve_real_render_path_passive_note_does_not_wake_idle(
    tmp_path: Path,
) -> None:
    backend = FakeBackend([
        ScriptedTurn([TextContent("saw passive updates")]),
        ScriptedTurn([TextContent("saw blocker")]),
    ])
    server = ZetaServer(
        provider="codex",
        home=tmp_path / "home",
        cwd=tmp_path,
        socket_path=short_socket_path(tmp_path),
        backend_factory=lambda *_: (backend, "offline"),
    )
    client = await _start_serve_client(server)
    child_store: ConversationStore | None = None
    try:
        await client.request(
            "hello",
            "hello",
            {
                "protocol_version": "1.2",
                "features": ["child_runs", "child_recovery", "session_replay_seq"],
            },
        )
        created = await client.request("new", "new_session", {"provider": "codex"})
        session_id = created["result"]["session"]["session_id"]
        scope = {"session_id": session_id}
        joined = await client.request("sub", "session_history_and_subscribe", scope)
        assert "result" in joined, joined

        loop = server.controllers.attached().runtime.loop
        assert loop is not None
        root = loop.store
        channel = loop._background_owner.conversation_channel
        run_id = f"{session_id}:1"

        child_store = await asyncio.to_thread(
            ConversationStore,
            root.session_dir / "agents",
            session_id="1",
            _storage_lease=root._storage_lease,
        )
        child_store.start_agent_lifecycle(
            model="offline",
            handle=run_id,
            started_at="2026-12-30T00:00:00+00:00",
            depth=1,
            agent_type="general",
            description="worker",
        )
        owner = ChildRunTransitionOwner(child_store, "agent-call", background=True)
        owner._tree = loop._background_owner
        owner.run_id = run_id
        loop._background_owner._runs[run_id] = owner
        done = asyncio.get_running_loop().create_future()
        done.set_result(None)
        loop._background_owner.register(
            run_id, lambda: None, done,
            parent_store=root, parent_instance_id=None, description="worker",
        )

        # Routine progress streams live and in history without waking idle.
        note_entry = await channel.publish_idle(
            child_instance_id=run_id,
            child_session_path=str(child_store.session_dir),
            description="worker",
            text="serve passive milestone",
            prefix=child_note_prefix(run_id, "note"),
            priority=True,
        )
        assert note_entry is not None
        assert "display_only" not in note_entry.data
        live_note = await await_or_fail(client.event("child_idle"), what="serve live passive note")
        assert live_note["data"]["notification_id"] == note_entry.id
        assert "serve passive milestone" in live_note["data"]["text"]
        assert not loop.schedule_notification_turn()
        assert backend.calls == []

        history = await client.request("hist", "session_history", scope)
        by_id = {
            row["id"]: row["notification"]
            for row in history["result"]["messages"]
            if "notification" in row
        }
        assert note_entry.id in by_id
        assert "serve passive milestone" in root.agent_latest_updates()[run_id]

        # The next real user send receives the note and acknowledges it.
        sent = await client.request("send", "send", {**scope, "text": "next real turn"})
        assert "result" in sent, sent
        await await_or_fail(client.event("turn_end"), what="serve user turn end")
        assert len(backend.calls) == 1
        user_turn_dump = json.dumps([m.to_dict() for m in backend.calls[0][0]])
        assert "serve passive milestone" in user_turn_dump
        assert not root.delivery_fold.active_notifications

        await channel.publish_note(
            child_instance_id=run_id,
            child_session_path=str(child_store.session_dir),
            note="needs an owner",
            note_kind="blocker",
        )
        await await_or_fail(client.event("turn_end"), what="serve blocker wake turn")
        assert len(backend.calls) == 2
        assert "needs an owner" in json.dumps([m.to_dict() for m in backend.calls[1][0]])
    finally:
        await client.close()
        await server.close()
        if child_store is not None:
            child_store.close()

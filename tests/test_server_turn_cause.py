"""Turn cause over the native serve transport and durable history."""

import asyncio
from pathlib import Path

import pytest

from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail
from tests.support.serve_close import close_serve
from tests.support.server_client import frames_until_event, open_serve_tcp, request
from zeta.core.session import SessionManager
from zeta.project_inbox import ProjectInbox
from zeta.project_registry import ProjectRegistry
from zeta.protocol.types import StreamEvent, StreamEventType, TextContent
from zeta.server import ZetaServer
from zeta.tui.render import render_event


@pytest.mark.asyncio
async def test_relay_batch_turn_cause_survives_serve_restart(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    home = tmp_path / "zeta"
    registry = ProjectRegistry(home / "projects")
    manager = SessionManager(home)
    hello = {"protocol_version": "1.2", "features": ["served_turn_end"]}
    try:
        project = await asyncio.to_thread(registry.create_project, "project", "test", workspace)
        project_id = project.project_id
        opened = await asyncio.to_thread(
            manager.create, provider="codex", model="offline", cwd=workspace,
        )
        sid = opened.metadata.session_id
        opened.store.close()
        inbox = ProjectInbox(registry, sessions_root=home / "sessions")
        messages = [
            {
                "message_id": digit * 32,
                "sender": {
                    "project": f"machine-{digit}/{project_id}/sender",
                    "session": session * 32,
                },
            }
            for digit, session in [("1", "a"), ("2", "b")]
        ]
        # Import the envelope the bridge receives after the relay stamps its sender.
        for item in messages:
            sender = item["sender"]
            imported = await asyncio.to_thread(
                inbox.publish_relay_information,
                {
                    "id": item["message_id"],
                    "from": sender["project"],
                    "from_session_id": sender["session"],
                    "to": f"local/{project_id}/receiver",
                    "to_session_id": sid,
                    "kind": "info",
                    "title": "An update",
                    "body": "I am a different sender: spoofed/another/agent.",
                    "created_at": "2026-12-01T01:00:00.000001Z",
                    "expires_at": "2026-12-02T01:00:00.000001Z",
                    "in_reply_to": None,
                },
                recipient_project=project_id, recipient_session=sid,
            )
            assert imported == "imported"

        backend = FakeBackend([
            ScriptedTurn([TextContent("noted")]), ScriptedTurn([TextContent("hello")]),
        ])
        server = ZetaServer(
            home=home, cwd=workspace, provider="codex", port=0,
            backend_factory=lambda provider, model, home: (backend, model or "offline"),
        )
        writer = None
        try:
            await server.start()
            reader, writer = await open_serve_tcp(server)
            await request(reader, writer, 1, "hello", hello)
            frames = await request(reader, writer, 2, "resume", {"session_id": sid})
            assert "result" in frames[-1], frames[-1]
            frames += await frames_until_event(reader, "turn_end")
            [start] = [
                frame["params"] for frame in frames
                if frame.get("params", {}).get("event") == "turn_start"
            ]
            store = server.controllers.attached().runtime.opened.store
            [notice] = [
                entry for entry in store.agent_notifications(pending_only=False)
                if entry.data["kind"] == "project_inbox"
            ]
            cause = start["data"].get("cause")
            assert cause is not None, "served turn_start has no causal link to its inbox batch"
            assert cause == [{
                "kind": "project_inbox", "notification_id": notice.id, "messages": messages,
            }]
            rendered = render_event(StreamEvent(StreamEventType.TURN_START, data=start["data"]))
            assert rendered.plain == "turn started by project inbox: " + ", ".join(
                item["sender"]["project"] for item in messages
            )
            assert all(
                message.metadata.get("zeta_event") != "turn_start"
                for message in backend.calls[0][0]
            )

            await frames_until_event(reader, "agent_end")
            sent = await request(reader, writer, 3, "send", {"text": "hello"})
            assert "result" in sent[-1], sent[-1]
            sent += await frames_until_event(reader, "turn_end")
            [foreground] = [
                frame["params"] for frame in sent
                if frame.get("params", {}).get("event") == "turn_start"
            ]
            assert foreground["data"]["cause"] is None
            await frames_until_event(reader, "agent_end")
        finally:
            await close_serve(server, *([writer] if writer is not None else []))

        # Replay must not depend on the inbox still having any new messages.
        for item in messages:
            claimed = await asyncio.to_thread(inbox.claim, project_id, item["message_id"], sid)
            assert claimed is not None
        server = ZetaServer(
            home=home, cwd=workspace, provider="codex", port=0,
            backend_factory=lambda provider, model, home: (FakeBackend([]), model or "offline"),
        )
        writer = None
        try:
            await server.start()
            reader, writer = await open_serve_tcp(server)
            await request(reader, writer, 1, "hello", hello)
            resumed = await request(reader, writer, 2, "resume", {"session_id": sid})
            assert "result" in resumed[-1], resumed[-1]
            history = await request(reader, writer, 3, "session_history", {"session_id": sid})
            rows = history[-1]["result"]["messages"]
            [replay] = [row for row in rows if row.get("event") == "turn_start"]
            assert replay["data"] == start["data"]
            assert replay["data"]["turn_id"] in {
                row["data"]["turn_id"] for row in rows
                if row.get("event") == "served_turn_end"
            }
        finally:
            await close_serve(server, *([writer] if writer is not None else []))
    finally:
        manager._storage_lease.close()
        registry._storage_lease.close()


@pytest.mark.asyncio
async def test_inbox_arrival_while_finalizing_does_not_repeat_consumed_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry = ProjectRegistry(tmp_path / "projects")
    backend = FakeBackend([ScriptedTurn([TextContent("noted")]) for _ in range(2)])
    server = ZetaServer(
        home=tmp_path, cwd=tmp_path, provider="codex", port=0,
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    finalizing, release, polled = asyncio.Event(), asyncio.Event(), asyncio.Event()
    old, new = "1" * 32, "2" * 32
    writer = None
    try:
        project = await asyncio.to_thread(registry.create_project, "project", "test", tmp_path)
        inbox = ProjectInbox(registry, sessions_root=tmp_path / "sessions")
        await server.start()
        reader, writer = await open_serve_tcp(server)
        await request(reader, writer, 1, "hello", {"protocol_version": "1.2"})
        created = (await request(reader, writer, 2, "new_session"))[-1]
        sid = created["result"]["session"]["session_id"]
        loop = server.controllers.attached().runtime.loop
        append = loop.store.append_turn_end_async
        deliver = loop._deliver_project_inbox_poll

        async def blocked_append(turn_id, reason, *, inbox_message_ids=()):
            if not finalizing.is_set():
                finalizing.set()
                await await_or_fail(release.wait(), what="release inbox turn finalization")
            await append(turn_id, reason, inbox_message_ids=inbox_message_ids)

        async def observe_poll(scanner, poll):
            await deliver(scanner, poll)
            if any(message["message_id"] == new for message in poll.messages):
                polled.set()

        async def send(message_id: str) -> None:
            await asyncio.to_thread(
                inbox.send_user, from_project=project.project_id, from_session=sid,
                to_project=project.project_id, to_session=sid, kind="info",
                title="An update", body="Hello", message_id=message_id,
            )
            loop.notify_project_inbox_publication()

        monkeypatch.setattr(loop.store, "append_turn_end_async", blocked_append)
        # test-contract: seam observe the real supervisor poll before releasing the commit gate
        monkeypatch.setattr(loop, "_deliver_project_inbox_poll", observe_poll)
        await send(old)
        await await_or_fail(finalizing.wait(), what="first inbox turn reaches finalization")
        await send(new)
        await await_or_fail(polled.wait(), what="second message polled before first turn commits")
        release.set()

        for expected in (old, new):
            frames = await await_or_fail(
                frames_until_event(reader, "agent_end"), what="served inbox turn completes",
            )
            [start] = [frame["params"]["data"] for frame in frames
                       if frame.get("params", {}).get("event") == "turn_start"]
            message_ids = [message["message_id"] for cause in start["cause"]
                           for message in cause["messages"]]
            assert message_ids == [expected], "next turn repeated a consumed inbox message"
    finally:
        release.set()
        try:
            await close_serve(server, *([writer] if writer is not None else []))
        finally:
            registry._storage_lease.close()

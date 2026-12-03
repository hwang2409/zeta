"""Turn cause over the native serve transport and durable history."""

import asyncio
from pathlib import Path

import pytest

from tests.support.fake_backend import FakeBackend, ScriptedTurn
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

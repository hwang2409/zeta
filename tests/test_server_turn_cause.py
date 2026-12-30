"""Turn cause over the native serve transport and durable history."""

import asyncio
from pathlib import Path

import pytest

from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail
from tests.support.serve_close import close_serve
from tests.support.server_client import (
    frames_until_event,
    open_serve_tcp,
    request,
    send,
)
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
    # Auto-memory would take the scripted replies: its resume catch-up can
    # reconcile the inbox notification row before the wake turn calls the model.
    (home / "settings.toml").write_text("[memory]\nauto = false\n", encoding="utf-8")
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
            runtime = server.controllers.attached().runtime
            # agent_end closes every served turn, after its turn_end or error.
            frames += await frames_until_event(reader, "agent_end")
            ended = [frame.get("params", {}).get("event") for frame in frames]
            assert "turn_end" in ended and "error" not in ended, frames
            [start] = [
                frame["params"] for frame in frames
                if frame.get("params", {}).get("event") == "turn_start"
            ]
            store = runtime.opened.store
            [notice] = [
                entry for entry in store.agent_notifications(pending_only=False)
                if entry.data["kind"] == "project_inbox"
            ]
            cause = start["data"].get("cause")
            assert cause is not None, "served turn_start has no causal link to its inbox batch"
            assert cause == [{
                "kind": "project_inbox", "notification_id": notice.id, "messages": messages,
            }]
            # The TUI shows no wake-cause row; the cause stays in the served data.
            assert render_event(StreamEvent(StreamEventType.TURN_START, data=start["data"])) is None
            assert all(
                message.metadata.get("zeta_event") != "turn_start"
                for message in backend.calls[0][0]
            )

            sent = await request(reader, writer, 3, "send", {"text": "hello"})
            assert "result" in sent[-1], sent[-1]
            sent += await frames_until_event(reader, "agent_end")
            ended = [frame.get("params", {}).get("event") for frame in sent]
            assert "turn_end" in ended and "error" not in ended, sent
            [foreground] = [
                frame["params"] for frame in sent
                if frame.get("params", {}).get("event") == "turn_start"
            ]
            assert foreground["data"]["cause"] is None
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
@pytest.mark.parametrize("settlement", ["completed", "append_error", "foreground_cancel"])
async def test_inbox_arrival_while_finalizing_does_not_repeat_consumed_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, settlement: str,
) -> None:
    registry = ProjectRegistry(tmp_path / "projects")
    backend = FakeBackend([ScriptedTurn([TextContent("noted")]) for _ in range(2)])
    server = ZetaServer(
        home=tmp_path, cwd=tmp_path, provider="codex", port=0,
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    finalizing, release, polled = asyncio.Event(), asyncio.Event(), asyncio.Event()
    second_finalizing = asyncio.Event()
    acknowledging, finish_completion = asyncio.Event(), asyncio.Event()
    receipts: list[tuple[str, ...]] = []
    completed_before_second = frozenset()
    old, new = "1" * 32, "2" * 32
    writer = None
    try:
        project = await asyncio.to_thread(registry.create_project, "project", "test", tmp_path)
        inbox = ProjectInbox(registry, sessions_root=tmp_path / "sessions")
        await server.start()
        reader, writer = await open_serve_tcp(server)
        await request(reader, writer, 1, "hello", {
            "protocol_version": "1.2", "features": ["abort_scope"],
        })
        created = (await request(reader, writer, 2, "new_session"))[-1]
        sid = created["result"]["session"]["session_id"]
        attached = server.controllers.attached()
        loop = attached.runtime.loop
        append = loop.store.append_turn_end_async
        deliver = loop._deliver_project_inbox_poll

        async def blocked_append(turn_id, reason, *, inbox_message_ids=()):
            nonlocal completed_before_second
            receipts.append(inbox_message_ids)
            if len(receipts) == 1:
                finalizing.set()
                await await_or_fail(release.wait(), what="release inbox turn finalization")
                if settlement == "append_error":
                    raise OSError("inbox turn append failed")
            else:
                completed_before_second = loop.store.delivery_fold.completed_inbox_message_ids
                second_finalizing.set()
            await append(turn_id, reason, inbox_message_ids=inbox_message_ids)

        async def observe_poll(scanner, poll):
            await deliver(scanner, poll)
            if any(message["message_id"] == new for message in poll.messages):
                polled.set()

        async def hold_first_completion() -> None:
            if not acknowledging.is_set():
                acknowledging.set()
                await await_or_fail(finish_completion.wait(), what="first provider completion")

        async def send_message(message_id: str) -> None:
            await asyncio.to_thread(
                inbox.send_user, from_project=project.project_id, from_session=sid,
                to_project=project.project_id, to_session=sid, kind="info",
                title="An update", body="Hello", message_id=message_id,
            )
            loop.notify_project_inbox_publication()

        monkeypatch.setattr(loop.store, "append_turn_end_async", blocked_append)
        # test-contract: seam observe the real supervisor poll before releasing the commit gate
        monkeypatch.setattr(loop, "_deliver_project_inbox_poll", observe_poll)
        if settlement == "foreground_cancel":
            # test-contract: seam block after provider acceptance, before turn completion
            monkeypatch.setattr(loop, "on_completion_success", hold_first_completion)
        await send_message(old)
        if settlement == "foreground_cancel":
            await await_or_fail(acknowledging.wait(), what="first inbox wake acknowledged")
            first_task = attached.control._turn_task
            await send_message(new)
            await await_or_fail(polled.wait(), what="next inbox message queued before abort")
            await send(reader, writer, 3, "abort", {"scope": "foreground"})
            await await_or_fail(finalizing.wait(), what="first inbox turn cancel reaches finalization")
        else:
            await await_or_fail(finalizing.wait(), what="first inbox turn reaches finalization")
            first_task = attached.control._turn_task
            await send_message(new)
            await await_or_fail(polled.wait(), what="second message polled before first turn commits")
        if attached.control._turn_task is not first_task:
            # If admission leaks, force the second turn through acknowledgement
            # before opening the first commit gate.
            await await_or_fail(second_finalizing.wait(), what="overlapping wake acknowledges")
        assert not second_finalizing.is_set(), "next inbox turn acknowledged before prior finalizer released"
        release.set()

        if settlement == "foreground_cancel":
            aborted = await await_or_fail(
                frames_until_event(reader, "turn_aborted"), what="public foreground abort completes",
            )
            assert any(frame.get("result") == {"aborted": True} for frame in aborted)
        expected_turns = (new,) if settlement == "foreground_cancel" else (old, new)
        for expected in expected_turns:
            frames = await await_or_fail(
                frames_until_event(reader, "agent_end"), what="served inbox turn completes",
            )
            [start] = [frame["params"]["data"] for frame in frames
                       if frame.get("params", {}).get("event") == "turn_start"]
            message_ids = [message["message_id"] for cause in start["cause"]
                           for message in cause["messages"]]
            assert message_ids == [expected], "next turn repeated a consumed inbox message"
        # An incomplete first turn leaves its input eligible for retry. The
        # second turn may commit it only after the first slot has released.
        assert completed_before_second == ({old} if settlement == "completed" else set())
        assert receipts == [
            () if settlement == "foreground_cancel" else (old,),
            (new,) if settlement == "completed" else (old, new),
        ]
        assert loop.store.delivery_fold.completed_inbox_message_ids == {old, new}
    finally:
        finish_completion.set()
        release.set()
        try:
            await close_serve(server, *([writer] if writer is not None else []))
        finally:
            registry._storage_lease.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["pre-ack", "after-start", "finalize", "mixed-input"])
async def test_serve_inbox_failed_wake_does_not_spin_and_recovers_on_new_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str,
) -> None:
    import zeta.project_inbox as project_inbox_module
    from tests.support.branch_reads import resident_entries
    from zeta.protocol.types import ErrorInfo, Message, MessageRole
    from zeta.providers.completion import owned_completion

    mixed_input = failure == "mixed-input"
    dispatched: list[list[tuple[str, tuple[str, ...]]]] = []

    class FailOnce(FakeBackend):
        @owned_completion
        async def complete(self, messages, tool_schemas):
            del tool_schemas
            # The live delivery suffix is last; prior batches can also be in history.
            notifications = next(
                (m.metadata["notifications"] for m in reversed(messages) if "notifications" in m.metadata),
                [],
            )
            dispatched.append([(item["kind"], tuple(item.get("message_ids", ()))) for item in notifications])
            if len(dispatched) == 1 and failure in {"pre-ack", "after-start"}:
                if failure == "after-start":
                    yield StreamEvent(StreamEventType.MESSAGE_START)
                yield StreamEvent(StreamEventType.ERROR, error=ErrorInfo(
                    "http_error", "unauthorized", status_code=401,
                ))
                return
            yield StreamEvent(StreamEventType.MESSAGE_START)
            yield StreamEvent(StreamEventType.MESSAGE_END, message=Message(
                MessageRole.ASSISTANT, [TextContent("handled")],
            ))

    # test-contract: seam expire wake claims without waiting for the filesystem TTL.
    monkeypatch.setattr(project_inbox_module, "_WAKE_CLAIM_SECONDS", 0)
    registry = ProjectRegistry(tmp_path / "projects")
    (tmp_path / "settings.toml").write_text("[memory]\nauto = false\n", encoding="utf-8")
    backend = FailOnce([])
    server = ZetaServer(
        home=tmp_path, cwd=tmp_path, provider="codex", port=0,
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    writer = None
    old, new = "1" * 32, "2" * 32
    try:
        project = await asyncio.to_thread(registry.create_project, "project", "test", tmp_path)
        inbox = ProjectInbox(registry, sessions_root=tmp_path / "sessions")
        await server.start()
        reader, writer = await open_serve_tcp(server)
        await request(reader, writer, 1, "hello", {"protocol_version": "1.2"})
        created = (await request(reader, writer, 2, "new_session"))[-1]
        sid = created["result"]["session"]["session_id"]
        attached = server.controllers.attached()
        loop = attached.runtime.loop

        async def publish(message_id: str) -> None:
            await asyncio.to_thread(
                inbox.send_user, from_project=project.project_id, from_session=sid,
                to_project=project.project_id, to_session=sid, kind="info",
                title="Update", body="hello", message_id=message_id,
            )
            loop.notify_project_inbox_publication()

        acknowledged = failure in {"after-start", "finalize"}
        if failure == "finalize":
            append_end = loop.store.append_turn_end_async

            async def fail_first_inbox_commit(turn_id, reason, *, inbox_message_ids=()):
                if inbox_message_ids == (old,):
                    raise OSError("synthetic turn-end write failure")
                return await append_end(turn_id, reason, inbox_message_ids=inbox_message_ids)

            # test-contract: seam fail the deferred write, after the provider returned successfully.
            monkeypatch.setattr(loop.store, "append_turn_end_async", fail_first_inbox_commit)
        if mixed_input:
            task_entry = loop.store.append_task_notification(
                task_id="mixed-task", command="synthetic", exit_code=1,
            )
            prepare = loop.context_assembler.prepare_context
            first = True

            async def fail_first_preparation(**kwargs):
                nonlocal first
                if first:
                    first = False
                    pending = loop.store.delivery_fold.active_notifications
                    assert task_entry.id in pending
                    assert any(e.data.get("message_ids") == [old] for e in pending.values())
                    raise OSError("synthetic pre-provider failure")
                return await prepare(**kwargs)

            # test-contract: seam fail before provider dispatch with the mixed receipt pending.
            monkeypatch.setattr(loop.context_assembler, "prepare_context", fail_first_preparation)

        await publish(old)
        frames = await await_or_fail(frames_until_event(reader, "agent_end"), what="failed wake ends")
        assert any(frame.get("params", {}).get("event") == "error" for frame in frames)
        assert old not in loop.store.delivery_fold.completed_inbox_message_ids
        assert dispatched == ([] if mixed_input else [[("project_inbox", (old,))]])
        if acknowledged:
            assert not any(
                entry.data.get("message_ids") == [old]
                for entry in loop.store.delivery_fold.active_notifications.values()
            ), "the first inbox row was not acknowledged before finalization"
        # test-contract: seam force a rescan with an expired wake claim, without sleeping for the TTL.
        loop._inbox_scanner.rescan_pending = True
        await loop._poll_project_inbox_once()
        if task := attached.control._turn_task:
            await await_or_fail(task, what="rescan wake settles")
        assert sum(
            entry.type == "warning" and entry.data.get("kind") == "wake_start"
            for entry in resident_entries(loop.store)
        ) == 1, "unchanged inbox retried after a failed served wake"
        assert loop.notification_system_message() is None
        if acknowledged:
            assert any(
                entry.data.get("message_ids") == [old]
                for entry in loop.store.delivery_fold.active_notifications.values()
            ), "expired claim did not republish the same inbox ID"

        await publish(new)
        frames = await await_or_fail(frames_until_event(reader, "agent_end"), what="new work ends")
        if mixed_input:
            # The wake cause lists all pending input. Dispatch first reuses the
            # surviving task from the staged receipt; inbox IDs belong to its successor.
            assert dispatched[0] == [("task_exited", ())]
            frames += await await_or_fail(
                frames_until_event(reader, "agent_end"), what="inbox successor ends",
            )
        assert not any(frame.get("params", {}).get("event") == "error" for frame in frames)
        assert dispatched[1:] == [[("project_inbox", (old, new))]]
        assert loop.store.delivery_fold.completed_inbox_message_ids == {old, new}
        if mixed_input:
            assert task_entry.id not in loop.store.delivery_fold.active_notifications
    finally:
        try:
            await close_serve(server, *([writer] if writer is not None else []))
        finally:
            registry._storage_lease.close()

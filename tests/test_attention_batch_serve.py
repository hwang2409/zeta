from __future__ import annotations

import asyncio
import json
import threading
from dataclasses import replace
from pathlib import Path

import pytest

from tests.support.owned import await_or_fail, hang_guard, owned_app
from tests.support.serve_close import close_serve
from tests.support.server_client import read_until
from tests.test_attention_batch_ui import (
    _make_app,
    _press,
    _rendered_text,
    _session,
    _wait_for_records,
)
from tests.test_attention_batch_ui import _request as _seed_attention
from tests.test_server import (
    _connect,
    _ready_extensions,
    _request,
    _seed_slash_fixtures,
)
from zeta.attention_records import AttentionStore
from zeta.attention_replies import AttentionReplies
from zeta.project_inbox import ProjectInbox
from zeta.project_registry import ProjectRegistry
from zeta.runtime.loop import AgentLoop
from zeta.server import ZetaServer
from zeta.server.slash_commands import ServerSlashSession
from zeta.skills import SkillCatalog
from zeta.tools.list_attention import register as register_list_attention
from zeta.tools.registry import ToolRegistry


async def _start_publication_watcher(loop, *, turn_active: bool = False) -> asyncio.Task[None]:
    loop._project_inbox_owner_loop = asyncio.get_running_loop()
    loop._project_inbox_publication_event = asyncio.Event()
    # Subscribe before the supervisor starts, as activation does: the inbox
    # write's wake is then the only way a publication reaches the poller.
    await loop._subscribe_project_inbox_wake()
    # test-contract: a real owner is mid-turn when an in-process publication
    # arrives, so the supervisor's idle tick is suppressed; only the wake
    # delivers. this lets the wake tests fail if the wake is removed.
    loop._turn_active = turn_active
    return asyncio.create_task(loop._project_inbox_supervisor())


async def _stop_publication_watcher(watcher: asyncio.Task[None]) -> None:
    watcher.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(watcher, 10)


async def _await_inbox_notice(store, *, what: str, message_id: str | None = None) -> list:
    """Wait for the supervisor to deliver a matching durable inbox notice."""
    async with asyncio.timeout(10):
        while not (notices := [
            notice for notice in store.agent_notifications()
            if message_id is None or message_id in notice.data.get("message_ids", ())
        ]):
            # test-contract: latency poll the delivered durable inbox notice
            await asyncio.sleep(0.02)
    return notices


def _seed_inbox(registry, tmp_path: Path, project_id: str, session_id: str) -> str:
    """Put one durable inbox message in the owner's own project inbox."""
    inbox = ProjectInbox(registry, sessions_root=tmp_path / "home" / "sessions")
    return inbox.send(
        from_project=project_id,
        from_session="f" * 32,
        to_project=project_id,
        to_session=session_id,
        kind="info",
        title="seeded",
        body="deliver on the next poll",
    )


@pytest.mark.asyncio
async def test_project_attention_queue_matches_across_surfaces(tmp_path: Path) -> None:
    project = _seed_slash_fixtures(tmp_path)
    home = tmp_path / "home"
    server = ZetaServer(home=home, cwd=project, port=0, provider="codex")
    reader, writer = await _connect(server)
    predecessors = []
    tools = None
    try:
        async def rpc(method, params):
            response = (await _request(reader, writer, method, method, params))[-1]
            assert "result" in response, response
            return response["result"]

        await rpc("hello", {"protocol_version": "1.0", "client_version": "1.1", "features": ["state_read_v1"]})
        runtime = server.controllers.attached().runtime
        await asyncio.to_thread(runtime.manager.project_registry.create_project, "local", "test", project)
        session_id = (await rpc("new_session", {"provider": "codex"}))["session"]["session_id"]
        opened = runtime.opened
        project_id = opened.metadata.project_id
        foreign = await asyncio.to_thread(runtime.manager.project_registry.create_project, "foreign", "test")
        for owner_project in (project_id, foreign.project_id):
            predecessors.append(await asyncio.to_thread(_session, home, owner_project))
        dead, other = predecessors
        rows = []
        for owner, kind, title, expected in (
            (opened, "decision", "Pick a database", "action"),
            (dead, "deferred", "Revisit the budget", "action"),
            (dead, "answer", "Build finished", "fyi"),
            (dead, "decided", "Use the blue theme", "fyi"),
            (dead, "answer", "Historical open answer", "fyi"),
            (dead, "decided", "Historical open decided", "fyi"),
            (opened, "decision", "Already resolved", None),
            (other, "decision", "Foreign project choice", "elsewhere"),
        ):
            record = await asyncio.to_thread(_seed_attention, owner, owner.metadata.project_id, title, kind=kind)
            if title.startswith("Historical"):
                store = AttentionStore(owner.store.session_dir, writer_epoch=5)
                record = replace(record, status="open", resolved_at=None)
                await asyncio.to_thread(store.replace, record)
            rows.append((record, expected))
            if title == "Already resolved":
                store = AttentionStore(owner.store.session_dir, writer_epoch=5)
                await asyncio.to_thread(store.replace, replace(record, status="resolved", resolved_at=record.created_at))
        # A record in the right session directory still has to match its owner's project.
        await asyncio.to_thread(_seed_attention, opened, foreign.project_id, "Mismatched project")
        dead.store.close()
        sessions = await rpc("state_sessions", {"project_id": project_id})
        assert {row["session_id"]: (row["attention_open"], row["attention_count"]) for row in sessions["items"]} == {
            session_id: (1, 3),  # live decision; resolved and mismatched records count only as stored slots
            dead.metadata.session_id: (1, 5),  # one deferred item and four FYI notes
        }
        detail = await rpc("state_session", {"session_id": session_id, "collection": "agents"})
        assert (detail["session"]["attention_open"], detail["session"]["attention_count"]) == (1, 3)
        tools = ToolRegistry(project, session_store=opened.store, skill_catalog=SkillCatalog.empty(), project_id=project_id)
        register_list_attention(tools)
        listing = tools.definitions_by_name["list_attention"].handler
        app = await _make_app(home, opened, session_id)
        async with owned_app(app):
            rendered = _rendered_text(app)
            assert "● 2 decisions · +1 in other projects " in rendered, rendered
            history = await rpc("state_attention", {"project_id": project_id, "status": "done"})
            new_notes = {record.id for record, expected in rows if expected == "fyi" and not record.title.startswith("Historical")}
            assert {row["attention_id"] for row in history["items"] if not row["requires_action"]} == new_notes
            assert "· 2 FYI" in rendered and "· 4 FYI" not in rendered
            for view in ("action", "fyi"):
                if view == "fyi":
                    _press(app, "f")
                rendered = _rendered_text(app)
                slash = (await rpc("slash_run", {"session_id": session_id, "text": f"/decisions {view}"}))["text"]
                page = await rpc("state_attention", {"project_id": project_id, "list": view})
                result = (await listing({"list": view}))["structuredContent"]
                queue_ids = {record.id for record, expected in rows if expected == view and (
                    view == "action" or record.title.startswith("Historical")
                )}
                assert {row["attention_id"] for row in page["items"]} == queue_ids
                assert {row["id"] for row in result["items"]} == queue_ids
                assert (result["action_required_total"], result["info_total"]) == (2, 2)
                for record, expected in rows:
                    # Project-scoped reads keep foreign decisions out; the TUI and /decisions show them.
                    shown = expected == view or (expected, view) == ("elsewhere", "action")
                    assert (record.title in rendered) == shown, rendered
                    assert (record.title in slash) == shown, slash
            assert "● 2 decisions" in rendered
            app._decisions_panel._selected_id = next(iter(new_notes))
            assert "d dismiss" not in "".join(text for line in app._decisions_panel.render_lines() for _, text in line)
            selected = next(record for record, _ in rows if record.title == "Historical open answer")
            app._decisions_panel._selected_id = selected.id
            _press(app, "d")
            await await_or_fail(
                asyncio.to_thread(_wait_for_records, home, dead.store.session_id, {selected.id}),
                what="dismiss FYI from a dead predecessor in the TUI",
            )
            await app._decisions_tick()
            assert selected.title not in _rendered_text(app)
            page = await rpc("state_attention", {"project_id": project_id, "status": "open", "list": "fyi"})
            remaining = next(record for record, _ in rows if record.title == "Historical open decided")
            assert [row["attention_id"] for row in page["items"]] == [remaining.id]
            await rpc("slash_run", {"session_id": session_id, "text": f"/decisions dismiss {remaining.id}"})
            result = (await listing({"list": "fyi"}))["structuredContent"]
            assert result["items"] == [] and result["action_required_total"] == 2
    finally:
        if tools is not None:
            await tools.close()
        for predecessor in predecessors:
            predecessor.store.close()
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_serve_decisions_lists_broken_record_without_body(tmp_path: Path) -> None:
    project = _seed_slash_fixtures(tmp_path)
    server = ZetaServer(home=tmp_path / "home", cwd=project, port=0, provider="codex")
    reader, writer, session_id = await _ready_extensions(server)
    try:
        opened = server.controllers.attached().runtime.opened
        assert opened is not None
        registry = server.controllers.attached().runtime.manager.project_registry
        assert registry is not None
        project_id = await asyncio.to_thread(registry.create_project, "broken", "test")
        record = await _seed_attention_record(
            AttentionStore(opened.store.session_dir, writer_epoch=5),
            session_id,
            project_id.project_id,
            "secret request",
        )
        path = opened.store.session_dir / "attention" / f"{record.id}.json"
        path.write_bytes(b'{"why":"secret request body"')
        raw_response = await _request(
            reader,
            writer,
            "broken-list",
            "slash_run",
            {"session_id": session_id, "text": "/decisions"},
        )
        response = raw_response[-1]["result"]["text"]
        assert record.id in response
        assert "attention/" in response
        assert "invalid_json" in response
        assert "secret request body" not in response
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_serve_decisions_batch_is_one_message_per_item_and_rejects_conflicts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def defer_inbox_activation(_loop):
        pass

    # test-contract: seam start the real supervisor only for the concurrent-seal case.
    monkeypatch.setattr(AgentLoop, "_activate_project_inbox", defer_inbox_activation)
    project = _seed_slash_fixtures(tmp_path)
    server = ZetaServer(home=tmp_path / "home", cwd=project, port=0, provider="codex")
    registry = ProjectRegistry(tmp_path / "home" / "projects")
    try:
        await asyncio.to_thread(registry.create_project, "serve attention", "test", project)
    finally:
        registry._storage_lease.close()
    reader, writer, session_id = await _ready_extensions(server)
    watcher = None
    try:
        opened = server.controllers.attached().runtime.opened
        assert opened is not None
        registry = server.controllers.attached().runtime.manager.project_registry
        assert registry is not None
        project_id = opened.metadata.project_id
        store = AttentionStore(opened.store.session_dir, writer_epoch=5)
        records = await await_or_fail(
            asyncio.gather(
                *(
                    asyncio.to_thread(
                        store.request,
                        session_id=session_id,
                        project_id=project_id,
                        entry_id=None,
                        entry_seq=None,
                        title=f"pick {index}",
                        why="choose",
                        options=("yes",),
                    )
                    for index in range(3)
                )
            ),
            what="create attention records",
        )
        payload = json.dumps([{"id": record.id, "reply": "yes"} for record in records])
        response = (
            await _request(
                reader,
                writer,
                "batch",
                "slash_run",
                {"session_id": session_id, "text": f"/decisions batch {payload}"},
            )
        )[-1]["result"]
        assert response["text"] == "replied to 3 attention item(s)"
        assert all(store.get(record.id).status == "resolved" for record in records)
        inbox = ProjectInbox(registry, sessions_root=tmp_path / "home" / "sessions")
        messages = (await asyncio.to_thread(inbox.list, project_id, session_id=session_id))["new"]
        # One message per item: each names its own item and carries only its own section.
        assert sorted(message["in_reply_to"] for message in messages) == sorted(record.id for record in records)
        for message in messages:
            assert [record.id for record in records if record.id in message["body"]] == [message["in_reply_to"]]

        broken_id = "e" * 32
        broken_path = opened.store.session_dir / "attention" / f"{broken_id}.json"
        broken_bytes = b'{"why":"do not expose"'
        broken_path.write_bytes(broken_bytes)
        refusal = (
            f"attention record {broken_id} is broken (invalid_json); "
            f"repair attention/{broken_id}.json before replying"
        )
        for command in ("reply", "dismiss"):
            response = (
                await _request(
                    reader,
                    writer,
                    f"broken-{command}",
                    "slash_run",
                    {
                        "session_id": session_id,
                        "text": f"/decisions {command} {broken_id} yes".rstrip(),
                    },
                )
            )[-1]["result"]
            assert response["text"] == refusal
        broken_payload = json.dumps([{"id": broken_id, "reply": "yes"}])
        response = (
            await _request(
                reader,
                writer,
                "broken-batch",
                "slash_run",
                {
                    "session_id": session_id,
                    "text": f"/decisions batch {broken_payload}",
                },
            )
        )[-1]["result"]
        assert response["text"] == refusal
        assert broken_path.read_bytes() == broken_bytes

        conflict = await asyncio.to_thread(
            store.request,
            session_id=session_id,
            project_id=project_id,
            entry_id=None,
            entry_seq=None,
            title="conflict",
            why="choose",
            options=("yes",),
        )
        await asyncio.to_thread(
            AttentionReplies(tmp_path / "home", session_id).stage, conflict.id, "staged"
        )
        conflict_payload = json.dumps(
            [{"id": conflict.id, "reply": "other"}], separators=(",", ":")
        )
        conflict_result = (
            await _request(
                reader,
                writer,
                "conflict",
                "slash_run",
                {
                    "session_id": session_id,
                    "text": f"/decisions batch {conflict_payload}",
                },
            )
        )[-1]["result"]
        assert conflict_result["text"] == (
            f"{conflict.id}: attention {conflict.id} has a staged reply in a TUI "
            "decisions popup; finish or exit that popup before acting on it here"
        )

        malformed = (
            await _request(
                reader,
                writer,
                "malformed",
                "slash_run",
                {"session_id": session_id, "text": "/decisions batch nope"},
            )
        )[-1]["result"]
        assert (
            malformed["text"]
            == "batch must be a JSON array of objects with id and reply"
        )

        sealed = await asyncio.to_thread(
            store.request,
            session_id=session_id,
            project_id=project_id,
            entry_id=None,
            entry_seq=None,
            title="sealed reply",
            why="choose",
            options=("yes",),
        )
        dismissible = await asyncio.to_thread(
            store.request,
            session_id=session_id,
            project_id=project_id,
            entry_id=None,
            entry_seq=None,
            title="status",
            why="inform",
            kind="deferred",
        )
        real_dismiss = AttentionReplies.dismiss
        injected = False

        def dismiss_after_concurrent_seal(replies: AttentionReplies, attention_id: str):
            nonlocal injected
            if not injected:
                injected = True
                sealer = AttentionReplies(tmp_path / "home", session_id)

                def stop_after_seal(_journal: Path) -> None:
                    raise RuntimeError("leave journal sealed")

                sealer._send_journal = stop_after_seal  # type: ignore[method-assign]
                with pytest.raises(RuntimeError, match="leave journal sealed"):
                    sealer.reply(sealed.id, "yes", session_id)
            return real_dismiss(replies, attention_id)

        loop = server.controllers.attached().runtime.loop
        assert loop is not None
        loop.tool_registry.project_id = project_id
        seeded = await asyncio.to_thread(
            _seed_inbox, registry, tmp_path, project_id, session_id
        )

        # test-contract: seam seal a second journal immediately before serve dismiss locks
        monkeypatch.setattr(AttentionReplies, "dismiss", dismiss_after_concurrent_seal)
        watcher = await _start_publication_watcher(loop, turn_active=True)
        dismissed = (
            await _request(
                reader,
                writer,
                "dismiss",
                "slash_run",
                {
                    "session_id": session_id,
                    "text": f"/decisions dismiss {dismissible.id}",
                },
            )
        )[-1]["result"]
        assert dismissed["text"] == f"dismissed {dismissible.id}"
        assert store.get(dismissible.id).status == "resolved"
        assert store.get(sealed.id).status == "open"
        assert not watcher.done()
        assert not loop._project_inbox_publication_event.is_set()
        # Explicit recovery still replays the journal and wakes the supervisor.
        await _request(reader, writer, "recover", "slash_run", {
            "session_id": session_id, "text": "/decisions action",
        })
        assert store.get(sealed.id).status == "resolved"
        notices = await _await_inbox_notice(
            opened.store, what="serve owner inbox delivery", message_id=seeded
        )
        assert any(seeded in notice.data["message_ids"] for notice in notices)
    finally:
        if watcher is not None:
            await _stop_publication_watcher(watcher)
        await close_serve(server, writer)


async def _seed_attention_record(
    store: AttentionStore, session_id: str, project_id: str, title: str
):
    return await asyncio.to_thread(
        store.request,
        session_id=session_id,
        project_id=project_id,
        entry_id=None,
        entry_seq=None,
        title=title,
        why="choose",
        options=("yes",),
    )


def _leave_sealed_reply(
    home: Path, session_id: str, attention_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    replies = AttentionReplies(home, session_id)

    def stop_after_seal(_journal: Path) -> None:
        raise RuntimeError("leave journal sealed")

    # test-contract: seam leave a sealed journal before the public adapter runs
    monkeypatch.setattr(replies, "_send_journal", stop_after_seal)
    with pytest.raises(Exception, match="leave journal sealed"):
        replies.reply(attention_id, "yes", session_id)


@pytest.mark.asyncio
async def test_serve_batch_sends_good_items_and_refuses_broken_one(
    tmp_path: Path,
) -> None:
    project = _seed_slash_fixtures(tmp_path)
    registry = ProjectRegistry(tmp_path / "home" / "projects")
    try:
        await asyncio.to_thread(registry.create_project, "serve attention", "test", project)
    finally:
        registry._storage_lease.close()
    server = ZetaServer(home=tmp_path / "home", cwd=project, port=0, provider="codex")
    reader, writer, session_id = await _ready_extensions(server)
    try:
        opened = server.controllers.attached().runtime.opened
        assert opened is not None
        registry = server.controllers.attached().runtime.manager.project_registry
        assert registry is not None
        project_id = opened.metadata.project_id
        assert project_id is not None
        store = AttentionStore(opened.store.session_dir, writer_epoch=5)
        good, bad = [
            await asyncio.to_thread(
                store.request,
                session_id=session_id,
                project_id=project_id,
                entry_id=None,
                entry_seq=None,
                title=f"pick {index}",
                why="choose",
                options=("yes",),
            )
            for index in range(2)
        ]
        bad_path = opened.store.session_dir / "attention" / f"{bad.id}.json"
        bad_path.write_bytes(b"{")
        payload = json.dumps(
            [{"id": good.id, "reply": "yes"}, {"id": bad.id, "reply": "yes"}]
        )
        response = (
            await _request(
                reader,
                writer,
                "mixed",
                "slash_run",
                {"session_id": session_id, "text": f"/decisions batch {payload}"},
            )
        )[-1]["result"]
        assert response["text"] == (
            "replied to 1 attention item(s)\n"
            f"attention record {bad.id} is broken (invalid_json); "
            f"repair attention/{bad.id}.json before replying"
        )
        assert store.get(good.id).status == "resolved"
        assert bad_path.read_bytes() == b"{"
        inbox = ProjectInbox(registry, sessions_root=tmp_path / "home" / "sessions")
        assert len(
            await asyncio.to_thread(inbox.new_ids, project_id, session_id=session_id)
        ) == 1
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_serve_invalid_batch_does_not_recover_older_sealed_journal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _seed_slash_fixtures(tmp_path)
    server = ZetaServer(home=tmp_path / "home", cwd=project, port=0, provider="codex")
    reader, writer, session_id = await _ready_extensions(server)
    watcher = None
    try:
        opened = server.controllers.attached().runtime.opened
        assert opened is not None
        registry = server.controllers.attached().runtime.manager.project_registry
        assert registry is not None
        project_id = (
            await asyncio.to_thread(registry.create_project, "invalid batch", "test")
        ).project_id
        store = AttentionStore(opened.store.session_dir, writer_epoch=5)
        sealed = await _seed_attention_record(store, session_id, project_id, "sealed")
        invalid = await _seed_attention_record(store, session_id, project_id, "invalid")
        _leave_sealed_reply(tmp_path / "home", session_id, sealed.id, monkeypatch)

        loop = server.controllers.attached().runtime.loop
        assert loop is not None
        payload = json.dumps([{"id": invalid.id, "reply": "   "}])
        error = (
            await _request(
                reader,
                writer,
                "invalid-batch",
                "slash_run",
                {"session_id": session_id, "text": f"/decisions batch {payload}"},
            )
        )[-1]["error"]

        assert "reply must be nonempty and within the size limit" in error["message"]
        assert store.get(sealed.id).status == "open"
    finally:
        if watcher is not None:
            await _stop_publication_watcher(watcher)
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_serve_checks_recovery_outcome_before_unexpected_operation_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _seed_slash_fixtures(tmp_path)
    server = ZetaServer(home=tmp_path / "home", cwd=project, port=0, provider="codex")
    registry = ProjectRegistry(tmp_path / "home" / "projects")
    try:
        await asyncio.to_thread(registry.create_project, "operation error", "test", project)
    finally:
        registry._storage_lease.close()
    reader, writer, session_id = await _ready_extensions(server)
    watcher = None
    try:
        opened = server.controllers.attached().runtime.opened
        assert opened is not None
        registry = server.controllers.attached().runtime.manager.project_registry
        assert registry is not None
        project_id = opened.metadata.project_id
        store = AttentionStore(opened.store.session_dir, writer_epoch=5)
        sealed = await _seed_attention_record(store, session_id, project_id, "sealed")
        target = await asyncio.to_thread(_seed_attention, opened, project_id, "target")
        _leave_sealed_reply(tmp_path / "home", session_id, sealed.id, monkeypatch)

        real_record = AttentionReplies._record

        def fail_target(replies: AttentionReplies, attention_id: str):
            if attention_id == target.id:
                raise RuntimeError("unexpected operation failure")
            return real_record(replies, attention_id)

        loop = server.controllers.attached().runtime.loop
        assert loop is not None
        loop.tool_registry.project_id = project_id
        seeded = await asyncio.to_thread(
            _seed_inbox, registry, tmp_path, project_id, session_id
        )

        # test-contract: seam fail after recovery publishes but before the action completes
        monkeypatch.setattr(AttentionReplies, "_record", fail_target)
        watcher = await _start_publication_watcher(loop, turn_active=True)
        error = (
            await _request(
                reader,
                writer,
                "operation-error",
                "slash_run",
                {
                    "session_id": session_id,
                    "text": f"/decisions reply {target.id} yes",
                },
            )
        )[-1]["error"]

        assert "unexpected operation failure" in error["message"]
        # the sealed-journal recovery still publishes in-process, so the owner's
        # supervisor wakes and delivers the pending inbox even though the op failed.
        notices = await _await_inbox_notice(
            opened.store, what="serve recovery inbox delivery"
        )
        assert any(seeded in notice.data["message_ids"] for notice in notices)
    finally:
        if watcher is not None:
            await _stop_publication_watcher(watcher)
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_cancelled_serve_adapter_still_checks_late_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _seed_slash_fixtures(tmp_path)
    server = ZetaServer(home=tmp_path / "home", cwd=project, port=0, provider="codex")
    _reader, writer, session_id = await _ready_extensions(server)
    release = threading.Event()
    worker_started = threading.Event()
    worker_done = threading.Event()
    watcher = None
    try:
        opened = server.controllers.attached().runtime.opened
        loop = server.controllers.attached().runtime.loop
        assert opened is not None and loop is not None
        registry = server.controllers.attached().runtime.manager.project_registry
        project_id = (
            await asyncio.to_thread(registry.create_project, "cancel serve", "test")
        ).project_id
        record = await _seed_attention_record(
            AttentionStore(opened.store.session_dir, writer_epoch=5), session_id, project_id, "late"
        )
        real_send = ProjectInbox.send

        def blocked_send(inbox: ProjectInbox, **kwargs):
            worker_started.set()
            assert release.wait(10), "serve publication gate was not released"
            try:
                return real_send(inbox, **kwargs)
            finally:
                worker_done.set()

        loop.tool_registry.project_id = project_id
        seeded = await asyncio.to_thread(
            _seed_inbox, registry, tmp_path, project_id, session_id
        )

        # test-contract: seam hold the real serve worker before durable publication
        monkeypatch.setattr(ProjectInbox, "send", blocked_send)
        watcher = await _start_publication_watcher(loop, turn_active=True)
        adapter = ServerSlashSession(server.controllers.attached().runtime)
        replies = adapter._attention_replies(session_id)
        task = asyncio.create_task(
            adapter._run_attention_operation(
                replies.reply, record.id, "yes", session_id
            )
        )
        assert await await_or_fail(
            asyncio.to_thread(worker_started.wait, 10), what="serve worker start"
        )
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 10)
        # the publication has not completed, so nothing has woken the supervisor.
        assert opened.store.agent_notifications() == []
        release.set()
        assert await await_or_fail(
            asyncio.to_thread(worker_done.wait, 10), what="serve worker finish"
        )
        # the late durable publication still wakes the owner's supervisor, which
        # delivers the pending inbox even though the adapter task was cancelled.
        notices = await _await_inbox_notice(
            opened.store, what="cancelled serve adapter late delivery"
        )
        assert any(seeded in notice.data["message_ids"] for notice in notices)
    finally:
        release.set()
        if watcher is not None:
            await _stop_publication_watcher(watcher)
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_cross_process_style_send_uses_existing_two_second_poll(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _seed_slash_fixtures(tmp_path)
    server = ZetaServer(home=tmp_path / "home", cwd=project, port=0, provider="codex")
    _reader, writer, session_id = await _ready_extensions(server)
    watcher = None
    try:
        loop = server.controllers.attached().runtime.loop
        assert loop is not None
        registry = server.controllers.attached().runtime.manager.project_registry
        project_id = (
            await asyncio.to_thread(registry.create_project, "poll send", "test")
        ).project_id
        loop.tool_registry.project_id = project_id
        watcher = await _start_publication_watcher(loop)
        separate_inbox = ProjectInbox(
            registry, sessions_root=tmp_path / "home" / "sessions"
        )
        seeded = await asyncio.to_thread(
            separate_inbox.send,
            from_project=project_id,
            from_session="f" * 32,
            to_project=project_id,
            to_session=session_id,
            kind="info",
            title="cross-process style",
            body="no in-process callback",
        )
        # no in-process callback fires, so only the supervisor's 2-second timeout
        # poll finds the cross-process message and delivers it.
        notices = await _await_inbox_notice(
            loop.store, what="two-second inbox poll"
        )
        assert any(seeded in notice.data["message_ids"] for notice in notices)
    finally:
        if watcher is not None:
            await _stop_publication_watcher(watcher)
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_serve_decisions_batch_replies_to_other_session_and_refuses_unknown(
    tmp_path: Path,
) -> None:
    project = _seed_slash_fixtures(tmp_path)
    home = tmp_path / "home"
    registry = ProjectRegistry(home / "projects")
    try:
        await asyncio.to_thread(registry.create_project, "cross-session batch", "test", project)
    finally:
        registry._storage_lease.close()
    server = ZetaServer(home=home, cwd=project, port=0, provider="codex")
    reader, writer, session_id = await _ready_extensions(server)
    other = None
    try:
        opened = server.controllers.attached().runtime.opened
        assert opened is not None
        project_id = opened.metadata.project_id
        assert project_id is not None
        other = await asyncio.to_thread(_session, home, project_id)
        other_record = await asyncio.to_thread(_seed_attention, other, project_id, "other pick")
        own_record = await asyncio.to_thread(_seed_attention, opened, project_id, "own pick")
        broken_id = "d" * 32
        broken_path = other.store.session_dir / "attention" / f"{broken_id}.json"
        broken_path.write_bytes(b"{")
        unknown_id = "c" * 32
        other.store.close()

        payload = json.dumps([
            {"id": other_record.id, "reply": "line one\nline two"},
            {"id": own_record.id, "reply": "own answer"},
            {"id": broken_id, "reply": "yes"},
            {"id": unknown_id, "reply": "yes"},
        ])
        response = (
            await _request(
                reader,
                writer,
                "cross-batch",
                "slash_run",
                {"session_id": session_id, "text": f"/decisions batch {payload}"},
            )
        )[-1]
        assert "result" in response, response
        assert response["result"]["text"] == (
            "replied to 2 attention item(s)\n"
            f"attention record {broken_id} is broken (invalid_json); "
            f"repair attention/{broken_id}.json before replying\n"
            "attention item not found"
        )
        other_stored = await asyncio.to_thread(
            AttentionStore(other.store.session_dir, writer_epoch=5).get, other_record.id
        )
        assert other_stored is not None
        assert other_stored.status == "resolved"
        assert other_stored.decision == "line one\nline two"
        own_stored = await asyncio.to_thread(
            AttentionStore(opened.store.session_dir, writer_epoch=5).get, own_record.id
        )
        assert own_stored is not None
        assert own_stored.status == "resolved"
        assert own_stored.decision == "own answer"
    finally:
        if other is not None:
            other.store.close()
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_serve_decisions_batch_reports_partial_commit_on_later_group_conflict(
    tmp_path: Path,
) -> None:
    project = _seed_slash_fixtures(tmp_path)
    home = tmp_path / "home"
    registry = ProjectRegistry(home / "projects")
    try:
        await asyncio.to_thread(registry.create_project, "partial batch", "test", project)
    finally:
        registry._storage_lease.close()
    server = ZetaServer(home=home, cwd=project, port=0, provider="codex")
    reader, writer, session_id = await _ready_extensions(server)
    other = None
    try:
        opened = server.controllers.attached().runtime.opened
        assert opened is not None
        project_id = opened.metadata.project_id
        assert project_id is not None
        own_record = await asyncio.to_thread(_seed_attention, opened, project_id, "own first")
        own_second = await asyncio.to_thread(_seed_attention, opened, project_id, "own second")
        other = await asyncio.to_thread(_session, home, project_id)
        other_staged = await asyncio.to_thread(_seed_attention, other, project_id, "other staged")
        other_peer = await asyncio.to_thread(_seed_attention, other, project_id, "other peer")
        other.store.close()
        await asyncio.to_thread(
            AttentionReplies(home, other.store.session_id).stage, other_staged.id, "staged"
        )

        payload = json.dumps([
            {"id": own_record.id, "reply": "own decision"},
            {"id": other_staged.id, "reply": "other decision"},
        ])
        response = (
            await _request(
                reader,
                writer,
                "partial-conflict",
                "slash_run",
                {"session_id": session_id, "text": f"/decisions batch {payload}"},
            )
        )[-1]
        assert "result" in response, response
        assert response["result"]["kind"] == "output"
        lines = response["result"]["text"].splitlines()
        assert lines[0] == "replied to 1 attention item(s)", lines
        assert len(lines) == 2, lines
        assert other_staged.id in lines[1]
        assert "staged reply in a TUI decisions popup" in lines[1]

        own_stored = await asyncio.to_thread(
            AttentionStore(opened.store.session_dir, writer_epoch=5).get, own_record.id
        )
        assert own_stored is not None and own_stored.status == "resolved"
        assert own_stored.decision == "own decision"
        other_stored = await asyncio.to_thread(
            AttentionStore(other.store.session_dir, writer_epoch=5).get, other_staged.id
        )
        assert other_stored is not None and other_stored.status == "open"

        # The reply to own_record is delivered into this session and wakes it.
        # Mutating /decisions forms refuse while that wake runs, so let it end.
        await read_until(
            reader,
            lambda frame: frame.get("params", {}).get("event") == "agent_end"
            and frame["params"].get("session_id") == session_id,
            what="the wake turn for the own reply to end",
        )
        control = server.controllers.attached().control
        try:
            async with asyncio.timeout(hang_guard(10)):
                while control.state_change_busy():
                    await asyncio.sleep(0)
        except TimeoutError:
            raise AssertionError("the session stayed busy after its wake turn ended") from None

        # Within one owner group, a conflict keeps the whole group all-or-nothing
        # and emits one refusal line per item in that failed group.
        payload2 = json.dumps([
            {"id": own_second.id, "reply": "own second decision"},
            {"id": other_peer.id, "reply": "peer decision"},
            {"id": other_staged.id, "reply": "other decision again"},
        ])
        response2 = (
            await _request(
                reader,
                writer,
                "partial-conflict-group",
                "slash_run",
                {"session_id": session_id, "text": f"/decisions batch {payload2}"},
            )
        )[-1]
        assert "result" in response2, response2
        assert response2["result"]["kind"] == "output"
        lines2 = response2["result"]["text"].splitlines()
        assert lines2[0] == "replied to 1 attention item(s)", lines2
        assert len(lines2) == 3, lines2
        assert other_peer.id in lines2[1] and "staged reply in a TUI decisions popup" in lines2[1]
        assert other_staged.id in lines2[2] and "staged reply in a TUI decisions popup" in lines2[2]
        peer_stored = await asyncio.to_thread(
            AttentionStore(other.store.session_dir, writer_epoch=5).get, other_peer.id
        )
        assert peer_stored is not None and peer_stored.status == "open"
    finally:
        if other is not None:
            other.store.close()
        await close_serve(server, writer)


@pytest.mark.asyncio
@pytest.mark.platform
@pytest.mark.parametrize("surface", ["tui", "serve"])
async def test_dismiss_requires_an_unowned_decision_session(tmp_path: Path, surface: str) -> None:
    project = _seed_slash_fixtures(tmp_path)
    home = tmp_path / "home"
    server = ZetaServer(home=home, cwd=project, port=0, provider="codex")
    reader, writer = await _connect(server)
    roots = []
    try:
        await _request(reader, writer, "hello", "hello", {"protocol_version": "1.0", "client_version": "1.1"})
        runtime = server.controllers.attached().runtime
        registry = runtime.manager.project_registry
        await asyncio.to_thread(registry.create_project, "local", "test", project)
        await _request(reader, writer, "new", "new_session", {"provider": "codex"})
        opened = runtime.opened
        assert opened is not None
        session_id, project_id = opened.metadata.session_id, opened.metadata.project_id
        assert project_id is not None
        for _ in range(3):
            roots.append(await asyncio.to_thread(_session, home, project_id))
        _, unknown, stale = roots
        records = [await asyncio.to_thread(_seed_attention, root, project_id, title)
                   for root, title in zip(roots, ("Live", "Unknown", "Stale"), strict=True)]
        stale.store.close()
        unknown.store.close()
        lease = unknown.store.session_dir / "runtime.lease"
        lease.unlink()
        lease.symlink_to(tmp_path / "missing-lease")

        async def dismiss(item_id: str, expected: str) -> None:
            text = f"/decisions dismiss {item_id}"
            if surface == "tui":
                await await_or_fail(app._handle_prompt_value(text), what="submit dismiss in TUI")
                rendered = _rendered_text(app)
                assert expected in rendered, rendered
                return
            response = (await _request(reader, writer, "dismiss", "slash_run", {
                "session_id": session_id, "text": text,
            }))[-1]
            result = response["error"]["message"] if "error" in response else response["result"]["text"]
            assert expected in result, result

        app = await _make_app(home, opened, session_id)
        async with owned_app(app):
            assert records[2].title in _rendered_text(app)
            assert AttentionStore(stale.store.session_dir, writer_epoch=5).get(records[2].id).status == "open"
            app.close_decisions_panel()
            for root, record, reason in zip(roots[:2], records[:2], (
                "owner session is live", "owner session state is unknown",
            ), strict=True):
                await dismiss(record.id, reason)
                assert AttentionStore(root.store.session_dir, writer_epoch=5).get(record.id).status == "open"
            await dismiss(records[2].id, f"dismissed {records[2].id}")
            opening = app.open_decisions_panel()
            assert opening is not None
            await await_or_fail(opening, what="render the decisions queue after dismiss")
            rendered = _rendered_text(app)
            assert records[2].title not in rendered
            assert all(record.title in rendered for record in records[:2])
            resolved = AttentionStore(stale.store.session_dir, writer_epoch=5).get(records[2].id)
            assert (resolved.status, resolved.decision, resolved.resolved_by) == ("resolved", None, None)
            inbox = ProjectInbox(registry, sessions_root=home / "sessions")
            assert await asyncio.to_thread(inbox.new_ids, project_id, session_id=stale.store.session_id) == ()
    finally:
        for root in roots:
            root.store.close()
        await close_serve(server, writer)

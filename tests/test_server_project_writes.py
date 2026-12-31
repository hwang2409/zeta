"""``project_writes_v1`` through a real ``zeta serve`` websocket: roles, memory CAS, inbox sends."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from threading import Event
from unittest import mock

import pytest

from tests.support.owned import await_or_fail
from tests.support.replay_transport import (
    Transport,
    connect_replay,
    negotiate,
    replay_server,
)
from tests.support.serve_close import close_serve
from tests.support.serve_contract import ServeClient, ServeContract
from tests.test_server import _connect, _request
from tests.test_server_projects import _server
from zeta import storage_format
from zeta.memory.entry_store import AddOperation, MemoryEntry, MemorySource
from zeta.memory.entry_views import active_entries
from zeta.project_errors import ProjectRegistryBusyError
from zeta.project_inbox import InboxError, ProjectInbox
from zeta.project_registry import ProjectRegistry

FEATURES = ["projects", "project_writes_v1"]
STALE = {
    "code": -32009,
    "message": "resource revision is stale",
    "data": {"code": "stale_project_memory_revision", "reason": "stale_project_memory_revision"},
}


async def _off_loop(call, *args, **kwargs):
    return await await_or_fail(asyncio.to_thread(call, *args, **kwargs), what="registry setup")


def _projects(root: Path, *, entry_memory: bool = False, writer_epoch: int | None = None) -> tuple[str, str]:
    """Alpha owns ``root/alpha``; beta has no root. Release the test's writer lease after setup.
    ``writer_epoch`` creates the home at that lower storage epoch."""
    with mock.patch.object(storage_format, "WRITER_EPOCH", writer_epoch or storage_format.WRITER_EPOCH):
        registry = ProjectRegistry(root / "home" / "projects")
    (root / "alpha").mkdir()
    try:
        alpha = registry.create_project("alpha", "repo", (root / "alpha").resolve())
        beta = registry.create_project("beta", "service")
        if entry_memory:
            registry.activate_entry_memory(beta.project_id)
        return alpha.project_id, beta.project_id
    finally:
        registry._storage_lease.close()


def _registry_write(root: Path, call) -> None:
    registry = ProjectRegistry(root / "home" / "projects")
    try:
        call(registry)
    finally:
        registry._storage_lease.close()


def _active_kind_entries(root: Path, project_id: str, kind: str) -> dict[str, MemoryEntry]:
    registry = ProjectRegistry(root / "home" / "projects")
    try:
        state = registry.memory_transactions.read(project_id).snapshot.state
        return {entry.id: entry for entry in active_entries(state, kind=kind)}
    finally:
        registry._storage_lease.close()


async def _client(contract: ServeContract, features: list[str], role: str = "controller") -> ServeClient:
    client = await contract.connect(role)  # type: ignore[arg-type]
    hello = await client.request("hello", "hello", {
        "protocol_version": "1.2", "features": features, **({"role": "observer"} if role == "observer" else {}),
    })
    assert "result" in hello, hello
    return client


async def _memory(client: ServeClient, project_id: str) -> dict:
    return (await client.request("show", "project_show", {"project_id": project_id}))["result"]["memory"]


@pytest.mark.asyncio
async def test_observer_is_refused_before_params_are_read(tmp_path: Path) -> None:
    await _off_loop(_projects, tmp_path)
    contract = await ServeContract.start(tmp_path, "websocket")
    try:
        observer = await _client(contract, ["serve_observers", *FEATURES], "observer")
        replies = {
            method: await observer.request(method, method, {"origin": "forged"})
            for method in ("project_memory_update", "project_inbox_send")
        }
    finally:
        await contract.close()
    for method, reply in replies.items():
        assert reply["error"]["code"] == -32008, reply
        assert reply["error"]["data"] == {"code": "observer_read_only", "reason": "observer_read_only", "method": method}


@pytest.mark.asyncio
async def test_format_one_memory_compare_and_set(tmp_path: Path) -> None:
    alpha, _beta = await _off_loop(_projects, tmp_path)
    contract = await ServeContract.start(tmp_path, "websocket")
    try:
        controller = await _client(contract, FEATURES)
        first = (await _memory(controller, alpha))["digest"]
        set_brief = {"format": 1, "op": "set", "file": "brief.md", "content": "serve brief\n"}
        written = await controller.request("set", "project_memory_update", {
            "project_id": alpha, "revision": first, "mutation": set_brief,
        })
        after = await _memory(controller, alpha)
        assert written["result"] == {"revision": after["digest"], "data": {"format": 1}}
        assert {item["name"]: item["content"] for item in after["files"]}["brief.md"] == "serve brief\n"

        # A second writer that read the same revision loses.
        replay = await controller.request("replay", "project_memory_update", {
            "project_id": alpha, "revision": first,
            "mutation": {**set_brief, "content": "lost update\n"},
        })
        assert replay["error"] == STALE

        # Forced order: another process writes between this client's read and its write.
        current = after["digest"]
        await _off_loop(_registry_write, tmp_path, lambda registry: registry.update_memory(alpha, {"state.md": "tui write\n"}))
        raced = await controller.request("raced", "project_memory_update", {
            "project_id": alpha, "revision": current, "mutation": set_brief | {"content": "late\n"},
        })
        assert raced["error"] == STALE
        final = await _memory(controller, alpha)
        assert {item["name"]: item["content"] for item in final["files"]}["brief.md"] == "serve brief\n"

        other_format = await controller.request("format", "project_memory_update", {
            "project_id": alpha, "revision": final["digest"],
            "mutation": {"format": 2, "op": "set", "kind": "brief", "content": "x"},
        })
        assert other_format["error"] == STALE
        missing = await controller.request("missing", "project_memory_update", {
            "project_id": "p_" + "0" * 32, "revision": final["digest"], "mutation": set_brief,
        })
        unknown_project = await controller.request("missing-read", "project_show", {"project_id": "p_" + "0" * 32})
        assert missing["error"]["code"] == unknown_project["error"]["code"] == -32602
        assert missing["error"]["data"] == unknown_project["error"]["data"]
        bad = await controller.request("bad", "project_memory_update", {
            "project_id": alpha, "revision": final["digest"], "mutation": {**set_brief, "file": "../brief.md"},
        })
        assert bad["error"]["data"] == {"code": "invalid_params"}
    finally:
        await contract.close()


@pytest.mark.asyncio
async def test_format_two_memory_compare_and_set(tmp_path: Path) -> None:
    _alpha, beta = await _off_loop(_projects, tmp_path, entry_memory=True)
    contract = await ServeContract.start(tmp_path, "websocket")
    try:
        controller = await _client(contract, [*FEATURES, "projects-memory-v2"])
        first = (await _memory(controller, beta))["digest"]
        set_brief = {"format": 2, "op": "set", "kind": "brief", "content": "serve brief"}
        written = (await controller.request("set", "project_memory_update", {
            "project_id": beta, "revision": first, "mutation": set_brief,
        }))["result"]
        after = await _memory(controller, beta)
        assert written == {"revision": after["digest"], "data": {"format": 2, "version_id": after["version_id"]}}
        assert "serve brief" in {kind["key"]: kind["rendered"] for kind in after["kinds"]}["brief"]

        replay = await controller.request("replay", "project_memory_update", {
            "project_id": beta, "revision": first, "mutation": set_brief | {"content": "lost"},
        })
        assert replay["error"] == STALE

        undone = (await controller.request("undo", "project_memory_update", {
            "project_id": beta, "revision": written["revision"], "mutation": {"format": 2, "op": "undo"},
        }))["result"]
        restored = await _memory(controller, beta)
        assert undone["revision"] == restored["digest"] != written["revision"]
        assert "serve brief" not in {kind["key"]: kind["rendered"] for kind in restored["kinds"]}["brief"]
        stale_undo = await controller.request("stale-undo", "project_memory_update", {
            "project_id": beta, "revision": written["revision"], "mutation": {"format": 2, "op": "undo"},
        })
        assert stale_undo["error"] == STALE
    finally:
        await contract.close()


@pytest.mark.asyncio
async def test_format_two_entry_add_and_update_are_undoable(tmp_path: Path) -> None:
    _alpha, beta = await _off_loop(_projects, tmp_path, entry_memory=True)
    contract = await ServeContract.start(tmp_path, "websocket")
    try:
        shared = [*FEATURES, "projects-memory-v2", "multi_controller"]
        controller = await _client(contract, [*shared, "project_memory_entry_ops_v1"])
        legacy = await _client(contract, shared)

        async def update(request_id: str, revision: str, mutation: dict, client: ServeClient = controller) -> dict:
            return await client.request(request_id, "project_memory_update", {
                "project_id": beta, "revision": revision, "mutation": {"format": 2, **mutation},
            })

        def rendered(memory: dict) -> str:
            return {kind["key"]: kind["rendered"] for kind in memory["kinds"]}["decisions"]

        first = await _memory(controller, beta)
        unnegotiated = await update("legacy-add", first["digest"], {
            "op": "add", "kind": "decisions", "content": "x",
        }, legacy)
        assert unnegotiated["error"]["data"] == {"code": "invalid_params"}, unnegotiated
        assert (await _memory(controller, beta))["digest"] == first["digest"]
        added = await update("add", first["digest"], {"op": "add", "kind": "decisions", "content": "use serve adds"})
        assert "result" in added, added
        after_add = await _memory(controller, beta)
        assert added["result"] == {"revision": after_add["digest"], "data": {"format": 2, "version_id": after_add["version_id"]}}
        assert "use serve adds" in rendered(after_add)
        version = (await controller.request("version", "project_memory_log", {
            "project_id": beta, "version_id": added["result"]["data"]["version_id"],
        }))["result"]["version"]
        [entry] = version["after_entries"]
        assert entry["kind"] == "decisions" and entry["text"] == "use serve adds"

        updated = await update("update", added["result"]["revision"], {
            "op": "update", "target": entry["id"], "content": "use serve updates",
        })
        assert "result" in updated, updated
        after_update = await _memory(controller, beta)
        assert updated["result"]["revision"] == after_update["digest"]
        assert "use serve updates" in rendered(after_update) and "use serve adds" not in rendered(after_update)

        bad_kind = await update("bad-kind", after_update["digest"], {"op": "add", "kind": "nope", "content": "x"})
        assert bad_kind["error"]["data"] == {"code": "invalid_params", "reason": "operation_rejected"}
        for request_id, mutation in (
            ("kind-shape", {"op": "add", "kind": "../decisions", "content": "x"}),
            ("blank-add", {"op": "add", "kind": "decisions", "content": "  "}),
            ("blank-update", {"op": "update", "target": entry["id"], "content": ""}),
            ("no-target", {"op": "update", "content": "x"}),
        ):
            invalid = await update(request_id, after_update["digest"], mutation)
            assert invalid["error"]["data"] == {"code": "invalid_params"}, (request_id, invalid)
        unknown = await update("unknown", after_update["digest"], {
            "op": "update", "target": "m_" + "0" * 32, "content": "x",
        })
        assert unknown["error"]["data"] == {"code": "invalid_params", "reason": "operation_rejected"}
        assert (await _memory(controller, beta))["digest"] == after_update["digest"]

        undo_update = (await update("undo-update", after_update["digest"], {"op": "undo"}))["result"]
        restored = await _memory(controller, beta)
        assert undo_update["revision"] == restored["digest"]
        assert "use serve adds" in rendered(restored)
        # A bare undo now would undo that undo, so name the add's version.
        undo_add = (await update("undo-add", restored["digest"], {
            "op": "undo", "target": added["result"]["data"]["version_id"],
        }))["result"]
        emptied = await _memory(controller, beta)
        assert undo_add["revision"] == emptied["digest"]
        assert rendered(emptied) == rendered(first)
    finally:
        await contract.close()


@pytest.mark.asyncio
async def test_format_two_entry_update_keeps_other_entries_and_is_compare_and_set(tmp_path: Path) -> None:
    _alpha, beta = await _off_loop(_projects, tmp_path, entry_memory=True)
    source_a = (MemorySource("session-a", 1, 1, ("user",), "2026-10-08T12:00:00Z", 2),)
    source_b = (MemorySource("session-b", 2, 2, ("user",), "2026-10-08T12:05:00Z", 2),)

    def seed_entries(registry: ProjectRegistry) -> None:
        digest = registry.memory_transactions.read(beta).snapshot.digest
        registry._compare_and_swap_entries(
            beta,
            expected_digest=digest,
            operations=(
                AddOperation("decisions", "initial alpha", source_a),
                AddOperation("decisions", "keep beta", source_b),
            ),
            reconciliation_key=None,
            automatic=False,
        )

    await _off_loop(_registry_write, tmp_path, seed_entries)
    before_entries = await _off_loop(_active_kind_entries, tmp_path, beta, "decisions")
    by_text = {entry.text: entry for entry in before_entries.values()}
    assert set(by_text) == {"initial alpha", "keep beta"}
    before_a, before_b = by_text["initial alpha"], by_text["keep beta"]
    assert before_a.id != before_b.id
    assert before_a.kind == before_b.kind == "decisions"
    assert before_a.sources and before_b.sources
    assert before_a.sources != before_b.sources

    contract = await ServeContract.start(tmp_path, "websocket")
    try:
        controller = await _client(contract, [*FEATURES, "projects-memory-v2", "project_memory_entry_ops_v1"])

        async def mutate(request_id: str, revision: str, mutation: dict) -> dict:
            return await controller.request(request_id, "project_memory_update", {
                "project_id": beta, "revision": revision, "mutation": {"format": 2, **mutation},
            })

        async def version_entries(request_id: str, version_id: str) -> list[dict]:
            reply = await controller.request(request_id, "project_memory_log", {
                "project_id": beta, "version_id": version_id,
            })
            return reply["result"]["version"]["after_entries"]

        def decisions_kind(memory: dict) -> dict:
            return {kind["key"]: kind for kind in memory["kinds"]}["decisions"]

        before_update = await _memory(controller, beta)
        wire_seeded = {
            entry["id"]: entry for entry in await version_entries("log-seed", before_update["version_id"])
        }
        assert set(wire_seeded) == {before_a.id, before_b.id}
        wire_a = wire_seeded[before_a.id]
        assert wire_a["sources"] and wire_seeded[before_b.id]["sources"]
        assert wire_a["sources"] != wire_seeded[before_b.id]["sources"]

        before_update_revision = before_update["digest"]
        updated = await mutate("update-a", before_update_revision, {
            "op": "update", "target": before_a.id, "content": "revised alpha",
        })
        assert "result" in updated, updated
        after_update = await _memory(controller, beta)
        assert updated["result"] == {
            "revision": after_update["digest"],
            "data": {"format": 2, "version_id": after_update["version_id"]},
        }

        [wire_a_after] = await version_entries("log-update", updated["result"]["data"]["version_id"])
        assert wire_a_after["id"] == before_a.id
        assert wire_a_after["kind"] == before_a.kind == "decisions"
        assert wire_a_after["sources"] == wire_a["sources"]
        assert wire_a_after["text"] == "revised alpha"

        decisions = decisions_kind(after_update)
        assert decisions["active_count"] == 2
        assert "revised alpha" in decisions["rendered"]
        assert "initial alpha" not in decisions["rendered"]
        assert "keep beta" in decisions["rendered"]

        after_entries = await _off_loop(_active_kind_entries, tmp_path, beta, "decisions")
        assert set(after_entries) == {before_a.id, before_b.id}
        after_a, after_b = after_entries[before_a.id], after_entries[before_b.id]
        assert (after_a.id, after_a.kind, after_a.sources, after_a.text) == (
            before_a.id, before_a.kind, before_a.sources, "revised alpha",
        )
        assert after_b == before_b

        stale = await mutate("stale-update", before_update_revision, {
            "op": "update", "target": before_b.id, "content": "lost beta",
        })
        assert stale["error"] == STALE, stale
        assert (await _memory(controller, beta))["digest"] == after_update["digest"]
        assert await _off_loop(_active_kind_entries, tmp_path, beta, "decisions") == after_entries
    finally:
        await contract.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("memory_format", [1, 2])
async def test_memory_set_with_a_secret_is_refused_and_writes_nothing(tmp_path: Path, memory_format: int) -> None:
    alpha, beta = await _off_loop(_projects, tmp_path, entry_memory=True)
    key = "sk-proj-" + "A1b2C3d4E5f6G7h8I9j0K1l2"
    project_id, mutation, features = (
        (alpha, {"format": 1, "op": "set", "file": "brief.md", "content": f"key {key}\n"}, FEATURES)
        if memory_format == 1
        else (beta, {"format": 2, "op": "set", "kind": "brief", "content": f"key {key}"}, [*FEATURES, "projects-memory-v2"])
    )
    contract = await ServeContract.start(tmp_path, "websocket")
    try:
        controller = await _client(contract, features)
        before = await _memory(controller, project_id)
        refused = await controller.request("secret", "project_memory_update", {
            "project_id": project_id, "revision": before["digest"], "mutation": mutation,
        })
        assert refused["error"]["code"] == -32602, refused
        assert refused["error"]["data"] == {"code": "invalid_params", "reason": "secret_refused"}
        assert key not in json.dumps(refused)
        shown = await controller.request("show", "project_show", {"project_id": project_id})
        assert shown["result"]["memory"]["digest"] == before["digest"]
        assert key not in json.dumps(shown)
    finally:
        await contract.close()


@pytest.mark.parametrize("transport", ("unix", "websocket"))
@pytest.mark.parametrize("first_consumed", (False, True), ids=("unconsumed", "completed"))
@pytest.mark.asyncio
async def test_inbox_send_is_the_user_send_and_idempotent(
    tmp_path: Path, transport: Transport, first_consumed: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    alpha, beta = await _off_loop(_projects, tmp_path)
    monkeypatch.setenv("ZETA_TEST_SCRIPTED_PROVIDER", "1")
    server = replay_server(tmp_path / "home", transport, None)
    clients = []
    committed = asyncio.Event()
    unblock = Event()
    event_loop = asyncio.get_running_loop()
    sent_ids = []
    send = ProjectInbox.send_user_with_outcome

    def stop_after_commit(inbox, **kwargs):
        result = send(inbox, **kwargs)
        sent_ids.append(result[0])
        event_loop.call_soon_threadsafe(committed.set)
        assert unblock.wait(10), "timed out waiting for sender disconnect"
        return result

    async def connect():
        client = await await_or_fail(connect_replay(server, transport), what="inbox connection")
        clients.append(client)
        hello = await negotiate(client, replay=False, extra=(*FEATURES, "session_cwd"), protocol_version="1.2")
        assert "result" in hello, hello
        return client

    try:
        controller = await connect()
        message = {"kind": "question", "title": "From the web", "body": "hello", "delivery_id": "web-1"}
        detached = await controller.request(2, "project_inbox_send", {"project_id": alpha, "mutation": message})
        assert detached["error"]["code"] == -32003
        session_id = (await controller.request(3, "new_session", {
            "provider": "codex", "cwd": str((tmp_path / "alpha").resolve()),
        }))["result"]["session"]["session_id"]

        for forged in ({"mutation": {**message, "origin": "agent"}}, {"mutation": message, "from_session": "x"}):
            refused = await controller.request(4, "project_inbox_send", {"project_id": beta, **forged})
            assert refused["error"]["data"] == {"code": "invalid_params"}

        pending_batches: asyncio.Queue[list[str]] = asyncio.Queue()
        if not first_consumed:
            runtime = server.controllers.attached().runtime
            store = runtime.opened.store

            def hold_wake(_session_id: str) -> None:
                # The wire notice comes from the turn. Read the durable batch before admission.
                notices = [entry for entry in store.agent_notifications() if entry.data["kind"] == "project_inbox"]
                pending_batches.put_nowait(max(notices, key=lambda entry: entry.seq).data["message_ids"])

            # test-contract: seam observe committed inbox input without admitting a turn
            runtime.set_background_wake_sink(hold_wake)

        async def next_notice_ids() -> list[str]:
            if not first_consumed:
                return await await_or_fail(pending_batches.get(), what="committed inbox wake batch")
            notice = await controller.event("project_inbox_notification")
            return notice["data"]["message_ids"]

        params = {"project_id": alpha, "mutation": message}
        sent = (await controller.request(5, "project_inbox_send", params))["result"]
        message_id = sent["data"]["message_id"]
        assert await next_notice_ids() == [message_id]
        if first_consumed:
            await controller.event("agent_end")  # published after the receipt commits
        assert (await controller.request(6, "project_inbox_send", params))["result"] == sent
        changed = await controller.request(7, "project_inbox_send", {
            "project_id": alpha, "mutation": {**message, "body": "different"},
        })
        assert changed["error"]["data"] == {"code": "invalid_params", "reason": "delivery_id_reused"}

        second = (await controller.request(8, "project_inbox_send", {
            "project_id": alpha, "mutation": {**message, "delivery_id": "web-2"},
        }))["result"]["data"]["message_id"]
        # A retry adds no copy. Only a completed consuming turn removes the first id from wakes.
        expected = [second] if first_consumed else [message_id, second]
        assert sorted(await next_notice_ids()) == sorted(expected)

        inbox = (await controller.request(9, "project_inbox", {"project_id": alpha}))["result"]
        rows = {row["id"]: row for row in inbox["messages"]}
        assert set(rows) == {message_id, second}
        assert rows[message_id]["from"] == {"project": alpha, "session": session_id}
        assert rows[message_id]["origin"] == "user" and rows[message_id]["body"] == "hello"
        # Same trust as `/inbox send` from the TUI: a user-origin message is an assignment.
        assert rows[message_id]["authority"] == "trusted_assignment"

        params = {"project_id": beta, "mutation": {**message, "delivery_id": "lost-response"}}
        with monkeypatch.context() as patch:
            # test-contract: seam pause a committed inbox send before its response
            patch.setattr(ProjectInbox, "send_user_with_outcome", stop_after_commit)
            await controller.send(10, "project_inbox_send", params)
            await await_or_fail(committed.wait(), what="durable inbox commit")
            await await_or_fail(controller.close(), what="drop inbox sender")
            unblock.set()
        committed_id, = sent_ids

        controller = await connect()
        retry = (await controller.request(11, "project_inbox_send", params))["result"]
        assert retry["data"] == {"message_id": committed_id, "pending": False}
        inbox = (await controller.request(12, "project_inbox", {"project_id": beta}))["result"]
        assert [row["id"] for row in inbox["messages"]] == [committed_id]
    finally:
        unblock.set()
        for client in clients:
            await await_or_fail(client.close(), what="close inbox client")
        await await_or_fail(server.close(), what="close inbox serve")


async def _in_process(server, features: list[str]):
    reader, writer = await _connect(server)
    hello = await _request(reader, writer, "hello", "hello", {"protocol_version": "1.2", "features": features})
    assert "result" in hello[-1], hello
    return reader, writer


@pytest.mark.asyncio
async def test_busy_registry_and_mid_call_migration_map_to_retryable_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    alpha, _beta = await _off_loop(_projects, tmp_path)
    server = _server(tmp_path)
    reader, writer = await _in_process(server, FEATURES)
    try:
        show = await _request(reader, writer, "show", "project_show", {"project_id": alpha})
        revision = show[-1]["result"]["memory"]["digest"]
        set_brief = {"format": 1, "op": "set", "file": "brief.md", "content": "serve brief\n"}
        params = {"project_id": alpha, "revision": revision, "mutation": set_brief}
        real_show, real_cas = ProjectRegistry.show_project, ProjectRegistry.compare_and_swap_memory

        def busy(*_args: object, **_kwargs: object):
            raise ProjectRegistryBusyError()

        # test-contract: seam another process holds the registry lock past its deadline
        monkeypatch.setattr(ProjectRegistry, "show_project", busy)
        blocked = await _request(reader, writer, "busy", "project_memory_update", params)
        assert blocked[-1]["error"]["code"] == -32004, blocked
        assert blocked[-1]["error"]["data"]["code"] == "operation_busy"
        monkeypatch.setattr(ProjectRegistry, "show_project", real_show)

        def migrate_then_write(self, project_id, **kwargs):
            self.activate_entry_memory(project_id)  # a 1 -> 2 migration lands after the format check
            return real_cas(self, project_id, **kwargs)

        # test-contract: seam force a migration between the format check and the owner's locked write
        monkeypatch.setattr(ProjectRegistry, "compare_and_swap_memory", migrate_then_write)
        raced = await _request(reader, writer, "raced", "project_memory_update", params)
        assert raced[-1]["error"] == STALE, raced
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_inbox_send_saved_for_retry_tells_the_client_not_to_resend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _alpha, beta = await _off_loop(_projects, tmp_path)
    server = _server(tmp_path)
    reader, writer = await _in_process(server, [*FEATURES, "session_cwd"])
    try:
        created = await _request(reader, writer, "new", "new_session", {
            "provider": "codex", "cwd": str((tmp_path / "alpha").resolve()),
        })
        assert "result" in created[-1], created
        message = {"kind": "question", "title": "t", "body": "late", "delivery_id": "web-pending"}
        params = {"project_id": beta, "mutation": message}

        def unreachable(*_args: object, **_kwargs: object):
            raise OSError("recipient inbox is temporarily unavailable")

        with monkeypatch.context() as m:
            # test-contract: seam the recipient publish fails after the durable intent is saved
            m.setattr(ProjectInbox, "_publish_outgoing", unreachable)
            saved = await _request(reader, writer, "send", "project_inbox_send", params)
        assert saved[-1]["result"]["data"]["pending"] is True, saved
        message_id = saved[-1]["result"]["data"]["message_id"]

        retry = await _request(reader, writer, "retry", "project_inbox_send", params)
        assert retry[-1]["result"]["data"] == {"message_id": message_id, "pending": False}
        inbox = await _request(reader, writer, "inbox", "project_inbox", {"project_id": beta})
        assert [row["id"] for row in inbox[-1]["result"]["messages"]] == [message_id]
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_inbox_send_retry_of_a_retired_delivery_is_not_delivered(tmp_path: Path) -> None:
    from zeta.project_inbox_retirement.maintenance import apply, preview

    _alpha, beta = await _off_loop(_projects, tmp_path)
    server = _server(tmp_path)
    reader, writer = await _in_process(server, [*FEATURES, "session_cwd"])
    try:
        created = await _request(reader, writer, "new", "new_session", {
            "provider": "codex", "cwd": str((tmp_path / "alpha").resolve()),
        })
        assert "result" in created[-1], created
        gone = "d" * 32
        params = {"project_id": beta, "mutation": {
            "kind": "question", "title": "t", "body": "b", "delivery_id": "web-gone", "to_session": gone,
        }}
        sent = await _request(reader, writer, "send", "project_inbox_send", params)
        message_id = sent[-1]["result"]["data"]["message_id"]

        def retire() -> list[dict[str, str]]:
            registry = ProjectRegistry(tmp_path / "home" / "projects")
            try:
                inbox = ProjectInbox(registry, sessions_root=tmp_path / "home" / "sessions")
                (row,) = preview(inbox, beta)["rows"]
                return apply(inbox, beta, action="retire-exact", items=[(message_id, row["token"])],
                             reason="gone", retired_session=gone)
            finally:
                registry._storage_lease.close()

        assert (await _off_loop(retire))[0]["result"] == "applied"
        retry = await _request(reader, writer, "retry", "project_inbox_send", params)
        assert retry[-1]["error"]["data"] == {
            "code": "invalid_params", "reason": "delivery_retired",
            "detail": "not delivered: inbox delivery was retired",
        }, retry
        inbox = await _request(reader, writer, "inbox", "project_inbox", {"project_id": beta})
        assert inbox[-1]["result"]["messages"] == []
        done = await _request(reader, writer, "done", "project_inbox", {"project_id": beta, "status": "done"})
        assert [row["disposition"] for row in done[-1]["result"]["messages"]] == ["undeliverable"]
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_inbox_resend_below_delegation_epoch_is_idempotent(tmp_path: Path) -> None:
    below = storage_format.FEATURE_EPOCHS[storage_format.StorageFeature.INBOX_DELEGATION] - 1
    _alpha, beta = await _off_loop(_projects, tmp_path, writer_epoch=below)
    server = _server(tmp_path)
    reader, writer = await _in_process(server, [*FEATURES, "session_cwd"])
    try:
        created = await _request(reader, writer, "new", "new_session", {
            "provider": "codex", "cwd": str((tmp_path / "alpha").resolve()),
        })
        assert "result" in created[-1], created
        params = {"project_id": beta, "mutation": {"kind": "question", "title": "t", "body": "b", "delivery_id": "web-old"}}

        sent = await _request(reader, writer, "send", "project_inbox_send", params)
        assert "result" in sent[-1], sent
        retry = await _request(reader, writer, "retry", "project_inbox_send", params)
        assert "result" in retry[-1], retry
        assert retry[-1]["result"] == sent[-1]["result"]
        inbox = await _request(reader, writer, "inbox", "project_inbox", {"project_id": beta})
        assert [row["id"] for row in inbox[-1]["result"]["messages"]] == [sent[-1]["result"]["data"]["message_id"]]
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_inbox_send_names_an_attention_item_only_with_inbox_reply_to(tmp_path: Path) -> None:
    _alpha, beta = await _off_loop(_projects, tmp_path)
    server = _server(tmp_path)
    attention_id = "a" * 32
    message = {"kind": "reply", "title": "t", "body": "yes", "delivery_id": "web-reply", "in_reply_to": attention_id}
    params = {"project_id": beta, "mutation": message}
    reader, writer = await _in_process(server, [*FEATURES, "session_cwd"])
    try:
        created = await _request(reader, writer, "new", "new_session", {
            "provider": "codex", "cwd": str((tmp_path / "alpha").resolve()),
        })
        assert "result" in created[-1], created
        refused = await _request(reader, writer, "ungated", "project_inbox_send", params)
        assert "error" in refused[-1], "in_reply_to was accepted without inbox_reply_to_v1"
        assert refused[-1]["error"]["code"] == -32602, refused
    finally:
        await close_serve(server, writer)
    (tmp_path / "gated").mkdir()
    _alpha, beta = await _off_loop(_projects, tmp_path / "gated")
    server = _server(tmp_path / "gated")
    reader, writer = await _in_process(server, [*FEATURES, "session_cwd", "inbox_reply_to_v1"])
    try:
        created = await _request(reader, writer, "new", "new_session", {
            "provider": "codex", "cwd": str((tmp_path / "gated" / "alpha").resolve()),
        })
        assert "result" in created[-1], created
        params = {"project_id": beta, "mutation": message}
        sent = await _request(reader, writer, "send", "project_inbox_send", params)
        message_id = sent[-1]["result"]["data"]["message_id"]
        inbox = await _request(reader, writer, "inbox", "project_inbox", {"project_id": beta})
        rows = inbox[-1]["result"]["messages"]
        assert [(row["id"], row["in_reply_to"]) for row in rows] == [(message_id, attention_id)]
        assert (await _request(reader, writer, "retry", "project_inbox_send", params))[-1]["result"] == sent[-1]["result"]
        changed = await _request(reader, writer, "changed", "project_inbox_send", {
            "project_id": beta, "mutation": {**message, "in_reply_to": "b" * 32},
        })
        assert changed[-1]["error"]["data"] == {"code": "invalid_params", "reason": "delivery_id_reused"}, changed
        malformed = await _request(reader, writer, "malformed", "project_inbox_send", {
            "project_id": beta, "mutation": {**message, "delivery_id": "web-bad", "in_reply_to": "not-an-id"},
        })
        assert malformed[-1]["error"]["code"] == -32602, malformed
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
@pytest.mark.parametrize("pruned", [False, True], ids=["original-retained", "original-pruned"])
async def test_inbox_send_reply_same_request_retry_after_original_pruning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pruned: bool,
) -> None:
    alpha, beta = await _off_loop(_projects, tmp_path)

    def _setup_messages() -> tuple[str, str, str]:
        registry = ProjectRegistry(tmp_path / "home" / "projects")
        try:
            gamma = registry.create_project("gamma", "other").project_id
            inbox = ProjectInbox(registry, sessions_root=tmp_path / "home" / "sessions")
            first_q = inbox.send_user(
                from_project=beta,
                from_session="b" * 32,
                to_project=alpha,
                kind="question",
                title="serve question",
                body="should we ship?",
            )
            second_q = inbox.send_user(
                from_project=beta,
                from_session="b" * 32,
                to_project=alpha,
                kind="question",
                title="slash question",
                body="also check this",
            )
            return gamma, first_q, second_q
        finally:
            registry._storage_lease.close()

    server = _server(tmp_path)
    reader, writer = await _in_process(server, [*FEATURES, "session_cwd", "inbox_reply_to_v1"])
    try:
        created = await _request(reader, writer, "new", "new_session", {
            "provider": "codex", "cwd": str((tmp_path / "alpha").resolve()),
        })
        assert "result" in created[-1], created
        session_id = created[-1]["result"]["session"]["session_id"]
        # test-contract: seam keep the session idle so inbox wakes do not race with slash_run
        server.controllers.attached().runtime.set_background_wake_sink(lambda _sid: None)
        gamma, first_q, second_q = await _off_loop(_setup_messages)

        before_new = (await _request(reader, writer, "new-before", "project_inbox", {
            "project_id": alpha, "status": "new",
        }))[-1]["result"]["messages"]
        assert sorted(row["id"] for row in before_new) == sorted([first_q, second_q])

        # Unrelated reply to gamma must NOT close first_q.
        wrong_target = await _request(reader, writer, "wrong-target", "project_inbox_send", {
            "project_id": gamma,
            "mutation": {
                "kind": "reply", "title": "wrong target", "body": "not beta",
                "delivery_id": "web-wrong-target", "in_reply_to": first_q,
            },
        })
        assert "result" in wrong_target[-1], wrong_target
        still_new = (await _request(reader, writer, "still-new", "project_inbox", {
            "project_id": alpha, "status": "new",
        }))[-1]["result"]["messages"]
        assert sorted(row["id"] for row in still_new) == sorted([first_q, second_q])

        # Matching project, wrong explicit session: route as requested but leave first_q open.
        mismatch = (await _request(reader, writer, "wrong-session", "project_inbox_send", {
            "project_id": beta,
            "mutation": {
                "kind": "reply", "title": "wrong session", "body": "not the sender",
                "delivery_id": "web-wrong-session", "in_reply_to": first_q, "to_session": "d" * 32,
            },
        }))[-1]
        mismatch_id = mismatch["result"]["data"]["message_id"]
        mismatched = (await _request(reader, writer, "mismatched", "project_inbox", {
            "project_id": beta, "status": "new",
        }))[-1]["result"]["messages"]
        assert [(row["id"], row["to_session"]) for row in mismatched] == [(mismatch_id, "d" * 32)]
        still_new = (await _request(reader, writer, "after-mismatch", "project_inbox", {
            "project_id": alpha, "status": "new",
        }))[-1]["result"]["messages"]
        assert {row["id"] for row in still_new} == {first_q, second_q}

        # Real reply to beta auto-closes first_q in alpha's inbox.
        reply_params = {
            "project_id": beta,
            "mutation": {
                "kind": "reply", "title": "Re: serve question", "body": "yes, ship it",
                "delivery_id": "web-close-1", "in_reply_to": first_q,
            },
        }
        sent = await _request(reader, writer, "send-reply", "project_inbox_send", reply_params)
        assert "result" in sent[-1], sent
        reply_id = sent[-1]["result"]["data"]["message_id"]

        after_new = (await _request(reader, writer, "new-after", "project_inbox", {
            "project_id": alpha, "status": "new",
        }))[-1]["result"]["messages"]
        assert [row["id"] for row in after_new] == [second_q]
        after_done = (await _request(reader, writer, "done-after", "project_inbox", {
            "project_id": alpha, "status": "done",
        }))[-1]["result"]["messages"]
        assert [row["id"] for row in after_done] == [first_q]
        assert after_done[0]["reply_id"] == reply_id
        assert after_done[0]["reply"] == "yes, ship it"
        assert after_done[0]["claimer_session"] == session_id

        # Force the next completion to prune the first original via the real done path.
        if pruned:
            monkeypatch.setattr("zeta.project_inbox.DONE_HISTORY_LIMIT", 1)
        # Serve slash_run /inbox send --in-reply-to also auto-closes second_q.
        slash = await _request(reader, writer, "slash-reply", "slash_run", {
            "session_id": session_id,
            "text": f"/inbox send --in-reply-to {second_q} {beta} reply 'Re: slash question' -- checked",
        })
        assert "result" in slash[-1], slash
        slash_text = slash[-1]["result"]["text"]
        assert slash_text.startswith("inbox message sent: "), slash_text
        slash_reply_id = slash_text.removeprefix("inbox message sent: ")

        final_new = (await _request(reader, writer, "new-final", "project_inbox", {
            "project_id": alpha, "status": "new",
        }))[-1]["result"]["messages"]
        assert final_new == []
        final_done = (await _request(reader, writer, "done-final", "project_inbox", {
            "project_id": alpha, "status": "done",
        }))[-1]["result"]["messages"]
        done_by_id = {row["id"]: row for row in final_done}
        assert done_by_id[second_q]["reply_id"] == slash_reply_id
        assert done_by_id[second_q]["reply"] == "checked"
        assert done_by_id[second_q]["claimer_session"] == session_id
        assert (first_q not in done_by_id) is pruned

        # Retrying with the same delivery_id stays idempotent and creates no duplicate reply.
        retry = await _request(reader, writer, "retry-reply", "project_inbox_send", reply_params)
        assert retry[-1]["result"] == sent[-1]["result"]
        beta_inbox = (await _request(reader, writer, "beta-inbox", "project_inbox", {
            "project_id": beta, "status": "new",
        }))[-1]["result"]["messages"]
        assert [(row["in_reply_to"], row["to_session"]) for row in beta_inbox if row["id"] == reply_id] == [
            (first_q, None),
        ]

    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
@pytest.mark.platform
async def test_inbox_send_reports_close_pending_after_delivering_reply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    alpha, beta = await _off_loop(_projects, tmp_path)
    server = _server(tmp_path)
    reader, writer = await _in_process(server, [*FEATURES, "session_cwd", "inbox_reply_to_v1"])
    try:
        created = await _request(reader, writer, "new", "new_session", {
            "provider": "codex", "cwd": str((tmp_path / "alpha").resolve()),
        })
        assert "result" in created[-1], created
        # test-contract: seam keep the session idle while the client inspects the pending close.
        server.controllers.attached().runtime.set_background_wake_sink(lambda _sid: None)
        source_session, question_id = "b" * 32, "c" * 32

        def question() -> None:
            registry = ProjectRegistry(tmp_path / "home" / "projects")
            try:
                ProjectInbox(registry, sessions_root=tmp_path / "home" / "sessions").send_user(
                    from_project=beta, from_session=source_session, to_project=alpha,
                    kind="question", title="question", body="open", message_id=question_id,
                )
            finally:
                registry._storage_lease.close()

        await _off_loop(question)
        params = {"project_id": beta, "mutation": {
            "kind": "reply", "title": "answer", "body": "delivered",
            "delivery_id": "reply-with-pending-close", "in_reply_to": question_id,
        }}
        rename = os.rename

        def fail_close(src, dst, **kwargs):
            if src == dst == f"{question_id}.json":
                raise OSError("close rename unavailable")
            return rename(src, dst, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(os, "rename", fail_close)
            sent = (await _request(reader, writer, "reply", "project_inbox_send", params))[-1]
            delivered = (await _request(reader, writer, "beta", "project_inbox", {
                "project_id": beta, "status": "new",
            }))[-1]["result"]["messages"]
            still_open = (await _request(reader, writer, "alpha", "project_inbox", {
                "project_id": alpha, "status": "new",
            }))[-1]["result"]["messages"]
        assert len(delivered) == 1
        reply_id = delivered[0]["id"]
        assert [row["id"] for row in still_open] == [question_id]
        assert sent["result"]["data"] == {"message_id": reply_id, "pending": False, "close_status": "pending"}
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
@pytest.mark.platform
@pytest.mark.parametrize("retry", ["same-request", "poll-replay", "poll-replay-after-move"])
async def test_inbox_reply_duplicate_after_recipient_rename_waits_for_durability(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, retry: str,
) -> None:
    from zeta.project_inbox import ProjectInboxScanner

    alpha, beta = await _off_loop(_projects, tmp_path)
    server = _server(tmp_path)
    reader, writer = await _in_process(server, [*FEATURES, "session_cwd", "inbox_reply_to_v1"])
    home = tmp_path / "home"
    try:
        created = (await _request(reader, writer, "new", "new_session", {
            "provider": "codex", "cwd": str((tmp_path / "alpha").resolve()),
        }))[-1]
        session_id = created["result"]["session"]["session_id"]
        # test-contract: seam run the real scanner's retry at the selected fault boundary.
        server.controllers.attached().runtime.set_background_wake_sink(lambda _sid: None)
        question_id, source_session = "c" * 32, "b" * 32

        def setup(registry):
            inbox = ProjectInbox(registry, sessions_root=home / "sessions")
            inbox.send_user(
                from_project=beta, from_session=source_session, to_project=alpha,
                kind="question", title="question", body="open", message_id=question_id,
            )
            inbox.list(beta)  # create the recipient directories before fault injection

        await _off_loop(_registry_write, tmp_path, setup)
        params = {"project_id": beta, "mutation": {
            "kind": "reply", "title": "answer", "body": "delivered", "to_session": source_session,
            "delivery_id": "recipient-sync-retry", "in_reply_to": question_id,
        }}
        new = home / "projects" / beta / "inbox" / "new"
        new_stat = new.stat()
        fsync = os.fsync
        fail_sync = True

        def sync(fd):
            info = os.fstat(fd)
            if fail_sync and (info.st_dev, info.st_ino) == (new_stat.st_dev, new_stat.st_ino):
                raise OSError("recipient new directory sync unavailable")
            return fsync(fd)

        async def send(request_id):
            result = (await _request(reader, writer, request_id, "project_inbox_send", params))[-1]
            assert "result" in result, result
            return result["result"]["data"]

        async def rows(project, status):
            result = (await _request(reader, writer, f"{project}-{status}", "project_inbox", {
                "project_id": project, "status": status,
            }))[-1]
            return result["result"]["messages"]

        def poll():
            registry = ProjectRegistry(home / "projects")
            try:
                scanner = ProjectInboxScanner(registry, alpha, sessions_root=home / "sessions", session_id=session_id)
                scanner.poll()
                return [row["id"] for row in scanner.tracker.pending_intents()]
            finally:
                registry._storage_lease.close()

        with monkeypatch.context() as patch:
            patch.setattr(os, "fsync", sync)
            first = await send("first")
            assert first["pending"] is True
            reply_id = first["message_id"]
            assert [row["id"] for row in await rows(beta, "new")] == [reply_id]  # rename succeeded
            assert [row["id"] for row in await rows(alpha, "new")] == [question_id]
            status = "new"
            if retry == "poll-replay-after-move":
                def interrupted_claim(registry):
                    inbox = ProjectInbox(registry, sessions_root=home / "sessions")
                    with pytest.raises(InboxError, match="storage is unsafe or unavailable"):
                        inbox.claim(beta, reply_id, source_session)

                await _off_loop(_registry_write, tmp_path, interrupted_claim)
                status = "claimed"
                assert [row["id"] for row in await rows(beta, status)] == [reply_id]
            result = (await send("retry"))["pending"] if retry == "same-request" else await _off_loop(poll)
            assert [row["id"] for row in await rows(alpha, "new")] == [question_id], (
                "original closed before the recipient directory sync succeeded"
            )
            assert result == (True if retry == "same-request" else [reply_id])

            fail_sync = False
            if retry == "same-request":
                assert await send("recovered") == {"message_id": reply_id, "pending": False}
            else:
                assert await _off_loop(poll) == []
        assert [(row["id"], row["reply_id"]) for row in await rows(alpha, "done")] == [(question_id, reply_id)]
        assert [row["id"] for state in ("new", "claimed") for row in await rows(beta, state)] == [reply_id]
    finally:
        await close_serve(server, writer)

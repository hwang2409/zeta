"""Public serve-socket tests for session_close_v1, parked-limit LRU idle auto-close,
and multi-controller session actions in home read scope (ZETA-659 S2b)."""

from __future__ import annotations

import asyncio
import itertools
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from tests.support.fake_backend import FakeBackend
from tests.support.owned import await_or_fail, hang_guard
from tests.support.replay_transport import (
    ReplayClient,
    connect_replay,
    replay_server,
)
from tests.support.serve_close import close_serve
from tests.support.serve_contract import ServeClient
from tests.support.sockets import short_socket_path
from tests.test_server_in_flight_replay import HOLD, GatedBackend
from zeta.protocol.types import (
    Message,
    MessageOrigin,
    MessageRole,
    TextContent,
    ToolCall,
    ToolUseContent,
    with_message_origin,
)
from zeta.server import ZetaServer

MULTI_FEATURES = (
    "multi_controller",
    "new_session_settings",
    "approval_reconnect",
    "turn_reconnect",
    "resume_attach",
    "session_park",
    "session_close_v1",
)
LEGACY_FEATURES = tuple(f for f in MULTI_FEATURES if f != "multi_controller")
HELD = ([TextContent("held"), HOLD], [TextContent("held")])
OK = ([TextContent("ok")], [TextContent("ok")])


async def _until(cond: Callable[[], bool], what: str) -> None:
    try:
        async with asyncio.timeout(hang_guard()):
            while not cond():
                await asyncio.sleep(0)
    except TimeoutError:
        raise AssertionError(f"timed out waiting for {what}") from None


class _OfflineGatedBackend(GatedBackend):
    model = "offline"


@dataclass
class CloseRun:
    tmp_path: Path
    monkeypatch: pytest.MonkeyPatch
    server: ZetaServer | None = None
    backend: _OfflineGatedBackend | None = None
    clients: list[ReplayClient] = field(default_factory=list)
    _ids: itertools.count[int] = field(default_factory=lambda: itertools.count(10))

    @property
    def go(self) -> Path:
        return self.tmp_path / "go"

    async def serve(self, replies: list[tuple[list[object], list[Any]]] | None = None) -> ZetaServer:
        self.backend = _OfflineGatedBackend(replies or [OK] * 6)
        backend = self.backend
        self.server = replay_server(self.tmp_path, "unix", lambda *_: (backend, "offline"))
        await self.server.start()
        return self.server

    async def open(
        self,
        *,
        features: tuple[str, ...] = MULTI_FEATURES,
        role: str = "controller",
    ) -> ReplayClient:
        assert self.server is not None
        client = await connect_replay(self.server, "unix")
        self.clients.append(client)
        params: dict[str, object] = {
            "protocol_version": "1.2",
            "features": list(features),
        }
        if role != "controller":
            params["role"] = role
        reply = await client.request(next(self._ids), "hello", params)
        assert "result" in reply, reply
        return client

    async def call(
        self, client: ReplayClient, method: str, params: dict[str, object] | None = None
    ) -> dict[str, Any]:
        return await client.request(next(self._ids), method, params or {})

    async def new(self, client: ReplayClient, mode: str = "allow") -> str:
        reply = await self.call(
            client,
            "new_session",
            {"provider": "codex", "model": "gpt-5.6-sol", "approval_mode": mode},
        )
        assert "result" in reply, reply
        return reply["result"]["session"]["session_id"]


# --- session_close table rows ------------------------------------------------


async def row_idle_attached_multi(run: CloseRun) -> None:
    server = await run.serve()
    client = await run.open(features=MULTI_FEATURES)
    sid = await run.new(client)
    assert server.controllers.resident(sid) is not None

    # Resident session owned by this connection is still refused by delete_session.
    refused = await run.call(client, "delete_session", {"session_id": sid})
    assert refused["error"]["code"] == -32005
    assert refused["error"]["data"]["code"] == "active_session"

    closed = await run.call(client, "session_close", {"session_id": sid})
    assert closed["result"] == {"session_id": sid, "stopped": {"children": 0, "tasks": 0}}, closed
    assert server.controllers.resident(sid) is None
    assert (await run.call(client, "status"))["result"]["session"] is None

    # Immediate delete succeeds without grace.
    deleted = await run.call(client, "delete_session", {"session_id": sid})
    assert deleted["result"] == {"session_id": sid, "index_repair": None}, deleted


async def row_idle_attached_legacy(run: CloseRun) -> None:
    server = await run.serve()
    client = await run.open(features=LEGACY_FEATURES)
    sid = await run.new(client)
    assert server.controllers.resident(sid) is not None

    closed = await run.call(client, "session_close", {"session_id": sid})
    assert closed["result"] == {"session_id": sid, "stopped": {"children": 0, "tasks": 0}}, closed
    assert server.controllers.resident(sid) is None
    assert (await run.call(client, "status"))["result"]["session"] is None

    deleted = await run.call(client, "delete_session", {"session_id": sid})
    assert deleted["result"]["session_id"] == sid, deleted
    # Controller can immediately start a new session in legacy mode.
    sid2 = await run.new(client)
    assert sid2 != sid


async def row_busy_turn_refused_then_stop_work(run: CloseRun) -> None:
    server = await run.serve([HELD, OK])
    client = await run.open(
        features=(*MULTI_FEATURES, "session_history_read_v1", "served_turn_end")
    )
    sid = await run.new(client)
    await run.call(client, "send", {"text": "hold"})
    assert run.backend is not None
    await await_or_fail(run.backend.held[0].wait(), what="turn held")

    for params in ({"session_id": sid}, {"session_id": sid, "stop_work": False}):
        busy = await run.call(client, "session_close", params)
        assert busy["error"]["code"] == -32004, busy
        assert busy["error"]["data"] == {
            "code": "session_busy",
            "work": {"turn": True, "approvals": 0, "children": 0, "tasks": 0},
        }, busy
    assert server.controllers.resident(sid) is not None

    closed = await run.call(client, "session_close", {"session_id": sid, "stop_work": True})
    assert closed["result"] == {"session_id": sid, "stopped": {"children": 0, "tasks": 0}}, closed
    assert server.controllers.resident(sid) is None

    # Explicit stop_work close aborts the turn with user_stop (not disconnect).
    hist = await run.call(
        client, "session_history_read", {"session_id": sid, "direction": "forward"}
    )
    turn_ends = [row for row in hist["result"]["messages"] if row.get("event") == "served_turn_end"]
    assert len(turn_ends) == 1, hist
    assert turn_ends[0]["data"]["reason"] == "user_stop", turn_ends[0]

    deleted = await run.call(client, "delete_session", {"session_id": sid})
    assert deleted["result"]["session_id"] == sid, deleted


async def row_busy_approval_refused_then_stop_work(run: CloseRun) -> None:
    target = run.tmp_path / "out.txt"
    write = ToolUseContent(ToolCall("w-1", "write", {"path": str(target), "content": "x"}))
    server = await run.serve([([TextContent("writing")], [TextContent("writing"), write]), OK])
    client = await run.open(features=MULTI_FEATURES)
    sid = await run.new(client, mode="ask")
    await run.call(client, "send", {"text": "write"})
    record = server.controllers.resident(sid)
    assert record is not None
    await _until(record.control.has_pending_approvals, "pending approval")

    busy = await run.call(client, "session_close", {"session_id": sid})
    assert busy["error"]["code"] == -32004, busy
    assert busy["error"]["data"] == {
        "code": "session_busy",
        "work": {"turn": True, "approvals": 1, "children": 0, "tasks": 0},
    }, busy

    closed = await run.call(client, "session_close", {"session_id": sid, "stop_work": True})
    assert closed["result"] == {"session_id": sid, "stopped": {"children": 0, "tasks": 0}}, closed
    assert server.controllers.resident(sid) is None
    assert not target.exists()


async def row_busy_task_refused_then_stop_work(run: CloseRun) -> None:
    command = f"while [ ! -e {run.go} ]; do sleep 0.05; done; echo done"
    start = ToolUseContent(ToolCall("bg-1", "run_background", {"command": command}))
    server = await run.serve([
        ([TextContent("starting")], [TextContent("starting"), start]),
        ([TextContent("started")], [TextContent("started")]),
    ])
    client = await run.open(features=MULTI_FEATURES)
    sid = await run.new(client, mode="allow")
    await run.call(client, "send", {"text": "start bg task"})
    record = server.controllers.resident(sid)
    assert record is not None and run.backend is not None
    await _until(
        lambda: run.backend.calls == 2 and not record.control.state_change_busy(),
        "turn ends while task runs",
    )

    busy = await run.call(client, "session_close", {"session_id": sid})
    assert busy["error"]["code"] == -32004, busy
    assert busy["error"]["data"] == {
        "code": "session_busy",
        "work": {"turn": False, "approvals": 0, "children": 0, "tasks": 1},
    }, busy

    closed = await run.call(client, "session_close", {"session_id": sid, "stop_work": True})
    assert closed["result"] == {"session_id": sid, "stopped": {"children": 0, "tasks": 1}}, closed
    assert server.controllers.resident(sid) is None
    deleted = await run.call(client, "delete_session", {"session_id": sid})
    assert deleted["result"]["session_id"] == sid, deleted


async def row_busy_child_refused_then_stop_work(run: CloseRun) -> None:
    server = await run.serve([HELD, OK])
    client = await run.open(features=(*MULTI_FEATURES, "child_runs", "child_run_control_v1"))
    created = await run.call(client, "new_session", {"provider": "codex"})
    assert "result" in created, created
    sid = created["result"]["session"]["session_id"]
    spawned = await run.call(
        client,
        "child_run_spawn",
        {"session_id": sid, "agent_type": "explore", "task": "inspect"},
    )
    assert "result" in spawned, spawned
    assert run.backend is not None
    await await_or_fail(run.backend.held[0].wait(), what="background child held")
    record = server.controllers.resident(sid)
    assert record is not None and record.runtime.loop is not None
    loop = record.runtime.loop
    # Production registers the child in both structures under disjoint id spaces.
    assert len(loop._background_owner.active_instance_ids) == 1
    assert len(loop._background_child_cancellers) == 1
    assert loop._background_owner.active_instance_ids.isdisjoint(loop._background_child_cancellers)

    busy = await run.call(client, "session_close", {"session_id": sid})
    assert busy["error"]["code"] == -32004, busy
    assert busy["error"]["data"] == {
        "code": "session_busy",
        "work": {"turn": False, "approvals": 0, "children": 1, "tasks": 0},
    }, busy

    closed = await run.call(client, "session_close", {"session_id": sid, "stop_work": True})
    assert closed["result"] == {"session_id": sid, "stopped": {"children": 1, "tasks": 0}}, closed
    assert server.controllers.resident(sid) is None
    assert not loop._background_owner.active_instance_ids
    assert not loop._background_child_cancellers


async def row_parked_session_busy_and_stop_work(run: CloseRun) -> None:
    server = await run.serve([HELD, OK])
    client = await run.open(features=MULTI_FEATURES)
    a = await run.new(client)
    await run.call(client, "send", {"text": "hold a"})
    assert run.backend is not None
    await await_or_fail(run.backend.held[0].wait(), what="A held")
    b = await run.new(client)
    assert [row["session_id"] for row in (await run.call(client, "status"))["result"]["parked_sessions"]] == [a]

    busy = await run.call(client, "session_close", {"session_id": a})
    assert busy["error"]["code"] == -32004, busy
    assert busy["error"]["data"] == {
        "code": "session_busy",
        "work": {"turn": True, "approvals": 0, "children": 0, "tasks": 0},
    }, busy

    closed = await run.call(client, "session_close", {"session_id": a, "stop_work": True})
    assert closed["result"] == {"session_id": a, "stopped": {"children": 0, "tasks": 0}}, closed
    assert server.controllers.resident(a) is None
    status = (await run.call(client, "status"))["result"]
    assert status["session"]["session_id"] == b
    assert status["parked_sessions"] == []
    deleted = await run.call(client, "delete_session", {"session_id": a})
    assert deleted["result"]["session_id"] == a, deleted


async def row_not_owned_and_gates(run: CloseRun) -> None:
    await run.serve([HELD, OK])
    owner = await run.open(features=MULTI_FEATURES)
    other = await run.open(features=MULTI_FEATURES)
    plain = await run.open(features=("multi_controller",))
    observer = await run.open(features=("serve_observers", "session_close_v1"), role="observer")

    # Sessionless connection closing unknown session id
    unknown = await run.call(other, "session_close", {"session_id": "nonexistent"})
    assert unknown["error"]["code"] == -32003
    assert unknown["error"]["data"]["code"] == "session_not_owned"

    # Owner attaches A (busy -> parks) and B (attached)
    a = await run.new(owner)
    await run.call(owner, "send", {"text": "hold a"})
    assert run.backend is not None
    await await_or_fail(run.backend.held[0].wait(), what="A held")
    b = await run.new(owner)

    # Another multi-controller cannot close owner's attached or parked sessions
    for target_sid in (a, b):
        err = await run.call(other, "session_close", {"session_id": target_sid})
        assert err["error"]["code"] == -32003, (target_sid, err)
        assert err["error"]["data"]["code"] == "session_not_owned", (target_sid, err)

    # Unnegotiated feature returns -32601; observer returns -32008; bad params return -32602
    assert (await run.call(plain, "session_close", {"session_id": b}))["error"]["code"] == -32601
    obs_err = await run.call(observer, "session_close", {"session_id": b})
    assert obs_err["error"]["code"] == -32008
    assert obs_err["error"]["data"]["code"] == "observer_read_only"
    for bad in ({}, {"session_id": ""}, {"session_id": b, "stop_work": "yes"}, {"session_id": b, "extra": 1}):
        bad_err = await run.call(owner, "session_close", bad)
        assert bad_err["error"]["code"] == -32602, (bad, bad_err)

    # Closing B twice: second close sees session_not_owned
    assert "result" in await run.call(owner, "session_close", {"session_id": b})
    again = await run.call(owner, "session_close", {"session_id": b})
    assert again["error"]["code"] == -32003
    assert again["error"]["data"]["code"] == "session_not_owned"
    # Clean up parked A
    assert "result" in await run.call(owner, "session_close", {"session_id": a, "stop_work": True})


async def row_refused_keeps_forms_and_cleanup_error_suppressed(run: CloseRun) -> None:
    server = await run.serve([OK])
    owner = await run.open(features=(*MULTI_FEATURES, "attention_form_v1"))
    peer = await run.open(
        features=("multi_controller", "shared_session_interaction", "session_replay_seq")
    )
    sid = await run.new(owner)
    record = server.controllers.resident(sid)
    assert record is not None and record.runtime.loop is not None
    owner_conn = server.controllers.owner_of(record)
    assert owner_conn is not None
    forms = record.runtime.loop.tool_registry.mcp_forms
    assert getattr(owner_conn, "_attention_forms", None) is forms

    # Peer interaction fences close: refused close must keep attention forms attached.
    joined = await run.call(peer, "session_interaction_join", {"session_id": sid})
    assert "result" in joined, joined
    refused = await run.call(owner, "session_close", {"session_id": sid})
    assert refused["error"]["code"] == -32004, refused
    assert refused["error"]["data"]["reason"] == "session_interaction_active", refused
    assert getattr(owner_conn, "_attention_forms", None) is forms

    # End peer interaction so close commits; inject a cleanup exception after runtime close.
    await peer.close()
    await _until(lambda: not server.controllers._lifecycle_fenced(record), "peer interaction released")
    real_close = record.runtime.close

    async def failing_close() -> None:
        await real_close()
        raise RuntimeError("cleanup boom")

    # test-contract: seam injects post-close cleanup error to assert client still gets result
    run.monkeypatch.setattr(record.runtime, "close", failing_close)
    closed = await run.call(owner, "session_close", {"session_id": sid})
    assert closed["result"] == {"session_id": sid, "stopped": {"children": 0, "tasks": 0}}, closed
    assert server.controllers.resident(sid) is None
    assert getattr(owner_conn, "_attention_forms", None) is None


SESSION_CLOSE_ROWS: list[Callable[[CloseRun], Awaitable[None]]] = [
    row_idle_attached_multi,
    row_idle_attached_legacy,
    row_busy_turn_refused_then_stop_work,
    row_busy_approval_refused_then_stop_work,
    row_busy_task_refused_then_stop_work,
    row_busy_child_refused_then_stop_work,
    row_parked_session_busy_and_stop_work,
    row_not_owned_and_gates,
    row_refused_keeps_forms_and_cleanup_error_suppressed,
]


@pytest.mark.asyncio
@pytest.mark.parametrize("row", SESSION_CLOSE_ROWS, ids=[r.__name__ for r in SESSION_CLOSE_ROWS])
async def test_session_close_table(
    row: Callable[[CloseRun], Awaitable[None]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = CloseRun(tmp_path, monkeypatch)
    try:
        await row(run)
    finally:
        run.go.touch()
        if run.backend is not None:
            run.backend.open_all()
        for client in run.clients:
            await client.close()
        if run.server is not None:
            await await_or_fail(run.server.close(), what="server close")


# --- parked limit LRU idle auto-close ----------------------------------------


@pytest.mark.asyncio
async def test_parked_limit_auto_closes_lru_idle_and_never_busy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """At 3 parked sessions:
    - all 3 busy -> still refused with -32004 parked_limit (never closes busy work);
    - [A(busy), B(idle), C(idle)] -> new attach auto-closes B (LRU idle, never A),
      emits parked_session_changed(closed) for B, and keeps A, C, and newly parked D;
    - when A, D are busy and C is idle -> next attach auto-closes C (the only idle parked
      session) and succeeds without parked_limit."""
    run = CloseRun(tmp_path, monkeypatch)
    try:
        server = await run.serve([HELD, HELD, HELD, HELD, HELD, OK])
        assert run.backend is not None
        client = await run.open(features=MULTI_FEATURES)

        # Hold deferred _check callbacks so finished parked sessions remain parked & idle
        # at the moment the next attach checks the parked limit.
        deferred_checks: list[Any] = []
        # test-contract: seam holds deferred idle check so parked idle slots exist at attach
        monkeypatch.setattr(server.parking, "_check", deferred_checks.append)

        sessions = []
        for idx in range(4):
            sid = await run.new(client)
            sessions.append(sid)
            await run.call(client, "send", {"text": f"turn-{idx}"})
            await await_or_fail(run.backend.held[idx].wait(), what=f"turn {idx} held")
        a, b, c, d = sessions
        assert [row["session_id"] for row in (await run.call(client, "status"))["result"]["parked_sessions"]] == [
            a, b, c,
        ]

        # 1) All 3 parked sessions busy -> still fails with parked_limit.
        refused = await run.call(client, "new_session", {"provider": "codex"})
        assert refused["error"]["code"] == -32004, refused
        assert refused["error"]["data"] == {"reason": "parked_limit", "parked": [a, b, c]}

        # 2) Finish B and C while A stays busy -> parked LRU order is [A(busy), B(idle), C(idle)].
        parked_b = server.parking.get(b)
        parked_c = server.parking.get(c)
        assert parked_b is not None and parked_c is not None
        run.backend.gates[1].set()
        run.backend.gates[2].set()
        await _until(
            lambda: not parked_b.control.holds_work() and not parked_c.control.holds_work(),
            "B and C become idle while parked",
        )
        # Failing swap (peer interaction fences outgoing D) must not close idle parked B.
        peer = await run.open(
            features=("multi_controller", "shared_session_interaction", "session_replay_seq")
        )
        assert "result" in await run.call(peer, "session_interaction_join", {"session_id": d})
        fenced = await run.call(client, "new_session", {"provider": "codex"})
        assert fenced["error"]["code"] == -32004, fenced
        assert fenced["error"]["data"]["reason"] == "session_interaction_active", fenced
        assert server.controllers.resident(b) is not None
        assert [
            row["session_id"] for row in (await run.call(client, "status"))["result"]["parked_sessions"]
        ] == [a, b, c]
        await peer.close()
        record_d = server.controllers.resident(d)
        assert record_d is not None
        await _until(lambda: not server.controllers._lifecycle_fenced(record_d), "peer left D")

        # New attach while D is busy must auto-close B (LRU idle), never busy A, and keep C!
        e = await run.new(client)
        assert server.controllers.resident(b) is None
        assert server.controllers.resident(a) is not None
        assert server.controllers.resident(c) is not None
        assert server.controllers.resident(d) is not None
        parked_ids = [
            row["session_id"] for row in (await run.call(client, "status"))["result"]["parked_sessions"]
        ]
        assert parked_ids == [a, c, d], parked_ids
        closed_events = [
            frame["params"]["data"]["session_id"]
            for frame in client.buffered
            if frame.get("method") == "event"
            and frame["params"].get("event") == "parked_session_changed"
            and frame["params"].get("data", {}).get("state") == "closed"
        ]
        assert b in closed_events, client.buffered

        # 3) Make E busy and attach F while parked list is [A(busy), C(idle), D(busy)]:
        # C (idle) is auto-closed while busy A and D stay alive.
        await run.call(client, "send", {"text": "turn-4"})
        await await_or_fail(run.backend.held[4].wait(), what="turn 4 held")
        f = await run.new(client)
        assert f != e
        assert server.controllers.resident(c) is None
        assert server.controllers.resident(a) is not None
        assert server.controllers.resident(d) is not None
        assert server.controllers.resident(e) is not None
        parked_after = [
            row["session_id"] for row in (await run.call(client, "status"))["result"]["parked_sessions"]
        ]
        assert parked_after == [a, d, e], parked_after
    finally:
        if run.backend is not None:
            run.backend.open_all()
        for client in run.clients:
            await client.close()
        if run.server is not None:
            await await_or_fail(run.server.close(), what="server close")


# --- item 3: multi-controller browser session actions in home read scope -----


@pytest.mark.asyncio
async def test_browser_multi_controller_session_actions_home_scope(tmp_path: Path) -> None:
    """Verify rename_session, delete_session, session_tree, fork_message, switch_branch,
    and history row id == fork_message message_id for a multi-controller browser connection
    (sessionless and with another session attached) in home read scope."""
    home = tmp_path / "home"
    alpha_cwd = tmp_path / "alpha"
    beta_cwd = tmp_path / "beta"
    alpha_cwd.mkdir()
    beta_cwd.mkdir()

    server = ZetaServer(
        home=home,
        cwd=alpha_cwd,
        provider="codex",
        socket_path=short_socket_path(tmp_path),
        backend_factory=lambda provider, model, _home: (FakeBackend([]), model or "offline"),
        read_scope="home",
    )
    (server.home / "settings.toml").write_text("[retention]\ndays = 0\n")

    def seed() -> tuple[str, str]:
        registry = server.manager.project_registry
        assert registry is not None
        registry.create_project("alpha", "repo", str(alpha_cwd.resolve()))
        proj_b = registry.create_project("beta", "repo", str(beta_cwd.resolve())).project_id

        s_beta1 = server.manager.create(
            provider="codex", model="offline", cwd=beta_cwd, project_id=proj_b, auto_project=False,
        )
        for text in ("first beta prompt", "second beta prompt"):
            s_beta1.store.append_message(
                with_message_origin(Message(MessageRole.USER, [TextContent(text)]), MessageOrigin.USER)
            )
            s_beta1.store.append_message(Message(MessageRole.ASSISTANT, [TextContent(f"reply: {text}")]))
        s_beta1.store.close()

        s_beta2 = server.manager.create(
            provider="codex", model="offline", cwd=beta_cwd, project_id=proj_b, auto_project=False,
        )
        s_beta2.store.close()
        return s_beta1.metadata.session_id, s_beta2.metadata.session_id

    beta1_id, beta2_id = await asyncio.to_thread(seed)
    writers: list[asyncio.StreamWriter] = []
    try:
        await server.start()
        reader, writer = await asyncio.open_unix_connection(str(server.socket_path), limit=2 * 1024 * 1024)
        writers.append(writer)
        client = ServeClient(reader, writer)
        hello = await client.request(
            "hello",
            "hello",
            {
                "protocol_version": "1.2",
                "features": [
                    "multi_controller",
                    "home_read_scope_v1",
                    "session_history_read_v1",
                    "session_replay_seq",
                    "resume_attach",
                    "session_park",
                    "session_close_v1",
                ],
            },
        )
        assert hello["result"]["capabilities"]["read_scope"] == "home"

        # 1) Sessionless multi-controller targeting sessions in another project by id:
        renamed = await client.request("rn-1", "rename_session", {"session_id": beta1_id, "name": "Beta One"})
        assert renamed["result"]["session"]["name"] == "Beta One", renamed

        hist_read = await client.request(
            "hr-1", "session_history_read", {"session_id": beta1_id, "direction": "forward"},
        )
        read_users = [row for row in hist_read["result"]["messages"] if row.get("role") == "user"]
        assert len(read_users) == 2

        deleted = await client.request("del-2", "delete_session", {"session_id": beta2_id})
        assert deleted["result"] == {"session_id": beta2_id, "index_repair": None}, deleted

        # 2) With another session (Alpha) attached: rename stored Beta works; delete own active fails ACTIVE_SESSION
        alpha_id = (await client.request("new-a", "new_session", {"provider": "codex"}))["result"]["session"]["session_id"]
        renamed2 = await client.request("rn-2", "rename_session", {"session_id": beta1_id, "name": "Beta Renamed"})
        assert renamed2["result"]["session"]["name"] == "Beta Renamed", renamed2

        del_active = await client.request("del-a", "delete_session", {"session_id": alpha_id})
        assert del_active["error"]["code"] == -32005
        assert del_active["error"]["data"]["code"] == "active_session"

        # Close Alpha first, then delete succeeds.
        assert "result" in await client.request("cls-a", "session_close", {"session_id": alpha_id})
        assert "result" in await client.request("del-a2", "delete_session", {"session_id": alpha_id})

        # 3) Resume Beta1 in home scope; verify session_history row id matches session_history_read
        #    and is accepted directly by fork_message, then session_tree & switch_branch work.
        resumed = await client.request("res-b1", "resume", {"session_id": beta1_id})
        assert resumed["result"]["session"]["session_id"] == beta1_id

        hist = await client.request("sh-b1", "session_history", {"session_id": beta1_id})
        hist_users = [row for row in hist["result"]["messages"] if row.get("role") == "user"]
        assert [row["id"] for row in hist_users] == [row["id"] for row in read_users]

        tree0 = (await client.request("tree-0", "session_tree", {"session_id": beta1_id}))["result"]["branches"]
        assert len(tree0) == 1
        original_head = tree0[0]["id"]

        forked = await client.request(
            "fork-1", "fork_message", {"session_id": beta1_id, "message_id": read_users[0]["id"]},
        )
        assert "result" in forked, forked
        assert len(forked["result"]["branches"]) == 2
        assert sum(branch["current"] for branch in forked["result"]["branches"]) == 1

        switched = await client.request(
            "sw-1", "switch_branch", {"session_id": beta1_id, "head_id": original_head},
        )
        assert "result" in switched, switched
        assert sum(branch["current"] for branch in switched["result"]["branches"]) == 1
        restored = await client.request("sh-b2", "session_history", {"session_id": beta1_id})
        assert restored["result"]["messages"] == hist["result"]["messages"]
    finally:
        await close_serve(server, *writers)

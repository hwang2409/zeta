"""Negotiated session creation on the real serve path."""

import asyncio
import json
import threading
from contextlib import asynccontextmanager
from dataclasses import replace

import pytest

from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail, hang_guard
from tests.support.replay_transport import connect_replay, negotiate, replay_server
from tests.support.serve_contract import check_schema, validate_frame, validate_reply
from tests.support.server_client import open_serve_tcp
from tests.test_server import _connect, _request
from tests.test_server_in_flight_replay import HOLD, GatedBackend
from zeta.core import session_publication
from zeta.core.session_operation import (
    MAX_NEW_SESSION_OPERATION_ARTIFACT_BYTES,
    OPERATION_FILE,
    OperationIdentity,
)
from zeta.protocol.types import MessageRole, TextContent
from zeta.server import ZetaServer
from zeta.server.runtime import ServerRuntime
from zeta.server.server import _Client
from zeta.storage_format import advance

pytestmark = [pytest.mark.asyncio, pytest.mark.platform]
FEATURE = "idempotent_new_session_v1"
OPERATION = "opaque-ack-recovery-key"
_WINDOW_FEATURES = (FEATURE, "session_tree_budget_v1", "session_tree_budget_windows_v1")
_WINDOW = "session_tree_budget_window"
_BUDGET = "session_tree_budget"
_CONFIG = {_BUDGET: {"request_limit": 10, "token_limit": 100, "provider_turn_limit": 20},
           _WINDOW: {"kind": "utc_day", "warning_percents": [70, 90]}}



@asynccontextmanager
async def _serve(home, *, version="1.2", features=(FEATURE,), backend=None):
    server = ZetaServer(
        home=home, cwd=home, port=0, provider="codex",
        backend_factory=lambda *_: (backend if backend is not None else FakeBackend([]), "offline"),
    )
    reader, writer = await _connect(server)
    request_id = 0

    async def call(method, params=None):
        nonlocal request_id
        request_id += 1
        frame = (await _request(reader, writer, request_id, method, params or {}))[-1]
        validate_frame(frame)
        validate_reply(method, params or {}, frame)
        return frame

    try:
        hello = await call("hello", {"protocol_version": version, "features": list(features)})
        yield server, call, hello["result"]
    finally:
        writer.close()
        await writer.wait_closed()
        await server.close()


@pytest.mark.parametrize(("epoch", "version"), [(23, "1.2"), (24, "1.0"), (24, "1.1"), (24, "1.2")])
async def test_gate_legacy_shape_and_wire_validation(tmp_path, epoch, version):
    advance(tmp_path, expected_epoch=0, target_epoch=epoch)
    async with _serve(tmp_path, version=version) as (_, call, hello):
        enabled = epoch == 24 and version != "1.0"
        assert (FEATURE in hello.get("capabilities", {}).get("features", [])) is enabled
        for invalid in (None, True, "", "é" * 65, "\ud800"):
            reply = await call("new_session", {"operation_id": invalid})
            assert reply["error"]["code"] == -32602
        assert not list((tmp_path / "sessions").glob("*/meta.json"))
        if enabled:
            reply = await call("new_session", {"operation_id": "é" * 64})
            assert reply["result"]["duplicate"] is False
        else:
            assert (await call("new_session", {"operation_id": OPERATION}))["error"]["code"] == -32602
        assert set((await call("new_session"))["result"]) == {"session"}


async def test_retry_restart_and_conflict(tmp_path):
    advance(tmp_path, expected_epoch=0, target_epoch=24)
    params = {"operation_id": OPERATION, "model": None}
    async with _serve(tmp_path) as (server, call, _):
        created = (await call("new_session", params))["result"]
        assert set(created) == {"session", "duplicate"}
        assert created["duplicate"] is False
        sid = created["session"]["session_id"]
        identity = OperationIdentity.from_wire(OPERATION, params)
        assert sid == identity.session_id
        assert (await call("new_session", params))["result"]["duplicate"] is True
        for bad_attached in (True, False):
            with pytest.raises(AssertionError, match="serve frame breaks"):
                check_schema({**created, "attached": bad_attached}, "/methods/new_session/result")
        record = server.controllers.attached()
        error = (await call("new_session", {"operation_id": OPERATION}))["error"]
        assert error["code"] == -32005
        assert error["data"] == {"code": "new_session_operation_conflict"}
        assert server.controllers.attached() is record
        assert server.controllers.attached().runtime.session_id == sid

    async with _serve(tmp_path) as (_, call, _):
        result = (await call("new_session", params))["result"]
        assert result["duplicate"] is True
        assert result["session"]["session_id"] == sid
        for private in (OPERATION, identity.operation_digest, identity.request_identity_digest, OPERATION_FILE):
            assert private not in json.dumps(result)
    assert OPERATION not in (tmp_path / "sessions" / sid / OPERATION_FILE).read_text()


def _attachments(label):
    return {
        "mcp_bindings": [{"server": "page", "headers": {"Authorization": f"Bearer {label}"}}],
        "host_commands": [{"name": label, "executable": "/usr/bin/true", "summary": label,
                           "environment": {"TRANSIENT_COMMAND_TOKEN": label}}],
    }


@pytest.mark.parametrize("mcp", ["first", "second", None])
@pytest.mark.parametrize("commands", ["first", "second", None])
async def test_retry_attachment_matches_resume(tmp_path, mcp, commands):
    advance(tmp_path, expected_epoch=0, target_epoch=24)
    (tmp_path / "mcp.json").write_text(json.dumps({"servers": {"page": {
        "transport": "streamable-http", "url": "http://127.0.0.1:9",
    }}}))
    async with _serve(tmp_path, features=(FEATURE, "session_mcp_bindings", "session_host_commands")) as (server, call, _):
        params = {"operation_id": OPERATION}
        first = (await call("new_session", {**params, **_attachments("first")}))["result"]
        sid = first["session"]["session_id"]
        retry = {}
        if mcp is not None:
            retry["mcp_bindings"] = _attachments(mcp)["mcp_bindings"]
        if commands is not None:
            retry["host_commands"] = _attachments(commands)["host_commands"]
        outcome = (await call("new_session", {**params, **retry}))["result"]
        assert outcome["duplicate"] is True
        assert outcome["session"]["session_id"] == sid
        control = server.controllers.attached().control
        assert control._active_mcp_bindings == {"page": {"Authorization": f"Bearer {mcp or 'first'}"}}
        bound = control._active_host_commands
        assert tuple(command.name for command in bound.commands) == ((commands,) if commands else ())
        assert (await call("resume", {"session_id": sid, **retry}))["result"]["session"]["session_id"] == sid
        assert control._active_host_commands == bound
        assert not any(value in path.read_bytes() for path in (tmp_path / "sessions" / sid).iterdir()
                       if path.is_file() for value in (b"Bearer first", b"Bearer second", b"TRANSIENT_COMMAND_TOKEN"))


async def test_disconnected_exact_retry_sends_host_command_with_empty_base(tmp_path):
    advance(tmp_path, expected_epoch=0, target_epoch=24)
    backend = FakeBackend([ScriptedTurn(content=[TextContent("done")])])
    server = replay_server(tmp_path, "unix", lambda *_: (backend, "offline"))
    features = (FEATURE, "session_host_commands")
    command_a, command_b = "fixture-command-a", "fixture-command-b"
    params = {"operation_id": OPERATION, "host_commands": _attachments(command_a)["host_commands"]}
    try:
        first = await connect_replay(server, "unix")
        try:
            await negotiate(first, replay=False, extra=features, protocol_version="1.2")
            created = (await first.request(2, "new_session", params))["result"]
            assert created["duplicate"] is False
            # Wait for the server to observe the disconnect before claiming the session again.
            first.writer.write_eof()
            await await_or_fail(first.reader.read(), what="server closes the first socket")
        finally:
            await first.close()

        second = await connect_replay(server, "unix")
        try:
            await negotiate(second, replay=False, extra=features, protocol_version="1.2")
            retry = (await second.request(2, "new_session", params))["result"]
            assert retry["duplicate"] is True
            assert retry["session"]["session_id"] == created["session"]["session_id"]
            loop = server.controllers.attached().runtime.loop
            assert loop is not None
            assert loop.context_assembler.system_prompt.content == [TextContent("")]

            sent = await second.request(3, "send", {"text": "check the current attachment"})
            assert sent["result"]["accepted"] is True
            await second.event("turn_end")

            [(messages, _)] = backend.calls
            system_text = "\n".join(
                block.text
                for message in messages if message.role is MessageRole.SYSTEM
                for block in message.content if isinstance(block, TextContent)
            )
            assert command_a in system_text
            assert command_b not in system_text
            assert "TRANSIENT_COMMAND_TOKEN" not in system_text
        finally:
            await second.close()
    finally:
        await server.close()


@pytest.mark.parametrize("parked", [False, True])
async def test_retry_attaches_to_live_turn_and_replays_history(tmp_path, parked):
    advance(tmp_path, expected_epoch=0, target_epoch=24)
    backend = GatedBackend([([TextContent("held"), HOLD], [TextContent("held")])])
    features = (FEATURE, "resume_attach", "session_park", "approval_reconnect", "turn_reconnect", "session_replay_seq")
    async with _serve(tmp_path, features=features, backend=backend) as (_, call, _):
        try:
            params = {"operation_id": OPERATION}
            sid = (await call("new_session", params))["result"]["session"]["session_id"]
            assert (await call("send", {"text": "recover this turn"}))["result"]["accepted"] is True
            await await_or_fail(backend.held[0].wait(), what="the active turn")
            if parked:
                assert (await call("new_session"))["result"]["session"]["session_id"] != sid
            retry = (await call("new_session", params))["result"]
            assert retry["session"]["session_id"] == sid
            assert retry["duplicate"] is True
            assert retry["attached"] == "live_turn"
            history = await call("session_history_and_subscribe", {"session_id": sid})
            assert "recover this turn" in json.dumps(history["result"])
            assert OPERATION not in json.dumps(history["result"])
        finally:
            backend.open_all()


@pytest.mark.parametrize("window", [False, True], ids=["cumulative", "utc-day"])
async def test_lost_reply_recovers_after_restart(tmp_path, monkeypatch, window):
    advance(tmp_path, expected_epoch=0, target_epoch=25)
    params = {"operation_id": OPERATION, **(_CONFIG if window else {_BUDGET: _CONFIG[_BUDGET]})}
    with monkeypatch.context() as patch:
        write = _Client._write

        async def drop_ack(client, payload):
            result = json.loads(payload).get("result", {})
            if result.get("duplicate") is False:
                client.writer.close()
                client._transport_failed = True
                return False
            return await write(client, payload)

        # test-contract: seam drop only the committed wire acknowledgement
        patch.setattr(_Client, "_write", drop_ack)
        async with _serve(tmp_path, features=_WINDOW_FEATURES) as (_, call, _):
            with pytest.raises(AssertionError, match="server closed the socket"):
                await call("new_session", params)
    async with _serve(tmp_path, features=_WINDOW_FEATURES) as (_, call, _):
        retry = (await call("new_session", {k: dict(reversed(tuple(v.items()))) if isinstance(v, dict) else v
                                            for k, v in reversed(tuple(params.items()))}))["result"]
        assert retry["duplicate"] is True
        assert retry["session"]["session_id"] == OperationIdentity.from_wire(OPERATION, {}).session_id
        invalid_kind = {**params, _WINDOW: {"kind": "not-a-day", "warning_percents": [70]}}
        with monkeypatch.context() as patch:
            def no_identity(*args):
                pytest.fail("invalid configuration reached operation identity construction")

            patch.setattr(OperationIdentity, "from_wire", classmethod(no_identity))
            for invalid in (invalid_kind, {**params, _WINDOW: {"kind": "utc_day", "warning_percents": [90, 70]}},
                            {"operation_id": OPERATION, _WINDOW: _CONFIG[_WINDOW]}):
                assert (await call("new_session", invalid))["error"]["code"] == -32602
        conflicts = (
            {**params, _BUDGET: {**_CONFIG[_BUDGET], "token_limit": 101}},
            {**params, _WINDOW: {"kind": "utc_day", "warning_percents": [75, 90]}},
            {k: v for k, v in params.items() if k != _WINDOW},
        ) if window else ({**params, _WINDOW: _CONFIG[_WINDOW]},)
        for conflict in conflicts:
            error = (await call("new_session", conflict))["error"]
            assert error["data"] == {"code": "new_session_operation_conflict"}
        assert len(list((tmp_path / "sessions").glob("*/meta.json"))) == 1


async def test_closed_wire_errors_leave_the_current_session_untouched(tmp_path, monkeypatch):
    advance(tmp_path, expected_epoch=0, target_epoch=24)
    async with _serve(tmp_path, features=(FEATURE, "session_mcp_bindings")) as (server, call, _):
        current = (await call("new_session"))["result"]["session"]["session_id"]
        control = server.controllers.attached().control
        initial_loop = control.runtime.loop
        collision = OperationIdentity.from_wire("collision", {}).session_id
        occupied = await asyncio.to_thread(
            server.manager.create, provider="codex", model="gpt-5.6-sol", cwd=tmp_path, _session_id=collision,
        )
        try:
            frame = await call("new_session", {"operation_id": "collision", "mcp_bindings": "bad"})
            assert frame["error"]["data"] == {"code": "new_session_operation_collision"}
            assert frame["error"]["code"] == -32005
        finally:
            await asyncio.to_thread(occupied.store.close)
        with monkeypatch.context() as patch:
            prepare = ServerRuntime.prepare_operation_settings

            def oversize(runtime, **kwargs):
                candidate, config = prepare(runtime, **kwargs)
                return replace(candidate, settings=replace(
                    candidate.settings, model="m" * MAX_NEW_SESSION_OPERATION_ARTIFACT_BYTES,
                )), config

            patch.setattr(ServerRuntime, "prepare_operation_settings", oversize)
            error = (await call("new_session", {"operation_id": OPERATION}))["error"]
            assert error["code"] == -32602
            assert error["data"] == {"code": "new_session_operation_settings_too_large"}
        with monkeypatch.context() as patch:
            acquire = session_publication.acquire_owned_publication_attempt

            async def short_deadline(*args, **kwargs):
                return await acquire(*args, **kwargs, deadline=0.1)

            patch.setattr(session_publication, "acquire_owned_publication_attempt", short_deadline)
            owner = await asyncio.to_thread(
                session_publication.owned_publication_attempt, tmp_path, server.manager._storage_lease,
                OperationIdentity.from_wire(OPERATION, {}).session_id,
            )
            try:
                busy = (await call("new_session", {"operation_id": OPERATION}))["error"]
                assert busy["code"] == -32004
                assert busy["data"] == {"code": "new_session_operation_in_progress", "retryable": True}
            finally:
                await asyncio.to_thread(owner.close)
        assert control.runtime.loop is initial_loop
        assert control.runtime.session_id == current
        assert not (tmp_path / "sessions" / OperationIdentity.from_wire(OPERATION, {}).session_id).exists()


async def test_refused_first_attachment_keeps_operation_and_retry_does_not_replay_headers(tmp_path):
    advance(tmp_path, expected_epoch=0, target_epoch=24)
    (tmp_path / "mcp.json").write_text(json.dumps({"servers": {"page": {
        "transport": "streamable-http", "url": "http://127.0.0.1:9",
    }}}))
    params = {"operation_id": OPERATION}
    features = (FEATURE, "session_mcp_bindings", "session_host_commands")
    async with _serve(tmp_path, features=features) as (_, call, _):
        bad = await call("new_session", {**params, "mcp_bindings": [{"server": "unknown", "headers": {"X": "x"}}]})
        assert bad["error"]["code"] == -32602
        repaired = (await call("new_session", {**params, **_attachments("first")}))["result"]
        assert repaired["duplicate"] is True
        sid = repaired["session"]["session_id"]
    async with _serve(tmp_path, features=features) as (server, call, _):
        retry = (await call("new_session", params))["result"]
        assert retry["duplicate"] is True
        assert retry["session"]["session_id"] == sid
        control = server.controllers.attached().control
        assert control._active_mcp_bindings == {}
        assert control._active_host_commands.commands == ()


async def test_concurrent_create_uses_one_generation_and_does_not_steal_it(tmp_path, monkeypatch):
    advance(tmp_path, expected_epoch=0, target_epoch=24)
    features = (FEATURE, "multi_controller", "resume_attach")
    params = {"operation_id": OPERATION}
    preparing = threading.Event()
    release = threading.Event()
    prepare = ServerRuntime.prepare_operation_settings

    def slow_first(runtime, **kwargs):
        if not preparing.is_set():
            preparing.set()
            assert release.wait(hang_guard(10))
        return prepare(runtime, **kwargs)

    monkeypatch.setattr(ServerRuntime, "prepare_operation_settings", slow_first)
    async with _serve(tmp_path, features=features) as (server, call, _):
        reader, writer = await open_serve_tcp(server)
        first = asyncio.create_task(call("new_session", params))
        try:
            assert await asyncio.to_thread(preparing.wait, hang_guard(10))
            hello = (await _request(reader, writer, 11, "hello", {
                "protocol_version": "1.2", "features": list(features),
            }))[-1]
            assert FEATURE in hello["result"]["capabilities"]["features"]
            winner = (await _request(reader, writer, 12, "new_session", params))[-1]["result"]
            assert winner["duplicate"] is False
            release.set()
            refused = await await_or_fail(first, what="losing request settles without taking the owner")
            assert refused["error"]["code"] == -32014
        finally:
            release.set()
            writer.close()
            await writer.wait_closed()
            if not first.done():
                first.cancel()
                await asyncio.wait_for(asyncio.gather(first, return_exceptions=True), hang_guard(10))
        await await_or_fail(server.controllers.wait_closed(winner["session"]["session_id"]), what="winner disconnects")
        exact = (await call("new_session", params))["result"]
        assert exact["duplicate"] is True
        assert exact["session"]["session_id"] == winner["session"]["session_id"]
        assert len(list((tmp_path / "sessions").glob("*/meta.json"))) == 1

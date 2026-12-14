from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.support.fake_backend import FakeBackend
from tests.support.owned import await_or_fail
from tests.test_server import _connect, _event, _request
from tests.test_session_tree_budget_enforcement import _Attempt, _Backend, _end
from zeta.agent import runner
from zeta.core.session_tree_budget import BudgetSnapshot, BudgetSource
from zeta.protocol.types import StreamEvent, StreamEventType
from zeta.protocol.usage import normalize_usage
from zeta.server import ZetaServer
from zeta.storage_format import advance
from zeta.tui.layout import viewed_session_status
from zeta.tui.render import format_status, render_event

pytestmark = [pytest.mark.asyncio, pytest.mark.platform]
FEATURE = "session_tree_budget_v1"
FIELD = "session_tree_budget"
LIMITS = {"request_limit": 5, "token_limit": 10, "provider_turn_limit": 5}


def _server(home: Path) -> ZetaServer:
    return ZetaServer(home=home, port=0, provider="codex", backend_factory=lambda *_: (FakeBackend([]), "offline"))


async def _hello(reader, writer, features):
    return (await _request(reader, writer, 1, "hello", {
        "protocol_version": "1.2", "features": features,
    }))[-1]["result"]["capabilities"]["features"]


async def _budget_event(reader, name):
    return await await_or_fail(_event(reader, name), what=f"budget event {name!r}")


async def test_budget_config_projection_and_immutable_restart(tmp_path):
    advance(tmp_path, expected_epoch=0, target_epoch=16)
    server = _server(tmp_path)
    reader, writer = await _connect(server)
    try:
        assert await _hello(reader, writer, [FEATURE]) == [FEATURE]
        for index, malformed in enumerate((None, {}, *(
            {**LIMITS, "request_limit": value} for value in (True, 1.0, "1", 0, -1, 2**63)
        ), {**LIMITS, "increase": True}), 2):
            assert (await _request(reader, writer, index, "new_session", {FIELD: malformed}))[-1]["error"]["code"] == -32602
        assert not list((tmp_path / "sessions").glob("*/session_tree_budget.json"))
        created = (await _request(reader, writer, 20, "new_session", {FIELD: LIMITS}))[-1]["result"]
        sid = created["session"]["session_id"]
        owner = await server.controllers.attached().runtime.loop.prepare_session_tree_budget()
        for _ in range(5):
            await owner.admit_turn(BudgetSource(sid, "foreground"))
        for transition in ("warning", "exhausted"):
            assert (await _budget_event(reader, "session_tree_budget_changed"))["data"]["transition"] == transition
        exact = (await _request(reader, writer, 21, "resume", {"session_id": sid, FIELD: LIMITS}))[-1]["result"]
        assert exact[FIELD]["used"] == {"requests": 0, "tokens": 0, "provider_turns": 5}
        for limits, code in (({**LIMITS, "increase": True}, -32602), ({**LIMITS, "request_limit": 6}, -32005)):
            error = (await _request(reader, writer, 22, "resume", {"session_id": sid, FIELD: limits}))[-1]["error"]
            assert error["code"] == code
            if code == -32005:
                assert error["data"] == {"code": "session_tree_budget_conflict", **LIMITS}
        await _request(reader, writer, 23, "send", {"text": "refused"})
        failure = await _budget_event(reader, "error")
        assert failure["data"][FIELD]["exhausted"] == ["provider_turns"]
    finally:
        writer.close()
        await writer.wait_closed()
        await server.close()

    server = _server(tmp_path)
    reader, writer = await _connect(server)
    try:
        assert await _hello(reader, writer, []) == []
        for method, params in (("new_session", {}), ("resume", {"session_id": sid})):
            error = (await _request(reader, writer, 2, method, {**params, FIELD: LIMITS}))[-1]["error"]
            assert error["code"] == -32602
        for method, params in (("resume", {"session_id": sid}), ("status", {})):
            assert FIELD not in (await _request(reader, writer, 3, method, params))[-1]["result"]
        await _request(reader, writer, 4, "send", {"text": "still refused"})
        failure = await _budget_event(reader, "error")
        assert FIELD not in failure.get("data", {})
        assert failure["error"] == {
            "code": "session_tree_budget_exhausted", "message": "session tree usage budget exhausted",
        }
    finally:
        writer.close()
        await writer.wait_closed()
        await server.close()


async def test_child_crossing_serve_to_tui(tmp_path, monkeypatch):
    advance(tmp_path, expected_epoch=0, target_epoch=16)
    child_backend = _Backend(*(
        _Attempt([_end(normalize_usage({"input_tokens": tokens, "output_tokens": 0}))])
        for tokens in (8, 2)
    ))
    monkeypatch.setattr(runner, "resolve_child_backend", lambda *a, **kw: (child_backend, None))
    profiles = tmp_path / "agents"
    profiles.mkdir()
    (profiles / "external-fixture.md").write_text(
        "---\nname: external-fixture\ndescription: offline external profile\nharness: agy\n---\nOffline fixture.\n"
    )
    server = _server(tmp_path)
    reader, writer = await _connect(server)
    try:
        await _hello(reader, writer, [FEATURE, "child_run_control_v1"])
        created = (await _request(reader, writer, 2, "new_session", {FIELD: LIMITS}))[-1]["result"]
        loop = server.controllers.attached().runtime.loop
        sid = created["session"]["session_id"]
        child = None
        app = SimpleNamespace(
            loop=loop, _agent_navigation=SimpleNamespace(child_metadata=lambda: child),
            provider="codex", model="offline", _usage={}, _root_loop_state=lambda: "idle",
            _streaming=False, _spinner_active=False, _undo_candidate=None, _loop_state="streaming",
            viewed_child_approvals=(), pending_approvals=(),
        )
        assert "budget 0%" in format_status(**viewed_session_status(app)).plain
        external = (await _request(reader, writer, 8, "child_run_spawn", {
            "session_id": sid, "agent_type": "external-fixture", "task": "refused offline", "model": "gemini-4-neon-high",
        }))[-1]["error"]
        assert external == {
            "code": -32004, "message": "external harness child refused: session tree usage budget is configured",
            "data": {"code": "session_tree_budget_external_harness"},
        }
        params = {"session_id": sid, "agent_type": "general", "task": "offline budget test"}
        first = (await _request(reader, writer, 3, "child_run_spawn", params))[-1]["result"]["data"]["run_id"]
        warning = await _budget_event(reader, "session_tree_budget_changed")
        assert warning["session_id"] == sid
        assert warning["data"]["source_session_id"] == first
        event = StreamEvent(StreamEventType.SESSION_TREE_BUDGET_CHANGED, data=warning["data"])
        assert render_event(event).plain == "root budget warning: tokens reached 80%"
        assert "budget 80%" in format_status(**viewed_session_status(app)).plain
        child = {"handle": first, "state": "waiting", "model": "offline"}
        segments = format_status(**viewed_session_status(app)).plain.split("  ")
        assert "waiting" in segments
        assert "parent: streaming" in segments
        assert "root budget 80%" in segments
        second = (await _request(reader, writer, 4, "child_run_spawn", params))[-1]["result"]["data"]["run_id"]
        exhausted = await _budget_event(reader, "session_tree_budget_changed")
        assert exhausted["data"]["transition"] == "exhausted"
        assert "root budget exhausted" in format_status(**viewed_session_status(app)).plain
        assert second in render_event(StreamEvent(event.type, data=exhausted["data"])).plain
        assert render_event(StreamEvent(event.type, data={**event.data, "extra": True})) is None
        baseline = (await _request(reader, writer, 3, "status", {}))[-1]["result"][FIELD]
        assert BudgetSnapshot.from_wire(baseline).exhausted == ("tokens",)
    finally:
        writer.close()
        await writer.wait_closed()
        await server.close()


async def test_cold_enable_and_corrupt_restart_fail_closed(tmp_path):
    advance(tmp_path, expected_epoch=0, target_epoch=16)
    server = _server(tmp_path)
    reader, writer = await _connect(server)
    try:
        await _hello(reader, writer, [FEATURE])
        created = (await _request(reader, writer, 2, "new_session", {}))[-1]["result"]
        assert FIELD not in created
        sid = created["session"]["session_id"]
    finally:
        writer.close()
        await writer.wait_closed()
        await server.close()
    ledger = tmp_path / "sessions" / sid / "session_tree_budget.json"
    assert not ledger.exists()
    server = _server(tmp_path)
    reader, writer = await _connect(server)
    try:
        await _hello(reader, writer, [FEATURE])
        resumed = (await _request(reader, writer, 2, "resume", {"session_id": sid, FIELD: LIMITS}))[-1]["result"]
        assert resumed[FIELD]["used"] == {"requests": 0, "tokens": 0, "provider_turns": 0}
        assert ledger.exists()
    finally:
        writer.close()
        await writer.wait_closed()
        await server.close()
    ledger.write_text('{"provider_secret":"not-a-real-secret"}')
    server = _server(tmp_path)
    reader, writer = await _connect(server)
    try:
        await _hello(reader, writer, [])
        refused = (await _request(reader, writer, 2, "resume", {"session_id": sid}))[-1]["error"]
        assert refused == {"code": -32000, "message": "session tree budget unavailable"}
        idle = (await _request(reader, writer, 3, "status", {}))[-1]["result"]
        assert idle["session"] is None
    finally:
        writer.close()
        await writer.wait_closed()
        await server.close()

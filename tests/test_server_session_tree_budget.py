from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.support.fake_backend import FakeBackend
from tests.support.owned import await_or_fail, hang_guard
from tests.support.server_client import open_serve_tcp
from tests.test_server import _connect, _event, _read, _request
from tests.test_session_tree_budget_enforcement import _Attempt, _Backend, _end
from zeta.agent import runner
from zeta.core import session_tree_budget as budget_module
from zeta.core.session_tree_budget import (
    BudgetSnapshot,
    BudgetSource,
    BudgetWindowSnapshot,
)
from zeta.protocol.types import StreamEvent, StreamEventType
from zeta.protocol.usage import normalize_usage
from zeta.server import ZetaServer
from zeta.storage_format import advance
from zeta.tui.layout import viewed_session_status
from zeta.tui.render import format_status, render_event

pytestmark = [pytest.mark.asyncio, pytest.mark.platform]
FEATURE = "session_tree_budget_v1"
FIELD = "session_tree_budget"
WINDOW_FEATURE = "session_tree_budget_windows_v1"
WINDOW = "session_tree_budget_window"
POLICY = {"kind": "utc_day", "warning_percents": [70, 90]}

LIMITS = {"request_limit": 5, "token_limit": 10, "provider_turn_limit": 5}


def _server(home: Path) -> ZetaServer:
    return ZetaServer(home=home, port=0, provider="codex", backend_factory=lambda *_: (FakeBackend([]), "offline"))


async def _hello(reader, writer, features):
    return (await _request(reader, writer, 1, "hello", {
        "protocol_version": "1.2", "features": features,
    }))[-1]["result"]["capabilities"]["features"]


async def _root_settled(control) -> None:
    async with asyncio.timeout(hang_guard()):
        while control.holds_work() or control._background_wake_pending is not None:
            await asyncio.sleep(0)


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


@pytest.mark.parametrize("window", [False, True], ids=["cumulative", "utc-day"])
async def test_child_crossing_serve_to_tui(tmp_path, monkeypatch, window):
    advance(tmp_path, expected_epoch=0, target_epoch=17)
    now = datetime(2026, 12, 17, 23, 59, tzinfo=UTC)
    monkeypatch.setattr(budget_module._SystemUtcClock, "utc_now", lambda _: now)
    config = {FIELD: LIMITS, **({WINDOW: POLICY} if window else {})}
    event_type = (StreamEventType.SESSION_TREE_BUDGET_WINDOW_CHANGED if window
                  else StreamEventType.SESSION_TREE_BUDGET_CHANGED)
    label = "budget today" if window else "budget"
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
        await _hello(reader, writer, [FEATURE, "child_run_control_v1", *([WINDOW_FEATURE] if window else [])])
        created = (await _request(reader, writer, 2, "new_session", config))[-1]["result"]
        loop = server.controllers.attached().runtime.loop
        sid = created["session"]["session_id"]
        child = None
        app = SimpleNamespace(
            loop=loop, _agent_navigation=SimpleNamespace(child_metadata=lambda: child),
            provider="codex", model="offline", _usage={}, _root_loop_state=lambda: "idle",
            _streaming=False, _spinner_active=False, _undo_candidate=None, _loop_state="streaming",
            viewed_child_approvals=(), pending_approvals=(),
        )
        assert f"{label} 0%" in format_status(**viewed_session_status(app)).plain
        external = (await _request(reader, writer, 8, "child_run_spawn", {
            "session_id": sid, "agent_type": "external-fixture", "task": "refused offline", "model": "gemini-4-neon-high",
        }))[-1]["error"]
        assert external == {
            "code": -32004, "message": "external harness child refused: session tree usage budget is configured",
            "data": {"code": "session_tree_budget_external_harness"},
        }
        params = {"session_id": sid, "agent_type": "general", "task": "offline budget test"}
        first = (await _request(reader, writer, 3, "child_run_spawn", params))[-1]["result"]["data"]["run_id"]
        warning = await _budget_event(reader, event_type.value)
        assert warning["session_id"] == sid
        assert warning["data"]["source_session_id"] == first
        event = StreamEvent(event_type, data=warning["data"])
        expected_warning = ("root budget 2026-12-17 warning: tokens reached 70% (8/10)" if window
                            else "root budget warning: tokens reached 80%")
        assert render_event(event).plain == expected_warning
        assert f"{label} 80%" in format_status(**viewed_session_status(app)).plain
        child = {"handle": first, "state": "waiting", "model": "offline"}
        segments = format_status(**viewed_session_status(app)).plain.split("  ")
        assert "waiting" in segments
        assert "parent: streaming" in segments
        assert f"root {label} 80%" in segments
        second = (await _request(reader, writer, 4, "child_run_spawn", params))[-1]["result"]["data"]["run_id"]
        if window:
            assert (await _budget_event(reader, event_type.value))["data"]["threshold_percent"] == 90
        exhausted = await _budget_event(reader, event_type.value)
        assert exhausted["data"]["transition"] == "exhausted"
        assert f"root {label} exhausted" in format_status(**viewed_session_status(app)).plain
        rendered = render_event(StreamEvent(event.type, data=exhausted["data"])).plain
        assert ("exhausted: tokens (10/10)" if window else second) in rendered
        assert render_event(StreamEvent(event.type, data={**event.data, "extra": True})) is None
        if window:
            # The root's child-completion notification turns are refused in this window; a turn
            # admitted after the day changes would charge the new window.
            await _root_settled(server.controllers.attached().control)
        baseline = (await _request(reader, writer, 30, "status", {}))[-1]["result"][WINDOW if window else FIELD]
        assert (BudgetWindowSnapshot if window else BudgetSnapshot).from_wire(baseline).exhausted == ("tokens",)
        if window:
            now = datetime(2026, 12, 18, tzinfo=UTC)
            await _request(reader, writer, 31, "status", {})
            history = (await _request(reader, writer, 32, "session_history", {"session_id": sid}))[-1]["result"]
            rows = [row for row in history["messages"] if row.get("event") == event_type.value]
            assert [row["data"]["transition"] for row in rows] == ["warning", "warning", "exhausted", "renewal"]
            assert rows[0]["data"] == warning["data"]
            assert render_event(StreamEvent(event_type, data=rows[-1]["data"])).plain == "root budget 2026-12-18 renewed"
            assert "root budget today 0%" in format_status(**viewed_session_status(app)).plain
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


@pytest.mark.parametrize("epoch,version,offered", [
    (17, "1.2", []), (17, "1.2", [FEATURE]), (17, "1.2", [WINDOW_FEATURE]),
    (17, "1.2", [FEATURE, WINDOW_FEATURE]), (17, "1.1", [FEATURE, WINDOW_FEATURE]),
    (16, "1.2", [FEATURE, WINDOW_FEATURE]),
])
async def test_window_request_and_negotiation_matrix(tmp_path, epoch, version, offered):
    advance(tmp_path, expected_epoch=0, target_epoch=epoch)
    server = _server(tmp_path)
    reader, writer = await _connect(server)
    try:
        hello = (await _request(reader, writer, 1, "hello", {"protocol_version": version, "features": offered}))[-1]
        supports_budget = FEATURE in offered
        supports_window = supports_budget and WINDOW_FEATURE in offered and epoch == 17 and version == "1.2"
        assert hello["result"]["capabilities"]["features"] == [
            *([FEATURE] if supports_budget else []), *([WINDOW_FEATURE] if supports_window else []),
        ]
        for limits, window in product((False, True), repeat=2):
            config = {**({FIELD: LIMITS} if limits else {}), **({WINDOW: POLICY} if window else {})}
            reply = (await _request(reader, writer, 2, "new_session", config))[-1]
            if (limits and not supports_budget) or (window and not (supports_window and limits)):
                assert reply["error"]["code"] == -32602
            else:
                assert (WINDOW in reply["result"]) == window
                assert (FIELD in reply["result"]) == (limits and not window)
    finally:
        writer.close()
        await writer.wait_closed()
        await server.close()


@pytest.mark.parametrize("preconfigured", [False, True], ids=["first-config", "exact-reattach"])
async def test_multi_resident_resume_preserves_window_policy(tmp_path, preconfigured):
    advance(tmp_path, expected_epoch=0, target_epoch=17)
    server = _server(tmp_path)
    reader, writer = await _connect(server)
    config = {FIELD: LIMITS, WINDOW: POLICY}
    try:
        features = ["multi_controller", "resume_attach", FEATURE, WINDOW_FEATURE]
        assert set(await _hello(reader, writer, features)) == set(features)
        assert server.controllers.controller_mode == "multi"
        created = (await _request(reader, writer, 2, "new_session", config if preconfigured else {}))[-1]["result"]
        sid = created["session"]["session_id"]
        resident = server.controllers.resident(sid)
        assert resident is not None
        assert (WINDOW in created) == preconfigured

        reply = (await _request(reader, writer, 3, "resume", {"session_id": sid, **config}))[-1]
        assert WINDOW in reply.get("result", {}), reply
        result = reply["result"]
        assert FIELD not in result
        snapshot = BudgetWindowSnapshot.from_wire(result[WINDOW])
        assert snapshot.root_session_id == sid
        assert snapshot.kind == "utc_day"
        assert server.controllers.resident(sid) is resident
        sidecar = tmp_path / "sessions" / sid / "session_tree_budget.json"
        assert json.loads(sidecar.read_text())["config"]["policy"] == POLICY
    finally:
        writer.close()
        await writer.wait_closed()
        await server.close()


async def test_attaching_to_a_window_never_converts_or_weakens_it(tmp_path):
    advance(tmp_path, expected_epoch=0, target_epoch=17)
    targets = {}
    for features in ([FEATURE, WINDOW_FEATURE], [FEATURE], []):
        server = _server(tmp_path)
        reader, writer = await _connect(server)

        async def call(method, params, reader=reader, writer=writer):
            return (await _request(reader, writer, 2, method, params))[-1]

        try:
            await _hello(reader, writer, features)
            if WINDOW_FEATURE in features:
                for name, config in (("unbudgeted", {}), ("cumulative", {FIELD: LIMITS})):
                    targets[name] = (await call("new_session", config))["result"]["session"]["session_id"]
                targets["window"] = targets["unbudgeted"]
                config = {FIELD: LIMITS, WINDOW: POLICY}
                sid = targets["window"]
                for candidate in (config, config, {}):
                    assert WINDOW in (await call("resume", {"session_id": sid, **candidate}))["result"]
                for target, candidate, policy in (
                    ("window", {FIELD: LIMITS}, POLICY),
                    ("window", {**config, WINDOW: {**POLICY, "warning_percents": [65]}}, POLICY),
                    ("window", {**config, FIELD: {**LIMITS, "token_limit": 20}}, POLICY),
                    ("cumulative", config, None),
                ):
                    error = (await call("resume", {"session_id": targets[target], **candidate}))["error"]
                    assert error["code"] == -32005
                    assert error["data"] == {"code": "session_tree_budget_window_conflict", FIELD: LIMITS, WINDOW: policy}
                owner = await server.controllers.attached().runtime.loop.prepare_session_tree_budget()
                for _ in range(LIMITS["provider_turn_limit"]):
                    await owner.admit_turn(BudgetSource(sid, "foreground"))
            else:
                sid = targets["window"]
                error = (await call("resume", {"session_id": sid, FIELD: LIMITS}))["error"]
                if FEATURE in features:
                    assert error["data"] == {"code": "session_tree_budget_conflict", **LIMITS}
                else:
                    assert error["code"] == -32602
            for method, params in (("resume", {"session_id": sid}), ("status", {})):
                projection = (await call(method, params))["result"]
                assert FIELD not in projection and (WINDOW in projection) == (WINDOW_FEATURE in features)
            history = (await call("session_history", {"session_id": sid}))["result"]["messages"]
            assert any(row.get("event") == "session_tree_budget_window_changed" for row in history) == (
                WINDOW_FEATURE in features
            )
            await call("send", {"text": "must be refused"})
            error = await _budget_event(reader, "error")
            assert error["error"]["code"] == "session_tree_budget_exhausted"
            assert FIELD not in error.get("data", {})
            assert (WINDOW in error.get("data", {})) == (WINDOW_FEATURE in features)
        finally:
            writer.close()
            await writer.wait_closed()
            await server.close()


async def test_foreground_turn_runs_while_memory_attempt_is_in_flight(tmp_path):
    advance(tmp_path, expected_epoch=0, target_epoch=16)
    backend = _Backend(_Attempt([_end()]))
    server = ZetaServer(home=tmp_path, port=0, provider="codex", backend_factory=lambda *_: (backend, "offline"))
    reader, writer = await _connect(server)
    try:
        await _hello(reader, writer, [FEATURE])
        sid = (await _request(reader, writer, 2, "new_session", {FIELD: LIMITS}))[-1]["result"]["session"]["session_id"]
        owner = await server.controllers.attached().runtime.loop.prepare_session_tree_budget()
        memory = await (await owner.admit_turn(BudgetSource(sid, "memory"))).admit_attempt()
        try:
            await _request(reader, writer, 3, "send", {"text": "foreground while memory runs"})
            params = {}
            while params.get("event") not in ("turn_end", "error"):
                params = (await await_or_fail(_read(reader), what="foreground turn terminal")).get("params", {})
            assert params["event"] == "turn_end", params.get("error")
            assert backend.opened and not backend.remaining
            assert (await owner.snapshot()).in_flight == 1
        finally:
            await memory.settle(None)
    finally:
        writer.close()
        await writer.wait_closed()
        await server.close()


RESIDENT_FEATURE = "resident_health_v1"
RESIDENT_LIMITS_WIRE = {
    "request_limit": 2**63 - 1,
    "token_limit": 5_000_000,
    "provider_turn_limit": 2**63 - 1,
}
RESIDENT_WINDOW_WIRE = {"kind": "utc_day", "warning_percents": [80], "assignment_limit": 200}
RESIDENT_V2_WINDOW_WIRE = {"kind": "utc_day", "warning_percents": [80]}


async def test_serve_resident_budget_negotiation_v2_upgrade_and_status_projection(tmp_path):
    advance(tmp_path, expected_epoch=0, target_epoch=23)
    server = _server(tmp_path)
    reader, writer = await _connect(server)
    try:
        # 1. Without resident_health_v1, assignment_limit is rejected (-32602), never ignored.
        assert await _hello(reader, writer, [FEATURE, WINDOW_FEATURE]) == [FEATURE, WINDOW_FEATURE]
        refused = (await _request(reader, writer, 2, "new_session", {
            FIELD: RESIDENT_LIMITS_WIRE, WINDOW: RESIDENT_WINDOW_WIRE,
        }))[-1]["error"]
        assert refused["code"] == -32602
        # Create a matching v2 root (without assignment_limit).
        created = (await _request(reader, writer, 3, "new_session", {
            FIELD: RESIDENT_LIMITS_WIRE, WINDOW: RESIDENT_V2_WINDOW_WIRE,
        }))[-1]["result"]
        sid = created["session"]["session_id"]
        assert "assignments" not in created[WINDOW]
        sidecar = tmp_path / "sessions" / sid / "session_tree_budget.json"
        assert json.loads(sidecar.read_bytes())["version"] == 2
    finally:
        writer.close()
        await writer.wait_closed()
        await server.close()

    # 2. With resident_health_v1, idle-root resume upgrades matching v2 -> v3 and projects assignments.
    server = _server(tmp_path)
    reader, writer = await _connect(server)
    try:
        features = await _hello(reader, writer, [FEATURE, WINDOW_FEATURE, RESIDENT_FEATURE, "idempotent_new_session_v1"])
        assert set(features) >= {FEATURE, WINDOW_FEATURE, RESIDENT_FEATURE}
        # Invalid assignment_limit or non-resident limits are rejected (-32602).
        for idx, bad_params in enumerate((
            {FIELD: RESIDENT_LIMITS_WIRE, WINDOW: {**RESIDENT_WINDOW_WIRE, "assignment_limit": 201}},
            {FIELD: RESIDENT_LIMITS_WIRE, WINDOW: {**RESIDENT_WINDOW_WIRE, "assignment_limit": None}},
            {FIELD: LIMITS, WINDOW: RESIDENT_WINDOW_WIRE},
            {FIELD: RESIDENT_LIMITS_WIRE, WINDOW: {"kind": "utc_day", "warning_percents": [70], "assignment_limit": 200}},
        ), 10):
            assert (await _request(reader, writer, idx, "new_session", bad_params))[-1]["error"]["code"] == -32602

        upgraded = (await _request(reader, writer, 20, "resume", {
            "session_id": sid, FIELD: RESIDENT_LIMITS_WIRE, WINDOW: RESIDENT_WINDOW_WIRE,
        }))[-1]["result"]
        assert json.loads(sidecar.read_bytes())["version"] == 3
        assert upgraded[WINDOW]["assignments"] == {
            "window_id": upgraded[WINDOW]["window_id"],
            "starts_at": upgraded[WINDOW]["starts_at"],
            "ends_at": upgraded[WINDOW]["ends_at"],
            "limit": 200,
            "used": 0,
            "remaining": 200,
            "reconciling": 0,
        }
        assert BudgetWindowSnapshot.from_wire(upgraded[WINDOW]).assignments is not None

        # Admit an assignment through the root owner and verify status + /resident-budget match.
        owner = await server.controllers.attached().runtime.loop.prepare_session_tree_budget()
        await owner.admit_assignments(["a" * 32])
        status = (await _request(reader, writer, 21, "status", {}))[-1]["result"]
        assert status[WINDOW]["assignments"]["used"] == 1
        assert status[WINDOW]["assignments"]["remaining"] == 199
        assert status[WINDOW]["assignments"]["reconciling"] == 1
        slash_read = (await _request(reader, writer, 22, "slash_run", {
            "session_id": sid, "text": "/resident-budget",
        }))[-1]["result"]
        assert slash_read["kind"] == "output"
        assert "assignments: 1/200 (remaining 199)" in slash_read["text"]
        assert "reconciling: 1" in slash_read["text"]

        # Conflicting resume without assignment_limit returns window conflict with assignment_limit=200.
        conflict = (await _request(reader, writer, 23, "resume", {
            "session_id": sid, FIELD: RESIDENT_LIMITS_WIRE, WINDOW: RESIDENT_V2_WINDOW_WIRE,
        }))[-1]["error"]
        assert conflict["code"] == -32005
        assert conflict["data"] == {
            "code": "session_tree_budget_window_conflict",
            FIELD: RESIDENT_LIMITS_WIRE,
            WINDOW: RESIDENT_WINDOW_WIRE,
        }

        # Create a fresh unbudgeted root and enable via slash_run /resident-budget enable.
        fresh = (await _request(reader, writer, 24, "new_session", {}))[-1]["result"]
        fresh_sid = fresh["session"]["session_id"]
        assert WINDOW not in fresh
        enabled = (await _request(reader, writer, 25, "slash_run", {
            "session_id": fresh_sid, "text": "/resident-budget enable",
        }))[-1]["result"]
        assert enabled["kind"] == "output"
        assert "resident budget: enabled" in enabled["text"]
        assert "assignments: 0/200 (remaining 200)" in enabled["text"]
        assert json.loads((tmp_path / "sessions" / fresh_sid / "session_tree_budget.json").read_bytes())["version"] == 3
        fresh_status = (await _request(reader, writer, 26, "status", {}))[-1]["result"]
        assert fresh_status[WINDOW]["assignments"]["limit"] == 200
    finally:
        writer.close()
        await writer.wait_closed()
        await server.close()

    # 3. A client without resident_health_v1 can attach to a v3 root and sees v2 shape without assignments.
    server = _server(tmp_path)
    reader, writer = await _connect(server)
    try:
        assert await _hello(reader, writer, [FEATURE, WINDOW_FEATURE]) == [FEATURE, WINDOW_FEATURE]
        resumed = (await _request(reader, writer, 2, "resume", {"session_id": sid}))[-1]["result"]
        assert WINDOW in resumed and "assignments" not in resumed[WINDOW]
        status = (await _request(reader, writer, 3, "status", {}))[-1]["result"]
        assert WINDOW in status and "assignments" not in status[WINDOW]
        slash_refused = (await _request(reader, writer, 4, "slash_run", {
            "session_id": sid, "text": "/resident-budget",
        }))[-1]
        assert slash_refused["result"] == {"kind": "client_only", "name": "resident-budget"}
    finally:
        writer.close()
        await writer.wait_closed()
        await server.close()


@pytest.mark.parametrize(("epoch", "version", "expect_negotiated"), [
    (21, "1.2", False),
    (22, "1.1", False),
    (22, "1.2", True),
])
async def test_serve_resident_health_feature_epoch_and_protocol_gating(tmp_path, epoch, version, expect_negotiated):
    advance(tmp_path, expected_epoch=0, target_epoch=epoch)
    server = _server(tmp_path)
    reader, writer = await _connect(server)
    try:
        hello = (await _request(reader, writer, 1, "hello", {
            "protocol_version": version,
            "features": [FEATURE, WINDOW_FEATURE, RESIDENT_FEATURE],
        }))[-1]["result"]
        echoed = hello["capabilities"]["features"]
        assert (RESIDENT_FEATURE in echoed) is expect_negotiated
        if not expect_negotiated:
            err = (await _request(reader, writer, 2, "new_session", {
                FIELD: RESIDENT_LIMITS_WIRE, WINDOW: RESIDENT_WINDOW_WIRE,
            }))[-1]["error"]
            assert err["code"] == -32602
    finally:
        writer.close()
        await writer.wait_closed()
        await server.close()


async def test_serve_resident_budget_operation_id_retry_and_conflict(tmp_path):
    """new_session with operation_id carries assignment_limit for idempotent retry and conflict detection."""
    advance(tmp_path, expected_epoch=0, target_epoch=23)
    op_resident = "op-resident-idempotent-1"
    op_v2 = "op-v2-idempotent-2"
    resident_params = {
        "operation_id": op_resident,
        FIELD: RESIDENT_LIMITS_WIRE,
        WINDOW: RESIDENT_WINDOW_WIRE,
    }
    v2_same_op_params = {
        "operation_id": op_resident,
        FIELD: RESIDENT_LIMITS_WIRE,
        WINDOW: RESIDENT_V2_WINDOW_WIRE,
    }

    # 1. Without resident_health_v1, operation_id + assignment_limit is rejected (-32602).
    server = _server(tmp_path)
    reader, writer = await _connect(server)
    try:
        features = await _hello(reader, writer, [FEATURE, WINDOW_FEATURE, "idempotent_new_session_v1"])
        assert RESIDENT_FEATURE not in features
        err = (await _request(reader, writer, 2, "new_session", resident_params))[-1]["error"]
        assert err["code"] == -32602
    finally:
        writer.close()
        await writer.wait_closed()
        await server.close()

    # 2. With resident_health_v1, create + exact retry is idempotent, changed assignment_limit conflicts.
    server = _server(tmp_path)
    reader, writer = await _connect(server)
    try:
        features = await _hello(
            reader, writer,
            [FEATURE, WINDOW_FEATURE, RESIDENT_FEATURE, "idempotent_new_session_v1", "session_tree_budget_set_v1"],
        )
        assert set(features) >= {
            FEATURE, WINDOW_FEATURE, RESIDENT_FEATURE, "idempotent_new_session_v1", "session_tree_budget_set_v1",
        }

        # Invalid assignment_limit with operation_id fails with -32602 before creating any session.
        for idx, bad_limit in enumerate((201, None), 2):
            bad = (await _request(reader, writer, idx, "new_session", {
                "operation_id": f"op-bad-{idx}",
                FIELD: RESIDENT_LIMITS_WIRE,
                WINDOW: {**RESIDENT_WINDOW_WIRE, "assignment_limit": bad_limit},
            }))[-1]["error"]
            assert bad["code"] == -32602

        created = (await _request(reader, writer, 10, "new_session", resident_params))[-1]["result"]
        assert created["duplicate"] is False
        sid = created["session"]["session_id"]
        assert created[WINDOW]["assignments"]["limit"] == 200
        assert created[WINDOW]["assignments"]["used"] == 0
        sidecar = tmp_path / "sessions" / sid / "session_tree_budget.json"
        assert json.loads(sidecar.read_bytes())["version"] == 3
        resident_bytes = sidecar.read_bytes()

        # A resident root refuses session_tree_budget_set and keeps its ledger and receipts unchanged.
        set_err = (await _request(reader, writer, 9, "session_tree_budget_set", {
            "session_id": sid, "operation_id": "op-set-resident", "budget": None,
        }))[-1]["error"]
        assert set_err["code"] == -32005 and set_err["data"]["code"] == "session_tree_budget_conflict"
        assert sidecar.read_bytes() == resident_bytes
        assert not (sidecar.parent / budget_module.OPERATIONS_DIR).exists()

        # Exact retry on the same server returns duplicate=True and the same session + assignments.
        retry = (await _request(reader, writer, 11, "new_session", resident_params))[-1]["result"]
        assert retry["duplicate"] is True
        assert retry["session"]["session_id"] == sid
        assert retry[WINDOW]["assignments"]["limit"] == 200

        # Changed request (same operation_id, assignment_limit omitted) conflicts with -32005.
        conflict = (await _request(reader, writer, 12, "new_session", v2_same_op_params))[-1]["error"]
        assert conflict["code"] == -32005
        assert conflict["data"] == {"code": "new_session_operation_conflict"}

        # Reverse: v2 operation_id without assignment_limit conflicts if retried with assignment_limit=200.
        v2_created = (await _request(reader, writer, 13, "new_session", {
            "operation_id": op_v2,
            FIELD: RESIDENT_LIMITS_WIRE,
            WINDOW: RESIDENT_V2_WINDOW_WIRE,
        }))[-1]["result"]
        assert v2_created["duplicate"] is False
        v2_sid = v2_created["session"]["session_id"]
        assert "assignments" not in v2_created[WINDOW]
        assert json.loads((tmp_path / "sessions" / v2_sid / "session_tree_budget.json").read_bytes())["version"] == 2

        v2_conflict = (await _request(reader, writer, 14, "new_session", {
            "operation_id": op_v2,
            FIELD: RESIDENT_LIMITS_WIRE,
            WINDOW: RESIDENT_WINDOW_WIRE,
        }))[-1]["error"]
        assert v2_conflict["code"] == -32005
        assert v2_conflict["data"] == {"code": "new_session_operation_conflict"}
    finally:
        writer.close()
        await writer.wait_closed()
        await server.close()

    # 3. Exact retry after server restart still recovers the v3 resident session idempotently.
    server = _server(tmp_path)
    reader, writer = await _connect(server)
    try:
        await _hello(reader, writer, [FEATURE, WINDOW_FEATURE, RESIDENT_FEATURE, "idempotent_new_session_v1"])
        restarted = (await _request(reader, writer, 2, "new_session", resident_params))[-1]["result"]
        assert restarted["duplicate"] is True
        assert restarted["session"]["session_id"] == sid
        assert restarted[WINDOW]["assignments"]["limit"] == 200
        # Conflict still detected after restart.
        conflict_after_restart = (await _request(reader, writer, 3, "new_session", v2_same_op_params))[-1]["error"]
        assert conflict_after_restart["code"] == -32005
        assert conflict_after_restart["data"] == {"code": "new_session_operation_conflict"}
    finally:
        writer.close()
        await writer.wait_closed()
        await server.close()


async def test_config_changed_event_shows_no_assignment_ceiling_only_to_ceiling_clients(tmp_path):
    advance(tmp_path, expected_epoch=0, target_epoch=26)
    server = _server(tmp_path)
    owner_r, owner_w = await _connect(server)
    old_r = old_w = None
    try:
        await _hello(owner_r, owner_w, [
            FEATURE, WINDOW_FEATURE, "session_tree_budget_set_v1", RESIDENT_FEATURE, "resident_budget_ceiling_v1",
        ])
        created = (await _request(owner_r, owner_w, 2, "new_session", {
            FIELD: RESIDENT_LIMITS_WIRE, WINDOW: RESIDENT_WINDOW_WIRE,
        }))[-1]["result"]
        sid = created["session"]["session_id"]

        old_r, old_w = await open_serve_tcp(server)
        await _request(old_r, old_w, 1, "hello", {"protocol_version": "1.2", "role": "observer", "features": [
            "serve_observers", "session_replay_seq", FEATURE, WINDOW_FEATURE, "session_tree_budget_set_v1",
            RESIDENT_FEATURE,
        ]})
        await _request(old_r, old_w, 2, "session_history_and_subscribe", {"session_id": sid})

        frames = await _request(owner_r, owner_w, 3, "session_tree_budget_set", {
            "session_id": sid, "operation_id": "op-no-ceiling",
            "budget": {"limits": RESIDENT_LIMITS_WIRE, "window": {**RESIDENT_WINDOW_WIRE, "assignment_limit": None}},
        })
        assert frames[-1]["result"][WINDOW]["assignments"]["limit"] is None
        sent = [f["params"] for f in frames[:-1]
                if f.get("method") == "event" and f["params"].get("event") == "session_tree_budget_config_changed"]
        ev_owner = sent[0] if sent else await _budget_event(owner_r, "session_tree_budget_config_changed")
        assert ev_owner["data"][WINDOW]["assignments"]["limit"] is None, ev_owner["data"][WINDOW]
        assert ev_owner["data"][WINDOW]["assignments"]["remaining"] is None
        ev_old = await _budget_event(old_r, "session_tree_budget_config_changed")
        assert WINDOW in ev_old["data"] and "assignments" not in ev_old["data"][WINDOW]
        assert ev_old["data"]["change_id"] == ev_owner["data"]["change_id"]
    finally:
        for writer in (owner_w, old_w):
            if writer is not None:
                writer.close()
                await writer.wait_closed()
        await server.close()


@pytest.mark.parametrize("mode", ["cumulative", "utc-day", "resident-finite"])
async def test_exhausted_finite_foreground_send_explains_refusal_in_serve_live_and_history(
    tmp_path, monkeypatch, mode,
):
    from zeta.storage_format import writer_epoch

    advance(tmp_path, expected_epoch=0, target_epoch=writer_epoch())
    now = datetime(2026, 12, 18, 12, tzinfo=UTC)
    monkeypatch.setattr(budget_module._SystemUtcClock, "utc_now", lambda _: now)
    backend = _Backend()
    server = ZetaServer(home=tmp_path, port=0, provider="codex", backend_factory=lambda *_: (backend, "offline"))
    reader, writer = await _connect(server)
    try:
        features = [FEATURE]
        if mode != "cumulative":
            features.append(WINDOW_FEATURE)
        if mode == "resident-finite":
            features.append(RESIDENT_FEATURE)
        await _hello(reader, writer, features)
        if mode == "cumulative":
            config = {FIELD: LIMITS}
        elif mode == "utc-day":
            config = {FIELD: LIMITS, WINDOW: POLICY}
        else:
            config = {FIELD: RESIDENT_LIMITS_WIRE, WINDOW: RESIDENT_WINDOW_WIRE}
        sid = (await _request(reader, writer, 2, "new_session", config))[-1]["result"]["session"]["session_id"]
        owner = await server.controllers.attached().runtime.loop.prepare_session_tree_budget()
        turn = await owner.admit_turn(BudgetSource(sid, "foreground"))
        attempt = await turn.admit_attempt()
        tokens = 5_000_000 if mode == "resident-finite" else 10
        await attempt.settle({"input_tokens": tokens, "output_tokens": 0})
        await turn.retire()

        await _request(reader, writer, 3, "send", {"text": "blocked foreground send"})
        failure = await _budget_event(reader, "error")
        assert backend.dispatched == 0 and not backend.opened
        assert failure["error"]["code"] == "session_tree_budget_exhausted"
        message = failure["error"]["message"]
        assert message.startswith("session tree usage budget exhausted")
        assert "/status" in message
        if mode == "cumulative":
            assert "tokens 10/10" in message
            assert failure["data"][FIELD]["exhausted"] == ["tokens"]
        else:
            assert "2026-12-19T00:00:00Z" in message
            expected_tokens = "tokens 5,000,000/5,000,000" if mode == "resident-finite" else "tokens 10/10"
            assert expected_tokens in message
            assert failure["data"][WINDOW]["exhausted"] == ["tokens"]

        history = (await _request(reader, writer, 4, "session_history", {"session_id": sid}))[-1]["result"]["messages"]
        failed_rows = [row for row in history if row.get("failed_turn") is not None]
        assert failed_rows
        failed = failed_rows[-1]["failed_turn"]
        assert failed["code"] == "session_tree_budget_exhausted"
        assert failed["provider_error"] is False
        assert "/status" in failed["message"]
    finally:
        writer.close()
        await writer.wait_closed()
        await server.close()

"""Conditional foreground abort: stop only the turn a named delivery started."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import Any

import pytest

from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.notification_fixtures import seed_completion
from tests.support.owned import await_or_fail
from tests.support.replay_transport import connect_replay, negotiate, replay_server
from tests.support.serve_close import close_serve
from tests.test_server_in_flight_replay import HOLD, GatedBackend
from zeta.protocol.types import TextContent

FEATURES = ("delivery_id", "abort_expected_delivery", "abort_scope")


@asynccontextmanager
async def serve(home, backend, features=FEATURES):
    server = replay_server(home, "unix", lambda *args: (backend, "offline"))
    client = await connect_replay(server, "unix")
    try:
        hello = await negotiate(client, extra=features)
        created = await client.request(2, "new_session", {})
        sid = created["result"]["session"]["session_id"]
        yield server, client, hello["result"]["capabilities"]["features"], sid
    finally:
        for gate in getattr(backend, "gates", ()):
            gate.set()
        await close_serve(server, client.writer)


def _aborted_events(client) -> list[dict[str, Any]]:
    return [
        frame for frame in client.wire_received
        if frame.get("params", {}).get("event") == "turn_aborted"
    ]


async def _turn_finished(server) -> None:
    task = server.controllers.attached().control._turn_task
    if task is not None:
        await await_or_fail(asyncio.gather(task, return_exceptions=True), what="turn task ends")


@pytest.mark.asyncio
async def test_expected_delivery_id_is_feature_gated_and_validated(tmp_path) -> None:
    backend = FakeBackend([])
    async with serve(tmp_path / "gated", backend, ("abort_expected_delivery",)) as (_, client, features, _):
        assert "abort_expected_delivery" not in features, "the feature requires delivery_id"
        error = (await client.request(3, "abort", {"expected_delivery_id": "a"}))["error"]
        assert error["code"] == -32602
        assert "abort_expected_delivery" in error["message"]

    async with serve(tmp_path / "open", backend) as (_, client, features, _):
        assert "abort_expected_delivery" in features
        for request_id, value in enumerate((1, None, "", "x" * 129, "bad id", "-lead"), start=3):
            error = (await client.request(request_id, "abort", {"expected_delivery_id": value}))["error"]
            assert error["code"] == -32602, value
            assert "expected_delivery_id" in error["message"]


@pytest.mark.asyncio
async def test_matching_abort_stops_the_turn_its_delivery_started(tmp_path) -> None:
    backend = GatedBackend([([HOLD], [])])
    async with serve(tmp_path, backend) as (_, client, _, _):
        assert (await client.request(3, "send", {"text": "a", "delivery_id": "A"}))["result"]["accepted"]
        await await_or_fail(backend.held[0].wait(), what="turn A reaches the provider")
        result = await client.request(4, "abort", {"scope": "foreground", "expected_delivery_id": "A"})
        assert result["result"] == {"aborted": True}
        assert len(_aborted_events(client)) == 1


@pytest.mark.asyncio
async def test_abort_for_a_finished_delivery_skips_a_scheduled_notification_wake(tmp_path) -> None:
    backend = GatedBackend([([], [TextContent("a done")]), ([HOLD], [TextContent("wake done")])])
    async with serve(tmp_path, backend) as (server, client, _, sid):
        assert (await client.request(3, "send", {"text": "a", "delivery_id": "A"}))["result"]["accepted"]
        await _turn_finished(server)
        control = server.controllers.attached().control
        seed_completion(control.runtime.opened.store, "child-1",
            child_session_path="/tmp/child-1", description="child", status="completed", text="child done")
        control._schedule_background_wake(sid)
        wake = control._turn_task
        assert wake is not None and not wake.done(), "the wake is the current turn from scheduling"

        result = await client.request(4, "abort", {"scope": "foreground", "expected_delivery_id": "A"})
        assert result["result"] == {"aborted": False, "skipped": "other_turn"}

        backend.gates[0].set()
        await await_or_fail(asyncio.gather(wake, return_exceptions=True), what="wake turn ends")
        assert not wake.cancelled()
        await _turn_finished(server)
        assert backend.calls == 2, "a skipped abort schedules no follow-up wake"
        assert _aborted_events(client) == []


@pytest.mark.asyncio
async def test_abort_for_a_released_turn_reports_no_turn(tmp_path) -> None:
    backend = FakeBackend([ScriptedTurn([TextContent("a done")])])
    async with serve(tmp_path, backend) as (server, client, _, _):
        assert (await client.request(3, "send", {"text": "a", "delivery_id": "A"}))["result"]["accepted"]
        await _turn_finished(server)
        result = await client.request(4, "abort", {"expected_delivery_id": "A"})
        assert result["result"] == {"aborted": False, "skipped": "no_turn"}
        assert _aborted_events(client) == []


@pytest.mark.asyncio
async def test_abort_ahead_of_a_committing_send_does_not_stop_its_turn(tmp_path) -> None:
    backend = FakeBackend([ScriptedTurn([TextContent("b done")])])
    async with serve(tmp_path, backend) as (server, client, _, _):
        store = server.controllers.attached().runtime.opened.store
        entered, release = asyncio.Event(), asyncio.Event()
        original_append = store.append_client_delivery_async

        async def hold_commit(*args: Any, **kwargs: Any) -> Any:
            entered.set()
            await await_or_fail(release.wait(), what="release the send commit")
            return await original_append(*args, **kwargs)

        # test-contract: seam hold the send's durable commit so abort runs before its turn starts.
        store.append_client_delivery_async = hold_commit
        try:
            await client.send(3, "send", {"text": "b", "delivery_id": "B"})
            await await_or_fail(entered.wait(), what="send B is committing")
            result = await client.request(4, "abort", {"scope": "foreground", "expected_delivery_id": "B"})
            assert result["result"] == {"aborted": False, "skipped": "no_turn"}
        finally:
            release.set()
        assert (await client.response(3))["result"]["accepted"]
        await client.event("agent_end")
        assert backend.calls and _aborted_events(client) == []


@pytest.mark.asyncio
async def test_steering_continuation_turn_is_owned_by_its_queued_steers(tmp_path) -> None:
    backend = GatedBackend([([HOLD], [TextContent("s done")]), ([HOLD], [])])
    async with serve(tmp_path, backend) as (_, client, _, _):
        assert (await client.request(3, "send", {"text": "s", "delivery_id": "S"}))["result"]["accepted"]
        await await_or_fail(backend.held[0].wait(), what="turn S reaches the provider")
        for request_id, delivery_id in ((4, "X"), (5, "Y")):
            steered = await client.request(request_id, "steer", {"text": delivery_id, "delivery_id": delivery_id})
            assert steered["result"] == {"accepted": True}
        backend.gates[0].set()
        await await_or_fail(backend.held[1].wait(), what="continuation turn reaches the provider")

        skipped = await client.request(6, "abort", {"scope": "foreground", "expected_delivery_id": "S"})
        assert skipped["result"] == {"aborted": False, "skipped": "other_turn"}
        assert _aborted_events(client) == []
        result = await client.request(7, "abort", {"scope": "foreground", "expected_delivery_id": "Y"})
        assert result["result"] == {"aborted": True}
        assert len(_aborted_events(client)) == 1

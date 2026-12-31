from __future__ import annotations

import asyncio
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.support.owned import await_or_fail, hang_guard
from tests.test_server_in_flight_replay import GatedBackend, _server
from tests.test_server_session_park import FEATURES, _open
from tests.test_upgrade_lifecycle import (  # noqa: F401 - shared fixture
    Check,
    upgrade_home,
)
from zeta.storage_format import open_writer
from zeta.upgrade import _waiter, hooks, host
from zeta.upgrade import lifecycle as life

pytestmark = pytest.mark.platform


@pytest.fixture(autouse=True)
def fresh_host(monkeypatch):
    # test-contract: seam one process-wide host slot; each test is a fresh process.
    monkeypatch.setattr(host, "_finished", None)
    parked = []

    def capture_exec(**kwargs):
        parked.append(kwargs)
        raise SystemExit(0)

    # test-contract: seam intercept only the final destructive process replacement.
    monkeypatch.setattr(_waiter, "exec_waiter", capture_exec)
    try:
        yield parked
    finally:
        hooks.reopen_admission()


def park(command):
    with pytest.raises(SystemExit) as parked:
        host.park_finished(command=command)
    assert parked.value.code == 0


@pytest.mark.asyncio
async def test_closed_gate_refuses_input_and_holds_new_work_until_reopen():
    assert hooks.tui_input_admission(None)
    hooks.close_admission()
    assert not hooks.tui_input_admission(None)
    await hooks.serve_request_admission(None, settles=True)
    request = asyncio.create_task(hooks.serve_request_admission(None, settles=False))
    turn = asyncio.create_task(hooks.runtime_admission(None, notification_turn=True))
    try:
        for _ in range(3):
            await asyncio.sleep(0)
        assert hooks.admission_held() == 2 and not request.done() and not turn.done()
        hooks.reopen_admission()
        await await_or_fail(asyncio.gather(request, turn), what="held admission after reopen")
        assert hooks.admission_held() == 0 and hooks.tui_input_admission(None)
    finally:
        request.cancel()
        turn.cancel()


class Controller:
    def __init__(self, app):
        self.visible = app
        self.restart_has_running_work = False
        self.pending_approvals = ()
        self.restarts = 0

    def request_restart(self):
        self.restarts += 1


class App:
    """The TUI state the fence reads; each busy case sets one field."""

    def __init__(self, session_id):
        self.loop = SimpleNamespace(
            store=SimpleNamespace(session_id=session_id), notification_turn_state="idle",
            tool_registry=SimpleNamespace(background_tasks=SimpleNamespace(exit_delivery_pending=False)),
        )
        self._fork_controller = Controller(self)
        self.composer_empty = True
        self._pending_attachments = []
        self._startup_replay_active = False
        self._startup_submissions = []
        self.ephemeral_root = None
        self._submissions = SimpleNamespace(quiet=True)


BUSY = {
    "running-child": lambda app: setattr(app._fork_controller, "restart_has_running_work", True),
    "approval": lambda app: setattr(app._fork_controller, "pending_approvals", ("approval",)),
    "draft": lambda app: setattr(app, "composer_empty", False),
    "attachment": lambda app: app._pending_attachments.append("image.png"),
    "queued-wake": lambda app: setattr(app, "_submissions", SimpleNamespace(quiet=False)),
    "notification-turn": lambda app: setattr(app.loop, "notification_turn_state", "running"),
    "fork-open": lambda app: setattr(app._fork_controller, "visible", object()),
    "held-turn": lambda app: None,
}


@pytest.mark.asyncio
@pytest.mark.parametrize("case", [*BUSY, "lead-declined", "idle", "parked-lead"])
async def test_tui_drain_closes_and_parks_only_a_quiet_root(upgrade_home, fresh_host, case):  # noqa: F811
    from zeta.tui.runtime.upgrade_host import drain_tui

    fixture = upgrade_home()
    app = App(fixture.root.session_id)
    BUSY.get(case, lambda app: None)(app)
    held = None
    if case == "held-turn":
        # A wake that reached the runtime after the fence closed is unsettled work.
        hooks.close_admission()
        held = asyncio.create_task(hooks.runtime_admission(None, notification_turn=True))
        await asyncio.sleep(0)
    check = Check(case != "lead-declined")
    quick = case in BUSY
    # A live TUI host already holds its writer lease; the drain pins that lease.
    writer = await asyncio.to_thread(open_writer, fixture.home)
    try:
        finished = await drain_tui(
            app, home=fixture.home, attempt=fixture.attempt,
            drain_deadline=time.monotonic() + (0.05 if quick else hang_guard(10)),
            park_deadline=time.monotonic() + hang_guard(10), recoverable=check,
            parked_leads={fixture.root.session_id} if case in {"parked-lead", "lead-declined"} else (),
        )
        if case not in {"idle", "parked-lead"}:
            assert not finished and app._fork_controller.restarts == 0
            assert hooks.tui_input_admission(app) and not fixture.terminal.parent.exists()
            return
        assert finished and app._fork_controller.restarts == 1
        assert not hooks.tui_input_admission(app)  # stays closed through the ordinary close
        assert check.calls == ([] if case == "idle" else [check.calls[0]])
        (record,) = fixture.terminal.parent.glob("*.finish.json")
        assert ('"parked_recoverable"' in record.read_text()) == (case == "parked-lead")
        command = ("/installed/zeta", "--resume", fixture.root.session_id)
        park(command)
        assert [item["command"] for item in fresh_host] == [command]
    finally:
        writer.close()
        if held is not None:
            hooks.reopen_admission()
            await await_or_fail(held, what="held turn after reopen")
        if host._finished is not None:
            host._finished[0]._pin.close()


def test_ordinary_close_does_not_park(fresh_host):
    host.park_finished(command=("/installed/zeta",))
    assert fresh_host == []


@pytest.mark.asyncio
async def test_reopen_names_a_root_whose_activation_fails(upgrade_home):  # noqa: F811
    from zeta.upgrade.reopen import reopen_roots

    fixture = upgrade_home("serve")
    proof = await fixture.prove(life.RootDrain(fixture.root, True, True, True, ()))
    life.publish_finish(home=fixture.home, proof=proof)
    fixture.park()
    fixture.publish("aborted")
    fixture.launch(fixture.old, fixture.handoff)

    async def activate(claim):
        raise OSError("disk went away")

    with pytest.raises(life.RecoveryRequired, match=f"session {fixture.root.session_id}"):
        await reopen_roots(home=fixture.home, surface="serve", activate=activate)
    assert [claim.root for claim in fixture.pending()] == [fixture.root]


@pytest.mark.asyncio
async def test_serve_drain_holds_new_work_then_closes_and_parks(tmp_path, monkeypatch, fresh_host):
    from zeta.server.upgrade_host import drain_serve

    home = tmp_path.resolve() / "home"
    home.mkdir(mode=0o700)
    build = life.Build("1" * 40, "/old/src/zeta/__init__.py", "/old/bin/python")
    # test-contract: seam inject pinned launch evidence; real provenance has a subprocess test.
    monkeypatch.setattr(life, "_launch", life._Launch(build, life.process_identity()))
    server = _server(home, GatedBackend([]))
    clients = []
    pending = None
    try:
        clients.append(first := await _open(server, FEATURES))
        session_id = await first.new()
        with life._receipt.home_dir(home) as (fd, identity):
            epoch = life._receipt.epoch(fd)
        attempt = life.Attempt("a" * 32, identity, build, replace(build, sha="2" * 40), epoch, epoch + 1)

        hooks.close_admission()
        pending = asyncio.create_task(first.frames("new_session", {"provider": "codex", "model": "gpt-5.6-sol"}))
        async with asyncio.timeout(hang_guard(10)):
            while hooks.admission_held() == 0:
                await asyncio.sleep(0)
        assert not await drain_serve(server, attempt=attempt, drain_deadline=time.monotonic() + 0.05,
                                     park_deadline=time.monotonic() + hang_guard(10))
        assert not server.stop_requested.is_set() and not (home / "run" / "upgrade").exists()
        second_id = (await await_or_fail(pending, what="held new_session after reopen"))[-1]["result"]
        second_id = second_id["session"]["session_id"]

        assert await drain_serve(server, attempt=attempt, drain_deadline=time.monotonic() + hang_guard(10),
                                 park_deadline=time.monotonic() + hang_guard(10))
        assert server.stop_requested.is_set()
        proof = host._finished[0].proof
        assert {item.root.session_id for item in proof.roots} <= {session_id, second_id}
        assert second_id in {item.root.session_id for item in proof.roots}
        await server.close()
        park(("/installed/zeta", "serve"))
        assert [item["command"] for item in fresh_host] == [("/installed/zeta", "serve")]
    finally:
        if pending is not None:
            pending.cancel()
        for client in clients:
            client.writer.close()
        await server.close()
        if host._finished is not None:
            host._finished[0]._pin.close()

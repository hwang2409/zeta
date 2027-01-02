from __future__ import annotations

import asyncio
import json
import time
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

from tests.support.owned import await_or_fail, close_owned_app, hang_guard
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
async def test_relaunch_gate_refuses_input_and_holds_new_work_until_reopen():
    assert hooks.tui_input_admission(None, settles=False)
    hooks._close_for_reopen()  # as a relaunch does until its proven roots are back
    assert not hooks.tui_input_admission(None, settles=False)
    assert not hooks.tui_input_admission(None, settles=True), "only a drain lets a read pass"
    await hooks.serve_request_admission(None, settles=True)
    request = asyncio.create_task(hooks.serve_request_admission(None, settles=False))
    turn = asyncio.create_task(hooks.runtime_admission(None, notification_turn=True))
    try:
        for _ in range(3):
            await asyncio.sleep(0)
        assert hooks.admission_held() == 2 and not request.done() and not turn.done()
        hooks.reopen_admission()
        await await_or_fail(asyncio.gather(request, turn), what="held admission after reopen")
        assert hooks.admission_held() == 0 and hooks.tui_input_admission(None, settles=False)
    finally:
        request.cancel()
        turn.cancel()


@pytest.mark.asyncio
@pytest.mark.parametrize(("arrival", "reason"), [("input", "new input arrived"), ("request", "a client request arrived")])
async def test_new_work_during_a_drain_declines_it_and_runs(arrival, reason):
    hooks.close_admission()  # as a drain does
    await hooks.serve_request_admission(None, settles=True)  # a settlement does not decline it
    assert hooks.admission_closed()
    if arrival == "input":
        assert hooks.tui_input_admission(None, settles=False)
    else:
        await await_or_fail(hooks.serve_request_admission(None, settles=False), what="request during a drain")
    assert hooks.drain_declined() == reason and not hooks.admission_closed() and hooks.admission_held() == 0


@pytest.mark.asyncio
async def test_an_admitted_turn_during_a_drain_passes_without_declining():
    hooks.close_admission()  # as a drain does
    # A child turn or a turn admitted before the fence: it runs, and the drain keeps waiting.
    await await_or_fail(hooks.runtime_admission(None, notification_turn=True), what="turn during a drain")
    assert hooks.drain_declined() is None and hooks.admission_closed() and hooks.admission_held() == 0


class Controller:
    def __init__(self, app):
        self.visible = app
        self.pending_approvals = ()
        self.restarts = 0

    def request_restart(self):
        self.restarts += 1


class App:
    """The TUI state the fence reads; each busy case sets one field."""

    def __init__(self, session_id):
        self.loop = SimpleNamespace(
            store=SimpleNamespace(session_id=session_id), notification_turn_state="idle",
            tool_registry=SimpleNamespace(background_tasks=SimpleNamespace(exit_delivery_pending=False, running_count=0)),
            idle_compaction=SimpleNamespace(_task=None), memory_reconciler=None,
            _background_owner=SimpleNamespace(running_children=()), _background_child_cancellers={},
        )
        self.active = False
        self._fork_controller = Controller(self)
        self.composer_empty = True
        self._pending_attachments = []
        self._startup_replay_active = False
        self._startup_submissions = []
        self.ephemeral_root = None
        self._submissions = SimpleNamespace(quiet=True)
        self._retention_owner = None


def live_task():
    # An owner's task that has not joined: waiting or writing, it is not proven idle.
    return asyncio.get_running_loop().create_future()


def approval(app):
    call = SimpleNamespace(name="bash", arguments={"command": "rm -rf secret-path"})
    app._fork_controller.pending_approvals = (SimpleNamespace(request=SimpleNamespace(tool_call=call)),)


def child(app):
    # A description is model text: bounded, with no `;` (reports split hosts on it) and no quote.
    app.loop._background_owner.running_children = (("c" * 32, 'fix; the "bug" ' + "x" * 60),)


# Each busy case: the reasons the drain names for it (`{root}` is the root's short id), and whether
# they are all hard (they do not end by themselves soon, so the host gives up after a grace).
BUSY = {
    "running-turn": (lambda app: setattr(app, "active", True), ("{root} turn running",), True),
    "running-child": (child, ("child cccccccc \"fix the 'bug' xxxxxxxxxxxxxxxxxxxxxxx...\" running",), False),
    "running-task": (lambda app: setattr(app.loop.tool_registry.background_tasks, "running_count", 2),
                     ("background task running (2)",), False),
    "exit-delivery": (lambda app: setattr(app.loop.tool_registry.background_tasks, "exit_delivery_pending", True),
                      ("task exit being delivered",), False),
    "approval": (approval, ("{root} approval pending: bash",), True),
    "draft": (lambda app: setattr(app, "composer_empty", False), ("composer draft",), True),
    "attachment": (lambda app: app._pending_attachments.append("image.png"), ("pending attachment",), True),
    "queued-wake": (lambda app: setattr(app, "_submissions", SimpleNamespace(quiet=False)),
                    ("input or wake queued",), False),
    "notification-turn": (lambda app: setattr(app.loop, "notification_turn_state", "running"),
                          ("{root} notification turn running",), False),
    "fork-open": (lambda app: setattr(app._fork_controller, "visible", SimpleNamespace(composer_empty=True)),
                  ("discussion fork open",), True),
    "retention-episode": (lambda app: setattr(app, "_retention_owner", SimpleNamespace(idle=False)),
                          ("retention episode running",), False),
    "idle-compaction": (lambda app: setattr(app.loop.idle_compaction, "_task", live_task()),
                        ("idle compaction running",), False),
    "memory-queued": (lambda app: setattr(app.loop, "memory_reconciler", SimpleNamespace(idle=False)),
                      ("memory extraction queued",), False),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("case", [*BUSY, "lead-declined", "idle", "parked-lead"])
async def test_tui_drain_closes_and_parks_only_a_quiet_root(upgrade_home, fresh_host, case):  # noqa: F811
    from zeta.tui.runtime.upgrade_host import drain_tui
    from zeta.upgrade.drain import Blocked

    fixture = upgrade_home()
    app = App(fixture.root.session_id)
    make_busy, reasons, _ = BUSY.get(case, (lambda app: None, ("finish proof refused",), False))
    make_busy(app)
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
            # The host names what blocked it: the condition, never a tool's arguments.
            root = f"root {fixture.root.session_id[:8]}"
            assert isinstance(finished, Blocked), finished
            assert finished.reasons == tuple(reason.format(root=root) for reason in reasons), finished
            assert app._fork_controller.restarts == 0
            assert hooks.tui_input_admission(app, settles=False) and not fixture.terminal.parent.exists()
            return
        assert finished is True and app._fork_controller.restarts == 1
        assert not hooks.tui_input_admission(app, settles=False)  # stays closed through the ordinary close
        assert check.calls == ([] if case == "idle" else [check.calls[0]])
        (record,) = fixture.terminal.parent.glob("*.finish.json")
        assert ('"parked_recoverable"' in record.read_text()) == (case == "parked-lead")
        command = ("/installed/zeta", "--resume", fixture.root.session_id)
        park(command)
        assert [item["command"] for item in fresh_host] == [command]
    finally:
        writer.close()
        if host._finished is not None:
            host._finished[0]._pin.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["approval", "running-turn", "queued-wake"])
async def test_a_host_left_only_with_hard_blockers_gives_up_after_the_grace(upgrade_home, fresh_host, monkeypatch,  # noqa: F811
                                                                          case):
    from zeta.tui.runtime.upgrade_host import drain_tui
    from zeta.upgrade import drain

    # test-contract: seam a short grace; the real one is 90 s.
    monkeypatch.setattr(drain, "HARD_GRACE_SECONDS", 0.1)
    fixture = upgrade_home()
    app = App(fixture.root.session_id)
    make_busy, _, hard = BUSY[case]
    make_busy(app)
    window = 1.5
    writer = await asyncio.to_thread(open_writer, fixture.home)
    try:
        start = time.monotonic()
        blocked = await drain_tui(app, home=fixture.home, attempt=fixture.attempt, drain_deadline=start + window,
                                  park_deadline=start + hang_guard(10))
        elapsed = time.monotonic() - start
        assert isinstance(blocked, drain.Blocked) and blocked.hard == hard, blocked
        # Work that will not end soon ends the drain early; short-lived work is waited out.
        # test-contract: latency the grace against the drain window is the behavior under test
        assert (elapsed < window / 2) if hard else (elapsed >= window - 0.1), elapsed
        assert hooks.tui_input_admission(app, settles=False), "a host that gave up admits again"
    finally:
        writer.close()


@pytest.mark.asyncio
async def test_failed_close_request_reopens_the_finished_host(upgrade_home, fresh_host):  # noqa: F811
    from zeta.tui.runtime.upgrade_host import drain_tui

    fixture = upgrade_home()
    app = App(fixture.root.session_id)

    def refuse_close():
        raise RuntimeError("close request failed")

    app._fork_controller.request_restart = refuse_close
    writer = await asyncio.to_thread(open_writer, fixture.home)
    try:
        with pytest.raises(RuntimeError, match="close request failed"):
            await drain_tui(app, home=fixture.home, attempt=fixture.attempt,
                            drain_deadline=time.monotonic() + hang_guard(10),
                            park_deadline=time.monotonic() + hang_guard(10))
        assert hooks.tui_input_admission(app, settles=False), "a host whose close never started must admit input again"
        host.park_finished(command=("/installed/zeta",))
        assert fresh_host == []
    finally:
        writer.close()
        if host._finished is not None:
            host._finished[0]._pin.close()


def _parked_tui(tmp_path, monkeypatch, before_close=lambda app: None):
    """A TUI root that drained and parked, then a relaunch that inherited its handoff and waits to restore it."""
    from tests.test_session import _args
    from zeta.session_incarnation import current_owner
    from zeta.tui.bootstrap import create_app

    home = tmp_path.resolve() / "home"
    home.mkdir(mode=0o700)
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(project)
    first = create_app(_args())
    session_id = first.loop.store.session_id
    before_close(first)
    asyncio.run(close_owned_app(first))

    build = life.Build("1" * 40, "/old/src/zeta/__init__.py", "/old/bin/python")
    process = life.process_identity()
    # test-contract: seam inject pinned evidence; real provenance has a subprocess test.
    monkeypatch.setattr(life, "_launch", life._Launch(build, process))
    # test-contract: seam reset process-local activation ledger for this fake launch.
    monkeypatch.setattr(life, "_activated", set())
    with life._receipt.home_dir(home) as (fd, identity):
        epoch = life._receipt.epoch(fd)
    root = life.Root(session_id, current_owner(home, session_id).source_incarnation_id)
    handoff = life.Handoff("a" * 32, "tui", *process, "c" * 32)
    attempt = life.Attempt(handoff.attempt_id, identity, build, replace(build, sha="2" * 40), epoch, epoch + 1)
    proof = asyncio.run(life.prove_finish(home=home, attempt=attempt, handoff=handoff,
                                          roots=(life.RootDrain(root, True, True, True, ()),),
                                          deadline=time.monotonic() + hang_guard(10)))
    life.publish_finish(home=home, proof=proof)
    life.publish_parked(home=home, attempt=attempt, handoff=handoff, clean_teardown=True, writers_released=True)
    life.publish_outcome(home=home, attempt=attempt, outcome="aborted", parked=(handoff,))

    def inherited_launch(inherited):
        # test-contract: seam simulate trusted waiter inheritance without host exec.
        monkeypatch.setattr(life, "_handoff", inherited)
        return True

    # test-contract: seam the inherited channel has its own subprocess test.
    monkeypatch.setattr(_waiter, "take_handoff", lambda: handoff)
    # test-contract: seam launch capture has its own subprocess test.
    monkeypatch.setattr(life, "_inherit_handoff", inherited_launch)
    # test-contract: seam one process-wide startup slot; restored after the test.
    monkeypatch.setattr(hooks, "_startup", None, raising=False)
    host.enter_handoff()
    return home, session_id, handoff


@pytest.mark.parametrize("replaced", [False, "before-open", "during-open"])
def test_tui_relaunch_holds_input_until_restored_and_opens_a_replaced_root_as_ordinary(tmp_path, monkeypatch, replaced):
    from tests.test_session import _args
    from zeta.session_incarnation import SIDECAR
    from zeta.tui.bootstrap import create_app

    home, session_id, handoff = _parked_tui(tmp_path, monkeypatch)
    if replaced == "during-open":
        from zeta.core.session import SessionManager

        open_root = SessionManager.open

        def replaced_while_opening(manager, *args, **kwargs):
            # After the claim's precheck, before the leased check under the opened root.
            (home / "sessions" / session_id / SIDECAR).write_text("3" * 32 + "\n", encoding="utf-8")
            return open_root(manager, *args, **kwargs)

        # test-contract: seam a replacement racing the open; only the leased check can see it.
        monkeypatch.setattr(SessionManager, "open", replaced_while_opening)
    if replaced:
        if replaced == "before-open":
            (home / "sessions" / session_id / SIDECAR).write_text("3" * 32 + "\n", encoding="utf-8")
        # A replaced root is no upgrade reopen: the relaunch records why and opens it as an ordinary launch.
        app = create_app(_args("--resume", session_id))
        try:
            assert app.loop.store.session_id == session_id
            assert hooks.tui_input_admission(app, settles=False), "an ordinary launch admits input"
            assert life.pending_reopens(home=home, surface="tui") == ()
            failed = json.loads((home / "run" / "upgrade" / f"{handoff.key}.failed.json").read_text(encoding="utf-8"))
            assert (failed["stage"], failed["error"]) == (
                "tui_open" if replaced == "before-open" else "tui_verify", "RecoveryRequired")
        finally:
            asyncio.run(close_owned_app(app))
        return
    app = create_app(_args("--resume", session_id))
    try:
        assert not hooks.tui_input_admission(app, settles=False), "input must wait for the restore"

        async def observer_then_restore():
            # The TUI's observer starts beside first paint; the TUI host owns the restore.
            await app.observer_host.start()
            try:
                assert not hooks.tui_input_admission(app, settles=False), "the observer must not restore or reopen input"
                await hooks.tui_startup()
            finally:
                await app.observer_host.close()

        asyncio.run(observer_then_restore())
        assert hooks.tui_input_admission(app, settles=False)
        assert life.pending_reopens(home=home, surface="tui") == ()
        # Restored: a later open in this process (a discussion fork resumes its own id)
        # and a later startup are ordinary, not claimed roots.
        with hooks.tui_root_opening(home, "discussion-fork"):
            pass
        asyncio.run(hooks.tui_startup())
        assert hooks.tui_input_admission(app, settles=False)
    finally:
        asyncio.run(close_owned_app(app))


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
async def test_serve_request_declines_a_drain_then_an_idle_serve_closes_and_parks(tmp_path, monkeypatch, fresh_host):
    from zeta.upgrade.serve_host import drain_serve

    home = tmp_path.resolve() / "home"
    home.mkdir(mode=0o700)
    build = life.Build("1" * 40, "/old/src/zeta/__init__.py", "/old/bin/python")
    # test-contract: seam inject pinned launch evidence; real provenance has a subprocess test.
    monkeypatch.setattr(life, "_launch", life._Launch(build, life.process_identity()))
    server = _server(home, GatedBackend([]))
    clients = []
    try:
        clients.append(first := await _open(server, FEATURES))
        session_id = await first.new()
        with life._receipt.home_dir(home) as (fd, identity):
            epoch = life._receipt.epoch(fd)
        attempt = life.Attempt("a" * 32, identity, build, replace(build, sha="2" * 40), epoch, epoch + 1)

        hooks.close_admission()  # as a drain does: a request that starts work declines it and runs
        frames = await await_or_fail(first.frames("new_session", {"provider": "codex", "model": "gpt-5.6-sol"}),
                                     what="new_session during a drain")
        second_id = frames[-1]["result"]["session"]["session_id"]
        assert hooks.drain_declined() == "a client request arrived" and not hooks.admission_closed()

        # test-contract: latency the drain window is a product deadline, a hang guard here
        assert await drain_serve(server, attempt=attempt, drain_deadline=time.monotonic() + hang_guard(10),
                                 park_deadline=time.monotonic() + hang_guard(10)) is True
        assert server.stop_requested.is_set()
        proof = host._finished[0].proof
        assert {item.root.session_id for item in proof.roots} <= {session_id, second_id}
        assert second_id in {item.root.session_id for item in proof.roots}
        await server.close()
        park(("/installed/zeta", "serve"))
        assert [item["command"] for item in fresh_host] == [("/installed/zeta", "serve")]
    finally:
        for client in clients:
            client.writer.close()
        await server.close()
        if host._finished is not None:
            host._finished[0]._pin.close()


def test_a_tui_and_its_observer_take_part_as_one_tui_host(tmp_path, monkeypatch, fresh_host):
    from tests.test_session import _args
    from zeta.tui.bootstrap import create_app
    from zeta.tui.runtime.upgrade_host import start_watch
    from zeta.upgrade import _receipt, watch

    home = tmp_path.resolve() / "home"
    home.mkdir(mode=0o700)
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(project)
    build = life.Build("1" * 40, "/old/src/zeta/__init__.py", "/old/bin/python")
    # test-contract: seam inject pinned launch evidence; real provenance has a subprocess test.
    monkeypatch.setattr(life, "_launch", life._Launch(build, life.process_identity()))
    # test-contract: seam poll the request records at once instead of each second.
    monkeypatch.setattr(watch, "POLL_SECONDS", 0.01)
    app = create_app(_args())
    closes = []

    async def run():
        from zeta.tui.fork_session import ForkStackController

        controller = ForkStackController(app, pytest.fail)  # run_fork_stack's controller, without its run
        # test-contract: seam the ordinary `/restart` close; this app has no running prompt to exit.
        controller.request_restart = lambda: closes.append(True)
        await app.observer_host.start()
        assert app.observer_host._server._upgrade_watch is None, "a borrowed observer runs no second watch"
        watcher = start_watch(app, home)
        hosts = home / "run" / "upgrade" / "hosts"
        async with asyncio.timeout(hang_guard(10)):
            # Only named records: the writer's `.<hex>.tmp` exists until its rename.
            while not hosts.is_dir() or not list(hosts.glob("*.json")):
                assert watcher is not None and not watcher.done(), watcher and watcher.result()
                await asyncio.sleep(0)
        (record,) = hosts.glob("*.json")
        assert json.loads(record.read_text())["surface"] == "tui"
        with _receipt.home_dir(home) as (fd, identity):
            epoch = _receipt.epoch(fd)
        attempt = life.Attempt("a" * 32, identity, build, replace(build, sha="2" * 40), epoch, epoch + 1)
        wall = time.time()
        with _receipt.home_dir(home) as (fd, _), _receipt.records(fd) as records:
            _receipt.publish(records, watch.request_name(attempt.attempt_id), {
                "attempt": asdict(attempt), "drain_until": wall + hang_guard(10),
                "park_until": wall + hang_guard(20)})
        await await_or_fail(watcher, timeout=hang_guard(20), what="tui upgrade watch")
        assert closes == [True]
        (finish,) = (home / "run" / "upgrade").glob("*.finish.json")
        assert '"surface":"tui"' in finish.read_text()
        assert host._finished[0].proof.handoff.surface == "tui"
        assert not list(hosts.iterdir()), "the one presence record is withdrawn at the close"

    async def run_and_close():
        try:
            await run()
        finally:
            await close_owned_app(app)

    try:
        asyncio.run(run_and_close())
    finally:
        if host._finished is not None:
            host._finished[0]._pin.close()


def _real_tui(tmp_path, monkeypatch):
    """A composed TUI root at an empty prompt, with its pinned launch build and an attempt for its home."""
    from tests.test_session import _args
    from zeta.tui.bootstrap import create_app

    home = tmp_path.resolve() / "home"
    home.mkdir(mode=0o700, parents=True)
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(project)
    build = life.Build("1" * 40, "/old/src/zeta/__init__.py", "/old/bin/python")
    # test-contract: seam inject pinned launch evidence; real provenance has a subprocess test.
    monkeypatch.setattr(life, "_launch", life._Launch(build, life.process_identity()))
    app = create_app(_args())
    with life._receipt.home_dir(home) as (fd, identity):
        epoch = life._receipt.epoch(fd)
    attempt = life.Attempt("a" * 32, identity, build, replace(build, sha="2" * 40), epoch, epoch + 1)
    return app, home, attempt


def _run_tui(app, body):
    from zeta.tui.fork_session import ForkStackController

    async def run():
        try:
            controller = ForkStackController(app, pytest.fail)  # run_fork_stack's controller, without its run
            # test-contract: seam the ordinary `/restart` close; this app has no running prompt to exit.
            controller.request_restart = lambda: None
            await body(controller)
        finally:
            await close_owned_app(app)

    try:
        asyncio.run(run())
    finally:
        if host._finished is not None:
            host._finished[0]._pin.close()


def test_input_during_a_tui_drain_declines_it_at_once_and_runs(tmp_path, monkeypatch, fresh_host):
    from zeta.tui.runtime.upgrade_host import drain_tui
    from zeta.upgrade.coordinator import DRAIN_SECONDS
    from zeta.upgrade.drain import Blocked

    app, home, attempt = _real_tui(tmp_path, monkeypatch)

    async def body(controller):
        # Work the drain waits for: an input queued before the prompt was ready.
        app._startup_submissions.append(("earlier", False, False))
        drain = asyncio.create_task(drain_tui(
            app, home=home, attempt=attempt, drain_deadline=time.monotonic() + DRAIN_SECONDS,
            park_deadline=time.monotonic() + DRAIN_SECONDS))
        async with asyncio.timeout(hang_guard(10)):
            while not hooks.admission_closed():
                await asyncio.sleep(0)
        # A TUI-only command, not a read form: like a prompt it is new input.
        assert app._submit_input("/keys"), "Enter during a drain must send, not keep the draft"
        assert not app._submissions.quiet, "the input runs now"
        # The drain ends at once, not at its deadline ten minutes later.
        assert await await_or_fail(drain, timeout=hang_guard(10), what="declined drain") == Blocked.because("new input arrived")
        assert hooks.drain_declined() == "new input arrived" and not hooks.admission_closed()
        assert fresh_host == [] and not list((home / "run").glob("upgrade/*.finish.json"))

    _run_tui(app, body)


def test_a_tui_at_an_empty_prompt_with_waiting_owners_drains(tmp_path, monkeypatch, fresh_host):
    from tests.test_auto_memory import _runner
    from zeta.session_retention.activation import RetentionActivationOwner
    from zeta.tui.runtime.upgrade_host import drain_tui

    app, home, attempt = _real_tui(tmp_path / "tui", monkeypatch)
    (tmp_path / "memory").mkdir()
    memory, *_ = _runner(tmp_path / "memory", transcript_count=0)
    planned = []
    # Nothing to plan: after one episode it waits a day for a wake.
    retention = RetentionActivationOwner(lambda: None, lambda: planned.append(True) or 0)

    async def body(controller):
        try:
            app._retention_owner = retention
            app.loop.memory_reconciler = memory
            retention.start()
            await await_or_fail(memory.drain(), what="memory worker settles")
            async with asyncio.timeout(hang_guard(10)):
                while not planned or retention._episode_task is not None:
                    await asyncio.sleep(0)
            # Both owners keep a live task waiting for work: that is idle, not busy.
            assert not retention.task.done() and not memory._worker_task.done()
            # test-contract: latency the drain window is a product deadline, a hang guard here
            assert await drain_tui(app, home=home, attempt=attempt, drain_deadline=time.monotonic() + hang_guard(10),
                                   park_deadline=time.monotonic() + hang_guard(10)) is True, "an idle prompt drains"
            memory.activity(1)
            assert not memory.idle, "a transcript append queues memory work"
            assert retention.idle
            retention.wake()
            assert not retention.idle, "a wake starts an episode"
        finally:
            app.loop.memory_reconciler = None
            await retention.stop()
            await memory.close()

    _run_tui(app, body)


def _wake_backend(app):
    from tests.support.fake_backend import FakeBackend, ScriptedTurn
    from zeta.protocol.types import TextContent

    # One scripted answer: a second wake turn for the same notification would fail the request.
    app.loop.backend = FakeBackend([ScriptedTurn(content=[TextContent("woke")])])
    return app.loop.backend


def _child_completed(app, home):
    # A durable child completion, committed before its wake, as a finished background child leaves it.
    from tests.support.notification_fixtures import seed_completion

    seed_completion(app.loop.store, "zzchild", child_session_path=str(home / "zzchild"),
                    description="zzchild", status="completed", text="zz done")


async def _turns_settle(app, backend, count):
    """Wait for `count` provider requests and an idle notification state, then let the loop run on a while."""
    deadline = time.monotonic() + hang_guard(10)
    while (len(backend.calls) < count or app.loop.notification_turn_state != "idle" or not app._submissions.quiet) \
            and time.monotonic() < deadline:
        # test-contract: latency a wake turn has no completion event the test can join
        await asyncio.sleep(0.01)
    settle = time.monotonic() + 0.3
    while time.monotonic() < settle:
        # test-contract: latency no second wake turn may start in this window
        await asyncio.sleep(0.01)
    assert len(backend.calls) == count, f"{len(backend.calls)} wake turns, expected {count}"


async def _drain_closed():
    async with asyncio.timeout(hang_guard(10)):
        while not hooks.admission_closed():
            await asyncio.sleep(0)


def test_a_wake_during_a_drain_is_held_and_runs_when_the_drain_fails(tmp_path, monkeypatch, fresh_host):
    from zeta.tui.runtime.upgrade_host import drain_tui

    app, home, attempt = _real_tui(tmp_path, monkeypatch)
    backend = _wake_backend(app)

    async def body(controller):
        # A blocker that outlasts the drain: an input queued before the prompt was ready.
        app._startup_submissions.append(("earlier", False, False))
        drain = asyncio.create_task(drain_tui(
            app, home=home, attempt=attempt, drain_deadline=time.monotonic() + 1.5,
            park_deadline=time.monotonic() + hang_guard(10)))
        await _drain_closed()
        _child_completed(app, home)
        app.loop.notify_background_persisted()
        held = time.monotonic() + 0.5
        while time.monotonic() < held:
            # test-contract: latency the wake must stay held for a while, not only at once
            await asyncio.sleep(0.01)
        # The wake waits for the drain: no turn, and the drain is not declined.
        assert hooks.admission_closed() and hooks.drain_declined() is None, hooks.drain_declined()
        assert backend.calls == []
        blocked = await await_or_fail(drain, timeout=hang_guard(10), what="blocked drain")
        assert blocked.reasons == ("startup input queued",) and hooks.drain_declined() is None
        app._startup_submissions.clear()
        # Admission reopened: the held wake runs its turn, once.
        await _turns_settle(app, backend, 1)

    _run_tui(app, body)


def test_a_wake_during_a_drain_does_not_stop_an_idle_tui_from_parking(tmp_path, monkeypatch, fresh_host):
    from zeta.tui.runtime.upgrade_host import drain_tui

    app, home, attempt = _real_tui(tmp_path, monkeypatch)
    backend = _wake_backend(app)

    async def body(controller):
        app._startup_submissions.append(("earlier", False, False))  # keeps the drain waiting until the wake is held
        drain = asyncio.create_task(drain_tui(
            app, home=home, attempt=attempt, drain_deadline=time.monotonic() + hang_guard(10),
            park_deadline=time.monotonic() + hang_guard(10)))
        await _drain_closed()
        _child_completed(app, home)
        app.loop.notify_background_persisted()
        async with asyncio.timeout(hang_guard(10)):
            while not app._submissions.quiet or app.loop.notification_turn_state != "idle":
                # test-contract: latency a refused wake leaves no event; the pipeline settles
                await asyncio.sleep(0.01)
        app._startup_submissions.clear()
        assert await await_or_fail(drain, timeout=hang_guard(10), what="drain with a held wake") is True
        assert hooks.drain_declined() is None and backend.calls == []
        (finish,) = (home / "run" / "upgrade").glob("*.finish.json")
        assert '"surface":"tui"' in finish.read_text()

    _run_tui(app, body)


def test_a_notification_committed_before_the_park_wakes_the_relaunched_root(tmp_path, monkeypatch, fresh_host):
    from tests.test_session import _args
    from zeta.tui.bootstrap import create_app

    _, session_id, _ = _parked_tui(tmp_path, monkeypatch, before_close=lambda app: _child_completed(
        app, tmp_path.resolve() / "home"))
    app = create_app(_args("--resume", session_id))
    backend = _wake_backend(app)

    async def restore():
        try:
            assert hooks.admission_closed(), "the relaunch holds everything until its root is restored"
            # As the prompt starts: activation (which recovers pending notifications), then the restore.
            await await_or_fail(app.loop.activate(), what="root activation")
            await hooks.tui_startup()
            assert not hooks.admission_closed()
            # The completion that was committed before the park wakes the reopened root exactly once.
            await _turns_settle(app, backend, 1)
        finally:
            await close_owned_app(app)

    asyncio.run(restore())

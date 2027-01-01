"""One root-open path: superseded refusal, takeover and role_busy, through the real TUI and Unix serve."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import socket
import subprocess
import sys
import threading
from contextlib import AsyncExitStack
from pathlib import Path

import pytest

import zeta.core.session_execution as execution
from tests.support.account_homes import build_account_home
from tests.support.fake_backend import FakeBackend
from tests.support.owned import await_or_fail, hang_guard, owned_app
from tests.support.processes import child_handshake
from tests.support.replay_transport import connect_replay, negotiate
from tests.support.sockets import short_socket_path
from tests.support.storage_homes import initialize_storage_home
from zeta.accounts import AccountId
from zeta.cli.main import build_parser
from zeta.core.session import SessionManager
from zeta.core.session_execution import (
    OwnerHint,
    SessionExecutionLease,
    _control_address,
    clear_serve_control,
    execution_owner_state,
    publish_serve_control,
    session_owner_address,
)
from zeta.core.session_files import SessionError, session_directory
from zeta.durable_roles import claim_role, host
from zeta.durable_roles._validation import role_name_id
from zeta.durable_roles.host import RoleHeld, open_root
from zeta.runtime.loop.resume_notice import resume_line
from zeta.server.handlers import roles as serve_roles
from zeta.server.server import ZetaServer
from zeta.storage_format import FEATURE_EPOCHS, StorageFeature
from zeta.tui.bootstrap import create_app

pytest_plugins = ("tests.support.socket_fixtures",)
pytestmark = [pytest.mark.platform, pytest.mark.asyncio]
ROLE = "a" * 32
MODEL = "gpt-5.6-sol"
FEATURES = ("durable_roles_v1",)


def backend(*args, **kwargs):
    fake = FakeBackend([])
    fake.model, fake.provider = MODEL, "codex"
    return fake, MODEL


@pytest.fixture
async def role_home(tmp_path, monkeypatch):
    home = tmp_path / "isolated"
    monkeypatch.setenv("ZETA_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    initialize_storage_home(home)
    account = AccountId("codex", "fixture")
    await asyncio.to_thread(build_account_home, home, [account], defaults=[account], available=[account])
    manager = await asyncio.to_thread(SessionManager, home)
    registry = await asyncio.to_thread(lambda: manager.project_registry)
    project = (await asyncio.to_thread(registry.create_project, "role fixture", "runtime", tmp_path)).project_id
    # test-contract: seam no network provider; keep the real open, claim and runtime lifecycle.
    monkeypatch.setattr("zeta.tui.app.build_backend", backend)

    async def create():
        opened = await asyncio.to_thread(manager.create, provider="codex", model=MODEL, cwd=tmp_path, project_id=project)
        opened.store.close()
        return opened.metadata.session_id

    def switch(expected, switch_id, root):
        with claim_role(registry, project, ROLE) as claim:
            claim.switch(expected=expected, switch_id=switch_id, new_root=root, refs=(), permit=host.host_permit)
            return claim.read()

    root = await create()
    record = await asyncio.to_thread(switch, None, "b" * 32, root)
    return home, manager, project, root, record, create, switch


async def _serve_on(stack, home, tmp_path, socket_path):
    server = await asyncio.to_thread(
        ZetaServer, home=home, cwd=tmp_path, socket_path=socket_path, backend_factory=backend,
        provider="codex", model=MODEL,
    )
    stack.push_async_callback(server.close)
    await server.start()
    return server


async def _serve(stack, home, tmp_path):
    socket_path = short_socket_path(home)
    server = await asyncio.to_thread(
        ZetaServer, home=home, cwd=tmp_path, socket_path=socket_path, backend_factory=backend,
        provider="codex", model=MODEL,
    )
    stack.push_async_callback(server.close)
    await server.start()
    # The default address <home>/run/serve.sock; point it at the short test socket.
    run = home / "run"
    run.mkdir(mode=0o700, exist_ok=True)
    (run / "serve.sock").symlink_to(socket_path)
    return server


async def _client(stack, server, *, multi=False):
    client = await connect_replay(server, "unix")
    stack.push_async_callback(client.close)
    extra = (*FEATURES, "multi_controller") if multi else FEATURES
    hello = await negotiate(client, extra=extra, protocol_version="1.2")
    assert "durable_roles_v1" in hello["result"]["capabilities"]["features"], hello
    return client


async def _host_on_serve(stack, server, root):
    """Serve hosts the role root with no client attached (the client hung up)."""
    async with AsyncExitStack() as connection:
        client = await _client(connection, server)
        reply = await await_or_fail(client.request(2, "resume", {"session_id": root}), what="serve hosts the role")
        assert "error" not in reply, reply
    record = server.controllers.resident(root)
    assert record is not None and record.runtime.opened.record.role_id == ROLE
    return record


def _as_external_serve(monkeypatch):
    # test-contract: seam the serve host runs in this process; its lease reads as another process's.
    monkeypatch.setattr(host, "execution_owner_state", lambda _fd: "external")


async def test_superseded_root_refuses_on_tui_and_serve(role_home, tmp_path):
    home, _, _, old, record, create, switch = role_home
    new = await create()
    await asyncio.to_thread(switch, record, "c" * 32, new)
    args = build_parser().parse_args(["--resume", old, "--provider", "codex"])
    with pytest.raises(SessionError, match="role_root_superseded") as refused:
        await asyncio.to_thread(create_app, args)
    assert f"zeta session export {old}" in str(refused.value)
    assert "session_history_read" in str(refused.value)
    async with AsyncExitStack() as stack:
        server = await _serve(stack, home, tmp_path)
        client = await _client(stack, server)
        reply = await client.request(2, "resume", {"session_id": old})
        data = reply["error"]["data"]
        assert data == {"code": "role_root_superseded", "role_id": ROLE, "current_root": new}, reply
        roles = await client.request(3, "state_roles", {})
        [row] = roles["result"]["roles"]
        assert (row["role_id"], row["current_root"], row["generation"], row["hosted_by"]) == (ROLE, new, 2, None)
        assert row["brief"].startswith(f"role {ROLE} · generation 2")


async def test_tui_takes_the_role_over_from_serve(role_home, tmp_path, monkeypatch):
    home, _, _, root, _, _, _ = role_home
    async with AsyncExitStack() as stack:
        server = await _serve(stack, home, tmp_path)
        record = await _host_on_serve(stack, server, root)
        _as_external_serve(monkeypatch)
        args = build_parser().parse_args(["--resume", root, "--provider", "codex"])
        app = await asyncio.to_thread(create_app, args)
        await stack.enter_async_context(owned_app(app))
        assert f"took over role {ROLE[:8]} from serve pid {os.getpid()}" in app._startup_notices
        assert record.close_task is not None and record.close_task.done()
        assert server.controllers.resident(root) is None
        assert app.loop.store.session_id == root
        # The released root was serve's legacy default; a new legacy client still connects.
        later = await _client(stack, server)
        assert "error" not in await later.request(2, "state_roles", {})


async def test_takeover_reaches_the_serve_on_its_own_socket_never_another_serve(role_home, tmp_path, monkeypatch):
    home, manager, _, root, _, _, _ = role_home
    async with AsyncExitStack() as stack:
        # A serve on the default address that does not host the role, and one on `--socket <path>` that does.
        default = await _serve(stack, home, tmp_path)
        custom = await _serve_on(stack, home, tmp_path, short_socket_path(home, "custom"))
        await _host_on_serve(stack, custom, root)
        _as_external_serve(monkeypatch)
        try:
            opened = await asyncio.to_thread(open_root, manager, root, foreground=True)
        except RoleHeld as held:
            opened = held
        try:
            assert getattr(opened, "took_over", opened) == host.TookOver("serve", os.getpid())
            assert custom.controllers.resident(root) is None
            # A serve asked to release a root it does not host never says released.
            stray = await _client(stack, default)
            reply = await stray.request(2, "role_release", {"role_id": ROLE, "root_id": root})
            assert reply.get("result") == {"released": False}, reply
        finally:
            if not isinstance(opened, RoleHeld):
                await asyncio.to_thread(opened.close)


async def test_takeover_refuses_when_control_socket_peer_pid_differs(role_home):
    home, manager, _, root, _, _, _ = role_home
    socket_path = short_socket_path(home, "imposter")
    received: list[bytes] = []
    done = asyncio.Event()

    async def accept(reader, writer):
        try:
            # test-contract: transport an imposter socket that must never receive the takeover line
            line = await reader.readline()
            if line:
                received.append(line)
        finally:
            writer.close()
            await writer.wait_closed()
            done.set()

    server = await asyncio.start_unix_server(accept, path=str(socket_path))
    try:
        with child_handshake() as handshake:
            child = await asyncio.to_thread(_hold, handshake, home, root, "serve", control=socket_path)
            try:
                with pytest.raises(RoleHeld) as held:
                    await asyncio.to_thread(open_root, manager, root, foreground=True)
                assert held.value.holder == f"serve pid {child.pid}"
                await await_or_fail(done.wait(), what="imposter socket sees disconnect")
                assert received == []
            finally:
                child.kill()
                await asyncio.to_thread(child.wait, hang_guard())
    finally:
        server.close()
        await server.wait_closed()


_CONTROL_EPOCH = FEATURE_EPOCHS[StorageFeature.CHILD_PARK]


@pytest.mark.parametrize(("control", "epoch", "recorded"), [
    ("/s/serve.sock", _CONTROL_EPOCH, "/s/serve.sock"),
    ("/s/serve.sock", _CONTROL_EPOCH - 1, None),
    ("relative/serve.sock", _CONTROL_EPOCH, None),
    ("/" + "s" * 1024, _CONTROL_EPOCH, None),
])
async def test_serve_lease_records_only_a_bounded_absolute_socket(tmp_path, control, epoch, recorded):
    directory = tmp_path / "session"
    directory.mkdir()
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    publish_serve_control(Path(control), home_epoch=epoch)
    try:
        lease = SessionExecutionLease.acquire(fd, session_id="c" * 32, owner=OwnerHint("serve"))
        try:
            assert session_owner_address(fd) == ("serve", os.getpid(), recorded)
        finally:
            lease.close()
    finally:
        clear_serve_control(Path(control))
        os.close(fd)


async def test_serve_control_clear_keeps_a_later_serves_socket():
    publish_serve_control(Path("/s/first.sock"), home_epoch=_CONTROL_EPOCH)
    publish_serve_control(Path("/s/second.sock"), home_epoch=_CONTROL_EPOCH)
    try:
        clear_serve_control(Path("/s/first.sock"))
        assert execution._SERVE_CONTROL == _control_address("/s/second.sock")
    finally:
        clear_serve_control(Path("/s/second.sock"))
    assert execution._SERVE_CONTROL is None


@pytest.mark.parametrize("multi", [False, True])
async def test_attached_serve_client_gives_role_busy(role_home, tmp_path, monkeypatch, multi):
    home, manager, _, root, _, _, _ = role_home
    async with AsyncExitStack() as stack:
        server = await _serve(stack, home, tmp_path)
        client = await _client(stack, server, multi=multi)
        reply = await client.request(2, "resume", {"session_id": root})
        assert "error" not in reply, reply
        _as_external_serve(monkeypatch)
        with pytest.raises(RoleHeld, match="serve client") as held:
            await asyncio.to_thread(open_root, manager, root, foreground=True)
        assert held.value.holder == "serve client"
        assert server.controllers.resident(root) is not None


_HOLDER = """
import os, signal, sys
from pathlib import Path
from zeta.core.session_execution import OwnerHint, SessionExecutionLease, publish_serve_control
from zeta.core.session_files import session_directory
from zeta.storage_format import WRITER_EPOCH

home, root, surface, control = sys.argv[1:]
if control:
    publish_serve_control(Path(control), home_epoch=WRITER_EPOCH)
with session_directory(Path(home) / 'sessions', root, lifetime=True) as (_, fd):
    lease = SessionExecutionLease.acquire(fd, session_id=root, owner=OwnerHint(surface), home=Path(home))
    os.write(int(os.environ['ZETA_TEST_READY_FD']), b'ZETA_TEST_READY\\n')
    signal.pause()
"""


def _hold(handshake, home, root, surface, *, control: Path | None = None):
    child = subprocess.Popen(
        [sys.executable, "-c", _HOLDER, str(home), root, surface, "" if control is None else str(control)],
        env={**os.environ, **handshake.child_env(), "ZETA_HOME": str(home)}, pass_fds=handshake.pass_fds,
    )
    handshake.wait_sync(process=child, timeout=hang_guard())
    return child


@pytest.mark.parametrize("surface", ["tui", "headless"])
async def test_unprovable_holders_are_named_and_never_signalled(role_home, tmp_path, surface):
    home, _, _, root, _, _, _ = role_home
    with child_handshake() as handshake:
        child = await asyncio.to_thread(_hold, handshake, home, root, surface)
        try:
            async with AsyncExitStack() as stack:
                server = await _serve(stack, home, tmp_path)
                client = await _client(stack, server)
                reply = await client.request(2, "role_open", {"role_id": ROLE})
                data = reply["error"]["data"]
                assert data == {"code": "role_busy", "role_id": ROLE, "holder": f"{surface} pid {child.pid}"}, reply
            assert child.poll() is None
        finally:
            child.kill()
            await asyncio.to_thread(child.wait, hang_guard())


@pytest.mark.parametrize("multi", [False, True])
async def test_serve_role_open_takes_over_a_proved_resident(role_home, tmp_path, monkeypatch, multi):
    home, _, _, root, _, _, _ = role_home
    # test-contract: seam the resident health record; the signal and lease wait are real.
    monkeypatch.setattr(host, "_resident_proved", lambda _home, _root, pid: pid == child.pid)
    with child_handshake() as handshake:
        child = await asyncio.to_thread(_hold, handshake, home, root, "headless")
        try:
            async with AsyncExitStack() as stack:
                server = await _serve(stack, home, tmp_path)
                client = await _client(stack, server, multi=multi)
                reply = await await_or_fail(client.request(2, "role_open", {"role_id": ROLE}), what="role_open")
                assert "error" not in reply, reply
                assert reply["result"]["took_over"] == {"surface": "headless", "pid": child.pid}
                assert reply["result"]["role_id"] == ROLE
            assert await asyncio.to_thread(child.wait, hang_guard()) == -signal.SIGTERM
        finally:
            if child.poll() is None:
                child.kill()
                await asyncio.to_thread(child.wait, hang_guard())


def _lease_owned(home, root) -> bool:
    with session_directory(home / "sessions", root, lifetime=True) as (_, fd):
        return execution_owner_state(fd) is not None


async def _slow_close(record):
    """An approval publisher that outlives the release bound, then commits its write."""
    release = asyncio.Event()
    order = []

    async def publisher():
        await await_or_fail(release.wait(), what="publisher released by the test")
        order.append("publisher write")

    task = asyncio.create_task(publisher())
    record.publishers[task] = "approval"
    task.add_done_callback(record.publisher_finished)
    runtime_close = record.runtime.close

    async def close():
        order.append("runtime close")
        await runtime_close()

    # test-contract: seam observe the order of the real close steps.
    record.runtime.close = close
    return release, order


async def test_close_past_the_bound_answers_role_busy_then_one_retry_wins(role_home, tmp_path, monkeypatch):
    home, manager, _, root, _, _, _ = role_home
    monkeypatch.setattr(serve_roles, "RELEASE_WAIT", 0.2)
    async with AsyncExitStack() as stack:
        server = await _serve(stack, home, tmp_path)
        record = await _host_on_serve(stack, server, root)
        release, order = await _slow_close(record)
        _as_external_serve(monkeypatch)
        loop = asyncio.get_running_loop()
        closed = threading.Event()
        waited = []

        def retry_after(seconds):
            # The reply came at the bound: the close still runs and the lease is still held.
            waited.append(seconds)
            assert _lease_owned(home, root)
            assert order == []
            record.close_task.add_done_callback(lambda _: closed.set())
            loop.call_soon_threadsafe(release.set)
            assert closed.wait(hang_guard())

        # test-contract: seam the requester's retry delay; hand the slow close its release instead.
        monkeypatch.setattr(host.time, "sleep", retry_after)
        opened = await asyncio.to_thread(open_root, manager, root, foreground=True)
        try:
            assert waited == [0.2]
            assert opened.took_over == host.TookOver("serve", os.getpid())
            assert order == ["publisher write", "runtime close"]
        finally:
            await asyncio.to_thread(opened.close)


async def test_requester_disconnect_never_cancels_the_close(role_home, tmp_path, monkeypatch):
    home, _, _, root, _, _, _ = role_home
    async with AsyncExitStack() as stack:
        server = await _serve(stack, home, tmp_path)
        record = await _host_on_serve(stack, server, root)
        release, order = await _slow_close(record)

        def request():
            raw = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            raw.settimeout(hang_guard())
            raw.connect(os.path.realpath(home / "run" / "serve.sock"))
            hello = host._rpc(raw, raw.makefile("rb"), 1, "hello", {
                "protocol_version": "1.0", "client_version": "1.2", "features": ["multi_controller", *FEATURES],
            })
            assert "error" not in hello, hello
            frame = {"jsonrpc": "2.0", "id": 2, "method": "role_release", "params": {"role_id": ROLE, "root_id": root}}
            raw.sendall(json.dumps(frame).encode() + b"\n")
            return raw

        retiring = asyncio.Event()
        real_retire = server.controllers.retire

        def retire(*args, **kwargs):
            retiring.set()
            return real_retire(*args, **kwargs)

        # test-contract: seam observe when role_release starts the real close.
        monkeypatch.setattr(server.controllers, "retire", retire)
        raw = await asyncio.to_thread(request)
        try:
            await await_or_fail(retiring.wait(), what="release starts the close")
        finally:
            # The requester hangs up while serve waits on the close.
            raw.close()
        assert not record.close_task.done() and await asyncio.to_thread(_lease_owned, home, root)
        release.set()
        await await_or_fail(asyncio.shield(record.close_task), what="close finishes after the requester left")
        assert order == ["publisher write", "runtime close"]
        assert not await asyncio.to_thread(_lease_owned, home, root)


async def test_resume_line_counts_blocked_watches():
    assert resume_line("abcdef12", 2, 1, 3) == "resumed on abcdef1, 2 children re-attached, 1 watches re-armed, 3 blocked"
    assert resume_line(None, 0, 1) == "resumed on unknown, 0 children re-attached, 1 watches re-armed"


async def test_drained_root_and_restart_marker_set_resume_pending(tmp_path, monkeypatch):
    def check():
        from zeta.core.session_execution import RESTARTED_SESSION_ENV

        root = "1" * 32
        directory = tmp_path / root
        directory.mkdir(mode=0o700)
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            lease = SessionExecutionLease.acquire(fd, session_id=root, owner=OwnerHint("serve"))
            lease.mark_resume_pending()
            lease.close()
            # An unclean end also leaves the lease non-empty; the re-exec marker is still consumed.
            monkeypatch.setenv(RESTARTED_SESSION_ENV, root)
            lease = SessionExecutionLease.acquire(fd, session_id=root, owner=OwnerHint("tui"))
            assert RESTARTED_SESSION_ENV not in os.environ
            assert lease.claim_resume_notice(children=0, watches=0)
            lease.close()
            lease = SessionExecutionLease.acquire(fd, session_id=root, owner=OwnerHint("tui"))
            assert not lease.claim_resume_notice(children=0, watches=0)
            lease.close()
        finally:
            os.close(fd)

    await asyncio.to_thread(check)


async def test_tui_role_panel_lists_roles_and_opens_one(role_home, tmp_path, monkeypatch):
    from zeta.cli.main import _bootstrap_opener

    _, _, _, root, _, create, _ = role_home
    other = await create()
    args = build_parser().parse_args(["--resume", other, "--provider", "codex"])
    async with AsyncExitStack() as stack:
        app = await asyncio.to_thread(create_app, args)
        await stack.enter_async_context(owned_app(app))
        listing = await app.slash_role("")
        assert listing.splitlines() == [
            f"role {ROLE[:8]} · generation 1 · root {root[:8]} · 0 live lanes · no host",
            "take one over: /role <name>",
        ]
        assert await app.slash_role("Orchestrator") == (
            "role unchanged: invalid role: expected a name ([a-z][a-z0-9-]*, up to 64 characters) or a 32-hex role id"
        )
        app.resume_choices.role_opener = _bootstrap_opener(args, "role")
        exits = []
        # test-contract: seam the window swap; the role opens through the real --role bootstrap.
        monkeypatch.setattr(app, "request_exit", lambda: exits.append(True))
        assert await app.slash_role(ROLE) == f"opening role {ROLE}..."
        opened = app.resume_choices.take_opened()
        await stack.enter_async_context(owned_app(opened))
        assert exits == [True]
        assert opened.loop.store.session_id == root
        assert opened.loop._role_opened.record.role_id == ROLE


async def test_role_opens_by_name_from_the_command_line_the_role_panel_and_serve(role_home, tmp_path, monkeypatch):
    from zeta.cli.main import _bootstrap_opener

    home, _, _, _, _, create, _ = role_home
    named = role_name_id("orchestrator")
    other = await create()
    async with AsyncExitStack() as stack:
        # `zeta --role orchestrator --new` creates the role by name through the real bootstrap.
        created = await asyncio.to_thread(
            create_app, build_parser().parse_args(["--role", "orchestrator", "--new", "--provider", "codex", "--model", MODEL]),
        )
        async with owned_app(created):
            record = created.loop._role_opened.record
            assert (record.role_id, record.name, record.generation) == (named, "orchestrator", 1)
            root = created.loop.store.session_id
        args = build_parser().parse_args(["--resume", other, "--provider", "codex"])
        app = await asyncio.to_thread(create_app, args)
        await stack.enter_async_context(owned_app(app))
        listing = (await app.slash_role("")).splitlines()
        assert f"role orchestrator · generation 1 · root {root[:8]} · 0 live lanes · no host" in listing
        app.resume_choices.role_opener = _bootstrap_opener(args, "role")
        # test-contract: seam the window swap; the role opens through the real --role bootstrap.
        monkeypatch.setattr(app, "request_exit", lambda: None)
        assert await app.slash_role("orchestrator") == "opening role orchestrator..."
        opened = app.resume_choices.take_opened()
        async with owned_app(opened):
            assert (opened.loop.store.session_id, opened.loop._role_opened.record.role_id) == (root, named)
        server = await _serve(stack, home, tmp_path)
        client = await _client(stack, server)
        reply = await await_or_fail(client.request(2, "role_open", {"role_id": "orchestrator"}), what="open by name")
        assert "error" not in reply, reply
        assert (reply["result"]["session"]["session_id"], reply["result"]["role_id"], reply["result"]["name"]) == (
            root, named, "orchestrator",
        )
        roles = {row["role_id"]: row for row in (await client.request(3, "state_roles", {}))["result"]["roles"]}
        assert (roles[named]["name"], roles[ROLE]["name"]) == ("orchestrator", None)
        bad = await client.request(4, "role_open", {"role_id": "Orchestrator"})
        assert bad["error"]["code"] == -32602, bad


async def test_serve_role_open_new_stages_a_successor_and_adopts_an_unknown_role(role_home, tmp_path):
    home, _, _, root, _, _, _ = role_home
    other = "e" * 32
    async with AsyncExitStack() as stack:
        server = await _serve(stack, home, tmp_path)
        client = await _client(stack, server)
        missing = await client.request(2, "role_open", {"role_id": other})
        assert "does not exist" in missing["error"]["message"], missing
        reply = await await_or_fail(client.request(3, "role_open", {"role_id": ROLE, "new": True}), what="new root")
        assert "error" not in reply, reply
        successor = reply["result"]["session"]["session_id"]
        assert successor != root and reply["result"]["took_over"] is None
        roles = {row["role_id"]: row for row in (await client.request(4, "state_roles", {}))["result"]["roles"]}
        assert (roles[ROLE]["current_root"], roles[ROLE]["generation"], roles[ROLE]["hosted_by"]) == (
            successor, 2, "this serve",
        )
        adopted = await await_or_fail(
            client.request(5, "role_open", {"role_id": other, "new": True}), what="adopt",
        )
        assert "error" not in adopted, adopted
        roles = {row["role_id"]: row for row in (await client.request(6, "state_roles", {}))["result"]["roles"]}
        assert (roles[other]["current_root"], roles[other]["generation"]) == (adopted["result"]["session"]["session_id"], 1)


async def test_new_replay_after_the_commit_opens_the_committed_root(role_home):
    _, manager, project, root, _, _, _ = role_home

    def open_new():
        target = host.role_target(manager, project, ROLE, new=True, switch_id="f" * 32)
        opened = open_root(manager, target.root_id, foreground=False, target=target)
        try:
            return target, opened.record
        finally:
            opened.close()

    first, committed = await asyncio.to_thread(open_new)
    assert first.switch is not None and committed.current_root == first.root_id != root
    # A second process replays the same `role_open {new, switch_id}` after the commit.
    replay, record = await asyncio.to_thread(open_new)
    assert (replay.root_id, replay.switch) == (first.root_id, None)
    assert (record.current_root, record.generation) == (committed.current_root, committed.generation)

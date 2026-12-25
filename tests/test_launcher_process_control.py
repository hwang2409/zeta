from __future__ import annotations

import asyncio
import os
import stat
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from tests.support.owned import await_or_fail, hang_guard
from zeta._unix_permissions import private_temp_parent
from zeta.core.session_execution import OwnerHint, SessionExecutionLease
from zeta.orchestrator_launcher.adapter import ProcessProof, live_birth
from zeta.orchestrator_launcher.process_control import request_stop, stop_endpoint


@pytest.mark.platform
@pytest.mark.asyncio
@pytest.mark.parametrize("lose_ack", (False, True))
async def test_cooperative_stop_fences_process_lease_and_generation(tmp_path, monkeypatch, lose_ack):
    async def stop(path, proof):
        return await await_or_fail(asyncio.to_thread(request_stop, path, proof, "sha256:" + "1" * 64), what="cooperative stop reply")

    calls = []
    if lose_ack:
        event_loop = asyncio.get_running_loop()
        send = event_loop.sock_sendall

        async def send_or_disconnect(peer, response):
            if response == b"s":
                raise BrokenPipeError
            await send(peer, response)

        # test-contract: seam lose only the acknowledgement after shutdown commits.
        monkeypatch.setattr(event_loop, "sock_sendall", send_or_disconnect)

    async def accept(receipt_id):
        calls.append(receipt_id)
        return len(calls) == 2

    directory = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        lease = SessionExecutionLease.acquire(directory, session_id="test", owner=OwnerHint("headless"))
        try:
            with TemporaryDirectory(dir=private_temp_parent()) as short:
                path = Path(short) / "stop.sock"
                birth = live_birth(os.getpid())
                assert birth is not None
                proof = ProcessProof(os.getpid(), birth, lease.epoch, 3)
                async with stop_endpoint(path, lease=lease, generation=3, accept=accept):
                    assert stat.S_IMODE(path.stat().st_mode) == 0o600
                    for wrong in (replace(proof, generation=2), replace(proof, pid=1),
                                  replace(proof, birth_token="0"),
                                  replace(proof, execution_epoch="f" * 32)):
                        assert await stop(path, wrong) == "unavailable"
                    assert not calls
                    assert await stop(path, proof) == "not_quiescent"
                    assert await stop(path, proof) == ("unavailable" if lose_ack else "signalled")
                    assert await stop(path, proof) == "unavailable"
                    assert calls == ["sha256:" + "1" * 64] * 2, "a committed stop must never re-enter shutdown after acknowledgement loss"
                assert not path.exists()
                assert await stop(path, proof) == "unavailable"
        finally:
            await asyncio.to_thread(lease.close)
    finally:
        os.close(directory)


@pytest.mark.platform
@pytest.mark.parametrize("transport", ("inherited", "rendezvous"))
@pytest.mark.parametrize("outcome", ("ok", "wrong_generation", "wrong_session", "commit_failed", "lease_retained", "lost_process", "lease_replaced"))
def test_handoff_adopts_only_committed_generation(tmp_path, monkeypatch, outcome, transport):
    import socket
    import subprocess
    import sys

    from zeta.core.session import SessionManager
    from zeta.core.session_execution import execution_owner_state
    from zeta.orchestrator_launcher.bootstrap import offer, rendezvous
    from zeta.storage_format import advance
    from zeta.tools._shared._external_identity import identity

    home = tmp_path / "home"
    advance(home, expected_epoch=0, target_epoch=32)
    surface = "headless" if transport == "inherited" else "tui"
    manager = SessionManager(home, owner_surface=surface)
    created = manager.create(provider="ollama", model="llama3.2", cwd=tmp_path, auto_project=False)
    session = created.metadata.session_id
    created.store.close()
    code = '''
import os
import socket
import sys
from pathlib import Path
from zeta.core.session import SessionManager
from zeta.core.session_execution import OwnerHint, SessionExecutionLease, SessionOwnedError
from zeta.orchestrator_launcher.bootstrap import adopt, connect_rendezvous
home, session, locator, parent, epoch, generation, surface = sys.argv[1:]

def prove(received):
    assert received == epoch

try:
    connection = socket.socket(fileno=int(locator)) if locator.isdecimal() else connect_rendezvous(Path(locator))
    manager = SessionManager(home, owner_surface=surface)
    with adopt(connection, sessions=manager.sessions_dir, session_id=session,
               surface=surface, generation=int(generation), expected_parent=int(parent), prove=prove):
        wrong_surface = "headless" if surface == "tui" else "tui"
        directory = os.open(manager.sessions_dir / session, os.O_RDONLY | os.O_DIRECTORY)
        try:
            try:
                wrong = SessionExecutionLease.acquire(directory, session_id=session, owner=OwnerHint(wrong_surface))
            except SessionOwnedError:
                pass
            else:
                wrong.close()
                raise AssertionError("wrong runtime surface retained the adopted lease")
        finally:
            os.close(directory)
        opened = manager.open(session)
        try:
            lease = opened.store.execution_lease
            assert lease.epoch == epoch
            lease.assert_owned()
            assert opened.metadata.session_id == session
        finally:
            opened.store.close()
except (OSError, ValueError):
    sys.exit(2)
'''
    owned_session = session
    if outcome == "wrong_session":
        unrelated = manager.create(provider="ollama", model="llama3.2", cwd=tmp_path, auto_project=False)
        owned_session = unrelated.metadata.session_id
        unrelated.store.close()
    directory = os.open(manager.sessions_dir / owned_session, os.O_RDONLY | os.O_DIRECTORY)
    try:
        lease = SessionExecutionLease.acquire(directory, session_id=owned_session, owner=OwnerHint(surface))
        try:
            with ExitStack() as stack:
                if transport == "inherited":
                    left, right = socket.socketpair()
                    stack.enter_context(left)
                    stack.enter_context(right)
                    locator, pass_fds = str(right.fileno()), (right.fileno(),)
                else:
                    private = stack.enter_context(TemporaryDirectory(dir=private_temp_parent()))
                    path = Path(private) / "start.sock"
                    accept = stack.enter_context(rendezvous(path))
                    locator, pass_fds = str(path), ()
                child = stack.enter_context(subprocess.Popen(
                    [sys.executable, "-c", code, str(home), session, locator, str(os.getpid()),
                     lease.epoch, "2" if outcome == "wrong_generation" else "1", surface], pass_fds=pass_fds,
                ))
                try:
                    if transport == "inherited":
                        right.close()
                    else:
                        def alive():
                            assert child.poll() is None, "rendezvous child exited before connecting"

                        left = stack.enter_context(accept(alive))
                        assert not path.exists()
                        with pytest.raises(OSError, match="already used"):
                            accept(alive)
                    process = identity(child.pid)
                    assert process is not None
                    commits = []

                    def commit(received):
                        assert received == lease.epoch
                        assert execution_owner_state(directory) is not None
                        commits.append(received)
                        if outcome == "commit_failed":
                            raise OSError("cannot commit start proof")
                        if outcome == "lost_process":
                            # test-contract: seam lose the OS process proof while the durable commit runs.
                            monkeypatch.setattr("zeta.orchestrator_launcher.bootstrap.identity", lambda _: None)

                    def transfer():
                        offer(left, lease, sessions=manager.sessions_dir, session_id=session, owner=OwnerHint(surface, child.pid),
                              generation=1, birth=process.birth, commit=commit, inherited=transport == "inherited")

                    if outcome == "ok":
                        transfer()
                        assert child.wait(timeout=hang_guard(10)) == 0
                        assert execution_owner_state(directory) is None
                    elif outcome in {"wrong_session", "lease_replaced"}:
                        from zeta.core.session_execution import (
                            RUNTIME_LEASE_NAME,
                            StaleSessionOwnerError,
                        )

                        if outcome == "lease_replaced":
                            path = manager.sessions_dir / session / RUNTIME_LEASE_NAME
                            path.rename(path.with_suffix(".replaced"))
                            path.touch(mode=0o600)
                        with pytest.raises(StaleSessionOwnerError):
                            transfer()
                        assert not commits
                        lease.assert_owned()
                        assert child.wait(timeout=hang_guard(10)) == 2
                    elif outcome == "lease_retained":
                        from zeta.core.session_execution import StaleSessionOwnerError

                        borrow = SessionExecutionLease.acquire(directory, session_id=session, owner=OwnerHint(surface))
                        try:
                            with pytest.raises(StaleSessionOwnerError):
                                transfer()
                            assert not commits
                            borrow.assert_owned()
                        finally:
                            borrow.close()
                        assert child.wait(timeout=hang_guard(10)) == 2
                    else:
                        with pytest.raises(OSError):
                            transfer()
                        assert child.wait(timeout=hang_guard(10)) == 2
                        assert execution_owner_state(directory) == ("owned" if outcome == "wrong_generation" else None)
                        assert len(commits) == (0 if outcome == "wrong_generation" else 1)
                finally:
                    if child.poll() is None:
                        child.kill()
        finally:
            lease.close()
    finally:
        os.close(directory)


@pytest.mark.platform
@pytest.mark.parametrize(("transport", "peer", "accepted"), (
    ("inherited", "launcher", True), ("inherited", "child", True), ("inherited", "other", False),
    ("rendezvous", "child", True), ("rendezvous", "launcher", False), ("rendezvous", "other", False),
))
def test_handoff_to_a_live_silent_child_fails_typed_without_signalling_it(tmp_path, monkeypatch, transport,
                                                                          peer, accepted):
    import socket
    import subprocess
    import threading

    from zeta.authority.wire import AuthorityRefusal
    from zeta.orchestrator_launcher import bootstrap
    from zeta.tools._shared._external_identity import identity

    # test-contract: seam shorten the fixed outer start limit so a silent child fails in about a second.
    monkeypatch.setattr(bootstrap, "_START_LIMIT", 1, raising=False)
    directory = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        lease = SessionExecutionLease.acquire(directory, session_id="test", owner=OwnerHint("headless"))
        try:
            left, right = socket.socketpair()
            with left, right, subprocess.Popen(["/bin/sleep", "60"], pass_fds=(right.fileno(),)) as child:
                try:
                    right.close()
                    process = identity(child.pid)
                    assert process is not None
                    reported = {"launcher": os.getpid(), "child": child.pid, "other": 1}[peer]
                    # test-contract: seam report the peer pid Darwin may observe for this socket.
                    monkeypatch.setattr(bootstrap, "_peer_pid", lambda _: reported)
                    outcome = []

                    def transfer():
                        try:
                            bootstrap.offer(left, lease, sessions=tmp_path, session_id="0" * 32,
                                            owner=OwnerHint("headless", child.pid), generation=1,
                                            birth=process.birth, commit=outcome.append,
                                            inherited=transport == "inherited")
                        except Exception as exc:  # noqa: BLE001 - asserted below
                            outcome.append(exc)

                    worker = threading.Thread(target=transfer, daemon=True)
                    worker.start()
                    worker.join(hang_guard(10))
                    assert not worker.is_alive(), "launcher waits forever on a live child that never sends"
                    failure, = outcome
                    if accepted:
                        assert isinstance(failure, AuthorityRefusal) and failure.code == "process_start_failed", \
                            f"a valid peer must reach the typed start failure, got {failure!r}"
                    else:
                        assert isinstance(failure, OSError) and "peer mismatch" in str(failure), \
                            f"an unproved peer must be refused, got {failure!r}"
                    assert left.fileno() == -1, "the launcher must close its end so the child sees EOF"
                    assert child.poll() is None, "the launcher must not signal the child"
                finally:
                    child.kill()
        finally:
            lease.close()
    finally:
        os.close(directory)


@pytest.mark.platform
@pytest.mark.parametrize("mode", ("zombie", "dead", "wrong_parent", "live_unidentified"))
def test_headless_start_reaps_exited_child_at_identity_check_and_refuses_live_unproved(tmp_path, monkeypatch, mode):
    import signal
    from types import SimpleNamespace

    from zeta.orchestrator_launcher import headless
    from zeta.orchestrator_launcher.adapter import StartTicket
    from zeta.orchestrator_launcher.headless import ResidentStartFailed
    from zeta.tools._shared._external_identity import Identity

    wrapper = tmp_path / "resident-wrapper"
    exits = mode in {"zombie", "dead"}
    script = 'echo "resident start failed" >&2\nexit 7\n' if exits else 'exec /bin/sleep 60\n'
    wrapper.write_text("#!/bin/sh\n" + script)
    wrapper.chmod(0o700)
    spawned = []

    def fake_identity(pid):
        spawned.append(pid)
        if mode == "zombie":
            return Identity(pid, pid, pid, (1,), os.getpid(), True)
        if mode == "wrong_parent":
            return Identity(pid, pid, pid, (1,), 1, False)
        return None

    # test-contract: seam report a deterministic identity outcome immediately after Popen.
    monkeypatch.setattr(headless, "identity", fake_identity)
    if mode == "live_unidentified":
        # test-contract: seam bound the reap wait when proving an unidentified live child is refused.
        monkeypatch.setattr(headless, "_HANDOFF_REAP_SECONDS", 0.05)

    directory = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        lease = SessionExecutionLease.acquire(directory, session_id="test", owner=OwnerHint("headless"))
        try:
            reservation = SimpleNamespace(home=tmp_path, device="receiver",
                                          commit=lambda *_: pytest.fail("must not commit"))
            ticket = StartTicket("sha256:" + "1" * 64, 1)
            failure = None
            try:
                # test-contract: seam exercise headless._start directly to test its identity-check failure path.
                headless._start(reservation, wrapper, tmp_path, "0" * 32, "p_" + "a" * 32, ticket, lease)
            except Exception as exc:  # noqa: BLE001 - asserted below
                failure = exc
            if exits:
                assert isinstance(failure, ResidentStartFailed) and failure.exit_code == 7, \
                    f"launcher did not report the child exit: {failure!r}"
                assert "resident start failed" in failure.stderr_tail
                assert isinstance(failure.__cause__, OSError)
            else:
                assert isinstance(failure, OSError) and not isinstance(failure, ResidentStartFailed), \
                    f"an unproved live child must be strictly refused, got {failure!r}"
                assert "launcher could not prove the child process" in str(failure)
        finally:
            for pid in spawned:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            lease.close()
    finally:
        os.close(directory)

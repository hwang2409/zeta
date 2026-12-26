"""Fake-only tests for the explicit Codex inbound route and child admission."""

import asyncio
import base64
import json
from pathlib import Path

import httpx
import pytest

from tests.support.credentials import named_account_credentials
from tests.support.owned import await_or_fail
from tests.support.processes import SPAWN_DEADLINE_SECONDS
from zeta.codex import JWT_AUTH_CLAIM
from zeta.oauth import OAuthTokens
from zeta.subscription_proxy.codex_command import run_codex
from zeta.subscription_proxy.runtime import ProxyRuntime

_BODY = (Path(__file__).parent / "fixtures/subscription_proxy/codex-ordinary-fixture.json").read_bytes()
_SSE = b'data: {"type":"response.created"}\n\ndata: {"type":"response.completed"}\n\ndata: [DONE]\n\n'


def _token(name):
    claims = base64.urlsafe_b64encode(json.dumps({JWT_AUTH_CLAIM: {"chatgpt_account_id": name}}).encode())
    return f"fake.{claims.decode().rstrip('=')}.fake"


async def _send(port, bearer, body, *, line=b"POST /v1/responses HTTP/1.1"):
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        headers = f"Host: 127.0.0.1:{port}\r\nAuthorization: Bearer {bearer}\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
        writer.write(line + b"\r\n" + headers.encode() + body)
        await writer.drain()
        return await await_or_fail(reader.read(), what="fake proxy exchange")
    finally:
        writer.close()
        await writer.wait_closed()


class _Cleanup:
    def settle(self):
        pass

    def cleanup(self):
        pass

    def deactivate(self):
        pass


@pytest.mark.asyncio
async def test_codex_raw_wire_is_bound_before_auth_and_never_forwards_inbound_headers(tmp_path, monkeypatch):
    monkeypatch.setenv("ZETA_ACCOUNT_HOME", str(tmp_path))
    creds = named_account_credentials(tmp_path, "codex", "fixture")
    creds.save(OAuthTokens(_token("fixture-id"), "synthetic-refresh", 4_000_000_000))
    named_account_credentials(tmp_path, "codex", "other").save(OAuthTokens(_token("other-id"), "other-refresh", 4_000_000_000))
    seen = []

    def upstream(request):
        seen.append(request)
        return httpx.Response(200, headers={
            "Content-Type": "text/event-stream", "Set-Cookie": "synthetic=must-not-return; Path=/",
        }, content=_SSE)

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        runtime = ProxyRuntime(tmp_path, _codex_account=creds.account, _codex_client=client)
        try:
            port, bearer = await runtime.bind_codex()
            await runtime.admit_codex()
            assert not list(tmp_path.glob("run/subscription-proxy.*.json"))
            assert b'"code":"local_auth"' in await _send(port, "wrong-fake-bearer", _BODY)
            assert b'"code":"invalid_request"' in await _send(port, bearer, _BODY.replace(b"codex:fixture/", b"codex:other/"))
            assert b'"code":"invalid_request"' in await _send(port, bearer, _BODY, line=b"POST /v1/responses?x=1 HTTP/1.1")
            assert seen == []
            response = await _send(port, bearer, _BODY)
            assert response == b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n" + _SSE
            assert await _send(port, bearer, _BODY) == response
            assert len(seen) == 2
            for sent in seen:
                assert set(sent.headers) - {"host", "content-length", "connection"} == {
                    "accept", "authorization", "chatgpt-account-id", "content-type", "originator",
                    "openai-beta", "user-agent", "session-id",
                }
            request = seen[0]
            assert str(request.url) == "https://chatgpt.com/backend-api/codex/responses"
            assert request.headers["authorization"] == f"Bearer {_token('fixture-id')}"
            assert request.headers["chatgpt-account-id"] == "fixture-id"
            assert bearer.encode() not in request.content
            assert request.content == _BODY.replace(b'"codex:fixture/gpt-5.6-luna"', b'"gpt-5.6-luna"', 1)
        finally:
            cleanup = _Cleanup()
            await runtime.close_codex(cleanup, cleanup, cleanup)


@pytest.mark.asyncio
async def test_sse_flushes_each_small_event_before_upstream_finishes(tmp_path, monkeypatch):
    monkeypatch.setenv("ZETA_ACCOUNT_HOME", str(tmp_path))
    creds = named_account_credentials(tmp_path, "codex", "fixture")
    creds.save(OAuthTokens(_token("fixture-id"), "synthetic-refresh", 4_000_000_000))
    first, rest = _SSE.split(b"\n\n", 1)
    first += b"\n\n"
    continue_stream = asyncio.Event()

    class FakeStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield first
            await await_or_fail(continue_stream.wait(), what="downstream first-event acknowledgement")
            yield rest

    def upstream(_request):
        return httpx.Response(200, headers={"Content-Type": "text/event-stream", "Transfer-Encoding": "chunked"},
                              stream=FakeStream())

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        runtime = ProxyRuntime(tmp_path, _codex_account=creds.account, _codex_client=client)
        writer = None
        try:
            port, bearer = await runtime.bind_codex()
            await runtime.admit_codex()
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            headers = f"Host: 127.0.0.1:{port}\r\nAuthorization: Bearer {bearer}\r\nContent-Type: application/json\r\nContent-Length: {len(_BODY)}\r\n\r\n"
            writer.write(b"POST /v1/responses HTTP/1.1\r\n" + headers.encode() + _BODY)
            await writer.drain()
            await await_or_fail(reader.readuntil(b"\r\n\r\n"), what="downstream headers")
            async with asyncio.timeout(1):  # test-contract: latency require delivery before upstream advances
                assert await reader.readexactly(len(first)) == first
            continue_stream.set()
            assert await await_or_fail(reader.read(), what="remaining SSE frames") == rest
        finally:
            continue_stream.set()
            if writer is not None:
                writer.close()
                await writer.wait_closed()
            cleanup = _Cleanup()
            await runtime.close_codex(cleanup, cleanup, cleanup)


@pytest.mark.asyncio
async def test_windows_refuses_before_executable_account_or_child(monkeypatch, capsys):
    def forbidden(*args):
        pytest.fail("Windows refusal must happen before this seam")

    # test-contract: seam check that unsupported platforms never open the configured home.
    monkeypatch.setattr("zeta.subscription_proxy.codex_command.env_home", forbidden)
    assert await run_codex(["--account", "codex:fixture", "--"], _platform=lambda: "win32", _child=forbidden) == 2
    assert capsys.readouterr().err == "codex_platform_unsupported\n"


@pytest.mark.parametrize(("platform", "magic"), [("darwin", b"\xcf\xfa\xed\xfe"), ("linux", b"\x7fELF")])
def test_option_d_checks_native_format_and_full_digest(platform, magic, tmp_path, monkeypatch):
    import hashlib

    from zeta.config.settings import CodexProxyConfig
    from zeta.subscription_proxy import codex_child

    executable = tmp_path.resolve() / "fake-codex"
    data = magic + b"synthetic binary; must never execute"
    executable.write_bytes(data)
    executable.chmod(0o700)
    # test-contract: seam pytest temp ancestors may be group-writable; retain real leaf checks.
    monkeypatch.setattr(codex_child, "_trusted", lambda info: info.st_uid in {0, codex_child.os.geteuid()})
    config = CodexProxyConfig(str(executable), hashlib.sha256(data).hexdigest(), "0.172.0")
    codex_child.admit_executable(config, platform)
    executable.write_bytes(data + b"changed")
    with pytest.raises(codex_child.CodexStartupError) as refused:
        codex_child.admit_executable(config, platform)
    assert refused.value.code == "codex_executable_mismatch"
    executable.unlink()
    executable.symlink_to(tmp_path)
    with pytest.raises(codex_child.CodexStartupError) as refused:
        codex_child.admit_executable(config, platform)
    assert refused.value.code == "codex_executable_untrusted"


def test_child_environment_is_identical_and_scrubbed(monkeypatch, tmp_path):
    from zeta.subscription_proxy.codex_child import child_environment, parse_arguments

    monkeypatch.setenv("HOME", "/synthetic-parent-home")
    monkeypatch.setenv("CODEX_HOME", "/synthetic-parent-codex-home")
    monkeypatch.setenv("HTTPS_PROXY", "http://invalid.test")
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-key")
    monkeypatch.setenv("LD_PRELOAD", "synthetic-library")
    env = child_environment(tmp_path)
    assert env["HOME"] == env["CODEX_HOME"] == str(tmp_path)
    assert {"HTTPS_PROXY", "OPENAI_API_KEY", "LD_PRELOAD"}.isdisjoint(env)
    args = parse_arguments(["--no-alt-screen", "-C", "synthetic-directory", "--", "resume"])
    assert args.argv("/synthetic/fake-codex", tmp_path) == [
        "/synthetic/fake-codex", "--strict-config", "--no-daemon", "--cd", str(tmp_path), "--no-alt-screen", "--", "resume",
    ]


@pytest.mark.asyncio
async def test_auth_retry_uses_new_durable_generation_without_refresh(tmp_path, monkeypatch):
    monkeypatch.setenv("ZETA_ACCOUNT_HOME", str(tmp_path))
    creds = named_account_credentials(tmp_path, "codex", "fixture")
    first, second = _token("fake-initial"), _token("fake-rotated")
    creds.save(OAuthTokens(first, "fake-refresh", 4_000_000_000))
    attempts = []

    async def upstream(request):
        assert request.url.path == "/backend-api/codex/responses"
        attempts.append(request.headers["authorization"])
        if len(attempts) == 1:
            await asyncio.to_thread(creds.save, OAuthTokens(second, "fake-refresh-rotated", 4_000_000_000))
        return httpx.Response(401, content=b"synthetic upstream body must not escape")

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        runtime = ProxyRuntime(tmp_path, _codex_account=creds.account, _codex_client=client)
        try:
            port, bearer = await runtime.bind_codex()
            await runtime.admit_codex()
            response = await _send(port, bearer, _BODY)
            assert attempts == [f"Bearer {first}", f"Bearer {second}"]
            assert response.endswith(b'{"error":{"code":"account_auth","message":"Codex account authentication failed."}}\n')
        finally:
            cleanup = _Cleanup()
            await runtime.close_codex(cleanup, cleanup, cleanup)


@pytest.mark.asyncio
@pytest.mark.parametrize("published", [False, True])
async def test_cli_stop_only_extends_for_durably_visible_saving(tmp_path, monkeypatch, capsys, published):
    from dataclasses import replace
    from types import SimpleNamespace

    from zeta.accounts.home import RefreshAttemptSnapshot, RefreshStopSnapshot
    from zeta.subscription_proxy import runtime as module

    clock = SimpleNamespace(now=100.0)
    times = SimpleNamespace(monotonic=lambda: clock.now, monotonic_ns=lambda: int(clock.now * module.NS))
    monkeypatch.setattr(module, "time", times)
    attempt = RefreshAttemptSnapshot(7, "saving", 100.0, 147.0)
    basis = RefreshStopSnapshot(100.0, (attempt,), 1)
    current = basis
    waits = []
    receipt = object()

    class Homes:
        def begin_stop(self, *, close_request_admission):
            close_request_admission()
            return basis

        def refresh_publication_state(self, snapshot):
            assert snapshot is basis
            return current

        async def close_until(self, snapshot, deadline):
            nonlocal current
            assert snapshot is basis
            waits.append(deadline)
            current = replace(basis, attempts=(replace(attempt, phase="published"),), pending_count=0)
            return current

    class Status(_Cleanup):
        def prepare_saving(self, *, visible_after_ns, deadline_ns):
            assert visible_after_ns == 110 * module.NS
            assert deadline_ns == 147 * module.NS
            clock.now = 110.0
            return receipt

        def snapshot_receipt(self, value):
            assert value is receipt
            return "published" if published else "pending"

    runtime = ProxyRuntime(tmp_path)
    # test-contract: seam supply the exact owner snapshot and observe what the foreground stop consumes.
    monkeypatch.setattr(runtime, "_homes", Homes())
    cleanup = _Cleanup()
    async def settled_before_election(*args):
        return True

    # test-contract: seam keep real child/filesystem cleanup out of the injected clock.
    monkeypatch.setattr(runtime, "_close_codex_runtime", settled_before_election)
    result = await runtime.close_codex(cleanup, Status(), cleanup)
    assert result is published
    assert waits == ([111.0] if published else [])
    assert capsys.readouterr().err.splitlines()[0] == (
        "subscription proxy: saving Codex token, up to 37s"
        if published else "Codex token save failed or result unknown; re-login required"
    )


@pytest.mark.parametrize(("output", "error", "code", "denied_signal"), [
    (b"codex-cli 0.172.0\n", b"", None, None),
    (b"codex-cli 0.172.0\n", b"warning\n", "codex_version_mismatch", None),
    (b"x" * 4097, b"", "codex_version_probe_failed", None),
    (b"x" * 4097, b"", "codex_version_probe_failed", "SIGTERM"),
    (b"x" * 4097, b"", "codex_version_probe_failed", "SIGKILL"),
    (None, b"", None, None),
], ids=["exact", "stderr", "overflow", "term-eperm", "kill-eperm", "main-sigterm"])
def test_child_reaps_fake_probe_and_main_processes(tmp_path, monkeypatch, output, error, code, denied_signal):
    import errno
    import os
    import signal
    import subprocess
    import sys
    import termios

    from zeta.config.settings import CodexProxyConfig
    from zeta.subscription_proxy import codex_child

    processes = []
    terminal = []
    fake_path = "/synthetic/never-executable"
    env = {"HOME": str(tmp_path), "CODEX_HOME": str(tmp_path)}
    tty, peer = os.pipe()
    open_file = os.open

    def open_tty(path, flags, *args, **kwargs):
        return os.dup(tty) if path == "/dev/tty" else open_file(path, flags, *args, **kwargs)

    def popen(argv, **kwargs):
        if output is None:
            assert argv == [fake_path, "--strict-config", "--no-daemon"]
            assert kwargs["cwd"] == tmp_path
        else:
            assert argv == [fake_path, "--version"]
        assert kwargs["env"] == env
        script = "import signal; signal.pause()" if output is None else (
            f"import os; os.write(1, {output!r}); os.write(2, {error!r})"
        )
        if denied_signal is not None:
            script += "; import signal; signal.pause()"
            if denied_signal == "SIGKILL":
                script = "import signal; signal.signal(signal.SIGTERM, signal.SIG_IGN); " + script
        process = subprocess.Popen([sys.executable, "-I", "-S", "-c", script], **kwargs)
        processes.append(process)
        return process

    if denied_signal is not None:
        killpg = os.killpg

        def deny_group_signal(pid, signum):
            if signum == getattr(signal, denied_signal):
                assert pid == processes[0].pid
                raise PermissionError(errno.EPERM, "group signal denied")
            killpg(pid, signum)

        # test-contract: seam inject Darwin's group error; keep the PID signal and wait real.
        monkeypatch.setattr(os, "killpg", deny_group_signal)

    # test-contract: seam fake only tty syscalls; retain real pipe, process group, and reap.
    monkeypatch.setattr(os, "open", open_tty)
    monkeypatch.setattr(os, "tcgetpgrp", lambda fd: os.getpgrp())
    monkeypatch.setattr(os, "tcsetpgrp", lambda fd, group: terminal.append(("foreground", group)))
    monkeypatch.setattr(os, "isatty", lambda fd: True)
    monkeypatch.setattr(termios, "tcgetattr", lambda fd: [])
    monkeypatch.setattr(termios, "tcsetattr", lambda fd, mode, attrs: terminal.append(("restore", attrs)))
    # test-contract: seam substitute only the checked executable; static checks have separate behavior tests.
    monkeypatch.setattr(codex_child, "admit_executable", lambda config, platform: None)
    owner = None
    try:
        owner = codex_child.CodexChildOwner(
            CodexProxyConfig(fake_path, "0" * 64, "0.172.0"), sys.platform, _popen=popen,
        )
        if output is None:
            owner.start(codex_child.parse_arguments([]), tmp_path, env)
            process, = processes
            owner.settle()
            assert process.returncode == -signal.SIGTERM
            assert terminal == [("foreground", process.pid), ("foreground", os.getpgrp()), ("restore", [])]
        elif code is None:
            owner.probe(tmp_path, env)
        else:
            with pytest.raises(codex_child.CodexStartupError) as refused:
                owner.probe(tmp_path, env)
            assert refused.value.code == code
        assert len(processes) == 1
        with pytest.raises(ChildProcessError):
            os.waitpid(processes[0].pid, os.WNOHANG)
        if denied_signal is not None:
            assert processes[0].returncode == -getattr(signal, denied_signal)
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)
        if owner is not None:
            owner.settle()
        os.close(tty)
        os.close(peer)


@pytest.mark.parametrize("renamed", [False, True])
def test_status_lease_clears_with_blocked_daemon(tmp_path, monkeypatch, renamed):
    import os
    import stat
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from types import SimpleNamespace

    from zeta.subscription_proxy import status

    tmp_path.chmod(0o700)
    owner = status.CodexProcessStatusOwner(tmp_path)
    tick = 100 * status.NS
    monkeypatch.setattr(status, "time", SimpleNamespace(monotonic_ns=lambda: tick))
    arrived, release, completed = Event(), Event(), Event()
    sweep_entered, sweep_release, sweep_done = Event(), Event(), Event()
    folder, = (tmp_path / "run" / "subscription-proxy-status").iterdir()
    inode = folder.stat().st_ino
    fsync = os.fsync
    names, remove = status._names, status._remove
    publish = owner._publish

    def stall(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode) == renamed and not arrived.is_set():
            arrived.set()
            assert release.wait(5)
        fsync(fd)

    def observe(*args):
        try:
            publish(*args)
        finally:
            completed.set()

    def pause_sweep(fd, limit):
        if os.fstat(fd).st_ino == inode:
            sweep_entered.set()
            assert sweep_release.wait(5)
        return names(fd, limit)

    def observe_sweep(*args):
        try:
            remove(*args)
        finally:
            sweep_done.set()

    # test-contract: seam hold the real cleanup probe while two readers check the lease.
    monkeypatch.setattr(status, "_names", pause_sweep)
    # test-contract: seam join the paused cleanup only in test teardown.
    monkeypatch.setattr(status, "_remove", observe_sweep)
    # test-contract: seam block file fsync before rename or directory fsync after rename.
    monkeypatch.setattr(status.os, "fsync", stall)
    # test-contract: seam join the deliberately blocked worker only in test teardown.
    monkeypatch.setattr(owner, "_publish", observe)

    async def begin():
        return owner.prepare_saving(visible_after_ns=tick + status.NS, deadline_ns=tick + 2 * status.NS)

    try:
        receipt = asyncio.run(begin())
        assert arrived.wait(5)
        assert owner.snapshot_receipt(receipt) == "pending"
        assert (folder / "status.json").exists() is renamed
        tick += status.NS
        owner.deactivate()
        assert not completed.is_set()
        assert sweep_entered.wait(5)
        with ThreadPoolExecutor(max_workers=2) as readers:
            reads = [readers.submit(status.read_process_status, tmp_path) for _ in range(2)]
            assert [lookup.result(timeout=5) for lookup in reads] == [None, None]
    finally:
        release.set()
        sweep_release.set()
        owner.deactivate()
        assert completed.wait(5)
        assert sweep_done.wait(5)
    assert owner.snapshot_receipt(receipt) == "failed"
    assert status.read_process_status(tmp_path) is None


def test_status_restart_sweep_bounds_dead_entries_and_ignores_fifo(tmp_path, monkeypatch):
    import os

    from zeta.subscription_proxy import status

    tmp_path.chmod(0o700)
    root = tmp_path / "run" / "subscription-proxy-status"
    root.parent.mkdir(mode=0o700)
    root.mkdir(mode=0o700)
    nonce = "a" * 32
    fifo_dir = root / f"800000000-{nonce}"
    fifo_dir.mkdir(mode=0o700)
    fifo = fifo_dir / "active.lock"
    os.mkfifo(fifo, 0o600)
    entries = [root / f"{pid}-{nonce}" for pid in range(800000001, 800000041)]
    for entry in entries:
        entry.mkdir(mode=0o700)
        for name in ("active.lock", "status.json", f".status.{nonce}.tmp"):
            path = entry / name
            path.write_bytes(b"synthetic stale junk")
            path.chmod(0o600)

    identity = status._identity

    def fake_identity(pid, start_nonce):
        if 800000000 <= pid <= 800000040:
            raise ProcessLookupError
        return identity(pid, start_nonce)

    # test-contract: seam the synthetic PIDs are dead; use the real owner identity and directory operations.
    monkeypatch.setattr(status, "_identity", fake_identity)
    owner = status.CodexProcessStatusOwner(tmp_path)
    try:
        assert fifo.exists()
        assert 1 <= sum(not entry.exists() for entry in entries) <= 32
        assert status.read_process_status(tmp_path) is None
    finally:
        owner.deactivate()


@pytest.mark.asyncio
async def test_codex_transport_spends_one_retry_for_connect_or_http_status(tmp_path, monkeypatch):
    monkeypatch.setenv("ZETA_ACCOUNT_HOME", str(tmp_path))
    creds = named_account_credentials(tmp_path, "codex", "fixture")
    creds.save(OAuthTokens(_token("fake-account"), "fake-refresh", 4_000_000_000))
    attempts = []
    reads = []

    class ErrorBody(httpx.AsyncByteStream):
        async def __aiter__(self):
            reads.append(True)
            yield b"synthetic upstream body must not escape"

    def upstream(request):
        attempts.append(request.headers["session-id"])
        if len(attempts) == 1:
            raise httpx.ConnectError("synthetic connection refused", request=request)
        return httpx.Response(503, headers={"transfer-encoding": "chunked"}, stream=ErrorBody())

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        runtime = ProxyRuntime(tmp_path, _codex_account=creds.account, _codex_client=client)
        try:
            port, bearer = await runtime.bind_codex()
            await runtime.admit_codex()
            response = await _send(port, bearer, _BODY)
            assert len(attempts) == 2 and attempts[0] == attempts[1]
            assert reads == [True]
            assert response.endswith(b'{"error":{"code":"upstream_unavailable","message":"Codex service is unavailable."}}\n')
        finally:
            cleanup = _Cleanup()
            await runtime.close_codex(cleanup, cleanup, cleanup)


@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_child_restores_terminal_before_parent_suspend_and_rehands_it_after_continue(tmp_path, monkeypatch, platform):
    import os
    import signal
    import termios
    from types import SimpleNamespace

    from zeta.config.settings import CodexProxyConfig
    from zeta.subscription_proxy import codex_child

    parent_group, child_group = 201, 202
    events = []
    attributes = ["original terminal state"]
    tty, peer = os.openpty()
    words = iter(((signal.SIGTSTP << 8) | 0x7f, 7 << 8))
    child = SimpleNamespace(pid=child_group, returncode=None)

    def foreground(fd, group):
        assert signal.SIGTTOU in signal.pthread_sigmask(signal.SIG_BLOCK, set())
        events.append(("foreground", group))

    def restore(fd, when, attrs):
        assert when == termios.TCSANOW and attrs is attributes
        assert signal.SIGTTOU in signal.pthread_sigmask(signal.SIG_BLOCK, set())
        events.append(("restore", parent_group))

    def wait(pid, flags):
        assert pid == child_group and flags == os.WNOHANG | os.WUNTRACED
        return pid, next(words)

    # test-contract: seam record job-control syscalls without suspending the test runner.
    with monkeypatch.context() as calls:
        opens = os.open
        calls.setattr(os, "open", lambda path, flags: os.dup(peer) if path == "/dev/tty" else opens(path, flags))
        calls.setattr(os, "isatty", lambda fd: True)
        calls.setattr(os, "getpgrp", lambda: parent_group)
        calls.setattr(os, "tcgetpgrp", lambda fd: parent_group)
        calls.setattr(os, "tcsetpgrp", foreground)
        calls.setattr(os, "waitpid", wait)
        calls.setattr(os, "kill", lambda pid, sig: events.append(("suspend", pid, sig)))
        calls.setattr(os, "killpg", lambda pid, sig: events.append(("continue", pid, sig)))
        calls.setattr(termios, "tcgetattr", lambda fd: attributes)
        calls.setattr(termios, "tcsetattr", restore)
        calls.setattr(codex_child, "admit_executable", lambda config, platform: None)
        config = CodexProxyConfig("/synthetic/never-executable", "0" * 64, "0.172.0")
        owner = codex_child.CodexChildOwner(config, platform, _popen=lambda *args, **kwargs: child)
        try:
            before = signal.pthread_sigmask(signal.SIG_BLOCK, set())
            owner.start(codex_child.parse_arguments([]), tmp_path, {})
            assert owner.status() is None
            assert owner.status() == owner.status() == 7
            assert signal.pthread_sigmask(signal.SIG_BLOCK, set()) == before
        finally:
            owner.settle()
            os.close(peer)
            os.close(tty)
    assert child.returncode == 7
    assert events == [
        ("foreground", child_group), ("foreground", parent_group), ("restore", parent_group),
        ("suspend", os.getpid(), signal.SIGTSTP), ("continue", child_group, signal.SIGCONT),
        ("foreground", child_group), ("foreground", parent_group), ("restore", parent_group),
    ]


def test_private_home_config_and_cleanup_use_open_directory_identity(tmp_path, monkeypatch):
    import stat
    import tempfile
    import tomllib

    from zeta.accounts.registry import AccountId
    from zeta.subscription_proxy.codex_command import _configure, _PrivateHome

    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(tmp_path))
    private = _PrivateHome()
    moved = tmp_path / "moved-private"
    try:
        assert stat.S_IMODE(private.root.stat().st_mode) == 0o700
        private.root.rename(moved)
        private.root.mkdir()
        sentinel = private.root / "outside"
        sentinel.write_text("synthetic directory must survive failed cleanup")
        _configure(private, AccountId("codex", "fixture"), 12345, "synthetic-loopback-bearer")
        assert sorted(path.name for path in moved.iterdir()) == ["config.toml", "models.json"]
        assert all(stat.S_IMODE(path.stat().st_mode) == 0o600 for path in moved.iterdir())
        cfg = tomllib.loads((moved / "config.toml").read_text())
        assert cfg["model"] == "codex:fixture/gpt-5.6-luna"
        assert not (private.root / "config.toml").exists()
    finally:
        with pytest.raises(OSError, match="private home identity changed"):
            private.cleanup()
    assert sentinel.read_text() == "synthetic directory must survive failed cleanup"


def test_controlling_pty_returns_to_parent_after_fake_child(tmp_path):
    import os
    import subprocess
    import sys

    helper = '''
import fcntl, os, subprocess, sys, termios, time
from pathlib import Path
from zeta.config.settings import CodexProxyConfig
from zeta.subscription_proxy import codex_child

fcntl.ioctl(0, termios.TIOCSCTTY, 0)
original = termios.tcgetattr(0)
read, write = os.pipe()
child_code = """
import os, sys, termios
fd = int(sys.argv[1])
assert os.read(fd, 1) == b'!'
os.close(fd)
assert os.tcgetpgrp(0) == os.getpgrp()
current = termios.tcgetattr(0)
current[3] ^= termios.ECHO
termios.tcsetattr(0, termios.TCSANOW, current)
sys.exit(7)
"""

def fake(_argv, **kwargs):
    return subprocess.Popen([sys.executable, '-c', child_code, str(read)], pass_fds=(read,), **kwargs)

codex_child.admit_executable = lambda config, platform: None
config = CodexProxyConfig('/synthetic/never-executable', '0' * 64, '0.172.0')
owner = codex_child.CodexChildOwner(config, sys.platform, _popen=fake)
try:
    owner.start(codex_child.parse_arguments([]), Path.cwd(), {})
    os.write(write, b'!')
    end = time.monotonic() + 3
    result = owner.status()
    while result is None and time.monotonic() < end:
        time.sleep(.01)
        result = owner.status()
    assert result == 7, result
    assert termios.tcgetattr(0)[3] != original[3]
finally:
    owner.settle()
    os.close(read)
    os.close(write)
assert os.tcgetpgrp(0) == os.getpgrp()
assert termios.tcgetattr(0) == original
'''
    primary, tty = os.openpty()
    try:
        with subprocess.Popen(
            [sys.executable, "-c", helper], cwd=tmp_path, stdin=tty, stdout=tty, stderr=tty,
            start_new_session=True,
        ) as process:
            try:
                result = process.wait(timeout=SPAWN_DEADLINE_SECONDS)
            finally:
                if process.returncode is None:
                    process.kill()
        if result:
            os.set_blocking(primary, False)
            diagnostic = os.read(primary, 4096).decode(errors="replace")
            pytest.fail(diagnostic)
    finally:
        os.close(tty)
        os.close(primary)


@pytest.mark.asyncio
@pytest.mark.parametrize(("failure", "status", "diagnostic"), [
    ("invalid-header", 502, '{"stage":"upstream","upstream_status":500}'),
    ("invalid-header-200", 502, '{"stage":"local","reason":"stream_parse","upstream_status":200}'),
    ("exception", 500, '{"stage":"local","reason":"internal"}'),
    ("close-exception", 500, '{"stage":"upstream","upstream_status":500}'),
    ("upstream-500", 503, '{"stage":"upstream","upstream_status":500}'),
    ("invalid-stream", 200, '{"stage":"local","reason":"stream_parse","upstream_status":200}'),
])
async def test_codex_failure_diagnostics(tmp_path, monkeypatch, capsys, failure, status, diagnostic):
    monkeypatch.setenv("ZETA_ACCOUNT_HOME", str(tmp_path))
    creds = named_account_credentials(tmp_path, "codex", "fixture")
    creds.save(OAuthTokens(_token("fixture-id"), "synthetic-refresh", 4_000_000_000))

    class Body(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"body-canary"

        async def aclose(self):
            raise RuntimeError("close-canary")

    def upstream(request):
        if failure == "exception":
            raise RuntimeError("exception-canary")
        if failure == "invalid-stream":
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b"data: body-canary\n\n")
        if failure == "invalid-header-200":
            return httpx.Response(200, headers={"Content-Encoding": "bad"}, content=b"body-canary")
        if failure == "close-exception":
            return httpx.Response(500, headers={"Content-Length": "11"}, stream=Body())
        return httpx.Response(500, headers={"Content-Encoding": "bad"} if failure == "invalid-header" else {},
                              content=b"body-canary")

    async with httpx.AsyncClient(transport=httpx.MockTransport(upstream)) as client:
        proxy = ProxyRuntime(tmp_path, _codex_account=creds.account, _codex_client=client)
        try:
            port, bearer = await proxy.bind_codex()
            await proxy.admit_codex()
            reply = await _send(port, bearer, _BODY)
        finally:
            cleanup = _Cleanup()
            await proxy.close_codex(cleanup, cleanup, cleanup)
    assert reply.startswith(f"HTTP/1.1 {status} ".encode())
    stderr = capsys.readouterr().err
    assert "canary" not in stderr + reply.decode()
    assert f"subscription proxy failure: {diagnostic}\n" in stderr

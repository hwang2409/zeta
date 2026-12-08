from __future__ import annotations

import asyncio
import os
import socket
from pathlib import Path

import pytest

from zeta.remote.descriptor import (
    Descriptor,
    DescriptorError,
    publish,
    socket_path,
    validate,
)


def test_descriptor_rejects_missing_socket(tmp_path: Path) -> None:
    descriptor = Descriptor(str(tmp_path / "missing.sock"), "session", os.getpid())
    path = publish(tmp_path, descriptor)
    with pytest.raises(DescriptorError):
        validate(path)


def test_long_non_ascii_display_fields_round_trip() -> None:
    descriptor = Descriptor("/tmp/a.sock", "session", 1, name="名" * 60, cwd="/" + "あ" * 200, model="模" * 100)
    decoded = Descriptor.decode(descriptor.encode())
    assert decoded.cwd and "/あ".startswith(decoded.cwd[:2])
    assert all(len(value.encode()) <= 256 for value in (decoded.name, decoded.cwd, decoded.model))


def test_descriptor_rejects_permissive_descriptor(tmp_path: Path) -> None:
    directory = tmp_path / "run" / "remote"
    directory.mkdir(parents=True)
    path = directory / "session.json"
    path.write_bytes(Descriptor("/tmp/no.sock", "session", os.getpid()).encode())
    os.chmod(path, 0o644)
    with pytest.raises(DescriptorError):
        validate(path)


@pytest.mark.asyncio
async def test_stale_probe_runs_off_loop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from zeta.remote.host import ObserverHost
    from zeta.runtime.foreground_events import ForegroundEventPublisher
    from zeta.server.runtime import ServerRuntime

    path = socket_path(tmp_path, "session")
    path.parent.mkdir(mode=0o700, exist_ok=True)
    stale = socket.socket(socket.AF_UNIX)
    stale.bind(str(path))
    stale.close()
    import threading

    threads: list[threading.Thread] = []
    import zeta.remote.host as host_module

    original = host_module.create_observer_socket

    def checked(path: Path) -> tuple[socket.socket, tuple[int, int]]:
        threads.append(threading.current_thread())
        return original(path)

    monkeypatch.setattr(host_module, "create_observer_socket", checked)
    host = ObserverHost(
        home=tmp_path,
        session_id="session",
        runtime=ServerRuntime(tmp_path, provider="codex", model="gpt-5"),
        publisher=ForegroundEventPublisher(),
    )
    await host.start()
    try:
        assert threads and threads[0] is not threading.main_thread()
        await host.start()
        assert host._server is not None
    finally:
        await host.close()


@pytest.mark.asyncio
async def test_cancelled_start_releases_socket_bound_off_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """TUI shutdown cancels a pending start; the socket its worker thread binds is released."""
    import threading

    import zeta.remote.host as host_module
    from tests.support.owned import await_or_fail
    from zeta.remote.host import ObserverHost
    from zeta.runtime.foreground_events import ForegroundEventPublisher
    from zeta.server.runtime import ServerRuntime

    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()
    bound = threading.Event()
    original = host_module.create_observer_socket

    def gated(path: Path) -> tuple[socket.socket, tuple[int, int]]:
        loop.call_soon_threadsafe(entered.set)
        release.wait(10)
        try:
            return original(path)
        finally:
            bound.set()

    monkeypatch.setattr(host_module, "create_observer_socket", gated)
    runtime = ServerRuntime(tmp_path, provider="codex", model="gpt-5")
    publisher = ForegroundEventPublisher()
    host = ObserverHost(home=tmp_path, session_id="session", runtime=runtime, publisher=publisher)
    start = asyncio.create_task(host.start())
    try:
        await await_or_fail(entered.wait(), what="observer socket preparation")
        start.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await await_or_fail(start, what="cancelled observer start")
        assert bound.is_set(), "cancelled start returned before its worker thread finished"
        assert not host.socket.exists(), "cancelled start left its bound socket behind"
    finally:
        release.set()
        start.cancel()
        await asyncio.wait_for(asyncio.gather(start, return_exceptions=True), 10)
        await host.close()
        publisher.close()
        await runtime.close()


@pytest.mark.asyncio
async def test_probe_stops_when_peer_closes_and_ignores_notifications(tmp_path: Path) -> None:
    from zeta.remote.bridge import _probe_state

    path = socket_path(tmp_path, "session")
    path.parent.mkdir(mode=0o700, exist_ok=True)
    server = await asyncio.start_unix_server(lambda reader, writer: _probe_peer(reader, writer), path)
    try:
        descriptor = Descriptor(str(path), "session", os.getpid())
        assert await asyncio.wait_for(asyncio.to_thread(_probe_state, descriptor), 10) == (None, "running")
    finally:
        server.close()
        await server.wait_closed()


# test-contract: transport raw socket peer is required to exercise probe framing and eof.
async def _probe_peer(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        # test-contract: transport raw socket peer is required to exercise probe framing and eof.
        await reader.readline()
        writer.write(b'{"jsonrpc":"2.0","method":"event","params":{}}\n')
        writer.write(b'{"jsonrpc":"2.0","id":1,"result":{}}\n')
        await writer.drain()
        # test-contract: transport raw socket peer is required to exercise probe framing and eof.
        await reader.readline()
        writer.write(b'{"jsonrpc":"2.0","id":2,"result":{"state":"tool"}}\n')
        await writer.drain()
    finally:
        writer.close()
        await writer.wait_closed()


@pytest.mark.asyncio
async def test_attach_exits_when_stdout_stalls_and_socket_closes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.remote.bridge import attach

    path = socket_path(tmp_path, "session")
    path.parent.mkdir(mode=0o700, exist_ok=True)
    output_read, output_write = os.pipe()
    os.set_blocking(output_write, False)
    try:
        while True:
            try:
                os.write(output_write, b"x" * 65536)
            except BlockingIOError:
                break

        class Buffer:
            def fileno(self) -> int:
                return output_write

        class Stdout:
            buffer = Buffer()

        monkeypatch.setattr("sys.stdout", Stdout())
        server = await asyncio.start_unix_server(
            lambda reader, writer: _stalled_stdout_peer(reader, writer), path
        )
        read_fd, write_fd = os.pipe()

        class Stdin:
            def fileno(self) -> int:
                return read_fd

        monkeypatch.setattr("sys.stdin", Stdin())
        descriptor_path = publish(tmp_path, Descriptor(str(path), "session", os.getpid()))
        try:
            assert await asyncio.wait_for(attach(tmp_path, "session"), 10) == 2
        finally:
            os.close(read_fd)
            os.close(write_fd)
            descriptor_path.unlink(missing_ok=True)
            server.close()
            await server.wait_closed()
    finally:
        os.close(output_read)
        os.close(output_write)


async def _stalled_stdout_peer(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    writer.write(b"x" * 65536)
    await writer.drain()
    writer.close()
    await writer.wait_closed()


@pytest.mark.asyncio
async def test_attach_exits_when_socket_closes_with_stdin_open(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from zeta.remote.bridge import attach

    path = socket_path(tmp_path, "session")
    path.parent.mkdir(mode=0o700, exist_ok=True)
    server = await asyncio.start_unix_server(lambda reader, writer: _close_peer(reader, writer), path)
    os.chmod(path, 0o600)
    read_fd, write_fd = os.pipe()

    class Stdin:
        def fileno(self) -> int:
            return read_fd

    monkeypatch.setattr("sys.stdin", Stdin())
    descriptor_path = publish(tmp_path, Descriptor(str(path), "session", os.getpid()))
    try:
        assert await asyncio.wait_for(attach(tmp_path, "session"), 10) == 0
    finally:
        os.close(read_fd)
        os.close(write_fd)
        server.close()
        await server.wait_closed()
        descriptor_path.unlink(missing_ok=True)


async def _close_peer(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    writer.close()
    await writer.wait_closed()


@pytest.mark.asyncio
async def test_attach_keeps_every_stdin_byte_when_socket_reader_is_slow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.remote.bridge import attach

    path = socket_path(tmp_path, "session")
    path.parent.mkdir(mode=0o700, exist_ok=True)
    payload = bytes(range(256)) * (8 * 1024 * 1024 // 256)
    received = bytearray()
    peer_done = asyncio.get_running_loop().create_future()

    async def slow_peer(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            # Small reads keep the bridge's socket writes ahead of us, so drain() pauses.
            while chunk := await reader.read(4096):
                received.extend(chunk)
        finally:
            if not peer_done.done():
                peer_done.set_result(None)
            writer.close()

    server = await asyncio.start_unix_server(slow_peer, path)
    os.chmod(path, 0o600)
    read_fd, write_fd = os.pipe()

    class Stdin:
        def fileno(self) -> int:
            return read_fd

    def feed_stdin() -> None:
        try:
            view = memoryview(payload)
            while view:
                view = view[os.write(write_fd, view):]
        finally:
            os.close(write_fd)

    monkeypatch.setattr("sys.stdin", Stdin())
    descriptor_path = publish(tmp_path, Descriptor(str(path), "session", os.getpid()))
    feeder = asyncio.create_task(asyncio.to_thread(feed_stdin))
    bridge = asyncio.create_task(attach(tmp_path, "session"))
    try:
        await asyncio.wait([peer_done], timeout=10)
        assert bytes(received) == payload, (
            f"bridge dropped stdin bytes under backpressure: {len(received)} of {len(payload)}"
        )
        assert await asyncio.wait_for(bridge, 10) == 0
    finally:
        bridge.cancel()
        await asyncio.wait_for(asyncio.gather(bridge, return_exceptions=True), 10)
        os.close(read_fd)
        await asyncio.wait_for(asyncio.gather(feeder, return_exceptions=True), 10)
        descriptor_path.unlink(missing_ok=True)
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_observer_host_rejects_unsafe_socket_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.remote.host import ObserverHost
    from zeta.runtime.foreground_events import ForegroundEventPublisher
    from zeta.server.runtime import ServerRuntime

    target = Path("/tmp")
    symlink = tmp_path / "observer-dir"
    symlink.symlink_to(target, target_is_directory=True)
    monkeypatch.setattr(
        "zeta.remote.host.socket_path",
        lambda home, session_id: symlink / "observer.sock",
    )
    host = ObserverHost(
        home=tmp_path,
        session_id="session",
        runtime=ServerRuntime(tmp_path, provider="codex", model="gpt-5"),
        publisher=ForegroundEventPublisher(),
    )
    try:
        error = await host.start_or_close()
        assert error is not None
        assert str(symlink) in error
        assert "private owner-only directory" in error
        assert not (target / "observer.sock").exists()
    finally:
        await host.close()


def test_descriptor_rejects_overlong_socket_before_probe(tmp_path: Path) -> None:
    descriptor = Descriptor("/tmp/" + "x" * 100, "session", os.getpid())
    path = publish(tmp_path, descriptor)
    with pytest.raises(DescriptorError, match="too long|invalid"):
        validate(path)


@pytest.mark.parametrize("swap", (False, True))
@pytest.mark.asyncio
async def test_observer_host_restart_keeps_borrowed_publisher_live(tmp_path: Path, swap: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """A host close (fork suspend) must not close the TUI's publisher, so a
    restarted host still streams foreground events to new observers."""
    import asyncio

    from tests.support.fake_backend import FakeBackend
    from tests.support.owned import await_or_fail
    from tests.support.replay_transport import ReplayClient, negotiate
    from zeta.protocol.types import StreamEvent, StreamEventType
    from zeta.remote.host import ObserverHost
    from zeta.runtime.foreground_events import ForegroundEventPublisher
    from zeta.server.runtime import ServerRuntime

    runtime = ServerRuntime(
        tmp_path,
        provider="codex",
        backend_factory=lambda provider, model, home: (FakeBackend([]), model or "offline"),
    )
    publisher = ForegroundEventPublisher()
    host: ObserverHost | None = None
    client: ReplayClient | None = None
    try:
        session_id = (await runtime.create_session(provider="codex")).session_id
        host = ObserverHost(home=tmp_path, session_id=session_id, runtime=runtime, publisher=publisher)
        await host.start()
        await host.close()
        await host.start()
        reader, writer = await asyncio.open_unix_connection(str(host.socket))
        client = ReplayClient(reader, writer, False)
        await negotiate(client, observer=True)
        joined = await client.request(2, "session_history_and_subscribe", {"session_id": session_id})
        assert "error" not in joined, joined

        assert host._server is not None
        controllers = host._server.controllers
        record = controllers.attached()
        consumed = asyncio.Event()

        def observe(control):
            original = control._event

            async def publish(*args, **kwargs):
                await original(*args, **kwargs)
                consumed.set()

            # test-contract: seam signals consumption before inspecting the observer wire
            monkeypatch.setattr(control, "_event", publish)

        observe(record.control)
        if swap:
            with host._server.new_pair() as replacement:
                await replacement.runtime.create_session(provider="codex")
                controllers.attach(replacement.record)
                observe(replacement.control)

        async def source():
            yield StreamEvent(StreamEventType.MESSAGE_UPDATE, delta="live after restart")

        assert [event.delta async for event in publisher.events(source())] == ["live after restart"]
        await await_or_fail(consumed.wait(), what="borrowed publisher consumed event")
        await client.request(3, "status", {})
        copies = [params for frame in client.wire_received
                  if (params := frame.get("params", {})).get("event") == "assistant_delta"]
        assert [(event["session_id"], event["delta"]) for event in copies] == [
            (session_id, "live after restart")
        ], "borrowed stream must retain its construction session and emit once"
    finally:
        if client is not None:
            await client.close()
        if host is not None:
            await host.close()
        publisher.close()
        await runtime.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["fails", "shutdown"])
async def test_tui_accepts_input_before_observer_host_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    """A slow optional observer never holds the composer; its failure is a notice."""
    from io import StringIO

    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput
    from rich.console import Console
    from rich.text import Text

    from tests.support.fake_backend import FakeBackend
    from tests.support.owned import await_or_fail
    from zeta.core.store import ConversationStore
    from zeta.remote.descriptor import descriptor_path
    from zeta.remote.host import ObserverHost
    from zeta.runtime.foreground_events import ForegroundEventPublisher
    from zeta.runtime.loop import AgentLoop
    from zeta.server.runtime import ServerRuntime
    from zeta.skills import SkillCatalog
    from zeta.tui.app import FullScreenPromptSession, TUIApp
    from zeta.tui.composer import build_key_bindings

    symlink = tmp_path / "observer-dir"
    symlink.symlink_to(tmp_path, target_is_directory=True)
    monkeypatch.setattr(
        "zeta.remote.host.socket_path", lambda home, session_id: symlink / "observer.sock"
    )
    runtime = ServerRuntime(tmp_path, provider="codex", model="gpt-5")
    publisher = ForegroundEventPublisher()
    host = ObserverHost(home=tmp_path, session_id="session", runtime=runtime, publisher=publisher)
    observer_gate = asyncio.Event()
    start = host.start

    async def gated_start() -> None:
        await await_or_fail(observer_gate.wait(), what="observer start gate")
        await start()

    monkeypatch.setattr(host, "start", gated_start)
    app = TUIApp(
        AgentLoop(
            FakeBackend([]),
            ConversationStore(tmp_path / "sessions"),
            skill_catalog=SkillCatalog.empty(),
        ),
        provider="codex",
        model="offline",
        console=Console(file=StringIO(), force_terminal=True, width=200),
        foreground_event_publisher=publisher,
        observer_host=host,
    )
    prompt_ready = asyncio.Event()
    run_full_screen = app._run_full_screen

    async def run_full_screen_after_ready(*args: object) -> None:
        prompt_ready.set()
        await run_full_screen(*args)

    app._run_full_screen = run_full_screen_after_ready  # type: ignore[method-assign]

    def transcript() -> str:
        return "\n".join(Text.from_ansi(line).plain for line in app._transcript_lines)

    closed = False
    try:
        with create_pipe_input() as pipe:
            session = FullScreenPromptSession(
                input=pipe,
                output=DummyOutput(),
                key_bindings=build_key_bindings(
                    on_history_previous=lambda _buffer: None,
                    on_history_next=lambda _buffer: None,
                    on_interrupt=app.abort_active,
                    on_exit=app.request_exit,
                ),
                multiline=True,
            )
            running = asyncio.create_task(app.run(session))
            try:
                running.add_done_callback(lambda _task: prompt_ready.set())
                await await_or_fail(
                    prompt_ready.wait(), what="composer while the observer start is pending"
                )
                assert not running.done(), f"TUI ended before its prompt: {running!r}"
                observer_start = app._observer_start
                assert observer_start is not None and not observer_start.done()
                if outcome == "fails":
                    observer_gate.set()
                    await await_or_fail(observer_start, what="observer start after its gate")
                    assert app.observer_host is None
                    assert "remote observer unavailable:" in transcript(), transcript()
                app.request_exit()
                await await_or_fail(running, what="TUI exit")
            finally:
                running.cancel()
                await asyncio.wait_for(asyncio.gather(running, return_exceptions=True), 10)
        await await_or_fail(app.close(), what="close with a pending observer start")
        closed = True
        assert observer_start.done()
        if outcome == "shutdown":
            assert observer_start.cancelled()
            assert "remote observer unavailable:" not in transcript(), transcript()
        assert not (symlink / "observer.sock").exists()
        assert not descriptor_path(tmp_path, "session").exists()
    finally:
        observer_gate.set()
        if not closed:
            await app.close()
        await host.close()
        publisher.close()
        await runtime.close()


@pytest.mark.asyncio
async def test_observer_host_delivers_zeta_updated_to_observers(tmp_path: Path) -> None:
    from tests.support.fake_backend import FakeBackend
    from tests.support.replay_transport import ReplayClient, negotiate
    from zeta.remote.host import ObserverHost
    from zeta.runtime.foreground_events import ForegroundEventPublisher
    from zeta.server.runtime import ServerRuntime

    runtime = ServerRuntime(
        tmp_path,
        provider="codex",
        backend_factory=lambda provider, model, home: (FakeBackend([]), model or "offline"),
    )
    publisher = ForegroundEventPublisher()
    host: ObserverHost | None = None
    client: ReplayClient | None = None
    try:
        session_id = (await runtime.create_session(provider="codex")).session_id
        host = ObserverHost(home=tmp_path, session_id=session_id, runtime=runtime, publisher=publisher)
        await host.start()
        reader, writer = await asyncio.open_unix_connection(str(host.socket))
        client = ReplayClient(reader, writer, False)
        assert "result" in await negotiate(client, observer=True, extra=("zeta_updated",), protocol_version="1.2")
        await host.publish_update("old", "new")
        await client.request(2, "status", {})
        updates = [params for frame in client.wire_received
                   if (params := frame.get("params", {})).get("event") == "zeta_updated"]
        assert [update["data"] for update in updates] == [{"old_revision": "old", "new_revision": "new"}]
    finally:
        if client is not None:
            await client.close()
        if host is not None:
            await host.close()
        publisher.close()
        await runtime.close()

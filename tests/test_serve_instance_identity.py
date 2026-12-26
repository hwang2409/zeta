"""Serve start identity: discovery and hello name the instance; clean close says so first."""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import pytest

from tests.support.server_client import TIMEOUT, open_serve_tcp, read_until, request
from zeta.server import ZetaServer

pytest_plugins = ("tests.support.socket_fixtures",)


def _discovery(home: Path, port: int) -> dict[str, object]:
    return json.loads((home / "run" / f"serve.tcp.{port}.json").read_text())


@pytest.mark.asyncio
@pytest.mark.parametrize("hello", [
    {"protocol_version": "1.0", "client_version": "1.2", "features": ["serve_observers"]},
    # an old client: no features, and it never heard of server_closing
    {"protocol_version": "1.0"},
])
async def test_clean_close_sends_server_closing_before_eof_and_restart_has_a_new_id(
    tmp_path: Path, hello: dict[str, object]
) -> None:
    server = ZetaServer(home=tmp_path, cwd=tmp_path, port=0, provider="codex")
    await asyncio.wait_for(server.start(), TIMEOUT)
    port = server.port
    assert port is not None
    reader, writer = await open_serve_tcp(server)
    try:
        result = (await request(reader, writer, 1, "hello", hello))[-1]["result"]
        instance_id = result["instance_id"]
        assert instance_id == _discovery(tmp_path, port)["instance_id"], "discovery and hello name different instances"
        assert "result" in (await request(reader, writer, 2, "status"))[-1], "the client stopped working after hello"
        closing = asyncio.create_task(server.close())
        frames = await read_until(
            reader, lambda frame: frame.get("params", {}).get("event") == "server_closing", what="server_closing",
        )
        # test-contract: transport the stream must end at EOF right after server_closing.
        rest = await asyncio.wait_for(reader.read(), TIMEOUT)
        await asyncio.wait_for(closing, TIMEOUT)
    finally:
        writer.close()
        await server.close()
        await asyncio.wait_for(writer.wait_closed(), TIMEOUT)
    assert rest == b"", f"frames followed server_closing: {rest!r}"
    assert frames[-1] == {
        "jsonrpc": "2.0", "method": "event",
        "params": {"event": "server_closing", "data": {"reason": "shutdown", "instance_id": instance_id}},
    }, f"clean close did not end with server_closing: {frames!r}"

    replacement = ZetaServer(home=tmp_path, cwd=tmp_path, port=port, provider="codex")
    await asyncio.wait_for(replacement.start(), TIMEOUT)
    try:
        assert replacement.instance_id != instance_id
        assert _discovery(tmp_path, port)["instance_id"] == replacement.instance_id
    finally:
        await replacement.close()


@pytest.mark.asyncio
async def test_bridge_rejects_crash_left_discovery_by_instance_not_pid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A crashed host leaves its descriptor; the pid in it is live (reused), the socket now serves another start."""
    from zeta.remote.bridge import _rows, attach
    from zeta.remote.descriptor import descriptor_path
    from zeta.remote.host import ObserverHost
    from zeta.runtime.foreground_events import ForegroundEventPublisher
    from zeta.server.runtime import ServerRuntime

    runtime = ServerRuntime(tmp_path, provider="codex", model="gpt-5")
    publisher = ForegroundEventPublisher()
    path = descriptor_path(tmp_path, "session")
    hosts = [ObserverHost(home=tmp_path, session_id="session", runtime=runtime, publisher=publisher) for _ in range(2)]
    read_fd, write_fd = os.pipe()
    try:
        await hosts[0].start()
        crashed = path.read_bytes()
        crashed_id = json.loads(crashed)["instance_id"]
        await hosts[0].close()
        await hosts[1].start()
        live_id = json.loads(path.read_bytes())["instance_id"]
        assert live_id != crashed_id, "a replacement host reused the instance id"
        rows = await asyncio.to_thread(_rows, tmp_path)
        assert [row["instance_id"] for row in rows] == [live_id]

        # the crash record, still naming this process's (live) pid
        path.write_bytes(crashed)
        assert json.loads(crashed)["pid"] == os.getpid()
        assert await asyncio.to_thread(_rows, tmp_path) == [], "a stale descriptor was listed as live"

        class Stdin:
            def fileno(self) -> int:
                return read_fd

        monkeypatch.setattr("sys.stdin", Stdin())
        hello = {"jsonrpc": "2.0", "id": 1, "method": "hello", "params": {"protocol_version": "1.2", "role": "observer", "features": ["serve_observers"]}}
        os.write(write_fd, json.dumps(hello).encode() + b"\n")
        assert await asyncio.wait_for(attach(tmp_path, "session"), TIMEOUT) == 2, "attach trusted a stale descriptor"
    finally:
        os.close(read_fd)
        os.close(write_fd)
        for host in hosts:
            await host.close()
        publisher.close()
        await runtime.close()

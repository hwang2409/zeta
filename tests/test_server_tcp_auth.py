"""Authentication and local discovery on the raw TCP serve listener."""

import asyncio
import json
import stat
from pathlib import Path
from typing import Any

import pytest

from tests.support.owned import await_or_fail
from tests.support.server_client import read, request
from zeta.server import ZetaServer
from zeta.server.connections import MAX_CONNECTIONS


@pytest.mark.asyncio
async def test_tcp_discovers_private_token_and_authenticates_hello(tmp_path: Path) -> None:
    server = ZetaServer(home=tmp_path, port=0, provider="codex")
    try:
        await server.start()
        assert server.port is not None
        discovery = tmp_path / "run" / f"serve.tcp.{server.port}.json"
        hello = {"jsonrpc": "2.0", "id": 1, "method": "hello"}
        for name, payload in (
            ("missing token", hello),
            ("unparseable JSON", b"{"),
            ("array", []),
            ("missing id", {"jsonrpc": "2.0", "method": "hello"}),
            ("missing method", {"jsonrpc": "2.0", "id": 1}),
            ("wrong version", dict(hello, jsonrpc="1.0")),
            ("non-hello", dict(hello, method="status")),
            ("empty token", dict(hello, params={"token": ""})),
            ("wrong token", dict(hello, params={"token": "wrong"})),
            ("valid token", None),
        ):
            reader, writer = await asyncio.open_connection("127.0.0.1", server.port)
            try:
                if payload is None:
                    assert stat.S_IMODE(discovery.stat().st_mode) == 0o600
                    document = json.loads(discovery.read_text())
                    assert document["port"] == server.port
                    payload = dict(hello, params={"protocol_version": "1.0", "token": document["token"]})
                raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
                # test-contract: transport first raw frame may lack a valid request id
                writer.write(raw + b"\n")
                await writer.drain()
                frame = await read(reader)
                if name == "valid token":
                    assert frame["id"] == 1
                    assert "result" in frame
                    duplicate = await request(reader, writer, 2, "hello", {"role": "observer"})
                    assert duplicate[0]["error"]["code"] == -32600
                    assert "result" in (await request(reader, writer, 3, "status"))[0]
                else:
                    assert frame.get("error", {}).get("code") == -32015, name
                    assert frame["id"] is None, name
                    assert await asyncio.wait_for(reader.read(), 10) == b"", name
            finally:
                writer.close()
                await writer.wait_closed()
    finally:
        await server.close()
    assert not discovery.exists()


@pytest.mark.asyncio
async def test_tcp_listeners_in_same_home_publish_independent_tokens(tmp_path: Path) -> None:
    first = ZetaServer(home=tmp_path, port=0, provider="codex")
    second = ZetaServer(home=tmp_path, port=0, provider="codex")
    try:
        await first.start()
        await second.start()
        assert first.port != second.port
        paths = [tmp_path / "run" / f"serve.tcp.{server.port}.json" for server in (first, second)]
        tokens = [json.loads(path.read_text())["token"] for path in paths]
        assert tokens[0] != tokens[1]
        for server, token in zip((first, second), tokens, strict=True):
            reader, writer = await asyncio.open_connection("127.0.0.1", server.port)
            try:
                hello = await request(reader, writer, 1, "hello", {"protocol_version": "1.0", "token": token})
                assert "result" in hello[0]
            finally:
                writer.close()
                await writer.wait_closed()
        await first.close()
        assert not paths[0].exists()
        assert json.loads(paths[1].read_text())["token"] == tokens[1]
    finally:
        await first.close()
        await second.close()


@pytest.mark.asyncio
async def test_unauthenticated_tcp_sockets_do_not_hold_admitted_capacity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = ZetaServer(home=tmp_path, port=0, provider="codex")
    # Far above every wait below, so only eviction and shutdown can close a stalled socket.
    server.hello_timeout = 60
    sockets: list[tuple[asyncio.StreamReader, asyncio.StreamWriter]] = []
    closing: asyncio.Task[None] | None = None
    try:
        await server.start()
        assert server.port is not None
        token = json.loads((tmp_path / "run" / f"serve.tcp.{server.port}.json").read_text())["token"]
        discovery = server._tcp_discovery
        assert discovery is not None
        pending = 0
        all_pending = asyncio.Event()
        handshake = discovery.handshake

        async def counted(client: Any, timeout: float) -> dict[str, Any] | None:
            nonlocal pending
            pending += 1
            if pending == MAX_CONNECTIONS:
                all_pending.set()
            return await handshake(client, timeout)

        monkeypatch.setattr(discovery, "handshake", counted)
        for _ in range(MAX_CONNECTIONS):
            sockets.append(await asyncio.wait_for(asyncio.open_connection("127.0.0.1", server.port), 10))
        await await_or_fail(all_pending.wait(), what="stalled sockets reached the handshake")

        valid = await asyncio.wait_for(asyncio.open_connection("127.0.0.1", server.port), 10)
        sockets.append(valid)
        hello = {"jsonrpc": "2.0", "id": 1, "method": "hello", "params": {"protocol_version": "1.0", "token": token}}
        try:
            valid[1].write(json.dumps(hello).encode() + b"\n")
            await valid[1].drain()
            line = await asyncio.wait_for(valid[0].readline(), 10)
        except ConnectionResetError:
            line = b""  # a refused socket can reset instead of EOF
        assert line, "a valid TCP hello was refused while unauthenticated sockets held capacity"
        assert "result" in json.loads(line)
        assert len(server.connections.clients()) == 1, "an unauthenticated TCP socket entered the registry"
        assert await asyncio.wait_for(sockets[0][0].read(), 10) == b"", "the oldest pending socket stayed open"

        # Close finishes only after every handler ends, so check the sockets first: a stuck handshake fails here.
        closing = asyncio.create_task(server.close())
        # read() returns only at EOF, so finishing proves shutdown closed every socket.
        remaining = await asyncio.wait_for(asyncio.gather(*(reader.read() for reader, _ in sockets[1:])), 10)
        assert remaining[:-1] == [b""] * (MAX_CONNECTIONS - 1), "shutdown left a pending handshake open"
        await await_or_fail(closing, what="server close after every socket closed")
    finally:
        for _, writer in sockets:
            writer.close()
        await asyncio.wait_for(asyncio.gather(*(writer.wait_closed() for _, writer in sockets), return_exceptions=True), 10)
        # The client sockets are closed, so pending handshakes read EOF and close cannot stall.
        await asyncio.wait_for(closing or server.close(), 10)

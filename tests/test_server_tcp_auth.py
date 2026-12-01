"""Authentication and local discovery on the raw TCP serve listener."""

import asyncio
import json
import stat
from pathlib import Path

import pytest

from tests.support.server_client import read, request
from zeta.server import ZetaServer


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

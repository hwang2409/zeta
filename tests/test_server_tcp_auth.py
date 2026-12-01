"""Authentication and local discovery on the raw TCP serve listener."""

import asyncio
import json
import stat
from pathlib import Path

import pytest

from tests.support.server_client import request
from zeta.server import ZetaServer


@pytest.mark.asyncio
async def test_tcp_discovers_private_token_and_authenticates_hello(tmp_path: Path) -> None:
    server = ZetaServer(home=tmp_path, port=0, provider="codex")
    discovery = tmp_path / "run" / "serve.tcp.json"
    try:
        await server.start()
        assert server.port is not None
        for credential in ({}, {"token": "wrong"}, {"token": "é"}, {"token": 42}):
            reader, writer = await asyncio.open_connection("127.0.0.1", server.port)
            try:
                frames = await request(reader, writer, 1, "hello", {"protocol_version": "1.0", **credential})
                assert frames[0].get("error", {}).get("code") == -32015, (
                    "TCP hello without a valid token was not refused"
                )
                assert await asyncio.wait_for(reader.read(), 10) == b""
            finally:
                writer.close()
                await writer.wait_closed()
        assert discovery.is_file(), "TCP serve did not publish private discovery"
        assert stat.S_IMODE(discovery.stat().st_mode) == 0o600
        document = json.loads(discovery.read_text())
        assert document["port"] == server.port
        assert document["token"]
        reader, writer = await asyncio.open_connection("127.0.0.1", document["port"])
        try:
            frames = await request(reader, writer, 1, "hello", {"protocol_version": "1.0", "token": document["token"]})
            assert "result" in frames[0]
        finally:
            writer.close()
            await writer.wait_closed()
    finally:
        await server.close()
    assert not discovery.exists()

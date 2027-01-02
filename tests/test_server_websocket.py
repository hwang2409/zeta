
"""Real-transport tests for the browser WebSocket serve adapter."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import os
import secrets
import stat
import threading
from pathlib import Path
from urllib.parse import urlencode

import pytest

from tests.support.branch_reads import resident_entries
from tests.support.fake_backend import FakeBackend, ScriptedTurn
from tests.support.owned import await_or_fail
from tests.support.sockets import short_socket_path as _socket_path
from zeta.cli.main import build_parser
from zeta.protocol.types import TextContent, ToolCall
from zeta.server import ZetaServer, transport
from zeta.server.protocol import MAX_FRAME_BYTES
from zeta.server.transport import _parse_subprotocol_auth

pytest_plugins = ("tests.support.socket_fixtures",)

TIMEOUT = 10


async def _read_http_headers(
    reader: asyncio.StreamReader,
) -> tuple[int, dict[str, str]]:
    raw = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), TIMEOUT)
    lines = raw.decode("ascii").split("\r\n")
    status = int(lines[0].split()[1])
    headers = {
        name.lower(): value.strip()
        for line in lines[1:]
        if line
        for name, value in [line.split(":", 1)]
    }
    return status, headers


async def _connect(
    server: ZetaServer,
    *,
    token: str | None,
    origin: str | None = None,
    protocol_token: str | None = None,
    protocol_fields: list[str] | None = None,
    extensions: str | None = None,
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter, int, dict[str, str]]:
    assert server._websocket is not None
    reader, writer = await asyncio.open_connection("127.0.0.1", server._websocket.port)
    query = "" if token is None else "?" + urlencode({"token": token})
    key = base64.b64encode(secrets.token_bytes(16)).decode("ascii")
    lines = [
        f"GET /{query} HTTP/1.1",
        f"Host: 127.0.0.1:{server._websocket.port}",
        "Upgrade: websocket",
        "Connection: Upgrade",
        f"Sec-WebSocket-Key: {key}",
        "Sec-WebSocket-Version: 13",
    ]
    if origin is not None:
        lines.append(f"Origin: {origin}")
    if protocol_fields is not None:
        lines.extend(f"Sec-WebSocket-Protocol: {field}" for field in protocol_fields)
    elif protocol_token is not None:
        lines.append(f"Sec-WebSocket-Protocol: zeta.v1, zeta.bearer.{protocol_token}")
    if extensions is not None:
        lines.append(f"Sec-WebSocket-Extensions: {extensions}")
    writer.write(("\r\n".join(lines) + "\r\n\r\n").encode("ascii"))
    await writer.drain()
    status, headers = await _read_http_headers(reader)
    if status == 101:
        expected = base64.b64encode(
            hashlib.sha1(
                (key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()
            ).digest()
        ).decode("ascii")
        assert headers["sec-websocket-accept"] == expected
    return reader, writer, status, headers


def test_parse_subprotocol_auth() -> None:
    assert _parse_subprotocol_auth([]) == ("none", None)
    assert _parse_subprotocol_auth(["zeta.v1"]) == ("none", None)
    assert _parse_subprotocol_auth(["zeta.v1, zeta.bearer.secret"]) == (
        "bearer",
        "secret",
    )
    assert _parse_subprotocol_auth(["zeta.bearer.secret"]) == ("invalid", None)
    assert _parse_subprotocol_auth(["zeta.v1, zeta.bearer."]) == ("invalid", None)
    assert _parse_subprotocol_auth(
        ["zeta.v1, zeta.bearer.one", "zeta.bearer.two"]
    ) == ("invalid", None)
    assert _parse_subprotocol_auth(["zeta.v1, zeta.bearer.one, zeta.bearer.two"]) == (
        "invalid",
        None,
    )


def _masked_frame(
    payload: bytes,
    *,
    opcode: int = 1,
    final: bool = True,
) -> bytes:
    first = (0x80 if final else 0) | opcode
    size = len(payload)
    if size < 126:
        header = bytes((first, 0x80 | size))
    elif size <= 0xFFFF:
        header = bytes((first, 0x80 | 126)) + size.to_bytes(2, "big")
    else:
        header = bytes((first, 0x80 | 127)) + size.to_bytes(8, "big")
    mask = b"test"
    masked = bytes(value ^ mask[index % 4] for index, value in enumerate(payload))
    return header + mask + masked


async def _read_frame(reader: asyncio.StreamReader) -> tuple[int, bytes]:
    first, second = await asyncio.wait_for(reader.readexactly(2), TIMEOUT)
    assert second & 0x80 == 0
    size = second & 0x7F
    if size == 126:
        size = int.from_bytes(await reader.readexactly(2), "big")
    elif size == 127:
        size = int.from_bytes(await reader.readexactly(8), "big")
    payload = await reader.readexactly(size)
    return first & 0x0F, payload


async def _send_json(writer: asyncio.StreamWriter, value: object) -> None:
    writer.write(_masked_frame(json.dumps(value, separators=(",", ":")).encode()))
    await writer.drain()


async def _read_json(reader: asyncio.StreamReader) -> dict[str, object]:
    opcode, payload = await _read_frame(reader)
    assert opcode == 1
    return json.loads(payload)


async def close_serve(
    server: ZetaServer, writer: asyncio.StreamWriter | None = None
) -> None:
    if writer is not None:
        writer.close()
    await asyncio.wait_for(server.close(), TIMEOUT)


@pytest.mark.asyncio
async def test_websocket_round_trip_uses_real_serve_runtime(tmp_path: Path) -> None:
    server = ZetaServer(home=tmp_path, port=0, ws_port=0, provider="codex")
    await server.start()
    reader, writer, status, headers = await _connect(
        server, token=None, protocol_token=server._websocket.token
    )
    try:
        assert status == 101
        assert headers["sec-websocket-protocol"] == "zeta.v1"
        await _send_json(
            writer,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "hello",
                "params": {"protocol_version": "1.0"},
            },
        )
        assert (await _read_json(reader))["result"]["server"] == "zeta"
        await _send_json(
            writer,
            {"jsonrpc": "2.0", "id": 2, "method": "list_sessions", "params": {}},
        )
        assert await _read_json(reader) == {
            "jsonrpc": "2.0",
            "id": 2,
            "result": {"sessions": []},
        }
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_websocket_session_history_and_subscribe_returns_replay_cursor(
    tmp_path: Path,
) -> None:
    backend = FakeBackend([])
    server = ZetaServer(
        home=tmp_path,
        port=0,
        ws_port=0,
        provider="codex",
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    await server.start()
    reader, writer, status, _ = await _connect(
        server, token=server._websocket.token
    )
    assert status == 101
    try:
        async def request(request_id: int, method: str, params: dict[str, object]) -> dict[str, object]:
            await _send_json(
                writer,
                {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params},
            )
            while True:
                frame = await _read_json(reader)
                if frame.get("id") == request_id:
                    return frame

        hello = await request(
            1, "hello", {"protocol_version": "1.1", "features": ["session_replay_seq"]}
        )
        assert "session_history_and_subscribe" in hello["result"]["capabilities"]["requests"]
        created = await request(2, "new_session", {"provider": "codex"})
        session_id = created["result"]["session"]["session_id"]
        joined = await request(
            3, "session_history_and_subscribe", {"session_id": session_id}
        )
        assert joined["result"]["replay"]["history_seq"] == 0
    finally:
        writer.close()
        await close_serve(server)


@pytest.mark.asyncio
async def test_websocket_drop_during_approval_finishes_cleanly(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    call = ToolCall("call-1", "read", {"path": str(tmp_path / "input")})
    backend = FakeBackend(
        [ScriptedTurn(tool_calls=[call]), ScriptedTurn([TextContent("done")])]
    )
    server = ZetaServer(
        home=tmp_path,
        port=0,
        ws_port=0,
        provider="codex",
        backend_factory=lambda provider, model, home: (backend, model or "offline"),
    )
    with caplog.at_level(logging.ERROR):
        await server.start()
        connection = await _connect(server, token=server._websocket.token)
        reader, writer, status = connection[:3]
        assert status == 101
        await _send_json(
            writer,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "hello",
                "params": {"protocol_version": "1.0"},
            },
        )
        assert (await _read_json(reader))["id"] == 1
        await _send_json(
            writer,
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "new_session",
                "params": {"provider": "codex"},
            },
        )
        assert (await _read_json(reader))["id"] == 2
        await _send_json(
            writer,
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "send",
                "params": {"text": "read it"},
            },
        )
        while True:
            frame = await _read_json(reader)
            if frame.get("params", {}).get("event") == "approval_request":
                break

        writer.write(_masked_frame((1000).to_bytes(2, "big"), opcode=8))
        await writer.drain()
        opcode, _payload = await _read_frame(reader)
        assert opcode == 8
        writer.close()
        await writer.wait_closed()
        for _ in range(100):
            opened = server.controllers.attached().runtime.opened
            if (
                opened is not None
                and next(iter(server.connections.clients()), None) is None
                and any(
                    entry.type == "approval_resolution"
                    and entry.data.get("decision") == "abort"
                    for entry in resident_entries(opened.store)
                )
            ):
                break
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.05)
        await server.close()

    assert opened is not None
    assert any(
        entry.type == "approval_resolution"
        and entry.data.get("decision") == "abort"
        for entry in resident_entries(opened.store)
    )
    assert [
        record
        for record in caplog.records
        if record.levelno >= logging.ERROR
        or "exception was never retrieved" in record.getMessage().lower()
    ] == []


@pytest.mark.asyncio
async def test_websocket_upgrade_requires_token_and_allowed_origin(
    tmp_path: Path,
) -> None:
    server = ZetaServer(
        home=tmp_path,
        port=0,
        ws_port=0,
        ws_origins=("http://127.0.0.1:5173",),
        provider="codex",
    )
    await server.start()
    try:
        for token, origin, expected in (
            (None, None, 401),
            ("wrong", None, 401),
            (server._websocket.token, "http://localhost:5173", 403),
            (server._websocket.token, "http://127.0.0.1:5173", 101),
            (server._websocket.token, None, 101),
        ):
            _reader, writer, status, _headers = await _connect(
                server, token=token, origin=origin
            )
            assert status == expected
            writer.close()
            await writer.wait_closed()
            if status == 101:
                await asyncio.sleep(0)
    finally:
        await close_serve(server)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query_token", "protocol_token", "expected"),
    [
        (None, "wrong", 401),
        (None, None, 401),
        ("__server_token__", "wrong", 401),
        ("__server_token__", None, 101),
    ],
)
async def test_websocket_subprotocol_auth_rejects_bad_tokens(
    tmp_path: Path,
    query_token: str | None,
    protocol_token: str | None,
    expected: int,
) -> None:
    server = ZetaServer(home=tmp_path, port=0, ws_port=0, provider="codex")
    await server.start()
    assert server._websocket is not None
    if query_token == "__server_token__":
        query_token = server._websocket.token
    try:
        _reader, writer, status, _headers = await _connect(
            server, token=query_token, protocol_token=protocol_token
        )
        assert status == expected
        writer.close()
        await writer.wait_closed()
    finally:
        await close_serve(server)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fields", "query", "expected"),
    [
        (["zeta.bearer.{token}"], "{token}", 401),
        (["zeta.v1, zeta.bearer.{token}", "zeta.bearer.wrong"], "{token}", 401),
        (["zeta.v1, zeta.bearer.{token}, zeta.bearer.wrong"], "{token}", 401),
        (["zeta.v1"], "{token}", 101),
        (["zeta.v1"], None, 401),
    ],
)
async def test_websocket_subprotocol_auth_shape(
    tmp_path: Path,
    fields: list[str],
    query: str | None,
    expected: int,
) -> None:
    server = ZetaServer(home=tmp_path, port=0, ws_port=0, provider="codex")
    await server.start()
    assert server._websocket is not None
    token = server._websocket.token
    assert token is not None
    try:
        fields = [field.format(token=token) for field in fields]
        query = None if query is None else query.format(token=token)
        _reader, writer, status, _headers = await _connect(
            server, token=query, protocol_fields=fields
        )
        assert status == expected
        writer.close()
        await writer.wait_closed()
    finally:
        await close_serve(server)


@pytest.mark.asyncio
async def test_websocket_valid_bearer_echoes_only_v1(tmp_path: Path) -> None:
    server = ZetaServer(home=tmp_path, port=0, ws_port=0, provider="codex")
    await server.start()
    assert server._websocket is not None
    try:
        _reader, writer, status, headers = await _connect(
            server,
            token=None,
            protocol_fields=[f"zeta.bearer.{server._websocket.token}, zeta.v1"],
        )
        assert status == 101
        assert headers["sec-websocket-protocol"] == "zeta.v1"
        writer.close()
        await writer.wait_closed()
    finally:
        await close_serve(server)


async def test_websocket_and_unix_socket_share_single_client_limit(
    tmp_path: Path,
) -> None:
    socket_path = _socket_path(tmp_path)
    server = ZetaServer(
        home=tmp_path, socket_path=socket_path, ws_port=0, provider="codex"
    )
    await server.start()
    ws_reader, ws_writer, status, _headers = await _connect(
        server, token=server._websocket.token
    )
    try:
        assert status == 101
        await _send_json(
            ws_writer,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "hello",
                "params": {"protocol_version": "1.0"},
            },
        )
        hello = await _read_json(ws_reader)
        assert hello["id"] == 1
        reader, writer = await asyncio.open_unix_connection(str(server.socket_path))
        writer.write(
            (json.dumps({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "hello",
                "params": {"protocol_version": "1.2", "role": "observer", "features": ["serve_observers"]},
            }) + "\n").encode()
        )
        await writer.drain()
        observer_hello = json.loads(await asyncio.wait_for(reader.readline(), TIMEOUT))
        assert observer_hello["id"] == 2
        occupied_reader, occupied_writer = await asyncio.open_unix_connection(str(server.socket_path))
        occupied_writer.write(
            (json.dumps({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "hello",
                "params": {"protocol_version": "1.0"},
            }) + "\n").encode()
        )
        await occupied_writer.drain()
        error = json.loads(await asyncio.wait_for(occupied_reader.readline(), TIMEOUT))
        assert error["error"]["code"] == -32001
        occupied_writer.close()
        await occupied_writer.wait_closed()
        writer.close()
        await writer.wait_closed()
    finally:
        await close_serve(server, ws_writer)


@pytest.mark.asyncio
async def test_websocket_reassembles_fragmented_text(tmp_path: Path) -> None:
    server = ZetaServer(home=tmp_path, port=0, ws_port=0, provider="codex")
    await server.start()
    reader, writer, status, _headers = await _connect(
        server, token=server._websocket.token
    )
    try:
        assert status == 101
        payload = json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "hello",
                "params": {"protocol_version": "1.0"},
            },
            separators=(",", ":"),
        ).encode()
        split = len(payload) // 2
        writer.write(_masked_frame(payload[:split], final=False))
        writer.write(_masked_frame(payload[split:], opcode=0))
        await writer.drain()
        assert (await _read_json(reader))["result"]["server"] == "zeta"
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("frame", "close_code"),
    [
        (
            b"\x81\xff" + (MAX_FRAME_BYTES + 1).to_bytes(8, "big") + b"test",
            1009,
        ),
        (_masked_frame(b"binary", opcode=2), 1003),
    ],
    ids=("oversize", "binary"),
)
async def test_websocket_rejects_invalid_message_types(
    tmp_path: Path, frame: bytes, close_code: int
) -> None:
    server = ZetaServer(home=tmp_path, port=0, ws_port=0, provider="codex")
    await server.start()
    reader, writer, status, _headers = await _connect(
        server, token=server._websocket.token
    )
    try:
        assert status == 101
        writer.write(frame)
        await writer.drain()
        opcode, payload = await _read_frame(reader)
        assert opcode == 8
        assert int.from_bytes(payload[:2], "big") == close_code
    finally:
        await close_serve(server, writer)


@pytest.mark.asyncio
async def test_websocket_token_file_lifecycle_and_loopback_bind(tmp_path: Path) -> None:
    server = ZetaServer(
        home=tmp_path,
        port=0,
        ws_port=0,
        ws_origins=("http://127.0.0.1:5173",),
        provider="codex",
    )
    await server.start()
    token_path = tmp_path / "run" / "serve.ws.json"
    try:
        value = json.loads(token_path.read_text())
        assert value == {
            "port": server._websocket.port,
            "token": server._websocket.controller_token,
            "controller_token": server._websocket.controller_token,
            "observer_token": server._websocket.observer_token,
            "pid": os.getpid(),
            "instance_id": server.instance_id,
            "origins": ["http://127.0.0.1:5173"],
            "ws_auth": ["subprotocol", "query", "device", "pair"],  # a fresh home is at WEB_DEVICES' epoch
        }
        assert stat.S_IMODE(token_path.stat().st_mode) == 0o600
        assert server._websocket.server is not None
        assert {sock.getsockname()[0] for sock in server._websocket.server.sockets} == {
            "127.0.0.1"
        }
    finally:
        await close_serve(server)
    assert not token_path.exists()


@pytest.mark.asyncio
async def test_websocket_prints_connect_url_once_without_logging_token(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> None:
    server = ZetaServer(home=tmp_path, port=0, ws_port=0, provider="codex")
    caplog.set_level(logging.DEBUG)
    await server.start()
    try:
        assert server._websocket is not None
        token = server._websocket.token
        port = server._websocket.port
    finally:
        await close_serve(server)
    captured = capsys.readouterr()
    assert captured.out == ""
    assert token is not None
    expected = f"zeta serve: websocket ready: ws://127.0.0.1:{port}/\n"
    assert captured.err == expected
    assert token not in captured.out + captured.err
    assert "token=" not in captured.out + captured.err
    assert all(token not in record.getMessage() for record in caplog.records)


@pytest.mark.asyncio
async def test_observer_credential_cannot_claim_controller_before_or_after_disconnect(
    tmp_path: Path,
) -> None:
    server = ZetaServer(home=tmp_path, port=0, ws_port=0, provider="codex")
    await server.start()
    assert server._websocket is not None
    observer = await _connect(
        server, token=None, protocol_token=server._websocket.observer_token
    )
    controller = None
    try:
        assert observer[2] == 101
        await _send_json(
            observer[1],
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "hello",
                "params": {
                    "protocol_version": "1.1",
                    "role": "controller",
                    "features": ["serve_observers"],
                },
            },
        )
        assert (await _read_json(observer[0]))["error"][
            "message"
        ] == "credential permits observer role only"
        observer[1].close()
        await observer[1].wait_closed()
        controller = await _connect(
            server, token=None, protocol_token=server._websocket.controller_token
        )
        await _send_json(
            controller[1],
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "hello",
                "params": {"protocol_version": "1.0"},
            },
        )
        assert (await _read_json(controller[0]))["result"]["server"] == "zeta"
        controller[1].close()
        await controller[1].wait_closed()
        observer = await _connect(
            server, token=None, protocol_token=server._websocket.observer_token
        )
        await _send_json(
            observer[1],
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "hello",
                "params": {
                    "protocol_version": "1.1",
                    "role": "controller",
                    "features": ["serve_observers"],
                },
            },
        )
        assert (await _read_json(observer[0]))["error"][
            "message"
        ] == "credential permits observer role only"
    finally:
        observer[1].close()
        await observer[1].wait_closed()
        await close_serve(server)


@pytest.mark.asyncio
async def test_observer_credential_controller_hello_is_refused_before_admission(
    tmp_path: Path,
) -> None:
    server = ZetaServer(home=tmp_path, port=0, ws_port=0, provider="codex")
    await server.start()
    assert server._websocket is not None
    controller = await _connect(
        server, token=None, protocol_token=server._websocket.controller_token
    )
    observer = None
    try:
        await _send_json(
            controller[1],
            {"jsonrpc": "2.0", "id": 1, "method": "hello", "params": {"protocol_version": "1.0"}},
        )
        assert (await _read_json(controller[0]))["result"]["server"] == "zeta"
        observer = await _connect(
            server, token=None, protocol_token=server._websocket.observer_token
        )
        await _send_json(
            observer[1],
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "hello",
                "params": {"protocol_version": "1.1", "role": "controller", "features": ["serve_observers"]},
            },
        )
        assert (await _read_json(observer[0]))["error"] == {
            "code": -32602,
            "message": "credential permits observer role only",
        }
    finally:
        for connection in (controller, observer):
            if connection is not None:
                connection[1].close()
                await connection[1].wait_closed()
        await close_serve(server)


@pytest.mark.asyncio
async def test_websocket_discovery_file_has_one_owner(tmp_path: Path) -> None:
    token_path = tmp_path / "run" / "serve.ws.json"
    first = ZetaServer(home=tmp_path, port=0, ws_port=0, provider="codex")
    second = ZetaServer(
        home=tmp_path, socket_path=_socket_path(tmp_path, "second"), ws_port=0, provider="codex"
    )
    await first.start()
    first_value = token_path.read_bytes()
    assert stat.S_IMODE((tmp_path / "run" / "serve.ws.lock").stat().st_mode) == 0o600
    try:
        with pytest.raises(
            ValueError,
            match=rf"WebSocket server.*pid {os.getpid()}.*stop it",
        ):
            await second.start()
        assert second._websocket.server is None
        assert token_path.read_bytes() == first_value
    finally:
        await close_serve(second)
        await close_serve(first)
    assert not token_path.exists()

    replacement = ZetaServer(home=tmp_path, port=0, ws_port=0, provider="codex")
    await replacement.start()
    try:
        assert token_path.exists()
        assert token_path.read_bytes() != first_value
    finally:
        await close_serve(replacement)


@pytest.mark.asyncio
async def test_websocket_custom_discovery_allows_a_second_server(tmp_path: Path) -> None:
    default_path = tmp_path / "run" / "serve.ws.json"
    custom_path = tmp_path / "dedicated" / "serve.json"
    first = ZetaServer(home=tmp_path, port=0, ws_port=0, provider="codex")
    second = ZetaServer(
        home=tmp_path,
        socket_path=_socket_path(tmp_path, "second"),
        ws_port=0,
        ws_discovery=custom_path,
        provider="codex",
    )
    await first.start()
    await second.start()
    try:
        assert json.loads(default_path.read_text())["port"] == first._websocket.port
        assert json.loads(custom_path.read_text())["port"] == second._websocket.port
        assert first._websocket.port != second._websocket.port
        assert (custom_path.parent / "serve.json.lock").exists()
        assert stat.S_IMODE(custom_path.stat().st_mode) == 0o600
        assert stat.S_IMODE((custom_path.parent / "serve.json.lock").stat().st_mode) == 0o600

        duplicate = ZetaServer(
            home=tmp_path,
            socket_path=_socket_path(tmp_path, "duplicate"),
            ws_port=0,
            ws_discovery=custom_path,
            provider="codex",
        )
        with pytest.raises(ValueError, match="WebSocket server already running"):
            await duplicate.start()
        await close_serve(duplicate)
        await close_serve(second)
        assert default_path.exists()
    finally:
        await close_serve(second)
        await close_serve(first)


@pytest.mark.asyncio
async def test_websocket_custom_discovery_rejects_insecure_parent(
    tmp_path: Path,
) -> None:
    parent = tmp_path / "public"
    parent.mkdir()
    parent.chmod(0o775)
    custom_path = parent / "serve.json"
    server = ZetaServer(
        home=tmp_path,
        port=0,
        ws_port=0,
        ws_discovery=custom_path,
        provider="codex",
    )
    with pytest.raises(ValueError, match="make a private subdirectory"):
        await server.start()
    assert stat.S_IMODE(parent.stat().st_mode) == 0o775
    await close_serve(server)


@pytest.mark.asyncio
async def test_websocket_custom_discovery_does_not_cleanup_unsafe_parent(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent = tmp_path / "dedicated"
    custom_path = parent / "serve.json"
    server = ZetaServer(
        home=tmp_path,
        port=0,
        ws_port=0,
        ws_discovery=custom_path,
        provider="codex",
    )
    await server.start()
    try:
        parent.chmod(0o702)
        monkeypatch.setattr(transport._LOGGER, "disabled", False)
        with caplog.at_level(logging.WARNING, logger="zeta.server.websocket"):
            await close_serve(server)
        assert custom_path.exists()
        assert custom_path.with_name("serve.json.lock").exists()
        assert "could not safely remove WebSocket discovery file" in caplog.text
    finally:
        await close_serve(server)


@pytest.mark.asyncio
async def test_websocket_custom_discovery_rejects_symlink_without_changing_target(
    tmp_path: Path,
) -> None:
    target = tmp_path / "target.json"
    target.write_text('{"unchanged":true}')
    discovery = tmp_path / "serve.json"
    discovery.symlink_to(target)
    server = ZetaServer(
        home=tmp_path,
        port=0,
        ws_port=0,
        ws_discovery=discovery,
        provider="codex",
    )
    with pytest.raises(ValueError, match="unsafe WebSocket discovery file"):
        await server.start()
    assert discovery.is_symlink()
    assert target.read_text() == '{"unchanged":true}'
    await close_serve(server)


@pytest.mark.asyncio
async def test_websocket_rejects_relative_custom_discovery_path(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="absolute path"):
        ZetaServer(home=tmp_path, port=0, ws_port=0, ws_discovery="serve.json")
    with pytest.raises(ValueError, match="requires ws_port"):
        ZetaServer(home=tmp_path, port=0, ws_discovery="/tmp/serve.json")


@pytest.mark.asyncio
async def test_websocket_replaces_stale_discovery_file(tmp_path: Path) -> None:
    token_path = tmp_path / "run" / "serve.ws.json"
    token_path.parent.mkdir(parents=True)
    token_path.write_text('{"stale":true}')
    (token_path.parent / "serve.ws.lock").write_text("999999")
    server = ZetaServer(home=tmp_path, port=0, ws_port=0, provider="codex")
    await server.start()
    try:
        value = json.loads(token_path.read_text())
        assert value["token"] == server._websocket.token
        assert value["pid"] == os.getpid()
        assert (token_path.parent / "serve.ws.lock").read_text() == str(os.getpid())
    finally:
        await close_serve(server)


def test_serve_websocket_cli_flags() -> None:
    args = build_parser().parse_args(
        [
            "serve",
            "--ws",
            "8765",
            "--ws-origin",
            "http://127.0.0.1:5173",
            "--ws-origin",
            "https://app.example:443",
            "--ws-discovery",
            "/tmp/custom-serve.json",
        ]
    )
    assert args.ws_port == 8765
    assert args.ws_discovery == "/tmp/custom-serve.json"
    assert args.ws_origins == ["http://127.0.0.1:5173", "https://app.example:443"]


@pytest.mark.asyncio
async def test_websocket_child_history_requires_negotiation(tmp_path: Path) -> None:
    server = ZetaServer(home=tmp_path, port=0, ws_port=0, provider="codex")
    await server.start()
    reader, writer, status, _ = await _connect(
        server, token=server._websocket.token, protocol_fields=["zeta.v1"]
    )
    assert status == 101
    try:
        await _send_json(
            writer,
            {"jsonrpc": "2.0", "id": 1, "method": "hello", "params": {"protocol_version": "1.2"}},
        )
        assert (await _read_json(reader))["id"] == 1
        await _send_json(
            writer,
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "child_run_history",
                "params": {"session_id": "missing", "run_id": "bad"},
            },
        )
        assert (await _read_json(reader))["error"]["code"] == -32601
    finally:
        await close_serve(server, writer)



@pytest.mark.asyncio
async def test_websocket_child_history_reads_child(tmp_path: Path) -> None:
    server = ZetaServer(home=tmp_path, port=0, ws_port=0, provider="codex")
    metadata = await server.controllers.attached().runtime.create_session(provider="codex", model="offline", cwd=tmp_path)
    root = server.controllers.attached().runtime.opened.store
    from zeta.core.store import ConversationStore
    from zeta.protocol.types import Message, MessageRole
    child = ConversationStore(root.session_dir / "agents", session_id="1", _storage_lease=root._storage_lease)
    child.start_agent_lifecycle(model="offline", handle=f"{metadata.session_id}:1", started_at="2026-01-01T00:00:00+00:00", depth=1, agent_type="worker", description="child")
    child.append_message(Message(MessageRole.ASSISTANT, [TextContent("websocket-child")]))
    child.close()
    await server.start()
    reader, writer, status, _ = await _connect(server, token=server._websocket.token, protocol_fields=["zeta.v1"])
    assert status == 101
    try:
        await _send_json(writer, {"jsonrpc": "2.0", "id": 1, "method": "hello", "params": {"protocol_version": "1.2", "features": ["child_run_history"]}})
        await _read_json(reader)
        await _send_json(writer, {"jsonrpc": "2.0", "id": 2, "method": "child_run_history", "params": {"session_id": metadata.session_id, "run_id": f"{metadata.session_id}:1"}})
        result = (await _read_json(reader))["result"]
        assert result["messages"][0]["content"][0]["text"] == "websocket-child"
    finally:
        await close_serve(server, writer)


async def _read_message_frame(reader: asyncio.StreamReader) -> tuple[bool, int, bytes]:
    """Return (rsv1, wire bytes, payload) for one unfragmented text frame."""
    first, second = await asyncio.wait_for(reader.readexactly(2), TIMEOUT)
    assert first & 0x0F == 1 and first & 0x80
    size = second & 0x7F
    header = 2
    if size == 126:
        size = int.from_bytes(await reader.readexactly(2), "big")
        header += 2
    elif size == 127:
        size = int.from_bytes(await reader.readexactly(8), "big")
        header += 8
    payload = await asyncio.wait_for(reader.readexactly(size), TIMEOUT)
    return bool(first & 0x40), header + size, payload


@pytest.mark.asyncio
async def test_websocket_negotiates_permessage_deflate_only_when_offered(
    tmp_path: Path,
) -> None:
    import random
    import zlib

    from zeta.core.store import ConversationStore
    from zeta.protocol.types import Message, MessageRole

    server = ZetaServer(home=tmp_path, port=0, ws_port=0, provider="codex")
    metadata = await server.controllers.attached().runtime.create_session(
        provider="codex", model="offline", cwd=tmp_path
    )
    root = server.controllers.attached().runtime.opened.store
    child = ConversationStore(
        root.session_dir / "agents", session_id="1", _storage_lease=root._storage_lease
    )
    child.start_agent_lifecycle(
        model="offline",
        handle=f"{metadata.session_id}:1",
        started_at="2026-01-01T00:00:00+00:00",
        depth=1,
        agent_type="worker",
        description="child",
    )
    rng = random.Random(625)
    words = ["tool", "read", "src/zeta/server/transport.py", "passed", "é", "\u2014", "{\"k\": 1}", "\n"]
    for index in range(60):
        text = " ".join(rng.choice(words) + str(rng.randrange(10_000)) for _ in range(700))
        child.append_message(
            Message(MessageRole.ASSISTANT, [TextContent(f"{index}: {text}")])
        )
    child.close()
    await server.start()

    async def history(extensions: str | None) -> tuple[dict[str, str], list[tuple[bool, int, bytes]]]:
        reader, writer, status, headers = await _connect(
            server,
            token=None,
            protocol_token=server._websocket.observer_token,
            extensions=extensions,
        )
        assert status == 101
        try:
            frames = []
            for request_id, method, params in (
                (
                    1,
                    "hello",
                    {
                        "protocol_version": "1.2",
                        "role": "observer",
                        "features": ["serve_observers", "child_run_history"],
                    },
                ),
                (
                    2,
                    "child_run_history",
                    {"session_id": metadata.session_id, "run_id": f"{metadata.session_id}:1"},
                ),
            ):
                await _send_json(
                    writer,
                    {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params},
                )
                frames.append(await _read_message_frame(reader))
            writer.write(_masked_frame((1000).to_bytes(2, "big"), opcode=8))
            await writer.drain()
            await _read_frame(reader)
        finally:
            writer.close()
            await writer.wait_closed()
        return headers, frames

    try:
        raw_headers, raw_frames = await history(None)
        deflate_headers, deflate_frames = await history(
            "permessage-deflate; client_max_window_bits"
        )
    finally:
        await close_serve(server)

    assert "sec-websocket-extensions" not in raw_headers
    assert [rsv1 for rsv1, _size, _payload in raw_frames] == [False, False]
    assert deflate_headers.get("sec-websocket-extensions", "").startswith(
        "permessage-deflate"
    ), deflate_headers
    assert [rsv1 for rsv1, _size, _payload in deflate_frames] == [True, True]
    inflate = zlib.decompressobj(-zlib.MAX_WBITS)
    inflated = [
        inflate.decompress(payload + b"\x00\x00\xff\xff")
        for _rsv1, _size, payload in deflate_frames
    ]
    raw_join = raw_frames[1][2]
    assert len(raw_join) > 200_000
    assert json.loads(raw_join)["result"]["messages"][59]["content"][0]["text"].startswith("59: ")
    assert inflated[1] == raw_join
    assert deflate_frames[1][1] * 2 < raw_frames[1][1]


@pytest.mark.asyncio
async def test_websocket_child_history_ignores_production_partial_append(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zeta.core.store import ConversationStore
    from zeta.protocol.types import Message, MessageRole

    server = ZetaServer(home=tmp_path, port=0, ws_port=0, provider="codex")
    metadata = await server.controllers.attached().runtime.create_session(provider="codex", model="offline", cwd=tmp_path)
    root = server.controllers.attached().runtime.opened.store
    child = ConversationStore(
        root.session_dir / "agents",
        session_id="1",
        _storage_lease=root._storage_lease,
    )
    child.start_agent_lifecycle(
        model="offline", handle=f"{metadata.session_id}:1",
        started_at="2026-01-01T00:00:00+00:00",
        depth=1,
        agent_type="worker",
        description="child",
    )
    child.append_message(Message(MessageRole.ASSISTANT, [TextContent("complete")]))
    await server.start()
    reader, writer, status, _ = await _connect(
        server, token=server._websocket.token, protocol_fields=["zeta.v1"]
    )
    assert status == 101
    append_started = threading.Event()
    release_append = threading.Event()
    append_errors: list[BaseException] = []
    original_write_bytes = ConversationStore._write_bytes

    def split_write(target: ConversationStore, data: bytes) -> None:
        if target is not child or append_started.is_set():
            original_write_bytes(target, data)
            return
        original_write_bytes(target, data[:-1])
        append_started.set()
        assert release_append.wait(10)
        original_write_bytes(target, data[-1:])

    def append_message() -> None:
        try:
            child.append_message(Message(MessageRole.ASSISTANT, [TextContent("partial")]))
        except BaseException as exc:  # noqa: BLE001 - transfer thread failure
            append_errors.append(exc)

    async def child_history(request_id: int) -> dict[str, object]:
        await _send_json(
            writer,
            {
                "jsonrpc": "2.0",
                "id": request_id,
                "method": "child_run_history",
                "params": {
                    "session_id": metadata.session_id,
                    "run_id": f"{metadata.session_id}:1",
                },
            },
        )
        return await _read_json(reader)

    try:
        await _send_json(
            writer,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "hello",
                "params": {
                    "protocol_version": "1.2",
                    "features": ["child_run_history"],
                },
            },
        )
        await _read_json(reader)
        first = await child_history(2)
        assert first["result"]["messages"][-1]["content"][0]["text"] == "complete"
        # test-contract: seam pauses one production append after its strict row prefix
        monkeypatch.setattr(ConversationStore, "_write_bytes", split_write)
        append_thread = threading.Thread(target=append_message)
        append_thread.start()
        try:
            assert await await_or_fail(
                asyncio.to_thread(append_started.wait, 10),
                what="websocket production child append prefix",
            )
            during = await child_history(3)
            assert during["result"]["messages"][-1]["content"][0]["text"] == "complete"
        finally:
            release_append.set()
            await await_or_fail(
                asyncio.to_thread(append_thread.join, 10),
                what="websocket production child append completion",
            )
        assert not append_thread.is_alive()
        assert not append_errors, append_errors
        completed = await child_history(4)
        assert completed["result"]["messages"][-1]["content"][0]["text"] == "partial"
    finally:
        release_append.set()
        child.close()
        await close_serve(server, writer)


async def _reply(reader: asyncio.StreamReader, request_id: int) -> dict[str, object]:
    while True:
        frame = await _read_json(reader)
        if frame.get("id") == request_id:
            return frame


@pytest.mark.asyncio
async def test_websocket_status_names_the_running_slash_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    import zeta.core.slash as core_slash

    event_loop = asyncio.get_running_loop()
    started = event_loop.create_future()
    release = threading.Event()
    original_build = core_slash.build_slash_status

    def gated(snapshot):
        event_loop.call_soon_threadsafe(
            lambda: started.done() or started.set_result(None)
        )
        release.wait(30)
        return original_build(snapshot)

    # test-contract: seam holds /status assembly off the event loop
    monkeypatch.setattr(core_slash, "build_slash_status", gated)
    server = ZetaServer(home=tmp_path, port=0, ws_port=0, provider="codex")
    await server.start()
    assert server._websocket is not None
    reader, writer, _status, _headers = await _connect(
        server, token=None, protocol_token=server._websocket.controller_token
    )
    observer = None
    try:
        await _send_json(
            writer,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "hello",
                "params": {"protocol_version": "1.2", "features": ["serve_observers"]},
            },
        )
        await _reply(reader, 1)
        await _send_json(
            writer,
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "new_session",
                "params": {"provider": "codex"},
            },
        )
        session_id = (await _reply(reader, 2))["result"]["session"]["session_id"]
        await _send_json(
            writer,
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "slash_run",
                "params": {"session_id": session_id, "text": "/status"},
            },
        )
        await asyncio.wait_for(started, 10)

        observer = await _connect(
            server, token=None, protocol_token=server._websocket.observer_token
        )
        await _send_json(
            observer[1],
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "hello",
                "params": {
                    "protocol_version": "1.2",
                    "role": "observer",
                    "features": ["serve_observers", "ping"],
                },
            },
        )
        await asyncio.wait_for(_reply(observer[0], 10), 10)
        await _send_json(
            observer[1], {"jsonrpc": "2.0", "id": 11, "method": "ping", "params": {}}
        )
        assert (await asyncio.wait_for(_reply(observer[0], 11), 10))["result"] == {
            "pong": True
        }
        await _send_json(
            observer[1], {"jsonrpc": "2.0", "id": 12, "method": "status", "params": {}}
        )
        held = (await asyncio.wait_for(_reply(observer[0], 12), 10))["result"]
        assert held.get("slash_command") == {"name": "/status", "state": "running"}

        release.set()
        result = (await asyncio.wait_for(_reply(reader, 3), 10))["result"]
        assert result["kind"] == "output"
        assert f"session_id: {session_id}" in result["text"]
        await _send_json(
            observer[1], {"jsonrpc": "2.0", "id": 13, "method": "status", "params": {}}
        )
        free = (await asyncio.wait_for(_reply(observer[0], 13), 10))["result"]
        assert "slash_command" not in free
    finally:
        release.set()
        if observer is not None:
            observer[1].close()
        await close_serve(server, writer)

"""Web shell and browser upgrade on the actual serve listener."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from websockets.asyncio.client import connect
from websockets.exceptions import InvalidStatus

from scripts import smoke_web_wheel
from tests.support.owned import hang_guard
from tests.test_server_websocket import _read_http_headers, close_serve
from zeta.cli.main import build_parser
from zeta.core.session import list_session_metadata_read_only
from zeta.server import ZetaServer
from zeta.server.web import validate_web_origin
from zeta.storage_format import StorageFormatError, open_writer

_PROXY = "https://machine.tail123.ts.net"
_FEATURES = ["multi_controller", "serve_observers", "list_sessions_paging", "session_in_scope"]
pytestmark = pytest.mark.platform


async def _fetch(port: int, request: str, *, method: str = "GET", headers: str = ""):
    async with asyncio.timeout(hang_guard(10)):
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        try:
            writer.write(f"{method} {request} HTTP/1.1\r\n{headers}\r\n".encode())
            await writer.drain()
            status, fields = await _read_http_headers(reader)
            return status, fields, await reader.read()
        finally:
            writer.close()
            await writer.wait_closed()


def test_web_flags_and_proxy_origin() -> None:
    args = build_parser().parse_args(["serve", "--web", "--web-origin", _PROXY])
    assert args.web and args.ws_port is None and args.web_origin == _PROXY
    for origin in (_PROXY, f"{_PROXY}:8443", "https://100.64.0.1", "https://[fd00::1]"):
        assert validate_web_origin(origin) == origin
    for origin in (
        f"{_PROXY}:443", f"{_PROXY}/", f"{_PROXY}#", f"{_PROXY}?", f"{_PROXY}:08443",
        _PROXY.upper(), "http://machine.tail123.ts.net", "https://example.com",
        "https://8.8.8.8", "https://[fd00::1%eth0]", "https://user@machine.tail123.ts.net",
    ):
        with pytest.raises(ValueError, match="canonical private HTTPS origin"):
            validate_web_origin(origin)
    with pytest.raises(ValueError, match="requires --web"):
        ZetaServer(web_origin=_PROXY)


async def test_web_assets_and_printed_locations(tmp_path: Path, capsys) -> None:
    server = ZetaServer(home=tmp_path, port=0, web=True, web_origin=_PROXY, provider="codex")
    await server.start()
    try:
        ws = server._websocket
        assert ws is not None and ws.server is not None
        assert [sock.getsockname()[0] for sock in ws.server.sockets] == ["127.0.0.1"]
        port = ws.port
        host = f"Host: 127.0.0.1:{port}\r\n"
        printed = capsys.readouterr().err
        assert f"web app: http://127.0.0.1:{port}/" in printed
        assert f"web proxy URL: {_PROXY}/" in printed
        assert f"web credentials file: {ws.path}" in printed
        secrets = (ws.controller_token, ws.observer_token)
        assert all(token and token not in printed for token in secrets)
        for path, mime in (
            ("/", "text/html"), ("/web/style.css", "text/css"),
            ("/web/approvals.js", "text/javascript"), ("/web/inbox.js", "text/javascript"),
            ("/web/resume.js", "text/javascript"),
            ("/web/markdown.js", "text/javascript"), ("/web/tool-summary.js", "text/javascript"),
            ("/web/app.js", "text/javascript"), ("/web/rpc.js", "text/javascript"),
            ("/web/diff.js", "text/javascript"), ("/web/notify.js", "text/javascript"),
        ):
            status, fields, body = await _fetch(port, path, headers=host)
            assert status == 200 and fields["content-type"] == f"{mime}; charset=utf-8" and body
            assert fields["cache-control"] == "no-store"
            assert "default-src 'none'" in fields["content-security-policy"]
            assert fields["x-content-type-options"] == "nosniff"
            assert all(token.encode() not in body for token in secrets if token)
            head_status, head_fields, head_body = await _fetch(port, path, method="HEAD", headers=host)
            assert head_status == 200 and not head_body
            assert head_fields["content-length"] == fields["content-length"] == str(len(body))
            assert head_fields["content-type"] == fields["content-type"]
        assert (await _fetch(port, "/web/other.js", method="HEAD", headers=host))[0] == 404
        assert (await _fetch(port, "/?mode=other", headers=host))[0] == 401
        assert (await _fetch(port, "/", headers="Host: localhost\r\n"))[0] == 403
        assert (await _fetch(port, "/", headers=host + f"Origin: {_PROXY}\r\n"))[0] == 403
        status, fields, _ = await _fetch(port, "/", headers="Host: machine.tail123.ts.net\r\n")
        assert status == 200 and "wss://machine.tail123.ts.net/web/socket" in fields["content-security-policy"]
    finally:
        await close_serve(server)


async def _rpc(socket, method: str, **params):
    async with asyncio.timeout(hang_guard(10)):
        await socket.send(json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}))
        return json.loads(await socket.recv())


async def test_web_upgrade_keeps_legacy_origins_and_roles_separate(tmp_path: Path) -> None:
    legacy = "https://legacy.example:443"
    server = ZetaServer(
        home=tmp_path, port=0, web=True, web_origin=_PROXY, ws_origins=(legacy,), provider="codex",
    )
    await server.start()
    try:
        ws = server._websocket
        assert ws is not None
        uri = f"ws://127.0.0.1:{ws.port}"
        local = f"http://127.0.0.1:{ws.port}"
        controller = ["zeta.v1", f"zeta.bearer.{ws.controller_token}"]
        observer = ["zeta.v1", f"zeta.bearer.{ws.observer_token}"]
        for suffix, origin, protocols, status in (
            ("/web/socket", local, ["zeta.v1", "zeta.bearer.incorrect"], 401),
            ("/web/socket", local, ["zeta.v1"], 401),
            ("/web/socket", None, controller, 403),
            ("/web/socket", legacy, controller, 403),
            ("/web/socket", _PROXY, controller, 403),  # proxy origin needs proxy Host
            ("/", local, controller, 403),             # local app origin isn't a legacy grant
        ):
            with pytest.raises(InvalidStatus) as refused:
                async with connect(uri + suffix, origin=origin, subprotocols=protocols):
                    pytest.fail("unexpected browser admission")
            assert refused.value.response.status_code == status

        # Model the proxy's upstream request, retaining the external Host and Origin.
        async with connect(
            "ws://machine.tail123.ts.net/web/socket", host="127.0.0.1", port=ws.port,
            proxy=None, origin=_PROXY, subprotocols=observer,
        ) as socket:
            assert "result" in await _rpc(socket, "hello", protocol_version="1.2", role="observer", features=_FEATURES)

        # Both a configured legacy browser and a native query-auth client still upgrade.
        for origin, protocols, path in ((legacy, controller, "/"), (None, None, f"/?token={ws.controller_token}")):
            async with connect(uri + path, origin=origin, subprotocols=protocols) as socket:
                assert "result" in await _rpc(socket, "hello", protocol_version="1.0")

        async with connect(uri + "/web/socket", origin=local, subprotocols=observer) as rejected:
            refused = await _rpc(rejected, "hello", protocol_version="1.2", features=_FEATURES)
            assert refused["error"]["message"] == "credential permits observer role only"

        async with connect(uri + "/web/socket", origin=local, subprotocols=controller) as first, connect(
            uri + "/web/socket", origin=local, subprotocols=controller,
        ) as second, connect(uri + "/web/socket", origin=local, subprotocols=observer) as reader:
            for socket in (first, second):
                hello = await _rpc(socket, "hello", protocol_version="1.2", features=_FEATURES)
                assert "multi_controller" in hello["result"]["capabilities"]["features"]
            hello = await _rpc(reader, "hello", protocol_version="1.2", features=_FEATURES, role="observer")
            assert "resume" not in hello["result"]["capabilities"]["requests"]
            page = await _rpc(reader, "list_sessions", offset=0, limit=20)
            assert page["result"] == {"sessions": [], "next_offset": None}
            denied = await _rpc(reader, "resume", session_id="unattached")
            assert denied["error"]["code"] == -32008
    finally:
        await close_serve(server)


async def test_smoke_seed_runs_off_running_event_loop(tmp_path: Path) -> None:
    zeta_home = tmp_path / "zeta"
    with pytest.raises(StorageFormatError, match="stored-format lock acquisition must run off the event loop"):
        open_writer(zeta_home)

    smoke_web_wheel.seed(zeta_home, tmp_path)
    sessions = list_session_metadata_read_only(zeta_home / "sessions")
    assert len(sessions) == 21
    assert {item.name for item in sessions} >= {"Catalog fixture 01", "Catalog fixture 21"}

    not_a_dir = tmp_path / "not-a-dir"
    not_a_dir.write_text("blocked")
    with pytest.raises((OSError, ValueError)):
        smoke_web_wheel.seed(not_a_dir, tmp_path)

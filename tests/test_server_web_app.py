"""Web shell and browser upgrade on the actual serve listener."""

from __future__ import annotations

import asyncio
import gzip
import json
from importlib.resources import files
from pathlib import Path

import pytest
from websockets.asyncio.client import connect
from websockets.exceptions import InvalidStatus

from tests.support.owned import hang_guard
from tests.test_server_websocket import _read_http_headers, close_serve
from zeta.cli.main import build_parser
from zeta.server import ZetaServer
from zeta.server.web import _ASSETS, validate_web_origin
from zeta.server.web import access as web_access
from zeta.web_devices import TailnetNode

_PROXY = "https://machine.tail123.ts.net"
_LOGIN = "owner@example.com"
_FEATURES = ["multi_controller", "serve_observers", "list_sessions_paging", "session_in_scope"]
pytestmark = pytest.mark.platform


@pytest.fixture(autouse=True)
def _whois(monkeypatch):
    """Answer ``tailscale whois`` for the one fake tailnet client, so no test runs the real CLI."""
    node = TailnetNode("nPhone1CNTRL", "phone", _LOGIN)
    # test-contract: seam tailscale whois for the fake client address 100.64.0.9
    monkeypatch.setattr(web_access, "tailnet_node", {"100.64.0.9": node}.get)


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


def _allow(home: Path, *logins: str) -> None:
    """Pin the allowed tailnet logins, so no test reads this machine's tailscale owner."""
    quoted = ", ".join(f'"{login}"' for login in logins)
    (home / "settings.toml").write_text(f"[web]\nallowed_logins = [{quoted}]\n")


async def test_web_assets_and_printed_locations(tmp_path: Path, capsys) -> None:
    _allow(tmp_path, _LOGIN)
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
        assert "credentials" not in printed
        secrets = (ws.controller_token, ws.observer_token)
        assert all(token and token not in printed for token in secrets)
        for path, mime in (
            ("/", "text/html"), ("/web/style.css", "text/css"), ("/web/refused.css", "text/css"),
            ("/web/approvals.js", "text/javascript"), ("/web/inbox.js", "text/javascript"),
            ("/web/resume.js", "text/javascript"),
            ("/web/markdown.js", "text/javascript"), ("/web/tool-summary.js", "text/javascript"),
            ("/web/app.js", "text/javascript"), ("/web/rpc.js", "text/javascript"),
            ("/web/diff.js", "text/javascript"), ("/web/notify.js", "text/javascript"),
        ):
            status, fields, body = await _fetch(port, path, headers=host)
            assert status == 200 and fields["content-type"] == f"{mime}; charset=utf-8" and body
            assert "content-encoding" not in fields and fields["vary"] == "Accept-Encoding"
            assert fields["cache-control"] == ("no-store" if path == "/" else "no-cache")
            assert ("etag" in fields) is (path != "/")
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
        proxied = f"Host: machine.tail123.ts.net\r\nTailscale-User-Login: {_LOGIN}\r\nX-Forwarded-For: 100.64.0.9\r\n"
        status, fields, _ = await _fetch(port, "/", headers=proxied)
        assert status == 200
        assert "connect-src 'self' wss://machine.tail123.ts.net/web/socket" in fields["content-security-policy"]
        # the entry page refusal on the trusted proxy path names the login and next step, with a stylesheet and no script
        forged = "Host: machine.tail123.ts.net\r\nTailscale-User-Login: <evil>@example.com\r\n"
        status, fields, body = await _fetch(port, "/", headers=forged)
        assert status == 403 and fields["content-type"] == "text/html; charset=utf-8"
        assert b"Access limited" in body and b"&lt;evil&gt;@example.com" in body and b"<input" not in body
        assert b"[web] allowed_logins" in body and b"/web/refused.css" in body
        assert "script-src" not in fields["content-security-policy"]
        assert "style-src 'self'" in fields["content-security-policy"]
        assert (await _fetch(port, "/web/refused.css", headers=forged))[0] == 200
        assert (await _fetch(port, "/web/app.js", headers=forged))[0] == 403
        # a forged login header on a non-proxy Host or Funnel request is never echoed
        for untrusted in (
            host + "Tailscale-User-Login: forged@example.com\r\n",
            "Host: evil.example\r\nTailscale-User-Login: forged@example.com\r\n",
            "Host: machine.tail123.ts.net\r\nTailscale-User-Login: forged@example.com\r\nTailscale-Funnel-Request: ?1\r\n",
        ):
            status, _, body = await _fetch(port, "/", headers=untrusted)
            assert status == 403 and b"Access limited" in body and b"forged@example.com" not in body
        # a wrong local host with no proxy headers points the user at the loopback URL
        status, _, body = await _fetch(port, "/", headers=f"Host: localhost.:{port}\r\n")
        assert status == 403 and f"http://127.0.0.1:{port}/".encode() in body
    finally:
        await close_serve(server)


_SECURITY = ("content-security-policy", "referrer-policy", "x-content-type-options")


async def test_web_assets_gzip_and_revalidation(tmp_path: Path) -> None:
    server = ZetaServer(home=tmp_path, port=0, web=True, provider="codex")
    await server.start()
    try:
        ws = server._websocket
        assert ws is not None and ws.web is not None
        port = ws.port
        host = f"Host: 127.0.0.1:{port}\r\n"
        package = files("zeta.server").joinpath("web_assets")
        etags: dict[str, str] = {}
        for path, (name, _) in _ASSETS.items():
            raw = package.joinpath(name).read_bytes()
            status, fields, body = await _fetch(port, path, headers=host + "Accept-Encoding: gzip, deflate, br\r\n")
            assert status == 200 and fields["content-encoding"] == "gzip", path
            assert gzip.decompress(body) == raw and len(body) < len(raw), path
            assert fields["content-length"] == str(len(body)) and fields["vary"] == "Accept-Encoding"
            assert all(fields[name] for name in _SECURITY)
            if path == "/":
                assert fields["cache-control"] == "no-store" and "etag" not in fields
                ims = "If-None-Match: *\r\n"
                assert (await _fetch(port, path, headers=host + ims))[0] == 200
                continue
            assert fields["cache-control"] == "no-cache" and fields["etag"].startswith('"')
            etags[path] = fields["etag"]
            head = await _fetch(port, path, method="HEAD", headers=host + "Accept-Encoding: gzip\r\n")
            assert head[0] == 200 and head[2] == b"" and head[1]["content-length"] == str(len(body))
        app_js = "/web/app.js"
        for encoding, matches in (
            ("gzip", True), ("GZIP;q=0.5", True), ("x-gzip", True), ("*", True), ("br, *;q=0.1", True),
            ("", False), ("identity", False), ("gzip;q=0", False), ("gzip;q=0, *", False),
            ("*;q=0", False), ("br", False), ("gzip;q=bad", False), ("gzip;q=2", False),
        ):
            accept = f"Accept-Encoding: {encoding}\r\n"
            status, fields, body = await _fetch(port, app_js, headers=host + accept)
            assert status == 200 and ("content-encoding" in fields) is matches, encoding
            assert fields["cache-control"] == "no-cache"
            identity = (await _fetch(port, app_js, headers=host))[2]
            assert (gzip.decompress(body) if matches else body) == identity, encoding
            assert (fields["etag"] == etags[app_js]) is matches, encoding
        gz = "Accept-Encoding: gzip\r\n"
        tag = etags[app_js]
        for none_match in (tag, f"W/{tag}", f'"other", {tag}', "*"):
            status, fields, body = await _fetch(port, app_js, headers=host + gz + f"If-None-Match: {none_match}\r\n")
            assert status == 304 and body == b"" and fields["etag"] == tag, none_match
            assert fields["cache-control"] == "no-cache" and fields["vary"] == "Accept-Encoding"
            assert all(fields[name] for name in _SECURITY), none_match
            assert "content-length" not in fields and "content-type" not in fields
        for none_match in ('"other"', tag.strip('"'), ""):
            status, _, body = await _fetch(port, app_js, headers=host + gz + f"If-None-Match: {none_match}\r\n")
            assert status == 200 and body, none_match
        # A gzip tag never validates the identity body, and the other way round.
        assert (await _fetch(port, app_js, headers=host + f"If-None-Match: {tag}\r\n"))[0] == 200
        assert (await _fetch(port, app_js, headers=host + "Accept-Encoding: gzip\r\nAccept-Encoding: br\r\n"))[0] == 200
        assert (await _fetch(port, app_js, headers=f"Host: localhost\r\nIf-None-Match: {tag}\r\n"))[0] == 403
        # An upgrade that changes the bytes changes the tag, so the old tag gets a full body.
        upgraded = b"export const upgraded = true;\n"
        ws.web._assets[app_js] = type(ws.web._assets[app_js]).load(upgraded, "text/javascript", revalidate=True)
        status, fields, body = await _fetch(port, app_js, headers=host + gz + f"If-None-Match: {tag}\r\n")
        assert status == 200 and gzip.decompress(body) == upgraded and fields["etag"] != tag
    finally:
        await close_serve(server)


async def _rpc(socket, method: str, **params):
    async with asyncio.timeout(hang_guard(10)):
        await socket.send(json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}))
        return json.loads(await socket.recv())


async def test_web_upgrade_admits_by_identity_and_keeps_legacy_tokens_separate(tmp_path: Path) -> None:
    legacy = "https://legacy.example:443"
    _allow(tmp_path, _LOGIN)
    server = ZetaServer(
        home=tmp_path, port=0, web=True, web_origin=_PROXY, ws_origins=(legacy,), provider="codex",
    )
    await server.start()
    try:
        ws = server._websocket
        assert ws is not None
        uri = f"ws://127.0.0.1:{ws.port}"
        local = f"http://127.0.0.1:{ws.port}"
        app = ["zeta.v1"]
        controller = ["zeta.v1", f"zeta.bearer.{ws.controller_token}"]
        tailnet = {"Tailscale-User-Login": _LOGIN, "X-Forwarded-For": "100.64.0.9"}
        for suffix, origin, protocols, headers, status in (
            ("/web/socket", local, controller, {}, 401),  # a serve token belongs on the native socket
            ("/web/socket", None, app, {}, 403),
            ("/web/socket", legacy, app, {}, 403),
            ("/web/socket", _PROXY, app, {}, 403),  # proxy origin needs proxy Host
            ("/web/socket", local, app, {"X-Forwarded-For": "100.64.0.9"}, 403),
            ("/web/socket", local, app, {"Tailscale-User-Login": _LOGIN}, 403),
            ("/", local, controller, {}, 403),  # local app origin isn't a legacy grant
        ):
            with pytest.raises(InvalidStatus) as refused:
                async with connect(uri + suffix, origin=origin, subprotocols=protocols, additional_headers=headers):
                    pytest.fail("unexpected browser admission")
            assert refused.value.response.status_code == status, (suffix, origin, headers)

        # Model the proxy's upstream request, retaining the external Host and Origin.
        proxied = "ws://machine.tail123.ts.net/web/socket"
        for login in ("intruder@example.com", None):
            headers = {"Tailscale-User-Login": login} if login else {}
            with pytest.raises(InvalidStatus) as refused:
                async with connect(
                    proxied, host="127.0.0.1", port=ws.port, proxy=None, origin=_PROXY,
                    subprotocols=app, additional_headers=headers,
                ):
                    pytest.fail("a proxied request without an allowed login was admitted")
            assert refused.value.response.status_code == 403
        async with connect(
            proxied, host="127.0.0.1", port=ws.port, proxy=None, origin=_PROXY,
            subprotocols=app, additional_headers=tailnet,
        ) as socket:
            hello = await _rpc(socket, "hello", protocol_version="1.2", features=[*_FEATURES, "web_identity_v1"])
            assert hello["result"]["web_identity"] == {"kind": "tailnet", "login": _LOGIN}

        # Both a configured legacy browser and a native query-auth client still upgrade at `/`.
        for origin, protocols, path in ((legacy, controller, "/"), (None, None, f"/?token={ws.controller_token}")):
            async with connect(uri + path, origin=origin, subprotocols=protocols) as socket:
                hello = await _rpc(socket, "hello", protocol_version="1.2", features=["web_identity_v1"])
                assert "web_identity" not in hello["result"]

        async with connect(uri + "/web/socket", origin=local, subprotocols=app) as first, connect(
            f"ws://localhost:{ws.port}/web/socket", host="127.0.0.1", port=ws.port,
            origin=f"http://localhost:{ws.port}", subprotocols=app,
        ) as second, connect(uri + "/web/socket", origin=local, subprotocols=app) as reader:
            for socket in (first, second):
                hello = await _rpc(socket, "hello", protocol_version="1.2", features=[*_FEATURES, "web_identity_v1"])
                assert "multi_controller" in hello["result"]["capabilities"]["features"]
                assert hello["result"]["web_identity"] == {"kind": "local"}
            hello = await _rpc(reader, "hello", protocol_version="1.2", features=_FEATURES, role="observer")
            assert "web_identity" not in hello["result"]  # not negotiated
            assert "resume" not in hello["result"]["capabilities"]["requests"]
            page = await _rpc(reader, "list_sessions", offset=0, limit=20)
            assert page["result"] == {"sessions": [], "next_offset": None}
            denied = await _rpc(reader, "resume", session_id="unattached")
            assert denied["error"]["code"] == -32008
    finally:
        await close_serve(server)

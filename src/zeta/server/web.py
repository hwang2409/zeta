"""Exact shell routes and browser endpoint on the opt-in WebSocket listener."""

from __future__ import annotations

import re
from http import HTTPStatus
from importlib.resources import files
from ipaddress import ip_address, ip_network
from urllib.parse import urlsplit

from websockets.asyncio.server import ServerConnection
from websockets.http11 import Request, Response

SOCKET_PATH = "/web/socket"
_ASSETS = {
    "/": ("index.html", "text/html"),
    "/web/style.css": ("style.css", "text/css"),
    "/web/app.js": ("app.js", "text/javascript"),
    "/web/rpc.js": ("rpc.js", "text/javascript"),
    "/web/children.js": ("children.js", "text/javascript"),
    "/web/child-tree.js": ("child-tree.js", "text/javascript"),
    "/web/child-replay.js": ("child-replay.js", "text/javascript"),
    "/web/children.css": ("children.css", "text/css"),
    "/web/workspace.js": ("workspace.js", "text/javascript"),
    "/web/replay.js": ("replay.js", "text/javascript"),
    "/web/diff.js": ("diff.js", "text/javascript"),
    "/web/transcript.js": ("transcript.js", "text/javascript"),
    "/web/markdown.js": ("markdown.js", "text/javascript"),
    "/web/tool-summary.js": ("tool-summary.js", "text/javascript"),
    "/web/approvals.js": ("approvals.js", "text/javascript"),
    "/web/inbox.js": ("inbox.js", "text/javascript"),
    "/web/resume.js": ("resume.js", "text/javascript"),
    "/web/delivery.js": ("delivery.js", "text/javascript"),
    "/web/notify.js": ("notify.js", "text/javascript"),
}
_LABEL = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
_TAILNET = re.compile(rf"(?:{_LABEL}\.)+ts\.net")
_PRIVATE_NETWORKS = tuple(map(ip_network, (
    "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "100.64.0.0/10", "fc00::/7",
)))


def validate_web_origin(value: str) -> str:
    """Require the canonical browser origin of a private HTTPS endpoint."""
    error = "--web-origin must be a canonical private HTTPS origin (no path or default port)"
    try:
        parsed = urlsplit(value)
        port = parsed.port
    except ValueError:
        raise ValueError(error) from None
    host = parsed.hostname or ""
    try:
        address = ip_address(host)
    except ValueError:
        if len(host) > 253 or not _TAILNET.fullmatch(host):
            raise ValueError(error) from None
    else:
        if not any(address in net for net in _PRIVATE_NETWORKS):
            raise ValueError(error)
        host = f"[{address.compressed}]" if address.version == 6 else str(address)
    authority = f"{host}:{port}" if port not in (None, 443) else host
    if "%" in host or port == 0 or value != f"https://{authority}":
        raise ValueError(error)
    return value


class WebConnection(ServerConnection):
    """Let the GET-only websockets 15 parser read HEAD on this listener only.

    Normalize just the first method prefix, including split TCP reads. The
    request hook handles every HEAD as HTTP, never as a WebSocket upgrade.
    The library still parses and bounds the request line, headers and body.
    """

    _prefix: bytes | None = b""
    head = False

    def data_received(self, data: bytes) -> None:
        if self._prefix is not None:
            data = self._prefix + data
            if len(data) < 5 and b"HEAD ".startswith(data):
                self._prefix = data
                return
            self._prefix = None
            if data.startswith(b"HEAD "):
                self.head = True
                data = b"GET " + data[5:]
        super().data_received(data)


class WebApp:
    def __init__(self, origin: str | None) -> None:
        self.proxy_origin = validate_web_origin(origin) if origin is not None else None
        package = files(__package__).joinpath("web_assets")
        self._assets = {
            path: (package.joinpath(name).read_bytes(), mime)
            for path, (name, mime) in _ASSETS.items()
        }

    @staticmethod
    def local_origin(port: int) -> str:
        return "http://127.0.0.1" if port == 80 else f"http://127.0.0.1:{port}"

    def browser_origin(self, request: Request, port: int, *, required: bool) -> str | None:
        hosts = request.headers.get_all("Host")
        if len(hosts) != 1:
            return None
        origins = request.headers.get_all("Origin")
        for origin in (self.local_origin(port), self.proxy_origin):
            if (
                origin and hosts[0] == origin.split("://", 1)[1]
                and (origins == [origin] or (not required and not origins))
            ):
                return origin
        return None

    def http_response(self, connection: WebConnection, request: Request, port: int) -> Response | None:
        asset = self._assets.get(request.path)
        if not connection.head and (asset is None or "Upgrade" in request.headers):
            return None
        origin = self.browser_origin(request, port, required=False)
        if not origin:
            response = connection.respond(HTTPStatus.FORBIDDEN, "Forbidden\n")
        elif asset is None:
            response = connection.respond(HTTPStatus.NOT_FOUND, "Not Found\n")
        else:
            body, mime = asset
            response = connection.respond(HTTPStatus.OK, "")
            response.body = body
            del response.headers["Content-Length"]
            del response.headers["Content-Type"]
            response.headers["Content-Length"] = str(len(body))
            response.headers["Content-Type"] = f"{mime}; charset=utf-8"
            ws_origin = origin.replace("http", "ws", 1)
            response.headers["Content-Security-Policy"] = (
                "default-src 'none'; script-src 'self'; style-src 'self'; "
                f"connect-src {ws_origin}{SOCKET_PATH}; "
                "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
            )
        response.headers["Cache-Control"] = "no-store"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Content-Type-Options"] = "nosniff"
        if connection.head:
            response.body = b""
        return response


def configure_web(port: int | None, enabled: bool, origin: str | None) -> tuple[int | None, WebApp | None]:
    if enabled:
        return (0 if port is None else port), WebApp(origin)
    if origin is not None:
        raise ValueError("--web-origin requires --web")
    return port, None

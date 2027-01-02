"""Exact shell routes and browser endpoint on the opt-in WebSocket listener."""

from __future__ import annotations

import gzip
import hashlib
import html
import re
from dataclasses import dataclass
from http import HTTPStatus
from importlib.resources import files
from ipaddress import ip_address, ip_network
from pathlib import Path
from urllib.parse import urlsplit

from websockets.asyncio.server import ServerConnection
from websockets.http11 import Request, Response

from .access import WebAccess, WebIdentity, WebRefusal

SOCKET_PATH = "/web/socket"
_ASSETS = {
    "/": ("index.html", "text/html"),
    "/web/style.css": ("style.css", "text/css"),
    "/web/refused.css": ("refused.css", "text/css"),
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
    "/web/devices.js": ("devices.js", "text/javascript"),
    "/web/push.js": ("push.js", "text/javascript"),
    # the service worker stays at the root, so its scope is the whole app
    "/sw.js": ("sw.js", "text/javascript"),
    "/manifest.webmanifest": ("manifest.webmanifest", "application/manifest+json"),
    "/web/icon-192.png": ("icon-192.png", "image/png"),
    "/web/icon-512.png": ("icon-512.png", "image/png"),
}
# The entry page stays uncached: the browser fetches it fresh on every load,
# so a new install's asset references are never read from a stale copy.
_ENTRY = "/"
_REFUSED_STYLE = "/web/refused.css"
_LABEL = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
_TAILNET = re.compile(rf"(?:{_LABEL}\.)+ts\.net")
_PRIVATE_NETWORKS = tuple(map(ip_network, (
    "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "100.64.0.0/10", "fc00::/7",
)))


_REFUSED_PAGE = (
    '<!doctype html><html lang="en"><head><meta charset="utf-8">'
    '<meta name="viewport" content="width=device-width, initial-scale=1">'
    '<meta name="color-scheme" content="light dark">'
    "<title>{title} · zeta</title>"
    '<link rel="stylesheet" href="/web/refused.css"></head><body><main data-reason="{reason}">'
    "<h1>{title}</h1>"
    "{body}"
    '<p class="actions"><a class="button" href="/">Retry</a></p>'
    "</main></body></html>\n"
)
_LIMITED = "<p>This web app is open only on this Mac and to the allowed tailnet logins.</p>"


def _refused_page(hint: tuple[str, str] | None) -> bytes:
    """The entry page's refusal: minimal notice with a safe next step."""
    title, reason = "Access limited", "access_limited"
    if hint is not None and hint[0] == "device_revoked":
        title, reason = "Signed out", "device_revoked"
        body = (
            f"<p>This device was signed out on <code>{html.escape(hint[1])}</code>. "
            "Ask the owner to allow it again.</p>"
        )
    elif hint is not None and hint[0] == "tailnet":
        login = html.escape(hint[1])
        body = (
            _LIMITED
            + f'<p class="detail">You are signed in to the tailnet as <code>{login}</code>. '
            f"Ask the owner to add <code>{login}</code> to <code>[web] allowed_logins</code> "
            "and restart <code>zeta serve</code>.</p>"
        )
    elif hint is not None and hint[0] == "local_host":
        url = html.escape(hint[1])
        body = _LIMITED + f'<p class="detail">On this Mac, open <a href="{url}"><code>{url}</code></a>.</p>'
    else:
        body = (
            _LIMITED
            + '<p class="detail">Open it on this Mac as the user running zeta, '
            "or over Tailscale with an allowed tailnet login.</p>"
        )
    return _REFUSED_PAGE.format(title=title, reason=reason, body=body).encode()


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


@dataclass(frozen=True, slots=True)
class _Asset:
    """One static file with its gzip body and ETags, computed once at startup."""

    body: bytes
    gzip_body: bytes
    mime: str
    etag: str | None
    gzip_etag: str | None

    @classmethod
    def load(cls, body: bytes, mime: str, *, revalidate: bool) -> _Asset:
        digest = hashlib.sha256(body).hexdigest() if revalidate else None
        return cls(
            body, gzip.compress(body, compresslevel=9, mtime=0), mime,
            f'"{digest}"' if digest else None, f'"{digest}.gz"' if digest else None,
        )


def _accepts_gzip(values: list[str]) -> bool:
    """Apply RFC 9110 Accept-Encoding to gzip; anything unparsable means identity."""
    qualities: dict[str, float] = {}
    for item in ",".join(values).split(","):
        coding, *params = (part.strip() for part in item.split(";"))
        if not coding:
            continue
        quality = 1.0
        for param in params:
            name, _, value = param.partition("=")
            if name.strip().lower() == "q":
                try:
                    quality = float(value.strip())
                except ValueError:
                    return False
                if not 0 <= quality <= 1:
                    return False
        qualities[coding.lower()] = quality
    quality = qualities.get("gzip", qualities.get("x-gzip", qualities.get("*", 0.0)))
    return quality > 0


def _none_match(values: list[str], etag: str) -> bool:
    """RFC 9110 If-None-Match: weak comparison, or `*` for any current asset."""
    for tag in ",".join(values).split(","):
        tag = tag.strip()
        if tag == "*" or tag.removeprefix("W/") == etag:
            return True
    return False


class WebApp:
    def __init__(self, origin: str | None, home: Path) -> None:
        self.proxy_origin = validate_web_origin(origin) if origin is not None else None
        self.access = WebAccess(home=home, proxy_origin=self.proxy_origin)
        package = files("zeta.server").joinpath("web_assets")
        self._assets = {
            path: _Asset.load(package.joinpath(name).read_bytes(), mime, revalidate=path != _ENTRY)
            for path, (name, mime) in _ASSETS.items()
        }

    def serves_http(self, connection: WebConnection, request: Request) -> bool:
        """True for a plain HTTP request this app answers; False for a WebSocket upgrade."""
        return connection.head or (request.path in self._assets and "Upgrade" not in request.headers)

    def http_response(
        self, connection: WebConnection, request: Request, admission: WebIdentity | WebRefusal,
    ) -> Response:
        asset = self._assets.get(request.path)
        cache = "no-store"
        identity = admission if isinstance(admission, WebIdentity) else None
        if isinstance(admission, WebRefusal) and request.path == _ENTRY:
            response = connection.respond(HTTPStatus.FORBIDDEN, "")
            response.body = _refused_page(admission.hint)
            del response.headers["Content-Length"]
            del response.headers["Content-Type"]
            response.headers["Content-Length"] = str(len(response.body))
            response.headers["Content-Type"] = "text/html; charset=utf-8"
            response.headers["Content-Security-Policy"] = (
                "default-src 'none'; style-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
            )
        elif identity is None and request.path != _REFUSED_STYLE:
            response = connection.respond(HTTPStatus.FORBIDDEN, "Forbidden\n")
        elif asset is None:
            response = connection.respond(HTTPStatus.NOT_FOUND, "Not Found\n")
        else:
            compressed = _accepts_gzip(request.headers.get_all("Accept-Encoding"))
            etag = asset.gzip_etag if compressed else asset.etag
            if etag and _none_match(request.headers.get_all("If-None-Match"), etag):
                response = connection.respond(HTTPStatus.NOT_MODIFIED, "")
                del response.headers["Content-Length"]
                del response.headers["Content-Type"]
                response.body = b""
            else:
                body = asset.gzip_body if compressed else asset.body
                response = connection.respond(HTTPStatus.OK, "")
                response.body = body
                del response.headers["Content-Length"]
                del response.headers["Content-Type"]
                response.headers["Content-Length"] = str(len(body))
                response.headers["Content-Type"] = (
                    asset.mime if asset.mime.startswith("image/") else f"{asset.mime}; charset=utf-8"
                )
                if compressed:
                    response.headers["Content-Encoding"] = "gzip"
            response.headers["Vary"] = "Accept-Encoding"
            if etag:
                cache = "no-cache"
                response.headers["ETag"] = etag
            if identity is not None:
                ws_origin = identity.origin.replace("http", "ws", 1)
                response.headers["Content-Security-Policy"] = (
                    "default-src 'none'; script-src 'self'; style-src 'self'; "
                    f"connect-src 'self' {ws_origin}{SOCKET_PATH}; "
                    "worker-src 'self'; manifest-src 'self'; img-src 'self'; "
                    "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
                )
            else:
                response.headers["Content-Security-Policy"] = (
                    "default-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
                )
        response.headers["Cache-Control"] = cache
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Content-Type-Options"] = "nosniff"
        if connection.head:
            response.body = b""
        return response


def configure_web(
    port: int | None, enabled: bool, origin: str | None, home: Path,
) -> tuple[int | None, WebApp | None]:
    if enabled:
        return (0 if port is None else port), WebApp(origin, home)
    if origin is not None:
        raise ValueError("--web-origin requires --web")
    return port, None

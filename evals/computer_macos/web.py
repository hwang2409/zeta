"""Loopback HTTP fixture server with deterministic request logging."""

from __future__ import annotations

import html
import secrets
import socketserver
import threading
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any
from urllib.parse import parse_qs, urlsplit

_CSP = (
    "default-src 'none'; style-src 'unsafe-inline'; "
    "script-src 'unsafe-inline'; connect-src 'self'; "
    "form-action 'self'; base-uri 'none'"
)
_BASE_STYLE = (
    "body{font:20px system-ui;margin:48px}label,button{margin:8px}"
    "button,input,select{font:inherit;padding:.35em}"
    "button{background:#185abe;color:white;border:0;border-radius:5px}"
)


@dataclass(frozen=True, slots=True)
class RequestRecord:
    """One HTTP request handled by the local web fixture."""

    method: str
    path: str
    query: dict[str, list[str]]
    fields: dict[str, list[str]]
    status: int


PageRenderer = Callable[[str, dict[str, list[str]], dict[str, list[str]]], str]


class WebFixture(HTTPServer):
    """Loopback HTTP server bound without reverse-DNS lookups."""

    allow_reuse_address = True

    def __init__(
        self,
        pages: Mapping[str, str | PageRenderer],
        *,
        title_prefix: str = "Zeta fixture",
    ) -> None:
        self.pages: dict[str, str | PageRenderer] = dict(pages)
        self.token = secrets.token_hex(12)
        self.title = f"{title_prefix} {self.token}"
        self.prefix = f"/{self.token}/"
        self.requests: list[RequestRecord] = []
        self.submissions: list[tuple[str, dict[str, list[str]]]] = []
        self.visited: set[str] = set()
        super().__init__(("127.0.0.1", 0), _Handler)
        self.url = f"http://127.0.0.1:{self.server_port}{self.prefix}"

    def server_bind(self) -> None:
        # Avoid HTTPServer's socket.getfqdn() reverse-DNS stall on macOS.
        socketserver.TCPServer.server_bind(self)
        self.server_name = "127.0.0.1"
        self.server_port = self.server_address[1]


class _Handler(BaseHTTPRequestHandler):
    server: WebFixture

    def _route(self) -> tuple[str | None, dict[str, list[str]]]:
        split = urlsplit(self.path)
        query = parse_qs(split.query, keep_blank_values=True)
        if not split.path.startswith(self.server.prefix):
            return None, query
        relative = split.path.removeprefix(self.server.prefix)
        return relative, query

    def _html(self, body: str, *, status: int = 200) -> None:
        content = (
            f"<!doctype html><meta charset=utf-8><title>{html.escape(self.server.title)}</title>"
            f"<style>{_BASE_STYLE}</style>{body}"
        ).encode()
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", _CSP)
        self.end_headers()
        self.wfile.write(content)

    def _render(
        self,
        route: str,
        query: dict[str, list[str]],
        fields: dict[str, list[str]],
    ) -> str | None:
        page = self.server.pages.get(route)
        if page is None:
            return None
        if callable(page):
            return page(route, query, fields)
        return page

    def do_GET(self) -> None:
        route, query = self._route()
        self._query = query
        if route is None or route not in self.server.pages:
            self.send_error(404)
            return
        self.server.visited.add(route)
        rendered = self._render(route, query, {})
        if rendered is None:
            self.send_error(404)
            return
        self._html(rendered)

    def do_POST(self) -> None:
        route, query = self._route()
        self._query = query
        length = self.headers.get("Content-Length", "")
        if (
            not length.isascii()
            or not length.isdecimal()
            or len(length) > 5
            or not 0 < int(length) <= 16_384
        ):
            self.send_error(400)
            return
        raw = self.rfile.read(int(length)).decode("utf-8", errors="replace")
        self._fields = parse_qs(raw, keep_blank_values=True)
        if route is None or route not in self.server.pages:
            self.send_error(400)
            return
        self.server.submissions.append((route, self._fields))
        page = self.server.pages[route]
        body = page(route, query, self._fields) if callable(page) else "<p>Submission recorded.</p>"
        self._html(body)

    def handle_one_request(self) -> None:
        self._query: dict[str, list[str]] = {}
        self._fields: dict[str, list[str]] = {}
        super().handle_one_request()

    def send_response(self, code: int, message: str | None = None) -> None:
        # Log before sending the response so a completed request is immediately gradeable.
        split = urlsplit(self.path)
        path = split.path
        if path.startswith(self.server.prefix):
            path = "/" + path.removeprefix(self.server.prefix)
        self.server.requests.append(
            RequestRecord(
                method=self.command or "",
                path=path,
                query=dict(self._query),
                fields=dict(self._fields),
                status=code,
            )
        )
        super().send_response(code, message)

    def log_message(self, *_args: Any) -> None:
        pass

    def setup(self) -> None:
        self.request.settimeout(2)
        super().setup()


@contextmanager
def serve_web_fixture(
    pages: Mapping[str, str | PageRenderer],
    *,
    title_prefix: str = "Zeta fixture",
):
    """Run ``WebFixture`` on a loopback port in a background thread."""
    with WebFixture(pages, title_prefix=title_prefix) as server:
        thread = threading.Thread(
            target=server.serve_forever,
            kwargs={"poll_interval": 0.05},
            daemon=True,
        )
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join(timeout=5)

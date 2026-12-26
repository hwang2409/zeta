"""Loopback HTTP servers for tests, bound without a reverse-DNS lookup."""

from __future__ import annotations

import socketserver
from http.server import ThreadingHTTPServer


class LoopbackHTTPServer(ThreadingHTTPServer):
    """``ThreadingHTTPServer`` minus ``HTTPServer.server_bind``'s reverse DNS.

    The stock ``server_bind`` resolves the bind address with
    ``socket.getfqdn``, which blocks about 35 s on GitHub's macOS runners
    (no PTR record for 127.0.0.1; ZETA-91). No test reads the name.
    """

    def server_bind(self) -> None:
        socketserver.TCPServer.server_bind(self)
        self.server_name = "localhost"
        self.server_port = self.server_address[1]

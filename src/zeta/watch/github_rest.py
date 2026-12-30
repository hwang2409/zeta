"""Bounded GitHub.com REST transport for a single off-loop authority gate."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import httpx

from ..core.http_privacy import private_http_io
from .github import EvidenceUnavailable
from .polling import RateLimited

_RESPONSE_MAX = 2 * 1024 * 1024


class AuthRejected(EvidenceUnavailable):
    """The presented bearer was rejected by GitHub (HTTP 401 or non-rate-limit 403)."""


class GitHubREST:
    def __init__(
        self, runner: asyncio.Runner, client: httpx.AsyncClient,
        monotonic: Callable[[], float], clock: Callable[[], float],
    ) -> None:
        self._runner = runner
        self._client = client
        self._monotonic = monotonic
        self._clock = clock

    @classmethod
    @contextmanager
    def open(
        cls, transport: httpx.AsyncBaseTransport | None,
        monotonic: Callable[[], float], clock: Callable[[], float],
    ) -> Iterator[GitHubREST]:
        with asyncio.Runner() as runner:
            with private_http_io():
                client = httpx.AsyncClient(
                    base_url="https://api.github.com", headers={
                        "Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28",
                        "Accept-Encoding": "identity",
                    }, timeout=4, follow_redirects=False, trust_env=False, transport=transport,
                )
            try:
                yield cls(runner, client, monotonic, clock)
            finally:
                async def close() -> None:
                    with private_http_io():
                        await client.aclose()

                with private_http_io():
                    runner.run(close())

    def request(
        self, path: str, bearer: str, deadline: float, *, body: dict[str, Any] | None = None,
    ) -> tuple[object, bool]:
        remaining = deadline - self._monotonic()
        if remaining <= 0:
            raise EvidenceUnavailable("GitHub watch deadline exceeded")
        try:
            with private_http_io():
                result = self._runner.run(self._request(path, bearer, remaining, body))
        except AuthRejected:
            raise
        except (httpx.HTTPError, TimeoutError, UnicodeError, ValueError):
            raise EvidenceUnavailable("GitHub watch evidence is unavailable") from None
        if self._monotonic() >= deadline:
            raise EvidenceUnavailable("GitHub watch deadline exceeded")
        return result

    async def _request(
        self, path: str, bearer: str, remaining: float, body: dict[str, Any] | None,
    ) -> tuple[object, bool]:
        # The JWT and installation token must never share ambient cookies/auth.
        self._client.cookies.clear()
        with private_http_io():
            async with asyncio.timeout(remaining), self._client.stream(
                "GET" if body is None else "POST", path,
                headers={"Authorization": "Bearer " + bearer}, json=body,
            ) as response:
                retry = response.headers.get("Retry-After", "")
                limited = response.headers.get("X-RateLimit-Remaining") == "0" or retry.isdecimal()
                if response.status_code == 429 or response.status_code == 403 and limited:
                    raw = response.headers.get("X-RateLimit-Reset", "")
                    reset = int(raw) if raw.isdecimal() and len(raw) < 12 else 0
                    if retry.isdecimal() and len(retry) < 9:
                        reset = max(reset, self._clock() + int(retry))
                    raise RateLimited(reset)
                if response.status_code in (401, 403):
                    raise AuthRejected("GitHub watch authorization rejected")
                if body is None and response.status_code == 404:
                    return None, False
                if response.status_code != (200 if body is None else 201):
                    raise EvidenceUnavailable("GitHub watch request denied")
                if response.headers.get("Content-Encoding", "identity") != "identity":
                    raise EvidenceUnavailable("unexpected GitHub watch content encoding")
                raw = bytearray()
                async for chunk in response.aiter_bytes():
                    if len(raw) + len(chunk) > _RESPONSE_MAX:
                        raise EvidenceUnavailable("GitHub watch response bound exceeded")
                    raw.extend(chunk)
                # Never follow provider-supplied URLs. Evidence reads only take the
                # next numbered page of the same endpoint.
                return json.loads(raw), "next" in response.links

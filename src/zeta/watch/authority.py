"""Explicit host-owned GitHub authority. No fallback to gh or client login.

Set ZETA_WATCH_GITHUB_TOKEN in the host process environment. This authority
is GitHub.com only. Call off-loop; no redirects, proxy env, or token output.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Any

import httpx

from .github import EvidenceUnavailable, ReadREST, _int, _object, _repo
from .polling import RateLimited, Repository

_LOCATOR = "env:ZETA_WATCH_GITHUB_TOKEN"
_TOKEN = re.compile(r"(?:gh[pousr]_[A-Za-z0-9]{30,255}|github_pat_[A-Za-z0-9_]{60,255})")
_RESPONSE_MAX = 2 * 1024 * 1024


class WatchAccessRefused(ValueError):
    """No matching watch authority, without disclosing existence."""


@dataclass(frozen=True, slots=True)
class GitHubGrant:
    host: str
    repository: str
    locator: str
    account_id: int
    repository_id: int
    credential_id: str
    scopes: tuple[str, ...]

    def binding(self) -> dict[str, Any]:
        return {**asdict(self), "scopes": list(self.scopes)}


def _scopes(raw: str) -> tuple[str, ...]:
    scopes = tuple(sorted({piece.strip() for piece in raw.split(",") if piece.strip()}))
    if len(scopes) > 32 or any(re.fullmatch(r"[a-z:_-]{1,40}", scope) is None for scope in scopes):
        raise WatchAccessRefused("GitHub credential scope is unavailable")
    return scopes


@contextmanager
def github_authority(
    repo: Repository, *, host_owner: bool,
    expected: Mapping[str, Any] | None = None,
    transport: httpx.BaseTransport | None = None,
) -> Iterator[tuple[GitHubGrant, ReadREST]]:
    """Prove the exact current host grant before yielding a scoped reader.

    The caller must have reached the host-owner authorization seam, not simply
    possess a session or project scope. Reopen on use, including replay.
    """
    if not host_owner or repo.host != "github.com":
        raise WatchAccessRefused("no matching host GitHub watch authority")
    token = os.environ.get("ZETA_WATCH_GITHUB_TOKEN", "")
    if not _TOKEN.fullmatch(token):
        raise WatchAccessRefused("host GitHub watch authority is not configured")
    # Only high-entropy GitHub token shapes are admitted. Keep a domain-specific
    # one-way change detector, never the token, URL credentials, or a gh login.
    credential_id = hashlib.sha256(b"zeta-watch-gh-v1\0" + token.encode("ascii")).hexdigest()
    if expected is not None and (expected.get("locator") != _LOCATOR
                                 or expected.get("credential_id") != credential_id):
        raise WatchAccessRefused("the bound GitHub watch credential has changed")
    prefix = "/repos/" + repo.name
    deadline = time.monotonic() + 25
    with httpx.Client(
        base_url="https://api.github.com", headers={
            "Authorization": "Bearer " + token, "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }, timeout=4, follow_redirects=False, trust_env=False, transport=transport,
    ) as client:
        def read(path: str) -> tuple[Any, tuple[str, ...]]:
            if time.monotonic() >= deadline:
                raise EvidenceUnavailable("GitHub watch deadline exceeded")
            try:
                with client.stream("GET", path) as response:
                    retry = response.headers.get("Retry-After", "")
                    limited = response.headers.get("X-RateLimit-Remaining") == "0" or retry.isdecimal()
                    if response.status_code == 429 or response.status_code == 403 and limited:
                        raw = response.headers.get("X-RateLimit-Reset", "")
                        reset = int(raw) if raw.isdecimal() and len(raw) < 12 else 0
                        if retry.isdecimal() and len(retry) < 9:
                            reset = max(reset, time.time() + int(retry))
                        raise RateLimited(reset)
                    if response.status_code == 404:
                        return None, ()
                    if response.status_code != 200:
                        raise EvidenceUnavailable("GitHub watch evidence is unavailable")
                    raw = bytearray()
                    for chunk in response.iter_bytes(chunk_size=8192):
                        if len(raw) + len(chunk) > _RESPONSE_MAX or time.monotonic() >= deadline:
                            raise EvidenceUnavailable("GitHub watch response bound exceeded")
                        raw.extend(chunk)
                    return json.loads(raw), _scopes(response.headers.get("X-OAuth-Scopes", ""))
            except (httpx.HTTPError, UnicodeError, json.JSONDecodeError):
                raise EvidenceUnavailable("GitHub watch evidence is unavailable") from None

        def scoped_read(path: str) -> object:
            bare = path.split("?", 1)[0]
            if (bare != prefix and not bare.startswith(prefix + "/")
                or "\\" in bare or any(part in {".", ".."} for part in bare.split("/"))):
                raise EvidenceUnavailable("GitHub watch request outside repository scope")
            return read(path)[0]

        try:
            user, scopes = read("/user")
            repository, _ = read(prefix)
            repository = _object(repository)
            if _repo(repository.get("full_name")) != repo.name:
                raise EvidenceUnavailable("GitHub repository identity changed")
            grant = GitHubGrant(repo.host, repo.name, _LOCATOR, _int(_object(user).get("id")),
                                _int(repository.get("id")), credential_id, scopes)
        except EvidenceUnavailable:
            raise WatchAccessRefused("GitHub watch grant is unavailable") from None
        if expected is not None and grant.binding() != expected:
            raise WatchAccessRefused("the bound GitHub watch grant has changed")
        yield grant, scoped_read

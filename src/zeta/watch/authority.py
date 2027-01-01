"""Explicit managed GitHub App authority. No environment or login fallback."""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from threading import RLock
from typing import Any
from urllib.parse import unquote, urlsplit

import httpx

from .github import (
    EvidenceUnavailable,
    PullRequestChecks,
    RunAttempt,
    _int,
    _list,
    _object,
    _repo,
)
from .github_rest import AuthRejected, GitHubREST
from .polling import Repository

_PR_PERMISSIONS = ("administration", "checks", "contents", "metadata", "pull_requests", "statuses")
_RUN_PERMISSIONS = ("actions", "metadata")
_EXPIRY_MARGIN = 5
_MAX_MINT_LIFETIME = 3700  # GitHub issues one-hour tokens; allow small clock skew.


class WatchAccessRefused(ValueError):
    """No matching watch authority, without disclosing existence."""


@dataclass(frozen=True, slots=True)
class GitHubGrant:
    """Owner-approved nonsecret tuple; verified independently on every use."""

    app_id: int
    installation_id: int
    repository_id: int
    repository: str
    permissions: tuple[str, ...]
    issuer: str

    def __post_init__(self) -> None:
        _int(self.app_id)
        _int(self.installation_id)
        _int(self.repository_id)
        object.__setattr__(self, "repository", _repo(self.repository))
        if self.permissions not in (_PR_PERMISSIONS, _RUN_PERMISSIONS):
            raise ValueError("unapproved GitHub watch permission set")
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,127}", self.issuer):
            raise ValueError("invalid managed watch issuer binding")

    def permission_map(self) -> dict[str, str]:
        return dict.fromkeys(self.permissions, "read")

    def binding(self) -> dict[str, Any]:
        return {
            "host": "github.com", "principal_kind": "github_app_installation",
            "app_id": self.app_id, "installation_id": self.installation_id,
            "repository_id": self.repository_id, "repository": self.repository,
            "permissions": self.permission_map(), "issuer": self.issuer,
        }


def _bearer(value: object) -> str:
    # Only validate safe header serialization. Shape never confers authority.
    if not isinstance(value, str) or re.fullmatch(r"[A-Za-z0-9._-]{1,8192}", value) is None:
        raise EvidenceUnavailable("invalid GitHub authorization response")
    return value


def _matches_repo(raw: object, grant: GitHubGrant) -> bool:
    row = _object(raw)
    return _int(row.get("id")) == grant.repository_id and _repo(row.get("full_name")) == grant.repository


@dataclass(slots=True)
class _MintFence:
    expires: float
    valid: bool = True


@dataclass(frozen=True, slots=True)
class _Mint:
    fence: _MintFence
    token: str = field(repr=False)


class GitHubAppIssuer:
    """One explicit managed grant and its in-memory mint, never a default.

    The managed host binds its trusted signer to this grant. The callback
    accepts the elapsed deadline and returns a GitHub App JWT using the
    host's credential/signing library. No key material enters this module.
    The owner supplies a nonblocking, revocation-fenced `is_current` check.
    """

    def __init__(
        self, grant: GitHubGrant, *, app_jwt: Callable[[float], str], is_current: Callable[[], bool],
        clock: Callable[[], float] = time.time, monotonic: Callable[[], float] = time.monotonic,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._grant = grant
        self._app_jwt = app_jwt
        self._is_current = is_current
        self._clock = clock
        self._monotonic = monotonic
        self._transport = transport
        self._mint: _Mint | None = None
        self._lock = RLock()
        self._generation = 0

    def invalidate(self) -> None:
        """Fence in-flight operations; the host owns durable grant revocation."""
        with self._lock:
            self._generation += 1
            self._mint = None

    def _check_fence(self, generation: int) -> None:
        with self._lock:
            current_generation = self._generation
        if not self._is_current() or generation != current_generation:
            raise EvidenceUnavailable("GitHub proof was invalidated")

    def _invalidate_mint(self, fence: _MintFence) -> None:
        with self._lock:
            fence.valid = False
            if self._mint is not None and self._mint.fence is fence:
                self._mint = None

    def _verify(
        self, rest: GitHubREST, deadline: float, generation: int,
    ) -> tuple[_Mint, float]:
        grant = self._grant
        permissions = grant.permission_map()
        try:
            jwt = _bearer(self._app_jwt(deadline))
        except Exception:  # noqa: BLE001 - do not propagate secret-bearing signer diagnostics
            raise EvidenceUnavailable("managed GitHub App signer is unavailable") from None
        self._check_fence(generation)
        raw, _ = rest.request(f"/repos/{grant.repository}/installation", jwt, deadline)
        installation = _object(raw)
        current = _object(installation.get("permissions"))
        if (_int(installation.get("id")) != grant.installation_id
            or _int(installation.get("app_id")) != grant.app_id
            or "suspended_at" not in installation or installation["suspended_at"] is not None
            or any(current.get(name) != level for name, level in permissions.items())):
            raise EvidenceUnavailable("GitHub installation approval is unavailable")
        with self._lock:
            mint = self._mint
            usable = mint is not None and mint.fence.valid
        if mint is None or not usable or mint.fence.expires <= self._clock() + _EXPIRY_MARGIN:
            self._check_fence(generation)
            payload, _ = rest.request(
                f"/app/installations/{grant.installation_id}/access_tokens", jwt, deadline,
                body={"repository_ids": [grant.repository_id], "permissions": permissions},
            )
            issued = _object(payload)
            if _object(issued.get("permissions")) != permissions:
                raise EvidenceUnavailable("GitHub mint did not have the exact approved scope")
            raw_expiry = issued.get("expires_at")
            if not isinstance(raw_expiry, str) or len(raw_expiry) > 40:
                raise EvidenceUnavailable("invalid GitHub mint expiry")
            try:
                expiry = datetime.fromisoformat(raw_expiry)
                if expiry.utcoffset() is None:
                    raise ValueError
                expires = expiry.timestamp()
                if not self._clock() + _EXPIRY_MARGIN < expires <= self._clock() + _MAX_MINT_LIFETIME:
                    raise ValueError
                mint = _Mint(_MintFence(expires), _bearer(issued.get("token")))
            except (ValueError, OverflowError, OSError):
                raise EvidenceUnavailable("invalid GitHub mint response") from None
        proof_until = min(deadline, self._monotonic() + mint.fence.expires - self._clock() - _EXPIRY_MARGIN)
        self._check_fence(generation)
        try:
            raw, has_next = rest.request("/installation/repositories?per_page=2&page=1", mint.token, proof_until)
        except AuthRejected:
            self._invalidate_mint(mint.fence)
            raise WatchAccessRefused("GitHub watch authorization was rejected") from None
        membership = _object(raw)
        rows = _list(membership.get("repositories"))
        if has_next or _int(membership.get("total_count")) != 1 or len(rows) != 1 or not _matches_repo(rows[0], grant):
            raise EvidenceUnavailable("GitHub bearer does not have the exact approved repository")
        with self._lock:
            if generation != self._generation:
                raise EvidenceUnavailable("GitHub proof was invalidated")
            if not mint.fence.valid:
                raise WatchAccessRefused("GitHub watch authorization was rejected")
            if (self._mint is None or not self._mint.fence.valid
                or mint.fence.expires >= self._mint.fence.expires):
                self._mint = mint
        return mint, proof_until


class GitHubProof:
    """Callable REST reader for one selector; only its age/fence survives close."""

    def __init__(
        self, issuer: GitHubAppIssuer, selector: RunAttempt | PullRequestChecks,
        rest: GitHubREST, mint: _Mint, deadline: float, generation: int,
    ) -> None:
        self._issuer, self._selector = issuer, selector
        self._rest = rest
        self._mint: _Mint | None = mint
        self._mint_fence = mint.fence
        self._deadline, self._generation = deadline, generation
        self._usable = True

    def require_current(self) -> None:
        issuer = self._issuer
        with issuer._lock:
            valid = self._usable and self._mint_fence.valid and self._generation == issuer._generation
        if (not valid or not issuer._is_current()
            or issuer._monotonic() >= self._deadline
            or issuer._clock() + _EXPIRY_MARGIN >= self._mint_fence.expires):
            raise WatchAccessRefused("GitHub watch proof is no longer current")

    @contextmanager
    def effect(self) -> Iterator[None]:
        """Serialize local invalidation with a short, synchronous effect (no provider I/O)."""
        lock = self._issuer._lock
        if not lock.acquire(blocking=False):
            raise WatchAccessRefused("GitHub watch proof is being updated")
        try:
            self.require_current()
            yield
        finally:
            lock.release()

    @contextmanager
    def effect_with(self, evidence: GitHubProof) -> Iterator[None]:
        if self._issuer is not evidence._issuer or self._generation != evidence._generation:
            raise WatchAccessRefused("GitHub watch admission changed")
        with self.effect():
            evidence.require_current()
            yield

    def __call__(self, path: str) -> object:
        mint = self._mint
        if mint is None:
            raise WatchAccessRefused("GitHub watch reader has closed")
        self.require_current()
        selector = self._selector
        prefix = f"/repos/{selector.repo}"
        if not path.startswith(prefix + "/"):
            raise EvidenceUnavailable("GitHub read outside approved selector")
        parsed = urlsplit(path)
        relative = parsed.path.removeprefix(prefix)
        if any(c in path for c in ("\\", "\r", "\n", "\t")) or parsed.fragment:
            raise EvidenceUnavailable("GitHub read outside approved selector")
        identity_key = None
        if isinstance(selector, RunAttempt):
            base = f"/actions/runs/{selector.run_id}/attempts/{selector.attempt}"
            if relative == base:
                identity_key = "repository"
            elif relative != base + "/jobs":
                raise EvidenceUnavailable("GitHub read outside exact run attempt")
        elif relative == f"/pulls/{selector.pr}":
            identity_key = "base"
        elif branch_path := re.fullmatch(
            r"/(?:branches/([^/]+)(?:/protection/required_status_checks)?|rules/branches/([^/]+))", relative,
        ):
            branch = unquote(branch_path[1] or branch_path[2])
            if any(part in {"", ".", ".."} for part in branch.split("/")) or re.search(r"[\x00-\x20#?%\\]", branch):
                raise EvidenceUnavailable("invalid GitHub branch ref")
        elif not re.fullmatch(r"/commits/[0-9a-f]{40}(?:/check-runs|/statuses)?|/compare/[0-9a-f]{40}\.\.\.[0-9a-f]{40}", relative):
            raise EvidenceUnavailable("GitHub read outside exact PR evidence")
        if relative.endswith("/check-runs"):
            query = r"filter=all&per_page=100&page=[1-4]"
        elif relative.endswith(("/jobs", "/statuses")) or relative.startswith("/rules/branches/"):
            query = r"per_page=100&page=[1-4]"
        else:
            query = ""
        if re.fullmatch(query, parsed.query) is None:
            raise EvidenceUnavailable("invalid GitHub evidence pagination")
        try:
            raw, has_next = self._rest.request(path, mint.token, self._deadline)
        except AuthRejected:
            with self._issuer._lock:
                self._usable = False
            self._issuer._invalidate_mint(self._mint_fence)
            raise WatchAccessRefused("GitHub watch authorization was rejected") from None
        except EvidenceUnavailable:
            with self._issuer._lock:
                self._usable = False
            raise
        self.require_current()
        if has_next:
            # A short page with a next link is not the complete policy or
            # evidence. Do not let the evidence adapter treat it as complete.
            rows = raw if isinstance(raw, list) else _object(raw).get("jobs" if relative.endswith("/jobs") else "check_runs")
            if len(_list(rows)) != 100 or not parsed.query or parsed.query.endswith("page=4"):
                raise EvidenceUnavailable("incomplete GitHub evidence pagination")
            if isinstance(raw, Mapping) and raw.get("total_count") == int(parsed.query[-1]) * 100:
                raise EvidenceUnavailable("inconsistent GitHub evidence pagination")
        if raw is not None and identity_key is not None:
            identity = _object(raw).get(identity_key)
            repo = _object(identity).get("repo") if identity_key == "base" else identity
            if not _matches_repo(repo, self._issuer._grant):
                raise EvidenceUnavailable("GitHub evidence repository identity changed")
        return raw


@contextmanager
def github_authority(
    repo: Repository, *, host_owner: bool, expected: Mapping[str, Any] | None = None,
    issuer: GitHubAppIssuer | None = None, selector: RunAttempt | PullRequestChecks | None = None,
) -> Iterator[tuple[GitHubGrant, GitHubProof]]:
    """Open one bounded read gate off-loop; reaffirm proof before effects.

    Ops owns issuer selection and the deployment/admission fence. An old
    fingerprint-only row never matches this stable binding.
    """
    if not host_owner or repo.host != "github.com" or issuer is None or selector is None:
        raise WatchAccessRefused("no matching host GitHub watch authority")
    grant = issuer._grant
    deadline = issuer._monotonic() + 25
    with issuer._lock:
        generation = issuer._generation
    permissions = _RUN_PERMISSIONS if isinstance(selector, RunAttempt) else _PR_PERMISSIONS
    if (not isinstance(selector, (RunAttempt, PullRequestChecks)) or selector.repo != repo.name or grant.repository != repo.name or grant.permissions != permissions
        or not issuer._is_current() or expected is not None and (
            grant.binding() != expected
            or any(type(expected.get(key)) is not int for key in ("app_id", "installation_id", "repository_id"))
        )):
        raise WatchAccessRefused("no matching host GitHub watch authority")
    with GitHubREST.open(issuer._transport, issuer._monotonic, issuer._clock) as rest:
        try:
            mint, proof_until = issuer._verify(rest, deadline, generation)
        except EvidenceUnavailable:
            with issuer._lock:
                if generation == issuer._generation:
                    issuer._generation += 1
            raise WatchAccessRefused("GitHub watch grant is unavailable") from None
        proof = GitHubProof(issuer, selector, rest, mint, proof_until, generation)
        proof.require_current()
        try:
            yield grant, proof
        finally:
            proof._mint = None

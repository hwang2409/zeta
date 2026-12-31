"""The host's one GitHub watch authority: a deployment gate over home settings.

`[watch.github_app]` in home settings is the only source. The host builds one
issuer per approved (app, installation, repository, permission set) and
resolves it only while every host term holds and the owner's root runs on a
native backend route. Absent or refused, effects stay `None` (fail closed).
"""

from __future__ import annotations

import base64
import json
import os
import stat
import time
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import httpx

from ..config.settings import Settings, WatchGitHubApp
from ..core.agent_state import LoadedAgentLifecycle, read_agent_lifecycle_state
from ..core.session import read_session_metadata
from ..core.session_files import child_directory, session_root
from ..core.store._child_runs import child_run_segments
from ..models.catalog import PROVIDERS
from .authority import _PR_PERMISSIONS, _RUN_PERMISSIONS, GitHubAppIssuer, GitHubGrant
from .effects import ReferenceAudience, Selector, WatchEffects
from .github import RunAttempt
from .references import WatchOwner

if TYPE_CHECKING:
    from cryptography.hazmat.primitives.asymmetric import rsa

# Persisted in each watch row's binding: a renamed issuer never matches old rows.
ISSUER = "zeta-home-github-app"
_MAX_KEY_BYTES = 64 * 1024
_JWT_LIFETIME = 540  # GitHub allows at most 10 minutes; leave room for skew.


class _SignerUnavailable(Exception):
    """The key file cannot sign now. Carries no path contents or key bytes."""


@dataclass(frozen=True, slots=True)
class DeploymentGate:
    """Interim host proof: owner-only home, a local surface, a native route per root."""

    home: Path
    surface: Literal["tui", "serve"]
    # tui: an interactive terminal; serve: only a Unix listener.
    local: bool

    @classmethod
    def tui(cls, home: Path, *, interactive: bool) -> DeploymentGate:
        return cls(Path(home), "tui", interactive)

    @classmethod
    def serve(cls, home: Path, *, unix_only: bool) -> DeploymentGate:
        return cls(Path(home), "serve", unix_only)

    def refusal(self, config: WatchGitHubApp) -> str | None:
        """The first host term that fails now, as a short reason; `None` when all hold."""
        for term in HOST_TERMS:
            reason = term(self, config)
            if reason is not None:
                return reason
        return None

    def route_refusal(self, owner: WatchOwner) -> str | None:
        """Refuse a root not on a native backend, and an external-harness child run."""
        sessions = self.home / "sessions"
        root = owner.root.source_session_id
        try:
            if read_session_metadata(sessions, root).provider not in PROVIDERS:
                return "root backend is not native"
            if owner.run is None:
                return None
            with ExitStack() as stack:
                fd = stack.enter_context(child_directory(stack.enter_context(session_root(sessions)), root))
                for segment in child_run_segments(root, owner.run):
                    fd = stack.enter_context(child_directory(stack.enter_context(child_directory(fd, "agents")), str(segment)))
                lifecycle = read_agent_lifecycle_state(fd, Path("agent_lifecycle.json"))
            if not isinstance(lifecycle, LoadedAgentLifecycle) or lifecycle.value.get("handle") != owner.run:
                return "child route is unavailable"
            if "harness" in lifecycle.value:
                return "external harness"
        except (OSError, ValueError):
            return "root route is unavailable"
        return None


def _owner_home(gate: DeploymentGate, _: WatchGitHubApp) -> str | None:
    try:
        info = os.stat(gate.home)
    except OSError:
        return "home is unavailable"
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid():
        return "home is not owned by this user"
    if stat.S_IMODE(info.st_mode) != 0o700:
        return "home is not mode 0700"
    return None


def _local_surface(gate: DeploymentGate, _: WatchGitHubApp) -> str | None:
    if gate.local:
        return None
    return "not an interactive terminal" if gate.surface == "tui" else "serve has a TCP listener"


def _key_file(info: os.stat_result) -> str | None:
    if not stat.S_ISREG(info.st_mode):
        return "private key is not a regular file"
    if info.st_uid != os.geteuid():
        return "private key is not owned by this user"
    if info.st_mode & 0o077:
        return "private key is not owner-only (0600)"
    return None


def _private_key(_: DeploymentGate, config: WatchGitHubApp) -> str | None:
    try:
        info = os.lstat(config.private_key_path)
    except FileNotFoundError:
        return "private key is missing"
    except OSError:
        return "private key is unavailable"
    return _key_file(info)


# Every term must hold at resolve time and in each issuer's `is_current`.
# Ops launch provenance (ZETA-618) joins this tuple as one more term.
HOST_TERMS: tuple[Callable[[DeploymentGate, WatchGitHubApp], str | None], ...] = (
    _owner_home, _local_surface, _private_key,
)


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


class _AppSigner:
    """Signs a GitHub App JWT; reads the key file at each call and keeps no key bytes."""

    __slots__ = ("_app_id", "_path")

    def __init__(self, app_id: int, path: Path) -> None:
        self._app_id = app_id
        self._path = path

    def __repr__(self) -> str:
        return f"_AppSigner(app_id={self._app_id})"

    def _load(self) -> rsa.RSAPrivateKey:
        # Loaded at sign time so product entry paths never import cryptography.
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric import rsa

        try:
            fd = os.open(self._path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
        except OSError:
            raise _SignerUnavailable from None
        try:
            if _key_file(os.fstat(fd)) is not None:
                raise _SignerUnavailable
            with os.fdopen(os.dup(fd), "rb") as handle:
                pem = handle.read(_MAX_KEY_BYTES + 1)
        finally:
            os.close(fd)
        if len(pem) > _MAX_KEY_BYTES:
            raise _SignerUnavailable
        try:
            key = serialization.load_pem_private_key(pem, password=None)
        except (TypeError, ValueError):
            raise _SignerUnavailable from None
        finally:
            del pem
        if not isinstance(key, rsa.RSAPrivateKey):
            raise _SignerUnavailable
        return key

    def __call__(self, _deadline: float) -> str:
        issued = int(time.time()) - 60
        header = _b64(json.dumps({"alg": "RS256", "typ": "JWT"}, separators=(",", ":")).encode())
        claims = _b64(json.dumps(
            {"iat": issued, "exp": issued + 60 + _JWT_LIFETIME, "iss": str(self._app_id)},
            separators=(",", ":"),
        ).encode())
        signing_input = f"{header}.{claims}".encode("ascii")
        from cryptography.hazmat.primitives import hashes
        from cryptography.hazmat.primitives.asymmetric import padding

        signature = self._load().sign(signing_input, padding.PKCS1v15(), hashes.SHA256())
        return f"{header}.{claims}.{_b64(signature)}"


def _permissions(selector: Selector) -> tuple[str, ...]:
    return _RUN_PERMISSIONS if isinstance(selector, RunAttempt) else _PR_PERMISSIONS


def host_watch_effects(
    settings: Settings, gate: DeploymentGate, *, transport: httpx.AsyncBaseTransport | None = None,
) -> WatchEffects | None:
    """Build the host's watch effects, or `None` when unconfigured or gated off.

    Settings are read once: removing `[watch.github_app]` takes effect at the
    next start. Each issuer's `is_current` rechecks every host term, so a lost
    term (key file removed or loosened, home mode changed) fences proofs now.
    """
    config = settings.watch_github_app
    if config is None or gate.refusal(config) is not None:
        return None
    signer = _AppSigner(config.app_id, config.private_key_path)

    def is_current() -> bool:
        return gate.refusal(config) is None

    issuers: Mapping[tuple[str, tuple[str, ...]], GitHubAppIssuer] = {
        (grant.repository, grant.permissions): GitHubAppIssuer(
            grant, app_jwt=signer, is_current=is_current, transport=transport,
        )
        for repository_id, name in config.repositories
        for permissions in (_PR_PERMISSIONS, _RUN_PERMISSIONS)
        for grant in (GitHubGrant(config.app_id, config.installation_id, repository_id, name, permissions, ISSUER),)
    }

    def resolve(owner: WatchOwner, selector: Selector) -> GitHubAppIssuer | None:
        if not is_current():
            for held in issuers.values():
                held.invalidate()
            return None
        found = issuers.get((selector.repo, _permissions(selector)))
        if found is None or gate.route_refusal(owner) is not None:
            return None
        return found

    def resolve_reference(audience: ReferenceAudience, selector: Selector) -> GitHubAppIssuer | None:
        return resolve(audience.owner, selector)

    return WatchEffects(resolve, resolve_reference)


def host_watch_notice(settings: Settings, gate: DeploymentGate) -> str | None:
    """One startup notice when watches are configured but this host gates them off."""
    config = settings.watch_github_app
    reason = None if config is None else gate.refusal(config)
    return None if reason is None else f"github watches off: {reason}"

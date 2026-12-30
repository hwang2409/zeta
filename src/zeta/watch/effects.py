"""External watch effects of an admitted, protected owner. No ambient authority."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from ..storage_format import ACCEPTED_KEY_SETS
from .authority import (
    GitHubAppIssuer,
    GitHubGrant,
    GitHubProof,
    WatchAccessRefused,
    github_authority,
)
from .github import PullRequestChecks, RunAttempt
from .polling import Repository
from .references import WatchOwner

if TYPE_CHECKING:
    from ..durable_roles.records import RoleRef

Selector = RunAttempt | PullRequestChecks


@dataclass(frozen=True, slots=True)
class ReferenceAudience:
    project: str
    role: str
    generation: int
    owner: WatchOwner
    ref: RoleRef
    action: Literal["receipt", "transfer", "dispatch"]


def external_selector(raw: Mapping[str, Any]) -> Selector:
    if raw.get("selector") == "gh_run" and set(raw) == ACCEPTED_KEY_SETS["watch_spec.gh_run"]:
        return RunAttempt(raw["repo"], raw["run_id"], raw["attempt"])
    if raw.get("selector") == "pr_checks" and set(raw) == ACCEPTED_KEY_SETS["watch_spec.pr_checks"]:
        return PullRequestChecks(raw["repo"], raw["pr"], raw["head"])
    raise WatchAccessRefused("invalid external watch selector")


@dataclass(frozen=True, slots=True)
class WatchEffects:
    """The watch-side entry from the protected host lifecycle, not from a request.

    Resolve only for the exact, currently admitted owner generation and
    selector, on the approved route. Return the same issuer while that
    admission holds. On invalidation the host must invalidate the issuer
    before allowing another admission; `is_current` must also fail while held.
    Detached projection must enter with its own authorized owner admission.
    No installed host in this checkpoint supplies this dependency.
    """

    resolve: Callable[[WatchOwner, Selector], GitHubAppIssuer | None]
    resolve_reference: Callable[[ReferenceAudience, Selector], GitHubAppIssuer | None] | None = None

    @contextmanager
    def open(
        self, owner: WatchOwner, selector: Selector, *, expected: Mapping[str, Any] | None = None,
    ) -> Iterator[tuple[GitHubGrant, GitHubProof]]:
        issuer = self.resolve(owner, selector)
        with github_authority(Repository("github.com", selector.repo), host_owner=True,
                              issuer=issuer, selector=selector, expected=expected) as authority:
            yield authority

    @contextmanager
    def open_reference(
        self, audience: ReferenceAudience, selector: Selector, *, expected: Mapping[str, Any],
    ) -> Iterator[tuple[GitHubGrant, GitHubProof]]:
        """Ask the host for an independently admitted exact-role proof. Never fall back to resolve."""
        resolver = self.resolve_reference
        issuer = resolver(audience, selector) if resolver is not None else None
        with github_authority(Repository("github.com", selector.repo), host_owner=True,
                              issuer=issuer, selector=selector, expected=expected) as authority:
            yield authority

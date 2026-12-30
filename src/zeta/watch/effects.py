"""External watch effects of an admitted, protected owner. No ambient authority."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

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

Selector = RunAttempt | PullRequestChecks


def external_selector(raw: Mapping[str, Any]) -> Selector:
    if raw.get("selector") == "gh_run" and set(raw) == {"selector", "repo", "run_id", "attempt"}:
        return RunAttempt(raw["repo"], raw["run_id"], raw["attempt"])
    if raw.get("selector") == "pr_checks" and set(raw) == {"selector", "repo", "pr", "head"}:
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

    @contextmanager
    def open(
        self, owner: WatchOwner, selector: Selector, *, expected: Mapping[str, Any] | None = None,
    ) -> Iterator[tuple[GitHubGrant, GitHubProof]]:
        issuer = self.resolve(owner, selector)
        with github_authority(Repository("github.com", selector.repo), host_owner=True,
                              issuer=issuer, selector=selector, expected=expected) as authority:
            yield authority

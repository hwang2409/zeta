"""Resolve deferred references against committed root delivery rows."""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
from typing import TYPE_CHECKING
from weakref import WeakValueDictionary

from ...runtime.offload import await_joined_offload
from . import CausalToolPolicyOwner, PolicyError, PolicyRevision

if TYPE_CHECKING:
    from ..checkpoints import ConversationEntry
    from ..store import ConversationStore


def _scan(store: ConversationStore, bounds: set[PolicyRevision]) -> dict[str, PolicyRevision]:
    ids = {bound.causal_policy_id for bound in bounds}
    latest: dict[str, PolicyRevision] = {}
    seen: set[PolicyRevision] = set()
    invalid: set[str] = set()

    def accept(entry: ConversationEntry) -> None:
        if "delivery_tool_policy" not in entry.data:
            return
        revision = PolicyRevision.from_stored(entry.data["delivery_tool_policy"])
        cause = revision.causal_policy_id
        if cause not in ids or cause in invalid:
            return
        previous = latest.get(cause)
        try:
            if (entry.data["method"] == "send") != (previous is None):
                raise PolicyError
            if previous != revision or entry.data["policy_request_digest"] == revision.policy_request_digest:
                revision.require_successor_of(previous)
            latest[cause] = revision
        except PolicyError:
            invalid.add(cause)
        if revision in bounds:
            seen.add(revision)

    # Use the strict physical load, not the model branch or the replay cache.
    # Results escape only after the full transcript has passed validation.
    with type(store)(
        store.root_dir, session_id=store.session_id, _read_only=True, _must_exist=True,
        _on_validated_delivery=accept,
    ):
        pass
    invalid.update(bound.causal_policy_id for bound in bounds - seen)
    return {cause: revision for cause, revision in latest.items() if cause not in invalid}


class DeferredPolicies:
    """One publication lock and shared live revision pointers for a root tree.

    Callers retain returned owners for the lifetime of their work. The index
    does not make historical causes live by itself.
    """

    def __init__(self, root: ConversationStore) -> None:
        self.root = root
        self.publication_lock = asyncio.Lock()
        self._live: WeakValueDictionary[str, CausalToolPolicyOwner] = WeakValueDictionary()

    def register(self, revision: PolicyRevision) -> CausalToolPolicyOwner:
        owner = CausalToolPolicyOwner(revision, publication_lock=self.publication_lock)
        self._live[revision.causal_policy_id] = owner
        return owner

    async def resolve(self, bounds: Iterable[PolicyRevision]) -> dict[str, CausalToolPolicyOwner]:
        async with self.publication_lock:
            return await self.resolve_locked(bounds)

    async def resolve_locked(self, bounds: Iterable[PolicyRevision]) -> dict[str, CausalToolPolicyOwner]:
        matching = {bound for bound in bounds if bound.root_session_id == self.root.session_id}
        found: dict[str, CausalToolPolicyOwner] = {}
        cold: set[PolicyRevision] = set()
        rejected: set[str] = set()
        for bound in matching:
            owner = self._live.get(bound.causal_policy_id)
            if owner is not None and owner.current == bound:
                found[bound.causal_policy_id] = owner
            elif owner is None or owner.current.covers(bound):
                # Monotonicity is not evidence that this historical revision
                # ever committed. Verify the exact bound in the physical log.
                cold.add(bound)
            else:
                rejected.add(bound.causal_policy_id)
        if cold:
            try:
                revisions = await await_joined_offload(_scan, self.root, cold)
            except (OSError, ValueError):
                revisions = {}
            rejected.update(bound.causal_policy_id for bound in cold if bound.causal_policy_id not in revisions)
            for cause, revision in revisions.items():
                if cause in rejected:
                    continue
                owner = self._live.get(cause)
                if owner is None:
                    found[cause] = self.register(revision)
                elif owner.current == revision:
                    found[cause] = owner
                else:
                    rejected.add(cause)
        return {cause: owner for cause, owner in found.items() if cause not in rejected}

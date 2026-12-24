"""Narrow the exact signed node budget for a launcher-created session."""

from __future__ import annotations

from dataclasses import asdict, replace

from ..authority import AuthorityTarget, wire
from ..authority.session import _budget, preparation_digest, read_only_publication
from ..authority.store import require_lock
from ..core.session import read_session_metadata
from ..core.session_operation.transaction import pin_directory, prove, read_operation
from ..core.session_tree_budget import BudgetWindowPolicy
from ..core.session_tree_budget.ledger import BudgetLimits
from .policy import Selection


def resolve(manager, state, node: AuthorityTarget, selection: Selection, prepared, *, now):
    """Called under authority lock, off-loop, before publishing the new root."""
    require_lock()
    active = state["active_policy"]
    wire.require(active is not None, "policy_required")
    policy = active["tbs"]
    node_session = wire.pattern(node.session_id, r"[0-9a-f]{32}")
    wire.require(node.project_id == selection.project_id and node.attention_id is None, "target_mismatch")
    reservation_target = replace(node, session_id=None)
    wire.valid_at(wire.interval(policy["issued_at"], policy["expires_at"]), now)
    with read_only_publication(manager, node_session), pin_directory(manager, node_session) as fd:
        wire.require(fd is not None, "invalid_session_reservation")
        generation, artifact = read_operation(node_session, fd)
        wire.require(artifact is not None and artifact.state == "complete", "invalid_session_reservation")
        row = state.index.sessions.get(artifact.identity.operation_digest)
        wire.require(row is not None and row["state"] == "accepted"
                     and row["capability"] == "session.create"
                     and row["target_digest"] == wire.object_digest("target", asdict(reservation_target)),
                     "invalid_session_reservation")
        metadata = read_session_metadata(manager.sessions_dir, node_session, directory_fd=fd)
        wire.require(metadata.parent_session_id is None and metadata.project_id == selection.project_id,
                     "target_mismatch")
        wire.require(row["effect"] == {"kind": "admission", "id": node_session}
                     and (metadata.provider, metadata.model, metadata.cwd) == (
                         artifact.settings.provider, artifact.settings.model, artifact.settings.cwd,
                     ), "invalid_session_reservation")
        with _budget(manager, node_session)._reconciled_evidence(manager.observed_storage_epoch, fd) as (config, _):
            raw = replace(artifact, state="pending").encode()
            wire.require(config is not None and preparation_digest(raw, node_session, config) == row["preparation_digest"],
                         "invalid_session_reservation")
            prove(manager, node_session, fd, generation)
            total, daily = config["total_limits"], config["utc_day_limits"]
            limits = BudgetLimits(total["requests"], total["tokens"], total["provider_turns"])
            window = BudgetWindowPolicy.from_mapping(config["utc_day_policy"])
            wire.require(prepared.settings.session_tree_budget_window in (None, window), "invalid_session_budget")
            narrowed = selection.narrow(prepared, signed_budget=limits)
            narrowed = replace(narrowed, settings=replace(narrowed.settings, session_tree_budget_window=window))
            requested = narrowed.settings.session_tree_budget._counters()
            budgets = policy["budgets"]
            common = {"requests": min(requested.requests, daily["requests"]),
                      "provider_turns": min(requested.provider_turns, daily["provider_turns"])}
            result = {
                "total_limits": {**common, "tokens": min(requested.tokens, budgets["max_tree_observed_tokens"])},
                "utc_day_limits": {**common, "tokens": min(requested.tokens, daily["tokens"],
                                                          budgets["max_daily_observed_tokens"])},
                "utc_day_policy": window.to_wire(),
            }
            return narrowed, result


def publish(manager, opened, config):
    """Stage only through the existing reconciled budget owner."""
    require_lock()
    lease = opened.store.execution_lease
    lease.assert_owned()
    with _budget(manager, opened.metadata.session_id)._reconciled_reservation(
        manager.observed_storage_epoch, opened.store.directory_fd, config, create=True, pending=True,
    ):
        pass

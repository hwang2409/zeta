"""Prepare the reserved resident session before handing its lease to a process."""

from __future__ import annotations

from dataclasses import replace

from ..authority import AuthorityTarget, wire
from ..runtime.offload import await_joined_offload
from . import budget
from .custody import ControlOwner, validate_dispatch
from .policy import Headless
from .state import State


async def provision_resident(reservation, config, request, authority, manager, prepared):
    """Use the normal operation owner for the session and the signed ledger for its budget.

    The caller resolves the workspace and local provider settings before calling.
    Retries join the same operation and cannot replace another session's metadata.
    """
    row = await await_joined_offload(reservation.snapshot)
    selection = config.select(request)
    wire.require(config.device_id == reservation.device and isinstance(selection.adapter, Headless)
                 and config.digest == row["config_digest"]
                 and request.identity.operation_digest == reservation.operation_digest
                 and request.identity.request_digest == row["request_digest"]
                 and prepared.project_id == row["project_id"], "session_conflict")
    life = row["lifecycle"]
    wire.require(life["state"] == State.RESERVED, "operation_busy")

    def resolve(transaction):
        owner = ControlOwner(transaction)
        with owner.locked() as (_, controls):
            control = reservation._control(transaction, owner, controls, row)
            wire.require(control["custody"] == "dispatch_pending"
                         and authority._now() < wire.timestamp(control["dispatch"]["expires_at"]), "expired")
            wire.require(validate_dispatch(control["dispatch"]).request == request, "effect_conflict")
        node = AuthorityTarget(**control["target"])
        return budget.resolve(manager, transaction.read(), node, selection, prepared, now=authority._now())

    def prepare():
        with authority._transaction() as transaction:
            narrowed, _ = resolve(transaction)
        # The reconciled ledger owns the effective limits. Do not also create an
        # ordinary local budget from the session operation artifact.
        return replace(narrowed, settings=replace(narrowed.settings, session_tree_budget=None,
                                                  session_tree_budget_window=None, assignment_limit=None))

    def finish(opened):
        with authority._transaction() as transaction:
            narrowed, limits = resolve(transaction)
            meta = opened.metadata
            wire.require((meta.session_id, meta.project_id, meta.provider, meta.model, meta.cwd,
                          meta.approval_mode, meta.tool_allow, meta.tool_deny, meta.tool_allow_layers) == (
                row["session_id"], row["project_id"], narrowed.settings.provider, narrowed.settings.model,
                narrowed.settings.cwd, narrowed.settings.approval_mode, narrowed.tool_allow,
                narrowed.tool_deny, narrowed.tool_allow_layers,
            ) and meta.parent_session_id is None and not meta.relay_assignment_senders
                and meta.relay_address in {None, row["relay_address"]}, "session_conflict")
            budget.publish(manager, opened, limits)
            manager.set_relay_address(meta, row["relay_address"])
            return reservation.advance(life["revision"], State.SESSION_READY)

    operation = await manager.create_or_recover_operation(request.operation_id, {}, prepare=prepare)
    try:
        return await await_joined_offload(finish, operation.opened)
    finally:
        await await_joined_offload(operation.close)

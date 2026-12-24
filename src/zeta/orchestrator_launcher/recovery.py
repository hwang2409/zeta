"""Replay screened control requests through the exact active session owner."""

from __future__ import annotations

from ..authority import AuthorityPolicy, AuthorityRefusal, wire
from ..config.home_settings import HomeSettingsError
from ..core.session_files import SessionError, atomic_publish_file
from ..runtime.offload import await_joined_offload
from .custody import FILE, ControlOwner, expire_pending
from .dispatch_request import ChildRequest, decode_control
from .launch import dispatch
from .state import TransitionRefused


def _pending(home, session):
    authority = AuthorityPolicy(home)
    with authority._transaction() as transaction:
        state = transaction.read()
        if state is None:
            return ()
        owner = ControlOwner(transaction)
        try:
            with owner.locked() as (directory, rows):
                owner.require_exact_rows(state, rows)
                selected = []
                changed = False
                now = authority._now()
                for entry in rows.values():
                    if entry["custody"] != "dispatch_pending":
                        continue
                    if now >= wire.timestamp(entry["dispatch"]["expires_at"]):
                        expire_pending(entry)
                        changed = True
                    elif entry["target"]["session_id"] == session:
                        selected.append(entry)
                if changed:
                    atomic_publish_file(directory, FILE, owner._encoded(rows))
                return tuple(selected)
        except FileNotFoundError:
            return ()


def _record(home, expected, code, terminal):
    with AuthorityPolicy(home)._transaction() as transaction:
        state = transaction.read()
        wire.require(state is not None, "effect_missing")
        owner = ControlOwner(transaction)
        with owner.locked() as (directory, rows):
            owner.require_exact_rows(state, rows)
            entry = rows.get(expected["join"]["receipt_id"])
            wire.require(entry == expected, "effect_conflict")
            entry["state"] = code
            if terminal:
                entry["custody"] = "handed_off"
                del entry["dispatch"]
            atomic_publish_file(directory, FILE, owner._encoded(rows))


async def _child(loop, request):
    from ..agent.child_run_owner import ChildControlError, cancel_child_run
    from ..agent.runner import spawn_child
    from ..core.child_runs import TERMINAL_AGENT_STATES
    from ..core.child_spawn_operation import (
        ChildSpawnOperationIdentity,
        ParentGeneration,
        read_aggregate,
    )

    params = request.wire_params
    try:
        if request.action == "child.cancel":
            status = await cancel_child_run(loop, params["run_id"])
            return status, status in TERMINAL_AGENT_STATES
        if loop._turn_active:
            return "operation_busy", False
        await spawn_child(loop, agent_type=params["agent_type"], task=params["task"], model=params["model"],
                          cwd=None, worktree=params["worktree"], operation_id=params["operation_id"],
                          wire_params=params, return_outcome=True)
        return "completed", True
    except ChildControlError as exc:
        code = exc.code
        if code in {"child_run_not_found", "child_run_spawn_operation_conflict", "child_run_spawn_operation_capacity"}:
            return code, True
        if code == "operation_busy":
            return code, False
        if request.action == "child.spawn":
            identity = ChildSpawnOperationIdentity.from_wire(params["operation_id"], params)

            def terminal_record():
                parent = ParentGeneration.from_store(loop.store)
                row = read_aggregate(parent).get(identity.operation_digest)
                return (row is not None and row.request_identity_digest == identity.request_identity_digest
                        and row.state in {"failed", "unavailable"})

            return "state_unavailable", await await_joined_offload(terminal_record)
        return "state_unavailable", False


async def recover(home, loop):
    """Already-accepted custody does not require the relay row to still exist."""
    try:
        entries = await await_joined_offload(_pending, home, loop.store.session_id)
        for entry in entries:
            loop.store.execution_lease.assert_owned()
            if loop.agent_depth != 0 or loop.tool_registry.project_id != entry["target"]["project_id"]:
                continue
            if AuthorityPolicy(home)._now() >= wire.timestamp(entry["dispatch"]["expires_at"]):
                continue
            request = decode_control(entry["dispatch"]["canonical_request"].encode()).request
            if isinstance(request, ChildRequest):
                code, terminal = await _child(loop, request)
            else:
                if loop._relay_session is None or not loop._durable_relay:
                    continue
                manager, _ = loop._relay_session
                try:
                    code, terminal = await dispatch(manager, entry, request)
                except TransitionRefused as exc:
                    code, terminal = exc.reason, False
                except (AuthorityRefusal, HomeSettingsError, OSError, SessionError, ValueError):
                    code, terminal = "state_unavailable", False
            if terminal or code != entry["state"]:
                await await_joined_offload(_record, home, entry, code, terminal)
    except (AuthorityRefusal, OSError, SessionError, ValueError):
        # Do not leak request/config data, and do not execute against unproved state.
        return

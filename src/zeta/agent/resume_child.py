"""Reconstruct suspended background runtimes under their existing subtree lease."""

from __future__ import annotations

import asyncio
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..accounts.pins import account_pin_key
from ..accounts.session import api_key_mode
from ..acp._child import _ExternalChild
from ..core.abort import AbortSignal
from ..core.checkpoints import _now
from ..core.child_lifecycle import resolve_recorded_child_model
from ..core.delivery_tool_policy import (
    EXTERNAL_HARNESS_CODE,
    EXTERNAL_HARNESS_MESSAGE,
    PolicyRevision,
    combine_policy_owners,
)
from ..core.session_tree_budget import ExternalHarnessBudgetRefusal
from ..core.store._async_writes import (
    _CheckpointExternalChildCommand,
    _ChildActivityCommand,
    _ChildSuspensionCommand,
    _CloseChildApprovalHistoryCommand,
    _RepairChildInterruptionCommand,
    _SelectChildAccountsCommand,
)
from ..durable_roles.records import RoleError
from ..protocol.types import ToolCall
from ..runtime.approval_recovery import delegated_approval_ends, recover_store_approvals
from ..runtime.offload import await_joined_offload
from ..tools._shared import tool_process_record
from ..tools._shared.tool_process_record import OrphanedToolProcessError
from .background_lifecycle import (
    _complete_despite_cancellation,
    _recoverable_marker,
    finish_background_child,
)
from .child_context import (
    ChildRecoveryPolicyError,
    _build_child_loop,
    resolve_child_backend,
)
from .child_run_owner import ChildControlError
from .presets import AgentPreset
from .provider_failover import reconcile_after_restart
from .recovery_lease import acquire_recovery_subtree
from .resume_descriptor import child_policy_bounds, restore_preset
from .runner import _run_installed_child
from .tool_results import validated_tool_result
from .turn_limit import turn_control_for

if TYPE_CHECKING:
    from collections.abc import Mapping

    from ..core.delivery_tool_policy import CausalToolPolicyOwner
    from ..core.store import ConversationStore
    from ..runtime.loop import AgentLoop
    from .source_recovery import SourceRecovery


def _resolve_backend(parent: AgentLoop | SourceRecovery, saved: dict[str, Any], context: Any) -> Any:
    backend, error = resolve_child_backend(parent, saved["model"], pinned_context=context)
    if isinstance(error, ChildControlError):
        raise error
    if error or backend is None or getattr(backend, "provider", None) != saved["provider"]:
        raise ValueError("saved model or account is unavailable")
    return backend


async def repair_interrupted_child(root: ConversationStore, store: ConversationStore, run_id: str) -> None:
    # Refuse to repair the interruption while an unproven tool process may still be running.
    notes = await await_joined_offload(tool_process_record.check_interrupted_tool_processes, store)
    await store._commit_storage_command(_RepairChildInterruptionCommand(notes=notes))
    await await_joined_offload(tool_process_record.sweep, store.session_dir)
    await _close_child_approval_history(root, store, run_id)


async def _close_child_approval_history(
    root: ConversationStore, store: ConversationStore, run_id: str,
) -> None:
    for payload in delegated_approval_ends(root, store, run_id):
        await root._commit_storage_command(_CloseChildApprovalHistoryCommand(payload=payload))


async def resume_agent_children(
    loop: AgentLoop | SourceRecovery, bindings: Mapping[PolicyRevision, CausalToolPolicyOwner],
    *, source: SourceRecovery | None = None,
) -> int:
    """Re-attach saved background children and return how many, nested ones included."""
    attached = 0
    for key, marker in loop.store.agent_children().items():
        if not marker.get("background") or "resume" not in marker:
            continue
        if loop._background_owner.owns_running(marker.get("child_instance_id", key)):
            continue
        if source is not None and not await await_joined_offload(source.admit, loop.store, key, marker):
            continue
        path = Path(marker["child_session_path"])
        leases = ExitStack()
        stores: dict[Path, ConversationStore] = {}
        retained: set[ConversationStore] = set()
        try:
            acquired = await await_joined_offload(
                acquire_recovery_subtree, loop.store, path, leases, stores, retained=retained, source=source,
            )
            if acquired and path in stores:
                current = loop.store.agent_children().get(marker["child_instance_id"])
                if current is not None and current["child_session_path"] == str(path) and "resume" in current:
                    attached += await _resume_child(
                        loop, current, stores[path], stores, retained, bindings, source=source,
                    )
        finally:
            await await_joined_offload(leases.close)
    return attached


async def _rollback_child_installation(
    parent: AgentLoop,
    run_id: str,
    store: ConversationStore,
    child: AgentLoop | None,
    retained: set[ConversationStore],
) -> None:
    tree = parent._background_owner
    tree.unregister(run_id)
    if store not in retained:
        return  # The recovery subtree still owns this store.

    async def release() -> None:
        try:
            if child is not None:
                await child.close(background_task_cause="child recovery was not installed")
        finally:
            tree.finish_store(store)
            await tree.wait_for_store_closes()

    if await _complete_despite_cancellation(asyncio.create_task(release())):
        raise asyncio.CancelledError


async def _resume_child(
    parent: AgentLoop | SourceRecovery, marker: dict[str, Any], store: ConversationStore,
    stores: dict[Path, ConversationStore], retained: set[ConversationStore],
    bindings: Mapping[PolicyRevision, CausalToolPolicyOwner],
    *, source: SourceRecovery | None = None,
) -> int:
    tree = parent._background_owner
    run_id = marker["child_instance_id"]
    if tree.owns_running(run_id) or not await await_joined_offload(_recoverable_marker, marker, store, parent.store):
        return 0
    if source is not None and not await await_joined_offload(source.admit, parent.store, run_id, marker):
        return 0
    # Set before any suspension or recovery row posts progress from this store.
    store.accepts_follow_ups = marker.get("accepts_follow_ups") is True
    saved = marker["resume"]
    if "harness" in saved:
        return await _resume_external_child(parent, marker, store, retained, source=source)
    required = child_policy_bounds(saved)
    if any(bound not in bindings for bound in required):
        await store._commit_storage_command(_ChildSuspensionCommand(
            blocked="latest delivery tool policy is unavailable",
        ))
        return 0
    binding = combine_policy_owners(tuple(bindings[bound] for bound in required))
    preset = restore_preset(saved["preset"])
    tool_call = ToolCall.from_dict(marker["tool_call"])
    pins = saved["selected_accounts"]
    description = saved["description"]
    turns = max(marker["turns_used"], (store.agent_lifecycle() or {}).get("turns_used", 0))
    turns = max(turns, *(entry.data.get("settlement_turn", 0) for entry in store._delivery_fold.child_questions.values()), 0)
    control = turn_control_for(saved["effective_max_turns"], str(store.session_dir))
    if control is not None:
        control.restore_used(turns)

    async def initialize() -> None:
        if store.agent_lifecycle() is None:
            await store._to_thread_store(lambda: store.start_agent_lifecycle(
                handle=run_id, started_at=_now(), depth=saved["depth"], agent_type=preset.name,
                description=description, cwd=saved["cwd"], selected_accounts=pins or None, model=saved["model"],
            ))

    task = asyncio.current_task()
    assert task is not None
    owner = tree.begin_run(
        run_id, store, tool_call.id, task, initialize, parent_store=parent.store,
        parent_instance_id=parent.agent_instance_id, description=description,
        explicit_finish=saved["explicit_finish"], background=True, delivery_policy=binding,
    )
    activation = asyncio.Event()
    installed = False
    child: AgentLoop | None = None
    try:
        state = await owner.persist_suspension("owner_lost")
        if state is None:
            return 0

        await owner.repair_activation_notice(state)
        await reconcile_after_restart(store, saved)

        def load_backend() -> tuple[Any, Any, dict[str, str] | None]:
            if source is not None:
                source.assert_authorized()
            context = getattr(parent, "account_context", None)
            provider = saved["provider"]
            model_args = (saved["model"],) if provider == "openai" else ()
            if saved["account_pins"] == "pending":
                context = context.child_snapshot(provider, *model_args) if context is not None else None
                selected = {name: str(pin) for name, pin in context.snapshot().items()} if context is not None else {}
                return _resolve_backend(parent, saved, context), context, selected
            elif context is not None:
                context = context.restore_child_snapshot(provider, pins, *model_args)
            elif account_pin_key(provider, saved["model"]) in pins and not api_key_mode(provider):
                raise ValueError("saved account context is unavailable")
            return _resolve_backend(parent, saved, context), context, None

        try:
            backend, context, selected = await await_joined_offload(load_backend)
            if selected is not None:
                await parent.store._commit_storage_command(_SelectChildAccountsCommand(run_id=run_id, pins=selected))
        except RoleError:
            raise
        except ChildControlError as exc:
            await owner.block_recovery(
                exc.detail if exc.refusal is not None and exc.detail
                else "credentials are busy; reopen the parent session to retry recovery"
            )
            return 0
        except (OSError, ValueError, RuntimeError):
            await owner.block_recovery("saved model or account is unavailable")
            return 0
        if state["resume_mode"] == "active":
            try:
                await repair_interrupted_child(tree.notification_store, store, run_id)
            except OrphanedToolProcessError as exc:
                await owner.block_recovery(str(exc))
                return 0
        store.bind_owner_thread()
        # From construction onward, the tree owns store and task-directory rollback.
        tree.track_store(store, visible=False)
        retained.add(store)
        try:
            with parent.tool_registry.delivery_turn(binding):
                child, policy = await _build_child_loop(
                    parent, child_backend=backend, child_store=store, child_instance_id=run_id,
                    child_depth=saved["depth"], preset=preset, model=saved["model"],
                    cwd_override=saved["cwd"], follow_up_loop=saved["follow_up"],
                    description=description, child_account_context=context, run_owner=owner,
                    child_turn_control=control, recovered_explicit_finish=saved["explicit_finish"],
                )
        except RoleError:
            raise
        except ChildRecoveryPolicyError as exc:
            await owner.block_recovery(str(exc))
            return 0
        except (OSError, ValueError, RuntimeError):
            await owner.block_recovery("saved child runtime could not be reconstructed")
            return 0
        child.agent_background = True
        owner.restore_provider_window(state)
        was = {
            "normal_exit": "suspended",
            "owner_lost": "interrupted because the parent crashed",
            "provider_unavailable": "suspended because the provider was unavailable",
        }[state["suspension_reason"]]
        held = control is not None and control.exhausted and (await owner.hold_at_limit() or owner.settlement_due())
        # No await until `installed`: a cancel cannot retain the store without its runtime.
        tree.attach_loop(child)
        parent._agent_child_stores[tool_call.id] = store
        parent._agent_child_turns[tool_call.id] = turns
        parent._agent_child_types[tool_call.id] = preset.name
        await _run_installed_child(
            parent, child, store, owner, tool_call,
            prompt=f"Execution was {was}. Review the durable context and verify any interrupted work before continuing.",
            description=description, preset=preset, child_depth=saved["depth"],
            child_instance_id=run_id, background=True, follow_up_loop=saved["follow_up"],
            child_policy=policy, child_account_pins=context, external=False, abort_signal=AbortSignal(),
            publisher=None, validate_result=validated_tool_result, error_message=str,
            execution_context=None, activation=activation,
            resumed_idle=held or state["resume_mode"] in {"idle", "parked"} and (control is None or not control.exhausted),
        )
        installed = True
        episode = state["suspension_episode"]
        # The child sidecar can commit before the parent gets its suspension notice.
        if state["suspension_reason"] == "provider_unavailable":
            suspension = {"code": "provider_unavailable", "text": state["current_step"]}
            if "next_retry_at" in state:
                suspension["next_retry_at"] = state["next_retry_at"]
            await owner.publish_suspension_notice(episode, suspension)
        attached = 1
        for descendant in store.agent_children().values():
            if nested := stores.get(Path(descendant["child_session_path"])):
                attached += await _resume_child(child, descendant, nested, stores, retained, bindings, source=source)
        if source is not None and not await await_joined_offload(source.admit, parent.store, run_id, marker):
            return 0
        await owner.reconcile_questions()
        await owner.activate_recovered(episode)
        # The resumed loop can assemble as soon as its activation gate opens.
        tree.notification_recovery_ready(store)
        activation.set()
        return attached
    finally:
        if not installed:
            await _rollback_child_installation(parent, run_id, store, child, retained)
        elif not activation.is_set():
            await owner.suspend()
            await tree.wait_for_descendant_watchers(run_id)


async def _resume_external_child(
    parent: AgentLoop | SourceRecovery, marker: dict[str, Any], store: ConversationStore, retained: set[ConversationStore],
    *, source: SourceRecovery | None = None,
) -> int:
    saved = marker["resume"]
    run_id = marker["child_instance_id"]
    description = saved["description"]
    call = ToolCall.from_dict(marker["tool_call"])
    tree = parent._background_owner
    lifecycle = store.agent_lifecycle()
    turns = max(marker["turns_used"], (lifecycle or {}).get("turns_used", 0))
    control = turn_control_for(saved["effective_max_turns"], str(store.session_dir))
    if control is not None:
        control.restore_used(turns)

    async def initialize() -> None:
        # Recovery cannot manufacture launch identity.
        pass

    def build_result(text: str, error: bool, status: str) -> dict[str, object]:
        return {"content": [{"type": "text", "text": text}], "isError": error}

    async def fail(reason: str, *, code: str = "state_unavailable") -> None:
        async def settle() -> dict[str, object]:
            return build_result(f"{code}: {reason}", True, "error")

        async def close_child(_: str) -> tuple[str, ...]:
            return ()

        await finish_background_child(
            child_task=asyncio.create_task(settle()), child_store=store, parent_store=parent.store,
            tool_call=call, child_instance_id=run_id, child_path=str(store.session_dir),
            description=description, child_turns=lambda: turns, build_result=build_result,
            validate_result=validated_tool_result, publish_event=parent._publish_background_event,
            cleanup=lambda: None, close_child=close_child, error_message=str,
            background_owner=tree, marker_key=run_id, agent_instance_id=parent.agent_instance_id,
            run_owner=owner,
        )

    # A child started before external reports existed keeps its saved contract.
    explicit_finish = marker.get("explicit_finish") is True
    task = asyncio.current_task()
    assert task is not None
    owner = tree.begin_run(
        run_id, store, call.id, task, initialize, parent_store=parent.store,
        parent_instance_id=parent.agent_instance_id, description=description,
        explicit_finish=explicit_finish, background=True,
    )
    from .pending_delivery import StepDeliveryFlow

    flow = StepDeliveryFlow(store, causal_episodes=tree.causal_episodes, deferred_policies=tree.deferred_policies)
    activation = asyncio.Event()
    installed = False
    child: AgentLoop | None = None
    try:
        if child_policy_bounds(saved):
            await flow.initialize()
            tree.conversation_channel.register_delivery_flow(run_id, flow)
            await fail(EXTERNAL_HARNESS_MESSAGE, code=EXTERNAL_HARNESS_CODE)
            return 0
        try:
            await parent.check_external_child_budget()
        except ExternalHarnessBudgetRefusal as exc:
            # The durable failure drains child delivery but never attaches a harness.
            await flow.initialize()
            tree.conversation_channel.register_delivery_flow(run_id, flow)
            await fail(str(exc), code=exc.code)
            return 0
        try:
            if lifecycle is None or lifecycle.get("handle") != run_id:
                raise ValueError("missing child lifecycle identity")
            identity = resolve_recorded_child_model(lifecycle)
            if identity.harness != saved["harness"]:
                raise ValueError("child harness mismatch")
        except ValueError:
            await fail("external_session_nonrecoverable")
            return 0
        await flow.initialize()
        tree.conversation_channel.register_delivery_flow(run_id, flow)
        state = await owner.persist_suspension("owner_lost")
        if state is None:
            return 0
        await owner._withdraw_external_questions()
        # The leased child store is not bound yet; the resident root stays on its owner.
        await await_joined_offload(recover_store_approvals, store, store.observed_storage_epoch)
        await _close_child_approval_history(owner.history_store, store, run_id)
        try:
            record = None
            if saved["process"] is not None:
                record = tool_process_record.ExternalProcessRecord.parse(saved["process"])
                if (record.run_id, record.harness) != (run_id, saved["harness"]):
                    raise tool_process_record.ExternalTreeUnproven()
            await await_joined_offload(tool_process_record.check_interrupted_external_process, store.session_dir, record)
        except tool_process_record.ExternalTreeUnproven as exc:
            await fail(str(exc))
            return 0

        await parent.store._commit_storage_command(_CheckpointExternalChildCommand(
            run_id=run_id, checkpoint={"process": None, "prompt_state": (
                "interrupted" if saved["prompt_state"] == "pending" else saved["prompt_state"]
            )},
        ))
        # A one-shot child resumes only by a send it would reject, so it cannot recover.
        if saved["session_id"] is None or marker.get("accepts_follow_ups") is not True:
            await fail("external_session_nonrecoverable")
            return 0
        try:
            external = await _ExternalChild.select(
                parent, saved["harness"], background=True, selected_model=identity.model,
                **({"source": source} if source is not None else {}),
            )
            ready = asyncio.get_running_loop().create_future()
            external = replace(external, session_id=saved["session_id"], prompt_seq=saved["prompt_seq"], ready=ready)
            preset = AgentPreset(marker["agent_type"], frozenset(), "", "", harness=saved["harness"])
            await tree.conversation_channel.unregister_delivery_flow(run_id)
            store.cwd = saved["cwd"]
            store.bind_owner_thread()
            tree.track_store(store, visible=False)
            retained.add(store)
            child, policy = await _build_child_loop(
                parent, child_backend=None, child_store=store, child_instance_id=run_id,
                child_depth=saved["depth"], preset=preset, model=identity.model, cwd_override=Path(saved["cwd"]),
                follow_up_loop=True, description=description, child_account_context=None, run_owner=owner,
                child_turn_control=control, recovered_explicit_finish=explicit_finish,
            )
        except RoleError:
            raise
        except (ChildControlError, OSError, ValueError, RuntimeError):
            await tree.conversation_channel.unregister_delivery_flow(run_id)
            tree.conversation_channel.register_delivery_flow(run_id, flow)
            await fail("external_session_nonrecoverable")
            return 0
        child.agent_background = True
        tree.attach_loop(child)
        parent._agent_child_stores[call.id] = store
        parent._agent_child_turns[call.id] = turns
        parent._agent_child_types[call.id] = preset.name
        await _run_installed_child(
            parent, child, store, owner, call, prompt="", description=description, preset=preset,
            child_depth=saved["depth"], child_instance_id=run_id, background=True, follow_up_loop=True,
            child_policy=policy, child_account_pins=None, external=False, abort_signal=AbortSignal(),
            publisher=None, validate_result=validated_tool_result, error_message=str, execution_context=None,
            activation=activation, resumed_idle=True, external_child=external,
        )
        installed = True
        watcher = parent._background_child_watchers[call.id]
        done, _ = await asyncio.wait((ready, watcher), return_when=asyncio.FIRST_COMPLETED)
        if watcher in done:
            watcher.result()
            return 0
        if source is not None and not await await_joined_offload(source.admit, parent.store, run_id, marker):
            return 0
        await owner.activate_recovered(state["suspension_episode"])
        await store._commit_storage_command(_ChildActivityCommand(state="idle"))
        activation.set()
        return 1
    finally:
        if not installed:
            await _rollback_child_installation(parent, run_id, store, child, retained)
        elif not activation.is_set() and tree.owns_running(run_id):
            await owner.suspend()
            await tree.wait_for_descendant_watchers(run_id)

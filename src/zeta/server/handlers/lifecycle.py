"""Session lifecycle request bodies: new/resume, listing, status, snapshots."""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

from ...config import home_settings
from ...config.home_settings import HomeSettingsError
from ...core.session_execution import SessionOwnedError
from ...core.session_files import (
    SessionError,
    SessionIdAmbiguousError,
    SessionNotFoundError,
)
from ...core.session_operation import (
    OperationIdentity,
    SessionGenerationChangedError,
    SessionOperationCollisionError,
    SessionOperationConflictError,
    SessionOperationSettingsTooLargeError,
)
from ...core.session_operation.transaction import OpenedOperationSession
from ...core.session_publication import SessionPublicationInProgressError
from ...core.session_tree_budget import (
    BudgetConflict,
    BudgetEnableBusy,
    BudgetError,
    BudgetLimits,
    BudgetWindowPolicy,
    BudgetWindowSnapshot,
    resident_config_allowed,
    resident_uncapped,
)
from ...core.store import TranscriptLoadError
from ...core.thread_call import run_must_complete_thread_call
from ...durable_roles import RoleError
from ...durable_roles.host import RoleTarget
from ...first_run import NeedsSetup, SetupRequired
from ...first_run.presentation import data as setup_data
from ...mcp.config import (
    MCPServerConfig,
    home_config_path,
    load_mcp_config,
    load_mcp_config_overlay,
)
from ...models.catalog import ModelUnavailableError
from ...protocol.types import StreamEvent, StreamEventType
from ...runtime.root_profile import RootProfileError
from ...telemetry.health import live_view
from ...tools._shared.tool_process_record import OrphanedToolProcessError
from .. import control as control_module
from .. import model_selection, resident_budget_wire
from ..attention_forms import bind_attention_forms, stage_attention_forms
from ..host_commands import SessionHostCommands
from ..parking import keeps_resident
from ..protocol import MAX_FRAME_BYTES, ErrorDescriptor, ProtocolError
from ..session_visibility import (
    ListedSessions,
    list_scope,
    read_scope,
    require_stored_visible,
    require_visible,
)
from . import validation
from .resources.home_settings import home_settings_error

if TYPE_CHECKING:
    from pathlib import Path

    from ...config.settings import ResolvedConfig
    from ...runtime.loop import AgentLoop
    from ..runtime import ServerRuntime
    from ..session_controllers import SessionController, SessionUse


_HEADER_NAME = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+")
_RESERVED_HEADERS = frozenset({
    "connection",
    "content-length",
    "expect",
    "forwarded",
    "host",
    "http2-settings",
    "keep-alive",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
    "via",
    "x-real-ip",
})
_RESERVED_HEADER_PREFIXES = ("proxy-", "sec-websocket-", "x-forwarded-")


async def _publish_project_registry_notice(self, controller: SessionUse | SessionController) -> None:
    runtime = controller.runtime
    if runtime.project_registry_busy:
        await controller.control._event(
            StreamEvent(
                StreamEventType.AGENT_NOTIFICATION,
                data={
                    "notification_id": f"project-registry-busy:{runtime.session_id}",
                    "kind": "project_registry_busy",
                    "text": (
                        "project memory and inbox are off for this session: "
                        "the project registry was busy; restart to retry"
                    ),
                },
            ),
            session_id=runtime.session_id,
        )


@dataclass(frozen=True, slots=True)
class _Outgoing:
    """What a multi swap does with the connection's current session: nothing
    (``record`` None), park it, or close it."""

    record: SessionController | None = None
    park: bool = False

    async def leave(self, client: Any) -> None:
        """Run the decision once the swap target is committed."""
        if self.record is None:
            return
        # storage that failed during setup closes it too: never park an unhealthy session
        if self.park and not self.record.control.unhealthy():
            # a swap is not a disconnect: park as legacy attach does; grace starts at disconnect
            client.server.parking.leave(self.record, client)
            return
        client.server.controllers.retire(self.record)
        if self.record.final_release is not None:
            await asyncio.shield(self.record.final_release)


@contextmanager
def _outgoing(
    self: Any, target_id: str | None, target: SessionController | None = None
) -> Iterator[_Outgoing]:
    """Decide once what a multi swap does with the connection's current session
    and hold that decision's reservation until the swap ends:

    - nothing: no open session (the shared sessionless record), or it is the target;
    - park: with ``session_park``, a healthy session of another id that holds
      work; only this case needs parked room, and ``target`` does not count;
    - close: anything else, as legacy does in place; its background children and
      tasks stop. A busy turn refuses the swap with -32004 first, unless
      ``session_park`` closes an unhealthy or same-id session."""
    controllers = self.server.controllers
    record = controllers.session_of(self)
    if record is None or record is target or record.runtime.opened is None:
        yield _Outgoing()
        return
    controllers.require_lifecycle_idle(record)
    control = record.control
    session_park = "session_park" in self.features
    retire = control.unhealthy() or record.runtime.session_id == target_id
    if session_park and not retire and keeps_resident(control):
        with controllers.reserve_park(self, record, target=target):
            yield _Outgoing(record, park=True)
        return
    with control.reserve_session_swap(check_busy=not (session_park and retire)):
        yield _Outgoing(record)


@asynccontextmanager
async def _session_swap(
    self, park: bool, controller: SessionUse | SessionController, target_id: str | None = None
) -> AsyncIterator[tuple[SessionController | None, _Outgoing]]:
    """Hold a session swap and yield ``(incoming, outgoing)``. ``incoming`` is
    None to swap the attached pair in place, as without ``session_park``; or,
    in multi mode or when ``park`` and the attached pair holds work, a new pair
    to set up beside it. The caller commits that pair (``server.attach``, or
    the multi acquisition) right after its setup returns; a setup that fails
    first is closed here. ``outgoing`` is the multi decision for the
    connection's current session against ``target_id`` (empty in legacy)."""
    server = self.server
    outgoing = controller.control
    multi = server.controllers.controller_mode == "multi"
    if not multi and (not park or not keeps_resident(outgoing)):
        with outgoing.reserve_session_swap(), stage_attention_forms(self, outgoing):
            server.connections.replay_session_replaced()
            yield None, _Outgoing()
        return
    if multi and target_id is not None:
        server.controllers.acquisition_target(self, target_id, reconnect=False)
    await server.parking.make_room_for(self, None, target_id=target_id)
    # Keep the outgoing charge and incoming use across setup and rollback.
    with (
        _outgoing(self, target_id) if multi else contextlib.nullcontext(_Outgoing()) as leaving,
        (server.new_pair(controller, connection=self) if multi else server.new_pair()) as reservation,
    ):
        incoming = reservation.record
        with incoming.control.reserve_session_swap(), stage_attention_forms(self, incoming.control):
            try:
                await incoming.control.controller_claimed()
                yield incoming, leaving
            except BaseException:
                if (
                    not incoming.control.attached
                    and (not multi or incoming.setup_by is self)
                ):
                    closed = server.controllers.retire(incoming)
                    reservation.release()
                    await asyncio.shield(closed)
                raise


_BUDGET = "session_tree_budget"
_BUDGET_FEATURE = "session_tree_budget_v1"
_WINDOW = "session_tree_budget_window"
_WINDOW_FEATURE = "session_tree_budget_windows_v1"
_RESIDENT_FEATURE = "resident_health_v1"


def _budget_config(
    self, params: dict[str, Any],
) -> tuple[BudgetLimits | None, BudgetWindowPolicy | None, int | None]:
    if _WINDOW in params:
        validation.require_feature(self, _WINDOW_FEATURE, _WINDOW)
        if _BUDGET not in params:
            raise ProtocolError(ErrorDescriptor.INVALID_PARAMS, f"{_WINDOW} requires {_BUDGET}")
    if _BUDGET not in params:
        return None, None, None
    validation.require_feature(self, _BUDGET_FEATURE, _BUDGET)
    try:
        limits = BudgetLimits.from_mapping(params[_BUDGET])
    except BudgetError:
        raise ProtocolError(ErrorDescriptor.INVALID_PARAMS, f"invalid {_BUDGET}") from None
    assignment_limit: int | None = None
    if _WINDOW in params:
        raw_window = params[_WINDOW]
        if type(raw_window) is dict and "assignment_limit" in raw_window:
            validation.require_feature(self, _RESIDENT_FEATURE, "assignment_limit")
            assignment_limit = raw_window["assignment_limit"]
            if assignment_limit is None:
                raise ProtocolError(ErrorDescriptor.INVALID_PARAMS, f"invalid {_WINDOW}")
            window_map: object = {k: v for k, v in raw_window.items() if k != "assignment_limit"}
        else:
            window_map = raw_window
        try:
            policy = BudgetWindowPolicy.from_mapping(window_map)
        except BudgetError:
            raise ProtocolError(ErrorDescriptor.INVALID_PARAMS, f"invalid {_WINDOW}") from None
        if not resident_config_allowed(limits, policy, assignment_limit) or (
            resident_uncapped(limits, assignment_limit) and resident_budget_wire.FEATURE not in self.features
        ):
            raise ProtocolError(ErrorDescriptor.INVALID_PARAMS, f"invalid {_WINDOW}")
    else:
        policy = None
    return limits, policy, assignment_limit


def _budget_kwargs(
    limits: BudgetLimits | None,
    policy: BudgetWindowPolicy | None,
    assignment_limit: int | None = None,
) -> dict[str, Any]:
    return {
        **({"budget_limits": limits} if limits is not None else {}),
        **({"window_policy": policy} if policy is not None else {}),
        **({"assignment_limit": assignment_limit} if assignment_limit is not None else {}),
    }


async def _budget_projection(self, controller: SessionUse | SessionController) -> dict[str, object]:
    loop = controller.runtime.loop
    if _BUDGET_FEATURE in self.features and loop is not None:
        owner = await loop.prepare_session_tree_budget()
        if owner is not None and (snapshot := await owner.snapshot()) is not None:
            if isinstance(snapshot, BudgetWindowSnapshot):
                if _WINDOW_FEATURE not in self.features:
                    return {}
                return {_WINDOW: resident_budget_wire.window(
                    snapshot.to_wire(include_assignments=True), self.features,
                )}
            return {_BUDGET: snapshot.to_wire()}
    return {}


async def new_session(self, params: dict[str, Any], controller: SessionUse) -> dict[str, object]:
    params = resident_budget_wire.canonical_create_params(self.features, params)
    if "operation_id" in params:
        return await controller.run(_operation_new_session(self, params, controller))
    return await _setup(self, _new_session, params, controller)


async def resume(self, params: dict[str, Any], controller: SessionUse) -> dict[str, object]:
    params = resident_budget_wire.canonical_create_params(self.features, params)
    return await _setup(self, _resume, params, controller)


async def resume_role(self, target: RoleTarget, controller: SessionUse) -> dict[str, object]:
    """Resume a role's resolved root on this connection, as `resume` does for a session id."""
    params = {"session_id": target.root_id}

    async def body(self, params, controller):
        return await _resume_target(self, params, controller, target=_ResumeTarget(target.root_id, True, role=target))

    return await _setup(self, body, params, controller)


async def _setup(self, body: Any, params: dict[str, Any], controller: SessionUse) -> dict[str, object]:
    """Run a create or resume as the one setup completion that owns the
    request's use (and, inside it, the new pair's reservation): a cancel of the
    request reaches the setup once and its cleanup still holds both records."""

    async def setup() -> dict[str, object]:
        # a queued wake may not start its setup while this state change runs
        with controller.control.hold_wake_start():
            try:
                return await body(self, params, controller)
            except BudgetConflict as exc:
                if exc.window_conflict and _WINDOW_FEATURE in self.features:
                    descriptor = ErrorDescriptor.SESSION_TREE_BUDGET_WINDOW_CONFLICT
                    window_wire = (
                        None if exc.policy is None
                        else resident_budget_wire.conflict_window(
                            exc.policy.to_wire(), exc.assignment_limit, self.features,
                        )
                    )
                    raise ProtocolError(descriptor, descriptor.meaning, {
                        _BUDGET: None if exc.limits is None else asdict(exc.limits),
                        _WINDOW: window_wire,
                    }) from None
                data = None if exc.limits is None else asdict(exc.limits)
                raise ProtocolError(ErrorDescriptor.SESSION_TREE_BUDGET_CONFLICT, str(exc), data) from None
            except BudgetEnableBusy:
                raise ProtocolError(ErrorDescriptor.SESSION_TREE_BUDGET_ENABLE_BUSY, "session tree is not idle") from None
            except BudgetError:
                raise ProtocolError(ErrorDescriptor.INTERNAL_ERROR, "session tree budget unavailable") from None

    return await controller.run(setup())


def _setup_error(preflight: NeedsSetup) -> ProtocolError:
    recovery = setup_data(preflight, serve=True)
    if preflight.reason == "home_unsafe":
        return ProtocolError(ErrorDescriptor.HOME_UNSAFE, ErrorDescriptor.HOME_UNSAFE.meaning, recovery)
    if preflight.reason == "settings_malformed":
        return ProtocolError(ErrorDescriptor.SETTINGS_MALFORMED, ErrorDescriptor.SETTINGS_MALFORMED.meaning, recovery)
    if preflight.reason == "settings_unsafe":
        return ProtocolError(ErrorDescriptor.SETTINGS_UNSAFE, ErrorDescriptor.SETTINGS_UNSAFE.meaning, recovery)
    return ProtocolError(ErrorDescriptor.SETUP_REQUIRED, ErrorDescriptor.SETUP_REQUIRED.meaning, recovery)


def _profile_params(self, params: dict[str, Any]) -> tuple[str | None, str | None]:
    profile = validation.optional_string(params, "profile")
    if profile is not None:
        validation.require_feature(self, "new_session_profile_v1", "profile")
    model_class = validation.optional_string(params, "model_class")
    if model_class is not None:
        validation.require_feature(self, "new_session_profile_v1", "model_class")
    return profile, model_class


def _profile_error(exc: RootProfileError) -> ProtocolError:
    if exc.reason == "profile_not_found":
        return ProtocolError(ErrorDescriptor.PROFILE_NOT_FOUND, str(exc), {"reason": "profile_not_found"})
    if exc.reason == "invalid_profile":
        return ProtocolError(ErrorDescriptor.INVALID_PROFILE, str(exc), {"reason": "invalid_profile"})
    if exc.reason == "model_class_not_found":
        return ProtocolError(ErrorDescriptor.MODEL_CLASS_NOT_FOUND, str(exc), {"reason": "model_class_not_found"})
    return ProtocolError(ErrorDescriptor.INVALID_PARAMS, str(exc))


def _operation_busy() -> ProtocolError:
    descriptor = ErrorDescriptor.NEW_SESSION_OPERATION_IN_PROGRESS
    return ProtocolError(descriptor, descriptor.meaning, {"retryable": True})


def _require_operation_utf8(value: object) -> None:
    # Iterative to stay within the frame parser's nesting allowance.
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, str):
            item.encode("utf-8")
        elif isinstance(item, dict):
            pending.extend(item.keys())
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)


def _operation_input(
    self, params,
) -> tuple[OperationIdentity, BudgetLimits | None, BudgetWindowPolicy | None, int | None]:
    validation.require_feature(self, "idempotent_new_session_v1", "operation_id")
    limits, policy, assignment_limit = _budget_config(self, params)
    for field, feature in (("mcp_bindings", "session_mcp_bindings"), ("host_commands", "session_host_commands")):
        if field in params:
            validation.require_feature(self, feature, field)
    if "cwd" in params:
        validation.require_feature(self, "session_cwd", "cwd")
        if not os.path.isabs(validation.required_string(params, "cwd")) or "\0" in params["cwd"]:
            raise ProtocolError(ErrorDescriptor.INVALID_PARAMS, "cwd must be an absolute directory path")
    mode = validation.optional_string(params, "approval_mode")
    if mode is not None:
        validation.require_feature(self, "new_session_settings", "approval_mode")
        model_selection.validate(validation.required_string(params, "model"), mode)
    _profile_params(self, params)
    try:
        _require_operation_utf8(params)
        identity = OperationIdentity.from_wire(params["operation_id"], params)
    except ValueError:
        raise ProtocolError(ErrorDescriptor.INVALID_PARAMS, "invalid session operation request") from None
    return identity, limits, policy, assignment_limit


async def _operation_new_session(self, params, controller) -> dict[str, object]:
    identity, limits, policy, assignment_limit = _operation_input(self, params)
    runtime = controller.runtime
    record = self.server.controllers.resident(identity.session_id)
    resident = record.runtime.opened if record is not None and not record.control.unhealthy() else None

    prepared_config = None

    def prepare():
        nonlocal prepared_config
        try:
            approval = validation.approval_mode(runtime, params)
            cwd = validation.directory(params, "cwd") if "cwd" in params else runtime.cwd.resolve(strict=True)
            settings = home_settings.get(runtime.home)
            if settings["settings_malformed"]:
                raise HomeSettingsError("settings_malformed")
            prepared, prepared_config = runtime.prepare_operation_settings(
                cwd=cwd, provider=params.get("provider"), model=params.get("model"),
                approval_mode=approval, budget_limits=limits, home_yolo=settings["home_yolo"],
                profile=params.get("profile"), model_class=params.get("model_class"),
                **({"window_policy": policy} if policy is not None else {}),
                **({"assignment_limit": assignment_limit} if assignment_limit is not None else {}),
            )
            return prepared
        except SetupRequired as exc:
            raise _setup_error(exc.outcome) from None
        except HomeSettingsError as exc:
            raise home_settings_error(exc) from None
        except RootProfileError as exc:
            raise _profile_error(exc) from None
        except ModelUnavailableError as exc:
            raise model_selection.unavailable_error(
                exc.refusal, typed="model_availability_v1" in self.features,
                legacy=ProtocolError(ErrorDescriptor.INVALID_PARAMS, "invalid initial session settings"),
            ) from None
        except (ProtocolError, OSError, ValueError):
            raise ProtocolError(ErrorDescriptor.INVALID_PARAMS, "invalid initial session settings") from None

    try:
        operation = await runtime.manager.create_or_recover_operation(
            params["operation_id"], params, prepare=prepare, resident=resident,
        )
    except SessionOperationConflictError:
        descriptor = ErrorDescriptor.NEW_SESSION_OPERATION_CONFLICT
        raise ProtocolError(descriptor, descriptor.meaning) from None
    except SessionOperationCollisionError:
        descriptor = ErrorDescriptor.NEW_SESSION_OPERATION_COLLISION
        raise ProtocolError(descriptor, descriptor.meaning) from None
    except SessionOperationSettingsTooLargeError:
        descriptor = ErrorDescriptor.NEW_SESSION_OPERATION_SETTINGS_TOO_LARGE
        raise ProtocolError(descriptor, descriptor.meaning) from None
    except (SessionPublicationInProgressError, SessionGenerationChangedError):
        raise _operation_busy() from None
    except SessionOwnedError as exc:
        raise session_owned_protocol_error(exc) from None
    except (SessionError, TranscriptLoadError, OSError, ValueError):
        raise ProtocolError(ErrorDescriptor.INTERNAL_ERROR, "session operation storage unavailable") from None

    try:
        with controller.control.hold_wake_start():
            target = _ResumeTarget(
                operation.generation.session_id, exact=True, operation=operation,
                prepared_config=None if operation.duplicate else prepared_config,
            )
            result = await _resume_target(self, params, controller, target=target)
        return {**result, "duplicate": operation.duplicate}
    except SessionGenerationChangedError:
        raise _operation_busy() from None
    finally:
        if operation.owns_store:
            await run_must_complete_thread_call(operation.close)


async def _new_session(
    self, params: dict[str, Any], controller: SessionUse | SessionController
) -> dict[str, object]:
    limits, policy, assignment_limit = _budget_config(self, params)
    acquisition = None
    try:
        cwd = None
        if "cwd" in params:
            validation.require_feature(self, "session_cwd", "cwd")
            cwd = validation.directory(params, "cwd")
        bindings = await mcp_bindings(
            self, params, controller, cwd if cwd is not None else controller.runtime.cwd
        )
        profile, model_class = _profile_params(self, params)
        initial_model = validation.optional_string(params, "model")
        initial_mode = validation.approval_mode(controller.runtime, params)
        if initial_mode is not None:
            validation.require_feature(self, "new_session_settings", "approval_mode")
            if initial_model is None:
                initial_model = validation.required_string(params, "model")
            model_selection.validate(initial_model, initial_mode)
        candidate = host_commands(self, params)
        provider = validation.optional_string(params, "provider")
        typed_refusal = "model_availability_v1" in self.features
        try:
            preflight = await asyncio.to_thread(
                controller.runtime.prepare_session,
                cwd,
                provider,
                initial_model,
                profile=profile,
                model_class=model_class,
            )
        except RootProfileError as exc:
            raise _profile_error(exc) from None
        except ModelUnavailableError as exc:
            raise model_selection.unavailable_error(
                exc.refusal, typed=typed_refusal, legacy=model_selection.invalid_settings(),
            ) from None
        if isinstance(preflight, NeedsSetup):
            raise _setup_error(preflight)
        async with _session_swap(self, "session_park" in self.features, controller) as (incoming, leaving):
            try:
                home_settings = await self.server.refresh_home_settings()
            except HomeSettingsError as exc:
                raise home_settings_error(exc) from None
            if incoming is None:
                await controller.control._terminate_pending_approvals()
            await (incoming.control if incoming is not None else controller.control).runtime.create_session(
                launch=preflight,
                home_yolo=home_settings.get("home_yolo"),
                **_budget_kwargs(limits, policy, assignment_limit),
            )
            if incoming is not None:
                if self.server.controllers.controller_mode == "multi":
                    acquisition = self.server.controllers.reserve_session(
                        self, incoming.runtime.session_id, incoming
                    )
                    controller = incoming
                else:
                    controller = self.server.attach(incoming, self)
            if initial_model is not None and initial_mode is not None:
                await model_selection.apply_rpc(
                    controller.runtime, initial_model, initial_mode, typed_refusal=typed_refusal,
                )
            if bindings is not None:
                headers, configs = bindings
                # assign the control's binding state before the await so a cancel
                # inside set_mcp_bindings still lets the release clear the loop (F6).
                controller.control._active_mcp_bindings = headers
                controller.control._mcp_binding_servers = frozenset(headers)
                controller.control._mcp_binding_required = bool(headers)
                await controller.runtime.loop.set_mcp_bindings(headers, configs)
            elif controller.runtime.loop is not None:
                controller.control._active_mcp_bindings = {}
                controller.control._mcp_binding_servers = frozenset()
                controller.control._mcp_binding_required = False
            controller.control._active_host_commands = candidate
            controller.control._host_binding_required = (
                "session_host_commands" in self.features
            )
            controller.control.session_replaced()
            if self.server._retention_owner is not None:
                self.server._retention_owner.set_session_available()
                self.server._retention_owner.start()
            controller.control.clear_approvals()
            await controller.control.controller_ready()
            await _publish_project_registry_notice(self, controller)
            await controller.control.publish_session_grant_reset()
            snapshot = {"session": session_snapshot(self, controller), **await _budget_projection(self, controller)}
            if acquisition is not None:
                with self.server.controllers.commit_session(
                    acquisition, self.resident_release_policy
                ) as committed:
                    bind_attention_forms(self, committed, commit=True)
                await leaving.leave(self)
            else:
                bind_attention_forms(self, controller, commit=True)
            return snapshot
    except BaseException:
        if acquisition is not None:
            closed = self.server.controllers.abort_session(acquisition)
            if closed is not None:
                await asyncio.shield(closed)
        _clear_unopened_host_commands(controller)
        raise


def _clear_unopened_host_commands(controller: SessionUse | SessionController) -> None:
    if controller.runtime.state is None:
        controller.control._active_host_commands = None
        controller.control._host_binding_required = False


async def _resume(
    self, params: dict[str, Any], controller: SessionUse | SessionController
) -> dict[str, object]:
    limits, policy, assignment_limit = _budget_config(self, params)
    return await _resume_target(
        self, params, controller, limits=limits, policy=policy, assignment_limit=assignment_limit,
    )


@dataclass(frozen=True)
class _ResumeTarget:
    """Select and open a stored session or a proved operation generation.

    The attachment flow owns controller admission and publication. The target
    owns visibility, generation validation and the runtime open for that flow.
    """

    session_id: str
    exact: bool
    operation: OpenedOperationSession | None = None
    prepared_config: ResolvedConfig | None = None
    # serve `role_open`: a foreground role open that may take the role over
    role: RoleTarget | None = None

    @classmethod
    async def resolve(cls, client, params, controller, target: _ResumeTarget | None):
        if target is None:
            session_id, exempt = await _resolve_session_id(client, params, controller)
            return cls(session_id, exact=params["session_id"] == session_id), exempt
        exempt = client.server.controllers.resident(target.session_id) is not None
        if target.operation is not None and target.operation.duplicate and not exempt:
            await target.require_visible(controller.runtime)
        return target, exempt

    async def cwd(self, runtime: ServerRuntime) -> str:
        if self.operation is not None:
            return self.operation.opened.metadata.cwd
        return (await asyncio.to_thread(runtime.manager.read_metadata, self.session_id)).cwd

    async def require_visible(self, runtime: ServerRuntime) -> None:
        if self.operation is None:
            await require_stored_visible(runtime, self.session_id)
        else:
            await asyncio.to_thread(
                require_visible, read_scope(runtime), runtime.manager.project_registry, self.operation.opened.metadata,
            )

    def check_record(self, record: SessionUse | SessionController) -> None:
        if self.operation is not None and (
            (opened := record.runtime.opened) is None or not self.operation.matches(opened)
        ):
            raise _operation_busy()

    def check_reopen(self, controller: SessionUse | SessionController) -> None:
        operation = self.operation
        if operation is None:
            return
        current = controller.runtime.opened
        if current is not None and current.metadata.session_id == self.session_id:
            self.check_record(controller)
        if not operation.owns_store and (
            current is None or current.store is not operation.opened.store or controller.control.unhealthy()
        ):
            raise _operation_busy()

    async def reopen(
        self, runtime: ServerRuntime, *, force: bool, limits: BudgetLimits | None,
        policy: BudgetWindowPolicy | None, assignment_limit: int | None = None,
    ) -> None:
        if self.operation is not None:
            try:
                await runtime.resume_operation(self.operation, force=force, prepared_config=self.prepared_config)
            except OrphanedToolProcessError:
                raise ProtocolError(ErrorDescriptor.OPERATION_BUSY, "orphaned tool process", {
                    "reason": "orphaned_tool_process",
                }) from None
            return
        try:
            kwargs = _budget_kwargs(limits, policy, assignment_limit)
            if force:
                kwargs["force"] = True
            if self.role is not None:
                kwargs["role_target"] = self.role
            await runtime.resume_session(self.session_id, **kwargs)
        except RoleError as exc:
            from .roles import role_protocol_error

            raise role_protocol_error(exc) from None
        except OrphanedToolProcessError as exc:
            raise ProtocolError(ErrorDescriptor.OPERATION_BUSY, str(exc), {
                "session_id": self.session_id, "reason": "orphaned_tool_process",
            }) from exc
        except SessionOwnedError as exc:
            raise session_owned_protocol_error(exc) from exc
        except SessionNotFoundError as exc:
            raise ProtocolError(ErrorDescriptor.SESSION_NOT_FOUND, str(exc), {
                "session_id": self.session_id,
            }) from exc
        except BudgetError:
            raise
        except Exception as exc:
            if not force:
                raise
            raise ProtocolError(ErrorDescriptor.INTERNAL_ERROR, "approval persistence failed") from exc


async def _resume_target(
    self, params, controller, *, limits=None, policy=None, assignment_limit=None, target=None,
) -> dict[str, object]:
    resident = None
    try:
        state = controller.runtime.state
        previous_session_id = state.metadata.session_id if state is not None else None
        commands = host_commands(self, params)
        park = "session_park" in self.features
        bindings = None
        target, exempt = await _ResumeTarget.resolve(self, params, controller, target)
        if "mcp_bindings" in params:
            cwd = await target.cwd(controller.runtime)
            bindings = await mcp_bindings(self, params, controller, cwd)
        if self.server.controllers.controller_mode == "multi":
            resident = await _multi_resident(self, target, controller)
        else:
            attached, park = await _resume_live_or_parked(
                self, target, bindings, commands, park, controller,
                limits=limits, policy=policy, assignment_limit=assignment_limit,
            )
            if attached is not None:
                return attached
    except BaseException:
        _clear_unopened_host_commands(controller)
        raise
    if resident is not None:
        return await _resume_resident(
            self, target.session_id, resident, bindings, commands, controller,
            limits=limits, policy=policy, assignment_limit=assignment_limit,
        )
    return await _resume_reopen(
        self, target, bindings, commands, park, previous_session_id, controller,
        exempt=exempt, limits=limits, policy=policy, assignment_limit=assignment_limit,
    )


async def _multi_resident(
    self, target: _ResumeTarget, controller: SessionUse | SessionController,
) -> SessionController | None:
    """Return the healthy resident record a multi resume takes in place (one
    record per session id); retire an unhealthy one so the resume reopens it."""
    controllers = self.server.controllers
    session_id = target.session_id
    await self.wait_for_lost_holder(session_id, control_module.CONTROLLER_HANDOFF_DEADLINE_SECONDS)
    await controllers.wait_closed(session_id)
    exact_attach = "resume_attach" in self.features and target.exact
    resident = controllers.acquisition_target(self, session_id, reconnect=exact_attach)
    if resident is None:
        return None
    target.check_record(resident)
    if resident.control.unhealthy():
        controllers.require_lifecycle_idle(resident)
        if resident.control is not controller.control and controllers.owner_of(resident) in (None, self):
            # a parked one also gets its closed row, as on the legacy path
            self.server.parking.close(resident.control)
            await asyncio.shield(controllers.retire_for_reopen(resident))
        return None
    if "resume_attach" not in self.features and resident.control.state_change_busy():
        raise ProtocolError(ErrorDescriptor.OPERATION_BUSY, "a turn is already running")
    return resident


async def _resume_resident(
    self,
    session_id: str,
    resident: SessionController,
    bindings: tuple[dict[str, dict[str, str]], dict[str, MCPServerConfig]] | None,
    commands: SessionHostCommands,
    controller: SessionUse | SessionController,
    *, limits: BudgetLimits | None = None, policy: BudgetWindowPolicy | None = None,
    assignment_limit: int | None = None,
) -> dict[str, object]:
    """Attach this multi controller to the session's resident record."""
    acquisition = None
    target_use = None
    try:
        self.server.controllers.acquisition_target(self, session_id, reconnect=True)
        _check_live_bindings(resident.control, bindings)
        await self.server.parking.make_room_for(self, resident)
        with _outgoing(self, session_id, resident) as leaving:
            acquisition = self.server.controllers.reserve_existing(self, session_id)
            target_use = self.server.controllers.use_acquisition(acquisition)
            with target_use.control.hold_wake_start(), contextlib.ExitStack() as setup:
                if acquisition.previous is not acquisition.target:
                    claimed = await target_use.control.controller_claimed(
                        reconnect="approval_reconnect" in self.features,
                        require_host_binding="session_host_commands" in self.features,
                        deadline=control_module.CONTROLLER_HANDOFF_DEADLINE_SECONDS,
                    )
                    if not claimed:
                        raise ProtocolError(
                            ErrorDescriptor.CONNECTION_CAPACITY, "another client is already connected"
                        )
                attached = await _attach_live_turn(
                    self, bindings, commands, controller=target_use, setup=setup,
                    limits=limits, policy=policy, assignment_limit=assignment_limit,
                )
                if acquisition.previous is not acquisition.target:
                    await target_use.control.publish_session_grant_reset()
                with self.server.controllers.commit_session(
                    acquisition, self.resident_release_policy
                ) as committed:
                    bind_attention_forms(self, committed, commit=True)
            await leaving.leave(self)
            return attached
    except BaseException:
        if acquisition is not None:
            closed = self.server.controllers.abort_session(acquisition)
            if closed is not None:
                await asyncio.shield(closed)
        _clear_unopened_host_commands(controller)
        raise
    finally:
        if target_use is not None:
            target_use.release()


async def _configure_resident_budget(
    control, limits: BudgetLimits, policy: BudgetWindowPolicy | None, assignment_limit: int | None = None,
) -> None:
    with control.resident_budget_guard() as busy:
        await control.runtime.loop.configure_session_tree_budget(
            limits, window_policy=policy, assignment_limit=assignment_limit, busy=busy,
        )


async def _resume_reopen(
    self,
    target: _ResumeTarget,
    bindings: tuple[dict[str, dict[str, str]], dict[str, MCPServerConfig]] | None,
    commands: SessionHostCommands,
    park: bool,
    previous_session_id: str | None,
    controller: SessionUse | SessionController,
    *,
    exempt: bool = False,
    limits: BudgetLimits | None = None,
    policy: BudgetWindowPolicy | None = None,
    assignment_limit: int | None = None,
) -> dict[str, object]:
    """Open the session from disk, in place or in a new pair. ``exempt``: it passed
    visibility only as resident; if it is no longer resident (its grace ended, or its
    unhealthy pair was closed), it opens from disk and is checked as stored."""
    session_id = target.session_id
    acquisition = None
    multi = self.server.controllers.controller_mode == "multi"
    if exempt:
        await self.server.controllers.wait_closed(session_id)
        if self.server.controllers.resident(session_id) is None:
            # before the swap, so a refusal still changes nothing
            await target.require_visible(controller.runtime)
    target.check_reopen(controller)
    if limits is not None and controller.runtime.loop is not None and controller.runtime.session_id == session_id:
        await _configure_resident_budget(controller.control, limits, policy, assignment_limit)
    try:
        async with _session_swap(self, park, controller, session_id) as (incoming, leaving):
            if not multi:
                await self.server.controllers.wait_closed(session_id)
            else:
                acquisition = self.server.controllers.reserve_session(
                    self, session_id, incoming or controller.record
                )
            unhealthy_same_session = (
                incoming is None
                and controller.control.unhealthy()
                and controller.runtime.session_id == session_id
            )
            if incoming is None:
                await controller.control._terminate_pending_approvals()
            if exempt and not multi and self.server.controllers.resident(session_id) is None:
                # defensive: the lease would not refuse this reopen (a lease held in this
                # process is shared), so a record that left residency during the awaits
                # above is checked as stored once more
                await target.require_visible(controller.runtime)
            runtime = (incoming.control if incoming is not None else controller.control).runtime
            await target.reopen(
                runtime, force=unhealthy_same_session,
                limits=limits, policy=policy, assignment_limit=assignment_limit,
            )
            if incoming is not None:
                controller = incoming if multi else self.server.attach(incoming, self)
            if bindings is not None:
                headers, configs = bindings
                # assign the control's binding state before the await so a cancel
                # inside set_mcp_bindings still lets the release clear the loop (F6).
                controller.control._active_mcp_bindings = headers
                controller.control._mcp_binding_servers = frozenset(headers)
                controller.control._mcp_binding_required = bool(headers)
                await controller.runtime.loop.set_mcp_bindings(headers, configs)
            elif previous_session_id != session_id:
                controller.control._active_mcp_bindings = {}
                controller.control._mcp_binding_servers = frozenset()
                controller.control._mcp_binding_required = False
            controller.control._active_host_commands = commands
            controller.control._host_binding_required = (
                "session_host_commands" in self.features
            )
            controller.control.session_replaced()
            if self.server._retention_owner is not None:
                self.server._retention_owner.set_session_available()
                self.server._retention_owner.start()
            controller.control.clear_approvals()
            await controller.control.controller_ready()
            await _publish_project_registry_notice(self, controller)
            await controller.control.publish_session_grant_reset()
            snapshot = {"session": session_snapshot(self, controller), **await _budget_projection(self, controller)}
            if acquisition is not None:
                with self.server.controllers.commit_session(
                    acquisition, self.resident_release_policy
                ) as committed:
                    bind_attention_forms(self, committed, commit=True)
                await leaving.leave(self)
            else:
                bind_attention_forms(self, controller, commit=True)
            return snapshot
    except BaseException:
        if acquisition is not None:
            closed = self.server.controllers.abort_session(acquisition)
            if closed is not None:
                await asyncio.shield(closed)
        _clear_unopened_host_commands(controller)
        raise


async def _resume_live_or_parked(
    self,
    target: _ResumeTarget,
    bindings: tuple[dict[str, dict[str, str]], dict[str, MCPServerConfig]] | None,
    candidate: SessionHostCommands,
    park: bool,
    controller: SessionUse | SessionController,
    *, limits: BudgetLimits | None = None, policy: BudgetWindowPolicy | None = None,
    assignment_limit: int | None = None,
) -> tuple[dict[str, object] | None, bool]:
    """Attach to the open session's busy turn or to a parked pair and return the
    result; else return None and whether the reopen takes a new pair."""
    # a wake in setup counts too: resuming the open session attaches, never swaps
    if "resume_attach" not in self.features or not (
        park or controller.control.state_change_busy()
    ):
        return None, park
    session_id = target.session_id
    parking = self.server.parking
    await self.server.controllers.wait_closed(session_id)
    state = controller.runtime.state
    control = controller.control
    if (
        state is not None
        and state.session_id == session_id
        and control.state_change_busy()
        and not control._session_swap_active
        and not control.unhealthy()
    ):
        target.check_record(controller)
        with contextlib.ExitStack() as setup:
            attached = await _attach_live_turn(
                self, bindings, candidate, controller=controller, setup=setup,
                limits=limits, policy=policy, assignment_limit=assignment_limit,
            )
            bind_attention_forms(self, controller, commit=True)
            return attached, park
    parked = parking.get(session_id)
    if park and parked is not None:
        target.check_record(parked)
        if not parked.control.unhealthy():
            with contextlib.ExitStack() as setup:
                attached = await _attach_live_turn(
                    self, bindings, candidate, parked=parked, controller=controller, setup=setup,
                    limits=limits, policy=policy, assignment_limit=assignment_limit,
                )
                bind_attention_forms(self, parked, commit=True)
                return attached, park
        # as for the open session: close it (its turn ends disconnect), reopen from disk
        parking.close(parked.control)
        await self.server.controllers.wait_closed(session_id)
    # resuming the attached session itself never takes a new pair
    return None, park and (state is None or state.session_id != session_id)


async def _resolve_session_id(
    self, params: dict[str, Any], controller: SessionUse | SessionController
) -> tuple[str, bool]:
    """The full id of a session this connection may resume, and whether it passed only
    by the resident exemption; checked before any swap, reservation, or lease, so a
    refusal changes nothing."""
    session_id = validation.required_string(params, "session_id")
    resolved = await _resolve_id(controller, session_id)
    resident = self.server.controllers.resident(resolved) is not None
    await require_stored_visible(controller.runtime, resolved, resident=resident)
    return resolved, resident


async def _resolve_id(controller: SessionUse | SessionController, session_id: str) -> str:
    try:
        return await asyncio.to_thread(
            controller.runtime.manager.resolve_id,
            session_id,
            min_prefix_length=4,
        )
    except SessionIdAmbiguousError as exc:
        raise ProtocolError(
            ErrorDescriptor.SESSION_ID_AMBIGUOUS,
            str(exc),
            {"session_id": session_id, "candidates": list(exc.candidates)},
        ) from exc
    except SessionNotFoundError as exc:
        raise ProtocolError(
            ErrorDescriptor.SESSION_NOT_FOUND,
            str(exc),
            {"session_id": session_id},
        ) from exc


def _check_live_bindings(
    control: Any,
    bindings: tuple[dict[str, dict[str, str]], dict[str, MCPServerConfig]] | None,
) -> tuple[
    tuple[dict[str, dict[str, str]], dict[str, MCPServerConfig]] | None,
    frozenset[str] | None,
]:
    if bindings is None:
        return None, None
    headers, configs = bindings
    # an idle session takes new bindings, as a reopen does
    idle = not control.holds_work()
    rebound = frozenset(headers) if idle else None
    if not idle and (
        not control._mcp_binding_required
        or frozenset(headers) != control._mcp_binding_servers
    ):
        raise ProtocolError(
            ErrorDescriptor.INVALID_PARAMS,
            "mcp_bindings must match the active session",
        )
    if not control._active_mcp_bindings or (idle and control._active_mcp_bindings != headers):
        return (headers, configs), rebound
    if control._active_mcp_bindings != headers:
        # A running tool call may hold the current headers; swap them only when idle.
        raise ProtocolError(
            ErrorDescriptor.OPERATION_BUSY,
            "mcp_bindings cannot change during a live turn",
        )
    return None, rebound


async def _attach_live_turn(
    self,
    bindings: tuple[dict[str, dict[str, str]], dict[str, MCPServerConfig]] | None,
    candidate: SessionHostCommands,
    *,
    parked: SessionController | None = None,
    limits: BudgetLimits | None = None,
    policy: BudgetWindowPolicy | None = None,
    assignment_limit: int | None = None,
    controller: SessionUse | SessionController,
    setup: contextlib.ExitStack,
) -> dict[str, object]:
    """Attach to the active session's busy turn, or to a ``parked`` pair, without
    a reopen: the turn, its approvals and children stay; only this connection's
    bindings are re-supplied."""
    control = (parked or controller).control
    reattach, rebound = _check_live_bindings(control, bindings)
    if limits is not None:
        await _configure_resident_budget(control, limits, policy, assignment_limit)
    if parked is not None:
        # one step after the last await: the pair cannot start closing first
        controller = self.server.attach(parked, self)
    self.hold_resume_wake(control)
    # Bind host commands before the await, so a turn that ends meanwhile never
    # sees a half-attached session. The running turn keeps its snapshot.
    with control.hold_binding_transition():
        previous = (control._active_host_commands, control._host_binding_required)
        control._active_host_commands = candidate
        control._host_binding_required = "session_host_commands" in self.features
        try:
            if reattach is not None:
                setup.enter_context(stage_attention_forms(self, control, existing=True))
                await control.reattach_mcp_bindings(*reattach)
            if rebound is not None:
                # with the new headers bound: a failed rebind keeps the old server set
                control._mcp_binding_servers = rebound
                control._mcp_binding_required = bool(rebound)
            if parked is not None:
                # the attached session changed, as on any resume
                await control.publish_session_grant_reset()
            if not control.state_change_busy():
                # the turn ended during the rebind, or a parked pair only held background
                # work: this is a plain resume of an idle session
                await control.controller_ready()
                return {"session": session_snapshot(self, controller), **await _budget_projection(self, controller)}
            return {"session": session_snapshot(self, controller), "attached": "live_turn",
                    **await _budget_projection(self, controller)}
        except BaseException:
            control._active_host_commands, control._host_binding_required = previous
            raise


async def mcp_bindings(
    self,
    params: dict[str, Any],
    controller: SessionUse | SessionController,
    session_cwd: str | Path,
) -> tuple[dict[str, dict[str, str]], dict[str, MCPServerConfig]] | None:
    """Parse ``mcp_bindings`` and resolve them against the cwd the session runs in."""
    if "mcp_bindings" not in params:
        return None
    validation.require_feature(self, "session_mcp_bindings", "mcp_bindings")
    parsed = parse_mcp_bindings(params["mcp_bindings"])
    configs = await resolve_mcp_bindings(self, parsed, session_cwd, controller)
    return parsed, configs


async def reconnect_mcp_bindings(
    self, params: dict[str, Any], controller: SessionUse | SessionController
) -> tuple[dict[str, dict[str, str]], dict[str, MCPServerConfig]] | None:
    if "mcp_bindings" not in params:
        return None
    validation.require_feature(self, "approval_reconnect", "mcp_bindings")
    state = controller.runtime.state
    bindings = await mcp_bindings(
        self, params, controller, state.metadata.cwd if state is not None else controller.runtime.cwd
    )
    assert bindings is not None
    session_id = validation.required_string(params, "session_id")
    control = controller.control
    if (
        state is None
        or state.session_id != session_id
        or not control._mcp_binding_required
        or frozenset(bindings[0]) != control._mcp_binding_servers
    ):
        raise ProtocolError(
            ErrorDescriptor.INVALID_PARAMS,
            "mcp_bindings must match the active session",
        )
    return bindings


def _valid_mcp_header(header: object, value: object) -> bool:
    if type(header) is not str or type(value) is not str or not header:
        return False
    folded = header.casefold()
    return (
        _HEADER_NAME.fullmatch(header) is not None
        and folded not in _RESERVED_HEADERS
        and not folded.startswith(_RESERVED_HEADER_PREFIXES)
        and not any(ord(char) < 32 and char not in "\t" for char in value)
        and not any(ord(char) > 126 for char in value)
        and len(header.encode()) <= 256
        and len(value.encode()) <= 8192
    )


def parse_mcp_bindings(raw: object) -> dict[str, dict[str, str]]:
    if type(raw) is not list:
        raise ProtocolError(ErrorDescriptor.INVALID_PARAMS, "mcp_bindings must be a list")
    result: dict[str, dict[str, str]] = {}
    for item in raw:
        if type(item) is not dict or type(item.get("server")) is not str:
            raise ProtocolError(ErrorDescriptor.INVALID_PARAMS, "invalid MCP binding")
        name = item["server"]
        headers = item.get("headers")
        if name in result or type(headers) is not dict or len(headers) > 64:
            raise ProtocolError(ErrorDescriptor.INVALID_PARAMS, "invalid MCP binding")
        parsed: dict[str, str] = {}
        for header, value in headers.items():
            if not _valid_mcp_header(header, value):
                raise ProtocolError(ErrorDescriptor.INVALID_PARAMS, "invalid MCP binding")
            parsed[header] = value
        result[name] = parsed
    return result


async def resolve_mcp_bindings(
    self,
    bindings: dict[str, dict[str, str]],
    project_dir: str | Path,
    controller: SessionUse | SessionController,
) -> dict[str, MCPServerConfig]:
    runtime = controller.runtime
    home_path = home_config_path(runtime.home)
    config, effective = await asyncio.gather(
        asyncio.to_thread(load_mcp_config, home_path),
        asyncio.to_thread(
            load_mcp_config_overlay,
            home=runtime.home,
            project_dir=project_dir,
        ),
    )
    resolved: dict[str, MCPServerConfig] = {}
    for name in bindings:
        source = config.sources.get(name, config.path)
        server = config.configured_servers.get(name)
        effective_source = effective.sources.get(name, effective.path)
        if (
            server is None
            or source != config.path
            or effective_source != config.path
        ):
            raise ProtocolError(
                ErrorDescriptor.INVALID_PARAMS,
                f"MCP server is not a trusted global server: {name}",
            )
        resolved[name] = server
    return resolved


def host_commands(self, params: dict[str, Any]) -> SessionHostCommands:
    if "host_commands" not in params:
        return SessionHostCommands.parse([])
    validation.require_feature(self, "session_host_commands", "host_commands")
    return SessionHostCommands.parse(params["host_commands"])


def _active_runtime_snapshot(
    persisted: dict[str, object], loop: AgentLoop | None
) -> dict[str, object]:
    if loop is None:
        return persisted
    snapshot = dict(persisted)
    prompt = loop._runtime_prompt.system_prompt
    if isinstance(prompt, str):
        snapshot["system_prompt"] = prompt
    snapshot["prompt_components"] = {
        key: dict(component)
        for key, component in loop._runtime_prompt.prompt_components.items()
    }
    snapshot["skill_catalog"] = (
        snapshot.get("skill_catalog")
        if loop._live_skill_catalog_snapshot is None
        else loop._live_skill_catalog_snapshot
    )
    snapshot["agent_catalog"] = (
        snapshot.get("agent_catalog")
        if loop._live_agent_catalog_snapshot is None
        else loop._live_agent_catalog_snapshot
    )
    return snapshot


def session_snapshot(self, controller: SessionUse | SessionController) -> dict[str, object] | None:
    runtime = controller.runtime
    if runtime.opened is None:
        return None
    snapshot = _active_runtime_snapshot(runtime.metadata.to_dict(), runtime.loop)
    if runtime.policy is not None:
        snapshot["approval_mode"] = runtime.policy.default.value
    return snapshot


def session_runtime_state(self, controller: SessionUse | SessionController) -> str:
    return controller.control.pair_state()


async def live_status_baseline(self, controller: SessionUse | SessionController) -> dict[str, object]:
    pending, truncated = await controller.control.reconnect_baseline()
    return {
        "state": session_runtime_state(self, controller),
        "pending_approvals": pending,
        "pending_approvals_truncated": truncated,
    }


async def status(
    self,
    *,
    include_connection_setup_counts: bool = False,
    fallback_config: object | None = None,
    controller: SessionUse | SessionController,
) -> dict[str, object]:
    runtime = controller.runtime
    session = session_snapshot(self, controller)
    reconnect = "approval_reconnect" in self.features
    if reconnect:
        baseline = await live_status_baseline(self, controller)
        state = baseline["state"]
        pending_approvals = baseline["pending_approvals"]
        pending_approvals_truncated = baseline["pending_approvals_truncated"]
    else:
        state = session_runtime_state(self, controller)
        pending_approvals = await controller.control.pending_approvals()
        pending_approvals_truncated = None
    loop = runtime.loop
    if loop is None and fallback_config is None:
        fallback_config = await asyncio.to_thread(runtime._config, None, None)
    project_context_health = (
        (
            loop.project_context_health.summary
            if loop is not None and loop.project_context_health is not None
            else "healthy"
        )
        if self.protocol_version != "1.0"
        else None
    )
    transcript_index_failure = (
        loop.transcript_index_failure(runtime.session_id)
        if self.protocol_version != "1.0" and loop is not None
        else None
    )
    status = {
        "session": session,
        "state": state,
        "explicit_finish": (
            loop.explicit_finish
            if loop is not None
            else fallback_config.agents_explicit_finish  # type: ignore[union-attr]
        ),
    }
    if self.protocol_version != "1.0":
        status["max_agent_depth"] = (
            loop.max_agent_depth
            if loop is not None
            else fallback_config.agents_max_depth  # type: ignore[union-attr]
        )
    suffix = {
        "pending_approvals": pending_approvals,
        **(
            {"pending_approvals_truncated": pending_approvals_truncated}
            if reconnect
            else {}
        ),
        "usage": dict(runtime.usage),
        **(
            {
                "connection_setup_counts": (
                    runtime.loop.connection_setup_counts()
                    if runtime.loop is not None
                    else ()
                )
            }
            if include_connection_setup_counts
            else {}
        ),
        **(
            {"transcript_index_failure": transcript_index_failure}
            if transcript_index_failure is not None
            else {}
        ),
        **(
            {"project_context_health": project_context_health}
            if project_context_health is not None
            else {}
        ),
        "store": runtime.opened.store if runtime.opened is not None else None,
    }
    status.update(suffix)
    if self.protocol_version != "1.0" and loop is not None and (relay := loop.relay_status()) is not None:
        status["relay"] = relay
    if "session_park" in self.features:
        status["parked_sessions"] = self.server.parking.rows(self)
    if "telemetry_read_v1" in self.features:
        status["telemetry"] = live_view(self.server.telemetry)
    slash_command = controller.control.slash_lock.status()
    if slash_command is not None:
        status["slash_command"] = slash_command
    try:
        status.update(await _budget_projection(self, controller))
    except BudgetError:
        raise ProtocolError(ErrorDescriptor.INTERNAL_ERROR, "session tree budget unavailable") from None
    if "delivery_tool_policy_v1" in self.features:
        from ...runtime.status import viewed_delivery_policy

        if (summary := viewed_delivery_policy(loop)) is not None:
            status["delivery_tool_policy"] = summary
    return status


def list_sessions(
    self, request_id: str | int, params: dict[str, Any], resident: frozenset[str]
) -> tuple[dict[str, object], list[str]]:
    return _list_sessions(self, request_id, params, resident)


def _list_sessions(
    self, request_id: str | int, params: dict[str, Any], resident: frozenset[str]
) -> tuple[dict[str, object], list[str]]:
    paging = "list_sessions_paging" in self.features
    for name in ("offset", "limit"):
        if name in params:
            validation.require_feature(self, "list_sessions_paging", name)
    offset = validation.integer(params, "offset", 0, minimum=0)
    limit = validation.integer(params, "limit", None, minimum=1)
    annotate = "session_in_scope" in self.features
    scope = list_scope(self.server) if annotate else None
    if "project_id" in params:
        validation.require_feature(self, "projects", "project_id")
        assert self.server.projects is not None
        available, listed = self.server.projects.project_sessions(params["project_id"], scope)
    else:
        available = self.server.manager.list_sessions_read_only()
        listed = ListedSessions.read(self.server.manager.project_registry, scope) if annotate else None
    metadata = available[offset : None if limit is None else offset + limit]
    previews = {
        item.session_id: item
        for item in self.server.manager.list_session_previews(
            limit=len(metadata), sessions=metadata
        )
    }
    sessions = []
    for item in metadata:
        preview = previews[item.session_id]
        sessions.append(
            {
                **item.to_catalog_dict(),
                "first_message_preview": preview.preview,
                "in_use": preview.in_use,
                "resident": item.session_id in resident,
                **(
                    {"owner_pid": preview.owner_pid}
                    if preview.owner_pid is not None
                    else {}
                ),
                **({"in_scope": listed.in_scope(item)} if annotate and listed is not None else {}),
            }
        )
    if self.protocol_version == "1.0":
        for item in sessions:
            item.pop("name", None)
            item.pop("resident")
    page: list[dict[str, Any]] = []
    for index, item in enumerate(sessions):
        candidate = [*page, item]
        if not self.codec.response_fits(request_id, {"sessions": candidate}) or (
            len(self.codec.response(request_id, {"sessions": candidate}))
            > MAX_FRAME_BYTES - 128
        ):
            return {
                "sessions": page,
                "truncated": True,
                "next_offset": offset + index,
            }, [item["session_id"] for item in page]
        page = candidate
    page_ids = [item["session_id"] for item in page]
    if not paging:
        return {"sessions": page}, page_ids
    end = offset + len(page)
    return {
        "sessions": page,
        "next_offset": end if end < len(available) else None,
    }, page_ids


def session_owned_protocol_error(exc: SessionOwnedError) -> ProtocolError:
    data: dict[str, Any] = {
        "code": "session_owned",
        "session_id": exc.session_id,
    }
    owner = {
        key: value
        for key, value in {
            "surface": exc.owner_surface,
            "pid": exc.owner_pid,
        }.items()
        if value is not None
    }
    if owner:
        data["owner"] = owner
    return ProtocolError(
        ErrorDescriptor.OPERATION_BUSY,
        "session is active in another zeta process",
        data,
    )

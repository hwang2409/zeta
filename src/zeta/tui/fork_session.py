"""Run attention discussion forks while the main TUI runtime stays live."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import Enum, auto
from itertools import count
from typing import Protocol

from rich.panel import Panel

from ..core.approval import ApprovalDecision, ApprovalPolicy, ApprovalRequest
from ..tools._shared.shell import trusted_macro_display
from .cards.approval_card import approval_child_identity
from .cards.base import TallFallback
from .render import render_approval_card


class RuntimeResult(Enum):
    """Why a visible runtime released the terminal to its stack controller."""

    OPEN_CHILD = auto()
    RETURN_TO_PARENT = auto()
    EXIT = auto()


class ForkHost(Protocol):
    """The small interface a TUI runtime exposes to the fork stack."""

    async def run(self, *, resume_ui: bool = False) -> RuntimeResult: ...

    async def leave_fork(self) -> None: ...

    def take_open_fork(self) -> str | None: ...

    async def close(self) -> None: ...

    def request_exit(self) -> None: ...

    def set_fork_controller(self, controller: ForkStackController | None) -> None: ...

    @property
    def local_pending_approvals(self) -> tuple[ApprovalRequest, ...]: ...

    async def resolve_local_approval(
        self,
        decision: ApprovalDecision,
        requested_key: str,
        *,
        always: bool = False,
    ) -> None: ...

    def sync_visible_approvals(self, approvals: tuple[OwnedApproval, ...]) -> None: ...

    def notification_count(self) -> int: ...

    @property
    def restart_has_running_work(self) -> bool: ...

    @property
    def active(self) -> bool: ...

    @property
    def composer_empty(self) -> bool: ...


@dataclass(frozen=True, slots=True)
class OwnedApproval:
    """A pending request and its stable, owner-qualified command handle."""

    owner: ForkHost
    request: ApprovalRequest
    handle: str = ""


class ForkRuntimeMixin:
    """Adapt one TUI runtime to the controller's approval interface."""

    def _init_fork_runtime(self) -> None:
        self._fork_controller: ForkStackController | None = None
        self._approval_units: dict[str, tuple[object, bool]] = {}
        self._approval_handles_seen: frozenset[str] = frozenset()
        self._approval_labels: dict[str, str] = {}
        self._approval_warnings: dict[str, str | None] = {}
        self._approval_label_tasks: set[asyncio.Task[None]] = set()
        self._run_result = RuntimeResult.EXIT

    def set_fork_controller(self, controller: ForkStackController | None) -> None:
        self._fork_controller = controller

    @property
    def local_pending_approvals(self) -> tuple[ApprovalRequest, ...]:
        return self._submissions.pending_approvals

    @property
    def pending_approvals(self) -> tuple[ApprovalRequest, ...]:
        if self._fork_controller is None:
            return self.local_pending_approvals
        return tuple(
            approval.request for approval in self._fork_controller.pending_approvals
        )

    def _owned_pending_approvals(self) -> tuple[OwnedApproval, ...]:
        if self._fork_controller is not None:
            return self._fork_controller.pending_approvals
        return tuple(
            OwnedApproval(self, request) for request in self.local_pending_approvals
        )

    @property
    def first_pending_approval_key(self) -> str | None:
        """The request y/n answer: the one whose card shows the y/n hint on the screen."""

        approvals = self.approvals_in_view
        if not approvals:
            return None
        return approvals[0].handle or str(approvals[0].request.key)

    def child_approval_cards(
        self, child_instance_id: str | None
    ) -> tuple[tuple[str, Panel | TallFallback], ...]:
        """The same cards as the root's, for one child's own requests, by tool call id."""

        return tuple(
            (item.request.tool_call.id, _approval_card(
                item,
                index == 0,
                item.request.label
                or self._approval_labels.get(item.handle or str(item.request.key)),
                self.loop.store.cwd,
            ))
            for index, item in enumerate(
                own_approvals(self._owned_pending_approvals(), child_instance_id)
            )
        )

    async def resolve_local_approval(
        self,
        decision: ApprovalDecision,
        requested_key: str,
        *,
        always: bool = False,
    ) -> None:
        await self._submissions.approval_command(decision, requested_key, always=always)

    def _present_pending_approvals(self) -> None:
        if self._fork_controller is not None:
            self._fork_controller.approvals_changed()
            return
        self.sync_visible_approvals(
            tuple(
                OwnedApproval(self, request) for request in self.local_pending_approvals
            )
        )

    def sync_visible_approvals(self, approvals: tuple[OwnedApproval, ...]) -> None:
        current = {
            item.handle or str(item.request.key): (index == 0, item.request.warning)
            for index, item in enumerate(approvals)
        }
        for handle, (unit, shortcut) in tuple(self._approval_units.items()):
            if current.get(handle) == (shortcut, self._approval_warnings.get(handle)):
                continue
            self._approval_units.pop(handle)
            self._approval_warnings.pop(handle, None)
            self._transcript.remove(unit, leading_blank=True)
        arrived = False
        for index, item in enumerate(approvals):
            request = item.request
            handle = item.handle or str(request.key)
            shortcut = index == 0
            if handle in self._approval_units:
                continue
            unit = self._presenter.print_unit(
                _approval_card(item, shortcut, request.label, self.loop.store.cwd)
            )
            if unit is not None:
                self._approval_units[handle] = (unit, shortcut)
                self._approval_warnings[handle] = request.warning
                arrived = arrived or handle not in self._approval_handles_seen
                if request.label is None and self._approval_policy is not None:
                    task = asyncio.create_task(
                        self._fill_approval_label(
                            self._approval_policy, item, shortcut, unit
                        )
                    )
                    self._approval_label_tasks.add(task)
                    task.add_done_callback(self._approval_label_tasks.discard)
        # A repaint or a moved y/n shortcut reprints a card; only a new request moves the view.
        self._approval_handles_seen = frozenset(current)
        self._approval_labels = {
            handle: label
            for handle, label in self._approval_labels.items()
            if handle in current
        }
        self._approval_cards_changed()
        if arrived:
            self._show_arrived_approval()
        self._invalidate_prompt()

    async def _fill_approval_label(
        self, policy: ApprovalPolicy, item: OwnedApproval, shortcut: bool, unit: object
    ) -> None:
        # The card shows the raw call first; a card replaced meanwhile drops the label.
        label = await policy.display_label(item.request.tool_call)
        handle = item.handle or str(item.request.key)
        if label is None or self._approval_units.get(handle, (None,))[0] is not unit:
            return
        self._approval_labels[handle] = label
        card = _approval_card(item, shortcut, label, self.loop.store.cwd)
        self._transcript.replace(unit, card)
        self._approval_cards_changed()
        self._invalidate_prompt()

    async def _close_approval_labels(self) -> None:
        tasks = tuple(self._approval_label_tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def own_approvals(
    approvals: tuple[OwnedApproval, ...], child_instance_id: str | None
) -> tuple[OwnedApproval, ...]:
    """The requests one child asked for itself; none when the child is unknown."""

    return tuple(
        item for item in approvals
        if child_instance_id is not None
        and item.request.child_instance_id == child_instance_id
    )


def _approval_card(
    item: OwnedApproval, shortcut: bool, label: str | None, session_cwd: str
) -> Panel | TallFallback:
    request = item.request
    if request.child_instance_id and request.harness:
        identity = approval_child_identity(request.child_instance_id, request.harness)
        label = f"{identity} · {label}" if label else identity

    def card(shortcut: bool) -> Panel:
        return render_approval_card(
            request.tool_call.name,
            request.tool_call.arguments,
            label=label,
            key=item.handle or str(request.key),
            shortcut=shortcut,
            trusted_display=trusted_macro_display(request.tool_call.id),
            can_remember=request.capability_resolved,
            remember_subject=request.subject,
            warning=request.warning,
            execution_display=(request.effective_cwd, request.resolved_path),
            session_cwd=session_cwd,
        )

    # y/n answer only a card wholly on the screen: a taller card names its key instead.
    return TallFallback(card(True), card(False)) if shortcut else card(False)


class ForkStackController:
    """Own the visible runtime, suspension state, approvals, and shutdown order."""

    def __init__(
        self,
        main_app: ForkHost,
        build_fork: Callable[[str], Awaitable[ForkHost]],
        schedule: Callable[[float, Callable[[], None]], object] | None = None,
    ) -> None:
        self._stack = [main_app]
        self._build_fork = build_fork
        self._resuming: set[int] = set()
        self._main_notification_baselines: dict[int, int] = {}
        self._owner_tokens: dict[int, tuple[ForkHost, int]] = {
            id(main_app): (main_app, 1)
        }
        self._next_owner_token = count(2)
        self._approval_handles: dict[
            tuple[int, object], tuple[ApprovalRequest, str]
        ] = {}
        self._approval_handle_counter = 0
        self.restart_requested = False
        self.restart_cancels_work = False
        self._restart_when_idle = False
        self._restart_idle_handle: object | None = None
        self._schedule = schedule or asyncio.get_running_loop().call_later
        main_app.set_fork_controller(self)

    @property
    def visible(self) -> ForkHost:
        return self._stack[-1]

    @property
    def main(self) -> ForkHost:
        return self._stack[0]

    def is_visible(self, runtime: ForkHost) -> bool:
        return self.visible is runtime

    @property
    def restart_pending(self) -> bool:
        return self._restart_when_idle

    @property
    def restart_has_running_work(self) -> bool:
        return any(
            runtime.restart_has_running_work or runtime.active for runtime in self._stack
        )

    def _restart_is_idle(self) -> bool:
        return (
            not self.restart_has_running_work
            and not any(runtime.active for runtime in self._stack)
            and not self.pending_approvals
            and self.visible.composer_empty
        )

    def request_restart_when_idle(self) -> None:
        self._restart_when_idle = True
        self._schedule_restart_idle_check()

    def _schedule_restart_idle_check(self) -> None:
        if self._restart_idle_handle is None:
            self._restart_idle_handle = self._schedule(0.5, self._restart_idle_tick)

    def _restart_idle_tick(self) -> None:
        self._restart_idle_handle = None
        self.notify_restart_idle_check()
        if self._restart_when_idle:
            self._schedule_restart_idle_check()

    def _cancel_restart_idle_check(self) -> None:
        handle = self._restart_idle_handle
        self._restart_idle_handle = None
        if handle is not None:
            handle.cancel()

    def cancel_restart(self) -> None:
        self._restart_when_idle = False
        self._cancel_restart_idle_check()

    def notify_restart_idle_check(self) -> None:
        if self._restart_when_idle and self._restart_is_idle():
            self.request_restart()

    def request_restart(self) -> None:
        self._restart_when_idle = False
        self._cancel_restart_idle_check()
        self.restart_requested = True
        self.restart_cancels_work = self.restart_has_running_work
        self.visible.request_exit()

    @property
    def pending_approvals(self) -> tuple[OwnedApproval, ...]:
        pending = [
            (owner, request)
            for owner in reversed(self._stack)
            for request in owner.local_pending_approvals
        ]
        active = {(self._owner_token(owner), request.key) for owner, request in pending}
        self._approval_handles = {
            key: value
            for key, value in self._approval_handles.items()
            if key in active
        }
        approvals = []
        for owner, request in pending:
            key = (self._owner_token(owner), request.key)
            current = self._approval_handles.get(key)
            # Policy reads reconstruct requests from the store; equivalent
            # requests must keep the handle already shown to the user.
            if current is None or current[0] != request:
                self._approval_handle_counter += 1
                handle = f"approval-{self._approval_handle_counter}"
                self._approval_handles[key] = (request, handle)
            else:
                handle = current[1]
            approvals.append(OwnedApproval(owner, request, handle))
        return tuple(approvals)

    async def resolve_approval(
        self,
        decision: ApprovalDecision,
        requested_key: str,
        *,
        always: bool = False,
    ) -> None:
        approval = self._find_approval(requested_key)
        if approval is None:
            await self.visible.resolve_local_approval(
                decision, requested_key, always=always
            )
            return
        await approval.owner.resolve_local_approval(
            decision, str(approval.request.key), always=always
        )
        self.approvals_changed()

    def approvals_changed(self) -> None:
        self.visible.sync_visible_approvals(self.pending_approvals)

    def main_activity_pending(self, runtime: ForkHost) -> bool:
        baseline = self._main_notification_baselines.get(id(runtime))
        if baseline is None:
            return False
        return self._stack[0].notification_count() > baseline

    async def run(self) -> None:
        try:
            while self._stack:
                current = self.visible
                resume_ui = id(current) in self._resuming
                self._resuming.discard(id(current))
                result = await current.run(resume_ui=resume_ui)
                if result is RuntimeResult.OPEN_CHILD:
                    target = current.take_open_fork()
                    if target is None:
                        raise RuntimeError("runtime requested a child without a target")
                    fork = await self._build_fork(target)
                    fork.set_fork_controller(self)
                    self._main_notification_baselines[id(fork)] = self._stack[
                        0
                    ].notification_count()
                    self._stack.append(fork)
                    self.approvals_changed()
                    continue
                if result is RuntimeResult.EXIT:
                    await self.close()
                    return
                if result is not RuntimeResult.RETURN_TO_PARENT:
                    raise RuntimeError(f"unknown runtime result: {result!r}")
                if len(self._stack) == 1:
                    raise RuntimeError("main runtime cannot return to a parent")
                await current.leave_fork()
                current.set_fork_controller(None)
                self._main_notification_baselines.pop(id(current), None)
                self._stack.pop()
                self._owner_tokens.pop(id(current), None)
                self._resuming.add(id(self.visible))
                self.approvals_changed()
        except BaseException:
            await self.close()
            raise

    async def close(self) -> None:
        self.cancel_restart()
        first_error: BaseException | None = None
        for runtime in reversed(self._stack):
            try:
                await runtime.close()
            except BaseException as exc:  # noqa: BLE001 - finish every runtime
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error

    def _owner_token(self, owner: ForkHost) -> int:
        identity = id(owner)
        current = self._owner_tokens.get(identity)
        if current is not None and current[0] is owner:
            return current[1]
        token = next(self._next_owner_token)
        self._owner_tokens[identity] = (owner, token)
        return token

    def _find_approval(self, requested_key: str) -> OwnedApproval | None:
        approvals = self.pending_approvals
        for approval in approvals:
            if approval.handle == requested_key:
                return approval
        if requested_key.startswith("approval-"):
            number = requested_key.removeprefix("approval-")
            if (
                number.isdecimal()
                and str(int(number)) == number
                and 0 < int(number) <= self._approval_handle_counter
            ):
                raise ValueError(f"unknown or expired approval handle {requested_key!r}")
        raw_matches = [
            approval
            for approval in approvals
            if str(approval.request.key) == requested_key
        ]
        if len(raw_matches) > 1:
            raise ValueError(
                f"ambiguous approval key {requested_key!r}; use the approval handle"
            )
        return raw_matches[0] if raw_matches else None


async def run_fork_stack(
    main_app: ForkHost,
    build_fork: Callable[[str], Awaitable[ForkHost]],
) -> tuple[bool, bool]:
    """Run one main runtime and any discussion runtimes opened above it."""

    controller = ForkStackController(main_app, build_fork)
    await controller.run()
    return controller.restart_requested, controller.restart_cancels_work


__all__ = [
    "ForkHost",
    "ForkRuntimeMixin",
    "ForkStackController",
    "OwnedApproval",
    "RuntimeResult",
    "run_fork_stack",
]

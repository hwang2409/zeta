"""Approval policy adapter for delegated child-agent tool calls."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from typing import Any

from ...core.approval import (
    ApprovalAbortPolicy,
    ApprovalCapability,
    ApprovalDecision,
    ApprovalPolicy,
    ApprovalRequest,
    ApprovedCwdExecution,
    ApprovedExecution,
    ApprovedPathExecution,
    _poll_approval_resolution,
)
from ...core.store import ConversationStore
from ...protocol.types import (
    ASSISTANT_RESPONSE_SYNTHETIC,
    Message,
    MessageRole,
    ToolCall,
    ToolUseContent,
)
from .._shared.sandbox import resolve_shell_cwd
from ..registry import AbortSignal


class ChildApprovalPolicy(ApprovalAbortPolicy):
    """Keep child approval state in both the child and parent stores."""

    def __init__(
        self,
        parent: ApprovalPolicy | ChildApprovalPolicy,
        child_store: ConversationStore,
        description: str,
        child_instance_id: str,
        *,
        parent_cwd: str | Path | None = None,
        child_cwd: str | Path | None = None,
    ) -> None:
        self.parent = parent
        self.child_store = child_store
        self.description = description
        self.child_instance_id = child_instance_id
        self.child_cwd = Path(
            os.path.abspath(os.fspath(child_cwd or child_store.cwd))
        )
        self.parent_cwd = Path(
            os.path.abspath(os.fspath(parent_cwd or self.child_cwd))
        )
        self._execution_bindings: dict[str, ApprovedExecution] = {}
        # Object facts captured before a manual request is persisted/displayed.
        # Membership is significant: ``None`` records a failed capture and must
        # never be replaced by a later view of the filesystem.
        self._pending_bindings: dict[str, ApprovedExecution | None] = {}
        self._denial_reasons: dict[str, str] = {}

    def bind_store(self, store: ConversationStore) -> None:
        del store

    async def acquire_approval_slot(self) -> bool:
        return await self.parent.acquire_approval_slot()

    def release_approval_slot(self) -> None:
        self.parent.release_approval_slot()

    def register_delegated(
        self,
        request: ApprovalRequest,
        store: ConversationStore,
        *,
        child_instance_id: str | None = None,
    ) -> None:
        self.parent.register_delegated(
            request,
            store,
            child_instance_id=child_instance_id,
        )

    def cleanup_delegated(
        self, child_instance_id: str
    ) -> Awaitable[object] | None:
        return self.parent.cleanup_delegated(child_instance_id)

    async def prepare_rules(
        self, resolver: Callable[[Any], Awaitable[Any]]
    ) -> None:
        await self.parent.prepare_rules(resolver)

    def bind_label_resolver(self, resolver: Any) -> None:
        # Children never get inbox, and the parent keeps its own registry's resolver.
        del resolver

    def bind_rule_resolver(self, resolver: Any) -> None:
        self.parent.bind_rule_resolver(resolver)

    def bind_capability_resolver(self, resolver: Any) -> None:
        self.parent.bind_capability_resolver(resolver)

    @property
    def notices(self) -> tuple[str, ...]:
        return self.parent.notices

    def decide_for_child(
        self,
        capability: ApprovalCapability,
        *,
        parent_cwd: str | os.PathLike[str],
        child_cwd: str | os.PathLike[str],
    ) -> ApprovalDecision:
        del parent_cwd
        return self.parent.decide_for_child(
            capability, parent_cwd=self.parent_cwd, child_cwd=child_cwd
        )

    def decide_for_child_with_binding(
        self,
        capability: ApprovalCapability,
        *,
        parent_cwd: str | os.PathLike[str],
        child_cwd: str | os.PathLike[str],
    ) -> tuple[ApprovalDecision, ApprovedExecution | None]:
        del parent_cwd
        return self.parent.decide_for_child_with_binding(
            capability, parent_cwd=self.parent_cwd, child_cwd=child_cwd
        )

    def capture_child_binding(
        self,
        capability: ApprovalCapability,
        *,
        child_cwd: str | os.PathLike[str],
    ) -> tuple[ApprovedExecution | None, bool]:
        return self.parent.capture_child_binding(capability, child_cwd=child_cwd)

    def decide(self, capability: ApprovalCapability) -> ApprovalDecision:
        effective_cwd = self._effective_cwd(capability.tool, capability.arguments)
        decision, _binding = self._decide_with_binding(capability, effective_cwd)
        return decision

    def _decide_with_binding(
        self,
        capability: ApprovalCapability,
        effective_cwd: str | os.PathLike[str],
    ) -> tuple[ApprovalDecision, ApprovedExecution | None]:
        return self.parent.decide_for_child_with_binding(
            capability,
            parent_cwd=self.parent_cwd,
            child_cwd=effective_cwd,
        )

    def consume_execution_binding(
        self, execution_token: str
    ) -> ApprovedExecution | None:
        return self._execution_bindings.pop(execution_token, None)

    def cleanup_execution_binding(self, execution_token: str) -> None:
        self._execution_bindings.pop(execution_token, None)

    def _effective_cwd(
        self, tool_name: str, arguments: Mapping[str, object]
    ) -> Path:
        if tool_name in {"bash", "run_background"}:
            return Path(
                resolve_shell_cwd(
                    self.child_store.bash_cwd,
                    arguments.get("cwd"),
                )
            )
        if tool_name in {"read", "edit", "write"}:
            return Path(self.child_store.bash_cwd)
        return self.child_cwd

    async def _evaluate_new_request(
        self,
        tool_call: ToolCall,
        capability: ApprovalCapability,
    ) -> tuple[ApprovalDecision, ApprovedExecution | None]:
        effective_cwd = self._effective_cwd(capability.tool, capability.arguments)
        if not self._binding_required(capability):
            return self._decide_with_binding(capability, effective_cwd)

        capture_cwd = (
            None if tool_call.id in self._pending_bindings
            else self._effective_cwd(tool_call.name, tool_call.arguments)
        )

        def evaluate() -> tuple[ApprovalDecision, ApprovedExecution | None, bool]:
            decision, binding = self._decide_with_binding(capability, effective_cwd)
            if decision is ApprovalDecision.ASK and capture_cwd is not None:
                binding, captured = self.capture_child_binding(
                    capability, child_cwd=capture_cwd
                )
                return decision, binding, captured
            return decision, binding, False

        decision, binding, captured = await asyncio.to_thread(evaluate)
        if captured and self.child_store.approval_state_now(tool_call.id) is None:
            # Never replace an earlier capture, including a failed one.
            self._pending_bindings.setdefault(tool_call.id, binding)
        return decision, binding

    def _request(
        self,
        tool_call: ToolCall,
        capability: ApprovalCapability,
    ) -> ApprovalRequest | None:
        """Format a request exclusively from its captured execution binding."""
        binding = self._pending_bindings.get(tool_call.id)
        binding_required = self._binding_required(capability)
        if binding_required and binding is None:
            return None
        effective_cwd = binding.cwd if isinstance(binding, ApprovedCwdExecution) else None
        resolved_path = (
            binding.target if isinstance(binding, ApprovedPathExecution) else None
        )
        return ApprovalRequest(
            tool_call.id,
            tool_call,
            label=f"{self.description}: {tool_call.name}",
            effective_cwd=effective_cwd,
            resolved_path=resolved_path,
            action=capability.action,
        )

    def _binding_required(
        self,
        capability: ApprovalCapability | None,
    ) -> bool:
        return str(capability.binding) != "none"

    def _deny_unavailable_binding(self, tool_call: ToolCall) -> ApprovalDecision:
        self._pending_bindings.pop(tool_call.id, None)
        self._denial_reasons[tool_call.id] = (
            "approval binding unavailable; submit a new tool request"
        )
        self.child_store.resolve_approval(tool_call.id, ApprovalDecision.DENY.value)
        return ApprovalDecision.DENY

    async def prepare(
        self,
        tool_call: ToolCall,
        *,
        capability: ApprovalCapability,
    ) -> ApprovalRequest | None:
        state = await self.child_store.approval_state(tool_call.id)
        if state is not None:
            if state[0] != tool_call:
                raise ValueError(f"approval request tool call mismatch: {tool_call.id}")
            return None
        decision, _ = await self._evaluate_new_request(tool_call, capability)
        state = self.child_store.approval_state_now(tool_call.id)
        if state is not None:
            if state[0] != tool_call:
                raise ValueError(f"approval request tool call mismatch: {tool_call.id}")
            return None
        if decision is not ApprovalDecision.ASK:
            return None
        request = self._request(tool_call, capability)
        if request is None:
            self._deny_unavailable_binding(tool_call)
        return request

    async def durable_decision(self, request_id: str) -> str | None:
        state = await self.child_store.approval_state(request_id)
        return None if state is None else state[1]

    def denial_reason(self, request_id: str) -> str | None:
        return self._denial_reasons.pop(request_id, None)

    async def authorize(
        self,
        tool_call: ToolCall,
        abort_signal: AbortSignal,
        *,
        execution_token: str | None = None,
        capability: ApprovalCapability,
        on_pending: Callable[[], None] | None = None,
    ) -> ApprovalDecision | None:
        state = self.child_store.approval_state_now(tool_call.id)
        decision, binding = ApprovalDecision.ASK, None
        if state is None:
            decision, binding = await self._evaluate_new_request(tool_call, capability)
            state = self.child_store.approval_state_now(tool_call.id)
        if state is not None:
            if state[0] != tool_call:
                raise ValueError(f"approval request tool call mismatch: {tool_call.id}")
            if state[1] == ApprovalDecision.ALLOW.value:
                return self._consume_allow_binding(
                    tool_call, execution_token, capability
                )
            if state[1] == ApprovalDecision.DENY.value:
                self._pending_bindings.pop(tool_call.id, None)
                return ApprovalDecision.DENY
            if state[1] == "abort":
                self._pending_bindings.pop(tool_call.id, None)
                # An aborted delegated approval means this turn is being torn
                # down (subtree cleanup or turn cancel). Abort the turn signal
                # so the loop stops instead of dispatching another turn while
                # the durable cancellation confirmation is still in flight.
                abort_signal.abort()
                return None
        else:
            if decision is not ApprovalDecision.ASK:
                if (
                    decision is ApprovalDecision.ALLOW
                    and binding is not None
                    and execution_token is not None
                ):
                    self._execution_bindings[execution_token] = binding
                return decision
            # Direct callers that did not run prepare() still capture before the
            # request becomes durable or visible.  Existing durable requests are
            # deliberately never reconstructed here (not even after restart).
            request = self._request(tool_call, capability)
            if request is None:
                return self._deny_unavailable_binding(tool_call)
            display = request.audit_display()
            self.child_store.append_message_with_approval_requests(
                Message(
                    MessageRole.ASSISTANT,
                    [ToolUseContent(tool_call)],
                    metadata={"response_state": ASSISTANT_RESPONSE_SYNTHETIC},
                ),
                [
                    (
                        tool_call.id,
                        tool_call,
                        request.audit_facts(),
                        display,
                    )
                ],
            )

        request = self._request(tool_call, capability)
        if request is None:
            return self._deny_unavailable_binding(tool_call)
        self.parent.register_delegated(
            request,
            self.child_store,
            child_instance_id=self.child_instance_id,
        )

        if on_pending is not None:
            on_pending()

        async def current() -> tuple[bool, ApprovalDecision | None]:
            state = await self.child_store.approval_state(tool_call.id)
            if state is None or state[1] is None:
                if self.child_store.closed:
                    # A closed child store can never resolve this delegated
                    # approval (the parent's abort is published live-only, never
                    # written to the torn-down store), so stop polling and let
                    # the turn finish, as main did when the closed read raised.
                    return True, None
                return False, None
            if state[1] == ApprovalDecision.ALLOW.value:
                return True, self._consume_allow_binding(
                    tool_call, execution_token, capability
                )
            self._pending_bindings.pop(tool_call.id, None)
            if state[1] == "abort":
                # See authorize(): stop this turn once the delegated approval is
                # aborted, before a settled approval can resume a new turn.
                abort_signal.abort()
                return True, None
            return True, ApprovalDecision.DENY

        return await _poll_approval_resolution(
            abort_signal,
            current=current,
            abort_or_winner=lambda: self._resolve_abort_or_winner(
                tool_call.id,
                execution_token=execution_token,
                capability=capability,
            ),
        )

    def _consume_allow_binding(
        self,
        tool_call: ToolCall,
        execution_token: str | None,
        capability: ApprovalCapability,
    ) -> ApprovalDecision:
        """Consume the pre-approval object fact and bind it to this execution."""
        binding_required = self._binding_required(capability)
        captured = tool_call.id in self._pending_bindings
        binding = self._pending_bindings.pop(tool_call.id, None)
        if binding_required and (not captured or binding is None):
            # A restart, lost in-memory request, or failed initial capture cannot
            # safely bind this execution to the object shown to the reviewer.
            self._denial_reasons[tool_call.id] = (
                "approval binding unavailable; submit a new tool request"
            )
            return ApprovalDecision.DENY
        if binding is not None and execution_token is not None:
            self._execution_bindings[execution_token] = binding
        return ApprovalDecision.ALLOW

    def abort(self, request_id: str) -> bool:
        self._pending_bindings.pop(request_id, None)
        return self.child_store.resolve_approval(request_id, "abort", reason="child_cleanup")

    def _request_serve_abort(
        self,
        request_id: str,
        *,
        child_instance_id: str | None = None,
        reason: str = "turn_canceled",
    ) -> Awaitable[dict[str, str] | None] | None:
        if child_instance_id is None:
            child_instance_id = self.child_instance_id
            reason = "child_cleanup"
        return self.parent._request_serve_abort(
            request_id,
            child_instance_id=child_instance_id,
            reason=reason,
        )

    async def abort_or_winner(
        self,
        request_id: str,
        *,
        execution_token: str | None = None,
        capability: ApprovalCapability,
    ) -> ApprovalDecision | None:
        # Resolve first.  If ALLOW won concurrently, the pending binding still
        # belongs to that approval and must be transferred to this execution.
        if self._request_serve_abort(request_id) is not None:
            self._pending_bindings.pop(request_id, None)
            return None
        self.child_store.resolve_approval(
            request_id, "abort", reason="child_cleanup"
        )
        # resolve_approval syncs the log under the append lock, so this resident
        # read is a correct read-after-write with no await suspension point
        # inside the cancellation handler that reaches here.
        state = self.child_store.approval_state_now(request_id)
        decision = _approval_decision(state[1] if state is not None else None)
        if decision is ApprovalDecision.ALLOW and state is not None:
            if execution_token is None:
                return ApprovalDecision.ALLOW
            return self._consume_allow_binding(
                state[0], execution_token, capability
            )
        self._pending_bindings.pop(request_id, None)
        return decision

    async def _resolve_abort_or_winner(
        self,
        request_id: str,
        *,
        execution_token: str | None,
        capability: ApprovalCapability,
    ) -> ApprovalDecision | None:
        admitted = self._request_serve_abort(request_id)
        if admitted is None:
            return await self.abort_or_winner(
                request_id,
                execution_token=execution_token,
                capability=capability,
            )
        resolution = await asyncio.shield(admitted)
        state = await self.child_store.approval_state(request_id)
        decision = _approval_decision(
            resolution["decision"] if resolution is not None else None
        )
        if decision is ApprovalDecision.ALLOW and state is not None:
            if execution_token is None:
                return decision
            return self._consume_allow_binding(state[0], execution_token, capability)
        self._pending_bindings.pop(request_id, None)
        return decision

    async def cleanup(self) -> None:
        self._execution_bindings.clear()
        self._pending_bindings.clear()
        self._denial_reasons.clear()
        cleanup = self.parent.cleanup_delegated(self.child_instance_id)
        if cleanup is not None:
            await cleanup


def _approval_decision(value: str | None) -> ApprovalDecision | None:
    if value == ApprovalDecision.ALLOW.value:
        return ApprovalDecision.ALLOW
    if value == ApprovalDecision.DENY.value:
        return ApprovalDecision.DENY
    return None

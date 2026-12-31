"""Approval policy adapter for delegated child-agent tool calls."""

from __future__ import annotations

import os
import uuid
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from ...core.approval import (
    ApprovalAbortPolicy,
    ApprovalCapability,
    ApprovalDecision,
    ApprovalPolicy,
    ApprovalRequest,
    ApprovedExecution,
    Authorization,
    BashApprovalBatch,
)
from ...core.bash_commands import _bash_subjects
from ...core.store import ConversationStore
from ...protocol.types import ToolCall
from .._action_metadata import ApprovalBinding, ResolvedCapability
from .._shared.sandbox import resolve_shell_cwd
from ..registry import AbortSignal

if TYPE_CHECKING:
    from ...agent.child_run_owner import ChildRunTransitionOwner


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
        self.root = parent.root if isinstance(parent, ChildApprovalPolicy) else parent
        self.rule_cwd = (parent.rule_cwd if isinstance(parent, ChildApprovalPolicy)
                         else os.fspath(self.parent_cwd))

    def bind_store(self, store: ConversationStore) -> None:
        del store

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

    def consume_execution_binding(self, execution_token: str) -> ApprovedExecution | None:
        return self.root.consume_execution_binding(execution_token)

    def cleanup_execution_binding(self, execution_token: str) -> None:
        self.root.cleanup_execution_binding(execution_token)

    def discard_authorization(self, request_id: str) -> None:
        self.root.discard_authorization((self.child_instance_id, request_id))

    def close_authorizations(self) -> None:
        self.root.close_authorizations(self.child_instance_id)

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
        if tool_name in {"read", "edit", "write", "search"}:
            return Path(self.child_store.bash_cwd)
        return self.child_cwd

    def search_root_refused(self, target: str, recursive: bool, rule_cwd: str) -> bool:
        return self.root.search_root_refused(target, recursive, self.rule_cwd)

    async def explicit_deny(self, capability: ApprovalCapability) -> Authorization | None:
        return await self.root.explicit_deny(
            capability, delegated_cwd=(self.rule_cwd, lambda: os.fspath(
                self._effective_cwd(capability.tool, capability.arguments)
            )),
        )

    async def prepare(
        self, tool_call: ToolCall, *, capability: ApprovalCapability,
    ) -> ApprovalRequest | None:
        return await self.root.prepare_request(
            self.child_store, tool_call, capability, key=(self.child_instance_id, tool_call.id),
            rule_cwd=self.rule_cwd,
            target_cwd=lambda: os.fspath(self._effective_cwd(capability.tool, capability.arguments)),
            label=f"{self.description}: {tool_call.name}",
        )

    async def durable_decision(self, request_id: str) -> str | None:
        state = await self.child_store.approval_state(request_id)
        return None if state is None else state[1]

    def denial_reason(self, request_id: str) -> str | None:
        return self.root.denial_reason((self.child_instance_id, request_id))

    async def authorize(
        self, tool_call: ToolCall, abort_signal: AbortSignal, *,
        persist_request: bool = True, execution_token: str | None = None,
        capability: ApprovalCapability, on_pending: Callable[[], None] | None = None,
        on_resolved: Callable[[], None] | None = None,
        force_ask: bool = False, check: Callable[[], bool] | None = None,
        warning: str | None = None,
    ) -> ApprovalDecision | None:
        del persist_request  # Delegated requests always use the child store.
        return await self.root.authorize_request(
            self.child_store, tool_call, capability, abort_signal,
            key=(self.child_instance_id, tool_call.id), rule_cwd=self.rule_cwd,
            target_cwd=lambda: os.fspath(self._effective_cwd(capability.tool, capability.arguments)),
            persist_request=True, execution_token=execution_token, on_pending=on_pending,
            on_resolved=on_resolved, label=f"{self.description}: {tool_call.name}",
            abort_or_winner=lambda: self._resolve_abort_or_winner(tool_call.id, capability=capability),
            abort_child=lambda: abort_signal.abort(), force_ask=force_ask, check=check, warning=warning,
        )

    async def _request_external_approval(
        self, operation: dict[str, Any], abort_signal: AbortSignal,
        publish: Callable[[str, ToolCall], None],
        owner: ChildRunTransitionOwner,
    ) -> ApprovalDecision | None:
        subject, remembered = external_operation_subject(operation)
        capability = ResolvedCapability(
            "external_operation", None, True, None if subject is None else "subject", subject,
            ApprovalBinding.NONE, None, operation,
        )
        # Decided exactly like zeta's own tools: a deny rule denies and an allow rule or allow
        # mode allows, with no prompt and no approval record; an ask rule still asks.
        decision = self.root.decide(capability)
        if decision is ApprovalDecision.DENY:
            return ApprovalDecision.DENY
        if decision is ApprovalDecision.ALLOW and offered_option_id(operation["options"], "allow_once"):
            return ApprovalDecision.ALLOW
        identity = owner.lifecycle_notice({"child_instance_id": self.child_instance_id})
        request_id = uuid.uuid4().hex
        shown = subject.commands[0] if isinstance(subject, BashApprovalBatch) else subject
        arguments = operation if shown is None else {"subject": shown, **operation}
        request = ApprovalRequest(
            request_id, ToolCall(request_id, "external_operation", arguments),
            label=f"{self.description}: {operation['title']}",
            child_instance_id=self.child_instance_id, capability_resolved=remembered is not None,
            harness=identity.get("harness"), subject=remembered,
        )

        async def settle_abort() -> ApprovalDecision | None:
            admitted = self._request_serve_abort(request_id)
            if admitted is not None:
                resolution = await admitted
            else:
                await self.child_store._to_thread_store(lambda: self.child_store.resolve_approval(
                    request_id, "abort", reason="child_cleanup",
                ))
                resolution = self.child_store.approval_resolution_now(request_id)
            return _approval_decision(resolution["decision"] if resolution is not None else None)

        started = False

        def pending() -> None:
            nonlocal started
            started = True
            publish("approval_start", request.tool_call)

        try:
            return await self.root._request_delegated_decision(
                self.child_store, request, abort_signal, settle_abort, pending,
            )
        finally:
            if started:
                publish("approval_end", request.tool_call)

    def abort(self, request_id: str) -> bool:
        self.root.discard_authorization((self.child_instance_id, request_id))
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
            self.root.discard_authorization((self.child_instance_id, request_id))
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
            return self.root.finish_approval((self.child_instance_id, request_id), capability, execution_token)
        self.root.discard_authorization((self.child_instance_id, request_id))
        return decision

    async def _resolve_abort_or_winner(
        self,
        request_id: str,
        *,
        capability: ApprovalCapability,
    ) -> ApprovalDecision | None:
        admitted = self._request_serve_abort(request_id)
        if admitted is None:
            return await self.abort_or_winner(
                request_id,
                capability=capability,
            )
        # the serve gate is cancel-safe: a cancelled child leaves the abort running
        resolution = await admitted
        return _approval_decision(resolution["decision"] if resolution is not None else None)

    async def cleanup(self) -> None:
        self.close_authorizations()
        cleanup = self.parent.cleanup_delegated(self.child_instance_id)
        if cleanup is not None:
            await cleanup


def _approval_decision(value: str | None) -> ApprovalDecision | None:
    if value == ApprovalDecision.ALLOW.value:
        return ApprovalDecision.ALLOW
    if value == ApprovalDecision.DENY.value:
        return ApprovalDecision.DENY
    return None


EXTERNAL_SUBJECT_LIMIT = 1000


def external_operation_subject(operation: Mapping[str, Any]) -> tuple[object, str | None]:
    """Return an ACP permission request's rule subject and the subject a grant may remember.

    An ``execute`` request is its command line (``rawInput.CommandLine``, else its title), split
    into simple commands like ``bash``: deny and ask rules match any command, allow rules must
    match every one, and only a single readable command can be remembered. Any other request is
    ``<kind>:<title>``, matched whole. A subject that is empty, longer than
    ``EXTERNAL_SUBJECT_LIMIT``, or not one printable line is ``None``: it is never rewritten, so
    a hidden tail or line can not match a rule written for the visible part.
    """
    tool_call = operation["tool_call"]
    kind = tool_call.get("kind") or "other"
    title = tool_call.get("title")
    raw = tool_call.get("rawInput")
    command = raw.get("CommandLine") if isinstance(raw, dict) else None
    if kind == "execute":
        subject = command if isinstance(command, str) and command.strip() else title
    else:
        subject = f"{kind}:{title}" if isinstance(title, str) else None
    if not isinstance(subject, str):
        return None, None
    subject = subject.strip()
    if not subject or len(subject) > EXTERNAL_SUBJECT_LIMIT or not subject.isprintable():
        return None, None
    if kind != "execute":
        return subject, subject
    _, commands, opaque = _bash_subjects(subject, restrictive=True)
    remembered = commands[0] if len(commands) == 1 and not opaque else None
    return BashApprovalBatch((subject,)), remembered


def offered_option_id(options: list[dict[str, object]], kind: str | None) -> str | None:
    """Return the one unambiguous offered ACP option ID of ``kind``; never infer another scope."""
    candidates = [option["optionId"] for option in options if option["kind"] == kind]
    if len(candidates) != 1 or not candidates[0] or sum(o["optionId"] == candidates[0] for o in options) != 1:
        return None
    return cast(str, candidates[0])

"""Durable tool approval decisions."""

from __future__ import annotations

import asyncio
import fnmatch
import os
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Protocol

from ...path_identity import same_physical_path
from ...protocol.types import (
    ASSISTANT_RESPONSE_SYNTHETIC,
    Message,
    MessageRole,
    ToolCall,
    ToolUseContent,
)
from ...runtime._async_close import task_is_cancelling
from ..store import ConversationStore
from ._bash import decide_bash_command
from ._path import (
    ApprovedCwdExecution,
    ApprovedExecution,
    ApprovedPathExecution,
    ApprovedPathsExecution,
    _bind_approved_cwd,
    _bind_approved_path,
    _canonical_path,
    _match_path_pattern,
    restrictive_search_overlap,
)
from ._poll import _poll_approval_resolution
from ._rule import ApprovalRule, exact_pattern, parse_approval_rule
from ._sessions_guard import (
    SESSIONS_PROTECTED,
    capability_mutates_sessions,
    guarded_root,
)
from ._values import (
    ApprovalDecision,
    ApprovalOrigin,
    PermissionSnapshot,
    SessionGrantChange,
    SessionGrantNotFound,
    _decision,
    _resolved_decision,
    _stricter_than_ask,
    canceled_result,
)

__all__ = [
    "ApprovalAbortPolicy",
    "ApprovalCapability",
    "ApprovalDecision",
    "ApprovalKey",
    "ApprovalOrigin",
    "ApprovalPolicy",
    "ApprovalRequest",
    "ApprovalRule",
    "ApprovedCwdExecution",
    "ApprovedExecution",
    "ApprovedPathExecution",
    "ApprovedPathsExecution",
    "Authorization",
    "BashApprovalBatch",
    "PermissionSnapshot",
    "SessionGrantChange",
    "SessionGrantNotFound",
    "canceled_result",
    "child_instance_in_subtree",
    "parse_approval_rule",
]

PRECEDENCE = ("deny", "ask", "allow", "default")
PENDING_APPROVAL_LIMIT = 64

def child_instance_in_subtree(candidate: str, root: str) -> bool:
    return candidate == root or candidate.startswith(f"{root}:")


ApprovalKey = str | tuple[str, str]
ApprovalCheck = Callable[[], bool]
_BINDING_UNAVAILABLE = "approval binding unavailable; submit a new tool request"


@dataclass(frozen=True, slots=True)
class Authorization:
    decision: ApprovalDecision
    execution: ApprovedExecution | None = None
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class ApprovalRequest:
    request_id: str
    tool_call: ToolCall
    label: str | None = None
    child_instance_id: str | None = None
    effective_cwd: str | None = None
    resolved_path: str | None = None
    action: str | None = None
    capability_resolved: bool = True
    harness: str | None = None
    subject: str | None = None
    warning: str | None = None  # Live-only, never included in audit_display().

    @property
    def key(self) -> str | tuple[str, str]:
        if self.child_instance_id is None:
            return self.request_id
        return self.child_instance_id, self.request_id

    def audit_display(self) -> dict[str, object]:
        """Return immutable presentation facts, never executable authority."""

        display: dict[str, object] = {}
        if self.effective_cwd is not None or self.resolved_path is not None:
            display.update(
                {
                    "effective_cwd": self.effective_cwd,
                    "resolved_path": self.resolved_path,
                }
            )
        return display

    def audit_facts(self) -> dict[str, object]:
        """Return registry-resolved authorization facts for durable audit."""

        return {"action": self.action}

    def audit_record(
        self,
    ) -> tuple[str, ToolCall, dict[str, object], dict[str, object]]:
        """Return the validated store input for this approval request."""

        return self.request_id, self.tool_call, self.audit_facts(), self.audit_display()

    def always_allow_rule(self) -> ApprovalRule:
        """Return the session grant offered for this request: its tool/action, or its exact subject."""

        if not self.capability_resolved:
            raise ValueError(f"cannot resolve persisted tool call: {self.tool_call.name}")
        pattern = None if self.subject is None else exact_pattern(self.subject)
        return ApprovalRule(self.tool_call.name, pattern, action=self.action)

@dataclass(frozen=True, slots=True)
class BashApprovalBatch:
    """Separate shell inputs that share one approval request."""

    commands: tuple[str | None, ...]


class ApprovalCapability(Protocol):
    """Resolved authorization facts supplied by the tool registry."""

    tool: str
    action: str | None
    subject_field: str | None
    subject_value: object
    binding: object
    arguments: Mapping[str, object]
    path_cwd: str | None


def _path_decision(paths: list[tuple[object, ApprovalDecision, str | None, bool]]) -> ApprovalDecision:
    decisions = {decision for _, decision, _, _ in paths}
    if ApprovalDecision.DENY in decisions or not decisions:
        return ApprovalDecision.DENY
    if ApprovalDecision.ASK in decisions:
        return ApprovalDecision.ASK
    return ApprovalDecision.ALLOW


class _AbortSignal(Protocol):
    def is_set(self) -> bool: ...

    async def wait(self) -> None: ...



class ApprovalAbortPolicy(Protocol):
    """Interface shared by top-level and delegated approval policies."""

    async def prepare_rules(self, resolver: Callable[[ApprovalRule], Awaitable[ApprovalRule]]) -> None: ...

    def consume_execution_binding(self, execution_token: str) -> ApprovedExecution | None: ...

    def cleanup_execution_binding(self, execution_token: str) -> None: ...

    def abort(self, request_id: str) -> bool: ...

    async def abort_or_winner(
        self,
        request_id: str,
        *,
        execution_token: str | None = None,
        capability: ApprovalCapability,
    ) -> ApprovalDecision | None: ...


class _ServeApprovalControl(Protocol):
    def request_approval_abort_gate(
        self,
        request_id: str,
        *,
        child_instance_id: str | None = None,
        reason: str = "turn_canceled",
    ) -> Awaitable[dict[str, str] | None]: ...

    def register_delegated(
        self,
        request: ApprovalRequest,
        store: ConversationStore,
        child_instance_id: str,
    ) -> None: ...

    def cleanup_delegated(
        self, child_instance_id: str
    ) -> Awaitable[object] | None: ...

    def request_rule_allow(self, request_id: str) -> Awaitable[dict[str, str] | None]: ...


class ApprovalPolicy(ApprovalAbortPolicy):
    """Choose, persist, and resolve decisions for tool calls."""

    def __init__(
        self,
        *,
        always_allow: Iterable[str | ApprovalRule] = (),
        always_deny: Iterable[str | ApprovalRule] = (),
        always_ask: Iterable[str | ApprovalRule] = (),
        default: ApprovalDecision | str = ApprovalDecision.ASK,
        persistent_grants_allowed: bool = True,
        store: ConversationStore | None = None,
        sessions_dir: str | os.PathLike[str] | None = None,
    ) -> None:
        # The running process's own session tree; agent tool calls never mutate it.
        self._sessions_dir = None if sessions_dir is None else guarded_root(sessions_dir)
        self._rule_resolver: Callable[[str | ApprovalRule], ApprovalRule] | None = None
        self._rule_sources: dict[str, tuple[str | ApprovalRule, ...]] = {}
        self._notices: list[str] = []
        self._session_allow: frozenset[ApprovalRule] = frozenset()
        self.persistent_grants_allowed = persistent_grants_allowed
        self.always_allow = always_allow
        self.always_deny = always_deny
        self.always_ask = always_ask
        self.default = _decision(default)
        # Set when no user can answer (headless): an ask settles as deny.
        self.asks_deny = False
        self._store = store
        self._delegated: dict[
            tuple[str, str], tuple[ApprovalRequest, ConversationStore]
        ] = {}
        self._delegated_resolutions: dict[tuple[str, str], dict[str, str]] = {}
        self._ephemeral: dict[str, tuple[ApprovalRequest, str | None]] = {}
        self._label_resolver: Callable[[ToolCall], Awaitable[str | None]] | None = None
        self._capability_resolver: Callable[[ToolCall], ApprovalCapability] | None = None
        self._serve_control: _ServeApprovalControl | None = None
        self._approval_slots = asyncio.Semaphore(PENDING_APPROVAL_LIMIT)
        self._pending: dict[ApprovalKey, tuple[ToolCall, asyncio.Future[Authorization]]] = {}
        self._authorizing: dict[ApprovalKey, ToolCall] = {}
        self._live_warnings: dict[str, tuple[ToolCall, str]] = {}
        self._execution: dict[str, ApprovedExecution] = {}
        self._denial_reasons: dict[ApprovalKey, str] = {}
        self.capture_recorder = None
    def bind_store(self, store: ConversationStore) -> None:
        self._store = store

    def consume_execution_binding(self, execution_token: str) -> ApprovedExecution | None:
        return self._execution.pop(execution_token, None)

    def cleanup_execution_binding(self, execution_token: str) -> None:
        self._execution.pop(execution_token, None)

    def denial_reason(self, request_id: ApprovalKey) -> str | None:
        return self._denial_reasons.pop(request_id, None)

    def discard_authorization(self, key: ApprovalKey) -> None:
        entry = self._pending.pop(key, None)
        if entry is not None:
            entry[1].cancel()
        self._denial_reasons.pop(key, None)

    def close_authorizations(self, child: str | None = None) -> None:
        for key in self._pending.keys() | self._denial_reasons.keys():
            if (isinstance(key, str) if child is None else
                isinstance(key, tuple) and child_instance_in_subtree(key[0], child)):
                self.discard_authorization(key)

    def bind_serve_control(self, control: _ServeApprovalControl) -> None:
        """Permanently route this serve policy's delegated lifetime to control."""
        if self._serve_control is not None and self._serve_control is not control:
            raise RuntimeError("approval policy is already bound to serve control")
        self._serve_control = control

    def _request_serve_abort(
        self,
        request_id: str,
        *,
        child_instance_id: str | None = None,
        reason: str = "turn_canceled",
    ) -> Awaitable[dict[str, str] | None] | None:
        if self._serve_control is None:
            return None
        return self._serve_control.request_approval_abort_gate(
            request_id,
            child_instance_id=child_instance_id,
            reason=reason,
        )

    @property
    def store(self) -> ConversationStore:
        """Return the exact foreground target store for serve capture."""
        return self._require_store()

    def request_from_store(
        self, request_id: str, tool_call: ToolCall, *, label: str | None = None
    ) -> ApprovalRequest:
        """Resolve trusted display facts on the loop after a strict store read."""
        action = None
        resolved = self._capability_resolver is None
        if self._capability_resolver is not None:
            try:
                action = self._capability_resolver(tool_call).action
                resolved = True
            except (KeyError, TypeError, ValueError):
                resolved = False
        request = self._bound_request(
            request_id, tool_call, label=label, action=action, capability_resolved=resolved,
        )
        live = self._live_warnings.get(request_id)
        return replace(request, warning=live[1]) if live is not None and live[0] == tool_call else request

    def bind_label_resolver(
        self, resolver: Callable[[ToolCall], Awaitable[str | None]]
    ) -> None:
        self._label_resolver = resolver

    async def display_label(self, tool_call: ToolCall) -> str | None:
        """Name the call's target for display; derived from the call, never stored."""
        return None if self._label_resolver is None else await self._label_resolver(tool_call)

    def bind_capability_resolver(
        self, resolver: Callable[[ToolCall], ApprovalCapability]
    ) -> None:
        """Use registry resolution when durable calls become approval requests."""

        self._capability_resolver = resolver

    def remember_allow(self, request: ApprovalRequest) -> ApprovalRule:
        """Remember and return a tool/action grant for this running session."""

        if not self.persistent_grants_allowed:
            raise ValueError("persistent approval grants are disabled")
        rule = request.always_allow_rule()
        if self._rule_resolver is not None:
            rule = self._rule_resolver(rule)
        self._session_allow = self._session_allow | {rule}
        return rule

    @property
    def session_allow(self) -> frozenset[ApprovalRule]:
        """Currently accepted allow rules added by a session approval."""

        return self._session_allow

    def revoke_session_allow(self, rule: ApprovalRule) -> bool:
        """Remove one session grant without changing configured rules or decisions."""

        if rule not in self._session_allow:
            return False
        self._session_allow = self._session_allow - {rule}
        return True

    def clear_session_allow(self) -> frozenset[ApprovalRule]:
        """Remove and return all session grants, preserving configured rules."""

        removed = self._session_allow
        self._session_allow = frozenset()
        return removed

    # The three rule sets accept rule text or parsed rules and always hold
    # parsed rules, so ``policy.always_ask = frozenset()`` keeps neutralising
    # every ask rule, bare or argument-scoped (headless relies on this).

    def _set_rules(
        self, tier: str, rules: Iterable[str | ApprovalRule]
    ) -> None:
        source = tuple(rules)
        resolved = self._resolve_rules(source)
        self._rule_sources[tier] = source
        setattr(self, f"_{tier}", resolved)

    def _resolve_rules(
        self, source: Iterable[str | ApprovalRule]
    ) -> frozenset[ApprovalRule]:
        source = tuple(source)
        parsed = tuple(
            item if isinstance(item, ApprovalRule) else parse_approval_rule(item)
            for item in source
        )
        resolved: set[ApprovalRule] = set()
        for item, rule in zip(source, parsed, strict=True):
            try:
                if self._rule_resolver is not None:
                    rule = self._rule_resolver(rule)
            except ValueError as exc:
                notice = f"approval · dropped rule {item!r}: {exc}"
                if notice not in self._notices:
                    self._notices.append(notice)
                continue
            resolved.add(rule)
        return frozenset(resolved)

    async def prepare_rules(
        self, resolver: Callable[[ApprovalRule], Awaitable[ApprovalRule]]
    ) -> None:
        """Refresh configured and session rules using off-loop canonicalization."""

        for tier in ("always_deny", "always_ask", "always_allow"):
            source = self._rule_sources.get(tier, ())
            parsed = tuple(
                item if isinstance(item, ApprovalRule) else parse_approval_rule(item)
                for item in source
            )
            resolved: set[ApprovalRule] = set()
            for item, rule in zip(source, parsed, strict=True):
                try:
                    resolved.add(await resolver(rule))
                except ValueError as exc:
                    notice = f"approval · dropped rule {item!r}: {exc}"
                    if notice not in self._notices:
                        self._notices.append(notice)
            setattr(self, f"_{tier}", frozenset(resolved))
        self._session_allow = frozenset(
            [await resolver(rule) for rule in self._session_allow]
        )

    def bind_rule_resolver(
        self, resolver: Callable[[str | ApprovalRule], ApprovalRule]
    ) -> None:
        """Resolve every configured and persisted rule through one registry seam."""

        self._rule_resolver = resolver
        for tier in ("always_deny", "always_ask", "always_allow"):
            self._set_rules(tier, self._rule_sources.get(tier, ()))
        self._session_allow = self._resolve_rules(self._session_allow)

    @property
    def always_allow(self) -> frozenset[ApprovalRule]:
        """Effective allow rules from configuration and session grants."""

        return self._always_allow | self._session_allow

    @always_allow.setter
    def always_allow(self, rules: Iterable[str | ApprovalRule]) -> None:
        """Replace the complete allow set, discarding previous session grants."""

        self._set_rules("always_allow", rules)
        self._session_allow = frozenset()

    @property
    def always_deny(self) -> frozenset[ApprovalRule]:
        return self._always_deny

    @always_deny.setter
    def always_deny(self, rules: Iterable[str | ApprovalRule]) -> None:
        self._set_rules("always_deny", rules)

    @property
    def always_ask(self) -> frozenset[ApprovalRule]:
        return self._always_ask

    @always_ask.setter
    def always_ask(self, rules: Iterable[str | ApprovalRule]) -> None:
        self._set_rules("always_ask", rules)

    @property
    def notices(self) -> tuple[str, ...]:
        """Loud configuration notices for rejected rules."""

        return tuple(self._notices)
    def _observed_decision(self, trigger, value, call_id=None, *, binding='none', scoped=False):
        from ._facts import approval_fact
        return approval_fact(self, trigger, value, call_id, binding=binding, scoped=scoped)

    def decide(self, capability: ApprovalCapability) -> ApprovalDecision:
        """Match one registry-resolved capability against parsed rules."""

        if self._mutates_sessions(capability):
            return self._observed_decision("sessions_protected", ApprovalDecision.DENY, binding=str(capability.binding))
        if capability.tool == "bash" or isinstance(capability.subject_value, BashApprovalBatch):
            decision, _ = self._decide_bash(capability)
            return decision
        if str(capability.binding) == "path":
            cwd = capability.path_cwd
            decisions = self._decide_paths(
                capability, rule_cwd=cwd, target_cwd=cwd, preserve_raw_restrictions=True
            )
            return _path_decision(decisions)
        return self._decide_rule(capability)

    def _decide_rule(self, capability: ApprovalCapability) -> ApprovalDecision:
        binding = str(capability.binding)
        for rules, trigger, value in (
            (self._always_deny, "deny_rule", ApprovalDecision.DENY),
            (self._always_ask, "ask_rule", ApprovalDecision.ASK),
            (self._always_allow, "allow_rule", ApprovalDecision.ALLOW),
            (self._session_allow, "session_grant", ApprovalDecision.ALLOW),
        ):
            if rule := self._matching_rule(rules, capability, unreadable=value is not ApprovalDecision.ALLOW):
                return self._observed_decision(trigger, value, binding=binding, scoped=rule.pattern is not None)
        return self._observed_decision("default_policy", self.default, binding=binding)

    def search_root_refused(self, target: str, recursive: bool, rule_cwd: str) -> bool:
        """Refuse scopes that could disclose a separately restricted path."""
        for rule in self._always_deny | self._always_ask:
            if rule.tool not in {"search", "read"} or rule.action is not None:
                continue
            if rule.pattern is None:
                # Search's own tool-wide rules are handled by the approval gate.
                if rule.tool == "read":
                    return True
                continue
            if recursive and restrictive_search_overlap(rule.pattern, target, rule_cwd):
                # A restriction matching exactly the root is handled by search's
                # own gate; it does not cover descendants unless it is a glob.
                if (rule.tool == "search" and not any(c in rule.pattern for c in "*?[")
                        and _match_path_pattern(rule.pattern, target, rule_cwd, None, True) is True):
                    continue
                return True
            if not recursive and rule.tool == "read" and _match_path_pattern(
                rule.pattern, target, rule_cwd, None, True,
            ) is not False:
                return True
        return False

    async def explicit_deny(
        self, capability: ApprovalCapability, *,
        delegated_cwd: tuple[str, Callable[[], str]] | None = None,
    ) -> Authorization | None:
        """Return the deny that holds even for calls that skip approval."""
        if self._sessions_dir is not None and await asyncio.to_thread(
            lambda: self._mutates_sessions(
                capability, None if delegated_cwd is None else delegated_cwd[1]()
            )
        ):
            return Authorization(self._observed_decision("sessions_protected", ApprovalDecision.DENY, binding=str(capability.binding)), reason=SESSIONS_PROTECTED)
        denied = await self._matches_deny_rule(capability, delegated_cwd)
        return Authorization(ApprovalDecision.DENY) if denied else None
    async def _matches_deny_rule(
        self, capability: ApprovalCapability,
        delegated_cwd: tuple[str, Callable[[], str]] | None,
    ) -> bool:
        if not self._always_deny:
            return False
        if capability.tool == "bash":
            decision, _ = await asyncio.to_thread(self._decide_bash, capability, deny_only=True)
            return decision is ApprovalDecision.DENY
        if str(capability.binding) == "path":
            def match_path() -> bool:
                rule_cwd, target_cwd = (
                    (capability.path_cwd, capability.path_cwd) if delegated_cwd is None
                    else (delegated_cwd[0], delegated_cwd[1]())
                )
                decisions = self._decide_paths(
                    capability, rule_cwd=rule_cwd, target_cwd=target_cwd,
                    preserve_raw_restrictions=delegated_cwd is None, deny_only=True,
                )
                return _path_decision(decisions) is ApprovalDecision.DENY

            return await asyncio.to_thread(match_path)
        return self._matching_rule(self._always_deny, capability, unreadable=True) is not None
    def _evaluate_capability(
        self,
        capability: ApprovalCapability,
        rule_cwd: str | None,
        target_cwd: str | None,
        delegated: bool,
        *, force_ask: bool = False,
    ) -> Authorization:
        kind = str(capability.binding)
        if self._mutates_sessions(capability, target_cwd if delegated else None):
            return Authorization(self._observed_decision("sessions_protected", ApprovalDecision.DENY, binding=kind),
                                 reason=SESSIONS_PROTECTED)
        if kind == "path":
            paths = self._decide_paths(
                capability, rule_cwd=rule_cwd, target_cwd=target_cwd,
                preserve_raw_restrictions=not delegated,
            )
            decision = _path_decision(paths)
            if force_ask and decision is ApprovalDecision.ALLOW:
                decision = ApprovalDecision.ASK
            if decision is ApprovalDecision.ASK or (
                decision is ApprovalDecision.ALLOW and (
                    capability.tool == "search" or any(scoped for _, _, _, scoped in paths)
                )
            ):
                bindings = []
                for raw, _, target, _ in paths:
                    binding = (_bind_approved_path(target, pin_target=True) if capability.tool == "search"
                               else _bind_approved_path(target)) if target is not None else None
                    if binding is None or not isinstance(raw, str):
                        return Authorization(ApprovalDecision.DENY, reason="path cannot be resolved")
                    bindings.append((raw, binding))
                execution = (ApprovedPathsExecution(tuple(bindings))
                             if isinstance(capability.subject_value, tuple) else bindings[0][1])
                return Authorization(decision, execution)
            return Authorization(decision)
        elif kind == "cwd" and delegated:
            same_cwd = (rule_cwd is not None and target_cwd is not None
                        and same_physical_path(rule_cwd, target_cwd))
            if capability.tool == "bash":
                decision, scoped = self._decide_bash(capability, allow_scoped=same_cwd)
            elif rule := self._matching_rule(self._always_deny, capability, unreadable=True):
                return Authorization(self._observed_decision("deny_rule", ApprovalDecision.DENY, binding=kind,
                                                             scoped=rule.pattern is not None))
            elif rule := self._matching_rule(self._always_ask, capability, unreadable=True):
                decision = self._observed_decision("ask_rule", ApprovalDecision.ASK, binding=kind,
                                                   scoped=rule.pattern is not None)
                scoped = False
            else:
                matching = [
                    rule for rule in self.always_allow
                    if (rule.pattern is None or same_cwd)
                    and self._matching_rule(frozenset({rule}), capability, unreadable=False)
                ]
                decision = ApprovalDecision.ALLOW if matching else self.default
                scoped = bool(matching) and all(rule.pattern is not None for rule in matching)
                trigger = ("default_policy" if not matching else "allow_rule"
                           if any(rule in self._always_allow for rule in matching) else "session_grant")
                self._observed_decision(trigger, decision, binding=kind, scoped=scoped)
            target = os.path.realpath(target_cwd) if target_cwd is not None else None
            bind = _bind_approved_cwd
        else:
            decision = self.decide(capability)
            return Authorization(ApprovalDecision.ASK if force_ask and decision is ApprovalDecision.ALLOW else decision)
        if force_ask and decision is ApprovalDecision.ALLOW:
            decision = ApprovalDecision.ASK
        if decision is ApprovalDecision.ASK or scoped:
            binding = bind(target) if target is not None else None
            if binding is None:
                # Even if a scoped allow were sent to the user, it could not
                # approve this object: there is no stable target to display.
                reason = "path cannot be resolved" if kind == "path" else "cwd cannot be resolved"
                return Authorization(ApprovalDecision.DENY, reason=reason)
            return Authorization(decision, binding)
        return Authorization(decision)
    async def authorize_capability(
        self,
        tool_call: ToolCall,
        capability: ApprovalCapability,
        *,
        request_key: ApprovalKey,
        rule_cwd: str | None,
        target_cwd: Callable[[], str | None],
        force_ask: bool = False,
    ) -> Authorization:
        """Evaluate and capture in one worker; publish only on the event loop."""
        prior = self._pending.get(request_key)
        if prior is not None:
            if prior[0] != tool_call:
                raise ValueError(f"approval request tool call mismatch: {tool_call.id}")
            return await asyncio.shield(prior[1])
        call = deepcopy(tool_call)
        ready = asyncio.get_running_loop().create_future()
        self._pending[request_key] = (call, ready)
        try:
            authorization = await self._evaluate_now(
                capability, request_key=request_key, rule_cwd=rule_cwd, target_cwd=target_cwd, force_ask=force_ask,
            )
            if ready.cancelled() or call != tool_call:
                raise ValueError(f"approval request changed or was canceled: {tool_call.id}")
            ready.set_result(authorization)
            return authorization
        except BaseException:
            if not ready.cancelled():
                self.discard_authorization(request_key)
            raise

    async def _evaluate_now(
        self, capability: ApprovalCapability, *, request_key: ApprovalKey,
        rule_cwd: str | None, target_cwd: Callable[[], str | None],
        force_ask: bool = False,
    ) -> Authorization:
        def evaluate() -> Authorization:
            return self._evaluate_capability(
                capability, rule_cwd, target_cwd(), isinstance(request_key, tuple), force_ask=force_ask
            )

        return (
            evaluate() if str(capability.binding) == "none"
            else await asyncio.to_thread(evaluate)
        )

    def _mutates_sessions(self, capability: ApprovalCapability, cwd: str | None = None) -> bool:
        return self._sessions_dir is not None and capability_mutates_sessions(
            capability, cwd, self._sessions_dir
        )

    def _retained(self, key: ApprovalKey) -> Authorization | None:
        entry = self._pending.get(key)
        if entry is None or not entry[1].done() or entry[1].cancelled():
            return None
        return entry[1].result()

    def _decide_bash(
        self, capability: ApprovalCapability, *, allow_scoped: bool = True, deny_only: bool = False
    ) -> tuple[ApprovalDecision, bool]:
        """Decide once for both callers; report whether the allow needs cwd binding."""

        fallback = ApprovalDecision.ASK if deny_only else self.default
        binding = str(capability.binding)
        deny, ask, allow = (
            {
                rule.pattern
                for rule in rules
                if rule.tool == capability.tool
                and (rule.action is None or rule.action == capability.action)
            }
            for rules in (
                self._always_deny,
                () if deny_only else self._always_ask,
                () if deny_only else self.always_allow,
            )
        )
        value = capability.subject_value
        if isinstance(value, BashApprovalBatch):
            decision, scoped = ApprovalDecision.ALLOW, False
            for command in value.commands:
                span_decision, span_scoped = decide_bash_command(
                    self, command or None, deny, ask, allow, allow_scoped=allow_scoped, fallback=fallback, binding=binding, deny_only=deny_only,
                )
                if span_decision is ApprovalDecision.DENY:
                    return ApprovalDecision.DENY, False
                if span_decision is ApprovalDecision.ASK:
                    decision = ApprovalDecision.ASK
                scoped |= span_scoped
            return decision, scoped
        # Legacy cmd alone has no canonical approval subject.
        command = value if isinstance(value, str) and value else None
        return decide_bash_command(
            self, command, deny, ask, allow, allow_scoped=allow_scoped, fallback=fallback, binding=binding, deny_only=deny_only,
        )

    def _decide_paths(self, capability: ApprovalCapability, **kwargs):
        value = capability.subject_value
        values = value if isinstance(value, tuple) else (value,)
        return [(raw, *self._decide_path(capability, raw, **kwargs)) for raw in values]

    def _decide_path(
        self,
        capability: ApprovalCapability,
        value: object,
        *,
        rule_cwd: str | None,
        target_cwd: str | None,
        preserve_raw_restrictions: bool = False,
        deny_only: bool = False,
    ) -> tuple[ApprovalDecision, str | None, bool]:
        """Keep the canonical target for both scoped and manual approval."""

        try:
            target = _canonical_path(value, target_cwd) if isinstance(value, str) else None
        except (OSError, ValueError, RecursionError):
            target = None
        tiers = (
            (self._always_deny, ApprovalDecision.DENY),
            (self._always_ask, ApprovalDecision.ASK),
            (self.always_allow, ApprovalDecision.ALLOW),
        )
        fallback = ApprovalDecision.ASK if deny_only else self.default

        for rules, decision in tiers[:1] if deny_only else tiers:
            result = self._match_path_tier(
                rules,
                capability,
                decision,
                target=target,
                rule_cwd=rule_cwd,
                raw=value if preserve_raw_restrictions and isinstance(value, str) else None,
            )
            if result is not None:
                if result[0] is None:
                    # An unresolvable rule could have matched; never answer looser than default.
                    return self._observed_decision("policy_refused", _stricter_than_ask(fallback), binding='path'), target, False
                trigger = {ApprovalDecision.DENY: "deny_rule", ApprovalDecision.ASK: "ask_rule",
                           ApprovalDecision.ALLOW: "allow_rule"}[decision]
                matched = result[2]
                assert matched is not None
                if decision is ApprovalDecision.ALLOW and matched in self._session_allow and matched not in self._always_allow:
                    trigger = "session_grant"
                self._observed_decision(trigger, result[0], binding='path', scoped=matched.pattern is not None)
                return result[0], target, result[1]
        value = fallback if target is not None else _stricter_than_ask(fallback)
        return (value if deny_only else self._observed_decision("default_policy", value, binding='path')), target, False

    @staticmethod
    def _match_path_tier(
        rules: frozenset[ApprovalRule],
        capability: ApprovalCapability,
        decision: ApprovalDecision,
        *,
        target: str | None,
        rule_cwd: str | None,
        raw: str | None,
    ) -> tuple[ApprovalDecision | None, bool, ApprovalRule | None] | None:
        """Return the tier's decision, execution scope, and precisely matched rule."""
        restrictive = decision is not ApprovalDecision.ALLOW
        unsafe = False
        for rule in sorted(rules, key=lambda candidate: candidate.pattern is not None):
            if rule.tool != capability.tool or (
                rule.action is not None and rule.action != capability.action
            ):
                continue
            if rule.pattern is None:
                return (decision if restrictive or target is not None else ApprovalDecision.ASK), False, rule
            matches = _match_path_pattern(rule.pattern, target, rule_cwd, raw, restrictive)
            if matches is None:
                unsafe = True
            elif matches:
                return decision, not restrictive, rule
        return (None, False, None) if unsafe else None

    @staticmethod
    def _matching_rule(
        rules: frozenset[ApprovalRule],
        capability: ApprovalCapability,
        *,
        unreadable: bool,
    ) -> ApprovalRule | None:
        """Return the rule that matched resolved authorization facts."""
        value = capability.subject_value
        for rule in rules:
            if rule.tool != capability.tool or (
                rule.action is not None and rule.action != capability.action
            ):
                continue
            if rule.pattern is None:
                return rule
            if isinstance(value, str):
                if fnmatch.fnmatchcase(value, rule.pattern):
                    return rule
            elif unreadable:
                return rule
        return None

    async def pending_requests(self) -> list[ApprovalRequest]:
        """Return strict pending state for decisions and server actions."""
        return await self._collect_pending_requests()

    @staticmethod
    async def _pending_for_store(
        store: ConversationStore,
    ) -> dict[str, ToolCall]:
        pending: dict[str, ToolCall] = {}
        after_seq = 0
        while True:
            page = await store.pending_approval_page(after_seq)
            pending.update(
                {
                    request_id: ToolCall.from_dict(dict(tool_call))
                    for request_id, tool_call in page.items
                }
            )
            if page.next_seq is None:
                return pending
            after_seq = page.next_seq

    def pending_requests_for_display_now(self) -> list[ApprovalRequest]:
        """Synchronous resident snapshot of pending approvals for display.

        A resumed session's durable approvals are not announced by the policy
        change hook, and the first off-loop refresh has not run yet. This reads
        the resident branch with no off-loop yield (like approval_state_now), so
        the card shows at once; the async refresh reconciles.
        """
        requests: list[ApprovalRequest] = []
        store = self._store
        if store is not None:
            after_seq = 0
            while True:
                page = store.pending_approval_page_now(after_seq)
                requests.extend(
                    self.request_from_store(request_id, ToolCall.from_dict(dict(tool_call)))
                    for request_id, tool_call in page.items
                )
                if page.next_seq is None:
                    break
                after_seq = page.next_seq
        for (_child_id, request_id), (
            request,
            delegated_store,
        ) in list(self._delegated.items()):
            state = delegated_store.approval_state_now(request_id)
            if state is not None and state[1] is None:
                requests.append(request)
        requests.extend(
            request
            for request, decision in self._ephemeral.values()
            if decision is None
        )
        return requests

    async def _collect_pending_requests(self) -> list[ApprovalRequest]:
        store = self._require_store()
        requests: list[ApprovalRequest] = []
        for request_id, tool_call in (await self._pending_for_store(store)).items():
            requests.append(self.request_from_store(request_id, tool_call))
        delegated_pending: dict[ConversationStore, dict[str, ToolCall]] = {}
        for (child_id, request_id), (request, delegated_store) in list(
            self._delegated.items()
        ):
            if delegated_store not in delegated_pending:
                delegated_pending[delegated_store] = await self._pending_for_store(
                    delegated_store
                )
            pending = delegated_pending[delegated_store]
            if request_id not in pending:
                resolution = await delegated_store.approval_resolution(request_id)
                if resolution is not None:
                    self._delegated_resolutions[(child_id, request_id)] = resolution
                self._delegated.pop((child_id, request_id), None)
            else:
                requests.append(request)
        requests.extend(
            request
            for request, decision in self._ephemeral.values()
            if decision is None
        )
        return requests

    def register_delegated(
        self,
        request: ApprovalRequest,
        store: ConversationStore,
        *,
        child_instance_id: str | None = None,
    ) -> None:
        """Expose a child request without writing it into this store."""

        child_id = child_instance_id or request.child_instance_id or store.session_id
        if self._serve_control is not None:
            self._serve_control.register_delegated(request, store, child_id)
            return
        key = (child_id, request.request_id)
        if key in self._delegated:
            return
        self._delegated_resolutions.pop(key, None)
        self._delegated[key] = (replace(request, child_instance_id=child_id), store)

    def cleanup_delegated(self, child_instance_id: str) -> Awaitable[object] | None:
        """Resolve and remove all delegated requests owned by one child."""

        self.close_authorizations(child_instance_id)
        if self._serve_control is not None:
            return self._serve_control.cleanup_delegated(child_instance_id)
        for key, (request, store) in list(self._delegated.items()):
            if not child_instance_in_subtree(key[0], child_instance_id):
                continue
            try:
                store.resolve_approval(request.request_id, ApprovalDecision.DENY.value)
            except ValueError:
                pass
            finally:
                # Same-instance read-after-own-write: resolve_approval just wrote
                # on this thread, so the resident *_now seam has the resolution.
                resolution = store.approval_resolution_now(request.request_id)
                if resolution is not None:
                    self._delegated_resolutions[key] = resolution
                self._delegated.pop(key, None)
        return None

    def approve(
        self,
        request_id: str | tuple[str, str],
        *,
        child_instance_id: str | None = None,
    ) -> bool:
        return self.resolve(
            request_id,
            ApprovalDecision.ALLOW,
            child_instance_id=child_instance_id,
        )

    def deny(
        self,
        request_id: str | tuple[str, str],
        *,
        child_instance_id: str | None = None,
    ) -> bool:
        return self.resolve(
            request_id,
            ApprovalDecision.DENY,
            child_instance_id=child_instance_id,
        )

    def abort(
        self,
        request_id: str | tuple[str, str],
        *,
        child_instance_id: str | None = None,
        reason: str = "turn_canceled",
    ) -> bool:
        delegated = self._delegated_entry(request_id, child_instance_id)
        if delegated is not None:
            return delegated[1].resolve_approval(
                delegated[0].request_id, "abort", reason=reason
            )
        if isinstance(request_id, tuple):
            return False
        ephemeral = self._ephemeral.get(request_id)
        if ephemeral is not None:
            self._ephemeral[request_id] = (ephemeral[0], "abort")
            return True
        store = self._require_store()
        resolved = store.resolve_approval(request_id, "abort", reason=reason)
        if resolved or store.approval_state_now(request_id) is None:
            self.discard_authorization(request_id)
        return resolved

    async def abort_or_winner(
        self,
        request_id: str,
        *,
        execution_token: str | None = None,
        capability: ApprovalCapability,
    ) -> ApprovalDecision | None:
        if execution_token is None:
            return self._abort_or_winner(request_id)
        return self._abort_or_winner(
            request_id, finish_allow=lambda: self.finish_approval(request_id, capability, execution_token),
        )

    def _abort_or_winner(
        self, request_id: str, *, finish_allow: Callable[[], ApprovalDecision] | None = None,
    ) -> ApprovalDecision | None:
        if self._request_serve_abort(request_id) is not None:
            self.discard_authorization(request_id)
            return None
        delegated = self._delegated_entry(request_id, None)
        if delegated is not None:
            delegated[1].resolve_approval(delegated[0].request_id, "abort")
            # Sync resident read: this handler runs inside tool cancellation, so
            # it must not await. resolve_approval wrote on this thread, so the
            # memoized `*_now` seam already reflects the winning decision.
            state = delegated[1].approval_state_now(delegated[0].request_id)
            return _resolved_decision(state[1] if state is not None else None)
        ephemeral = self._ephemeral.get(request_id)
        if ephemeral is not None:
            decision = _resolved_decision(ephemeral[1])
            if ephemeral[1] is None:
                self._ephemeral[request_id] = (ephemeral[0], "abort")
        else:
            store = self._require_store()
            store.resolve_approval(request_id, "abort")
            state = store.approval_state_now(request_id)
            decision = _resolved_decision(state[1] if state is not None else None)
        if decision is ApprovalDecision.ALLOW:
            return finish_allow() if finish_allow is not None else decision
        self.discard_authorization(request_id)
        return decision

    async def durable_resolution(
        self,
        request_id: str | tuple[str, str],
        *,
        child_instance_id: str | None = None,
    ) -> dict[str, str] | None:
        key = (
            request_id
            if isinstance(request_id, tuple)
            else (child_instance_id, request_id)
            if child_instance_id is not None
            else None
        )
        if key is not None and key in self._delegated_resolutions:
            return dict(self._delegated_resolutions[key])
        delegated = self._delegated_entry(request_id, child_instance_id)
        store = delegated[1] if delegated is not None else self._store
        raw_id = delegated[0].request_id if delegated is not None else request_id
        if store is None or isinstance(raw_id, tuple):
            return None
        state = await store.approval_state(raw_id)
        if state is None or state[1] is None:
            return None
        if state[1] != "abort":
            return {"request_id": raw_id, "decision": state[1]}
        return await store.approval_resolution(raw_id)

    async def abort_open_requests(self, reason: str = "turn_canceled") -> list[ToolCall]:
        """Close this session's durable requests that are still open.

        Called as a turn starts: only one turn runs at a time, so an open
        request belongs to a turn that ended without an answer (the process
        died). Serve settles it through its approval lifecycle, which publishes
        ``approval_end``. Returns the calls that this abort closed.
        """
        store = self._store
        if store is None:
            return []
        closed: list[ToolCall] = []
        after_seq = 0
        while True:
            # Resident read: no thread hop on the common path with nothing open.
            page = store.pending_approval_page_now(after_seq)
            for request_id, tool_call in page.items:
                gate = self._request_serve_abort(request_id, reason=reason)
                if gate is not None:
                    await gate
                else:
                    await store.resolve_approval_async(request_id, "abort", reason=reason)
                state = store.approval_state_now(request_id)
                if state is not None and state[1] == "abort":
                    self.discard_authorization(request_id)
                    closed.append(ToolCall.from_dict(dict(tool_call)))
            if page.next_seq is None:
                return closed
            after_seq = page.next_seq

    async def durable_decision(
        self,
        request_id: str | tuple[str, str],
        *,
        child_instance_id: str | None = None,
    ) -> str | None:
        resolution = await self.durable_resolution(
            request_id, child_instance_id=child_instance_id
        )
        return None if resolution is None else resolution["decision"]

    def resolve(
        self,
        request_id: str | tuple[str, str],
        decision: ApprovalDecision | str,
        *,
        child_instance_id: str | None = None,
    ) -> bool:
        resolved = _decision(decision)
        if resolved is ApprovalDecision.ASK:
            raise ValueError("approval resolution must allow or deny")
        delegated = self._delegated_entry(request_id, child_instance_id)
        if delegated is not None:
            return delegated[1].resolve_approval(
                delegated[0].request_id, resolved.value
            )
        if isinstance(request_id, tuple):
            return False
        ephemeral = self._ephemeral.get(request_id)
        if ephemeral is not None:
            self._ephemeral[request_id] = (ephemeral[0], resolved.value)
            return True
        store = self._require_store()
        return store.resolve_approval(request_id, resolved.value)

    def _delegated_entry(
        self,
        request_id: str | tuple[str, str],
        child_instance_id: str | None,
    ) -> tuple[ApprovalRequest, ConversationStore] | None:
        if isinstance(request_id, tuple):
            return self._delegated.get(request_id)
        if child_instance_id is not None:
            return self._delegated.get((child_instance_id, request_id))
        # A bare id names the foreground store when it owns one; otherwise it may
        # name a unique delegated request (resident sync read, like main's
        # approval_states() check, no off-loop yield).
        if request_id in self._ephemeral:
            return None
        if self._store is not None and self._store.approval_state_now(request_id) is not None:
            return None
        matches = [
            delegated
            for (_child_id, delegated_id), delegated in self._delegated.items()
            if delegated_id == request_id
        ]
        return matches[0] if len(matches) == 1 else None

    async def prepare(
        self, tool_call: ToolCall, *, capability: ApprovalCapability,
    ) -> ApprovalRequest | None:
        cwd = capability.path_cwd
        return await self.prepare_request(
            self._require_store(), tool_call, capability, key=tool_call.id,
            rule_cwd=cwd, target_cwd=lambda: cwd,
        )

    def _bound_request(
        self, key: ApprovalKey, tool_call: ToolCall, *, action: str | None,
        label: str | None = None, capability_resolved: bool = True,
    ) -> ApprovalRequest:
        entry = self._pending.get(key)
        retained = self._retained(key) if entry is not None and entry[0] == tool_call else None
        binding = retained.execution if retained is not None else None
        return ApprovalRequest(
            tool_call.id, tool_call, label=label, action=action,
            effective_cwd=binding.cwd if isinstance(binding, ApprovedCwdExecution) else None,
            resolved_path=binding.target if isinstance(binding, ApprovedPathExecution) else None,
            capability_resolved=capability_resolved,
        )

    async def prepare_request(
        self, store: ConversationStore, tool_call: ToolCall, capability: ApprovalCapability,
        *, key: ApprovalKey, rule_cwd: str | None, target_cwd: Callable[[], str | None],
        label: str | None = None,
    ) -> ApprovalRequest | None:
        if self.asks_deny:
            return None
        state = await store.approval_state(tool_call.id)
        if state is None:
            authorization = await self.authorize_capability(
                tool_call, capability, request_key=key, rule_cwd=rule_cwd, target_cwd=target_cwd,
            )
            state = store.approval_state_now(tool_call.id)
            if (state is None and authorization.decision is ApprovalDecision.ASK
                    and self._retained(key) is authorization):
                request = self._bound_request(key, tool_call, action=capability.action, label=label)
                self._observed_decision("publish", ApprovalDecision.ASK, request.request_id,
                                        binding=str(capability.binding), scoped=None)
                return request
        if state is not None and state[0] != tool_call:
            raise ValueError(f"approval request tool call mismatch: {tool_call.id}")
        return None

    async def authorize(
        self, tool_call: ToolCall, abort_signal: _AbortSignal, *,
        persist_request: bool = True, execution_token: str | None = None,
        capability: ApprovalCapability, on_pending: Callable[[], None] | None = None,
        on_resolved: Callable[[], None] | None = None,
        force_ask: bool = False, check: ApprovalCheck | None = None,
        warning: str | None = None,
    ) -> ApprovalDecision | None:
        cwd = capability.path_cwd
        return await self.authorize_request(
            self._require_store(), tool_call, capability, abort_signal,
            key=tool_call.id, rule_cwd=cwd, target_cwd=lambda: cwd,
            persist_request=persist_request, execution_token=execution_token,
            on_pending=on_pending, on_resolved=on_resolved, force_ask=force_ask, check=check, warning=warning,
            abort_or_winner=lambda: self._resolve_abort_or_winner(tool_call.id),
        )

    async def authorize_request(
        self, store: ConversationStore, tool_call: ToolCall, capability: ApprovalCapability,
        abort_signal: _AbortSignal, *, key: ApprovalKey, rule_cwd: str | None,
        target_cwd: Callable[[], str | None], persist_request: bool,
        execution_token: str | None, on_pending: Callable[[], None] | None,
        on_resolved: Callable[[], None] | None,
        abort_or_winner: Callable[[], Awaitable[ApprovalDecision | None]],
        label: str | None = None, abort_child: Callable[[], None] | None = None,
        force_ask: bool = False, check: ApprovalCheck | None = None,
        warning: str | None = None,
    ) -> ApprovalDecision | None:
        def current_decision(value: str) -> ApprovalDecision | None:
            if value == "abort" and abort_child is not None and not abort_signal.is_set():
                abort_child()
            return _resolved_decision(value)

        request_id = tool_call.id
        state = store.approval_state_now(request_id)
        if state is None and persist_request:
            state = await store.approval_state(request_id)
            state = store.approval_state_now(request_id) or state
        if (check is not None and not check()) or (force_ask and state is not None):
            return ApprovalDecision.DENY
        # Already-settled unbound calls use the store's execution owner, not the
        # pending authorization owner. Live and recovery can both reach here.
        if state is not None and state[1] is not None and not self._binding_required(key, capability):
            if state[0] != tool_call:
                raise ValueError(f"approval request tool call mismatch: {request_id}")
            if on_resolved is not None:
                on_resolved()
            return current_decision(state[1])
        with self._claim_approval(key, tool_call):
            if state is None:
                authorization = await self.authorize_capability(
                    tool_call, capability, request_key=key, rule_cwd=rule_cwd, target_cwd=target_cwd,
                    force_ask=force_ask,
                )
                state = store.approval_state_now(request_id)
                if (check is not None and not check()) or (
                    force_ask and (state is not None or authorization.decision is ApprovalDecision.ALLOW)
                ):
                    return ApprovalDecision.DENY
                if state is None and authorization is not self._retained(key):
                    return None
                if state is None and authorization.decision is not ApprovalDecision.ASK:
                    if abort_signal.is_set():
                        return None
                    if authorization.reason is not None:
                        self._denial_reasons[key] = authorization.reason
                    self._publish_execution(execution_token, authorization.execution)
                    return authorization.decision
            if state is not None:
                if state[0] != tool_call:
                    raise ValueError(f"approval request tool call mismatch: {request_id}")
                if state[1] is None:
                    settled, decision = await self._recheck_open_row(
                        store, tool_call, capability, abort_signal, key=key, rule_cwd=rule_cwd,
                        target_cwd=target_cwd, execution_token=execution_token,
                    )
                    if settled:
                        return decision
                    state = store.approval_state_now(request_id) or state
                if state[1] is not None:
                    if on_resolved is not None:
                        on_resolved()
                    decision = current_decision(state[1])
                    return (self.finish_approval(key, capability, execution_token)
                            if decision is ApprovalDecision.ALLOW else decision)
            slot = self._serve_control is not None
            if slot:
                await self._approval_slots.acquire()
            try:
                request = replace(
                    self._bound_request(key, tool_call, action=capability.action, label=label), warning=warning,
                )
                decision = await self._settle_ask(
                    store, request, abort_signal, key=key, new_request=state is None,
                    persist_request=persist_request, on_pending=on_pending,
                    abort_or_winner=abort_or_winner, current_decision=current_decision, check=check,
                )
                return (self.finish_approval(key, capability, execution_token)
                        if decision is ApprovalDecision.ALLOW else decision)
            finally:
                if slot:
                    self._approval_slots.release()

    async def _recheck_open_row(
        self, store: ConversationStore, tool_call: ToolCall, capability: ApprovalCapability,
        abort_signal: _AbortSignal, *, key: ApprovalKey, rule_cwd: str | None,
        target_cwd: Callable[[], str | None], execution_token: str | None,
    ) -> tuple[bool, ApprovalDecision | None]:
        """Decide a row stored with this reply again: an /always answer to an earlier call came after its check.

        A row left open by an earlier process has no retained check and asks. Unsettled rows ask, so the ask
        settles an abort before the write; an abort during the write cancels the call, never runs it.
        """
        retained = self._retained(key)
        if abort_signal.is_set() or retained is None or retained.decision is not ApprovalDecision.ASK:
            return False, None
        current = await self._evaluate_now(capability, request_key=key, rule_cwd=rule_cwd, target_cwd=target_cwd)
        if current.decision is not ApprovalDecision.ALLOW or abort_signal.is_set():
            return False, None
        if self._serve_control is not None and isinstance(key, str):
            # serve settles the row, so a client that saw it pending gets its approval_end
            await self._serve_control.request_rule_allow(key)
        else:
            await store.resolve_approval_async(tool_call.id, "allow")
        if abort_signal.is_set():
            return True, None
        state = store.approval_state_now(tool_call.id)
        if state is None or state[1] != "allow":
            return False, None
        self._publish_execution(execution_token, current.execution)
        return True, ApprovalDecision.ALLOW

    @contextmanager
    def _claim_approval(self, key: ApprovalKey, tool_call: ToolCall) -> Iterator[None]:
        active = self._authorizing.get(key)
        if active is not None:
            if active != tool_call:
                raise ValueError(f"approval request tool call mismatch: {tool_call.id}")
            raise ValueError(f"tool execution already claimed: {tool_call.id}")
        retained = self._pending.get(key)
        if retained is not None and retained[0] != tool_call:
            raise ValueError(f"approval request tool call mismatch: {tool_call.id}")
        self._authorizing[key] = deepcopy(tool_call)
        self._denial_reasons.pop(key, None)
        try:
            yield
        finally:
            entry = self._pending.pop(key, None)
            if entry is not None:
                entry[1].cancel()
            self._authorizing.pop(key, None)

    async def _request_delegated_decision(
        self, store: ConversationStore, request: ApprovalRequest, abort_signal: _AbortSignal,
        abort_or_winner: Callable[[], Awaitable[ApprovalDecision | None]],
        on_pending: Callable[[], None],
    ) -> ApprovalDecision | None:
        """Ask for one vendor-owned operation, without applying Zeta execution rules."""
        async with self._approval_slots:
            if abort_signal.is_set():
                return None
            return await self._settle_ask(
                store, request, abort_signal, key=request.key, new_request=True,
                persist_request=True, on_pending=on_pending, abort_or_winner=abort_or_winner,
                current_decision=_resolved_decision,
            )

    async def _settle_ask(
        self, store: ConversationStore, request: ApprovalRequest, abort_signal: _AbortSignal,
        *, key: ApprovalKey, new_request: bool, persist_request: bool,
        on_pending: Callable[[], None] | None,
        abort_or_winner: Callable[[], Awaitable[ApprovalDecision | None]],
        current_decision: Callable[[str], ApprovalDecision | None],
        check: ApprovalCheck | None = None,
    ) -> ApprovalDecision | None:
        if self.asks_deny:
            return self._observed_decision("headless_ask_denied", ApprovalDecision.DENY, request.request_id)
        if check is not None and not check():
            return ApprovalDecision.DENY
        if check is not None and persist_request and not store.child_delivery_policy_enabled:
            # An older home cannot record that this request is not replayable.
            return ApprovalDecision.DENY
        request_id = request.request_id
        delegated = isinstance(key, tuple)
        if not delegated and request.warning is not None:
            self._live_warnings[request_id] = (request.tool_call, request.warning)

        async def current() -> tuple[bool, ApprovalDecision | None]:
            ephemeral = self._ephemeral.get(request_id) if not delegated else None
            if ephemeral is not None and ephemeral[1] is not None:
                return True, current_decision(ephemeral[1])
            state = await store.approval_state(request_id)
            if state is not None and state[1] is not None:
                return True, current_decision(state[1])
            return store.closed, None

        try:
            if new_request:
                if persist_request:
                    await store.append_message_with_approval_requests_async(
                        Message(
                            MessageRole.ASSISTANT, [ToolUseContent(request.tool_call)],
                            metadata={
                                "response_state": ASSISTANT_RESPONSE_SYNTHETIC,
                                **({"delivery_tool_policy_bound": True} if check is not None else {}),
                            },
                        ),
                        [request.audit_record()],
                    )
                    if task_is_cancelling():
                        # Canceled during the write: nobody saw this request yet.
                        if not store.closed:
                            store.resolve_approval(request_id, "abort", reason="turn_canceled")
                        raise asyncio.CancelledError
                else:
                    self._ephemeral[request_id] = (request, None)
            if check is not None and not check():
                if persist_request and new_request and not store.closed:
                    await store.resolve_approval_async(request_id, "abort", reason="turn_canceled")
                return ApprovalDecision.DENY
            if isinstance(key, tuple):
                self.register_delegated(request, store, child_instance_id=key[0])
            if on_pending is not None:
                on_pending()
            from ._facts import observe_wait

            return await observe_wait(
                self, request_id,
                lambda settle: _poll_approval_resolution(abort_signal, current=current, abort_or_winner=settle),
                abort_or_winner,
            )
        except Exception:
            # A publisher can raise after the durable request was written.
            if persist_request and not store.closed:
                store.resolve_approval(request_id, "abort", reason="turn_canceled")
            raise
        finally:
            if not delegated:
                self._live_warnings.pop(request_id, None)

    @staticmethod
    def _binding_required(key: ApprovalKey, capability: ApprovalCapability) -> bool:
        return str(capability.binding) == "path" or (
            isinstance(key, tuple) and str(capability.binding) == "cwd"
        )
    def _has_ask_binding(self, key: ApprovalKey) -> bool:
        retained = self._retained(key)
        return (retained is not None and retained.decision is ApprovalDecision.ASK
                and retained.execution is not None)

    def _publish_execution(self, token: str | None, binding: ApprovedExecution | None) -> None:
        if token is not None and binding is not None:
            self._execution[token] = binding

    def finish_approval(
        self, key: ApprovalKey, capability: ApprovalCapability, token: str | None,
    ) -> ApprovalDecision:
        call_id = key[1] if isinstance(key, tuple) else key
        if self._binding_required(key, capability) and not self._has_ask_binding(key):
            self._denial_reasons[key] = _BINDING_UNAVAILABLE
            return self._observed_decision("binding_unavailable", ApprovalDecision.DENY, call_id,
                                           binding=str(capability.binding))
        retained = self._retained(key)
        self._pending.pop(key, None)
        if retained is not None:
            self._publish_execution(token, retained.execution)
        return self._observed_decision("accepted", ApprovalDecision.ALLOW, call_id,
                                       binding=str(capability.binding),
                                       scoped=None)

    def forget_ephemeral(self, request_id: str) -> None:
        """Remove one non-durable approval after its owner finishes."""

        self._ephemeral.pop(request_id, None)

    async def _resolve_abort_or_winner(
        self, request_id: str,
    ) -> ApprovalDecision | None:
        settlement = self._request_serve_abort(request_id)
        if settlement is None:
            return self._abort_or_winner(request_id)
        # the serve gate is cancel-safe: a cancelled turn leaves the abort running
        resolution = await settlement
        return _resolved_decision(
            resolution["decision"] if resolution is not None else None
        )

    def _require_store(self) -> ConversationStore:
        if self._store is None:
            raise RuntimeError("approval policy requires a conversation store")
        return self._store

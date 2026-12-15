"""Select the policy branch for one resolved shell command."""

from __future__ import annotations

import fnmatch
from typing import TYPE_CHECKING

from ..bash_commands import _bash_subjects

if TYPE_CHECKING:
    from . import ApprovalDecision, ApprovalPolicy


def decide_bash_command(
    policy: ApprovalPolicy,
    command: str | None,
    deny: set[str | None],
    ask: set[str | None],
    allow: set[str | None],
    *,
    allow_scoped: bool,
    fallback: ApprovalDecision,
    binding: str,
    deny_only: bool,
) -> tuple[ApprovalDecision, bool]:
    from . import ApprovalDecision, _stricter_than_ask

    def default() -> tuple[ApprovalDecision, bool]:
        if not deny_only:
            policy._observed_decision("default_policy", fallback, binding=binding)
        return fallback, False

    if not (deny or ask or allow):
        return default()
    subjects, allow_subjects, opaque = (
        _bash_subjects(command, restrictive=bool(deny or ask))
        if command is not None else (set(), [], False)
    )
    for patterns, trigger, decision in (
        (deny, "deny_rule", ApprovalDecision.DENY), (ask, "ask_rule", ApprovalDecision.ASK),
    ):
        if not patterns:
            continue
        if None in patterns or command is None:
            return policy._observed_decision(trigger, decision, binding=binding, scoped=None not in patterns), False
        # fnmatchcase uses atomic groups between stars, so a fixed rule scans subjects
        # without combinatorial backtracking. Keep the original 1a glob semantics.
        if any(
            fnmatch.fnmatchcase(subject, pattern)
            for pattern in patterns if pattern is not None
            for subject in subjects
        ):
            return policy._observed_decision(trigger, decision, binding=binding, scoped=None not in patterns), False
    if opaque:
        # A deny or ask rule may match a command the text hides, so no allow applies.
        return policy._observed_decision("policy_refused", _stricter_than_ask(fallback), binding=binding), False
    if None in allow:
        return policy._observed_decision("allow_rule", ApprovalDecision.ALLOW, binding=binding), False
    if allow_scoped and allow and allow_subjects and all(
        any(fnmatch.fnmatchcase(subject, pattern) for pattern in allow if pattern is not None)
        for subject in allow_subjects
    ):
        return policy._observed_decision("allow_rule", ApprovalDecision.ALLOW, binding=binding, scoped=True), True
    return default()


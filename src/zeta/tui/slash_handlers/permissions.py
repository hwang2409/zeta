"""Inspect permissions and revoke grants for the active session."""

from __future__ import annotations

from ...core.approval import (
    ApprovalPolicy,
    PermissionSnapshot,
    SessionGrantChange,
    SessionGrantNotFound,
)
from ...core.commands.permissions import USAGE, PermissionsResult
from ...core.permission_grants import revoke_session_grants


def format_session_grant_change(change: SessionGrantChange) -> str:
    if change.change == "grant":
        return f"permissions · session grant added: {', '.join(change.changed)}"
    if change.change == "revoke":
        return f"permissions · session grant revoked: {', '.join(change.changed)}"
    if change.change == "clear":
        return f"permissions · session grants cleared: {', '.join(change.changed)}"
    return ""


def revoke_permissions(policy: ApprovalPolicy | None, args: str) -> str:
    """Handle explicit revocation commands; never edit settings or pending calls."""

    parts = args.strip().split(maxsplit=1)
    if not (parts == ["clear"] or len(parts) == 2 and parts[0] == "revoke"):
        return USAGE
    if policy is None:
        return "permissions · no approval policy is attached"
    if parts == ["clear"]:
        change = revoke_session_grants(policy, clear=True)
        if not change.changed:
            return "permissions · no session grants to clear"
    else:
        target = parts[1]
        try:
            change = revoke_session_grants(policy, exact=target)
        except SessionGrantNotFound:
            return (
                f"permissions · no session grant matches {target!r}; "
                "use /permissions to list exact grants"
            )
    snapshot = change.snapshot
    return "\n".join(
        [
            format_session_grant_change(change),
            "Remaining allow rules: " + (", ".join(snapshot.allow) or "none"),
            f"Default: {snapshot.default.value}; {' > '.join(snapshot.precedence)} still applies.",
            "Remaining allow rules or default allow can still permit calls; revocation adds no deny rule.",
            "Applies to future parent and delegated-child calls. Pending approvals and already authorized calls are unchanged.",
        ]
    )


def publish_permissions(result: PermissionsResult, policy: ApprovalPolicy | None) -> str:
    if result.error is not None:
        return result.error
    if result.rule_notice is not None:
        return result.rule_notice
    inputs = result.inputs
    if not inputs.args:
        return format_permissions(result)
    if inputs.args.split()[0] != "default":
        return revoke_permissions(policy, inputs.args)
    changed = "changed to" if result.changed else "already set to"
    return (
        f"Home approval default {changed} {result.durable}.\n"
        f"Effective default for new sessions in this process: {result.effective}\n"
        "Current session unchanged."
    )


def format_permissions(result: PermissionsResult) -> str:
    inputs = result.inputs
    tool_policy = inputs.tool_policy
    lines = ["Permissions · current session and home"]
    if inputs.policy is None:
        lines.append("Approval policy: none attached")
    else:
        lines.extend(_format_policy(inputs.policy))
        if inputs.notices:
            lines.append("Ignored approval rules:")
            lines.extend(f"  {notice}" for notice in inputs.notices)
    lines.extend(
        [
            "",
            "/approve [key] allows one request; /deny [key] denies it.",
            "/always [key] grants the entire tool or resolved action, with any arguments.",
            "For example: bash permits any command; inbox(send) permits sending to any project.",
            "Session grants apply to future parent and delegated-child calls, still lose to deny/ask rules, and reset when the session is reopened.",
            "Delegated approvals cannot create session grants.",
            "Revoke one: /permissions revoke <exact grant> (for example, bash or inbox(send)).",
            "Revoke all session grants: /permissions clear. Configured rules remain unchanged.",
            f"Persistent approval rules: {inputs.home / 'settings.toml'} [approval] allow / deny / ask.",
            "Use scoped rules such as bash(git status*) to allow only matching commands.",
            "Project settings cannot set approval rules. /always does not edit settings.",
            "",
            "Tool availability (separate from approval):",
        ]
    )
    if tool_policy.allow_layers:
        lines.append("  Allow layers (a call must match every layer):")
        for layer in tool_policy.allow_layers:
            lines.append("    " + (", ".join(layer) or "none (blocks all tools)"))
    else:
        lines.append("  Allow: all registered tools")
    lines.append("  Deny: " + (", ".join(tool_policy.deny) or "none"))
    lines.extend(
        [
            f"  Plan mode: {'on (read-only tools)' if inputs.plan_mode else 'off'}",
            "Approval grants cannot enable unavailable tools. Use /tools to inspect tools.",
        ]
    )
    lines.append("")
    if inputs.policy is not None:
        lines.append(f"Current session default: {inputs.policy.default.value}")
    lines.extend([
        f"Home default for new processes/sessions: {result.durable}",
        f"Effective default for new sessions in this process: {result.effective}",
        "Change home default: /permissions default ask|allow.",
    ])
    if result.home_rules:
        lines.append("Home approval rules for new sessions:")
        for name, rules in result.home_rules:
            lines.append(f"  {name.capitalize()}: " + (", ".join(rules) or "none"))
    lines.append("Edit home rules: /permissions allow|ask|deny add|remove <rule>.")
    return "\n".join(lines)


def _format_policy(snapshot: PermissionSnapshot) -> list[str]:
    lines = [
        f"Rule precedence: {' > '.join(snapshot.precedence)}",
        "The default applies to calls requiring approval. Explicit deny also applies to exempt calls.",
        "--yolo sets the default to allow; --no-yolo sets it to ask.",
        "Explicit rules still apply in either mode.",
    ]
    for label, rules in (
        ("Deny rules", snapshot.deny),
        ("Ask rules", snapshot.ask),
        ("Allow rules (including session grants)", snapshot.allow),
        ("Session grants (/always)", snapshot.session_grants),
    ):
        lines.append(f"{label}:")
        lines.extend(f"  {rule}" for rule in rules)
        if not rules:
            lines.append("  none")
    return lines

"""Frozen input and disk work for the local permissions command."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ...config import home_settings
from ...config.settings import resolve_approval_default
from ...config.tool_policy import ToolPolicy
from ..approval import PermissionSnapshot, parse_approval_rule

USAGE = (
    "usage: /permissions | /permissions default ask|allow | "
    "/permissions allow|ask|deny add|remove <rule> | "
    "/permissions revoke <exact grant> | /permissions clear"
)


@dataclass(frozen=True)
class PermissionsInput:
    args: str
    home: Path
    policy: PermissionSnapshot | None
    notices: tuple[str, ...]
    tool_policy: ToolPolicy
    plan_mode: bool
    cli_yolo: bool | None
    enforce_approvals: bool


@dataclass(frozen=True)
class PermissionsResult:
    inputs: PermissionsInput
    durable: str = "unknown"
    effective: str = "unknown"
    changed: bool = False
    error: str | None = None
    home_rules: tuple[tuple[str, tuple[str, ...]], ...] = ()
    rule_notice: str | None = None


def _pack_home_rules(rules: dict[str, list[str]]) -> tuple[tuple[str, tuple[str, ...]], ...]:
    return tuple((name, tuple(rules.get(name, ()))) for name in home_settings.APPROVAL_RULE_LISTS)


def _run_rule_edit(home: Path, list_name: str, op: str, rule: str, inputs: PermissionsInput) -> PermissionsResult:
    if op == "add":
        if len(rule) > home_settings.MAX_APPROVAL_RULE_CHARS:
            return PermissionsResult(inputs, error="permissions · rule exceeds 512 characters")
        try:
            parse_approval_rule(rule)
        except ValueError as exc:
            return PermissionsResult(inputs, error=f"permissions · {exc}")
    try:
        current = home_settings.get(home, include_rules=True)
        if current["settings_malformed"]:
            raise home_settings.HomeSettingsError("settings_malformed")
        rules = list(current["settings"]["approval"]["rules"][list_name])
        if op == "add":
            if rule in rules:
                return PermissionsResult(
                    inputs,
                    current["settings"]["approval"]["default"],
                    resolve_approval_default(current["home_yolo"], inputs.cli_yolo, inputs.enforce_approvals),
                    changed=False,
                    home_rules=_pack_home_rules(current["settings"]["approval"]["rules"]),
                    rule_notice=(
                        f"Home approval {list_name} rule already present: {rule}.\n"
                        "Current session unchanged."
                    ),
                )
            if len(rules) >= home_settings.MAX_APPROVAL_RULES:
                return PermissionsResult(
                    inputs, error=f"permissions · at most {home_settings.MAX_APPROVAL_RULES} rules per list"
                )
            updated_list = [*rules, rule]
            verb = "added"
        else:
            if rule not in rules:
                return PermissionsResult(
                    inputs,
                    error=f"permissions · no home {list_name} rule matches {rule!r}",
                )
            updated_list = [item for item in rules if item != rule]
            verb = "removed"
        updated = home_settings.update(
            home,
            current["revision"],
            [{"key": f"approval.rules.{list_name}", "value": updated_list}],
            include_rules=True,
        )
        return PermissionsResult(
            inputs,
            updated["settings"]["approval"]["default"],
            resolve_approval_default(updated["home_yolo"], inputs.cli_yolo, inputs.enforce_approvals),
            updated.get("changed", False),
            home_rules=_pack_home_rules(updated["settings"]["approval"]["rules"]),
            rule_notice=(
                f"Home approval {list_name} rule {verb}: {rule}.\n"
                "Applies to new sessions. Current session unchanged."
            ),
        )
    except home_settings.HomeSettingsError as exc:
        return PermissionsResult(inputs, error=f"permissions · {exc.code}")
    except OSError:
        return PermissionsResult(inputs, error="permissions · settings_unsafe")


def run_permissions(inputs: PermissionsInput) -> PermissionsResult:
    stripped = inputs.args.strip()
    parts = stripped.split()
    changing_default = parts[:1] == ["default"]
    if parts and parts[0] in home_settings.APPROVAL_RULE_LISTS:
        rule_parts = stripped.split(maxsplit=2)
        if len(rule_parts) != 3 or rule_parts[1] not in ("add", "remove") or not rule_parts[2].strip():
            return PermissionsResult(inputs, error=USAGE)
        return _run_rule_edit(inputs.home, rule_parts[0], rule_parts[1], rule_parts[2].strip(), inputs)
    if parts and not changing_default:
        return PermissionsResult(inputs)
    if changing_default and (len(parts) != 2 or parts[1] not in ("ask", "allow")):
        return PermissionsResult(inputs, error=USAGE)
    try:
        result = home_settings.get(inputs.home, include_rules=True)
        if result["settings_malformed"]:
            if changing_default:
                raise home_settings.HomeSettingsError("settings_malformed")
            return PermissionsResult(inputs)
        if changing_default:
            result = home_settings.update(inputs.home, result["revision"], [
                {"key": "approval.default", "value": parts[1]},
            ], include_rules=True)
        return PermissionsResult(
            inputs, result["settings"]["approval"]["default"],
            resolve_approval_default(result["home_yolo"], inputs.cli_yolo, inputs.enforce_approvals),
            result.get("changed", False),
            home_rules=_pack_home_rules(result["settings"]["approval"]["rules"]),
        )
    except home_settings.HomeSettingsError as exc:
        return PermissionsResult(inputs, error=f"permissions · {exc.code}")
    except OSError:
        return PermissionsResult(inputs, error="permissions · settings_unsafe")

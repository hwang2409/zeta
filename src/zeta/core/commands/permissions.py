"""Frozen input and disk work for the local permissions command."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ...config import home_settings
from ...config.settings import resolve_approval_default
from ...config.tool_policy import ToolPolicy
from ..approval import PermissionSnapshot

USAGE = "usage: /permissions | /permissions default ask|allow | /permissions revoke <exact grant> | /permissions clear"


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


def run_permissions(inputs: PermissionsInput) -> PermissionsResult:
    parts = inputs.args.split()
    changing = parts[:1] == ["default"]
    if parts and not changing:
        return PermissionsResult(inputs)
    if changing and (len(parts) != 2 or parts[1] not in ("ask", "allow")):
        return PermissionsResult(inputs, error=USAGE)
    try:
        result = home_settings.get(inputs.home)
        if result["settings_malformed"]:
            if changing:
                raise home_settings.HomeSettingsError("settings_malformed")
            return PermissionsResult(inputs)
        if changing:
            result = home_settings.update(inputs.home, result["revision"], [
                {"key": "approval.default", "value": parts[1]},
            ])
        return PermissionsResult(
            inputs, result["settings"]["approval"]["default"],
            resolve_approval_default(result["home_yolo"], inputs.cli_yolo, inputs.enforce_approvals),
            result.get("changed", False),
        )
    except home_settings.HomeSettingsError as exc:
        return PermissionsResult(inputs, error=f"permissions · {exc.code}")
    except OSError:
        return PermissionsResult(inputs, error="permissions · settings_unsafe")

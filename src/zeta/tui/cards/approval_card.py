"""Rendering for inline tool approval requests."""

from __future__ import annotations

import os

from rich.console import Group
from rich.panel import Panel
from rich.text import Text

from ...tools._shared.shell import MacroDisplay
from .. import theme
from .base import arguments as _arguments
from .base import command as _command
from .base import strip_terminal_controls
from .tool import diff_preview, edit_argument_diff


def approval_child_identity(child_instance_id: str, harness: str | None) -> str:
    """Name the child that owns an approval, as every approval surface shows it."""
    return f"{child_instance_id} ({harness})" if harness else child_instance_id


def render_approval_card(
    tool_name: str,
    arguments: dict[str, object],
    *,
    label: str | None = None,
    key: str | None = None,
    shortcut: bool = True,
    trusted_display: MacroDisplay | None = None,
    can_remember: bool = True,
    remember_subject: str | None = None,
    execution_display: tuple[str | None, str | None],
    session_cwd: str | None = None,
    warning: str | None = None,
) -> Panel:
    """Render an inline permission-request card styled like Claude/Codex.

    ``shortcut`` marks the request the y/n keys answer: the rest have to be
    named, so they show their key instead of an affordance they do not have.
    Display strings (``trusted_display``) are harness-side only; the arguments
    dict is provider-visible and can never override what the card shows.
    ``execution_display`` lines are hidden only when they repeat what the user
    already reads against ``session_cwd``. ``remember_subject`` is the one subject a
    remembered grant covers; without it a grant covers the whole tool.
    """

    header = Text.assemble(
        ("allow ", theme.DIM),
        (label or tool_name, theme.COMMAND),
        ("?", theme.DIM),
    )
    if key is not None:
        header.append(f"  [{key}]", style=theme.DIM)
    arguments, before, after = _target_lines(arguments, execution_display, session_cwd)
    change: list[Text] = []
    if tool_name.strip().lower() == "edit":
        arguments, change = _edit_change(arguments)
    details, controls = _capability_presentation(
        arguments, key=key, shortcut=shortcut, trusted_display=trusted_display,
        can_remember=can_remember, remember_subject=remember_subject,
    )
    warnings = [Text(warning, style=theme.WARNING)] if warning else []
    return Panel(
        Group(header, *warnings, *before, *details, *change, *after, *controls),
        border_style=theme.WARNING,
        style=theme.CARD_BG,
        padding=(0, 1),
        expand=True,
    )


def _edit_change(arguments: dict[str, object]) -> tuple[dict[str, object], list[Text]]:
    """The user approves the change itself, so the card shows it as the edit card's diff.

    Returns the arguments left for the summary (without the ones the diff shows) and the diff.
    """
    edit_diff = edit_argument_diff(arguments)
    if edit_diff is None or not edit_diff[0]:
        return arguments, []
    shown = (
        {"old_string", "new_string"}
        if isinstance(arguments.get("old_string"), str) and isinstance(arguments.get("new_string"), str)
        else {"edits"}
    )
    rest = {name: value for name, value in arguments.items() if name not in shown}
    if isinstance(files := rest.pop("files", None), list):
        rest["paths"] = [file["path"] for file in files if isinstance(file, dict) and "path" in file]
    # No fold opens on an approval card, so the hidden-rows count is plain text.
    return rest, [diff_preview(*edit_diff, hint_style=theme.DIM)[0]]


def _target_lines(
    arguments: dict[str, object],
    execution_display: tuple[str | None, str | None],
    session_cwd: str | None,
) -> tuple[dict[str, object], list[Text], list[Text]]:
    """Own the hide rule: return the arguments left for the summary and the
    target lines shown before and after it."""
    effective_cwd, resolved_path = execution_display
    after: list[Text] = []
    if effective_cwd is not None and effective_cwd != session_cwd:
        after.append(_target_line("cwd", effective_cwd))
    requested = arguments.get("path")
    if resolved_path is None or not _plain_target(resolved_path, requested, session_cwd):
        if resolved_path is not None:
            after.append(_target_line("resolved_path", resolved_path))
        return arguments, [], after
    # The cut one-line summary could drop the path, so it gets its own full line.
    rest = {name: value for name, value in arguments.items() if name != "path"}
    return rest, [_target_line("path", requested)], after


def _target_line(name: str, value: object) -> Text:
    # A line break in a path must not draw a fake extra line, such as a forged resolved_path=.
    shown = str(value).replace("\r", "\\r").replace("\n", "\\n")
    return Text(f"{name}={strip_terminal_controls(shown)}", style=theme.DIM, overflow="fold")


def _plain_target(resolved: str, requested: object, session_cwd: str | None) -> bool:
    """True when the resolved path is the requested one, textually, inside the cwd.

    Any symlink, ``..``, ``.`` or outside-cwd target makes the spellings differ,
    so the card keeps the resolved path for the user to check.
    """
    if session_cwd is None or not isinstance(requested, str):
        return False
    return resolved == os.path.join(session_cwd, requested) and resolved.startswith(
        session_cwd.rstrip(os.sep) + os.sep
    )


def _capability_presentation(
    arguments: dict[str, object], *, key: str | None, shortcut: bool,
    trusted_display: MacroDisplay | None, can_remember: bool, remember_subject: str | None,
) -> tuple[list[Text], list[Text]]:
    details: list[Text] = []
    if trusted_display is not None:
        command = trusted_display.command
        argv: tuple[str, ...] = trusted_display.argv
    else:
        raw_command = _command(arguments)
        command = str(raw_command) if raw_command is not None else None
        argv = ()
    if command is not None:
        details.append(Text(f"command={command}", style=theme.DIM, overflow="fold"))
        if argv:
            details.append(Text("argv:", style=theme.DIM))
            for index, value in enumerate(argv, 1):
                details.append(
                    Text(f"  [{index}] {value}", style=theme.DIM, overflow="fold")
                )
    elif not can_remember or remember_subject is not None:
        for name, value in arguments.items():
            if isinstance(value, list):
                details.append(Text(f"{name}:", style=theme.DIM))
                details.extend(Text(f"  {item!r}", style=theme.DIM, overflow="fold") for item in value)
            else:
                details.append(Text(f"{name}={value!r}", style=theme.DIM, overflow="fold"))
    else:
        arg_line = _arguments(arguments)
        if arg_line:
            details.append(
                Text(arg_line, style=theme.DIM, overflow="ellipsis", no_wrap=True)
            )
    if not can_remember:
        affordance = "y approve · n deny" if shortcut else f"/approve {key} · /deny {key}"
        return details, [Text(affordance, style=theme.AFFORDANCE)]
    always = (
        "(this tool, any arguments, this session)" if remember_subject is None
        else f"(only {strip_terminal_controls(remember_subject)}, this session)"
    )
    if shortcut:
        affordance = f"y approve · n deny · /always {always} · /permissions"
    elif key:
        affordance = f"/approve {key} · /always {key} {always} · /deny {key} · /permissions"
    else:
        affordance = f"/approve · /always {always} · /deny · /permissions"
    return details, [Text(affordance, style=theme.AFFORDANCE)]

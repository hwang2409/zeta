"""Shared visual tokens for the full-screen terminal UI.

Palettes:

- ``dark`` — original zeta palette, tuned for dark terminals.
- ``light`` — foreground/background swap plus a light pygments theme so light
  terminals stay readable.
- ``gruvbox-dark`` — warm contrast with filled user and tool surfaces.
- user overrides — ``~/.zeta/themes/<name>.toml`` layers keys over a built-in
  palette of the same name, or ``dark`` for a new name.

The active palette is selected via ``settings.theme`` at startup, or the
``/theme`` slash command at runtime. Module-level constants are recomputed
in place by :func:`set_active_palette` so callers that already imported them
still see the new values on the next attribute lookup through the ``theme``
module (``from . import theme; theme.BODY``).
"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from pygments.styles import get_style_by_name
from pygments.util import ClassNotFound
from rich.color import Color, ColorParseError
from rich.errors import StyleSyntaxError
from rich.style import Style
from rich.theme import Theme


@dataclass(frozen=True, slots=True)
class Palette:
    """Immutable named color palette."""

    name: str
    accent: str
    dim: str
    body: str
    error: str
    card_border: str
    composer_border: str
    search_bg: str
    code_theme: str
    surface: str = ""
    tint: str = ""
    code_bg: str = "default"
    # Text drawn on top of the accent colour (menu and search highlights).
    on_accent: str = "#000000"
    diff_add: str = "#7ee787"
    diff_remove: str = "#ff7b72"
    diff_context: str = ""
    composer_fill: str = ""
    composer_placeholder: str = ""
    read_bg: str = ""
    shell_bg: str = ""
    edit_bg: str = ""
    agent_bg: str = ""
    # Semantic role colours. ``accent`` and ``error`` carry too much meaning on
    # their own, so these name identity and severity directly: the main agent
    # and its subagents read as distinct colours, and red stays reserved for
    # real failures. Defaults suit a dark terminal; light and gruvbox palettes
    # override them below.
    agent_main: str = "#6cb6ff"
    agent_child: str = "#7ee787"
    notice: str = "#56d4dd"
    warning: str = "#e3b341"
    success: str = "#7ee787"


DARK = Palette(
    name="dark",
    accent="#ff8a1f",
    dim="#8e938b",
    body="#f1f2ed",
    error="bold #ff5c57",
    card_border="#50544d",
    composer_border="#50544d",
    search_bg="#50544d",
    code_theme="monokai",
    diff_add="#7ee787",
    diff_remove="#ff7b72",
    composer_fill="#3a3d39",
    composer_placeholder="#a3a79f",
)


# Colors chosen so foreground/borders reach WCAG AA against a white terminal
# background: body #1c1e1a and dim #5f6360 pass 4.5:1; accent #b05300 passes
# 4.5:1 against #ffffff for the composer prompt caret and the /command style.
LIGHT = Palette(
    name="light",
    accent="#b05300",
    dim="#5f6360",
    body="#1c1e1a",
    error="bold #a71d24",
    card_border="#c4c8c0",
    composer_border="#c4c8c0",
    search_bg="#fff2b0",
    code_theme="friendly",
    diff_add="#147d32",
    diff_remove="#b3261e",
    composer_fill="#eef0eb",
    composer_placeholder="#5f6360",
    on_accent="#ffffff",
    agent_main="#0550ae",
    agent_child="#147d32",
    notice="#1b7c83",
    warning="#9a6700",
    success="#147d32",
)

GRUVBOX_DARK = Palette(
    name="gruvbox-dark",
    accent="#fabd2f",
    dim="#a89984",
    body="#ebdbb2",
    error="bold #fb4934",
    card_border="#504945",
    composer_border="#665c54",
    search_bg="#504945",
    code_theme="gruvbox-dark",
    surface="#32302f",
    tint="#3b3640",
    code_bg="#282828",
    on_accent="#282828",
    diff_add="#b8bb26",
    diff_remove="#fb4934",
    diff_context="#a89984",
    composer_fill="#3c3836",
    composer_placeholder="#bdae93",
    read_bg="#29352b",
    shell_bg="#3a2d2a",
    edit_bg="#393428",
    agent_bg="#302f3b",
    agent_main="#83a598",
    agent_child="#b8bb26",
    notice="#8ec07c",
    warning="#fe8019",
    success="#b8bb26",
)


BUILT_IN_PALETTES: Mapping[str, Palette] = MappingProxyType(
    {palette.name: palette for palette in (DARK, LIGHT, GRUVBOX_DARK)}
)


# Public style constants — set by :func:`set_active_palette` at import time
# and mutated in place on every subsequent switch. Consumers that reach them
# via ``theme.BODY`` (``from . import theme``) see the current values; a
# stale ``from .theme import BODY`` capture pins the value at import.
ACCENT: str
DIM: str
BODY: str
ERROR: str
CODE_BG: str
CODE_THEME: str
CHROME: str
CARD_BG: str
CARD_BORDER: str
COMPOSER_BORDER: str
COMPOSER_FOCUS: str
VIM_STATE: str
PLAN_STATE: str
COMMAND: str
RECEIPT: str
THOUGHT: str
AFFORDANCE: str
DIFF_ADD: str
DIFF_REMOVE: str
DIFF_CONTEXT: str
SEARCH_MATCH: str
SEARCH_CURRENT: str
MENU_BG: str
ON_ACCENT: str
COMPOSER_FILL: str
COMPOSER_PLACEHOLDER: str
USER_BG: str
READ_BG: str
SHELL_BG: str
EDIT_BG: str
AGENT_BG: str
AGENT_MAIN: str
AGENT_CHILD: str
NOTICE: str
WARNING: str
SUCCESS: str


# Single Rich Theme instance whose ``styles`` dict is mutated in place so
# every Console constructed with it picks up palette swaps.
RICH_THEME: Theme = Theme({})


_ACTIVE: Palette


def active_palette() -> Palette:
    """Return the palette currently applied to the module-level constants."""

    return _ACTIVE


def prompt_toolkit_style(style: str) -> str:
    """Convert a shared Rich style to prompt-toolkit inline syntax.

    Rich spells a background as ``on <color>``. Prompt-toolkit instead uses
    ``bg:<color>`` and otherwise accepts the style tokens used by our themes.
    """

    tokens = style.split()
    converted: list[str] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token == "on" and index + 1 < len(tokens):
            converted.append(f"bg:{tokens[index + 1]}")
            index += 2
            continue
        converted.append(token)
        index += 1
    return " ".join(converted)


def set_active_palette(palette: Palette) -> None:
    """Rebuild every module-level style token from ``palette``.

    Mutates the shared :data:`RICH_THEME` instance so already-built Consoles
    also flip to the new palette on the next render.
    """

    global _ACTIVE, ACCENT, DIM, BODY, ERROR, CODE_BG, CODE_THEME
    global CHROME, CARD_BG, CARD_BORDER, COMPOSER_BORDER, COMPOSER_FOCUS
    global VIM_STATE, PLAN_STATE, COMMAND, RECEIPT, THOUGHT, AFFORDANCE
    global DIFF_ADD, DIFF_REMOVE, DIFF_CONTEXT
    global SEARCH_MATCH, SEARCH_CURRENT, MENU_BG, ON_ACCENT
    global COMPOSER_FILL, COMPOSER_PLACEHOLDER
    global USER_BG, READ_BG, SHELL_BG, EDIT_BG, AGENT_BG
    global AGENT_MAIN, AGENT_CHILD, NOTICE, WARNING, SUCCESS
    _ACTIVE = palette
    ACCENT = palette.accent
    DIM = palette.dim
    BODY = palette.body
    ERROR = palette.error
    CODE_BG = palette.code_bg
    CODE_THEME = palette.code_theme
    CHROME = DIM
    CARD_BG = f"on {palette.surface}" if palette.surface else ""
    # Sent messages reuse the composer fill so they read as the same surface.
    USER_BG = f"on {palette.composer_fill}" if palette.composer_fill else ""
    READ_BG = f"on {palette.read_bg}" if palette.read_bg else CARD_BG
    SHELL_BG = f"on {palette.shell_bg}" if palette.shell_bg else CARD_BG
    EDIT_BG = f"on {palette.edit_bg}" if palette.edit_bg else CARD_BG
    AGENT_BG = f"on {palette.agent_bg}" if palette.agent_bg else CARD_BG
    CARD_BORDER = palette.card_border
    COMPOSER_BORDER = palette.composer_border
    COMPOSER_FOCUS = ACCENT
    VIM_STATE = f"bold {ACCENT}"
    PLAN_STATE = f"bold {ACCENT}"
    COMMAND = f"bold {ACCENT}"
    RECEIPT = CHROME
    THOUGHT = f"italic {CHROME}"
    AFFORDANCE = f"dim {DIM}"
    DIFF_ADD = palette.diff_add
    DIFF_REMOVE = palette.diff_remove
    DIFF_CONTEXT = palette.diff_context or DIM
    AGENT_MAIN = palette.agent_main
    AGENT_CHILD = palette.agent_child
    NOTICE = palette.notice
    WARNING = palette.warning
    SUCCESS = palette.success
    SEARCH_MATCH = f"{BODY} on {palette.search_bg}"
    SEARCH_CURRENT = f"black on {ACCENT}"
    MENU_BG = palette.search_bg
    ON_ACCENT = palette.on_accent
    COMPOSER_FILL = palette.composer_fill
    COMPOSER_PLACEHOLDER = palette.composer_placeholder
    _refresh_rich_theme()


def _refresh_rich_theme() -> None:
    from rich.style import Style

    styles = {
        "markdown.paragraph": BODY,
        "markdown.h1": f"bold {BODY}",
        "markdown.h2": f"bold {BODY}",
        "markdown.h3": BODY,
        "markdown.link": f"{BODY} underline",
        "markdown.link_url": f"{CHROME} underline",
        "markdown.code": BODY,
        "markdown.code_block": BODY,
        "markdown.table.border": CHROME,
        "markdown.table.header": f"bold {BODY}",
        "zeta.card": CARD_BG,
        "zeta.card.border": CARD_BORDER,
        "zeta.command": COMMAND,
        "zeta.receipt": RECEIPT,
        "zeta.thought": THOUGHT,
        "zeta.affordance": AFFORDANCE,
    }
    RICH_THEME.styles.clear()
    RICH_THEME.styles.update(
        {name: Style.parse(value) if value else Style() for name, value in styles.items()}
    )


# --- resolution + loading -------------------------------------------------


class ThemeLoadError(Exception):
    """Raised when a user-supplied theme file cannot be loaded."""


def _themes_dir(home: str | Path | None) -> Path | None:
    if home is None:
        return None
    return Path(home).expanduser() / "themes"


def _display_path(path: Path) -> str:
    try:
        home_path = Path.home()
    except (RuntimeError, OSError):
        return str(path)
    try:
        relative = path.relative_to(home_path)
    except ValueError:
        return str(path)
    return f"~/{relative}"


def resolve_palette(
    name: str,
    *,
    home: str | Path | None = None,
) -> tuple[Palette | None, str | None]:
    """Return ``(palette, notice)`` for ``name``.

    User overrides in ``$home/themes/<name>.toml`` take precedence over
    built-ins so an operator can retune ``dark`` without shipping a new
    binary. Missing files fall back to built-ins; malformed files return
    ``(None, notice)`` so the caller keeps the current palette.
    """

    theme_dir = _themes_dir(home)
    if theme_dir is not None:
        candidate = theme_dir / f"{name}.toml"
        if candidate.is_file():
            try:
                data = _read_theme_file(candidate)
            except ThemeLoadError as exc:
                return None, str(exc)
            palette, error = _palette_from_dict(name, data)
            if palette is not None:
                return palette, None
            return None, (
                f"theme · ignored {_display_path(candidate)}: {error}"
            )
    built_in = BUILT_IN_PALETTES.get(name)
    if built_in is None:
        return None, None
    return built_in, None


def list_available(home: str | Path | None = None) -> tuple[str, ...]:
    """Return the sorted union of built-in and user theme names."""

    names = set(BUILT_IN_PALETTES)
    theme_dir = _themes_dir(home)
    if theme_dir is not None and theme_dir.is_dir():
        for path in theme_dir.glob("*.toml"):
            names.add(path.stem)
    return tuple(sorted(names))


def _read_theme_file(path: Path) -> dict[str, Any]:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ThemeLoadError(f"theme · could not read {_display_path(path)}: {exc}") from exc
    try:
        parsed = tomllib.loads(raw.decode("utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        raise ThemeLoadError(f"theme · ignored {_display_path(path)}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ThemeLoadError(
            f"theme · ignored {_display_path(path)}: top-level is not a table"
        )
    return parsed


_PALETTE_KEYS: frozenset[str] = frozenset(
    {
        "accent",
        "dim",
        "body",
        "error",
        "card_border",
        "composer_border",
        "search_bg",
        "code_theme",
        "surface",
        "tint",
        "code_bg",
        "on_accent",
        "diff_add",
        "diff_remove",
        "diff_context",
        "composer_fill",
        "composer_placeholder",
        "read_bg",
        "shell_bg",
        "edit_bg",
        "agent_bg",
        "agent_main",
        "agent_child",
        "notice",
        "warning",
        "success",
    }
)


def _palette_from_dict(
    name: str, data: Mapping[str, Any]
) -> tuple[Palette | None, str | None]:
    """Build a palette from ``data``, keeping the named built-in as a base."""

    for key, value in data.items():
        if key not in _PALETTE_KEYS:
            return None, f"unknown key '{key}'"
        if not isinstance(value, str):
            return None, f"key '{key}' must be a string"
        try:
            if key == "error":
                Style.parse(value)
            elif key == "code_theme":
                get_style_by_name(value)
            elif value:
                Color.parse(value)
        except (ColorParseError, StyleSyntaxError, ClassNotFound):
            return None, f"invalid {key} value '{value}'"
    base = BUILT_IN_PALETTES.get(name, DARK)
    return (
        Palette(
            name=name,
            accent=data.get("accent", base.accent),
            dim=data.get("dim", base.dim),
            body=data.get("body", base.body),
            error=data.get("error", base.error),
            card_border=data.get("card_border", base.card_border),
            composer_border=data.get("composer_border", base.composer_border),
            search_bg=data.get("search_bg", base.search_bg),
            code_theme=data.get("code_theme", base.code_theme),
            diff_add=data.get("diff_add", base.diff_add),
            diff_remove=data.get("diff_remove", base.diff_remove),
            diff_context=data.get("diff_context", base.diff_context),
            composer_fill=data.get("composer_fill", base.composer_fill),
            composer_placeholder=data.get(
                "composer_placeholder", base.composer_placeholder
            ),
            surface=data.get("surface", base.surface),
            tint=data.get("tint", base.tint),
            code_bg=data.get("code_bg", base.code_bg),
            on_accent=data.get("on_accent", base.on_accent),
            read_bg=data.get("read_bg", base.read_bg),
            shell_bg=data.get("shell_bg", base.shell_bg),
            edit_bg=data.get("edit_bg", base.edit_bg),
            agent_bg=data.get("agent_bg", base.agent_bg),
            agent_main=data.get("agent_main", base.agent_main),
            agent_child=data.get("agent_child", base.agent_child),
            notice=data.get("notice", base.notice),
            warning=data.get("warning", base.warning),
            success=data.get("success", base.success),
        ),
        None,
    )


# Initialize the module-level constants on import so ``from .theme import
# BODY`` at module load time in other files sees a well-formed value.
set_active_palette(DARK)


__all__ = [
    "BUILT_IN_PALETTES",
    "DARK",
    "GRUVBOX_DARK",
    "LIGHT",
    "RICH_THEME",
    "Palette",
    "ThemeLoadError",
    "active_palette",
    "list_available",
    "prompt_style_with_background",
    "resolve_palette",
    "set_active_palette",
]


def prompt_style_with_background(
    foreground: str, background: str, *, background_first: bool = False
) -> str:
    """Build a prompt-toolkit style without emitting an empty ``bg:`` token."""

    background_style = f"bg:{background}" if background else ""
    parts = (
        (background_style, foreground)
        if background_first
        else (foreground, background_style)
    )
    return " ".join(part for part in parts if part)

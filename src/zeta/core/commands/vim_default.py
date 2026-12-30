"""`/vim default [on|off]`: the home vim default for newly created sessions."""

from __future__ import annotations

from pathlib import Path

from ...config import home_settings

USAGE = "vim default unchanged: use /vim default on or /vim default off"


def run_vim_default(home: Path, args: str) -> str:
    """Show or set the home ``vim_mode``; blocks on the settings lock, so call it off the loop."""
    parts = args.split()
    if parts[:1] != ["default"] or parts[1:] not in ([], ["on"], ["off"]):
        return USAGE
    try:
        result = home_settings.get(home)
        if result["settings_malformed"]:
            return "vim default · settings_malformed"
        if len(parts) == 2:
            result = home_settings.update(home, result["revision"], [
                {"key": "vim.default", "value": parts[1] == "on"},
            ])
    except home_settings.HomeSettingsError as exc:
        return f"vim default · {exc.code}"
    except OSError:
        return "vim default · settings_unsafe"
    state = "on" if result["settings"]["vim"]["default"] else "off"
    return f"vim default for new sessions: {state} · this session keeps its own /vim"

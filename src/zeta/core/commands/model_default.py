"""Off-loop home default model and model-class edits for ``/model default``."""

from __future__ import annotations

from pathlib import Path

from ...config import home_settings

USAGE = (
    "usage: /model default [<name> | --clear | --class <class> | --class --clear]"
)


def run_model_default(home: Path, tokens: list[str]) -> str:
    """Read or update ``model`` or ``model_class`` in ``$ZETA_HOME/settings.toml``."""
    try:
        current = home_settings.get(home, include_model=True)
    except home_settings.HomeSettingsError as exc:
        return f"model default · {exc.code}"
    except OSError:
        return "model default · settings_unsafe"
    if not tokens:
        if current["settings_malformed"]:
            return "model default · settings_malformed"
        model = current["settings"]["model"]
        default_name = model["default"] or "none"
        default_class = model["class"] or "none"
        classes = ", ".join(model["classes"]) or "none"
        return (
            f"Home default model: {default_name}\n"
            f"Home default model class: {default_class} (available: {classes})\n"
            "Applies to new sessions. Current session unchanged."
        )
    if tokens[0] == "--class":
        if len(tokens) != 2:
            return USAGE
        key = "model.class"
        value: str | None = None if tokens[1] == "--clear" else tokens[1]
        label = "model class"
    elif len(tokens) == 1:
        key = "model.default"
        value = None if tokens[0] == "--clear" else tokens[0]
        label = "model"
    else:
        return USAGE
    if current["settings_malformed"]:
        return "model default · settings_malformed"
    try:
        updated = home_settings.update(
            home,
            current["revision"],
            [{"key": key, "value": value}],
            include_model=True,
        )
    except home_settings.HomeSettingsError as exc:
        if exc.code == "invalid_params":
            if key == "model.class":
                classes = ", ".join(current["settings"]["model"]["classes"]) or "none"
                return f"model default · unknown model class {value!r} (available: {classes})"
            return f"model default · unknown model {value!r}"
        return f"model default · {exc.code}"
    except OSError:
        return "model default · settings_unsafe"
    if value is None:
        state = "cleared" if updated.get("changed") else "already unset"
        return f"Home default {label} {state}.\nApplies to new sessions. Current session unchanged."
    verb = "changed to" if updated.get("changed") else "already set to"
    return f"Home default {label} {verb} {value}.\nApplies to new sessions. Current session unchanged."

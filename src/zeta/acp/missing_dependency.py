"""Name the declared dependency a stale zeta environment lacks."""

from __future__ import annotations

import re
import shlex
import sys
import tomllib
from importlib import metadata
from pathlib import Path

_PYPROJECT = Path(__file__).resolve().parents[3] / "pyproject.toml"


def _declared_requirements() -> list[str]:
    # An editable install keeps the metadata of its install time, so the source pyproject is the truth there.
    try:
        project = tomllib.loads(_PYPROJECT.read_text(encoding="utf-8"))["project"]
        requirements = project["dependencies"] if project["name"] == "zeta" else None
    except (OSError, KeyError, tomllib.TOMLDecodeError):
        requirements = None
    if requirements is None:
        requirements = metadata.requires("zeta") or []
    return [req for req in requirements if ";" not in req]


def _missing_requirements() -> list[str]:
    missing = []
    for requirement in _declared_requirements():
        name = re.match(r"[A-Za-z0-9._-]+", requirement)
        try:
            metadata.version(name.group(0) if name else requirement)
        except metadata.PackageNotFoundError:
            missing.append(requirement)
    return missing


def missing_dependency_error(exc: ModuleNotFoundError) -> ModuleNotFoundError:
    """Return an error naming the missing declared requirements and their fix, or ``exc`` if none is missing."""
    missing = _missing_requirements()
    if not missing:
        return exc
    quoted = " ".join(f"'{requirement}'" for requirement in missing)
    return ModuleNotFoundError(
        f"zeta's environment is missing {', '.join(missing)} ({exc}); "
        f"fix: uv pip install --python {shlex.quote(sys.executable)} {quoted}",
        name=exc.name,
    )

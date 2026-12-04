"""Lightweight path helpers for zeta home directories."""

from __future__ import annotations

import os
import pwd
from pathlib import Path


def env_home() -> Path:
    """Return zeta's home, honoring the test and local override."""

    return Path(os.environ.get("ZETA_HOME", Path.home() / ".zeta"))


def login_home() -> Path:
    """Return the login home from the password database; `$HOME` and `ZETA_HOME` do not move it."""

    try:
        return Path(pwd.getpwuid(os.getuid()).pw_dir).resolve()
    except KeyError:  # uid without a passwd entry (containers, some CI): zeta must still start
        return Path.home().resolve()


def account_home(home: str | Path | None = None) -> Path:
    """Return the shared provider-account home, or the supplied zeta home."""

    value = os.environ.get("ZETA_ACCOUNT_HOME")
    if value is None:
        return Path(home) if home is not None else env_home()
    path = Path(value).expanduser()
    if not value or not path.is_absolute():
        raise ValueError("ZETA_ACCOUNT_HOME must be an absolute path")
    return path

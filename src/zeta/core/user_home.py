"""The account's real home directory, independent of `$HOME` and `ZETA_HOME`."""

from __future__ import annotations

import os
import pwd
from pathlib import Path


def account_home() -> Path:
    """Return the login home from the password database; a changed `$HOME` does not move it."""

    return Path(pwd.getpwuid(os.getuid()).pw_dir).resolve()

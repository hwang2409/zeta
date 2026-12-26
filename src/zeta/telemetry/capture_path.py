"""Address one home socket through a private short alias when sun_path requires it."""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


@contextmanager
def capture_address(path: Path):
    if len(os.fsencode(path)) < 104:  # portable minimum includes the terminating NUL
        yield str(path)
        return
    with TemporaryDirectory(prefix="zc-", dir="/tmp") as scratch:
        alias = Path(scratch) / "socket-dir"
        alias.symlink_to(path.parent.resolve(strict=True), target_is_directory=True)
        yield str(alias / path.name)

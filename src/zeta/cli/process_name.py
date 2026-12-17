"""Set the name tmux reads from the foreground process of a console script."""

from __future__ import annotations

import os
import re
import shutil
import sys
import tempfile
from contextlib import suppress
from pathlib import Path

_ORIGINAL_PYTHON = "_ZETA_ORIGINAL_PYTHON"


def main() -> int:
    _name_console_process()
    from .main import main as run

    return run()


def _name_console_process() -> None:
    if Path(sys.argv[0]).name != "zeta" or sys.argv != sys.orig_argv[1:]:
        return  # Not the installed console script launched by its shebang.
    if sys.platform == "linux":
        from setproctitle import setproctitle

        # Linux tmux reads argv[0] from /proc, not just the kernel comm field.
        setproctitle("zeta")
    elif sys.platform == "darwin":
        _name_darwin_process()


def _name_darwin_process() -> None:
    # Darwin tmux reads the kernel comm field, set from the executable's real
    # basename at exec. Rewriting argv or using a symlink won't change it.
    alias_prefix = f"zeta-exec-{os.getpid()}-"
    launched_as = Path(sys.orig_argv[0])
    original_python = os.environ.pop(_ORIGINAL_PYTHON, None)
    if launched_as.name == "zeta":
        if (
            original_python
            and launched_as.parent.name.startswith(alias_prefix)
            and launched_as == Path(sys._base_executable)
        ):
            sys._base_executable = original_python
            sys.orig_argv[0] = sys.executable
            with suppress(OSError):
                launched_as.unlink()
                launched_as.parent.rmdir()
        return  # Already named, including the second pass after our exec.

    # Only relocate the standalone CPython distributed by uv, inside a venv.
    # Other installs can depend on libraries relative to the executable path.
    with suppress(OSError, ValueError):
        base = Path(sys.base_prefix).resolve(strict=True)
        python_name = f"python{sys.version_info.major}.{sys.version_info.minor}"
        if (
            sys.prefix == sys.base_prefix
            or "PYTHONEXECUTABLE" in os.environ
            or "PYTHONHOME" in os.environ
            or not re.fullmatch(r"cpython-\d+\.\d+\.\d+-macos-(aarch64|x86_64)-none", base.name)
        ):
            return
        source = base / "bin" / python_name
        if Path(sys.executable).resolve(strict=True) != source:
            return
        marker = base / "lib" / python_name / "EXTERNALLY-MANAGED"
        if b"This Python installation is managed by uv" not in marker.read_bytes():
            return

        with tempfile.TemporaryDirectory(prefix=alias_prefix) as directory:
            alias = Path(directory).resolve() / "zeta"
            try:
                os.link(source, alias)
            except OSError:
                shutil.copy(source, alias)
            # Keep the original venv and sys.executable. CPython consumes this
            # launcher variable during startup; it won't leak to child commands.
            env = {
                **os.environ,
                "__PYVENV_LAUNCHER__": sys.executable,
                _ORIGINAL_PYTHON: sys._base_executable,
            }
            os.execve(alias, [str(alias), *sys.argv], env)

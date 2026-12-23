"""Set the name tmux reads from the foreground process of a console script."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import stat
import sys
import tempfile
from contextlib import suppress
from pathlib import Path

_ORIGINAL_PYTHON = "_ZETA_ORIGINAL_PYTHON"
_ALIAS_ROOT_NAME = "process-name"
_TEMP_PREFIX = ".zeta-tmp-"
_UV_CPYTHON_RE = re.compile(r"cpython-\d+\.\d+\.\d+-macos-(aarch64|x86_64)-none")
_ALIAS_DIR_RE = re.compile(r"cpython-\d+\.\d+\.\d+-macos-(aarch64|x86_64)-none-[0-9a-f]{16}")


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


def _zeta_home() -> Path | None:
    value = os.environ.get("ZETA_HOME")
    if value is None:
        return Path.home() / ".zeta"
    if not value.strip():
        return None
    return Path(value).expanduser().absolute()


def _file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _build_key(base: Path, source: Path, source_digest: str) -> str:
    identity = hashlib.sha256(f"{source}\0{source_digest}".encode()).hexdigest()[:16]
    return f"{base.name}-{identity}"


def _alias_matches_source(
    alias: Path, source_stat: os.stat_result, source_digest: str
) -> bool:
    try:
        alias_stat = alias.lstat()
    except OSError:
        return False
    if not stat.S_ISREG(alias_stat.st_mode) or not (alias_stat.st_mode & 0o111):
        return False
    if os.path.samestat(alias_stat, source_stat):
        return True
    if alias_stat.st_size != source_stat.st_size:
        return False
    try:
        return _file_sha256(alias) == source_digest
    except OSError:
        return False


def _materialize_alias(
    alias_dir: Path, source: Path, source_stat: os.stat_result, source_digest: str
) -> Path | None:
    alias = alias_dir / "zeta"
    if _alias_matches_source(alias, source_stat, source_digest):
        return alias

    try:
        os.link(source, alias)
    except FileExistsError:
        if _alias_matches_source(alias, source_stat, source_digest):
            return alias
    except OSError:
        pass
    else:
        if _alias_matches_source(alias, source_stat, source_digest):
            return alias

    fd, tmp_name = tempfile.mkstemp(prefix=_TEMP_PREFIX, dir=alias_dir)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as dst:
            with source.open("rb") as src:
                shutil.copyfileobj(src, dst)
            os.fchmod(dst.fileno(), stat.S_IMODE(source_stat.st_mode) | 0o100)
        try:
            os.link(tmp_path, alias)
        except FileExistsError:
            if not _alias_matches_source(alias, source_stat, source_digest):
                os.replace(tmp_path, alias)
        except OSError:
            os.replace(tmp_path, alias)
    finally:
        with suppress(OSError):
            tmp_path.unlink()

    if _alias_matches_source(alias, source_stat, source_digest):
        return alias
    return None


def _cleanup_old_aliases(alias_root: Path, *, keep_name: str) -> None:
    try:
        entries = list(alias_root.iterdir())
    except OSError:
        return
    for entry in entries:
        if entry.name == keep_name or not _ALIAS_DIR_RE.fullmatch(entry.name):
            continue
        with suppress(OSError):
            if entry.is_symlink() or not entry.is_dir():
                continue
            for child in entry.iterdir():
                if child.name == "zeta" or child.name.startswith(_TEMP_PREFIX):
                    with suppress(OSError):
                        if not child.is_symlink():
                            child.unlink()
            entry.rmdir()


def _name_darwin_process() -> None:
    # Darwin tmux reads the kernel comm field, set from the executable's real
    # basename at exec. Rewriting argv or using a symlink won't change it.
    # Keep the alias at a stable path under ZETA_HOME keyed to the exact
    # uv-managed CPython build so macOS TCC sees one stable binary identity
    # instead of a fresh ephemeral path on every launch.
    launched_as = Path(sys.orig_argv[0])
    original_python = os.environ.pop(_ORIGINAL_PYTHON, None)
    if launched_as.name == "zeta":
        if (
            original_python
            and _ALIAS_DIR_RE.fullmatch(launched_as.parent.name)
            and launched_as.parent.parent.name == _ALIAS_ROOT_NAME
            and launched_as == Path(sys._base_executable)
        ):
            sys._base_executable = original_python
            sys.orig_argv[0] = sys.executable
        return  # Already named, including the second pass after our exec.

    # Only relocate the standalone CPython distributed by uv, inside a venv.
    # Other installs can depend on libraries relative to the executable path.
    # If creating or execing the stable alias fails, do not rename: falling back
    # to an ephemeral temp binary would recreate unstable TCC identities.
    with suppress(OSError, ValueError, RuntimeError):
        base = Path(sys.base_prefix).resolve(strict=True)
        python_name = f"python{sys.version_info.major}.{sys.version_info.minor}"
        if (
            sys.prefix == sys.base_prefix
            or "PYTHONEXECUTABLE" in os.environ
            or "PYTHONHOME" in os.environ
            or not _UV_CPYTHON_RE.fullmatch(base.name)
        ):
            return
        source = base / "bin" / python_name
        if Path(sys.executable).resolve(strict=True) != source:
            return
        marker = base / "lib" / python_name / "EXTERNALLY-MANAGED"
        if b"This Python installation is managed by uv" not in marker.read_bytes():
            return
        zeta_home = _zeta_home()
        if zeta_home is None:
            return

        source_stat = source.stat()
        source_digest = _file_sha256(source)
        key = _build_key(base, source, source_digest)

        zeta_home.mkdir(mode=0o700, parents=True, exist_ok=True)
        run_dir = zeta_home / "run"
        if run_dir.is_symlink():
            return
        run_dir.mkdir(mode=0o700, exist_ok=True)
        if run_dir.is_symlink():
            return

        alias_root = run_dir / _ALIAS_ROOT_NAME
        if alias_root.is_symlink():
            return
        alias_root.mkdir(mode=0o700, exist_ok=True)
        if alias_root.is_symlink():
            return
        alias_root = alias_root.resolve(strict=True)

        alias_dir = alias_root / key
        if alias_dir.is_symlink():
            return
        alias_dir.mkdir(mode=0o700, exist_ok=True)
        if alias_dir.is_symlink():
            return
        alias_dir = alias_dir.resolve(strict=True)

        alias = _materialize_alias(alias_dir, source, source_stat, source_digest)
        if alias is None:
            return
        _cleanup_old_aliases(alias_root, keep_name=key)

        # Keep the original venv and sys.executable. CPython consumes this
        # launcher variable during startup; it won't leak to child commands.
        env = {
            **os.environ,
            "__PYVENV_LAUNCHER__": sys.executable,
            _ORIGINAL_PYTHON: sys._base_executable,
        }
        os.execve(alias, [str(alias), *sys.argv], env)

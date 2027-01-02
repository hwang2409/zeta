"""Set the name tmux reads from the foreground process of a console script."""

from __future__ import annotations

import fcntl
import hashlib
import os
import re
import secrets
import shutil
import stat
import sys
from collections.abc import Callable
from contextlib import ExitStack, suppress
from dataclasses import dataclass
from pathlib import Path

from ..locking import open_created
from ..upgrade import hooks as upgrade_hooks
from ..upgrade.hooks import cli_handoff, cli_startup

_ORIGINAL_PYTHON = "_ZETA_ORIGINAL_PYTHON"
_ALIAS_ROOT_NAME = "process-name"
_LOCK_NAME = ".lock"
_DIGEST_NAME = ".source-digest"
_TEMP_PREFIX = ".zeta-tmp-"
_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
_UV_CPYTHON_RE = re.compile(r"cpython-\d+\.\d+\.\d+-macos-(aarch64|x86_64)-none")
_ALIAS_DIR_RE = re.compile(r"cpython-\d+\.\d+\.\d+-macos-(aarch64|x86_64)-none-[0-9a-f]{16}")
_EXEC_RESTORED = False


@dataclass(frozen=True, slots=True)
class _QualifiedSource:
    source: Path
    source_stat: os.stat_result
    base: Path


# Routes whose parser default is names_process=False. The parser stays the
# authority: a raw argv that may reach one of them, or help, names the process
# only after the parse, as the CLI did before the early exec.
_UNNAMED_ROUTES = frozenset({"inbox"})


def main() -> int:
    # Before host imports: the install fence and the build pin (an inherited
    # handoff stays in the environment and its channel stays open).
    cli_startup()
    name_process: Callable[[], None] | None = _name_console_process
    if sys.platform == "darwin" and _names_before_parse(sys.argv[1:]):
        # The macOS alias exec replaces this image: run it before the CLI
        # imports, so a start does not import zeta twice.
        _name_console_process()
        name_process = None
    from .main import main as run

    # Otherwise the CLI names the process once it has selected the route: the
    # macOS alias writes under the home and re-executes, so a read-only route
    # must skip it. `enter` then runs on every route, in the final image after
    # any alias exec, and consumes an inherited upgrade handoff there.
    return run(name_process=name_process, enter=cli_handoff)


def _names_before_parse(argv: list[str]) -> bool:
    """True only when the raw argv cannot reach an unnamed route or a help exit."""
    for token in argv:
        if token in _UNNAMED_ROUTES or token.startswith("--h"):
            return False
        if token.startswith("-") and not token.startswith("--") and "h" in token:
            return False  # `-h`, or a short-option cluster that may hold it
    return True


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


def _build_key(base: Path, source: Path, source_digest: str) -> str:
    identity = hashlib.sha256(f"{source}\0{source_digest}".encode()).hexdigest()[:16]
    return f"{base.name}-{identity}"


def _restore_after_exec() -> bool:
    launched_as = Path(sys.orig_argv[0])
    original_python = os.environ.pop(_ORIGINAL_PYTHON, None)
    if launched_as.name != "zeta":
        return False
    if (
        original_python
        and _ALIAS_DIR_RE.fullmatch(launched_as.parent.name)
        and launched_as.parent.parent.name == _ALIAS_ROOT_NAME
        and launched_as == Path(sys._base_executable)
    ):
        sys._base_executable = original_python
        sys.orig_argv[0] = sys.executable
    return True


def _no_rename(reason: str, error: Exception | None = None) -> None:
    # Test-only stderr diagnostic. Never print paths or exception messages.
    if os.environ.get("_ZETA_TEST_PROCESS_NAME") == "1":
        detail = ""
        if isinstance(error, OSError) and error.errno is not None:
            detail = f" errno={error.errno}"
        elif isinstance(error, PermissionError):
            detail = " safety_check_failed"
        elif isinstance(error, ValueError):
            detail = " invalid_path"
        elif isinstance(error, RuntimeError):
            detail = " path_resolution_failed"
        with suppress(OSError):
            print(f"zeta process-name fallback: {reason}{detail}", file=sys.stderr)


def _qualify_darwin_source() -> _QualifiedSource | None:
    # Only relocate the standalone CPython distributed by uv, inside a venv.
    # Other installs can depend on libraries relative to the executable path.
    stage = "source.base"
    try:
        base = Path(sys.base_prefix).resolve(strict=True)
        python_name = f"python{sys.version_info.major}.{sys.version_info.minor}"
        if (
            sys.prefix == sys.base_prefix
            or "PYTHONEXECUTABLE" in os.environ
            or "PYTHONHOME" in os.environ
            or not _UV_CPYTHON_RE.fullmatch(base.name)
        ):
            return _no_rename("source.unsupported")
        source = base / "bin" / python_name
        stage = "source.executable"
        if Path(sys.executable).resolve(strict=True) != source:
            return _no_rename("source.wrong_executable")
        marker = base / "lib" / python_name / "EXTERNALLY-MANAGED"
        stage = "source.marker"
        if b"This Python installation is managed by uv" not in marker.read_bytes():
            return _no_rename("source.wrong_marker")
        stage = "source.stat"
        source_stat = source.stat()
    except (OSError, ValueError) as exc:
        return _no_rename(stage, exc)
    return _QualifiedSource(source=source, source_stat=source_stat, base=base)


def _stat_identity(info: os.stat_result) -> str:
    # Any write or metadata change moves st_ctime_ns, which userspace cannot set.
    return (
        f"{info.st_dev} {info.st_ino} {info.st_size} {info.st_mtime_ns} {info.st_ctime_ns}"
    )


def _source_digest(alias_root_fd: int, source: Path, source_stat: os.stat_result) -> str:
    """Digest of ``source``, cached under the alias lock by the source's stat identity."""
    identity = _stat_identity(source_stat)
    with suppress(OSError, UnicodeDecodeError):
        fd = os.open(_DIGEST_NAME, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=alias_root_fd)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if (
                stat.S_ISREG(info.st_mode)
                and info.st_uid == os.geteuid()
                and (info.st_mode & 0o077) == 0
                and info.st_nlink == 1
            ):
                cached_identity, _, digest = stream.read(512).decode().partition("\0")
                if cached_identity == identity and re.fullmatch(r"[0-9a-f]{64}\n", digest):
                    return digest[:-1]
    with source.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        hashed_identity = _stat_identity(os.fstat(stream.fileno()))
    if hashed_identity == identity:
        # Cache only a digest of the exact file the caller stated.
        tmp_name = f"{_TEMP_PREFIX}{os.getpid()}-{secrets.token_hex(8)}"
        try:
            tmp_fd = os.open(
                tmp_name,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
                0o600,
                dir_fd=alias_root_fd,
            )
            with os.fdopen(tmp_fd, "wb") as dst:
                dst.write(f"{identity}\0{digest}\n".encode())
            os.replace(tmp_name, _DIGEST_NAME, src_dir_fd=alias_root_fd, dst_dir_fd=alias_root_fd)
        except OSError:
            pass  # the cache is an optimization; the next start hashes again
        finally:
            with suppress(OSError):
                os.unlink(tmp_name, dir_fd=alias_root_fd)
    return digest


def _enter_private_subdir(stack: ExitStack, parent_fd: int, name: str) -> int:
    created = False
    try:
        fd = os.open(name, _DIR_FLAGS, dir_fd=parent_fd)
    except FileNotFoundError:
        try:
            os.mkdir(name, mode=0o700, dir_fd=parent_fd)
            created = True
        except FileExistsError:
            pass
        fd = os.open(name, _DIR_FLAGS, dir_fd=parent_fd)
    try:
        info = os.fstat(fd)
        if info.st_uid != os.geteuid() or (info.st_mode & 0o077) != 0:
            raise PermissionError(f"private subdirectory {name!r} failed ownership or mode check")
        if created:
            os.fchmod(fd, 0o700)
    except BaseException:
        os.close(fd)
        raise
    stack.callback(os.close, fd)
    return fd


def _acquire_alias_lock(alias_root_fd: int) -> int:
    flags = os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC
    fd = open_created(_LOCK_NAME, flags | os.O_CREAT, 0o600, dir_fd=alias_root_fd)
    try:
        info = os.fstat(fd)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.geteuid()
            or (info.st_mode & 0o077) != 0
            or info.st_nlink != 1
        ):
            raise PermissionError("process-name lock file failed safety check")
        fcntl.flock(fd, fcntl.LOCK_EX)
        return fd
    except BaseException:
        os.close(fd)
        raise


def _alias_matches_source(
    alias_dir_fd: int, source_stat: os.stat_result, source_digest: str
) -> bool:
    try:
        fd = os.open("zeta", os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=alias_dir_fd)
    except OSError:
        return False
    try:
        with os.fdopen(fd, "rb") as stream:
            alias_stat = os.fstat(stream.fileno())
            if (
                not stat.S_ISREG(alias_stat.st_mode)
                or alias_stat.st_uid != os.geteuid()
                or not (alias_stat.st_mode & 0o111)
                or (alias_stat.st_mode & 0o022) != 0
            ):
                return False
            if os.path.samestat(alias_stat, source_stat):
                return True
            if alias_stat.st_size != source_stat.st_size:
                return False
            return hashlib.file_digest(stream, "sha256").hexdigest() == source_digest
    except OSError:
        return False


def _materialize_alias(
    alias_dir_fd: int, source: Path, source_stat: os.stat_result, source_digest: str
) -> bool:
    if _alias_matches_source(alias_dir_fd, source_stat, source_digest):
        return True

    try:
        os.link(source, "zeta", dst_dir_fd=alias_dir_fd)
    except FileExistsError:
        if _alias_matches_source(alias_dir_fd, source_stat, source_digest):
            return True
    except OSError:
        pass
    else:
        if _alias_matches_source(alias_dir_fd, source_stat, source_digest):
            return True

    tmp_name = f"{_TEMP_PREFIX}{os.getpid()}-{secrets.token_hex(8)}"
    tmp_fd = os.open(
        tmp_name,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
        0o700,
        dir_fd=alias_dir_fd,
    )
    try:
        with os.fdopen(tmp_fd, "wb") as dst:
            with source.open("rb") as src:
                shutil.copyfileobj(src, dst)
            os.fchmod(dst.fileno(), 0o700)
        try:
            os.link(tmp_name, "zeta", src_dir_fd=alias_dir_fd, dst_dir_fd=alias_dir_fd)
        except FileExistsError:
            if not _alias_matches_source(alias_dir_fd, source_stat, source_digest):
                os.replace(tmp_name, "zeta", src_dir_fd=alias_dir_fd, dst_dir_fd=alias_dir_fd)
        except OSError:
            os.replace(tmp_name, "zeta", src_dir_fd=alias_dir_fd, dst_dir_fd=alias_dir_fd)
    finally:
        with suppress(OSError):
            os.unlink(tmp_name, dir_fd=alias_dir_fd)

    return _alias_matches_source(alias_dir_fd, source_stat, source_digest)


def _cleanup_old_aliases(alias_root_fd: int, *, keep_name: str) -> None:
    try:
        entries = os.listdir(alias_root_fd)
    except OSError:
        return
    uid = os.geteuid()
    for name in entries:
        if name == keep_name or not _ALIAS_DIR_RE.fullmatch(name):
            continue
        with suppress(OSError):
            entry_fd = os.open(name, _DIR_FLAGS, dir_fd=alias_root_fd)
            try:
                entry_info = os.fstat(entry_fd)
                if entry_info.st_uid != uid or (entry_info.st_mode & 0o077) != 0:
                    continue
                for child in os.listdir(entry_fd):
                    if child == "zeta" or child.startswith(_TEMP_PREFIX):
                        with suppress(OSError):
                            child_info = os.stat(child, dir_fd=entry_fd, follow_symlinks=False)
                            if stat.S_ISREG(child_info.st_mode) and child_info.st_uid == uid:
                                os.unlink(child, dir_fd=entry_fd)
            finally:
                os.close(entry_fd)
            os.rmdir(name, dir_fd=alias_root_fd)


def _alias_path_matches_fd(alias_path: Path, alias_dir_fd: int) -> bool:
    return os.path.samestat(
        os.stat(alias_path.parent, follow_symlinks=False), os.fstat(alias_dir_fd)
    ) and os.path.samestat(
        os.stat(alias_path, follow_symlinks=False),
        os.stat("zeta", dir_fd=alias_dir_fd, follow_symlinks=False),
    )


def _publish_stable_alias(qualified: _QualifiedSource) -> tuple[Path, int] | None:
    from .._unix_permissions import Absent, UnsafeDirectory, private_dir

    # If creating or validating the stable alias fails (including an unsafe ZETA_HOME),
    # do not rename and do not mutate: falling back to an ephemeral temp binary would
    # recreate unstable TCC identities, and unsafe homes must reach normal refusal intact.
    lock_fd = -1
    stage = "home.path"
    try:
        zeta_home = _zeta_home()
        if zeta_home is None:
            return _no_rename("home.disabled")
        with ExitStack() as stack:
            stage = "home.verify"
            directory = private_dir(zeta_home, create=False)
            if isinstance(directory, Absent):
                return _no_rename("home.absent")
            home_fd = stack.enter_context(directory).fd
            stage = "alias.run"
            run_fd = _enter_private_subdir(stack, home_fd, "run")
            stage = "alias.root"
            alias_root_fd = _enter_private_subdir(stack, run_fd, _ALIAS_ROOT_NAME)
            stage = "alias.lock"
            lock_fd = _acquire_alias_lock(alias_root_fd)
            stage = "source.digest"
            source_digest = _source_digest(
                alias_root_fd, qualified.source, qualified.source_stat
            )
            key = _build_key(qualified.base, qualified.source, source_digest)
            stage = "alias.build"
            alias_dir_fd = _enter_private_subdir(stack, alias_root_fd, key)
            stage = "alias.materialize"
            if not _materialize_alias(
                alias_dir_fd, qualified.source, qualified.source_stat, source_digest
            ):
                return _no_rename("alias.materialize_mismatch")
            _cleanup_old_aliases(alias_root_fd, keep_name=key)
            stage = "alias.resolve"
            alias_path = (
                zeta_home.resolve(strict=True) / "run" / _ALIAS_ROOT_NAME / key / "zeta"
            )
            stage = "alias.verify"
            if not _alias_path_matches_fd(alias_path, alias_dir_fd):
                return _no_rename("alias.path_mismatch")
            result = (alias_path, lock_fd)
            lock_fd = -1  # Hand off O_CLOEXEC lock fd to _exec_alias.
            return result
    except UnsafeDirectory as exc:
        return _no_rename(f"home.verify.{exc.kind}")
    except (OSError, ValueError, RuntimeError) as exc:
        return _no_rename(stage, exc)
    finally:
        if lock_fd != -1:
            os.close(lock_fd)


def _exec_alias(alias: Path, lock_fd: int) -> None:
    # Keep the original venv and sys.executable. CPython consumes this launcher
    # variable during startup; it won't leak to child commands. The O_CLOEXEC lock
    # stays held until execve commits to the new binary, then closes atomically.
    env = {
        **os.environ,
        "__PYVENV_LAUNCHER__": sys.executable,
        _ORIGINAL_PYTHON: sys._base_executable,
    }
    try:
        os.execve(alias, [str(alias), *sys.argv], env)
    except OSError as exc:
        if upgrade_hooks.HANDOFF_ENV not in os.environ:
            raise
        # An upgrade relaunch keeps running unnamed: its handoff is still in this image.
        from ..upgrade import _fallback, _launch

        _no_rename("alias.exec", exc)
        _fallback.record(_launch._home(), None, "alias_exec", exc)
    finally:
        os.close(lock_fd)


def _home_storage_admitted(zeta_home: Path) -> bool:
    from .._unix_permissions import UnsafeDirectory
    from ..storage_format import StorageFormatError, verify

    try:
        verify(zeta_home)
    except UnsafeDirectory as exc:
        _no_rename(f"home.verify.{exc.kind}")
        return False
    except StorageFormatError:
        _no_rename("home.storage_unadmitted")
        return False
    except OSError as exc:
        _no_rename("home.storage_verify", exc)
        return False
    return True


def _name_darwin_process() -> None:
    # Darwin tmux reads the kernel comm field, set from the executable's real
    # basename at exec. Rewriting argv or using a symlink won't change it.
    # Keep the alias at a stable path under ZETA_HOME keyed to the exact
    # uv-managed CPython build so macOS TCC sees one stable binary identity.
    # Never write into an unadmitted home: only publish here when the home
    # already passes read-only storage-format verification; fresh/empty homes
    # defer alias publication until after open_writer admits them.
    global _EXEC_RESTORED
    if _restore_after_exec():
        _EXEC_RESTORED = True
        return
    _EXEC_RESTORED = False
    qualified = _qualify_darwin_source()
    if qualified is None:
        return
    zeta_home = _zeta_home()
    if zeta_home is None:
        _no_rename("home.disabled")
        return
    if not _home_storage_admitted(zeta_home):
        return
    published = _publish_stable_alias(qualified)
    if published is None:
        return
    alias, lock_fd = published
    _exec_alias(alias, lock_fd)


def ensure_darwin_process_name_after_admission(home: Path) -> None:
    """Admit ``home`` via storage_format and exec the stable macOS alias if not yet renamed.

    Called by console surfaces after pre-writer checks and before creating sessions
    or binding transports, so empty/missing homes still get a stable TCC identity and
    ``zeta`` process name while refused homes are never mutated.
    """
    global _EXEC_RESTORED
    if (
        _EXEC_RESTORED
        or upgrade_hooks._startup is not None  # a consumed upgrade handoff would not survive the exec
        or sys.platform != "darwin"
        or Path(sys.argv[0]).name != "zeta"
        or sys.argv != sys.orig_argv[1:]
    ):
        return
    if _restore_after_exec():
        _EXEC_RESTORED = True
        return
    qualified = _qualify_darwin_source()
    if qualified is None:
        return
    zeta_home = _zeta_home()
    if zeta_home is None:
        _no_rename("home.disabled")
        return
    from .._unix_permissions import UnsafeDirectory
    from ..storage_format import open_writer

    try:
        with open_writer(home):
            pass
    except UnsafeDirectory as exc:
        _no_rename(f"home.verify.{exc.kind}")
        return
    published = _publish_stable_alias(qualified)
    if published is None:
        return
    alias, lock_fd = published
    _exec_alias(alias, lock_fd)

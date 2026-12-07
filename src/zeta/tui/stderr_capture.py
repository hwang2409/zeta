"""Capture incidental TUI stderr without writing it to the terminal."""

from __future__ import annotations

import asyncio
import fcntl
import logging
import os
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from prompt_toolkit.patch_stdout import patch_stdout

from .. import storage_format
from ..core.gc_policy import tui_heap_policy
from ..core.session import env_home

_TUI_STDERR_MAX_BYTES = 50 * 1024 * 1024
_TUI_STDERR_TEMP_MAX_AGE_NS = 60 * 60 * 1_000_000_000
_SETUP = False
_LOCK_FD: int | None = None
_TERMINAL_FD: int | None = None
_HOOKS: tuple[Any, Any] | None = None
# Log lines reach stderr through logging.lastResort; a UTC stamp orders them in the capture.
_STAMPED = logging.Formatter("%(asctime)s %(message)s", "%Y-%m-%dT%H:%M:%SZ")
_STAMPED.converter = time.gmtime


def _stamped(hook: Any) -> Any:
    def write_header_then(*args: Any) -> None:
        # The stamp is optional; the traceback the hook writes is not.
        try:
            sys.stderr.write(time.strftime("--- %Y-%m-%dT%H:%M:%SZ ---\n", time.gmtime()))
        except (AttributeError, OSError, ValueError):  # None at shutdown, or closed
            pass
        hook(*args)

    return write_header_then


def _stamp_tracebacks() -> None:
    global _HOOKS
    if _HOOKS is None:
        _HOOKS = (threading.excepthook, sys.unraisablehook)
        threading.excepthook = _stamped(_HOOKS[0])
        sys.unraisablehook = _stamped(_HOOKS[1])
        logging.lastResort.setFormatter(_STAMPED)


def _unstamp_tracebacks() -> None:
    global _HOOKS
    if _HOOKS is not None:
        threading.excepthook, sys.unraisablehook = _HOOKS
        _HOOKS = None
        logging.lastResort.setFormatter(None)


class CaptureInstallError(RuntimeError):
    def __init__(self, path: Path) -> None:
        super().__init__(str(path))
        self.path = path


def _log_path(directory: Path) -> Path:
    return directory / f"{time.time_ns()}-{os.getpid()}.log"


def _retain_logs(directory: Path) -> None:
    now_ns = time.time_ns()
    for temp in directory.glob(".*.tmp"):
        try:
            fd = os.open(temp, os.O_RDONLY | os.O_NOFOLLOW)
            try:
                # never lock a fresh temp: its owner's own non-blocking lock would fail
                stale = now_ns - os.fstat(fd).st_mtime_ns > _TUI_STDERR_TEMP_MAX_AGE_NS
                if stale:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    locked = os.fstat(fd)
                    try:
                        current = os.stat(temp, follow_symlinks=False)
                    except OSError:
                        continue
                    if (locked.st_dev, locked.st_ino) == (current.st_dev, current.st_ino):
                        os.unlink(temp)
            finally:
                os.close(fd)
        except OSError:
            continue
    candidates: list[tuple[Path, os.stat_result]] = []
    try:
        for path in directory.glob("*.log"):
            try:
                candidates.append((path, os.stat(path, follow_symlinks=False)))
            except OSError:
                continue
    except OSError:
        return
    candidates.sort(key=lambda item: item[1].st_mtime_ns)
    total = sum(stat.st_size for _, stat in candidates)
    if total <= _TUI_STDERR_MAX_BYTES:
        return
    for path, candidate in candidates:
        if total <= _TUI_STDERR_MAX_BYTES:
            break
        fd: int | None = None
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locked = os.fstat(fd)
            current = os.stat(path, follow_symlinks=False)
            if (locked.st_dev, locked.st_ino) != (current.st_dev, current.st_ino):
                continue
            os.unlink(path)
            total -= candidate.st_size
        except OSError:
            continue
        finally:
            if fd is not None:
                os.close(fd)


def _open_capture(path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(path.parent, 0o700)
    temp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    fd = os.open(
        temp_path,
        os.O_CREAT | os.O_EXCL | os.O_APPEND | os.O_WRONLY | os.O_NOFOLLOW,
        0o600,
    )
    try:
        os.fchmod(fd, 0o600)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        published = path
        for suffix in range(100):
            if suffix:
                published = path.with_name(f"{path.stem}-{suffix}{path.suffix}")
            try:
                os.link(temp_path, published)
                break
            except FileExistsError:
                continue
        else:
            raise FileExistsError(path)
        os.unlink(temp_path)
        _retain_logs(path.parent)
    except BaseException:
        try:
            os.unlink(temp_path)
        except FileNotFoundError:
            pass
        os.close(fd)
        raise
    return fd


def _restore() -> None:
    global _SETUP, _LOCK_FD
    _unstamp_tracebacks()
    if _TERMINAL_FD is not None:
        try:
            os.dup2(_TERMINAL_FD, 2)
        except OSError:
            pass
    if _LOCK_FD is not None:
        try:
            fcntl.flock(_LOCK_FD, fcntl.LOCK_UN)
            os.close(_LOCK_FD)
        except OSError:
            pass
        _LOCK_FD = None
    _SETUP = False


def write_terminal(message: str) -> None:
    fd = _TERMINAL_FD
    if fd is None:
        print(message, file=sys.stderr, flush=True)
        return
    try:
        os.write(fd, (message + "\n").encode())
    except OSError:
        pass


def restore_stderr_for_cli() -> None:
    _restore()


def run_tui_session(
    app: Any, args: Any, run_tui: Any, owner: Any | None = None
) -> tuple[bool, bool]:
    async def run() -> tuple[bool, bool]:
        from ..runtime.update_notice import start_tui_update_notice

        start_tui_update_notice()
        if owner is not None:
            owner.start()
        try:
            return await run_tui(app, args)
        finally:
            if owner is not None:
                await owner.stop()

    # a raw line would corrupt the screen the TUI owns: send notices to the log meanwhile
    sink, storage_format.NOTICE_SINK = storage_format.NOTICE_SINK, None
    try:
        with patch_stdout(raw=True), tui_heap_policy():
            # prompt_toolkit temporarily proxies stderr to the terminal; incidental
            # diagnostics must keep using the already redirected descriptor.
            sys.stderr = sys.__stderr__
            return asyncio.run(run())
    finally:
        storage_format.NOTICE_SINK = sink


def run_tui_lifecycle(args: Any, lifecycle: Any) -> tuple[int, str | None]:
    if sys_isatty():
        try:
            _setup()
        except CaptureInstallError as exc:
            print(
                f"zeta: could not start TUI; stderr log unavailable: {exc.path}",
                file=sys.stderr,
            )
            return 1, None
        return lifecycle(args)
    return lifecycle(args)


def sys_isatty() -> bool:
    return os.isatty(0) and os.isatty(1)


def _setup() -> None:
    global _SETUP, _TERMINAL_FD, _LOCK_FD
    if _SETUP:
        return
    primary = env_home() / "logs" / "tui-stderr"
    path = _log_path(primary)
    terminal_fd: int | None = None
    log_fd: int | None = None
    try:
        terminal_fd = os.dup(2)
        try:
            log_fd = _open_capture(path)
        except OSError:
            fallback = Path(tempfile.gettempdir()) / "zeta-tui-stderr"
            path = _log_path(fallback)
            log_fd = _open_capture(path)
        os.dup2(log_fd, 2)
        _TERMINAL_FD = terminal_fd
        _LOCK_FD = log_fd
        _SETUP = True
        storage_format.NOTICE_SINK = write_terminal
        _stamp_tracebacks()
    except BaseException as exc:
        if log_fd is not None:
            os.close(log_fd)
        if terminal_fd is not None:
            os.close(terminal_fd)
        raise CaptureInstallError(path) from exc


@contextmanager
def stderr_to_log() -> Iterator[None]:
    _setup()
    yield

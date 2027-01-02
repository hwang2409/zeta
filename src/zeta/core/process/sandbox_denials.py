"""Denials of a child's OS write sandbox: the darwin kernel-report monitor and the stderr fallback.

Every sandboxed spawn carries its own token (``SeatbeltSandbox.token``); the kernel tags each
denial report of that spawn with it. One ``log stream`` per zeta process reads the reports
that carry this process's nonce in a reader thread, so no event loop ever blocks on it and
the stream outlives any one loop. A spawn first waits until the stream prints its
``Filtering the log data`` header (max 2 s); at command exit, a fence write under the same
profile is denied with the same token, and the reports of one token arrive in order, so
seeing the fence report means every earlier report of the command was read (max 200 ms).
Reports after the fence are not attributed (a detached survivor keeps the token).

When the stream cannot start, never prints its header, or dies, detection falls back to a
classifier over the captured stderr (``source: "stderr"``; surfaces say "probable").
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import stat
import subprocess
import sys
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import IO, Literal, Protocol

from .os_sandbox import TOKEN_PREFIX, SeatbeltSandbox

logger = logging.getLogger(__name__)

MAX_DENIALS = 20
MAX_PATH_BYTES = 512
HEADER_TIMEOUT = 2.0
FENCE_TIMEOUT = 0.2
IDLE_STOP = 30.0
_LINE_LIMIT = 65_536
_HEADER = b"Filtering the log data"
_REPORT = re.compile(r"Sandbox: (?P<process>.+?)\((?P<pid>\d+)\) deny\((?P<count>\d+)\) (?P<op>\S+)(?: (?P<path>.*))?")
_DENIED = ("Operation not permitted", "Permission denied", "Read-only file system")
_QUOTED = re.compile("'([^'\\n]+)'|\"([^\"\\n]+)\"")
_ABSOLUTE = re.compile(r"""(?:^|[\s(=])(/[^\s:'"]+)()""")
_BEFORE_ERROR = re.compile(r"(?:^|\s)([^\s:'\"]+): (?:" + "|".join(_DENIED) + ")()")
_PROGRAM = re.compile(r"(?:\S*/)?([a-z][\w.+-]*): ")
_NOT_PROGRAMS = {"error", "fatal", "warning"}
_NESTED_EXIT_CODES = {71, 133}
_NESTED_STDERR = ("sandbox_apply: Operation not permitted", "sandbox initialization failed")
NESTED_SANDBOX_HINT = (
    "a program that applies its own macOS sandbox cannot run inside the child sandbox; use its "
    "no-sandbox option (Chromium: --no-sandbox; SwiftPM: --disable-sandbox)."
)
_SETUID_STDERR = "Cannot run while sandboxed"
_SETUID_EPERM = re.compile(r"(?:^|\s)(/[^\s:'\"]+): Operation not permitted")
SETUID_SANDBOX_HINT = (
    "setuid programs (sudo, login, su) and `log` cannot run inside the child sandbox; "
    "ps and top work; ask the parent to run the command if you need it."
)
Source = Literal["kernel", "stderr"]


@dataclass(slots=True)
class _Tally:
    """At most ``MAX_DENIALS`` distinct (operation, path) pairs; reports past that are counted."""

    items: dict[tuple[str, str], dict[str, object]] = field(default_factory=dict)
    dropped: int = 0

    def add(self, op: str, path: str, process: str | None, count: int = 1) -> None:
        path = _bounded_path(path)
        if (item := self.items.get((op, path))) is not None:
            item["count"] = int(item["count"]) + count  # type: ignore[call-overload]
        elif len(self.items) < MAX_DENIALS:
            self.items[(op, path)] = {"op": op, "path": path, "process": process, "count": count}
        else:
            self.dropped += 1


def _bounded_path(path: str) -> str:
    encoded = path.encode(errors="replace")
    return path if len(encoded) <= MAX_PATH_BYTES else encoded[:MAX_PATH_BYTES].decode(errors="ignore")


@dataclass(frozen=True, slots=True)
class SandboxDenials:
    """The denials of one sandboxed command."""

    source: Source
    denials: tuple[dict[str, object], ...] = ()
    dropped: int = 0
    complete: bool = True

    @property
    def total(self) -> int:
        return len(self.denials) + self.dropped

    def wire(self) -> dict[str, object]:
        return {
            "source": self.source,
            "denials": [dict(item) for item in self.denials],
            "dropped": self.dropped,
            "complete": self.complete,
        }

    def log_lines(self) -> list[str]:
        """One task-log line per denial (background tasks)."""

        verb = "denied" if self.source == "kernel" else "probably denied"
        lines = [
            f"[zeta sandbox] {verb} {item['op']} {item['path']}" + (f" ({item['process']})" if item["process"] else "")
            for item in self.denials
        ]
        if self.dropped:
            lines.append(f"[zeta sandbox] {self.dropped} more denials not listed")
        return lines


def _from_tally(source: Source, tally: _Tally, *, complete: bool) -> SandboxDenials:
    return SandboxDenials(source, tuple(tally.items.values()), tally.dropped, complete)


def parse_report(message: str) -> tuple[str, str, str | None, str, int] | None:
    """``(token, op, path, process, count)`` from one kernel report, or ``None`` for other lines."""

    first, _, rest = message.partition("\n")
    token = next((line.strip() for line in rest.splitlines() if line.strip().startswith(TOKEN_PREFIX)), None)
    match = _REPORT.match(first.strip())
    if token is None or match is None:
        return None
    return token, match["op"], match["path"], match["process"], int(match["count"])


def classify_stderr(text: str, cwd: str, rejects: Callable[[str], bool]) -> SandboxDenials:
    """Probable denials from error lines whose path the scope rejects. Blocking (realpath)."""

    tally = _Tally()
    for line in text.splitlines():
        if not any(phrase in line for phrase in _DENIED):
            continue
        process = match[1] if (match := _PROGRAM.match(line)) and match[1] not in _NOT_PROGRAMS else None
        candidates = [*_QUOTED.findall(line), *_ABSOLUTE.findall(line), *_BEFORE_ERROR.findall(line)]
        for candidate in dict.fromkeys(next(part for part in found if part) for found in candidates):
            if candidate == process:
                continue
            path = os.path.normpath(os.path.join(cwd, candidate))
            if rejects(path):
                tally.add("file-write", path, process)
    return _from_tally("stderr", tally, complete=True)


def nested_sandbox(exit_code: int, stderr: str) -> bool:
    """A program that applies its own macOS sandbox failed inside the child sandbox (M1)."""

    return exit_code in _NESTED_EXIT_CODES or any(text in stderr for text in _NESTED_STDERR)


def _is_setuid_file(path: str) -> bool:
    try:
        mode = os.stat(path).st_mode
    except OSError:
        return False
    return stat.S_ISREG(mode) and bool(mode & (stat.S_ISUID | stat.S_ISGID))


def setuid_sandbox(stderr: str) -> bool:
    """A setuid/setgid program or ``log`` failed inside the child Seatbelt sandbox. Blocking (stat)."""

    if _SETUID_STDERR in stderr:
        return True
    paths = dict.fromkeys(match[1] for match in _SETUID_EPERM.finditer(stderr))
    return any(_is_setuid_file(path) for path in paths)


def sandbox_hints(exit_code: int, stderr: str) -> tuple[str, ...]:
    """Model-facing hints for a Seatbelt run (nested sandbox, setuid/log). Blocking (stat)."""

    hints = []
    if nested_sandbox(exit_code, stderr):
        hints.append(NESTED_SANDBOX_HINT)
    if setuid_sandbox(stderr):
        hints.append(SETUID_SANDBOX_HINT)
    return tuple(hints)


class _Timer(Protocol):
    def cancel(self) -> None: ...


def _start_timer(seconds: float, callback: Callable[[], None]) -> _Timer:
    timer = threading.Timer(seconds, callback)
    timer.daemon = True
    timer.start()
    return timer


@dataclass(slots=True)
class DenialWatch:
    loop: asyncio.AbstractEventLoop
    fenced: asyncio.Event
    fence: str
    tally: _Tally = field(default_factory=_Tally)
    seen: bool = False  # the fence report was read; written under the monitor lock


class DenialMonitor:
    """One ``log stream`` for this zeta process; started on demand, stopped when idle."""

    def __init__(
        self,
        command: Sequence[str] | None = None,
        *,
        timer: Callable[[float, Callable[[], None]], _Timer] = _start_timer,
        header_timeout: float = HEADER_TIMEOUT,
        fence_timeout: float = FENCE_TIMEOUT,
    ) -> None:
        self._command = tuple(command) if command is not None else (
            "/usr/bin/log", "stream", "--style", "ndjson",
            "--predicate", f'eventMessage CONTAINS "{TOKEN_PREFIX}"',
        )
        self._timer = timer
        self.header_timeout = header_timeout
        self.fence_timeout = fence_timeout
        self.dead = False
        self._lock = threading.Lock()
        self._process: subprocess.Popen[bytes] | None = None
        self._ready = threading.Event()
        self._header_waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = []
        self._watches: dict[str, DenialWatch] = {}
        self._idle_timer: _Timer | None = None
        self._starting = False
        self._reader: threading.Thread | None = None
        self.starts = 0

    @property
    def running(self) -> bool:
        return self._process is not None

    async def watch(self, payload: SeatbeltSandbox) -> DenialWatch | None:
        """Register one spawn's token once the stream is ready; ``None`` means use the classifier."""

        loop = asyncio.get_running_loop()
        ready = asyncio.Event()
        with self._lock:
            if self.dead:
                return None
            if self._idle_timer is not None:
                self._idle_timer.cancel()
                self._idle_timer = None
            watch = DenialWatch(loop, asyncio.Event(), payload.fence)
            self._watches[payload.token] = watch
            if self._ready.is_set():
                ready.set()
            else:
                self._header_waiters.append((loop, ready))
            start = self._process is None and not self._starting
            self._starting = self._starting or start
        try:
            if start:
                await asyncio.to_thread(self._start)
            try:
                await asyncio.wait_for(ready.wait(), self.header_timeout)
            except TimeoutError:
                logger.warning(
                    "sandbox denial monitor: no log stream header in %.1fs; using stderr", self.header_timeout,
                )
                await asyncio.to_thread(self._fail)
        except BaseException:  # cancelled while starting: a kept token would block the idle stop forever
            self._unwatch(payload.token)
            raise
        if self.dead:
            self._unwatch(payload.token)
            return None
        return watch

    async def finish(self, payload: SeatbeltSandbox, watch: DenialWatch) -> SandboxDenials:
        """Write the fence, wait for its report (bounded), and return this spawn's denials."""

        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.fence_timeout
        try:
            fence = await asyncio.create_subprocess_exec(
                *payload.fence_argv(),
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        except OSError:
            fence = None
        try:
            if fence is not None:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(watch.fenced.wait(), max(0.0, deadline - loop.time()))
        finally:
            self._unwatch(payload.token)
            if fence is not None:
                if fence.returncode is None:
                    with contextlib.suppress(ProcessLookupError):
                        fence.kill()
                await fence.wait()
        with self._lock:
            complete = watch.seen
        return _from_tally("kernel", watch.tally, complete=complete)

    def discard(self, token: str) -> None:
        """Forget a spawn that ended without ``finish`` (cancelled or failed)."""

        self._unwatch(token)

    def _unwatch(self, token: str) -> None:
        with self._lock:
            self._watches.pop(token, None)
            if self._watches or self._process is None or self.dead:
                return
            if self._idle_timer is not None:
                self._idle_timer.cancel()
            self._idle_timer = self._timer(IDLE_STOP, self._stop_if_idle)

    def _start(self) -> None:
        # The shell wrapper ends the stream when zeta's end of its stdin closes, so a crashed
        # zeta leaves no stream behind; it closes its own stdout so the reader sees the stream's EOF.
        argv = ("/bin/sh", "-c", '"$@" & exec >&-; read _; kill $! 2>/dev/null', "sh", *self._command)
        try:
            process = subprocess.Popen(
                argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, close_fds=True,
            )
        except OSError as exc:
            logger.warning("sandbox denial monitor: log stream did not start: %s", exc)
            self._fail()  # marks it dead and clears `_starting` in one block, so no watch() starts a second stream
            return
        reader = threading.Thread(target=self._read, args=(process,), name="zeta-sandbox-denials", daemon=True)
        # One block: a watch() between clearing `_starting` and setting `_process` would start a second stream.
        with self._lock:
            self._process = process
            self._reader = reader
            self.starts += 1
            self._starting = False
            if not self._watches and self._idle_timer is None:  # its watch was cancelled during the start
                self._idle_timer = self._timer(IDLE_STOP, self._stop_if_idle)
        reader.start()

    def _read(self, process: subprocess.Popen[bytes]) -> None:
        stream = process.stdout
        assert stream is not None
        header = False
        for line in _bounded_lines(stream):
            with self._lock:
                if self._process is not process:  # stopped: a newer stream owns the reports
                    break
            if header:
                self._route(line)
            elif line.startswith(_HEADER):
                header = True
                self._mark_ready()
        with self._lock:
            ended = self._process is process
        if ended:  # the stream ended on its own
            logger.warning("sandbox denial monitor: log stream ended; using stderr")
            self._fail()
        with contextlib.suppress(OSError):
            stream.close()

    def _route(self, line: bytes) -> None:
        try:
            message = json.loads(line).get("eventMessage")
        except (ValueError, AttributeError):
            return
        if not isinstance(message, str) or (report := parse_report(message)) is None:
            return
        token, op, path, process, count = report
        with self._lock:
            watch = self._watches.get(token)
            if watch is None or watch.seen:
                return
            if path == watch.fence:
                watch.seen = True
                with contextlib.suppress(RuntimeError):  # the loop closed
                    watch.loop.call_soon_threadsafe(watch.fenced.set)
                return
            watch.tally.add(op, path or "", process, count)

    def _mark_ready(self) -> None:
        with self._lock:
            self._ready.set()
            waiters, self._header_waiters = self._header_waiters, []
        for loop, event in waiters:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(event.set)

    def _stop_if_idle(self) -> None:
        with self._lock:
            if self._watches or self._process is None:
                return
            process, self._process = self._process, None
            self._idle_timer = None
            self._ready.clear()
        _reap(process)

    def close(self) -> None:
        """Stop the stream for good and join its reader (blocking; never on an event loop)."""

        self._fail()
        if (reader := self._reader) is not None and reader is not threading.current_thread():
            reader.join(timeout=5)

    def _fail(self) -> None:
        with self._lock:
            self.dead = True
            self._starting = False
            process, self._process = self._process, None
            waiters, self._header_waiters = self._header_waiters, []
            if self._idle_timer is not None:
                self._idle_timer.cancel()
                self._idle_timer = None
        for loop, event in waiters:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(event.set)
        if process is not None:
            _reap(process)


def _bounded_lines(stream: IO[bytes]):
    """Lines of at most ``_LINE_LIMIT`` bytes; a longer line is skipped whole."""

    skipping = False
    while line := stream.readline(_LINE_LIMIT):
        if not line.endswith(b"\n"):
            skipping = True
            continue
        if skipping:
            skipping = False
            continue
        yield line


def _reap(process: subprocess.Popen[bytes]) -> None:
    """Stop the stream (blocking, never on an event loop): close its stdin, then wait.

    The reader thread owns and closes stdout.
    """

    with contextlib.suppress(OSError):
        if process.stdin is not None:
            process.stdin.close()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


_monitor: DenialMonitor | None = None


def denial_monitor() -> DenialMonitor | None:
    """The one monitor of this zeta process (darwin only; other platforms use the classifier)."""

    global _monitor
    if sys.platform != "darwin":
        return None
    if _monitor is None:
        _monitor = DenialMonitor()
    return _monitor

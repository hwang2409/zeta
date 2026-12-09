"""One disposable first-use attempt. Only product terminal/RPC output is proof.

Usage: uv run python scripts/first_use_runner.py --scenario native-child-cancel
       --evidence /absolute/new/directory
       (agy-real also needs --agy-command /resolved/agy --protect-pid N)
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import fcntl
import hashlib
import json
import math
import os
import pty
import pwd
import re
import select
import shutil
import signal
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import termios
import threading
import traceback
import tty
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from enum import Enum, StrEnum
from pathlib import Path
from typing import Any

# Same bounds as tests/support/{processes,server_client}.py. Cancellation
# confirmation itself is owned by zeta.agent.background_owner, not this runner.
STARTUP_TIMEOUT = REQUEST_TIMEOUT = 30.0
# The product imports zeta before its handshake; slow macOS runners need the full bound (ZETA-179).
IMPORT_TIMEOUT = 30.0
SHUTDOWN_TIMEOUT = 10.0
TAIL = 64 * 1024
CAPTURE = 256 * 1024
JOURNAL = 1024 * 1024
MODEL = "qwen3:4b"
LOOPBACK = "127.0.0.1"
SYSTEM_PATH = "/usr/bin:/bin:/usr/sbin:/sbin"
SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
_RUN_LOCK = threading.Lock()


class Surface(StrEnum):
    TUI = "tui"
    SERVE = "serve"


class Source(StrEnum):
    TUI = "tui_text"
    STATUS = "serve_status"
    CHILD_LIST = "serve_child_list"
    CHILD_EVENTS = "serve_child_events"
    CHILD_HISTORY = "serve_child_history"
    SESSION_HISTORY = "serve_session_history"


class Stage(StrEnum):
    PREFLIGHT = "preflight"
    STARTUP = "startup"
    TUI = "tui"
    SERVE = "serve"
    CANCEL = "cancel"
    SHUTDOWN = "shutdown"
    CLEANUP = "cleanup"
    FINALIZE = "evidence_finalize"


class Terminal(StrEnum):
    CANCELED = "canceled"
    COMPLETED = "completed"
    FAILED = "failed"


class RunnerError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class Observation:
    source: Source
    value: str | dict[str, Any]
    _witness: object | None = None

    def record(self) -> dict[str, Any]:
        return {"source": self.source, "value": self.value}


class _WaitError(RunnerError):
    def __init__(self, expectation: str, last: Observation | None, cause: BaseException):
        self.expectation, self.last = expectation, last
        super().__init__(f"expected {expectation}: {str(cause) or type(cause).__name__}")


@dataclass(slots=True)
class _Wait:
    last: Observation | None = None

    def seen(self, observation: Observation) -> Observation:
        self.last = observation
        return observation


@contextlib.asynccontextmanager
async def _wait(runtime: _Runtime, stage: Stage, expectation: str, timeout: float):
    wait = _Wait()
    try:
        runtime.evidence.enter(stage)
        async with asyncio.timeout(timeout):
            yield wait
    except (asyncio.CancelledError, OSError, ValueError, TypeError, KeyError, RunnerError, subprocess.SubprocessError) as exc:
        raise _WaitError(expectation, wait.last, exc) from exc


@dataclass(frozen=True, slots=True)
class Reply:
    text: str = ""
    tool: str = ""
    arguments: dict[str, Any] | None = None
    hold: bool = False


@dataclass(frozen=True, slots=True)
class Chat:
    messages: tuple[dict[str, Any], ...]


@dataclass(frozen=True, slots=True)
class Scenario:
    name: str
    surfaces: frozenset[Surface]
    required_assertions: tuple[Enum, ...]
    provider: Callable[[Chat], Reply]
    journey: Callable[[RunContext, TuiObserver | ServeObserver], Awaitable[None]]
    prepare: Callable[[RunContext], None] | None = None
    sandbox: bool = True  # loopback-only seatbelt around the product and every descendant
    protect: int | None = None  # unrelated PID that must keep its identity across the run


@dataclass(frozen=True, slots=True)
class RunResult:
    verdict: str
    terminal_reason: str
    claimed: bool


def _json(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=True, sort_keys=True, allow_nan=False) + "\n").encode()


_SECRETS = (
    (re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), "<email>"),
    (re.compile(r"ya29\.[\w-]+|1//[\w-]{20,}|AIza[\w-]{35}|eyJ[\w-]+\.[\w-]+\.[\w-]+|(?i:bearer)\s+\S+"), "<token>"),
)


def _redact(value: Any, home: str) -> tuple[Any, int]:
    """Evidence copy with the real home as `~` and email/token shapes masked, plus the replacement count."""
    if isinstance(value, str):
        value, count = re.subn(re.escape(home) + r"(?![\w.-])", "~", value)
        for pattern, mark in _SECRETS:
            value, found = pattern.subn(mark, value)
            count += found
        return value, count
    if isinstance(value, dict):
        items = {key: _redact(item, home) for key, item in value.items()}
        return {key: item for key, (item, _) in items.items()}, sum(count for _, count in items.values())
    if isinstance(value, (list, tuple)):
        items = [_redact(item, home) for item in value]
        return [item for item, _ in items], sum(count for _, count in items)
    return value, 0


def _object(raw: bytes) -> dict[str, Any]:
    def pairs(items):
        value = dict(items)
        if len(value) != len(items):
            raise ValueError("duplicate JSON field")
        return value

    def invalid(name):
        raise ValueError(f"invalid JSON constant: {name}")

    value = json.loads(raw.decode("utf-8"), object_pairs_hook=pairs, parse_constant=invalid)
    if not isinstance(value, dict):
        raise TypeError("expected a JSON object")
    return value


def _sync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write(path: Path, data: bytes, *, append: bool = False) -> None:
    flags = os.O_APPEND if append else os.O_CREAT | os.O_EXCL
    fd = os.open(path, os.O_WRONLY | os.O_NOFOLLOW | flags, 0o600)
    try:
        if os.write(fd, data) != len(data):
            raise OSError("short evidence write")
        os.fsync(fd)
    finally:
        os.close(fd)


class _Evidence:
    def __init__(self, path: Path, root: Path, scenario: str):
        home = Path(os.environ.get("ZETA_HOME") or Path.home() / ".zeta").resolve()
        if (
            not path.is_absolute() or path != path.resolve()
            or path.is_relative_to(root) or path.is_relative_to(home)
        ):
            raise RunnerError("unsafe evidence directory: use a new absolute path outside the repo and ZETA_HOME")
        path.mkdir(mode=0o700)
        self.path, self.root, self.scenario = path, root, scenario
        self.revision = None
        self.stage = Stage.PREFLIGHT
        self.sequence = self.size = 0
        self.last_completed: Stage | None = None
        self.truncated = False
        self.broken = False
        self.home = pwd.getpwuid(os.getuid()).pw_dir  # a string only; nothing under it is read
        self.redactions = 0
        self.journal = path / "journal.jsonl"
        _write(self.journal, b"")
        _sync_dir(path)
        _sync_dir(path.parent)

    def row(self, outcome: str, **fields: Any) -> None:
        # All publishers run synchronously on the run's event-loop thread.
        if self.broken:
            return  # Never append behind a possibly torn or unsynced row.
        data = _json(self.redacted(dict(schema=1, sequence=self.sequence + 1, utc=datetime.now(UTC).isoformat(),
                                        scenario=self.scenario, revision=self.revision, stage=self.stage,
                                        outcome=outcome, **fields)))
        if self.size + len(data) > JOURNAL:
            self.truncated = True
            raise RunnerError("journal evidence cap exceeded")
        try:
            _write(self.journal, data, append=True)
        except OSError:
            self.broken = True
            raise
        self.size += len(data)
        self.sequence += 1
        if outcome == "passed":
            self.last_completed = self.stage

    def enter(self, stage: Stage) -> None:
        self.stage = stage
        self.row("entered")

    def redacted(self, value: Any) -> Any:
        # Every evidence write goes through here; in-memory observations stay unredacted.
        value, count = _redact(value, self.home)
        self.redactions += count
        return value

    def capture(self, name: str, text: str) -> str:
        data = self.redacted(text).encode()
        self.truncated |= len(data) > CAPTURE
        data = data[:CAPTURE]
        _write(self.path / name, data)
        _sync_dir(self.path)
        return hashlib.sha256(data).hexdigest()

    def claim(self, owned: dict[str, Any]) -> None:
        _write(self.path / "claim.json", _json(self.redacted(owned)))
        _sync_dir(self.path)

    def freeze(self, result: dict[str, Any]) -> None:
        result = self.redacted(result)
        result["redactions"] = self.redactions
        data = _json(result)
        if len(data) > CAPTURE:
            result.update(verdict="FAIL", terminal_reason="evidence_truncated", truncated=True,
                          diagnostics=[{"error": "production diagnostics exceeded result cap"}])
            data = _json(result)
            if len(data) > CAPTURE:
                raise RunnerError("result evidence cap exceeded")
        pending, final = self.path / ".result.pending", self.path / "result.json"
        try:
            _write(pending, data)
            os.replace(pending, final)
            _sync_dir(self.path)
        except BaseException:
            pending.unlink(missing_ok=True)
            final.unlink(missing_ok=True)
            _sync_dir(self.path)
            raise


def _git(root: Path, *args: str) -> str:
    return subprocess.check_output(["/usr/bin/git", "-C", str(root), *args],
                                   env={"PATH": SYSTEM_PATH}, timeout=REQUEST_TIMEOUT).decode().strip()


def _revision(root: Path) -> str:
    if Path(_git(root, "rev-parse", "--show-toplevel")) != root or _git(root, "status", "--porcelain"):
        raise RunnerError("revision_changed: expected a clean runner worktree")
    return _git(root, "rev-parse", "HEAD")


_IMPORT = "import pathlib,zeta; print(pathlib.Path(zeta.__file__).resolve())"
_BOOT = (
    "import os,pathlib,sys,zeta; "
    "fd=int(sys.argv.pop(1)); argv=sys.argv[1:]; "
    "from zeta.cli.main import main; "
    "os.write(fd,(str(pathlib.Path(zeta.__file__).resolve())+'\\n').encode()); os.close(fd); "
    "raise SystemExit(main(argv))"
)


def _import_path(root: Path, value: str) -> str:
    expected = root / "src/zeta/__init__.py"
    if value != str(expected):
        raise RunnerError(f"wrong_import: expected {expected}, got {value}")
    return value


def _sandbox(port: int, root: Path, unix_root: Path) -> list[str]:
    if sys.platform != "darwin" or not Path("/usr/bin/sandbox-exec").is_file():
        raise RunnerError("loopback-only sandbox unavailable (macOS sandbox-exec required)")
    # Seatbelt accepts `localhost` (its loopback address class), not a numeric
    # filter. The application endpoint remains literal IPv4, with no DNS.
    # TUI observer binds its own hashed AF_UNIX path outside ZETA_HOME. Deny
    # other Unix endpoints and all IP traffic except the selected fake port.
    profile = f'''(version 1)
    (allow default)
    (deny network*)
    (allow network-outbound (remote tcp "localhost:{port}"))
    (allow network-bind network-inbound (local unix-socket (subpath {json.dumps(str(root))})))
    (allow network-bind network-inbound (local unix-socket (subpath {json.dumps(str(unix_root))})))
    (allow network-bind network-inbound (local unix-socket (subpath {json.dumps(str(unix_root.parent.resolve() / unix_root.name))})))'''
    return ["/usr/bin/sandbox-exec", "-p", profile]


def _identity(pid: int) -> tuple[int, int, str]:
    # Exact PID only. The live direct child handle reserves its PID until this
    # owner reaps it, even if it exits between this check and the signal.
    row = subprocess.check_output(["/bin/ps", "-p", str(pid), "-o", "ppid=,pgid=,lstart="],
                                  env={"PATH": SYSTEM_PATH, "LC_ALL": "C"}, timeout=2).decode().strip()
    parent, group, birth = row.split(maxsplit=2)
    return int(parent), int(group), birth


def _census(pid: int) -> dict[str, Any] | None:
    from zeta.tools._shared._external_identity import identity

    # Metadata only (PROC_PIDTBSDINFO + getsid): no signal, attach, env, memory, or file read.
    seen = identity(pid)
    return None if seen is None or seen.zombie else {"pid": seen.pid, "pgid": seen.pgid, "start": list(seen.birth)}


def _leaders_gone(leaders: list[dict[str, Any]]) -> list[str]:
    failures = []
    for leader in leaders:
        try:
            alive = _census(leader["pid"])
        except OSError as exc:
            failures.append(f"cleanup_unproven: agy leader exit unprovable: {leader} {exc!r}")
            continue
        if alive is not None and alive["start"] == leader["start"]:
            failures.append(f"cleanup_unproven: agy leader alive: {leader}")
    return failures


@dataclass(slots=True)
class _Owned:
    role: str
    process: subprocess.Popen
    digest: str
    birth: tuple[int, int, str] | None = None
    stderr: bytes = b""
    truncated: bool = False
    stderr_error: OSError | None = None

    def drain(self) -> None:
        pipe = self.process.stderr
        if pipe is None or pipe.closed:
            return
        try:
            data = os.read(pipe.fileno(), TAIL)
        except BlockingIOError:
            return
        except OSError as exc:
            self.stderr_error = exc
            self.close_pipe()
            return
        if not data:
            self.close_pipe()
            return
        self.truncated |= len(self.stderr) + len(data) > TAIL
        self.stderr = (self.stderr + data)[-TAIL:]

    def close_pipe(self) -> None:
        pipe = self.process.stderr
        if pipe is not None and not pipe.closed:
            asyncio.get_running_loop().remove_reader(pipe.fileno())
            pipe.close()

    def describe(self) -> dict[str, Any]:
        return {"role": self.role, "pid": self.process.pid, "identity": self.birth,
                "argv_sha256": self.digest, "returncode": self.process.returncode}

    def verify(self) -> None:
        try:
            matches = self.birth is not None and _identity(self.process.pid) == self.birth
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            raise RunnerError(f"cleanup_unproven: cannot verify {self.role} direct PID {self.process.pid}") from exc
        if not matches or self.birth[:2] != (os.getpid(), self.process.pid):
            raise RunnerError(f"cleanup_unproven: {self.role} identity changed for direct PID {self.process.pid}")

    def exited(self) -> bool:
        if self.process.returncode is not None:
            return True
        pid = self.process.pid
        if hasattr(os, "waitid"):
            return os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT | os.WNOHANG) is not None
        # Older macOS Python lacks waitid. The direct child is not reaped here.
        state = subprocess.check_output(["/bin/ps", "-p", str(pid), "-o", "state="], timeout=2)
        return state.strip().startswith(b"Z")

    def request_shutdown(self) -> None:
        if not self.exited():
            self.verify()
            with contextlib.suppress(ProcessLookupError):
                os.kill(self.process.pid, signal.SIGTERM)

    async def wait(self, timeout: float) -> int:
        async with asyncio.timeout(timeout):
            while True:
                try:
                    return self.process.wait(timeout=0)
                except subprocess.TimeoutExpired:
                    await asyncio.sleep(0.02)

    async def wait_stderr_eof(self) -> None:
        async with asyncio.timeout(SHUTDOWN_TIMEOUT):
            while not self.process.stderr.closed:
                await asyncio.sleep(0.02)

    async def close(self) -> None:
        if self.process.returncode is None:
            try:
                self.verify()
                # Public shutdown has had its chance. Kill the exact group before
                # reaping its leader, which pins the group ID against reuse.
                os.killpg(self.birth[1], signal.SIGKILL)
            except ProcessLookupError:
                pass  # The verified group exited before delivery.
            await self.wait_stderr_eof()
        await self.wait(SHUTDOWN_TIMEOUT / 2)


class _Provider:
    """One asyncio owner for listener, active HTTP connections, and shutdown."""

    def __init__(self, reply: Callable[[Chat], Reply]):
        self.reply = reply
        self.server: asyncio.Server | None = None
        self.tasks: set[asyncio.Task] = set()
        self.prompt = self.model_picker = False

    async def start(self) -> int:
        self.server = await asyncio.start_server(self._accept, LOOPBACK, 0, family=socket.AF_INET,
                                                 limit=16 * 1024)
        return self.server.sockets[0].getsockname()[1]

    def _accept(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.create_task(self._serve(reader, writer))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    async def close(self) -> None:
        if self.server is None:
            return
        self.server.close()
        tasks = tuple(self.tasks)
        for task in tasks:
            task.cancel()
        async with asyncio.timeout(SHUTDOWN_TIMEOUT):
            await asyncio.gather(*tasks, return_exceptions=True)
            await self.server.wait_closed()

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            try:
                async with asyncio.timeout(REQUEST_TIMEOUT):
                    reply = await self._request(reader, writer)
            except (TypeError, ValueError, asyncio.IncompleteReadError, asyncio.LimitOverrunError, TimeoutError, RecursionError):
                writer.write(b"HTTP/1.1 400 Bad Request\r\nConnection: close\r\nContent-Length: 0\r\n\r\n")
                await writer.drain()
                return
            if reply is None:
                return
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nConnection: close\r\n\r\n")
            message: dict[str, Any] = {"role": "assistant", "content": reply.text}
            if reply.tool:
                message["tool_calls"] = [{"function": {"name": reply.tool, "arguments": reply.arguments or {}}}]
            writer.write(_json({"model": MODEL, "message": message, "done": not reply.hold}))
            async with asyncio.timeout(REQUEST_TIMEOUT):
                await writer.drain()
            if reply.hold:
                await reader.read(1)  # stop on product disconnect or listener teardown
        except (OSError, TimeoutError):
            pass
        finally:
            writer.close()
            with contextlib.suppress(OSError, TimeoutError):
                await asyncio.wait_for(writer.wait_closed(), SHUTDOWN_TIMEOUT)

    async def _request(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> Reply | None:
        if writer.get_extra_info("peername")[0] != LOOPBACK:
            raise ValueError("non-loopback peer")
        lines = (await reader.readuntil(b"\r\n\r\n"))[:-4].split(b"\r\n")
        method, path, version = lines[0].split(b" ")
        if version != b"HTTP/1.1":
            raise ValueError("expected HTTP/1.1")
        headers = {}
        for line in lines[1:]:
            key, value = line.split(b":", 1)
            key = key.lower()
            if not re.fullmatch(rb"[a-z0-9-]+", key) or key in headers:
                raise ValueError("invalid or duplicate HTTP header")
            headers[key] = value.strip()
        if b"transfer-encoding" in headers or b"expect" in headers:
            raise ValueError("unsupported HTTP framing")
        length = headers.get(b"content-length", b"0")
        if not re.fullmatch(rb"[0-9]{1,7}", length) or int(length) > JOURNAL:
            raise ValueError("invalid HTTP body size")
        if method == b"GET" and path == b"/api/tags" and self.model_picker and int(length) == 0:
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n"
                         + _json({"models": [{"name": MODEL}]}))
            await writer.drain()
            return None
        if method != b"POST" or path != b"/api/chat" or not self.prompt:
            raise ValueError("unexpected provider route or input order")
        if headers.get(b"content-type", b"").split(b";", 1)[0] != b"application/json":
            raise ValueError("expected JSON chat body")
        body = _object(await reader.readexactly(int(length)))
        messages = body.get("messages")
        if body.get("model") != MODEL or body.get("stream") is not True or not isinstance(messages, list) or not messages:
            raise ValueError("invalid chat request")
        if any(not isinstance(m, dict) or m.get("role") not in ("user", "assistant", "system", "tool")
               or not isinstance(m.get("content"), str) for m in messages):
            raise ValueError("invalid chat message")
        return self.reply(Chat(tuple(messages)))


class _Runtime:
    def __init__(self, root: Path, private: Path, evidence: _Evidence, scenario: Scenario):
        self.root, self.private, self.evidence = root, private, evidence
        self.provider = _Provider(scenario.provider)
        self.owned: list[_Owned] = []
        self.product: _Owned | None = None
        self.master: int | None = None
        self.shutdown_requested = False
        self.tmux: list[str] = []
        self.sockets: set[Path] = set()
        self.peer: ServeObserver | None = None
        self.diagnostics: list[dict[str, Any]] = []
        self.leaders: list[dict[str, Any]] = []  # production-owned external leaders; never signaled here
        self.witness = object()
        self.env: dict[str, str] = {}
        self.cwd = private / "project"

    def observe(self, source: Source, value: str | dict[str, Any]) -> Observation:
        return Observation(source, value, self.witness)

    def environment(self, port: int) -> None:
        for name in ("home", "zeta", "tmp", "project"):
            (self.private / name).mkdir(mode=0o700)
        self.env = {
            "HOME": str(self.private / "home"), "ZETA_HOME": str(self.private / "zeta"),
            "TMPDIR": str(self.private / "tmp"), "PATH": f"{Path(sys.executable).parent}:{SYSTEM_PATH}",
            "LC_ALL": "en_US.UTF-8", "TERM": "tmux-256color", "PROMPT_TOOLKIT_NO_CPR": "1",
            "PYTHONPATH": str(self.root / "src"), "PYTHONNOUSERSITE": "1",
            "ZETA_OLLAMA_BASE_URL": f"http://{LOOPBACK}:{port}",
        }

    def spawn(self, role: str, argv: list[str], **stdio: Any) -> _Owned:
        owned = _Owned(role, subprocess.Popen(argv, cwd=self.cwd, env=self.env, stderr=subprocess.PIPE,
                                               start_new_session=True, **stdio),
                       hashlib.sha256(_json(argv)).hexdigest())
        self.owned.append(owned)
        fd = owned.process.stderr.fileno()
        os.set_blocking(fd, False)
        asyncio.get_running_loop().add_reader(fd, owned.drain)
        try:
            owned.birth = _identity(owned.process.pid)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            if not owned.exited():
                raise RunnerError(f"cannot verify direct {role} identity") from exc
        if owned.birth and owned.birth[:2] != (os.getpid(), owned.process.pid):
            raise RunnerError(f"unexpected direct {role} parent/group")
        return owned

    def check(self) -> None:
        for child in self.owned:
            if child.exited():
                raise RunnerError(f"direct {child.role} exited during observation")

    async def retry(self) -> None:
        self.check()
        # Snapshot read methods have no change subscription. This cadence is
        # not a success condition; only subsequent production data may pass.
        await asyncio.sleep(0.04)

    def tmux_command(self, *args: str) -> str:
        return subprocess.check_output([*self.tmux, *args], cwd=self.cwd, env=self.env,
                                       timeout=2, stderr=subprocess.DEVNULL).decode()

    async def launch(self, surface: Surface, commit: Callable[[list[str], int | None], None]) -> None:
        if self.product is not None:
            raise RunnerError("one product launch only")
        args = ["--provider", "ollama", "--model", MODEL, "--yolo", "--tools", "agent,agent_cancel,read"]
        if surface is Surface.SERVE:
            path = self.private / "serve.sock"
            self.sockets.add(path)
            args = ["--yolo", "serve", "--socket", str(path), "--provider", "ollama", "--model", MODEL]
        slave = None
        if surface is Surface.TUI:
            tmux = shutil.which("tmux", path=f"/opt/homebrew/bin:/usr/local/bin:{SYSTEM_PATH}")
            if not tmux:
                raise RunnerError("tmux is required for TUI captures")
            path = self.private / "tmux.sock"
            self.tmux = [str(Path(tmux).resolve()), "-S", str(path), "-f", "/dev/null", "-N"]
            self.sockets.add(path)
            self.spawn("tmux", [*self.tmux[:-1], "-D"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
            async with asyncio.timeout(STARTUP_TIMEOUT):
                while True:
                    try:
                        self.tmux_command("new-session", "-d", "-x", "120", "-y", "50", "-s", "proof", "/bin/cat")
                        break
                    except subprocess.CalledProcessError:
                        await self.retry()
            self.tmux_command("split-window", "-d", "-E", "-t", "proof:0.0")
            self.tmux_command("kill-pane", "-t", "proof:0.0")
            self.master, slave = pty.openpty()
        try:
            if slave is not None:
                tty.setraw(slave)
                fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 50, 120, 0, 0))
                # tmux only renders direct product PTY output. It never spawns or owns zeta.
                self.spawn("renderer", [*self.tmux, "display-message", "-I", "-t", "proof"],
                           stdin=self.master, stdout=subprocess.DEVNULL)
            commit(args, slave)
        finally:
            if slave is not None:
                os.close(slave)

    async def shutdown_product(self) -> int:
        if self.product.exited():
            raise RunnerError("product exited before public shutdown completed")
        if not self.shutdown_requested:
            self.shutdown_requested = True
            if self.master is not None:
                os.write(self.master, b"\x04")
            else:
                self.product.request_shutdown()
        # Inherited stderr still open means the owner has not settled all of
        # its output. Keep the PID reserved for the exact-group fallback.
        async with asyncio.timeout(SHUTDOWN_TIMEOUT):
            await self.product.wait_stderr_eof()
            return await self.product.wait(SHUTDOWN_TIMEOUT)

    def identities(self) -> list[dict[str, Any]]:
        return [child.describe() for child in self.owned]

    async def _close_owned(self, child: _Owned, failures: list[str]) -> None:
        try:
            if child.role == "tmux" and not child.exited():
                child.verify()
                self.tmux_command("kill-server")
            if child.role != "product":
                with contextlib.suppress(TimeoutError):
                    await child.wait(SHUTDOWN_TIMEOUT / 2)
            await child.close()
            if child.role == "tmux":
                (self.private / "tmux.sock").unlink(missing_ok=True)
        except (OSError, RunnerError, subprocess.SubprocessError, TimeoutError) as exc:
            failures.append(f"{child.role} cleanup: {exc}")
            with contextlib.suppress(TimeoutError):
                await child.wait(SHUTDOWN_TIMEOUT / 2)

    async def cleanup(self) -> tuple[list[str], dict[str, str]]:
        failures = []
        if self.peer:
            self.peer.close()
        if self.product and not self.shutdown_requested:
            try:
                if not self.product.exited():
                    await self.shutdown_product()
            except TimeoutError:
                pass  # Exact owned group fallback below.
            except (OSError, RunnerError, subprocess.SubprocessError) as exc:
                failures.append(f"public shutdown: {exc}")
        if self.product:
            await self._close_owned(self.product, failures)
        if self.master is not None:
            try:
                os.close(self.master)
            except OSError as exc:
                failures.append(f"PTY cleanup: {exc!r}")
        for child in self.owned:
            if child is not self.product:
                await self._close_owned(child, failures)
        try:
            await self.provider.close()
        except (OSError, TimeoutError) as exc:
            failures.append(f"listener cleanup: {exc!r}")
        for path in self.sockets:
            if path.exists():
                failures.append(f"socket remained after owner exit: {path.name}")
        failures.extend(_leaders_gone(self.leaders))
        tails = {}
        for child in self.owned:
            child.drain()
            child.close_pipe()
            if child.stderr_error:
                failures.append(f"stderr retention: {child.stderr_error!r}")
            self.evidence.truncated |= child.truncated
            tails[child.role] = child.stderr.decode(errors="replace")
        try:
            shutil.rmtree(self.private)
            if self.private.exists():
                raise RunnerError("private root remains")
        except (OSError, RunnerError) as exc:
            failures.append(f"private root cleanup: {exc!r}")
        return failures, tails


class TuiObserver:
    def __init__(self, runtime: _Runtime):
        self._runtime = runtime

    def capture(self) -> Observation:
        text = self._runtime.tmux_command("capture-pane", "-p", "-t", "proof")
        if len(text.encode()) > CAPTURE:
            self._runtime.evidence.truncated = True
            raise RunnerError("TUI capture cap exceeded")
        return self._runtime.observe(Source.TUI, text)

    async def wait_ready(self) -> Observation:
        expected = f"TUI visible composer, exact model ollama/{MODEL}, and idle footer"
        async with _wait(self._runtime, Stage.TUI, expected, STARTUP_TIMEOUT) as wait:
            while True:
                obs = wait.seen(self.capture())
                lines = str(obs.value).rstrip().splitlines()
                if (lines and re.search(rf"^\s*(?:INSERT\s+)?ollama/{re.escape(MODEL)}\s+.*\bidle\b", lines[-1])
                        and any(re.fullmatch(r"\s*›\s+type a message\.\.\.\s*", line) for line in lines[-5:-1])):
                    return obs
                await self._runtime.retry()

    async def wait_contains(self, text: str) -> Observation:
        async with _wait(self._runtime, Stage.TUI, f"TUI text {text!r}", REQUEST_TIMEOUT) as wait:
            while True:
                obs = wait.seen(self.capture())
                if text in str(obs.value):
                    return obs
                await self._runtime.retry()

    async def wait_card(self, name: str, state: str, tail: str, *,
                        short_handle: str = "", reason: str = "") -> Observation:
        expected = f"TUI card {name!r} in state {state!r} with tail {tail!r}"
        if short_handle:
            expected += f", handle {short_handle!r} and reason {reason!r}"
        async with _wait(self._runtime, Stage.TUI, expected, REQUEST_TIMEOUT) as wait:
            while True:
                obs = wait.seen(self.capture())
                # Expanded prompt-toolkit panels have visible box borders.
                cards = re.findall(r"(?ms)^\s*╭[^\n]*\n(.*?)^\s*╰[^\n]*", str(obs.value))
                for card in cards:
                    lines = card.splitlines()
                    if not lines:
                        continue
                    if state != "running":
                        title_handle, *fields = [field.strip() for field in lines[0].strip(" │").split("·")]
                        if (title_handle.rsplit(maxsplit=1) == [name, short_handle]
                                and fields and fields[0] == state
                                and not any(field in ("running", *Terminal) for field in fields[1:])
                                and len(lines) > 1 and lines[1].strip(" │") == reason
                                and any(line.strip(" │") == f"assistant: {tail}" for line in lines[2:])):
                            return obs
                    elif (lines[0].strip(" │").partition(" · ")[0] == name
                          and re.search(rf"\b{re.escape(state)}\b", lines[0])
                          and any(line.strip(" │") in (tail, f"assistant: {tail}") for line in lines[1:])):
                        return obs
                await self._runtime.retry()


_FEATURES = ["serve_observers", "child_runs", "child_run_history", "child_run_events", "session_replay_seq"]


class ServeObserver:
    def __init__(self, runtime: _Runtime, reader: asyncio.StreamReader, writer: asyncio.StreamWriter,
                 session: str | None):
        self._runtime, self._reader, self._writer = runtime, reader, writer
        self._session = session
        self._lock = asyncio.Lock()
        self._seq = 0

    async def _rpc(self, method: str, **params: Any) -> dict[str, Any]:
        async with asyncio.timeout(REQUEST_TIMEOUT), self._lock:
            self._seq += 1
            rid = self._seq
            self._writer.write(_json({"jsonrpc": "2.0", "id": rid, "method": method, "params": params}))
            await self._writer.drain()
            try:
                while raw := await self._reader.readline():
                    frame = _object(raw)
                    if frame.get("jsonrpc") != "2.0":
                        raise RunnerError("invalid serve frame version")
                    if "id" not in frame and frame.get("method") == "event" and isinstance(frame.get("params"), dict):
                        continue
                    if type(frame.get("id")) is not int or frame["id"] != rid:
                        raise RunnerError(f"unexpected serve response ID for {method}")
                    if "error" in frame:
                        raise RunnerError(f"serve {method}: {frame['error']}")
                    if not isinstance(frame.get("result"), dict):
                        raise RunnerError(f"invalid serve result for {method}")
                    return frame["result"]
                raise RunnerError(f"serve closed during {method}")
            except BaseException:
                self.close()  # Never issue a new request on a partially read stream.
                raise

    def close(self) -> None:
        self._writer.close()

    async def status(self) -> Observation:
        return self._runtime.observe(Source.STATUS, await self._rpc("status"))

    async def session_history(self) -> Observation:
        return self._runtime.observe(Source.SESSION_HISTORY, await self._rpc("session_history_and_subscribe", session_id=self._session))

    async def child_history(self, run_id: str) -> Observation:
        return self._runtime.observe(Source.CHILD_HISTORY, await self._rpc("child_run_history", session_id=self._session, run_id=run_id))

    async def _list(self) -> Observation:
        return self._runtime.observe(Source.CHILD_LIST, await self._rpc("child_run_list", session_id=self._session))

    async def wait_started(self, task: str, *, timeout: float | None = None) -> Observation:
        expected = f"child_started for {task!r} with status 'running' and matching run identity"
        async with _wait(self._runtime, Stage.SERVE, expected, REQUEST_TIMEOUT if timeout is None else timeout) as wait:
            while True:
                history = wait.seen(await self.session_history())
                for row in _rows(history.value, "messages"):
                    child = row.get("child")
                    if row.get("event") == "child_started" and isinstance(child, dict) and child.get("description") == task:
                        return self._runtime.observe(history.source, _lifecycle(row, "child_started", "running"))
                await self._runtime.retry()

    async def wait_running(self, run_id: str) -> Observation:
        expected = f"child_run_list status 'running' for {run_id!r}"
        async with _wait(self._runtime, Stage.SERVE, expected, REQUEST_TIMEOUT) as wait:
            while True:
                runs = wait.seen(await self._list())
                child = _run_row(_rows(runs.value, "runs"), run_id)
                if child is not None:
                    return self._runtime.observe(runs.source, _require_state(child, run_id, "running"))
                await self._runtime.retry()

    async def wait_terminal(self, run_id: str, state: Terminal, *, timeout: float | None = None) -> Observation:
        expected = f"child_ended/list/events status {state!r} and child_run_history for {run_id!r}"
        stage = Stage.SERVE if state is Terminal.COMPLETED else Stage.CANCEL
        async with _wait(self._runtime, stage, expected, REQUEST_TIMEOUT if timeout is None else timeout) as wait:
            if not isinstance(state, Terminal):
                raise RunnerError("expected a terminal lifecycle state")
            while True:
                history = wait.seen(await self.session_history())
                rows = _rows(history.value, "messages")
                ended = next((row for row in rows if row.get("event") == "child_ended" and row.get("run_id") == run_id), None)
                if ended is not None:
                    return await self._terminal_snapshot(wait, _lifecycle(ended, "child_ended", state), rows)
                await self._runtime.retry()

    async def _terminal_snapshot(self, wait: _Wait, ended: dict, rows: list[dict]) -> Observation:
        run_id, state = ended["run_id"], ended["status"]
        runs = wait.seen(await self._list())
        listed = _require_state(_run_row(_rows(runs.value, "runs"), run_id), run_id, state)
        events = await self._rpc("child_run_events", session_id=self._session, run_id=run_id)
        wait.seen(self._runtime.observe(Source.CHILD_EVENTS, events))
        child = _require_state(events.get("child"), run_id, state)
        detail = wait.seen(await self.child_history(run_id))
        _rows(detail.value, "messages")
        receipt = next((n for row in rows if isinstance(n := row.get("notification"), dict)
                        and n.get("child_instance_id") == run_id and n.get("status") == state), None)
        return self._runtime.observe(Source.CHILD_EVENTS, {"ended": ended, "listed": listed,
                                                           "events": child, "history": detail.value, "receipt": receipt})

    async def wait_cancel_result(self, run_id: str, *, timeout: float | None = None,
                                 exact_tool: bool = False) -> Observation:
        expected = f"agent_cancel result 'cancellation_confirmed' for {run_id!r}"
        async with _wait(self._runtime, Stage.CANCEL, expected, REQUEST_TIMEOUT if timeout is None else timeout) as wait:
            while True:
                history = wait.seen(await self.session_history())
                rows = _rows(history.value, "messages")
                for row in rows:
                    result = row.get("tool_result")
                    content = result.get("structured_content") if isinstance(result, dict) else None
                    if not isinstance(content, dict) or content.get("handle") != run_id:
                        continue
                    if content.get("status") != "cancellation_confirmed":
                        raise RunnerError(f"agent_cancel result: {content}")
                    value = _exact_cancel_confirmation(rows, row, result, run_id) if exact_tool else content
                    return self._runtime.observe(history.source, value)
                await self._runtime.retry()


def _exact_cancel_confirmation(rows: list[dict[str, Any]], row: dict[str, Any], result: dict[str, Any],
                               run_id: str) -> dict[str, Any]:
    call_id = result.get("tool_call_id")
    if (row.get("role") != "tool_result" or result.get("is_error") is not False
            or result.get("is_canceled", False) is not False
            or result.get("content") != f"agent cancellation confirmed: {run_id}"
            or not isinstance(call_id, str) or not call_id):
        raise RunnerError("invalid agent_cancel confirmation")
    calls = [call for call in _tool_calls(rows) if call.get("id") == call_id]
    if len(calls) != 1 or calls[0].get("name") != "agent_cancel" or calls[0].get("arguments") != {"handle": run_id}:
        raise RunnerError("invalid agent_cancel confirmation")
    return {"call": calls[0], "result": row}


def _tool_calls(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [call for message in rows if message.get("role") == "assistant"
            and isinstance(blocks := message.get("content"), list)
            for block in blocks if isinstance(block, dict) and block.get("type") == "tool_use"
            and isinstance(call := block.get("tool_call"), dict)]


def _run_row(rows: list[dict], run_id: str) -> dict | None:
    return next((row for row in rows if row.get("run_id") == run_id), None)


def _require_state(child: Any, run_id: str, state: str) -> dict:
    if not isinstance(child, dict) or child.get("run_id") != run_id or child.get("status") != state:
        raise RunnerError(f"expected child {run_id!r} with status {state!r}: {child}")
    return child


def _rows(value: Any, key: str) -> list[dict[str, Any]]:
    rows = value.get(key) if isinstance(value, dict) else None
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise RunnerError(f"invalid serve {key} rows")
    return rows


def _lifecycle(row: dict[str, Any], event: str, status: str) -> dict[str, Any]:
    child = row.get("child")
    if (not isinstance(child, dict) or child.get("status") != status
            or not isinstance(row.get("run_id"), str) or not row["run_id"] or child.get("run_id") != row["run_id"]):
        raise RunnerError(f"{event} expected {status} and matching run identity: {row}")
    return child


def _observer_endpoint(runtime: _Runtime) -> tuple[str, Path] | None:
    from zeta.remote.descriptor import Descriptor, descriptor_dir, socket_path

    home = Path(runtime.env["ZETA_HOME"])
    paths = list(descriptor_dir(home).glob("*.json"))
    if len(paths) > 1:
        raise RunnerError("expected one TUI-owned observer descriptor")
    if not paths:
        return None
    descriptor_path = paths[0]
    fd = os.open(descriptor_path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as stream:
        metadata = os.fstat(stream.fileno())
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_uid != os.getuid() or stat.S_IMODE(metadata.st_mode) != 0o600:
            raise RunnerError("unsafe observer descriptor")
        desc = Descriptor.decode(stream.read(8193))
    path = socket_path(home, desc.session_id)
    if desc.pid != runtime.product.process.pid or Path(desc.socket) != path or descriptor_path.stem != desc.session_id:
        raise RunnerError("observer descriptor is not for the direct TUI process")
    runtime.product.verify()
    runtime.sockets.add(path)
    return desc.session_id, path


async def _connect(runtime: _Runtime, surface: Surface, *, history_fidelity: bool = False) -> ServeObserver:
    features = [*_FEATURES, "session_history_fidelity"] if history_fidelity else _FEATURES
    expected = f"{surface} production socket and negotiated {features[1:]} for ollama/{MODEL}"
    async with _wait(runtime, Stage.SERVE, expected, STARTUP_TIMEOUT) as wait:
        while True:
            endpoint = _observer_endpoint(runtime) if surface is Surface.TUI else (None, runtime.private / "serve.sock")
            if endpoint is not None:
                session, path = endpoint
                try:
                    status = path.lstat()
                    if not stat.S_ISSOCK(status.st_mode) or status.st_uid != os.getuid() or status.st_mode & 0o077:
                        raise RunnerError("unsafe production socket")
                    reader, writer = await asyncio.open_unix_connection(path, limit=JOURNAL)
                    break
                except (FileNotFoundError, ConnectionRefusedError):
                    pass
            await runtime.retry()
        peer = runtime.peer = ServeObserver(runtime, reader, writer, session)
        hello = await peer._rpc("hello", protocol_version="1.2", features=features,
                               role="observer" if surface is Surface.TUI else "controller")
        if not set(features[1:]).issubset(hello.get("capabilities", {}).get("features", [])):
            raise RunnerError(f"production hello did not negotiate child observation features: {hello}")
        if surface is Surface.SERVE:
            created = await peer._rpc("new_session", provider="ollama", model=MODEL)
            peer._session = created["session"]["session_id"]
        status = wait.seen(await peer.status())
        session_status = status.value.get("session") or {}
        if not peer._session or session_status.get("session_id") != peer._session or session_status.get("provider") != "ollama" or session_status.get("model") != MODEL:
            raise RunnerError(f"unexpected production status session/model: {session_status}")
        runtime.evidence.row("passed", observation={"source": status.source, "value": {
            "session_id": peer._session, "provider": "ollama", "model": MODEL, "state": status.value.get("state"),
        }})
        return peer


class RunContext:
    def __init__(self, runtime: _Runtime, scenario: Scenario):
        self._runtime = runtime
        self._required = dict.fromkeys(scenario.required_assertions, "pending")
        self._inputs = asyncio.Lock()
        self._preparing = True

    def prepare_file(self, area: str, name: str, text: str) -> None:
        if not self._preparing or area not in {"zeta", "project"}:
            raise RunnerError("private setup is restricted to scenario preparation")
        root = self._runtime.private / area
        target = root / name
        if target == root or target != target.resolve() or not target.is_relative_to(root):
            raise RunnerError("unsafe private setup path")
        target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        _write(target, text.encode())

    async def serve(self, *, history_fidelity: bool = False) -> ServeObserver:
        if self._runtime.peer is not None:
            return self._runtime.peer
        return await _connect(self._runtime, Surface.TUI, history_fidelity=history_fidelity)

    async def submit_tui(self, text: str) -> None:
        if self._runtime.master is None or not text or any(ord(char) < 32 or ord(char) == 127 for char in text):
            raise RunnerError("expected a single public TUI input line")
        data = (text + "\r").encode()
        if len(data) > 4096:
            raise RunnerError("public TUI input exceeds one bounded write")
        async with self._inputs:
            self._runtime.check()
            self._runtime.provider.model_picker |= text == "/model" or text.startswith("/model ")
            self._runtime.provider.prompt |= not text.startswith("/")
            if os.write(self._runtime.master, data) != len(data):
                raise RunnerError("short TUI input write")
            self._runtime.evidence.row("passed", input="tui_submit")

    async def send_serve(self, text: str) -> Observation:
        async with self._inputs:
            peer = self._runtime.peer
            if peer is None or self._runtime.master is not None or not text.strip():
                raise RunnerError("expected input on an owning serve session")
            self._runtime.provider.prompt |= not text.startswith("/")
            obs = self._runtime.observe(Source.STATUS, await peer._rpc("send", session_id=peer._session, text=text))
            self._runtime.evidence.row("passed", input="serve_send", observation=obs.record())
            return obs

    def pass_assertion(self, assertion: Enum, observation: Observation) -> None:
        evidence = self._runtime.evidence
        # Check exact enum class too: different StrEnums can compare equal.
        if not any(type(key) is type(assertion) and key is assertion for key in self._required):
            raise RunnerError(f"unknown assertion ID: {assertion}")
        if self._required[assertion] != "pending":
            raise RunnerError(f"duplicate assertion ID: {assertion}")
        if not isinstance(observation, Observation) or not isinstance(observation.source, Source):
            self._required[assertion] = "failed"
            raise RunnerError(f"unsupported proof source: {getattr(observation, 'source', observation)}")
        if observation._witness is not self._runtime.witness:
            self._required[assertion] = "failed"
            raise RunnerError("assertion requires an observation from this run's production surface")
        if name := _TUI_CAPTURES.get((type(assertion), assertion)):
            observed = {"source": observation.source, "capture": name,
                        "sha256": evidence.capture(name, str(observation.value))}
        else:
            observed = observation.record()
        evidence.row("passed", assertion=assertion.value, observation=observed)
        self._required[assertion] = "passed"


def _error(exc: BaseException, evidence: _Evidence) -> dict[str, Any]:
    def limit(text: str) -> str:
        data = text.encode(errors="replace")
        evidence.truncated |= len(data) > TAIL
        return data[:TAIL].decode(errors="replace")

    result = {"type": type(exc).__name__, "message": limit(str(exc)),
              "traceback": limit("".join(traceback.format_exception(exc)))}
    if isinstance(exc, _WaitError):
        last = exc.last.record() if exc.last else None
        if last and len(raw := _json(last)) > TAIL // 2:
            last = {"source": exc.last.source, "truncated": True, "preview": raw[:TAIL // 4].decode(errors="replace")}
            evidence.truncated = True
        result.update(expectation=limit(exc.expectation), last_observation=last)
    return result


async def _diagnose(runtime: _Runtime, surface: Surface) -> None:
    if runtime.product is None or runtime.product.exited():
        return
    if surface is Surface.TUI:
        with contextlib.suppress(Exception):
            runtime.diagnostics.append(TuiObserver(runtime).capture().record())
    peer = runtime.peer
    if peer and not peer._writer.is_closing():
        for read in (peer.status, peer.session_history):
            try:
                async with asyncio.timeout(SHUTDOWN_TIMEOUT):
                    runtime.diagnostics.append((await read()).record())
            except (OSError, ValueError, TypeError, RunnerError, TimeoutError) as exc:
                runtime.diagnostics.append({"read_error": str(exc)})
                break


@dataclass(slots=True)
class _Attempt:
    scenario: Scenario
    surface: Surface
    evidence: _Evidence = field(init=False)
    claimed: bool = False
    runtime: _Runtime | None = None
    context: RunContext | None = None
    sandbox: list[str] = field(default_factory=list)
    imported: str | None = None
    interrupted: tuple[Stage, int] | None = None
    deferred: bool = True
    reason: str = "normal_exit"
    error: dict[str, Any] | None = None
    failures: list[str] = field(default_factory=list)
    before: list[dict[str, Any]] = field(default_factory=list)
    tails: dict[str, str] = field(default_factory=dict)
    protected: dict[str, dict[str, Any] | None] = field(default_factory=dict)
    census_error: str | None = None

    def census(self, when: str) -> dict[str, Any] | None:
        try:
            seen, self.census_error = _census(self.scenario.protect), None
        except OSError as exc:  # e.g. EPERM for another uid: keep the errno, never read it as "gone"
            seen, self.census_error = None, repr(exc)
        self.protected[when] = seen
        extra = {f"protected_{when}_error": self.census_error} if self.census_error else {}
        self.evidence.row("observed", **{f"protected_{when}": [seen] if seen else []}, **extra)
        return seen

    async def execute(self, evidence_dir: Path) -> RunResult:
        task = asyncio.current_task()
        loop = asyncio.get_running_loop()
        handlers = {}

        def cancel() -> None:
            if not self.deferred:
                task.cancel(signal.Signals(self.interrupted[1]).name)

        def receive(signum, _frame) -> None:
            if self.record_interrupt(signum) and not self.deferred:
                loop.call_soon_threadsafe(cancel)

        def collect_pending(mask: set[signal.Signals]) -> bool:
            # A signal the caller kept blocked was never transferred to this attempt.
            pending = signal.sigpending().intersection(handlers).difference(mask)
            if pending:
                receive(min(pending), None)
            return bool(pending)

        if not _RUN_LOCK.acquire(blocking=False):
            raise RunnerError("another first-use run already owns this process's signals")
        try:
            mask = signal.pthread_sigmask(signal.SIG_BLOCK, SIGNALS)
            result = None
            try:
                for sig in SIGNALS:
                    handlers[sig] = signal.signal(sig, receive)
                collect_pending(mask)
                signal.pthread_sigmask(signal.SIG_SETMASK, mask)
                root = Path(__file__).resolve().parents[1]
                self.evidence = _Evidence(evidence_dir, root, self.scenario.name)
                await self.run_phases()
                result = self.freeze_result()
            finally:
                self.deferred = True
                signal.pthread_sigmask(signal.SIG_BLOCK, SIGNALS)
                try:
                    # Release checkpoint: sample pending signals after all provisional result I/O.
                    # Signals arriving after this checkpoint belong to the caller.
                    pending = collect_pending(mask)
                    late = self.interrupted if self.interrupted and self.interrupted[0] is Stage.FINALIZE else None
                    if pending or late:
                        signal.pthread_sigmask(signal.SIG_SETMASK, mask)
                        try:
                            if result is not None and late:
                                result = self.freeze_interruption(late[1])
                        finally:
                            signal.pthread_sigmask(signal.SIG_BLOCK, SIGNALS)
                    for sig, handler in handlers.items():
                        signal.signal(sig, handler)
                finally:
                    signal.pthread_sigmask(signal.SIG_SETMASK, mask)
        finally:
            _RUN_LOCK.release()
        assert result is not None
        return result

    async def run_phases(self) -> None:
        try:
            await _launch_and_journey(self)
        except BaseException as exc:  # noqa: BLE001 - retain any journey failure before teardown
            self.deferred = True
            self.fail(exc)
            if self.runtime:
                with contextlib.suppress(OSError, RunnerError, subprocess.SubprocessError):
                    await _diagnose(self.runtime, self.surface)
        finally:
            await _cleanup_and_recheck(self)

    def record_interrupt(self, signum: int) -> bool:
        if self.interrupted is not None:
            return False
        evidence = getattr(self, "evidence", None)
        stage = evidence.stage if evidence else Stage.PREFLIGHT
        if stage is Stage.STARTUP and self.runtime.product is None:
            stage = Stage.PREFLIGHT
        self.interrupted = stage, signum
        return True

    def commit_launch(self, args: list[str], slave: int | None) -> None:
        runtime, evidence = self.runtime, self.evidence
        read_fd, write_fd = os.pipe()
        try:
            stdio = slave if slave is not None else subprocess.DEVNULL
            ready = select.poll()
            ready.register(read_fd, select.POLLIN)
            evidence.enter(Stage.STARTUP)
            self.deferred = True
            mask = signal.pthread_sigmask(signal.SIG_BLOCK, SIGNALS)
            try:
                # The exec'd bootstrap must not inherit the temporary commit mask.
                boot = f"import signal; signal.pthread_sigmask(signal.SIG_SETMASK, {sorted(map(int, mask))}); " + _BOOT
                argv = [*self.sandbox, sys.executable, "-c", boot, str(write_fd), *args]
                pending = signal.sigpending().intersection(SIGNALS).difference(mask)
                if pending:
                    self.record_interrupt(min(pending))
                # This is the launch commit point. Do not yield with the runner thread masked.
                self.check_interrupt()
                product = runtime.product = runtime.spawn("product", argv, stdin=stdio, stdout=stdio,
                                                          pass_fds=(write_fd,))
                os.close(write_fd)
                write_fd = -1
                if not ready.poll(int(1000 * IMPORT_TIMEOUT)):
                    raise RunnerError("product exec/import handshake timed out")
                value = os.read(read_fd, 4096)
                if not value or not value.endswith(b"\n"):
                    raise RunnerError("product exec/import handshake did not complete")
                if product.exited():
                    raise RunnerError("product exited before claim")
                product.verify()
                self.claimed = True
            finally:
                signal.pthread_sigmask(signal.SIG_SETMASK, mask)
            evidence.claim(product.describe())
            self.imported = _import_path(evidence.root, value.decode().rstrip("\n"))
            evidence.row("passed", imported=self.imported, owned=self.identities())
        finally:
            os.close(read_fd)
            if write_fd != -1:
                os.close(write_fd)

    def identities(self) -> list[dict[str, Any]]:
        return self.runtime.identities() if self.runtime else []

    def check_interrupt(self) -> None:
        if self.interrupted:
            raise RunnerError(signal.Signals(self.interrupted[1]).name)

    def fail(self, exc: BaseException, why: str | None = None, *, replace: bool = False) -> None:
        if why is None:
            tag = str(exc).partition(":")[0]
            if self.interrupted:
                why = f"{self.interrupted[0]}_interrupted"
            elif tag in {"revision_changed", "wrong_import", "cleanup_unproven",
                         "protected_process_missing", "protected_process_changed"}:
                why = tag
            else:
                why = f"{self.evidence.stage}_failed"
        error = _error(exc, self.evidence)
        if self.error is None or replace:
            self.reason, self.error = why, error
        with contextlib.suppress(Exception):
            self.evidence.row("interrupted" if self.interrupted else "failed", error=error,
                              terminal_reason=why, owned=self.identities())

    def _result(self) -> dict[str, Any]:
        evidence, runtime = self.evidence, self.runtime
        table = self.context._required if self.context else dict.fromkeys(self.scenario.required_assertions, "pending")
        return {
            "schema": 1, "scenario": self.scenario.name, "surface": self.surface, "revision": evidence.revision,
            "imported": self.imported, "claim": "created" if self.claimed else "not_created",
            "verdict": "FAIL" if self.error or self.interrupted else "PASS",
            "terminal_reason": self.reason, "error": self.error, "assertions": {key.value: val for key, val in table.items()},
            "stderr_tail": self.tails, "diagnostics": runtime.diagnostics if runtime else [],
            "owned_before": self.before, "owned_after": self.identities(), "protected": self.protected,
            "last_sequence": evidence.sequence, "last_completed_stage": evidence.last_completed,
            "cleanup": {"passed": not self.failures, "errors": self.failures},
            "truncated": evidence.truncated, "journal_sha256": hashlib.sha256(evidence.journal.read_bytes()).hexdigest(),
        }

    def freeze_interruption(self, signum: int) -> RunResult:
        try:
            # Never leave the provisional PASS behind if publishing the failure also fails.
            (self.evidence.path / "result.json").unlink(missing_ok=True)
            _sync_dir(self.evidence.path)
            self.fail(RunnerError(signal.Signals(signum).name), "evidence_finalize_failed", replace=True)
            return self._publish_result()
        except (OSError, ValueError, TypeError, RunnerError) as exc:
            self.fail(exc, "evidence_finalize_failed", replace=True)
            return RunResult("FAIL", self.reason, self.claimed)

    def _publish_result(self) -> RunResult:
        result = self._result()
        self.evidence.freeze(result)
        return RunResult(result["verdict"], result["terminal_reason"], self.claimed)

    def freeze_result(self) -> RunResult:
        evidence = self.evidence
        try:
            if self.interrupted and self.error is None:
                self.fail(RunnerError(signal.Signals(self.interrupted[1]).name))
            evidence.enter(Stage.FINALIZE)
            if evidence.truncated:
                self.fail(RunnerError("bounded evidence was truncated"), "evidence_truncated")
            if evidence.broken:
                self.fail(RunnerError("journal append or fsync failed"), "evidence_finalize_failed")
            return self._publish_result()
        except (OSError, ValueError, TypeError, RunnerError) as exc:
            self.fail(exc, "evidence_finalize_failed", replace=True)
            return RunResult("FAIL", self.reason, self.claimed)


async def _launch_and_journey(attempt: _Attempt) -> None:
    evidence, scenario, surface = attempt.evidence, attempt.scenario, attempt.surface
    evidence.enter(Stage.PREFLIGHT)
    attempt.check_interrupt()
    attempt.deferred = False
    evidence.revision = _revision(evidence.root)
    if scenario.protect is not None and attempt.census("before") is None:
        why = (f"census not permitted or failed: {attempt.census_error}" if attempt.census_error
               else "not a live process")
        raise RunnerError(f"protected_process_missing: PID {scenario.protect} {why}")
    private = Path(tempfile.mkdtemp(prefix="zf-", dir="/tmp")).resolve()
    runtime = attempt.runtime = _Runtime(evidence.root, private, evidence, scenario)
    port = await runtime.provider.start()
    runtime.environment(port)
    if scenario.sandbox:
        attempt.sandbox = _sandbox(port, private, Path(f"/tmp/zeta-{os.getuid()}"))
    context = attempt.context = RunContext(runtime, scenario)
    if scenario.prepare:
        scenario.prepare(context)
    context._preparing = False
    evidence.row("passed", provider="literal loopback listener bound", sandbox="seatbelt" if attempt.sandbox else "none")
    await runtime.launch(surface, attempt.commit_launch)
    attempt.deferred = False
    attempt.check_interrupt()
    observer = TuiObserver(runtime) if surface is Surface.TUI else await _connect(runtime, surface)
    await scenario.journey(context, observer)
    if any(value != "passed" for value in context._required.values()):
        raise RunnerError("not all required production assertions passed")
    # Let public shutdown settle before an interrupt can force group cleanup.
    attempt.deferred = True
    evidence.enter(Stage.SHUTDOWN)
    if runtime.peer:
        runtime.peer.close()
    code = await runtime.shutdown_product()
    if code != 0:
        raise RunnerError(f"product exited with status {code}")
    evidence.row("passed", owned=attempt.identities())
    attempt.check_interrupt()


async def _cleanup_and_recheck(attempt: _Attempt) -> None:
    evidence, runtime = attempt.evidence, attempt.runtime
    attempt.deferred = True
    attempt.before = attempt.identities()
    with contextlib.suppress(Exception):
        evidence.enter(Stage.CLEANUP)
    if runtime:
        attempt.failures, attempt.tails = await runtime.cleanup()
    with contextlib.suppress(Exception):
        evidence.row("failed" if attempt.failures else "passed", cleanup=attempt.failures, owned=attempt.identities())
    if attempt.failures:
        attempt.fail(RunnerError("; ".join(attempt.failures)), "cleanup_unproven")
    if attempt.protected.get("before"):
        try:
            after = attempt.census("after")
        except (OSError, RunnerError):  # the journal failed; the observed census is still kept
            after = attempt.protected.get("after")
        if after != attempt.protected["before"]:
            why = f" census error: {attempt.census_error}" if attempt.census_error else ""
            attempt.fail(RunnerError(f"protected_process_changed: {attempt.protected}{why}"))
    if attempt.imported is not None:
        try:
            if _revision(evidence.root) != evidence.revision:
                raise RunnerError("revision_changed: HEAD differs from launch")
            observed = (await asyncio.to_thread(subprocess.check_output, [*attempt.sandbox, sys.executable, "-c", _IMPORT],
                                                cwd=evidence.root, env=runtime.env, timeout=REQUEST_TIMEOUT)).decode().strip()
            _import_path(evidence.root, observed)
        except (OSError, ValueError, RunnerError, subprocess.SubprocessError) as exc:
            why = "wrong_import" if str(exc).startswith("wrong_import:") else "revision_changed"
            attempt.fail(exc, why)


async def run(scenario: Scenario, evidence_dir: Path, surface: Surface) -> RunResult:
    """Run once on a clean checkout. A returned PASS has been frozen after cleanup.

    Refuses existing/unsafe evidence paths; otherwise retains FAIL evidence when
    writable. Call on the main thread (owns SIGINT, SIGTERM and SIGHUP for the run).
    """
    if not isinstance(surface, Surface) or surface not in scenario.surfaces:
        raise RunnerError(f"unsupported scenario surface: {surface}")
    ids = scenario.required_assertions
    if (not ids or not all(isinstance(key, Enum) and isinstance(key.value, str) for key in ids)
            or len({key.value for key in ids}) != len(ids)):
        raise RunnerError("invalid or duplicate required assertion IDs")
    return await _Attempt(scenario, surface).execute(evidence_dir)


class _Native(StrEnum):
    READY = "tui_ready"
    STARTED = "started"
    RUNNING = "running"
    LIVE = "live_tui"
    CANCEL = "cancel_result"
    TERMINAL = "terminal_serve"
    TERMINAL_TUI = "terminal_tui"


def _require_native_terminal(terminal: Observation, run_id: str, reason: str, tail: str) -> None:
    from zeta.agent.receipt import has_agent_receipt_suffix

    receipt = terminal.value["receipt"] or {}
    text = receipt.get("text")
    if isinstance(text, str) and has_agent_receipt_suffix(text):
        text = text.rsplit(" · ", 5)[0]
    if text != reason:
        raise _WaitError(f"canceled receipt reason {reason!r} for {run_id!r}", terminal,
                         RunnerError(f"received {text!r}"))
    messages = _rows(terminal.value["history"], "messages")
    if not any(row.get("role") == "assistant" and {"type": "text", "text": tail} in (row.get("content") or [])
               for row in messages):
        raise _WaitError(f"child_run_history exact assistant tail {tail!r} for {run_id!r}", terminal,
                         RunnerError("no matching assistant text block"))


def native_child_cancel_scenario() -> Scenario:
    start, cancel = "first-use-native-start", "first-use-native-cancel"
    task, child_prompt, tail = "first-use native child", "first-use-native-child-task", "first-use native child tail"
    reason = "background child canceled"
    handle = None

    def provider(chat: Chat) -> Reply:
        for index in reversed(range(len(chat.messages))):
            message = chat.messages[index]
            if message["role"] != "user":
                continue
            text = message["content"]
            tools = {m.get("tool_name") for m in chat.messages[index + 1:] if m["role"] == "tool"}
            if text == start and "agent" not in tools:
                return Reply(tool="agent", arguments={"prompt": child_prompt, "description": task, "background": True})
            if text == cancel and "agent_cancel" not in tools and handle:
                return Reply(tool="agent_cancel", arguments={"handle": handle})
            if text in (start, cancel):
                return Reply(text="first-use parent turn complete")
            if child_prompt in text:
                return Reply(hold=True) if "read" in tools else Reply(text=tail, tool="read", arguments={"path": "first-use.txt"})
        raise ValueError("unexpected native-child chat turn")

    async def journey(ctx: RunContext, tui: TuiObserver | ServeObserver) -> None:
        nonlocal handle
        if not isinstance(tui, TuiObserver):
            raise RunnerError("native child cancellation requires TUI")
        ctx.pass_assertion(_Native.READY, await tui.wait_ready())
        serve = await ctx.serve()
        await ctx.submit_tui(start)
        started = await serve.wait_started(task)
        ctx.pass_assertion(_Native.STARTED, started)
        handle = started.value["run_id"]
        ctx.pass_assertion(_Native.RUNNING, await serve.wait_running(handle))
        ctx.pass_assertion(_Native.LIVE, await tui.wait_card(task, "running", tail))
        await tui.wait_ready()
        await ctx.submit_tui(cancel)
        ctx.pass_assertion(_Native.CANCEL, await serve.wait_cancel_result(handle))
        terminal = await serve.wait_terminal(handle, Terminal.CANCELED)
        _require_native_terminal(terminal, handle, reason, tail)
        ctx.pass_assertion(_Native.TERMINAL, terminal)
        short_handle = handle[handle.index(":"):]
        ctx.pass_assertion(_Native.TERMINAL_TUI, await tui.wait_card(
            task, "canceled", tail, short_handle=short_handle, reason=reason,
        ))
        await tui.wait_ready()

    return Scenario("native-child-cancel", frozenset({Surface.TUI}), tuple(_Native), provider, journey,
                    lambda ctx: ctx.prepare_file("project", "first-use.txt", "private input\n"))


class _Agy(StrEnum):
    READY = "tui_ready"
    COMPLETE_STARTED = "complete_started_serve"
    COMPLETE_PROGRESS = "complete_progress_serve"
    COMPLETE_LIVE = "complete_progress_tui"
    COMPLETE_TERMINAL = "complete_terminal_serve"
    COMPLETE_HISTORY = "complete_result_history"
    COMPLETE_CARD = "complete_terminal_tui"
    CANCEL_STARTED = "cancel_started_serve"
    CANCEL_PROGRESS = "cancel_progress_serve"
    CANCEL_LIVE = "cancel_progress_tui"
    CANCEL_RESULT = "cancel_result"
    CANCEL_TERMINAL = "cancel_terminal_serve"
    CANCEL_HISTORY = "cancel_history_preserved"
    CANCEL_CARD = "cancel_terminal_tui"


_TUI_CAPTURES = {
    (_Native, _Native.LIVE): "tui-live.txt",
    (_Native, _Native.TERMINAL_TUI): "tui-terminal.txt",
    (_Agy, _Agy.COMPLETE_LIVE): "tui-complete-live.txt",
    (_Agy, _Agy.COMPLETE_CARD): "tui-complete-terminal.txt",
    (_Agy, _Agy.CANCEL_LIVE): "tui-cancel-live.txt",
    (_Agy, _Agy.CANCEL_CARD): "tui-cancel-terminal.txt",
}
_AGY_MODEL = "gemini-4-neon-high"
_AGY_PRESET = "agy-first-use"
_AGY_STEP = "turn 1: thinking"
# A vendor operation replaces the thinking step, the same shape as a native tool step.
_AGY_TOOL_STEP = "turn 1: tool: external_operation "
_AGY_CANCELED = "background child canceled"  # the parent's receipt reason, shown on the TUI card
_AGY_CANCEL_RESULT = "background child canceled"  # the receipt reason a canceled serve row carries in final_result


@dataclass(frozen=True, slots=True)
class _AgyConfig:
    """The only facts that differ between agy scenarios; the journey and its oracles are shared."""

    name: str
    profile_description: str
    profile_body: str
    complete_task: str
    cancel_task: str
    release: str | None  # control file the offline peer waits for before it replies
    accept_result: Callable[[str], bool]  # bounded oracle for the completed child's reply
    acp_entry: Callable[[RunContext], dict[str, Any]]
    sandbox: bool

    @property
    def children(self) -> tuple[_AgyChild, _AgyChild]:
        return (_AgyChild(self, Terminal.COMPLETED, "agy complete", self.complete_task),
                _AgyChild(self, Terminal.CANCELED, "agy cancel", self.cancel_task))


@dataclass(frozen=True, slots=True)
class _AgyChild:
    config: _AgyConfig
    terminal: Terminal
    description: str
    task: str

    @property
    def initial_prompt(self) -> str:
        return f"{self.config.profile_body}\n\n{self.task}"


def _neonqual(text: str) -> bool:
    # One line, one fixed token; tolerate the trailing period or whitespace a real model may add.
    return isinstance(text, str) and len(text) <= 64 and re.fullmatch(r"\s*NEONQUAL\.?\s*", text) is not None


def _agy_dict(obs: Observation, source: Source) -> dict[str, Any]:
    if obs.source is not source or not isinstance(obs.value, dict):
        raise _WaitError(source, obs, RunnerError("invalid observation source or shape"))
    return obs.value


def _agy_result(value: object, child: _AgyChild, terminal: Terminal) -> bool:
    from zeta.agent.receipt import has_agent_receipt_suffix

    if not isinstance(value, str):
        return False
    if has_agent_receipt_suffix(value):
        value, _, _, _, error, canceled = value.rsplit(" · ", 5)
        flag = "true" if terminal is Terminal.CANCELED else "false"
        if (error, canceled) != ("error=false", f"canceled={flag}"):
            return False
    return child.config.accept_result(value) if terminal is Terminal.COMPLETED else value == _AGY_CANCEL_RESULT


def _require_agy_row(obs: Observation, run_id: str, state: str, child: _AgyChild, *,
                     result: bool = False) -> tuple[float, str]:
    from zeta.core.store._child_runs import parse_child_run_id

    try:
        sources = (Source.SESSION_HISTORY, Source.CHILD_LIST) if state == "running" else (Source.CHILD_EVENTS,)
        if obs.source not in sources or not isinstance(run_id, str):
            raise RunnerError("invalid child observation source or run ID")
        row = _require_state(obs.value, run_id, state)
        session = run_id.partition(":")[0]
        _, parent = parse_child_run_id(session, run_id)
        if (parent is not None or row.get("session_id") != session or row.get("parent_run_id", "missing") is not None
                or row.get("execution_kind") != "external" or row.get("harness") != "agy"
                or row.get("model") != _AGY_MODEL or row.get("description") != child.description
                or row.get("accepts_follow_ups") is not False):
            raise RunnerError("invalid external child identity, description, or model")
        elapsed, step = row.get("elapsed_seconds"), row.get("current_step")
        if type(elapsed) not in (float, int) or not math.isfinite(elapsed) or elapsed < 0:
            raise RunnerError("invalid elapsed_seconds")
        if not isinstance(step, str) or not step.strip() or len(step) > 3998:
            raise RunnerError("invalid current_step")
        if any(type(count := row.get(key)) is not int or count < 0 for key in ("turns_used", "tool_count")):
            raise RunnerError("invalid child counters")
        finished_at = row.get("finished_at", "missing")
        finished = isinstance(finished_at, str) and bool(finished_at.strip())
        if "terminal_error" in row or not (finished_at is None if state == "running" else finished):
            raise RunnerError("invalid terminal fields")
        if state == "running":
            if "final_result" in row or not (step == "starting" or _agy_step(step)):
                raise RunnerError("invalid running progress or final_result")
        # A normal terminal row keeps the last live step (agent_state._clear_terminal_suspension).
        elif (not _agy_step(step) or (result or "final_result" in row)
              and not _agy_result(row.get("final_result"), child, Terminal(state))):
            raise RunnerError("invalid terminal step or final_result")
        return float(elapsed), step
    except (ValueError, OverflowError, RunnerError) as exc:
        raise _WaitError(f"agy {state} row for {child.description!r}", obs, exc) from exc


def _require_agy_history(obs: Observation, child: _AgyChild, *,
                         completed: bool = False) -> tuple[str, str | None]:
    """Return the user message ID and, for a completed child, the persisted reply text."""
    # The history payload has no run_id. Match the unique submitted task and
    # preserve the same persisted user message ID across cancellation.
    page = _agy_dict(obs, Source.CHILD_HISTORY)
    try:
        messages = _rows(page, "messages")
        expected = [("user", child.initial_prompt.__eq__)]
        if completed:
            expected.append(("assistant", child.config.accept_result))
        if len(messages) != len(expected):
            raise RunnerError("unexpected number of first-use child messages")
        ids: set[str] = set()
        for row, (role, accept) in zip(messages, expected, strict=True):
            message_id, content = row.get("id"), row.get("content")
            text = content[0].get("text") if isinstance(content, list) and content and isinstance(content[0], dict) else None
            if (not isinstance(message_id, str) or not message_id.strip() or len(message_id) > 256
                    or message_id in ids or row.get("role") != role or not isinstance(text, str)
                    or content != [{"type": "text", "text": text}] or accept(text) is not True):
                raise RunnerError(f"invalid {role} message identity or exact text block")
            ids.add(message_id)
        return messages[0]["id"], text if completed else None
    except RunnerError as exc:
        raise _WaitError(f"exact child history for {child.description!r}", obs, exc) from exc


def _agy_step(step: str) -> bool:
    return step == _AGY_STEP or step.startswith(_AGY_TOOL_STEP)


def _agy_card(obs: Observation, child: _AgyChild, run_id: str, state: str, persisted: str | None) -> bool:
    if obs.source is not Source.TUI or not isinstance(obs.value, str):
        return False
    running = state == "running"
    user = [f"user: {line}".rstrip() for line in child.initial_prompt.splitlines() if line.strip()]
    title = re.escape(f"{_AGY_PRESET} · {child.description}")
    seconds = r"([0-9]{1,12}\.[0-9])s"
    if running:
        header = rf"{title} \(agy\) · {seconds}(?: · [1-9][0-9]* turns?)? · {_AGY_MODEL} · running"
        body = [_AGY_STEP, *user]
    else:
        _, separator, leaf = run_id.partition(":")
        if not separator or not re.fullmatch(r"[1-9][0-9]*", leaf):
            return False
        short = f":{leaf}"
        header = rf"{title} {short} \(agy\) · {state} · [0-9]+ turns? · {seconds} · [0-9]+ tool calls? · {_AGY_MODEL}"
        if state == Terminal.COMPLETED:
            # A completed card folds to its header line, so its completion box below shows
            # the text production persisted, one line per non-blank line.
            # The box formats elapsed as _notification_stats does: 5.0s, then 1m15s from 60 s, then 2h03m.
            elapsed = r"(?:[0-9]+\.[0-9]s|[0-9]+m[0-5][0-9]s|[0-9]+h[0-5][0-9]m)"
            done = rf"complete ← {re.escape(child.description)} {short} \(agy\) · completed · {elapsed} · [0-9]+ turns?"
            reply = [f"model: {_AGY_MODEL}", *(line.strip() for line in persisted.splitlines() if line.strip())]
            return any(re.fullmatch(header, line.strip()) for line in obs.value.splitlines()) and any(
                re.fullmatch(done, title_line) and tail == reply for title_line, *tail in _cards(obs.value))
        body = [_AGY_CANCELED, *user]
    for title_line, *tail in _cards(obs.value):
        # The ZETA-95 progress age shows only once progress is stale, so it may or may not be present.
        tail = [line for line in tail if not re.fullmatch(r"last progress .+ ago", line)]
        if (match := re.fullmatch(header, title_line)) and (not running or float(match[1]) > 0) and tail == body:
            return True
    return False


def _cards(text: str) -> list[list[str]]:
    cards = []
    for card in re.findall(r"(?ms)^ *╭[^\n]*╮ *\n(.*?)^ *╰[^\n]*╯ *$", text):
        lines = card.splitlines()
        if all(re.fullmatch(r" *│[^\n]*│ *", line) for line in lines):
            cards.append([line.strip(" │") for line in lines] or [""])
    return cards


async def _wait_agy_card(tui: TuiObserver, child: _AgyChild, run_id: str, state: str, persisted: str | None,
                         timeout: float) -> Observation:
    runtime, shown = tui._runtime, None
    title, leaf = re.escape(f"{_AGY_PRESET} · {child.description}"), re.escape(run_id.partition(":")[2])
    async with _wait(runtime, Stage.TUI, f"exact agy {state} card for {run_id!r}", timeout) as wait:
        try:
            while True:
                obs = wait.seen(tui.capture())
                if _agy_card(obs, child, run_id, state, persisted):
                    return obs
                # A folded completed card is an unboxed header line, not a card title.
                titles = [card[0] for card in _cards(str(obs.value))] + [line.strip() for line in str(obs.value).splitlines()]
                ended = {m[1] for line in titles if (m := re.fullmatch(rf"{title} :{leaf} \(agy\) · ({'|'.join(Terminal)}) · .*", line))}
                if ended - {state}:
                    # The production card is terminal; waiting longer cannot produce the awaited card.
                    raise RunnerError(f"TUI shows the run terminal: {', '.join(sorted(ended))}")
                if any(re.fullmatch(rf"{title}(?: :{leaf})? \(agy\) · .*", line) for line in titles):
                    shown = obs
                await runtime.retry()
        except BaseException:
            # Keep the last frame that showed this run before the failure; the error keeps the final frame.
            if shown is not None:
                with contextlib.suppress(RunnerError, OSError):
                    runtime.evidence.row("observed", run_id=run_id, observation=shown.record())
            raise


async def _wait_agy_progress(serve: ServeObserver, child: _AgyChild, run_id: str, started: float,
                             timeout: float) -> Observation:
    runtime = serve._runtime
    async with _wait(runtime, Stage.SERVE, f"agy progress and elapsed advance for {run_id!r}", timeout) as wait:
        while True:
            obs = wait.seen(await serve._list())
            rows = _rows(_agy_dict(obs, Source.CHILD_LIST), "runs")
            matches = [row for row in rows if row.get("run_id") == run_id]
            if len(matches) != 1:
                raise RunnerError(f"expected one list row for {run_id!r}")
            progress = wait.seen(runtime.observe(Source.CHILD_LIST, matches[0]))
            elapsed, step = _require_agy_row(progress, run_id, "running", child)
            if elapsed > started and step == _AGY_STEP:
                return progress
            await runtime.retry()


def _fixture_entry(ctx: RunContext) -> dict[str, Any]:
    fixture = ctx._runtime.root / "tests/fixtures/acp_agent.py"
    python = Path(sys.executable)
    python_dir = Path(sys.prefix) / "bin"
    # A venv launcher may be a symlink to the interpreter that created it.
    base_python = Path(sys._base_executable).resolve()
    if (not fixture.is_absolute() or fixture.resolve() != fixture or not fixture.is_file()
            or not python.is_absolute() or python.parent != python_dir
            or not python.is_file() or not os.access(python, os.X_OK)
            or not (python.resolve().is_relative_to(python_dir.resolve()) or python.resolve() == base_python)):
        raise RunnerError("unsafe agy fixture or Python path")
    return {"command": str(python), "args": [str(fixture), "first-use"]}


def _agy_executable(path: Path) -> dict[str, Any]:
    # The one file under the real home the runner opens: the operator-named agy
    # program, to stat and hash it. Never agy settings, login, or credentials.
    unsafe = (f"unsafe agy executable {path}: pass the resolved absolute path (no symlink) of a regular "
              "executable file you own that is not group- or world-writable")
    if not path.is_absolute() or path != path.resolve():
        raise RunnerError(unsafe)
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError as exc:
        raise RunnerError(unsafe) from exc
    try:
        meta = os.fstat(fd)
        if (not stat.S_ISREG(meta.st_mode) or meta.st_uid != os.getuid()
                or meta.st_mode & 0o022 or not meta.st_mode & stat.S_IXUSR):
            raise RunnerError(unsafe)
        digest = hashlib.sha256()
        while chunk := os.read(fd, 1 << 20):
            digest.update(chunk)
        return {"size": meta.st_size, "sha256": digest.hexdigest()}
    finally:
        os.close(fd)


def _real_entry(agy: Path, checked: dict[str, Any]) -> Callable[[RunContext], dict[str, Any]]:
    def entry(ctx: RunContext) -> dict[str, Any]:
        ctx._runtime.evidence.row("passed", agy_command=checked)
        user = pwd.getpwuid(os.getuid())
        # env execs agy in place, so production's recorded leader identity is agy itself. Only agy
        # sees the real HOME (as a string); zeta keeps the private HOME.
        return {"command": "/usr/bin/env", "args": [
            f"HOME={user.pw_dir}", f"USER={user.pw_name}", f"LOGNAME={user.pw_name}", f"PATH={SYSTEM_PATH}",
            str(agy), "acp",
        ]}

    return entry


def _prepare_agy(ctx: RunContext, config: _AgyConfig) -> None:
    runtime = ctx._runtime
    if runtime.cwd != runtime.cwd.resolve() or not runtime.cwd.is_dir():
        raise RunnerError("unsafe agy disposable project path")
    entry = config.acp_entry(ctx)
    ctx.prepare_file("zeta", f"agents/{_AGY_PRESET}.md", (
        f"---\nname: {_AGY_PRESET}\ndescription: {config.profile_description}\nharness: agy\n"
        f"accepts_follow_ups: false\n---\n{config.profile_body}\n"
    ))
    ctx.prepare_file("zeta", "acp.json", json.dumps({"agents": {"agy": entry}}) + "\n")


def _agy_leader(runtime: _Runtime, run_id: str) -> None:
    from zeta.tools._shared.tool_process_record import (
        ExternalProcessRecord,
        ExternalTreeUnproven,
    )

    # Identity evidence only, never a lifecycle oracle: production owns and stops this process.
    records = []
    for path in Path(runtime.env["ZETA_HOME"]).rglob("external-process.lock"):
        with contextlib.suppress(OSError, ValueError, TypeError, ExternalTreeUnproven):
            records.append(ExternalProcessRecord.parse(_object(path.read_bytes())))
    matches = [record for record in records if record.run_id == run_id]
    if len(matches) != 1:
        raise RunnerError(f"expected one production external process record for {run_id!r}, found {len(matches)}")
    leader = {"pid": matches[0].pid, "pgid": matches[0].pgid, "start": list(matches[0].birth)}
    runtime.leaders.append(leader)
    runtime.diagnostics.append({"agy_leader": run_id, **leader})
    runtime.evidence.row("observed", run_id=run_id, agy_leader=leader)


async def _agy_parent_call(serve: ServeObserver, child: _AgyChild, run_id: str) -> None:
    runtime = serve._runtime
    async with _wait(runtime, Stage.SERVE, f"one parent agent call with model {_AGY_MODEL!r} for {run_id!r}",
                     REQUEST_TIMEOUT) as wait:
        history = wait.seen(await serve.session_history())
        calls = [call for call in _tool_calls(_rows(history.value, "messages")) if call.get("name") == "agent"
                 and isinstance(arguments := call.get("arguments"), dict)
                 and arguments.get("description") == child.description]
        if len(calls) != 1 or calls[0]["arguments"].get("model") != _AGY_MODEL:
            raise RunnerError(f"parent agent calls: {calls}")
        runtime.evidence.row("observed", run_id=run_id, parent_call=calls[0])


_AGY_OFFLINE = _AgyConfig(
    "agy-offline", "offline external profile", "Run the one-shot offline task.",
    "first-use-agy-complete-task", "first-use-agy-cancel-task", "release-first-use",
    lambda text: text == "offline agy result", _fixture_entry, sandbox=True,
)


def agy_offline_scenario() -> Scenario:
    return _agy_scenario(_AGY_OFFLINE)


def agy_real_scenario(agy: Path, protect: int) -> Scenario:
    # Checked here, so main() rejects an unsafe path before run() starts any process or evidence claim.
    checked = _agy_executable(agy)
    # Two subscription prompts with no tools: a one-word reply, and a long listing the parent cancels.
    # The task lines stay short enough for the 120-column TUI card to show them whole.
    return _agy_scenario(_AgyConfig(
        "agy-real", "real external profile", "Run the one-shot task.",
        "Do not use any tools. Reply with exactly one word and nothing else: NEONQUAL",
        "Do not use any tools.\nWrite the integers from 1 to 1500 in increasing order, one per line, with no other text.",
        None, _neonqual, _real_entry(agy, checked), sandbox=False,
    ), protect)


def _agy_scenario(config: _AgyConfig, protect: int | None = None) -> Scenario:
    cancel_prompt = "first-use-agy-confirm-cancel"
    launches = {f"first-use-agy-{child.terminal}": child for child in config.children}
    cwd: Path | None = None
    cancel_id: str | None = None

    def prepare(ctx: RunContext) -> None:
        nonlocal cwd
        _prepare_agy(ctx, config)
        cwd = ctx._runtime.cwd

    def provider(chat: Chat) -> Reply:
        for index in reversed(range(len(chat.messages))):
            message = chat.messages[index]
            if message["role"] != "user":
                continue
            text = message["content"]
            tools = {m.get("tool_name") for m in chat.messages[index + 1:] if m["role"] == "tool"}
            if text in launches:
                if "agent" not in tools:
                    if cwd is None:
                        raise RunnerError("agy private setup missing")
                    child = launches[text]
                    return Reply(tool="agent", arguments={"prompt": child.task, "description": child.description,
                                 "preset": _AGY_PRESET, "background": True, "model": _AGY_MODEL, "cwd": str(cwd)})
                break
            if text == cancel_prompt:
                if "agent_cancel" not in tools:
                    if cancel_id is None:
                        raise RunnerError("agy cancel child not observed")
                    return Reply(tool="agent_cancel", arguments={"handle": cancel_id})
                break
            # The product may wake a parent turn on terminal notifications.
            break
        return Reply(text="first-use parent turn complete")

    async def journey(ctx: RunContext, tui: TuiObserver | ServeObserver) -> None:
        from zeta.acp.client import PROMPT_SECONDS, STARTUP_SECONDS

        nonlocal cancel_id
        if not isinstance(tui, TuiObserver) or cwd is None:
            raise RunnerError("agy requires prepared TUI")
        ctx.pass_assertion(_Agy.READY, await tui.wait_ready())
        serve = await ctx.serve(history_fidelity=True)
        seen: set[str] = set()
        a = _Agy
        for (prompt, child), ids in zip(launches.items(), (
            (a.COMPLETE_STARTED, a.COMPLETE_PROGRESS, a.COMPLETE_LIVE, a.COMPLETE_TERMINAL, a.COMPLETE_HISTORY, a.COMPLETE_CARD),
            (a.CANCEL_STARTED, a.CANCEL_PROGRESS, a.CANCEL_LIVE, a.CANCEL_TERMINAL, a.CANCEL_HISTORY, a.CANCEL_CARD),
        ), strict=True):
            start_id, progress_id, live_id, terminal_id, history_id, card_id = ids
            await ctx.submit_tui(prompt)
            started = await serve.wait_started(child.description, timeout=STARTUP_SECONDS)
            run_id = _agy_dict(started, Source.SESSION_HISTORY).get("run_id")
            elapsed, step = _require_agy_row(started, run_id, "running", child)
            if run_id in seen or run_id.partition(":")[0] != serve._session or step != "starting":
                raise _WaitError("distinct agy child_started in the observed session", started, RunnerError("invalid start"))
            seen.add(run_id)
            ctx._runtime.diagnostics.append({"agy_child": run_id, "description": child.description})
            ctx.pass_assertion(start_id, started)
            completed = child.terminal is Terminal.COMPLETED
            # The start marker precedes the ACP handshake. Progress proves prompt dispatch.
            ctx.pass_assertion(progress_id, await _wait_agy_progress(serve, child, run_id, elapsed, STARTUP_SECONDS))
            # The record exists from spawn until production closes the session, so read it right after progress.
            _agy_leader(ctx._runtime, run_id)
            async with asyncio.timeout(PROMPT_SECONDS):
                ctx.pass_assertion(live_id, await _wait_agy_card(tui, child, run_id, "running", None, PROMPT_SECONDS))
                await _agy_parent_call(serve, child, run_id)
                if completed and config.release:
                    # Control only: the synthetic peer may reply after both live proofs.
                    if cwd != cwd.resolve():
                        raise RunnerError("unsafe agy release directory")
                    _write(cwd / config.release, b"")
                elif not completed:
                    async with _wait(ctx._runtime, Stage.CANCEL, "pre-cancel child history", REQUEST_TIMEOUT) as wait:
                        pre_cancel = wait.seen(await serve.child_history(run_id))
                        before, _ = _require_agy_history(pre_cancel, child)
                        ctx._runtime.evidence.row("observed", run_id=run_id, observation=pre_cancel.record())
                    cancel_id = run_id
                    await tui.wait_ready()
                    await ctx.submit_tui(cancel_prompt)
                    ctx.pass_assertion(a.CANCEL_RESULT, await serve.wait_cancel_result(
                        run_id, timeout=PROMPT_SECONDS, exact_tool=True,
                    ))
                terminal = await serve.wait_terminal(run_id, child.terminal, timeout=PROMPT_SECONDS)
                snapshot = _agy_dict(terminal, Source.CHILD_EVENTS)
                for key in ("ended", "listed", "events"):
                    row = replace(terminal, value=snapshot.get(key))
                    # Only the child_ended row carries final_result; list and events rows omit it.
                    _require_agy_row(row, run_id, child.terminal, child, result=key == "ended")
                ctx.pass_assertion(terminal_id, terminal)
                history = ctx._runtime.observe(Source.CHILD_HISTORY, snapshot.get("history"))
                after, persisted = _require_agy_history(history, child, completed=completed)
                if not completed and after != before:
                    raise _WaitError("preserved agy cancel transcript", history, RunnerError("user message ID changed"))
                ctx.pass_assertion(history_id, history)
                ctx.pass_assertion(card_id, await _wait_agy_card(tui, child, run_id, child.terminal, persisted,
                                                                 PROMPT_SECONDS))
                await tui.wait_ready()

    return Scenario(config.name, frozenset({Surface.TUI}), tuple(_Agy), provider, journey, prepare,
                    sandbox=config.sandbox, protect=protect)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    scenarios = {"native-child-cancel": native_child_cancel_scenario, "agy-offline": agy_offline_scenario,
                 "agy-real": agy_real_scenario}
    parser.add_argument("--scenario", required=True, choices=scenarios)
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--surface", choices=list(Surface), type=Surface, default=Surface.TUI)
    parser.add_argument("--agy-command", type=Path, help="agy-real only: resolved absolute agy executable")
    parser.add_argument("--protect-pid", type=int, help="agy-real only: unrelated PID that must survive unchanged")
    args = parser.parse_args()
    real = args.scenario == "agy-real"
    if real != (args.agy_command is not None) or real != (args.protect_pid is not None):
        parser.error("--agy-command and --protect-pid are required for agy-real and rejected for other scenarios")
    if real and args.protect_pid <= 1:
        parser.error("--protect-pid must name a process other than init")
    extra = {"agy": args.agy_command, "protect": args.protect_pid} if real else {}
    try:
        scenario = scenarios[args.scenario](**extra)  # agy-real checks --agy-command here, before any process
        result = asyncio.run(run(scenario, args.evidence, args.surface))
    except (RunnerError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(f"{result.verdict}: {result.terminal_reason}; evidence: {args.evidence}")
    return 0 if result.verdict == "PASS" else 1 if result.claimed else 2


if __name__ == "__main__":
    raise SystemExit(main())

"""One disposable first-use attempt. Only product terminal/RPC output is proof.

Usage: uv run python scripts/first_use_runner.py --scenario native-child-cancel
       --evidence /absolute/new/directory
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import fcntl
import hashlib
import json
import os
import pty
import re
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
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum, StrEnum
from pathlib import Path
from typing import Any

# Same bounds as tests/support/{processes,server_client}.py. Cancellation
# confirmation itself is owned by zeta.agent.background_owner, not this runner.
STARTUP_TIMEOUT = REQUEST_TIMEOUT = 30.0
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


@dataclass(frozen=True, slots=True)
class RunResult:
    verdict: str
    terminal_reason: str
    claimed: bool


def _json(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=True, sort_keys=True, allow_nan=False) + "\n").encode()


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
        self.path, self.scenario = path, scenario
        self.revision = None
        self.stage = Stage.PREFLIGHT
        self.sequence = self.size = 0
        self.last_completed: Stage | None = None
        self.truncated = False
        self.broken = False
        self.journal = path / "journal.jsonl"
        _write(self.journal, b"")
        _sync_dir(path)
        _sync_dir(path.parent)

    def row(self, outcome: str, **fields: Any) -> None:
        # All publishers run synchronously on the run's event-loop thread.
        if self.broken:
            return  # Never append behind a possibly torn or unsynced row.
        data = _json(dict(schema=1, sequence=self.sequence + 1, utc=datetime.now(UTC).isoformat(),
                          scenario=self.scenario, revision=self.revision, stage=self.stage,
                          outcome=outcome, **fields))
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

    def capture(self, name: str, text: str) -> None:
        data = text.encode()
        self.truncated |= len(data) > CAPTURE
        _write(self.path / name, data[:CAPTURE])
        _sync_dir(self.path)

    def freeze(self, result: dict[str, Any], interrupted: Callable[[], bool]) -> None:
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
            if interrupted():
                raise RunnerError("interrupted before result freeze")
            os.replace(pending, final)
            _sync_dir(self.path)
            if interrupted():
                raise RunnerError("interrupted during result freeze")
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
        if not matches:
            raise RunnerError(f"cleanup_unproven: {self.role} identity changed for direct PID {self.process.pid}")

    def send(self, sig: signal.Signals) -> None:
        if self.process.poll() is None:
            self.verify()
            self.process.send_signal(sig)

    async def wait(self, timeout: float) -> int:
        async with asyncio.timeout(timeout):
            while (code := self.process.poll()) is None:
                await asyncio.sleep(0.02)
        return code

    async def close(self) -> None:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            self.send(sig)
            try:
                await self.wait(SHUTDOWN_TIMEOUT / 2)
                return
            except TimeoutError:
                continue
        raise RunnerError(f"cleanup_unproven: {self.role} did not exit")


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
        self.claimed = False
        self.master: int | None = None
        self.tmux: list[str] = []
        self.sockets: set[Path] = set()
        self.peer: ServeObserver | None = None
        self.diagnostics: list[dict[str, Any]] = []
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
            if owned.process.poll() is None:
                raise RunnerError(f"cannot verify direct {role} identity") from exc
        if owned.birth and owned.birth[:2] != (os.getpid(), owned.process.pid):
            raise RunnerError(f"unexpected direct {role} parent/group")
        return owned

    def check(self) -> None:
        for child in self.owned:
            if (code := child.process.poll()) is not None:
                raise RunnerError(f"{child.role} exited with status {code}")

    async def retry(self) -> None:
        self.check()
        # Snapshot read methods have no change subscription. This cadence is
        # not a success condition; only subsequent production data may pass.
        await asyncio.sleep(0.04)

    def tmux_command(self, *args: str) -> str:
        return subprocess.check_output([*self.tmux, *args], cwd=self.cwd, env=self.env,
                                       timeout=2, stderr=subprocess.DEVNULL).decode()

    async def launch(self, surface: Surface, sandbox: list[str]) -> str:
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
        read_fd, write_fd = os.pipe()
        try:
            if slave is not None:
                tty.setraw(slave)
                fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 50, 120, 0, 0))
                # tmux only renders direct product PTY output. It never spawns or owns zeta.
                self.spawn("renderer", [*self.tmux, "display-message", "-I", "-t", "proof"],
                           stdin=self.master, stdout=subprocess.DEVNULL)
            self.product = self.spawn("product", [*sandbox, sys.executable, "-c", _BOOT, str(write_fd), *args],
                                      stdin=slave if slave is not None else subprocess.DEVNULL,
                                      stdout=slave if slave is not None else subprocess.DEVNULL,
                                      pass_fds=(write_fd,))
            os.close(write_fd)
            write_fd = -1
            os.set_blocking(read_fd, False)
            async with asyncio.timeout(STARTUP_TIMEOUT):
                while True:
                    try:
                        value = os.read(read_fd, 4096)
                    except BlockingIOError:
                        await self.retry()
                        continue
                    if not value or not value.endswith(b"\n"):
                        raise RunnerError("product exec/import handshake did not complete")
                    if self.product.process.poll() is not None:
                        raise RunnerError("product exited before claim")
                    self.product.verify()
                    _write(self.evidence.path / "claim.json", _json(self.product.describe()))
                    self.claimed = True
                    _sync_dir(self.evidence.path)
                    imported = _import_path(self.root, value.decode().rstrip("\n"))
                    self.evidence.row("passed", imported=imported, owned=self.identities())
                    return imported
        finally:
            os.close(read_fd)
            if write_fd != -1:
                os.close(write_fd)
            if slave is not None:
                os.close(slave)

    def identities(self) -> list[dict[str, Any]]:
        return [child.describe() for child in self.owned]

    async def cleanup(self) -> tuple[list[str], dict[str, str]]:
        failures = []
        if self.peer:
            self.peer.close()
        if self.master is not None and self.product and self.product.process.poll() is None:
            with contextlib.suppress(OSError):
                os.write(self.master, b"\x04")
            with contextlib.suppress(TimeoutError):
                await self.product.wait(SHUTDOWN_TIMEOUT)
        for child in reversed(self.owned):
            try:
                if child.role == "tmux" and child.process.poll() is None:
                    child.verify()
                    self.tmux_command("kill-server")
                await child.close()
                if child.role == "tmux":
                    (self.private / "tmux.sock").unlink(missing_ok=True)
            except (OSError, RunnerError, subprocess.SubprocessError, TimeoutError) as exc:
                failures.append(str(exc))
                with contextlib.suppress(TimeoutError):
                    await child.wait(SHUTDOWN_TIMEOUT / 2)
        if self.master is not None:
            try:
                os.close(self.master)
            except OSError as exc:
                failures.append(f"PTY cleanup: {exc!r}")
        try:
            await self.provider.close()
        except (OSError, TimeoutError) as exc:
            failures.append(f"listener cleanup: {exc!r}")
        for path in self.sockets:
            if path.exists():
                failures.append(f"socket remained after owner exit: {path.name}")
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
        self._runtime.evidence.enter(Stage.TUI)
        try:
            async with asyncio.timeout(STARTUP_TIMEOUT):
                while True:
                    obs = self.capture()
                    lines = str(obs.value).rstrip().splitlines()
                    if (lines and re.search(rf"^\s*(?:INSERT\s+)?ollama/{re.escape(MODEL)}\s+.*\bidle\b", lines[-1])
                            and any(re.fullmatch(r"\s*›\s+type a message\.\.\.\s*", line) for line in lines[-5:-1])):
                        return obs
                    await self._runtime.retry()
        except TimeoutError as exc:
            raise RunnerError("TUI readiness: expected visible composer, exact model, and idle footer") from exc

    async def wait_contains(self, text: str) -> Observation:
        self._runtime.evidence.enter(Stage.TUI)
        async with asyncio.timeout(REQUEST_TIMEOUT):
            while True:
                obs = self.capture()
                if text in str(obs.value):
                    return obs
                await self._runtime.retry()

    async def wait_card(self, name: str, state: str, tail: str) -> Observation:
        self._runtime.evidence.enter(Stage.TUI)
        async with asyncio.timeout(REQUEST_TIMEOUT):
            while True:
                obs = self.capture()
                # Expanded prompt-toolkit panels have visible box borders.
                cards = re.findall(r"(?ms)^\s*╭[^\n]*\n(.*?)^\s*╰[^\n]*", str(obs.value))
                for card in cards:
                    lines = card.splitlines()
                    if (lines and name in lines[0] and re.search(rf"\b{state}\b", lines[0])
                            and (state == "running" or not re.search(r"\brunning\b", lines[0]))
                            and tail in card):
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
        self._run_id: str | None = None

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

    async def _list(self) -> list[dict[str, Any]]:
        return _rows(await self._rpc("child_run_list", session_id=self._session), "runs")

    async def wait_started(self, task: str) -> Observation:
        self._runtime.evidence.enter(Stage.SERVE)
        async with asyncio.timeout(REQUEST_TIMEOUT):
            while True:
                history = await self.session_history()
                for row in _rows(history.value, "messages"):
                    if row.get("event") == "child_started" and row.get("child", {}).get("description") == task:
                        child = _lifecycle(row, "child_started", "running")
                        self._run_id = child["run_id"]
                        return self._runtime.observe(history.source, child)
                await self._runtime.retry()

    async def wait_running(self, run_id: str) -> Observation:
        self._runtime.evidence.enter(Stage.SERVE)
        async with asyncio.timeout(REQUEST_TIMEOUT):
            while True:
                for child in await self._list():
                    if child.get("run_id") == run_id:
                        if child.get("status") != "running":
                            raise RunnerError(f"child list expected running: {child}")
                        return self._runtime.observe(Source.CHILD_LIST, child)
                await self._runtime.retry()

    async def wait_terminal(self, run_id: str, state: Terminal) -> Observation:
        self._runtime.evidence.enter(Stage.CANCEL)
        if not isinstance(state, Terminal):
            raise RunnerError("expected a terminal lifecycle state")
        async with asyncio.timeout(REQUEST_TIMEOUT):
            while True:
                history = await self.session_history()
                for row in _rows(history.value, "messages"):
                    if row.get("event") == "child_ended" and row.get("run_id") == run_id:
                        child = _lifecycle(row, "child_ended", state)
                        listed = [r for r in await self._list() if r.get("run_id") == run_id and r.get("status") == state]
                        events = await self._rpc("child_run_events", session_id=self._session, run_id=run_id)
                        if not listed or events.get("child", {}).get("status") != state or events["child"].get("run_id") != run_id:
                            raise RunnerError(f"child list/events expected {state} for {run_id}")
                        detail = await self.child_history(run_id)
                        _rows(detail.value, "messages")
                        return self._runtime.observe(Source.CHILD_EVENTS, {"ended": child, "listed": listed[0],
                                                                    "events": events["child"], "history": detail.value})
                await self._runtime.retry()

    async def wait_cancel_result(self, run_id: str) -> Observation:
        self._runtime.evidence.enter(Stage.CANCEL)
        async with asyncio.timeout(REQUEST_TIMEOUT):
            while True:
                history = await self.session_history()
                for row in _rows(history.value, "messages"):
                    result = row.get("tool_result")
                    if isinstance(result, dict):
                        structured = result.get("structured_content")
                        if isinstance(structured, dict) and structured.get("handle") == run_id:
                            if structured.get("status") != "cancellation_confirmed":
                                raise RunnerError(f"agent_cancel result: {structured}")
                            return self._runtime.observe(history.source, structured)
                await self._runtime.retry()


def _rows(value: Any, key: str) -> list[dict[str, Any]]:
    rows = value.get(key) if isinstance(value, dict) else None
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise RunnerError(f"invalid serve {key} rows")
    return rows


def _lifecycle(row: dict[str, Any], event: str, status: str) -> dict[str, Any]:
    child = row.get("child")
    if (not isinstance(child, dict) or child.get("status") != status
            or not isinstance(row.get("run_id"), str) or child.get("run_id") != row["run_id"]):
        raise RunnerError(f"{event} expected {status} and matching run identity: {row}")
    return child


async def _connect(runtime: _Runtime, surface: Surface) -> ServeObserver:
    from zeta.remote.descriptor import Descriptor, descriptor_dir, socket_path

    runtime.evidence.enter(Stage.SERVE)
    session = None
    async with asyncio.timeout(STARTUP_TIMEOUT):
        while True:
            if surface is Surface.TUI:
                paths = list(descriptor_dir(Path(runtime.env["ZETA_HOME"])).glob("*.json"))
                if len(paths) > 1:
                    raise RunnerError("expected one TUI-owned observer descriptor")
                if not paths:
                    await runtime.retry()
                    continue
                descriptor_path = paths[0]
                fd = os.open(descriptor_path, os.O_RDONLY | os.O_NOFOLLOW)
                with os.fdopen(fd, "rb") as stream:
                    metadata = os.fstat(stream.fileno())
                    if not stat.S_ISREG(metadata.st_mode) or metadata.st_uid != os.getuid() or stat.S_IMODE(metadata.st_mode) != 0o600:
                        raise RunnerError("unsafe observer descriptor")
                    desc = Descriptor.decode(stream.read(8193))
                session = desc.session_id
                path = socket_path(Path(runtime.env["ZETA_HOME"]), session)
                if desc.pid != runtime.product.process.pid or Path(desc.socket) != path or descriptor_path.stem != session:
                    raise RunnerError("observer descriptor is not for the direct TUI process")
                runtime.product.verify()
                runtime.sockets.add(path)
            else:
                path = runtime.private / "serve.sock"
            try:
                status = path.lstat()
                if not stat.S_ISSOCK(status.st_mode) or status.st_uid != os.getuid() or status.st_mode & 0o077:
                    raise RunnerError("unsafe production socket")
                reader, writer = await asyncio.open_unix_connection(path, limit=JOURNAL)
                break
            except (FileNotFoundError, ConnectionRefusedError):
                await runtime.retry()
    peer = runtime.peer = ServeObserver(runtime, reader, writer, session)
    hello = await peer._rpc("hello", protocol_version="1.2", features=_FEATURES,
                            role="observer" if surface is Surface.TUI else "controller")
    if not set(_FEATURES[1:]).issubset(hello.get("capabilities", {}).get("features", [])):
        raise RunnerError("production hello did not negotiate child observation features")
    if surface is Surface.SERVE:
        created = await peer._rpc("new_session", provider="ollama", model=MODEL)
        peer._session = created["session"]["session_id"]
    status = await peer.status()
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

    async def serve(self) -> ServeObserver:
        if self._runtime.peer is not None:
            return self._runtime.peer
        return await _connect(self._runtime, Surface.TUI)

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
        if type(assertion) is _Native and assertion in (_Native.LIVE, _Native.TERMINAL_TUI):
            name = "tui-live.txt" if assertion is _Native.LIVE else "tui-terminal.txt"
            evidence.capture(name, str(observation.value))
            observed = {"source": observation.source, "capture": name}
        else:
            observed = observation.record()
        evidence.row("passed", assertion=assertion.value, observation=observed)
        self._required[assertion] = "passed"


def _error(exc: BaseException, evidence: _Evidence) -> dict[str, str]:
    def limit(text: str) -> str:
        data = text.encode(errors="replace")
        evidence.truncated |= len(data) > TAIL
        return data[:TAIL].decode(errors="replace")

    return {"type": type(exc).__name__, "message": limit(str(exc)),
            "traceback": limit("".join(traceback.format_exception(exc)))}


async def _diagnose(runtime: _Runtime, surface: Surface) -> None:
    if runtime.product is None or runtime.product.process.poll() is not None:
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
    root = Path(__file__).resolve().parents[1]
    if not _RUN_LOCK.acquire(blocking=False):
        raise RunnerError("another first-use run already owns this process's signals")
    try:
        evidence = _Evidence(evidence_dir, root, scenario.name)
    except BaseException:
        _RUN_LOCK.release()
        raise
    task = asyncio.current_task()
    loop = asyncio.get_running_loop()
    interrupted: tuple[Stage, int] | None = None
    deferred = False
    previous = {}
    runtime = None
    context = None
    imported = None
    error = None
    failures = []
    before = []
    tails = {}
    reason = "normal_exit"

    def interrupt(signum, _frame):
        nonlocal interrupted
        if interrupted is None:
            interrupted = (evidence.stage, signum)
            if not deferred:
                loop.call_soon_threadsafe(cancel)

    def cancel():
        if not deferred:
            task.cancel(signal.Signals(interrupted[1]).name)

    def failure(exc: BaseException, why: str) -> None:
        nonlocal reason, error
        reason = why
        error = _error(exc, evidence)
        with contextlib.suppress(Exception):
            evidence.row("interrupted" if interrupted else "failed", error=error, terminal_reason=reason,
                         owned=runtime.identities() if runtime else [])

    try:
        for sig in SIGNALS:
            previous[sig] = signal.signal(sig, interrupt)
        try:
            evidence.enter(Stage.PREFLIGHT)
            evidence.revision = _revision(root)
            private = Path(tempfile.mkdtemp(prefix="zf-", dir="/tmp")).resolve()
            runtime = _Runtime(root, private, evidence, scenario)
            port = await runtime.provider.start()
            runtime.environment(port)
            sandbox = _sandbox(port, private, Path(f"/tmp/zeta-{os.getuid()}"))
            context = RunContext(runtime, scenario)
            if scenario.prepare:
                scenario.prepare(context)
            context._preparing = False
            evidence.row("passed", provider="literal loopback listener bound")
            evidence.enter(Stage.STARTUP)
            if interrupted:
                raise RunnerError(signal.Signals(interrupted[1]).name)
            # Resolve whether exec really happened before settling an interrupt.
            deferred = True
            imported = await runtime.launch(surface, sandbox)
            deferred = False
            if interrupted:
                raise RunnerError(signal.Signals(interrupted[1]).name)
            observer = TuiObserver(runtime) if surface is Surface.TUI else await _connect(runtime, surface)
            await scenario.journey(context, observer)
            if any(value != "passed" for value in context._required.values()):
                raise RunnerError("not all required production assertions passed")
            evidence.enter(Stage.SHUTDOWN)
            if runtime.peer:
                runtime.peer.close()
            if surface is Surface.TUI:
                os.write(runtime.master, b"\x04")
            else:
                runtime.product.send(signal.SIGTERM)  # public serve shutdown
            code = await runtime.product.wait(SHUTDOWN_TIMEOUT)
            if code != 0:
                raise RunnerError(f"product exited with status {code}")
            evidence.row("passed", owned=runtime.identities())
        except BaseException as exc:  # noqa: BLE001 - retain any journey failure before teardown
            deferred = True
            why = str(exc).partition(":")[0]
            if interrupted:
                why = f"{interrupted[0]}_interrupted"
            elif why not in {"revision_changed", "wrong_import", "cleanup_unproven"}:
                why = f"{evidence.stage}_failed"
            failure(exc, why)
            if runtime:
                await _diagnose(runtime, surface)
        finally:
            deferred = True
            before = runtime.identities() if runtime else []
            with contextlib.suppress(Exception):
                evidence.enter(Stage.CLEANUP)
            if runtime:
                failures, tails = await runtime.cleanup()
            with contextlib.suppress(Exception):
                evidence.row("failed" if failures else "passed", cleanup=failures, owned=runtime.identities() if runtime else [])
        if failures and error is None:
            failure(RunnerError("; ".join(failures)), "cleanup_unproven")
        if imported is not None:
            try:
                if _revision(root) != evidence.revision:
                    raise RunnerError("revision_changed: HEAD differs from launch")
                observed = (await asyncio.to_thread(subprocess.check_output, [*sandbox, sys.executable, "-c", _IMPORT],
                                                    cwd=root, env=runtime.env, timeout=REQUEST_TIMEOUT)).decode().strip()
                _import_path(root, observed)
            except (OSError, ValueError, RunnerError, subprocess.SubprocessError) as exc:
                why = "wrong_import" if str(exc).startswith("wrong_import:") else "revision_changed"
                if error is None:
                    failure(exc, why)
                else:
                    with contextlib.suppress(Exception):
                        evidence.row("failed", error=_error(exc, evidence), terminal_reason=why)
        if interrupted and error is None:
            failure(RunnerError(signal.Signals(interrupted[1]).name), f"{interrupted[0]}_interrupted")
        try:
            evidence.enter(Stage.FINALIZE)
            if evidence.truncated and error is None:
                failure(RunnerError("bounded evidence was truncated"), "evidence_truncated")
            if evidence.broken and error is None:
                failure(RunnerError("journal append or fsync failed"), "evidence_finalize_failed")
            table = context._required if context else dict.fromkeys(ids, "pending")
            result = {
                "schema": 1, "scenario": scenario.name, "surface": surface, "revision": evidence.revision,
                "imported": imported, "claim": "created" if runtime and runtime.claimed else "not_created",
                "verdict": "FAIL" if error or interrupted or failures or evidence.truncated or evidence.broken else "PASS",
                "terminal_reason": reason, "error": error, "assertions": {key.value: val for key, val in table.items()},
                "stderr_tail": tails, "diagnostics": runtime.diagnostics if runtime else [],
                "owned_before": before, "owned_after": runtime.identities() if runtime else [],
                "last_sequence": evidence.sequence, "last_completed_stage": evidence.last_completed, "cleanup": {"passed": not failures, "errors": failures},
                "truncated": evidence.truncated, "journal_sha256": hashlib.sha256(evidence.journal.read_bytes()).hexdigest(),
            }
            existing_signal = interrupted
            evidence.freeze(result, lambda: interrupted != existing_signal)
            return RunResult(result["verdict"], result["terminal_reason"], result["claim"] == "created")
        except (OSError, ValueError, TypeError, RunnerError) as exc:
            failure(exc, "evidence_finalize_failed")
            return RunResult("FAIL", reason, bool(runtime and runtime.claimed))
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        _RUN_LOCK.release()


class _Native(StrEnum):
    READY = "tui_ready"
    STARTED = "started"
    RUNNING = "running"
    LIVE = "live_tui"
    CANCEL = "cancel_result"
    TERMINAL = "terminal_serve"
    TERMINAL_TUI = "terminal_tui"


def native_child_cancel_scenario() -> Scenario:
    start, cancel = "first-use-native-start", "first-use-native-cancel"
    task, child_prompt, tail = "first-use native child", "first-use-native-child-task", "first-use native child tail"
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
        ctx.pass_assertion(_Native.TERMINAL, await serve.wait_terminal(handle, Terminal.CANCELED))
        ctx.pass_assertion(_Native.TERMINAL_TUI, await tui.wait_card(task, "canceled", tail))
        await tui.wait_ready()

    return Scenario("native-child-cancel", frozenset({Surface.TUI}), tuple(_Native), provider, journey,
                    lambda ctx: ctx.prepare_file("project", "first-use.txt", "private input\n"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", required=True, choices=("native-child-cancel",))
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--surface", choices=list(Surface), type=Surface, default=Surface.TUI)
    args = parser.parse_args()
    try:
        result = asyncio.run(run(native_child_cancel_scenario(), args.evidence, args.surface))
    except (RunnerError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(f"{result.verdict}: {result.terminal_reason}; evidence: {args.evidence}")
    return 0 if result.verdict == "PASS" else 1 if result.claimed else 2


if __name__ == "__main__":
    raise SystemExit(main())

"""Closed Codex invocation grammar and Option D executable admission."""

from __future__ import annotations

import hashlib
import hmac
import os
import selectors
import signal
import stat
import subprocess
import sys
import time
from contextlib import ExitStack, suppress
from dataclasses import dataclass
from pathlib import Path

from ..config.settings import CodexProxyConfig


class CodexStartupError(RuntimeError):
    def __init__(self, code: str, message: str = "Codex subscription proxy could not start.") -> None:
        self.code = code
        super().__init__(message)


def require_platform(platform: str) -> None:
    if platform not in {"darwin", "linux"}:
        raise CodexStartupError("codex_platform_unsupported", "Codex subscription proxy is unsupported on this platform.")


_SUBCOMMANDS = frozenset(["agents", "tcp-tunnel", "exec", "e", "review", "login", "git-credential", "logout", "mcp", "plugin", "app-server", "remote-control", "app", "completion", "update", "doctor", "sandbox", "debug", "execpolicy", "apply", "a", "resume", "queue", "archive", "delete", "migrate-rollouts", "migrate-nfs-db", "unarchive", "fork", "cloud", "cloud-tasks", "responses-api-proxy", "exec-server", "features"])
_ENV_KEYS = ("PATH", "TERM", "COLORTERM", "LANG", "LC_ALL", "LC_CTYPE", "NO_COLOR")
_MAGIC = {
    "linux": {b"\x7fELF"},
    "darwin": {bytes.fromhex(value) for value in (
        "feedface", "cefaedfe", "feedfacf", "cffaedfe", "cafebabe", "bebafeca", "cafebabf", "bfbafeca",
    )},
}


def _utf8(value: str, limit: int | None = None) -> bool:
    try:
        size = len(value.encode("utf-8"))
    except UnicodeError:
        return False
    return "\0" not in value and (limit is None or size <= limit)


@dataclass(frozen=True, slots=True)
class CodexArguments:
    directory: str | None
    no_alt_screen: bool
    prompt: str | None

    def argv(self, executable: str, cwd: Path) -> list[str]:
        args = [executable, "--strict-config", "--no-daemon"]
        if self.directory is not None:
            args.extend(("--cd", str(cwd)))
        if self.no_alt_screen:
            args.append("--no-alt-screen")
        if self.prompt is not None:
            args.extend(("--", self.prompt))
        return args


def parse_arguments(args: list[str]) -> CodexArguments:
    invalid = CodexStartupError("codex_config_invalid")
    directory = prompt = None
    no_alt = False
    i = 0
    while i < len(args):
        arg = args[i]
        i += 1
        if arg in {"--cd", "-C"} and directory is None:
            if i == len(args) or not args[i] or not _utf8(args[i]):
                raise invalid
            directory = args[i]
            i += 1
        elif arg == "--no-alt-screen" and not no_alt:
            no_alt = True
        else:
            if arg == "--":
                if i == len(args):
                    raise invalid
                arg = args[i]
                i += 1
            elif arg.startswith("-") or arg in _SUBCOMMANDS:
                raise invalid
            if not arg or i != len(args) or not _utf8(arg, 65_536):
                raise invalid
            prompt = arg
    return CodexArguments(directory, no_alt, prompt)


def child_environment(home: Path) -> dict[str, str]:
    env = {name: value for name in _ENV_KEYS if (value := os.environ.get(name)) is not None and _utf8(value)}
    env.update(HOME=str(home), CODEX_HOME=str(home), GIT_TERMINAL_PROMPT="0", PAGER="cat", GIT_PAGER="cat")
    return env


def _identity(info: os.stat_result) -> tuple[int, ...]:
    return (info.st_dev, info.st_ino, info.st_uid, info.st_mode, info.st_nlink, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _trusted(info: os.stat_result) -> bool:
    return info.st_uid in {0, os.geteuid()} and not info.st_mode & (stat.S_IWGRP | stat.S_IWOTH)


def admit_executable(config: CodexProxyConfig, platform: str) -> None:
    require_platform(platform)
    try:
        _check_executable(config, platform)
    except (OSError, ValueError, NotImplementedError) as exc:
        raise CodexStartupError("codex_executable_untrusted") from exc


def _check_executable(config: CodexProxyConfig, platform: str) -> None:
    components = config.executable.split("/")
    if components[0] or any(part in {"", ".", ".."} for part in components[1:]) or len(components) < 2:
        raise CodexStartupError("codex_config_invalid")
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC
    with ExitStack() as cleanup:
        directory = os.open("/", flags | os.O_DIRECTORY)
        cleanup.callback(os.close, directory)
        if not _trusted(os.fstat(directory)):
            raise ValueError
        for component in components[1:-1]:
            directory = os.open(component, flags | os.O_DIRECTORY, dir_fd=directory)
            cleanup.callback(os.close, directory)
            if not _trusted(os.fstat(directory)):
                raise ValueError
        name = components[-1]
        before = os.stat(name, dir_fd=directory, follow_symlinks=False)
        if not _trusted(before) or not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            raise ValueError
        fd = os.open(name, flags | os.O_NONBLOCK, dir_fd=directory)
        cleanup.callback(os.close, fd)
        if _identity(os.fstat(fd)) != _identity(before) or not before.st_mode & stat.S_IXUSR:
            raise ValueError
        # macOS access(2) uses the real IDs; refuse when they cannot certify effective access.
        if os.access in os.supports_effective_ids:
            executable = os.access(config.executable, os.X_OK, effective_ids=True)
        else:
            executable = os.geteuid() == os.getuid() and os.getegid() == os.getgid() and os.access(config.executable, os.X_OK)
        if not executable:
            raise ValueError
        magic = os.read(fd, 4)
        if magic not in _MAGIC[platform]:
            raise ValueError
        digest = hashlib.sha256(magic)
        while piece := os.read(fd, 1 << 20):
            digest.update(piece)
        after = os.stat(name, dir_fd=directory, follow_symlinks=False)
        if _identity(before) != _identity(after) or _identity(before) != _identity(os.fstat(fd)):
            raise CodexStartupError("codex_executable_mismatch")
        if not hmac.compare_digest(digest.hexdigest(), config.sha256):
            raise CodexStartupError("codex_executable_mismatch")


def platform_identity() -> str:
    return sys.platform


def _signal_unreaped_group(pid: int, signum: int) -> None:
    with suppress(ProcessLookupError):
        try:
            os.killpg(pid, signum)
        except PermissionError:
            # Darwin can reject groups with no live members; the unreaped leader still pins this PID.
            os.kill(pid, signum)


def _terminate(process: subprocess.Popen) -> None:
    _signal_unreaped_group(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=1)
    except subprocess.TimeoutExpired:
        _signal_unreaped_group(process.pid, signal.SIGKILL)
        process.wait()


def _probe_output(process: subprocess.Popen, deadline: float) -> tuple[bytes, bytes, int]:
    assert process.stdout is not None and process.stderr is not None
    output: tuple[bytearray, bytearray] = bytearray(), bytearray()
    with selectors.DefaultSelector() as selector:
        selector.register(process.stdout, selectors.EVENT_READ, output[0])
        selector.register(process.stderr, selectors.EVENT_READ, output[1])
        while selector.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not (ready := selector.select(remaining)):
                raise TimeoutError
            for key, _ in ready:
                data = os.read(key.fd, 4097 - len(key.data))
                if not data:
                    selector.unregister(key.fileobj)
                    continue
                key.data.extend(data)
                if len(key.data) > 4096:
                    raise ValueError("probe output overflow")
    return bytes(output[0]), bytes(output[1]), process.wait(timeout=max(0, deadline - time.monotonic()))


class CodexChildOwner:
    """Own the terminal snapshot, one bounded version probe, and one main child."""

    def __init__(self, config: CodexProxyConfig, platform: str, *, _popen=subprocess.Popen) -> None:
        require_platform(platform)
        import termios

        self._config, self._platform, self._popen = config, platform, _popen
        self._terminal = termios
        self._process: subprocess.Popen | None = None
        self._status: int | None = None
        try:
            self._tty = os.open("/dev/tty", os.O_RDWR | os.O_NOCTTY | os.O_CLOEXEC)
        except OSError as exc:
            raise CodexStartupError("codex_terminal_unavailable") from exc
        try:
            self._group = os.tcgetpgrp(self._tty)
            self._attributes = termios.tcgetattr(self._tty)
            if self._group != os.getpgrp() or not all(os.isatty(fd) for fd in (0, 1, 2)):
                raise ValueError
        except (OSError, ValueError, termios.error) as exc:
            os.close(self._tty)
            raise CodexStartupError("codex_terminal_unavailable") from exc

    def _spawn(self, argv: list[str], cwd: Path, env: dict[str, str], **streams) -> subprocess.Popen:
        return self._popen(argv, cwd=cwd, env=env, shell=False, process_group=0, restore_signals=True, close_fds=True, **streams)

    def probe(self, cwd: Path, env: dict[str, str]) -> None:
        admit_executable(self._config, self._platform)
        deadline = time.monotonic() + 2
        try:
            child = self._spawn(
                [self._config.executable, "--version"], cwd, env,
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
            with ExitStack() as pipes:
                pipes.enter_context(child.stdout)
                pipes.enter_context(child.stderr)
                try:
                    stdout, stderr, status = _probe_output(child, deadline)
                except (OSError, ValueError, subprocess.TimeoutExpired):
                    _terminate(child)
                    raise
            if status < 0:
                raise ValueError("probe signaled")
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            raise CodexStartupError("codex_version_probe_failed") from exc
        if status != 0 or stderr or stdout != b"codex-cli 0.172.0\n":
            raise CodexStartupError("codex_version_mismatch")

    def _foreground(self, group: int, *, restore: bool = False) -> None:
        mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTTOU})
        try:
            os.tcsetpgrp(self._tty, group)
            if restore:
                self._terminal.tcsetattr(self._tty, self._terminal.TCSANOW, self._attributes)
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, mask)

    def start(self, args: CodexArguments, cwd: Path, env: dict[str, str]) -> None:
        if self._process is not None:
            raise RuntimeError("Codex child already started")
        try:
            admit_executable(self._config, self._platform)
            self._process = self._spawn(args.argv(self._config.executable, cwd), cwd, env)
            self._foreground(self._process.pid)
        except (CodexStartupError, OSError, ValueError, subprocess.SubprocessError) as exc:
            raise CodexStartupError("codex_child_start_failed") from exc

    def status(self) -> int | None:
        process = self._process
        if process is None or self._status is not None:
            return self._status
        pid, status = os.waitpid(process.pid, os.WNOHANG | os.WUNTRACED)
        if not pid:
            return None
        if os.WIFSTOPPED(status):
            self._foreground(self._group, restore=True)
            os.kill(os.getpid(), os.WSTOPSIG(status))
            os.killpg(process.pid, signal.SIGCONT)
            self._foreground(process.pid)
            return None
        self._status = process.returncode = os.waitstatus_to_exitcode(status)
        return self._status

    def settle(self) -> None:
        tty, self._tty = self._tty, -1
        if tty < 0:
            return
        self._tty = tty
        try:
            try:
                if self._process is not None and self._status is None:
                    _terminate(self._process)
                    self._status = self._process.returncode
            finally:
                self._foreground(self._group, restore=True)
        finally:
            self._tty = -1
            os.close(tty)

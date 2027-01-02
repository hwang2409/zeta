"""Keep `zeta serve --web` always on as a per-user launchd agent or systemd user unit.

The unit file is the only record: `status` and the first-run hint read the port
and origin back from its command line. One home has one unit; its label comes
from the home, so a second home never replaces the default home's service.

Upgrades need nothing here: a serve host parks by exec'ing the upgrade waiter
in the same pid, so the service manager sees no exit. A fallback exit on the
upgrade path is restarted by KeepAlive / Restart=always on the new code.
"""

from __future__ import annotations

import hashlib
import json
import os
import plistlib
import shlex
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

_TAILSCALE_APP = "/Applications/Tailscale.app/Contents/MacOS/Tailscale"
_ANSWER_SECONDS = 20.0
LOG_NAME = "web-service.log"


def tailscale_cli() -> str | None:
    """Path to the Tailscale CLI on PATH or inside the macOS app bundle, or None."""
    return shutil.which("tailscale") or (_TAILSCALE_APP if os.access(_TAILSCALE_APP, os.X_OK) else None)


class WebServiceError(Exception):
    """A refusal with a message for the operator; nothing was changed after it."""


class System(Protocol):
    """Every side effect outside the user's home directory tree."""

    platform: str
    uid: int

    def run(self, argv: Sequence[str]) -> tuple[int, str]: ...

    def tailscale(self) -> str | None: ...

    def port_pids(self, port: int) -> tuple[bool, tuple[int, ...]]: ...

    def socket_pids(self, path: Path) -> tuple[bool, tuple[int, ...]]: ...

    def answers(self, port: int) -> bool: ...

    def sleep(self, seconds: float) -> None: ...


class HostSystem:
    def __init__(self) -> None:
        self.platform = sys.platform
        self.uid = os.getuid()

    def run(self, argv: Sequence[str]) -> tuple[int, str]:
        try:
            done = subprocess.run(list(argv), capture_output=True, text=True, timeout=30, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return 127, str(exc)
        return done.returncode, done.stdout + done.stderr

    def tailscale(self) -> str | None:
        return tailscale_cli()

    def port_pids(self, port: int) -> tuple[bool, tuple[int, ...]]:
        with socket.socket() as probe:
            try:
                probe.bind(("127.0.0.1", port))
                return False, ()
            except OSError:
                pass
        if shutil.which("lsof") is None:
            return True, ()
        _, out = self.run(["lsof", "-nP", "-t", f"-iTCP:{port}", "-sTCP:LISTEN"])
        return True, tuple(int(line) for line in out.split() if line.isdigit())

    def socket_pids(self, path: Path) -> tuple[bool, tuple[int, ...]]:
        from .server.transport import _UnixSocketListener

        if not _UnixSocketListener.is_listening(path):
            return False, ()
        if shutil.which("lsof") is None:
            return True, ()
        targets = [str(candidate) for candidate in (path, Path(f"{path}.lock")) if candidate.exists()]
        if not targets:
            return True, ()
        _, out = self.run(["lsof", "-nP", "-t", "--", *targets])
        return True, tuple(dict.fromkeys(int(line) for line in out.split() if line.isdigit()))

    def answers(self, port: int) -> bool:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=1) as response:
                return response.status == 200
        except (OSError, urllib.error.URLError):
            return False

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)


@dataclass(frozen=True, slots=True)
class Unit:
    """What the unit runs; rendered to bytes by its manager."""

    program: str
    home: Path
    port: int
    origin: str | None
    path_env: str

    @property
    def argv(self) -> list[str]:
        origin = [] if self.origin is None else ["--web-origin", self.origin]
        return [self.program, "serve", "--web", "--ws", str(self.port), "--read-scope", "home", *origin]

    @property
    def log(self) -> Path:
        return self.home / "logs" / LOG_NAME


def _suffix(home: Path) -> str:
    default = (Path.home() / ".zeta").resolve()
    return "" if home == default else hashlib.sha256(str(home).encode()).hexdigest()[:8]


class _Manager(Protocol):
    name: str
    path: Path

    def render(self, unit: Unit) -> bytes: ...

    def installed_argv(self) -> list[str] | None: ...

    def pid(self) -> int | None: ...

    def loaded(self) -> bool: ...

    def runtime(self) -> tuple[int | None, str | None]: ...

    def start(self, *, changed: bool, say: Callable[[str], None] = print) -> None: ...

    def stop(self) -> None: ...


class _Launchd:
    def __init__(self, system: System, user_home: Path, home: Path) -> None:
        suffix = _suffix(home)
        self._system = system
        self.name = "dev.zeta.web" + (f".{suffix}" if suffix else "")
        self.path = user_home / "Library" / "LaunchAgents" / f"{self.name}.plist"
        self._domain = f"gui/{system.uid}"
        self._target = f"{self._domain}/{self.name}"

    def render(self, unit: Unit) -> bytes:
        return plistlib.dumps({
            "Label": self.name,
            "ProgramArguments": unit.argv,
            "EnvironmentVariables": {"ZETA_HOME": str(unit.home), "PATH": unit.path_env},
            "WorkingDirectory": str(Path.home()),
            "RunAtLoad": True,
            "KeepAlive": True,
            "ThrottleInterval": 10,
            "ProcessType": "Interactive",
            "StandardOutPath": str(unit.log),
            "StandardErrorPath": str(unit.log),
        }, sort_keys=True)

    def installed_argv(self) -> list[str] | None:
        try:
            argv = plistlib.loads(self.path.read_bytes()).get("ProgramArguments")
        except (OSError, ValueError, plistlib.InvalidFileException):
            return None
        return argv if isinstance(argv, list) and all(isinstance(item, str) for item in argv) else None

    def _print(self) -> dict[str, str] | None:
        rc, out = self._system.run(["launchctl", "print", self._target])
        if rc != 0:
            return None
        fields: dict[str, str] = {}
        for line in out.splitlines():
            key, sep, value = line.strip().partition(" = ")
            if sep and key not in fields:
                fields[key] = value
        return fields

    def runtime(self) -> tuple[int | None, str | None]:
        fields = self._print() or {}
        value = fields.get("pid", "")
        return (int(value) if value.isdigit() else None), fields.get("last exit code")

    def pid(self) -> int | None:
        return self.runtime()[0]

    def loaded(self) -> bool:
        return self._print() is not None

    def start(self, *, changed: bool, say: Callable[[str], None] = print) -> None:
        if self.loaded():
            if not changed:
                self._system.run(["launchctl", "kickstart", self._target])
                return
            self._system.run(["launchctl", "bootout", self._target])
        # bootout finishes asynchronously; bootstrap fails until the old job is gone.
        for _ in range(20):
            rc, out = self._system.run(["launchctl", "bootstrap", self._domain, str(self.path)])
            if rc == 0:
                return
            self._system.sleep(0.5)
        raise WebServiceError(f"launchctl bootstrap failed: {out.strip()}")

    def stop(self) -> None:
        if self.loaded():
            self._system.run(["launchctl", "bootout", self._target])


class _Systemd:
    def __init__(self, system: System, user_home: Path, home: Path) -> None:
        suffix = _suffix(home)
        self._system = system
        self.name = "zeta-web" + (f"-{suffix}" if suffix else "") + ".service"
        self.path = user_home / ".config" / "systemd" / "user" / self.name

    def render(self, unit: Unit) -> bytes:
        def quote(value: str) -> str:
            escaped = value.replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%").replace("$", "$$")
            return f'"{escaped}"'

        return "\n".join((
            "[Unit]",
            "Description=zeta web app",
            "",
            "[Service]",
            f"ExecStart={' '.join(quote(arg) for arg in unit.argv)}",
            f"Environment={quote('ZETA_HOME=' + str(unit.home))}",
            f"Environment={quote('PATH=' + unit.path_env)}",
            f"WorkingDirectory={Path.home()}",
            f"StandardOutput=append:{unit.log}",
            f"StandardError=append:{unit.log}",
            "Restart=always",
            "RestartSec=2",
            "",
            "[Install]",
            "WantedBy=default.target",
            "",
        )).encode()

    def installed_argv(self) -> list[str] | None:
        try:
            text = self.path.read_text()
        except OSError:
            return None
        for line in text.splitlines():
            if line.startswith("ExecStart="):
                try:
                    return [arg.replace("%%", "%").replace("$$", "$")
                            for arg in shlex.split(line.removeprefix("ExecStart="))]
                except ValueError:
                    return None
        return None

    def _show(self, prop: str) -> str:
        _, out = self._system.run(["systemctl", "--user", "show", "-p", prop, "--value", self.name])
        return out.strip()

    def pid(self) -> int | None:
        value = self._show("MainPID")
        return int(value) if value.isdigit() and value != "0" else None

    def loaded(self) -> bool:
        return self._show("ActiveState") in {"active", "activating", "reloading"}

    def runtime(self) -> tuple[int | None, str | None]:
        return self.pid(), self._show("ExecMainStatus") or None

    def start(self, *, changed: bool, say: Callable[[str], None] = print) -> None:
        for argv in (["daemon-reload"], ["enable", self.name], ["restart" if changed else "start", self.name]):
            rc, out = self._system.run(["systemctl", "--user", *argv])
            if rc != 0:
                raise WebServiceError(f"systemctl --user {' '.join(argv)} failed: {out.strip()}")
        rc, out = self._system.run(["loginctl", "show-user", str(self._system.uid), "-p", "Linger", "--value"])
        if rc == 0 and out.strip() == "no":
            say("zeta web: lingering is off; run `loginctl enable-linger` so the service survives logout and reboot")

    def stop(self) -> None:
        self._system.run(["systemctl", "--user", "disable", "--now", self.name])


def _manager(system: System, user_home: Path, home: Path) -> _Manager:
    if system.platform == "darwin":
        return _Launchd(system, user_home, home)
    if system.platform.startswith("linux"):
        return _Systemd(system, user_home, home)
    raise WebServiceError(f"zeta web supports macOS and Linux, not {system.platform}")


@dataclass(frozen=True, slots=True)
class _Tailnet:
    binary: str
    dns_name: str
    https_port: int
    mapped: str | None  # the proxy target already on https_port; "" for a non-proxy entry

    @property
    def origin(self) -> str:
        return f"https://{self.dns_name}:{self.https_port}"


def _mapping(config: object, dns: str, port: int) -> str | None:
    if not isinstance(config, dict) or str(port) not in (config.get("TCP") or {}):
        return None
    handlers = ((config.get("Web") or {}).get(f"{dns}:{port}") or {}).get("Handlers") or {}
    proxy = (handlers.get("/") or {}).get("Proxy") if len(handlers) == 1 else None
    return proxy if isinstance(proxy, str) else ""


def _tailnet(system: System, https_port: int) -> _Tailnet | None:
    binary = system.tailscale()
    if binary is None:
        return None
    rc, out = system.run([binary, "status", "--json"])
    try:
        state = json.loads(out) if rc == 0 else {}
        running = state.get("BackendState") == "Running"
        dns_name = str(state.get("Self", {}).get("DNSName", "")).rstrip(".")
    except (ValueError, AttributeError):
        running, dns_name = False, ""
    if not running or not dns_name:
        return None
    rc, out = system.run([binary, "serve", "status", "--json"])
    try:
        config = json.loads(out) if rc == 0 and out.strip() else {}
    except ValueError:
        config = {}
    return _Tailnet(binary, dns_name, https_port, _mapping(config, dns_name, https_port))


def _program(argv0: str) -> str:
    """The installed console entry this command ran as, as an absolute path."""
    from .upgrade._waiter import _program as resolve

    program = resolve(argv0) if Path(argv0).name == "zeta" else None
    program = program or shutil.which("zeta")
    if program is None:
        raise WebServiceError("cannot find the installed `zeta` command; run this from the installed zeta")
    return os.path.abspath(program)


def _local_url(port: int) -> str:
    return f"http://127.0.0.1:{port}/"


def _flag(argv: Sequence[str], flag: str) -> str | None:
    return argv[argv.index(flag) + 1] if flag in argv[:-1] else None


def _urls(argv: Sequence[str]) -> tuple[int | None, list[str]]:
    port = _flag(argv, "--ws")
    origin = _flag(argv, "--web-origin")
    if port is None or not port.isdigit():
        return None, []
    return int(port), ([f"{origin}/"] if origin else []) + [_local_url(int(port))]


def install(*, home: Path, port: int, https_port: int, argv0: str, system: System, user_home: Path,
            path_env: str, say: Callable[[str], None] = print) -> list[str]:
    """Make the web app always on; idempotent. Returns its URLs once it answers."""
    manager = _manager(system, user_home, home)
    tailnet = _tailnet(system, https_port)
    target = f"http://127.0.0.1:{port}"
    if tailnet is not None and tailnet.mapped not in (None, target):
        raise WebServiceError(
            f"tailscale serve https:{https_port} already maps to {tailnet.mapped or 'a non-proxy entry'}; "
            f"set [web] https_port to a free port or remove that mapping")
    kept_origin = None if tailnet is not None else _flag(manager.installed_argv() or (), "--web-origin")
    origin = tailnet.origin if tailnet is not None else kept_origin
    unit = Unit(_program(argv0), home, port, origin, path_env)
    content = manager.render(unit)
    try:
        current = manager.path.read_bytes()
    except OSError:
        current = None
    running = manager.pid()
    sock = home / "run" / "serve.sock"
    sock_held, sock_holders = system.socket_pids(sock)
    if sock_held and (running is None or (sock_holders and running not in sock_holders)):
        who = f" (pid {', '.join(map(str, sock_holders))})" if sock_holders else ""
        raise WebServiceError(
            f"another zeta serve{who} is already listening on {sock}; "
            "stop it, then run zeta web install again")
    held, holders = system.port_pids(port)
    if held and (running is None or (holders and running not in holders)):
        who = f"pid {', '.join(map(str, holders))}" if holders else "another process"
        raise WebServiceError(
            f"port {port} is held by {who}, not this service; stop it or set [web] port to a free port")
    if kept_origin is not None:
        say(f"zeta web: tailscale not running; kept {kept_origin}")
    changed = current != content
    if changed:
        try:
            unit.log.parent.mkdir(parents=True, exist_ok=True)
            manager.path.parent.mkdir(parents=True, exist_ok=True)
            manager.path.write_bytes(content)
        except OSError as exc:
            raise WebServiceError(f"cannot write {manager.path}: {exc.strerror}") from None
    if changed or running is None:
        manager.start(changed=changed, say=say)
        say(f"zeta web: {'installed' if changed else 'started'} {manager.name} ({manager.path})")
    else:
        say(f"zeta web: {manager.name} unchanged and running (pid {running})")
    if tailnet is not None and tailnet.mapped is None:
        rc, out = system.run([tailnet.binary, "serve", "--bg", f"--https={https_port}", target])
        if rc != 0:
            raise WebServiceError(f"tailscale serve failed: {out.strip()}")
        say(f"zeta web: tailscale serve https:{https_port} -> {target} added")
    deadline = time.monotonic() + _ANSWER_SECONDS
    while not system.answers(port):
        if time.monotonic() >= deadline:
            raise WebServiceError(f"the service did not answer on port {port} within 20 s; see {unit.log}")
        system.sleep(0.25)
    return _urls(unit.argv)[1]


@dataclass(frozen=True, slots=True)
class Status:
    installed: bool
    name: str
    unit_path: Path
    pid: int | None
    port: int | None
    urls: list[str]
    log: Path
    last_exit: str | None


def status(*, home: Path, system: System, user_home: Path) -> Status:
    manager = _manager(system, user_home, home)
    argv = manager.installed_argv()
    port, urls = _urls(argv or [])
    pid, last_exit = manager.runtime()
    return Status(argv is not None, manager.name, manager.path, pid, port, urls,
                  home / "logs" / LOG_NAME, last_exit)


def uninstall(*, home: Path, https_port: int, tailscale: bool, system: System, user_home: Path,
              say: Callable[[str], None] = print) -> None:
    manager = _manager(system, user_home, home)
    port, _ = _urls(manager.installed_argv() or [])
    manager.stop()
    if manager.path.exists():
        manager.path.unlink()
        say(f"zeta web: removed {manager.name} ({manager.path})")
    else:
        say(f"zeta web: {manager.name} is not installed")
    if not tailscale:
        say(f"zeta web: left any tailscale serve mapping on https:{https_port}; pass --tailscale to remove it")
        return
    tailnet = _tailnet(system, https_port)
    if tailnet is None or tailnet.mapped is None:
        return
    if port is None or tailnet.mapped != f"http://127.0.0.1:{port}":
        say(f"zeta web: tailscale serve https:{https_port} maps to {tailnet.mapped or 'a non-proxy entry'}, "
            "not this service; left it")
        return
    rc, out = system.run([tailnet.binary, "serve", f"--https={https_port}", "off"])
    if rc != 0:
        raise WebServiceError(f"tailscale serve off failed: {out.strip()}")
    say(f"zeta web: removed tailscale serve https:{https_port}")


def hint(home: Path) -> str | None:
    """One first-run line: the installed service's URL, or how to install it."""
    try:
        manager = _manager(HostSystem(), Path.home(), home.resolve())
    except WebServiceError:
        return None
    _, urls = _urls(manager.installed_argv() or [])
    return f"web app: {urls[0]}" if urls else "open zeta in a browser: run `zeta web install`"

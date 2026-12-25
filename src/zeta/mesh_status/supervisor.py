"""The user supervisor for one node session: launchd on macOS, systemd --user on Linux."""

from __future__ import annotations

import errno
import os
import plistlib
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .._unix_permissions import publish
from ..core.session import login_home

_LABEL = "io.github.hwang2409.zeta.node."
_COMMAND_SECONDS = 10
_MAX_UNIT_BYTES = 64 << 10
# Folders a launchd job cannot read without a TCC grant (inferred; design 9.2).
_TCC_FOLDERS = ("Desktop", "Documents", "Downloads")
_SYSTEMD_RUNNING = frozenset({"initializing", "starting", "running", "degraded"})


class SupervisorError(RuntimeError):
    """A supervisor command failed; the message names the command, never its output."""


@dataclass(frozen=True, slots=True)
class Unit:
    name: str
    path: Path
    text: bytes


def _systemd_quote(value: str, *, command: bool) -> str:
    if not value.isprintable():
        raise ValueError("unit value is not printable")
    value = value.replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%")
    return '"' + (value.replace("$", "$$") if command else value) + '"'


class Supervisor:
    """Install and start the unit that runs `zeta resident run` for one exact session.

    `run` executes one supervisor command (`launchctl` or `systemctl`); tests pass a fake.
    """

    def __init__(self, *, system: str = sys.platform, user_home: Path | None = None,
                 run: Callable[..., subprocess.CompletedProcess] = subprocess.run) -> None:
        self.system = system
        self.user_home = login_home() if user_home is None else user_home
        self._run = run
        self._domain = f"gui/{os.getuid()}"

    def unit(self, home: Path, session_id: str, project_id: str, executable: Path) -> Unit:
        argv = [str(executable), "resident", "run", "--session", session_id, "--project", project_id]
        if self.system == "darwin":
            label = _LABEL + session_id
            text = plistlib.dumps({
                "Label": label, "ProgramArguments": argv,
                "EnvironmentVariables": {"ZETA_HOME": str(home)},
                "RunAtLoad": True, "KeepAlive": {"SuccessfulExit": False},
            })
            return Unit(label, self.user_home / "Library" / "LaunchAgents" / f"{label}.plist", text)
        name = f"zeta-node-{session_id}.service"
        exec_start = " ".join(_systemd_quote(arg, command=True) for arg in argv)
        text = (
            f"[Unit]\nDescription=zeta mesh node {session_id}\n\n"
            f"[Service]\nEnvironment={_systemd_quote('ZETA_HOME=' + str(home), command=False)}\n"
            f"ExecStart={exec_start}\nRestart=on-failure\n\n"
            "[Install]\nWantedBy=default.target\n"
        ).encode()
        return Unit(name, self.user_home / ".config" / "systemd" / "user" / name, text)

    def _command(self, *argv: str) -> subprocess.CompletedProcess | None:
        try:
            return self._run(argv, capture_output=True, text=True, timeout=_COMMAND_SECONDS, check=False)
        except (OSError, subprocess.SubprocessError):
            return None

    def _require(self, *argv: str) -> None:
        result = self._command(*argv)
        if result is None or result.returncode != 0:
            raise SupervisorError(" ".join(argv[:3]) + " failed")

    def available(self) -> bool:
        if self.system == "darwin":
            result = self._command("launchctl", "print", self._domain)
            return result is not None and result.returncode == 0
        if self.system.startswith("linux"):
            result = self._command("systemctl", "--user", "is-system-running")
            return result is not None and result.stdout.strip() in _SYSTEMD_RUNNING
        return False

    def permission_action(self) -> str:
        if self.system == "darwin":
            return (f"log in to this Mac's desktop as this user (launchd domain {self._domain} "
                    "is not available to this login), then rerun zeta mesh join")
        if self.system.startswith("linux"):
            return "start the systemd user manager (loginctl enable-linger \"$USER\"), then rerun zeta mesh join"
        return "this platform has no supported user supervisor (launchd or systemd --user)"

    def stop_command(self, unit: Unit) -> str:
        if self.system == "darwin":
            return f"launchctl bootout {self._domain}/{unit.name}"
        return f"systemctl --user stop {unit.name}"

    def background_blocked(self, path: Path) -> bool:
        """Whether a supervised background process needs a TCC grant to use `path`."""
        if self.system != "darwin":
            return False
        resolved = path.resolve()
        blocked = [self.user_home.resolve() / folder for folder in _TCC_FOLDERS] + [Path("/Volumes")]
        return any(resolved.is_relative_to(folder) for folder in blocked)

    def installed(self, unit: Unit) -> bool:
        """Whether the unit file holds exactly this unit's text."""
        try:
            fd = os.open(unit.path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except OSError as exc:
            if exc.errno in (errno.ENOENT, errno.ELOOP, errno.ENOTDIR):
                return False
            raise
        with os.fdopen(fd, "rb") as stream:
            return stream.read(_MAX_UNIT_BYTES + 1) == unit.text

    def install(self, unit: Unit) -> bool:
        """Write the owner-only unit file; return False when it already holds this text."""
        if self.installed(unit):
            return False
        unit.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        directory = os.open(unit.path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            publish(directory, unit.path.name, unit.text)
        finally:
            os.close(directory)
        return True

    def loaded(self, unit: Unit) -> bool:
        if self.system == "darwin":
            result = self._command("launchctl", "print", f"{self._domain}/{unit.name}")
        else:
            result = self._command("systemctl", "--user", "is-active", unit.name)
        return result is not None and result.returncode == 0

    def start(self, unit: Unit, *, replaced: bool) -> None:
        """Load and start the unit; a replaced unit that is loaded is restarted with the new text."""
        loaded = self.loaded(unit)
        if self.system == "darwin":
            if loaded and replaced:
                self._require("launchctl", "bootout", f"{self._domain}/{unit.name}")
            if replaced or not loaded:
                self._require("launchctl", "bootstrap", self._domain, str(unit.path))
            return
        self._require("systemctl", "--user", "daemon-reload")
        self._require("systemctl", "--user", "enable", unit.name)
        if loaded and replaced:
            self._require("systemctl", "--user", "restart", unit.name)
        elif not loaded:
            self._require("systemctl", "--user", "start", unit.name)

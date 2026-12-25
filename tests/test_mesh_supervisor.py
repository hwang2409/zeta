"""Exact node supervisor unit text and file mode (slice-7B PR 4); a fake runner stands in for launchctl/systemctl."""

from __future__ import annotations

import os
import plistlib
import stat
import subprocess
from pathlib import Path

import pytest

from zeta.mesh_status.supervisor import Supervisor

SESSION = "0123456789abcdef0123456789abcdef"
PROJECT = "p_" + "a" * 32


class FakeRunner:
    def __init__(self, failing: tuple[str, ...] = ()) -> None:
        self.commands: list[tuple[str, ...]] = []
        self.loaded: set[str] = set()
        self.failing = failing

    def __call__(self, argv, **_kwargs) -> subprocess.CompletedProcess:
        self.commands.append(tuple(argv))
        verb = argv[1] if argv[0] == "launchctl" else argv[2]
        if verb in self.failing:
            return subprocess.CompletedProcess(argv, 5, "", "")
        if verb in ("bootstrap", "start"):
            self.loaded.add(argv[-1].rsplit("/", 1)[-1].removesuffix(".plist"))
        if verb == "bootout":
            self.loaded.discard(argv[-1].rsplit("/", 1)[-1])
        if verb == "print" and argv[-1].count("/") == 2:
            return subprocess.CompletedProcess(argv, 0 if argv[-1].rsplit("/", 1)[1] in self.loaded else 113, "", "")
        if verb == "is-active":
            return subprocess.CompletedProcess(argv, 0 if argv[-1] in self.loaded else 3, "", "")
        if verb == "is-system-running":
            return subprocess.CompletedProcess(argv, 1, "degraded\n", "")
        return subprocess.CompletedProcess(argv, 0, "", "")


def _mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


@pytest.mark.platform
def test_launchd_plist_text_quoting_mode_and_equal_unit_noop(tmp_path: Path) -> None:
    runner = FakeRunner()
    supervisor = Supervisor(system="darwin", user_home=tmp_path, run=runner)
    home = tmp_path / "zeta home & <x>"
    exe = tmp_path / "bin" / "zeta"
    unit = supervisor.unit(home, SESSION, PROJECT, exe)

    label = f"io.github.hwang2409.zeta.node.{SESSION}"
    assert unit.path == tmp_path / "Library" / "LaunchAgents" / f"{label}.plist"
    assert plistlib.loads(unit.text) == {
        "Label": label,
        "ProgramArguments": [str(exe), "resident", "run", "--session", SESSION, "--project", PROJECT],
        "EnvironmentVariables": {"ZETA_HOME": str(home)},
        "RunAtLoad": True,
        "KeepAlive": {"SuccessfulExit": False},
    }
    assert b"zeta home &amp; &lt;x&gt;" in unit.text
    assert b"token" not in unit.text.lower() and b"secret" not in unit.text.lower()

    assert supervisor.install(unit) is True
    assert unit.path.read_bytes() == unit.text and _mode(unit.path) == 0o600
    assert unit.path.stat().st_nlink == 1
    supervisor.start(unit, replaced=True)
    assert runner.commands[-1] == ("launchctl", "bootstrap", f"gui/{os.getuid()}", str(unit.path))
    assert supervisor.loaded(unit)
    assert supervisor.stop_command(unit) == f"launchctl bootout gui/{os.getuid()}/{label}"

    # Equal content: no write and no restart.
    before = unit.path.stat().st_ino
    assert supervisor.install(unit) is False
    assert unit.path.stat().st_ino == before

    # Changed content replaces the file and restarts the loaded job.
    changed = supervisor.unit(home, SESSION, PROJECT, tmp_path / "other" / "zeta")
    assert supervisor.install(changed) is True and unit.path.read_bytes() == changed.text
    runner.commands.clear()
    supervisor.start(changed, replaced=True)
    assert [c[:2] for c in runner.commands] == [
        ("launchctl", "print"), ("launchctl", "bootout"), ("launchctl", "bootstrap")]


@pytest.mark.platform
def test_systemd_unit_text_quoting_and_mode(tmp_path: Path) -> None:
    runner = FakeRunner()
    supervisor = Supervisor(system="linux", user_home=tmp_path, run=runner)
    home = tmp_path / 'h "q" $V %i \\b'
    exe = tmp_path / "bin dir" / "zeta"
    unit = supervisor.unit(home, SESSION, PROJECT, exe)

    assert unit.path == tmp_path / ".config" / "systemd" / "user" / f"zeta-node-{SESSION}.service"
    escaped_home = str(home).replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%")
    assert unit.text.decode() == (
        f"[Unit]\nDescription=zeta mesh node {SESSION}\n\n"
        f'[Service]\nEnvironment="ZETA_HOME={escaped_home}"\n'
        f'ExecStart="{exe}" "resident" "run" "--session" "{SESSION}" "--project" "{PROJECT}"\n'
        "Restart=on-failure\n\n[Install]\nWantedBy=default.target\n"
    )
    assert supervisor.available()  # "degraded" still runs user units
    assert supervisor.stop_command(unit) == f"systemctl --user stop {unit.name}"
    assert supervisor.install(unit) is True and _mode(unit.path) == 0o600
    supervisor.start(unit, replaced=True)
    assert runner.commands[-3:] == [
        ("systemctl", "--user", "daemon-reload"),
        ("systemctl", "--user", "enable", unit.name),
        ("systemctl", "--user", "start", unit.name),
    ]
    with pytest.raises(ValueError, match="printable"):
        supervisor.unit(tmp_path / "bad\nhome", SESSION, PROJECT, exe)

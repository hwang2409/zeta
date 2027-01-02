"""`zeta web install` decides install, no-op, or refusal from the unit, port, and tailscale state."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from zeta.web_service import WebServiceError, install, status

_DNS = "box.tail0.ts.net"
_TAILSCALE = "/usr/bin/tailscale"


class _FakeSystem:
    def __init__(self, platform: str, *, pid: int | None, holders: tuple[int, ...] | None, mapped: str | None,
                 sock_holders: tuple[int, ...] | None = None, tailscale_up: bool = True,
                 linger: str = "yes") -> None:
        self.platform = platform
        self.uid = 501
        self.pid = pid
        self.holders = holders
        self.mapped = mapped
        self.sock_holders = sock_holders
        self.tailscale_up = tailscale_up
        self.linger = linger
        self.calls: list[tuple[str, ...]] = []
        self.print_calls = 0

    def run(self, argv: Sequence[str]) -> tuple[int, str]:
        call = tuple(argv)
        if call[:2] == ("launchctl", "print"):
            self.print_calls += 1
            return (0, f"\tpid = {self.pid}\n\tlast exit code = 0\n") if self.pid else (113, "")
        if call[:3] == ("systemctl", "--user", "show"):
            prop = call[4]
            return 0, {"MainPID": str(self.pid or 0), "ActiveState": "active" if self.pid else "inactive",
                       "ExecMainStatus": "0"}[prop]
        if call[:2] == ("loginctl", "show-user"):
            return 0, self.linger
        if call[1:] == ("status", "--json"):
            state = "Running" if self.tailscale_up else "Stopped"
            return 0, json.dumps({"BackendState": state, "Self": {"DNSName": _DNS + "."}})
        if call[1:] == ("serve", "status", "--json"):
            if self.mapped is None:
                return 0, "{}"
            return 0, json.dumps({"TCP": {"9448": {"HTTPS": True}},
                                  "Web": {f"{_DNS}:9448": {"Handlers": {"/": {"Proxy": self.mapped}}}}})
        self.calls.append(call)
        return 0, ""

    def tailscale(self) -> str | None:
        return _TAILSCALE

    def port_pids(self, port: int) -> tuple[bool, tuple[int, ...]]:
        return (self.holders is not None, self.holders or ())

    def socket_pids(self, path: Path) -> tuple[bool, tuple[int, ...]]:
        return (self.sock_holders is not None, self.sock_holders or ())

    def answers(self, port: int) -> bool:
        return True

    def sleep(self, seconds: float) -> None:
        pass


_OURS = "http://127.0.0.1:8798"
_SERVE_ADD = (_TAILSCALE, "serve", "--bg", "--https=9448", _OURS)
_BOOTSTRAP = ("launchctl", "bootstrap", "gui/501")
_BOOTOUT = ("launchctl", "bootout")
_SYSTEMD_RESTART = ("systemctl", "--user", "restart")


@pytest.mark.parametrize(
    ("platform", "unit", "pid", "holders", "sock_holders", "mapped", "tailscale_up", "home_name", "expected"),
    [
        # fresh install: write, load, map the tailnet port
        ("darwin", None, None, None, None, None, True, "zeta-home", [_BOOTSTRAP, _SERVE_ADD]),
        # unchanged and running, mapping present: nothing runs
        ("darwin", "same", 4242, (4242,), (4242,), _OURS, True, "zeta-home", []),
        # tailscale stopped on re-install: keep installed origin, no rewrite or restart
        ("darwin", "same", 4242, (4242,), (4242,), None, False, "zeta-home", []),
        # changed unit while running: bootout then bootstrap; mapping already there
        ("darwin", "old", 4242, (4242,), (4242,), _OURS, True, "zeta-home", [_BOOTOUT, _BOOTSTRAP]),
        ("linux", "old", 4242, (4242,), (4242,), _OURS, True, "zeta-home",
         [("systemctl", "--user", "daemon-reload"), ("systemctl", "--user", "enable"), _SYSTEMD_RESTART]),
        # systemd quoting escapes % and $ in ZETA_HOME
        ("linux", None, None, None, None, _OURS, True, "zeta%h$HOME",
         [("systemctl", "--user", "daemon-reload"), ("systemctl", "--user", "enable"), _SYSTEMD_RESTART]),
        # another process holds the port: refuse, change nothing
        ("darwin", None, None, (999,), None, None, True, "zeta-home", "port 8798 is held by pid 999"),
        ("darwin", "same", 4242, (999,), (4242,), _OURS, True, "zeta-home", "port 8798 is held by pid 999"),
        # another serve listens on run/serve.sock: refuse, change nothing
        ("darwin", None, None, None, (888,), None, True, "zeta-home",
         r"another zeta serve \(pid 888\).*stop it, then run zeta web install again"),
        # the tailnet port maps somewhere else: refuse, change nothing
        ("darwin", None, None, None, None, "http://127.0.0.1:8080", True, "zeta-home",
         "already maps to http://127.0.0.1:8080"),
    ],
)
def test_install_decision(tmp_path: Path, platform: str, unit: str | None, pid: int | None,
                          holders: tuple[int, ...] | None, sock_holders: tuple[int, ...] | None,
                          mapped: str | None, tailscale_up: bool, home_name: str, expected: list | str) -> None:
    home = tmp_path / home_name
    user_home = tmp_path / "user"
    lines: list[str] = []
    system = _FakeSystem(platform, pid=pid, holders=holders, mapped=mapped, sock_holders=sock_holders,
                         tailscale_up=tailscale_up, linger="no" if "%" in home_name else "yes")
    kwargs = {"home": home, "port": 8798, "https_port": 9448, "argv0": "/opt/zeta/bin/zeta", "system": system,
              "user_home": user_home, "path_env": "/usr/bin", "say": lines.append}
    if unit is not None:
        # Render the current unit with a first run, then mark it stale if the row wants a change.
        seed = _FakeSystem(platform, pid=None, holders=None, mapped=_OURS)
        install(**{**kwargs, "system": seed, "say": lambda line: None})
        written = next(path for path in user_home.rglob("*") if path.is_file())
        if unit == "old":
            written.write_bytes(written.read_bytes().replace(b"8798", b"8797"))
    before = {path: path.read_bytes() for path in user_home.rglob("*") if path.is_file()}
    if isinstance(expected, str):
        with pytest.raises(WebServiceError, match=expected):
            install(**kwargs)
        assert system.calls == [], "a refusal runs no service or tailscale command"
        after = {path: path.read_bytes() for path in user_home.rglob("*") if path.is_file()}
        assert after == before, "a refusal writes no unit"
        return
    urls = install(**kwargs)
    assert [call[:len(prefix)] for call, prefix in zip(system.calls, expected, strict=True)] == expected
    assert urls == [f"https://{_DNS}:9448/", "http://127.0.0.1:8798/"]
    text = next(path for path in user_home.rglob("*") if path.is_file()).read_text()
    assert "--web-origin" in text and f"https://{_DNS}:9448" in text and "8797" not in text
    assert "--read-scope" in text and "home" in text  # the app host lists every session of the home
    if not tailscale_up:
        assert any(f"tailscale not running; kept https://{_DNS}:9448" in line for line in lines)
    if "%" in home_name:
        assert "zeta%%h$$HOME" in text
        assert any("loginctl enable-linger" in line for line in lines)


def test_status_calls_launchctl_print_once(tmp_path: Path) -> None:
    system = _FakeSystem("darwin", pid=4242, holders=None, mapped=None)
    state = status(home=tmp_path / "zeta-home", system=system, user_home=tmp_path / "user")
    assert state.pid == 4242 and state.last_exit == "0" and system.print_calls == 1

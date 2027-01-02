"""`zeta web install` decides install, no-op, or refusal from the unit, port, and tailscale state."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from zeta.web_service import WebServiceError, install

_DNS = "box.tail0.ts.net"
_TAILSCALE = "/usr/bin/tailscale"


class _FakeSystem:
    def __init__(self, platform: str, *, pid: int | None, holders: tuple[int, ...] | None, mapped: str | None) -> None:
        self.platform = platform
        self.uid = 501
        self.pid = pid
        self.holders = holders
        self.mapped = mapped
        self.calls: list[tuple[str, ...]] = []

    def run(self, argv: Sequence[str]) -> tuple[int, str]:
        call = tuple(argv)
        if call[:2] == ("launchctl", "print"):
            return (0, f"\tpid = {self.pid}\n") if self.pid else (113, "")
        if call[:3] == ("systemctl", "--user", "show"):
            prop = call[4]
            return 0, {"MainPID": str(self.pid or 0), "ActiveState": "active" if self.pid else "inactive"}[prop]
        if call[:2] == ("loginctl", "show-user"):
            return 0, "yes"
        if call[1:] == ("status", "--json"):
            return 0, json.dumps({"BackendState": "Running", "Self": {"DNSName": _DNS + "."}})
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
    ("platform", "unit", "pid", "holders", "mapped", "expected"),
    [
        # fresh install: write, load, map the tailnet port
        ("darwin", None, None, None, None, [_BOOTSTRAP, _SERVE_ADD]),
        # unchanged and running, mapping present: nothing runs
        ("darwin", "same", 4242, (4242,), _OURS, []),
        # changed unit while running: bootout then bootstrap; mapping already there
        ("darwin", "old", 4242, (4242,), _OURS, [_BOOTOUT, _BOOTSTRAP]),
        ("linux", "old", 4242, (4242,), _OURS, [("systemctl", "--user", "daemon-reload"),
                                                 ("systemctl", "--user", "enable"), _SYSTEMD_RESTART]),
        # another process holds the port: refuse, change nothing
        ("darwin", None, None, (999,), None, "port 8798 is held by pid 999"),
        ("darwin", "same", 4242, (999,), _OURS, "port 8798 is held by pid 999"),
        # the tailnet port maps somewhere else: refuse, change nothing
        ("darwin", None, None, None, "http://127.0.0.1:8080", "already maps to http://127.0.0.1:8080"),
    ],
)
def test_install_decision(tmp_path: Path, platform: str, unit: str | None, pid: int | None,
                          holders: tuple[int, ...] | None, mapped: str | None, expected: list | str) -> None:
    home = tmp_path / "zeta-home"
    user_home = tmp_path / "user"
    system = _FakeSystem(platform, pid=pid, holders=holders, mapped=mapped)
    kwargs = {"home": home, "port": 8798, "https_port": 9448, "argv0": "/opt/zeta/bin/zeta", "system": system,
              "user_home": user_home, "path_env": "/usr/bin", "say": lambda line: None}
    if unit is not None:
        # Render the current unit with a first run, then mark it stale if the row wants a change.
        seed = _FakeSystem(platform, pid=None, holders=None, mapped=_OURS)
        install(**{**kwargs, "system": seed})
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

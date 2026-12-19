"""Safe desktop preflight, app lifecycle, deny-list mirror, and run locking."""

from __future__ import annotations

import contextlib
import errno
import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FINDER_BUNDLE_ID = "com.apple.finder"

# Exact mirror of HardDeny.swift rawOwnerBundleIDs (lowercased).
HARD_DENIED_OWNER_BUNDLE_IDS: frozenset[str] = frozenset(
    {
        # terminals
        "com.apple.terminal",
        "com.googlecode.iterm2",
        "com.mitchellh.ghostty",
        "com.github.wez.wezterm",
        "org.alacritty",
        "net.kovidgoyal.kitty",
        "dev.warp.warp-stable",
        "co.zeit.hyper",
        # remote-screen clients
        "com.apple.screensharing",
        "com.apple.remotedesktop",
        "com.microsoft.rdc.macos",
        "com.p5sys.jump.mac.viewer",
        "com.p5sys.jump.mac.viewer.web",
        "com.realvnc.vncviewer",
        "com.realvnc.rvncconnect",
        # GUI ssh clients
        "com.termius-dmg.mac",
        "com.termius.mac",
        "com.lemonmojo.royaltsx.app",
        "com.panic.prompt3",
        "com.panic.prompt",
        # agent desktop apps and editors
        "com.anthropic.claudefordesktop",
        "com.openai.chat",
        "com.openai.codex",
        "com.openai.sky.cuaservice",
        "com.google.antigravity",
        "com.todesktop.230313mzl4w4u92",
        "com.exafunction.windsurf",
        "com.microsoft.vscode",
        "com.microsoft.vscodeinsiders",
        "dev.zed.zed",
        "dev.zed.zed-preview",
        # settings and credential stores
        "com.apple.systempreferences",
        "com.apple.keychainaccess",
        "com.apple.passwords",
        "com.1password.1password",
        "com.agilebits.onepassword7",
        "com.bitwarden.desktop",
        "org.keepassxc.keepassxc",
        "com.dashlane.dashlane",
        "com.lastpass.lastpass",
        "in.sinew.enpass-desktop",
        "me.proton.pass.electron",
    }
)

# Exact mirror of HardDeny.swift promptOwners bundle ids (lowercased).
HARD_DENIED_PROMPT_BUNDLE_IDS: frozenset[str] = frozenset(
    {
        "com.apple.usernotificationcenter",
        "com.apple.securityagent",
        "com.apple.accessibility.universalaccessauthwarn",
        "com.apple.localauthentication.uiagent",
        "com.apple.coreservices.uiagent",
        "com.apple.corelocationagent",
        "com.apple.authenticationservicescore.authenticationservicesagent",
        "com.apple.authenticationservicesui",
        "com.apple.replayd",
        "com.apple.screencaptureui",
        "dev.zeta.computer-helper",
    }
)

HARD_DENIED_BUNDLE_IDS: frozenset[str] = (
    HARD_DENIED_OWNER_BUNDLE_IDS | HARD_DENIED_PROMPT_BUNDLE_IDS
)

_ASN_RE = re.compile(r"ASN:0x[0-9a-fA-F]+-0x[0-9a-fA-F]+:")
_PID_RE = re.compile(r'"?pid"?\s*=\s*(\d+)')
_BUNDLE_ID_RE = re.compile(r"^[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)+$")


class DesktopBusyError(RuntimeError):
    """Helper remained busy past the configured wait budget."""


class PreflightError(RuntimeError):
    """Helper preflight reported an unhealthy desktop state."""


def normalize_bundle_id(bundle_id: str) -> str:
    return bundle_id.strip().lower()


def check_bundle_id_allowed(bundle_id: str) -> str:
    """Validate bundle id format and refuse every hard-denied bundle id."""
    cleaned = bundle_id.strip()
    if not cleaned or len(cleaned) > 255 or _BUNDLE_ID_RE.match(cleaned) is None:
        raise ValueError(f"invalid bundle id: {bundle_id!r}")
    normalized = cleaned.lower()
    if normalized in HARD_DENIED_BUNDLE_IDS:
        raise ValueError(f"bundle id is hard-denied: {bundle_id!r}")
    return cleaned


@contextmanager
def desktop_lock(path: Path):
    """Hold a non-blocking exclusive flock on ``path`` (never follows symlinks)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"desktop eval lock already held: {path}") from exc
        yield
    finally:
        # Closing releases flock; unlinking would let another process lock a different inode.
        os.close(fd)


@dataclass(frozen=True, slots=True)
class PreflightResult:
    """Parsed result from ``zeta computer status --json``."""

    ok: bool
    busy: bool
    reasons: tuple[str, ...]
    status: dict[str, Any]


def evaluate_helper_status(payload: dict[str, Any]) -> PreflightResult:
    """Check whether a ``zeta computer status --json`` payload is ready for a task."""
    reasons: list[str] = []
    if payload.get("running") is not True:
        reasons.append("helper is not running")
    else:
        if payload.get("accessibility") is not True:
            reasons.append("accessibility permission missing")
        if payload.get("screen_recording") is not True:
            reasons.append("screen_recording permission missing")
        if payload.get("stopped") is not False:
            reasons.append("helper is stopped")
        if payload.get("locked") is not False:
            reasons.append("screen is locked")
        if payload.get("secure_input") is not None:
            reasons.append(f"secure_input active ({payload.get('secure_input')})")
    busy = payload.get("busy") is True
    if busy:
        reasons.append("helper lease is busy")
    return PreflightResult(
        ok=not reasons,
        busy=busy and len(reasons) == 1,
        reasons=tuple(reasons),
        status=payload,
    )


def _default_run_cmd(argv: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        argv,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _default_kill_pid(pid: int, sig: int) -> None:
    os.kill(pid, sig)


def _default_zeta_bin() -> Path:
    return Path(sys.executable).with_name("zeta")


class DesktopController:
    """Injectable wrapper for helper preflight, app quit by pid, and ``open -g -F -b``."""

    def __init__(
        self,
        *,
        zeta_bin: Path | None = None,
        run_cmd: Callable[[list[str], float], subprocess.CompletedProcess[str]] = _default_run_cmd,
        kill_pid: Callable[[int, int], None] = _default_kill_pid,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self.zeta_bin = zeta_bin or _default_zeta_bin()
        self._run_cmd = run_cmd
        self._kill_pid = kill_pid
        self._sleep = sleep
        self._monotonic = monotonic

    def helper_status(self) -> PreflightResult:
        """Query ``zeta computer status --json`` once."""
        try:
            proc = self._run_cmd([str(self.zeta_bin), "computer", "status", "--json"], 10.0)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return PreflightResult(
                ok=False,
                busy=False,
                reasons=(f"status command failed: {exc}",),
                status={},
            )
        raw = proc.stdout.strip()
        if not raw:
            err = proc.stderr.strip() or f"exit {proc.returncode}"
            return PreflightResult(
                ok=False,
                busy=False,
                reasons=(f"status command returned no JSON ({err})",),
                status={},
            )
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            return PreflightResult(
                ok=False,
                busy=False,
                reasons=(f"invalid status JSON: {exc}",),
                status={},
            )
        if not isinstance(payload, dict):
            return PreflightResult(
                ok=False,
                busy=False,
                reasons=("status JSON was not an object",),
                status={},
            )
        return evaluate_helper_status(payload)

    def preflight(self, *, busy_wait_s: float = 300.0, poll_s: float = 2.0) -> PreflightResult:
        """Require a healthy helper; wait up to ``busy_wait_s`` when only ``busy`` is set."""
        deadline = self._monotonic() + max(0.0, busy_wait_s)
        result = self.helper_status()
        while result.busy:
            remaining = deadline - self._monotonic()
            if remaining <= 0:
                raise DesktopBusyError(
                    f"helper remained busy after {busy_wait_s:.0f}s"
                )
            self._sleep(min(poll_s, remaining))
            result = self.helper_status()
        if not result.ok:
            raise PreflightError("; ".join(result.reasons))
        return result

    def find_pids(self, bundle_id: str) -> list[int]:
        """Look up running pids for ``bundle_id`` via ``lsappinfo`` (no Apple Events)."""
        cleaned = check_bundle_id_allowed(bundle_id)
        found = self._run_cmd(
            ["/usr/bin/lsappinfo", "find", f"bundleid={cleaned}"],
            10.0,
        )
        if found.returncode != 0:
            return []
        asns = _ASN_RE.findall(found.stdout)
        pids: list[int] = []
        seen: set[int] = set()
        for asn in asns:
            info = self._run_cmd(
                ["/usr/bin/lsappinfo", "info", "-only", "pid", asn],
                10.0,
            )
            if info.returncode != 0:
                continue
            match = _PID_RE.search(info.stdout)
            if match is None:
                continue
            pid = int(match.group(1))
            if pid > 1 and pid not in seen:
                seen.add(pid)
                pids.append(pid)
        return pids

    def _pid_alive(self, pid: int) -> bool:
        try:
            self._kill_pid(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        except OSError as exc:
            return exc.errno != errno.ESRCH
        return True

    def quit_apps(
        self,
        bundle_ids: Sequence[str],
        *,
        grace_s: float = 5.0,
        poll_s: float = 0.25,
    ) -> None:
        """Quit only the task's non-Finder apps by pid (SIGTERM, then SIGKILL after grace)."""
        target_pids: list[int] = []
        seen: set[int] = set()
        for bundle_id in bundle_ids:
            cleaned = check_bundle_id_allowed(bundle_id)
            if normalize_bundle_id(cleaned) == FINDER_BUNDLE_ID:
                continue
            for pid in self.find_pids(cleaned):
                if pid not in seen:
                    seen.add(pid)
                    target_pids.append(pid)
        if not target_pids:
            return
        for pid in target_pids:
            with contextlib.suppress(ProcessLookupError):
                self._kill_pid(pid, signal.SIGTERM)
        deadline = self._monotonic() + max(0.0, grace_s)
        alive = list(target_pids)
        while alive:
            alive = [pid for pid in alive if self._pid_alive(pid)]
            if not alive:
                return
            remaining = deadline - self._monotonic()
            if remaining <= 0:
                break
            self._sleep(min(poll_s, remaining))
        for pid in alive:
            with contextlib.suppress(ProcessLookupError):
                self._kill_pid(pid, signal.SIGKILL)

    def launch_app(
        self,
        bundle_id: str,
        target: str | Path | None = None,
        *,
        wait_s: float = 15.0,
        poll_s: float = 0.25,
    ) -> None:
        """Launch ``bundle_id`` in the background via ``open -g -F -b`` (Finder uses ``open -g``)."""
        cleaned = check_bundle_id_allowed(bundle_id)
        if normalize_bundle_id(cleaned) == FINDER_BUNDLE_ID:
            argv = ["/usr/bin/open", "-g", "-b", FINDER_BUNDLE_ID]
        else:
            argv = ["/usr/bin/open", "-g", "-F", "-b", cleaned]
        if target is not None:
            argv.append(str(target))
        proc = self._run_cmd(argv, 15.0)
        if proc.returncode != 0:
            err = proc.stderr.strip() or f"exit {proc.returncode}"
            raise RuntimeError(f"failed to launch {cleaned}: {err}")
        deadline = self._monotonic() + max(0.0, wait_s)
        while not self.find_pids(cleaned):
            remaining = deadline - self._monotonic()
            if remaining <= 0:
                raise RuntimeError(f"app {cleaned} did not appear within {wait_s:.0f}s")
            self._sleep(min(poll_s, remaining))

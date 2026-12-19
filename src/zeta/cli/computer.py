"""CLI for managing the macOS computer-use helper (``zeta computer``)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import plistlib
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_STATE_DIR = Path.home() / ".zeta" / "computer"
DEFAULT_SOCKET_PATH = DEFAULT_STATE_DIR / "helper.sock"

HELPER_BUNDLE_ID = "dev.zeta.computer-helper"
DEFAULT_SIGNING_IDENTITY = "Zeta Local Code Signing"
DEFAULT_STOP_PATH = DEFAULT_STATE_DIR / "stopped"
DEFAULT_APP_PATH = Path.home() / "Applications" / "ZetaComputer.app"
DEFAULT_LAUNCH_AGENT_PATH = (
    Path.home() / "Library" / "LaunchAgents" / f"{HELPER_BUNDLE_ID}.plist"
)

_HELPER_START_TIMEOUT_SECONDS = 5.0
_HELPER_START_POLL_INTERVAL_SECONDS = 0.2
_SETUP_TIMEOUT_SECONDS = 300.0
_SETUP_POLL_INTERVAL_SECONDS = 0.25
_SETUP_INSTRUCTIONS = (
    "Opening ZetaComputer setup. Approve the macOS prompts as they appear:\n"
    "1. Accessibility: click Open System Settings, then turn on ZetaComputer.\n"
    "2. Screen & System Audio Recording: click Open System Settings, then turn on ZetaComputer.\n"
    "3. Run `zeta computer setup` again, then click Allow on the capture prompt."
)


@dataclass(frozen=True, slots=True)
class ComputerPaths:
    """Filesystem paths used by ``zeta computer``."""

    state_dir: Path = DEFAULT_STATE_DIR
    socket_path: Path = DEFAULT_SOCKET_PATH
    stop_path: Path = DEFAULT_STOP_PATH
    app_path: Path = DEFAULT_APP_PATH
    launch_agent_path: Path = DEFAULT_LAUNCH_AGENT_PATH


def default_paths() -> ComputerPaths:
    return ComputerPaths()


def find_build_script() -> Path | None:
    """Locate ``scripts/build-computer-helper.sh`` if present in the repo checkout."""

    for parent in Path(__file__).resolve().parents:
        candidate = parent / "scripts" / "build-computer-helper.sh"
        if candidate.is_file():
            return candidate
    return None


def _ensure_state_dir(state_dir: Path) -> None:
    state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(state_dir, 0o700)


def _gui_domain() -> str:
    return f"gui/{os.getuid()}"


def _gui_service() -> str:
    return f"{_gui_domain()}/{HELPER_BUNDLE_ID}"


def _launch_agent_plist(paths: ComputerPaths) -> dict[str, Any]:
    executable = paths.app_path / "Contents" / "MacOS" / "ZetaComputer"
    log_path = str(paths.state_dir / "helper.log")
    return {
        "Label": HELPER_BUNDLE_ID,
        "ProgramArguments": [str(executable), "serve"],
        "LimitLoadToSessionType": "Aqua",
        "RunAtLoad": True,
        "KeepAlive": False,
        "StandardOutPath": log_path,
        "StandardErrorPath": log_path,
    }


def _query_helper(
    socket_path: Path, op: str, *, timeout: float = 2.0
) -> tuple[dict[str, Any] | None, str | None]:
    from ..tools.computer.executor import ExecutorFailure
    from ..tools.computer.macos import send_helper_request

    try:
        reply = asyncio.run(send_helper_request(socket_path, op, timeout=timeout))
        return reply, None
    except TimeoutError:
        return None, "timeout"
    except (FileNotFoundError, ConnectionRefusedError):
        return None, "not_running"
    except (OSError, ExecutorFailure) as exc:
        return None, str(exc)


def _wait_for_helper(
    socket_path: Path,
    op: str,
    *,
    timeout: float | None = None,
    poll_interval: float | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    resolved_timeout = (
        _HELPER_START_TIMEOUT_SECONDS if timeout is None else timeout
    )
    resolved_interval = (
        _HELPER_START_POLL_INTERVAL_SECONDS
        if poll_interval is None
        else poll_interval
    )
    deadline = time.monotonic() + max(0.0, resolved_timeout)
    last_error: str | None = None
    while True:
        remaining = deadline - time.monotonic()
        per_call_timeout = (
            min(2.0, max(0.1, remaining)) if resolved_timeout > 0 else 2.0
        )
        reply, error = _query_helper(socket_path, op, timeout=per_call_timeout)
        if reply is not None:
            return reply, None
        last_error = error
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None, last_error
        time.sleep(min(resolved_interval, remaining))


def _run_cmd(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


def _kickstart_helper(
    runner: Callable[[list[str]], subprocess.CompletedProcess[str]],
    *,
    kill: bool = False,
) -> subprocess.CompletedProcess[str]:
    cmd = ["launchctl", "kickstart"]
    if kill:
        cmd.append("-k")
    cmd.append(_gui_service())
    return runner(cmd)


def _format_status(data: dict[str, Any], *, as_json: bool) -> str:
    if as_json:
        return json.dumps(data, sort_keys=True)
    if not data["running"]:
        installed = "yes" if data["installed"] else "no"
        stopped = "yes" if data["stopped"] else "no"
        return f"helper=not_running installed={installed} stopped={stopped}"
    secure = data["secure_input"]
    secure_str = "none" if secure is None else f"pid:{secure}"
    lease = data["lease"]
    lease_str = (
        lease["session_id"]
        if isinstance(lease, dict) and isinstance(lease.get("session_id"), str)
        else "none"
    )
    return " ".join(
        [
            "helper=running",
            f"installed={'yes' if data['installed'] else 'no'}",
            f"accessibility={'granted' if data['accessibility'] else 'missing'}",
            f"screen_recording={'granted' if data['screen_recording'] else 'missing'}",
            f"stopped={'yes' if data['stopped'] else 'no'}",
            f"locked={'yes' if data['locked'] else 'no'}",
            f"secure_input={secure_str}",
            f"busy={'yes' if data['busy'] else 'no'}",
            f"lease={lease_str}",
        ]
    )


def run_status(
    *,
    as_json: bool = False,
    paths: ComputerPaths | None = None,
) -> int:
    """Report helper status using preflight checks only (never prompts)."""

    resolved = default_paths() if paths is None else paths
    installed = resolved.app_path.exists()
    stopped_file = resolved.stop_path.exists()
    reply, _error = _query_helper(resolved.socket_path, "status", timeout=2.0)
    if reply is None:
        payload: dict[str, Any] = {
            "running": False,
            "installed": installed,
            "stopped": stopped_file,
        }
        print(_format_status(payload, as_json=as_json))
        return 1
    payload = {
        "running": True,
        "installed": installed,
        "stopped": bool(reply.get("stopped", stopped_file)),
        "accessibility": bool(reply.get("accessibility", False)),
        "screen_recording": bool(reply.get("screen_recording", False)),
        "locked": bool(reply.get("locked", False)),
        "secure_input": reply.get("secure_input"),
        "busy": bool(reply.get("busy", False)),
        "lease": reply.get("lease"),
    }
    print(_format_status(payload, as_json=as_json))
    return 0


def run_stop(
    *,
    paths: ComputerPaths | None = None,
    runner: Callable[[list[str]], subprocess.CompletedProcess[str]] = _run_cmd,
) -> int:
    """Write the stop file and tell any running helper to stop immediately."""

    resolved = default_paths() if paths is None else paths
    _ensure_state_dir(resolved.state_dir)
    resolved.stop_path.write_bytes(b"")
    reply, error = _query_helper(resolved.socket_path, "stop", timeout=1.0)
    if reply is None and error == "timeout" and sys.platform == "darwin":
        runner(["launchctl", "kill", "SIGTERM", _gui_service()])
    print("stopped")
    return 0


def run_start(
    *,
    paths: ComputerPaths | None = None,
    runner: Callable[[list[str]], subprocess.CompletedProcess[str]] = _run_cmd,
) -> int:
    """Remove the stop file and tell the helper to resume, kickstarting it on macOS if down."""

    resolved = default_paths() if paths is None else paths
    resolved.stop_path.unlink(missing_ok=True)
    reply, _ = _query_helper(resolved.socket_path, "start", timeout=2.0)
    if reply is None and sys.platform == "darwin":
        _kickstart_helper(runner)
        reply, _ = _wait_for_helper(resolved.socket_path, "start")
    if reply is None:
        print("helper=not_running")
        return 1
    print("started")
    return 0


def run_install(
    *,
    identity: str = DEFAULT_SIGNING_IDENTITY,
    paths: ComputerPaths | None = None,
    build_script: Path | None = None,
    runner: Callable[[list[str]], subprocess.CompletedProcess[str]] = _run_cmd,
) -> int:
    """Build, sign, install ``~/Applications/ZetaComputer.app``, and load the LaunchAgent."""

    if sys.platform != "darwin":
        print("zeta computer install: macOS only", file=sys.stderr)
        return 1
    script = find_build_script() if build_script is None else build_script
    if script is None or not script.is_file():
        print(
            "zeta computer install: scripts/build-computer-helper.sh not found "
            "(requires the macOS helper sources from helpers/macos-computer)",
            file=sys.stderr,
        )
        return 1
    resolved = default_paths() if paths is None else paths
    with tempfile.TemporaryDirectory(prefix="zeta-computer-stage-") as tmp:
        stage_dir = Path(tmp)
        build = runner(
            ["sh", str(script), "--out", str(stage_dir), "--identity", identity]
        )
        if build.returncode != 0:
            detail = (build.stderr or build.stdout).strip() or f"exit {build.returncode}"
            print(f"zeta computer install: build failed: {detail}", file=sys.stderr)
            return 1
        staged_app = stage_dir / "ZetaComputer.app"
        if not staged_app.is_dir():
            print(
                f"zeta computer install: expected bundle at {staged_app}",
                file=sys.stderr,
            )
            return 1
        req_proc = runner(["codesign", "-d", "-r", "-", str(staged_app)])
        requirement = (req_proc.stdout or req_proc.stderr).strip()

        runner(["launchctl", "bootout", _gui_service()])
        resolved.app_path.parent.mkdir(parents=True, exist_ok=True)
        if resolved.app_path.exists():
            shutil.rmtree(resolved.app_path)
        shutil.copytree(staged_app, resolved.app_path, symlinks=True)

    _ensure_state_dir(resolved.state_dir)
    resolved.launch_agent_path.parent.mkdir(parents=True, exist_ok=True)
    with resolved.launch_agent_path.open("wb") as handle:
        plistlib.dump(_launch_agent_plist(resolved), handle)

    bootstrap = runner(
        ["launchctl", "bootstrap", _gui_domain(), str(resolved.launch_agent_path)]
    )
    if bootstrap.returncode != 0:
        detail = (bootstrap.stderr or bootstrap.stdout).strip()
        print(
            f"zeta computer install: warning: launchctl bootstrap failed: {detail}",
            file=sys.stderr,
        )
    _kickstart_helper(runner, kill=True)

    print(f"installed {resolved.app_path}")
    if requirement:
        print(requirement)
    return 0


def _read_setup_result(result_path: Path) -> dict[str, Any] | None:
    if not result_path.is_file():
        return None
    try:
        text = result_path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not text:
        return None
    try:
        parsed = json.loads(text.splitlines()[0])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _wait_for_setup_result(
    result_path: Path,
    *,
    timeout: float,
    poll_interval: float,
) -> dict[str, Any] | None:
    deadline = time.monotonic() + max(0.0, timeout)
    while True:
        result = _read_setup_result(result_path)
        if result is not None:
            return result
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        time.sleep(min(poll_interval, remaining))


def _setup_succeeded(result: dict[str, Any]) -> bool:
    return (
        result.get("accessibility") is True
        and result.get("screen_recording") is True
        and result.get("capture_consent") == "recorded"
    )


def _missing_setup_items(result: dict[str, Any]) -> list[str]:
    missing: list[str] = []
    if result.get("accessibility") is not True:
        missing.append("accessibility")
    if result.get("screen_recording") is not True:
        missing.append("screen_recording")
    consent = result.get("capture_consent")
    if consent != "recorded":
        detail = f" ({consent})" if isinstance(consent, str) and consent else ""
        missing.append(f"capture_consent{detail}")
    return missing


def run_setup(
    *,
    paths: ComputerPaths | None = None,
    runner: Callable[[list[str]], subprocess.CompletedProcess[str]] = _run_cmd,
    timeout: float = _SETUP_TIMEOUT_SECONDS,
    poll_interval: float = _SETUP_POLL_INTERVAL_SECONDS,
) -> int:
    """Launch ZetaComputer setup via LaunchServices, wait for grants, and verify status."""

    if sys.platform != "darwin":
        print("zeta computer setup: macOS only", file=sys.stderr)
        return 1
    resolved = default_paths() if paths is None else paths
    if not resolved.app_path.exists():
        print(
            f"zeta computer setup: {resolved.app_path} is not installed; "
            "run zeta computer install first",
            file=sys.stderr,
        )
        return 1

    print(_SETUP_INSTRUCTIONS)
    with tempfile.TemporaryDirectory(prefix="zeta-computer-setup-") as tmp:
        result_path = Path(tmp) / "result.json"
        launched = runner(
            [
                "open",
                "-n",
                "-g",
                "-a",
                str(resolved.app_path),
                "--args",
                "setup",
                "--result",
                str(result_path),
            ]
        )
        if launched.returncode != 0:
            detail = (
                (launched.stderr or launched.stdout).strip()
                or f"exit {launched.returncode}"
            )
            print(
                f"zeta computer setup: failed to launch helper: {detail}",
                file=sys.stderr,
            )
            return 1
        result = _wait_for_setup_result(
            result_path, timeout=timeout, poll_interval=poll_interval
        )

    if result is None:
        print(
            f"zeta computer setup: timed out after {int(timeout)}s waiting for setup result",
            file=sys.stderr,
        )
        return 1
    print(json.dumps(result, sort_keys=True))
    _kickstart_helper(runner, kill=True)
    _wait_for_helper(resolved.socket_path, "status")
    status_rc = run_status(paths=resolved)
    if not _setup_succeeded(result):
        missing = ", ".join(_missing_setup_items(result))
        print(
            f"zeta computer setup: missing {missing}; "
            "approve the pending permissions in System Settings, "
            "then run `zeta computer setup` again",
            file=sys.stderr,
        )
        return 1
    return status_rc


def run_uninstall(
    *,
    paths: ComputerPaths | None = None,
    runner: Callable[[list[str]], subprocess.CompletedProcess[str]] = _run_cmd,
) -> int:
    """Unload the LaunchAgent and remove ``~/Applications/ZetaComputer.app``."""

    if sys.platform != "darwin":
        print("zeta computer uninstall: macOS only", file=sys.stderr)
        return 1
    resolved = default_paths() if paths is None else paths
    runner(["launchctl", "bootout", _gui_service()])
    resolved.launch_agent_path.unlink(missing_ok=True)
    if resolved.app_path.exists():
        shutil.rmtree(resolved.app_path)
    resolved.socket_path.unlink(missing_ok=True)
    print(f"uninstalled {resolved.app_path}")
    print(
        "optional TCC reset:\n"
        f"  tccutil reset Accessibility {HELPER_BUNDLE_ID}\n"
        f"  tccutil reset ScreenCapture {HELPER_BUNDLE_ID}"
    )
    return 0


def add_computer_parser(commands: argparse._SubParsersAction) -> None:
    computer = commands.add_parser(
        "computer", help="manage the macOS computer-use helper"
    )
    sub = computer.add_subparsers(dest="computer_action", required=True)

    install_p = sub.add_parser(
        "install",
        help="build, sign, and install ~/Applications/ZetaComputer.app",
    )
    install_p.add_argument(
        "--identity",
        default=DEFAULT_SIGNING_IDENTITY,
        help="code signing certificate identity name",
    )
    install_p.set_defaults(computer_handler=_handle_install)

    setup_p = sub.add_parser(
        "setup",
        help="request Accessibility, Screen Recording, and capture consent via ZetaComputer",
    )
    setup_p.set_defaults(computer_handler=_handle_setup)

    status_p = sub.add_parser(
        "status",
        help="check helper and permission status without prompting",
    )
    status_p.add_argument("--json", action="store_true", help="print status as JSON")
    status_p.set_defaults(computer_handler=_handle_status)

    stop_p = sub.add_parser(
        "stop",
        help="stop all computer-use actions immediately",
    )
    stop_p.set_defaults(computer_handler=_handle_stop)

    start_p = sub.add_parser(
        "start",
        help="clear the stop switch and resume computer-use actions",
    )
    start_p.set_defaults(computer_handler=_handle_start)

    uninstall_p = sub.add_parser(
        "uninstall",
        help="unload the LaunchAgent and remove ZetaComputer.app",
    )
    uninstall_p.set_defaults(computer_handler=_handle_uninstall)


def _handle_install(args: argparse.Namespace) -> int:
    return run_install(identity=args.identity)


def _handle_setup(_args: argparse.Namespace) -> int:
    return run_setup()


def _handle_status(args: argparse.Namespace) -> int:
    return run_status(as_json=bool(args.json))


def _handle_stop(_args: argparse.Namespace) -> int:
    return run_stop()


def _handle_start(_args: argparse.Namespace) -> int:
    return run_start()


def _handle_uninstall(_args: argparse.Namespace) -> int:
    return run_uninstall()


__all__ = [
    "DEFAULT_SOCKET_PATH",
    "DEFAULT_STATE_DIR",
    "ComputerPaths",
    "add_computer_parser",
    "default_paths",
    "find_build_script",
    "run_install",
    "run_setup",
    "run_start",
    "run_status",
    "run_stop",
    "run_uninstall",
]

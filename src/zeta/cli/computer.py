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
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

HELPER_BUNDLE_ID = "dev.zeta.computer-helper"
DEFAULT_SIGNING_IDENTITY = "Zeta Local Code Signing"
DEFAULT_STATE_DIR = Path.home() / ".zeta" / "computer"
DEFAULT_SOCKET_PATH = DEFAULT_STATE_DIR / "helper.sock"
DEFAULT_STOP_PATH = DEFAULT_STATE_DIR / "stopped"
DEFAULT_APP_PATH = Path.home() / "Applications" / "ZetaComputer.app"
DEFAULT_LAUNCH_AGENT_PATH = (
    Path.home() / "Library" / "LaunchAgents" / f"{HELPER_BUNDLE_ID}.plist"
)

_PRIVACY_ACCESSIBILITY_URL = (
    "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility"
)
_PRIVACY_SCREEN_CAPTURE_URL = (
    "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture"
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


def find_build_script(search_roots: tuple[Path, ...] | None = None) -> Path | None:
    """Locate ``scripts/build-computer-helper.sh`` if present in the repo checkout."""

    candidates: list[Path] = []
    if search_roots is not None:
        candidates.extend(root / "scripts" / "build-computer-helper.sh" for root in search_roots)
    else:
        here = Path(__file__).resolve()
        for parent in here.parents:
            candidates.append(parent / "scripts" / "build-computer-helper.sh")
        candidates.append(Path.cwd() / "scripts" / "build-computer-helper.sh")
    seen: set[Path] = set()
    for path in candidates:
        if path in seen:
            continue
        seen.add(path)
        if path.is_file():
            return path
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


def _run_cmd(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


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


def run_start(*, paths: ComputerPaths | None = None) -> int:
    """Remove the stop file and tell any running helper to resume."""

    resolved = default_paths() if paths is None else paths
    resolved.stop_path.unlink(missing_ok=True)
    _query_helper(resolved.socket_path, "start", timeout=2.0)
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
    runner(["launchctl", "kickstart", "-k", _gui_service()])

    print(f"installed {resolved.app_path}")
    if requirement:
        print(requirement)
    return 0


def run_setup(
    *,
    paths: ComputerPaths | None = None,
    runner: Callable[[list[str]], subprocess.CompletedProcess[str]] = _run_cmd,
    prompt_user: Callable[[str], str] | None = None,
) -> int:
    """Open macOS Privacy & Security panes and verify Accessibility and Screen Recording."""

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

    reply, _ = _query_helper(resolved.socket_path, "status", timeout=2.0)
    if reply is None:
        runner(["launchctl", "kickstart", "-k", _gui_service()])
        reply, _ = _query_helper(resolved.socket_path, "status", timeout=2.0)

    def _granted(status: dict[str, Any] | None) -> tuple[bool, bool]:
        if status is None:
            return False, False
        return (
            bool(status.get("accessibility", False)),
            bool(status.get("screen_recording", False)),
        )

    ax_ok, sr_ok = _granted(reply)
    if not (ax_ok and sr_ok):
        if not ax_ok:
            runner(["open", _PRIVACY_ACCESSIBILITY_URL])
        if not sr_ok:
            runner(["open", _PRIVACY_SCREEN_CAPTURE_URL])
        print(
            "Enable ZetaComputer in System Settings -> Privacy & Security -> "
            "Accessibility and Screen & System Audio Recording."
        )
        wait_fn = prompt_user
        if wait_fn is None and sys.stdin.isatty():
            wait_fn = input
        if wait_fn is not None:
            try:
                wait_fn("Press Enter once permissions are enabled: ")
            except (EOFError, KeyboardInterrupt):
                return 1
        runner(["launchctl", "kickstart", "-k", _gui_service()])
        reply, _ = _query_helper(resolved.socket_path, "status", timeout=2.0)
        ax_ok, sr_ok = _granted(reply)

    if ax_ok and sr_ok:
        print("ready")
        return 0
    missing = []
    if not ax_ok:
        missing.append("accessibility")
    if not sr_ok:
        missing.append("screen_recording")
    print(
        f"zeta computer setup: permissions still missing: {', '.join(missing)}",
        file=sys.stderr,
    )
    return 1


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
        help="open System Settings to grant Accessibility and Screen Recording",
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

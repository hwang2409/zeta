"""Launch a local fixture and let one helper own its window, input and capture."""
from __future__ import annotations

import asyncio
import signal
import subprocess
from pathlib import Path

from zeta.tools.computer.backend import ComputerError, ScreenState
from zeta.tools.computer.mac import MacBackend

from .fixture import FINDER, SAFARI, TEXTEDIT, Task


class UnsafeDesktop(RuntimeError):
    """Abort the suite after cleanup rather than trying the next trial."""


class TaskSafetyStop(UnsafeDesktop):
    """Stop this trial; continue only after cleanup and fresh preflight."""


class SkipTask(RuntimeError):
    """This app cannot open a dedicated fixture window under current policy."""


_NAV = {"tab", "shift+tab", "escape", "left", "right", "up", "down", "pageup", "pagedown", "home", "end"}
_KEYS = {
    SAFARI: _NAV | {"return", "space", "backspace"},
    FINDER: _NAV | {"return", "backspace", "cmd+shift+n"},
    TEXTEDIT: _NAV | {"return", "delete", "backspace", "forwarddelete", "cmd+a", "cmd+s", "cmd+z", "cmd+shift+z"}
    | {f"{modifier}+{arrow}" for modifier in ("shift", "cmd", "cmd+shift", "option", "option+shift")
       for arrow in ("left", "right", "up", "down")},
}
_INSET = {SAFARI: [0, 115], FINDER: [182, 85], TEXTEDIT: [0, 35]}
_SYSTEM_DIALOGS = {
    "com.apple.SecurityAgent", "com.apple.LocalAuthentication.UIAgent", "com.apple.UserNotificationCenter",
    "com.apple.CoreServicesUIAgent",
}


class Desktop(MacBackend):
    """The helper, not Python, enforces ownership on each native event."""

    unsafe: UnsafeDesktop | None = None
    cleanup_deadline: float | None = None

    def __init__(self, argv: list[str], *, require_no_windows: bool = False):
        self.require_no_windows = require_no_windows
        self.refused_shortcuts: list[str] = []
        super().__init__([*argv, "--confine-to-window"], preserve_on_cancel=True)

    async def _call(self, op: str, **args: object) -> dict:
        if self.unsafe is not None:
            raise self.unsafe
        try:
            return await super()._call(op, **args)
        except ComputerError as exc:
            if exc.code == "action_refused" and op == "key":
                self.refused_shortcuts.append(str(args.get("combo", ""))[:80])
            if exc.code not in {"bad_request", "action_refused"}:
                stop = TaskSafetyStop if exc.code == "not_permitted" else UnsafeDesktop
                self.unsafe = stop(f"helper refused {op} ({exc.code}): {exc.message}")
                raise self.unsafe from exc
            raise

    async def hello(self) -> dict:
        return await self._call("hello")

    async def preflight(self, hello: dict | None = None) -> ScreenState:
        if hello is None:
            hello = await self.hello()
        missing = [key for key in ("screen_recording", "accessibility", "kill_switch") if hello.get(key) is not True]
        if missing:
            raise UnsafeDesktop(f"helper grants or kill switch missing or unknown: {', '.join(missing)}")
        state = await self.state()
        if state.locked:
            raise UnsafeDesktop("the Mac screen is locked; unlock it before running the eval")
        if state.frontmost_bundle_id in _SYSTEM_DIALOGS:
            raise UnsafeDesktop(f"system dialog is frontmost ({state.frontmost_bundle_id}); clear it before running the eval; a first capture from tmux may ask for private window picker confirmation")
        if state.secure_input:
            raise UnsafeDesktop("secure input is active; close the security prompt before running the eval")
        return state

    async def open_window(self, task: Task, folder: Path, url: str) -> str:
        if task.app == SAFARI:
            marker, target = f"Zeta fixture {url.rstrip('/').rsplit('/', 1)[1]}", url
        elif task.app == TEXTEDIT:
            marker, target = task.document, str(folder / task.document)
        else:
            marker, target = folder.name, str(folder)
        self.refused_shortcuts.clear()
        prepared = await self._call(
            "confine_prepare", bundle=task.app, marker=marker,
            document_root=str(folder / task.document) if task.document else "",
            require_no_windows=self.require_no_windows,
            keys=sorted(_KEYS[task.app]), texts=list(task.typing), inset=_INSET[task.app],
        )
        if prepared["has_windows"]:
            raise SkipTask(f"close your {task.app} windows or remove --require-no-existing-windows")
        launch = await self._call("confine_launch", target=target)
        if launch.get("window_check") == "changed":
            raise UnsafeDesktop("pre-existing windows changed before fixture launch")
        if reason := launch.get("skip"):
            raise SkipTask(reason)
        method = launch["launch"]
        launch_detail = ""
        if method == "open":
            try:
                opened = await asyncio.to_thread(subprocess.run, ["/usr/bin/open", "-b", task.app, target],
                                                 timeout=4, capture_output=True, text=True)
            except (subprocess.SubprocessError, OSError) as exc:
                raise UnsafeDesktop(f"could not open the local fixture: {exc}") from exc
            launch_detail = f"open target={target!r}, status={opened.returncode}, stderr={opened.stderr.strip()!r}"
            print(launch_detail, flush=True)
            if opened.returncode:
                raise UnsafeDesktop(launch_detail)
        last_ax_error = None
        diagnostics = "no matching AX window"
        try:
            async with asyncio.timeout(5):
                while True:
                    claim = await self._call("confine_claim")
                    if claim["claimed"]:
                        if (await self._call("confine_verify", exclude_claim=True))["window_check"] != "unchanged":
                            raise UnsafeDesktop("pre-existing windows changed during fixture launch")
                        return method
                    if "new_windows" in claim:
                        diagnostics = f"no matching AX window; new windows={claim['new_windows']}"
                        diagnostics += f"; isFinishedLaunching={claim['finished_launching']}"
                        if claim["fixture_documents"]:
                            diagnostics += f"; fixture title AXDocument={claim['fixture_documents']!r}"
                    if (code := claim.get("ax_error")) is not None and code != last_ax_error:
                        print(f"waiting for {task.app} fixture window (AX error {code})", flush=True)
                        last_ax_error = code
                    await asyncio.sleep(0.1)
        except TimeoutError as exc:
            detail = f"; last AX error {last_ax_error}" if last_ax_error is not None else ""
            if launch_detail:
                detail += f"; {launch_detail}"
            raise TaskSafetyStop(f"could not claim the opened fixture window by its unique marker ({diagnostics}{detail})") from exc

    async def close_window(self) -> None:
        if not self._started:
            return
        # This capability survives any failed input or kill-switch activation.
        while not (await super()._call("confine_close"))["closed"]:
            await asyncio.sleep(0.05)

    async def verify_windows(self) -> str:
        return (await super()._call("confine_verify", finish=True))["window_check"]

    def stop_input(self) -> None:
        self._client.signal(signal.SIGUSR1)

    def force_stop(self) -> None:
        self._client.kill()

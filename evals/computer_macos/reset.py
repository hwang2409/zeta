"""Own one native window, and restrict observations and input to that window."""
from __future__ import annotations

import io
import subprocess
import time
from dataclasses import replace
from pathlib import Path

from PIL import Image

from zeta.tools.computer.backend import ComputerError, ScreenFrame, ScreenState
from zeta.tools.computer.helper_client import (
    HelperClient,
    HelperError,
    HelperProtocolError,
    HelperTimeout,
)
from zeta.tools.computer.mac import MacBackend

from .fixture import FINDER, SAFARI, TEXTEDIT, Task


class UnsafeDesktop(RuntimeError):
    """Abort the suite after cleanup rather than trying the next trial."""


class Window:
    """Launch a unique fixture and own its identified window, never the app process."""

    def __init__(self, task: Task, folder: Path, url: str, helper: Path):
        self.task = task
        self.folder = folder
        self.url = url
        self.client = HelperClient([str(helper), "--eval-window-control"], timeout=4)
        self.prepared = False

    def _request(self, operation: str, **args) -> dict:
        try:
            return self.client.request(operation, **args)
        except (HelperError, HelperTimeout, HelperProtocolError, OSError) as exc:
            raise UnsafeDesktop(f"fixture window check: {exc}") from exc

    def open(self) -> None:
        self.client.start()
        if self.task.app == SAFARI:
            token = self.url.rstrip("/").rsplit("/", 1)[1]
            marker, target = f"Zeta fixture {token}", self.url
        elif self.task.app == TEXTEDIT:
            marker, target = self.task.document, str(self.folder / self.task.document)
        else:
            marker, target = self.folder.name, str(self.folder)
        self._request("eval_prepare_window", bundle=self.task.app, marker=marker, document_root=f"{self.folder}/")
        self.prepared = True
        try:
            subprocess.run(["/usr/bin/open", "-b", self.task.app, target], check=True, timeout=6,
                           capture_output=True, text=True)
        except (subprocess.SubprocessError, OSError) as exc:
            raise UnsafeDesktop(f"could not open the local fixture: {exc}") from exc
        deadline = time.monotonic() + 6
        while not self._request("eval_claim_window")["claimed"]:
            if time.monotonic() >= deadline:
                raise UnsafeDesktop("could not find the opened fixture window by its unique marker")
            time.sleep(0.1)

    def bounds(self) -> tuple[tuple[int, int, int, int], bool]:
        result = self._request("eval_window_bounds")
        left, top, right, bottom = result["bounds"]
        # Keep close buttons, the Safari address bar and the Finder sidebar outside the agent surface.
        if self.task.app == SAFARI:
            top += 115
        elif self.task.app == FINDER:
            top += 85
            left += 182
        else:
            top += 35
        return (left, top, right, bottom), result["sheet"]

    def close(self) -> None:
        try:
            if self.prepared:
                for _ in range(12):
                    if self._request("eval_close_window")["closed"]:
                        break
                    time.sleep(0.1)
                else:
                    raise UnsafeDesktop("fixture window did not close; inspect the window before retrying")
        finally:
            self.client.close()


_NAV_KEYS = {"tab", "shift+tab", "escape", "left", "right", "up", "down", "pageup", "pagedown", "home", "end"}
_KEYS = {
    SAFARI: _NAV_KEYS | {"return", "space", "backspace"},
    FINDER: _NAV_KEYS | {"return", "backspace", "cmd+shift+n"},
    TEXTEDIT: _NAV_KEYS | {"return", "backspace", "cmd+a", "cmd+s", "alt+cmd+shift+s", "cmd+shift+g"},
}


_SYSTEM_DIALOGS = frozenset({
    "com.apple.SecurityAgent", "com.apple.LocalAuthentication.UIAgent", "com.apple.UserNotificationCenter",
})


class Desktop(MacBackend):
    """Use the real backend, with the trial window as a second allowlist."""

    window: Window | None = None
    unsafe: UnsafeDesktop | None = None

    async def hello(self) -> dict:
        return await super()._call("hello")

    async def preflight(self) -> ScreenState:
        state = await super().state()
        if state.locked:
            raise UnsafeDesktop("the Mac screen is locked; unlock it before running the eval")
        if state.frontmost_bundle_id in _SYSTEM_DIALOGS:
            raise UnsafeDesktop(f"system dialog is frontmost ({state.frontmost_bundle_id}); clear it before running the eval")
        if state.secure_input:
            raise UnsafeDesktop("secure input is active; close the security prompt before running the eval")
        return state

    async def _scope(self) -> tuple[tuple[int, int, int, int], bool]:
        if self.unsafe is not None:
            raise self.unsafe
        try:
            return await self._check_window()
        except UnsafeDesktop as exc:
            self.unsafe = exc
            raise

    async def _check_window(self) -> tuple[tuple[int, int, int, int], bool]:
        window = self.window
        if window is None:
            raise UnsafeDesktop("no fixture window")
        if (await self.preflight()).frontmost_bundle_id != window.task.app:
            raise UnsafeDesktop("fixture app lost focus")
        return window.bounds()

    async def state(self) -> ScreenState:
        await self._scope()
        return await super().state()

    async def _call(self, op: str, **args: object) -> dict:
        try:
            return await self._guarded_call(op, **args)
        except UnsafeDesktop as exc:
            self.unsafe = exc
            raise
        except ComputerError as exc:
            if exc.code in {"killed", "locked", "secure_input", "not_permitted"}:
                self.unsafe = UnsafeDesktop(f"helper refused desktop access ({exc.code}): {exc.message}")
                raise self.unsafe from exc
            raise

    async def _guarded_call(self, op: str, **args: object) -> dict:
        if op in {"state", "hello", "screenshot", "cursor_position"}:
            return await super()._call(op, **args)
        (left, top, right, bottom), sheet = await self._scope()
        window = self.window
        assert window is not None
        if op == "key":
            parts = str(args["combo"]).lower().split("+")
            key = "+".join([*sorted(parts[:-1]), parts[-1]])
            if key not in _KEYS[window.task.app] or args["hold"] or args["release"] or args["repeat"] != 1:
                raise UnsafeDesktop("shortcut is outside the task's allowed input")
        elif op == "type":
            allowed = window.task.typing
            if window.task.document == "template.txt" and sheet:
                allowed += (str(window.folder),)
            if args["text"] not in allowed:
                raise UnsafeDesktop("typing is restricted to the fixture values in the prompt")
        else:
            if op in {"mouse_down", "mouse_up"} or args.get("modifiers"):
                raise UnsafeDesktop("held buttons and modified pointer actions are disabled")
            if op == "click" and (args["button"] != "left" or args["count"] != 1):
                raise UnsafeDesktop("only single left clicks are allowed")
            points = args.get("path") if op == "drag" else [(args.get("x"), args.get("y"))]
            for x, y in points:  # type: ignore[union-attr]
                if x is None and y is None:
                    x, y = await self.cursor_position()
                if not (left <= x < right and top <= y < bottom):
                    raise UnsafeDesktop("pointer action outside the fixture window")
        return await super()._call(op, **args)

    async def screenshot(self, display: int | None = None) -> ScreenFrame:
        scope = await self._scope()
        frame = await super().screenshot(display)
        if scope != await self._scope():
            raise UnsafeDesktop("window moved during screenshot")
        (left, top, right, bottom), _ = scope
        # Preserve the origin/scale used by the real zeta coordinate mapper.
        x0, y0, x1, y1 = [round(value * frame.scale) for value in
                          (left - frame.origin_x, top - frame.origin_y, right - frame.origin_x, bottom - frame.origin_y)]
        if not (0 <= x0 < x1 <= frame.width and 0 <= y0 < y1 <= frame.height):
            raise UnsafeDesktop("fixture window is not fully on the captured display")
        with Image.open(io.BytesIO(frame.image)) as image:
            buffer = io.BytesIO()
            image.crop((x0, y0, x1, y1)).save(buffer, format="PNG")
        return replace(frame, image=buffer.getvalue(), width=x1 - x0, height=y1 - y0, origin_x=left, origin_y=top)
